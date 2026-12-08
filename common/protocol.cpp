#include "common/protocol.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <limits>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <utility>

namespace shard
{
namespace
{

// callback port + protocol version + slots + context size + max tokens +
// flags + model length
constexpr std::size_t kRegistrationPrefixSize = 14;
// model layers + first layer + last layer + partition flags
constexpr std::size_t kPartitionSuffixSize = 13;
// model hash + pipeline protocol + state format + role
constexpr std::size_t kPipelineSuffixSize = 11;

[[noreturn]] void throw_io_error(std::string_view operation)
{
    if (errno == EAGAIN || errno == EWOULDBLOCK)
    {
        throw ProtocolError(std::string(operation) + " timed out");
    }
    throw ProtocolError(std::string(operation) + " failed: " + std::strerror(errno));
}

bool is_known_type(std::uint8_t value)
{
    return value == static_cast<std::uint8_t>(MessageType::InferRequest) ||
           value == static_cast<std::uint8_t>(MessageType::InferResponse) ||
           value == static_cast<std::uint8_t>(MessageType::RegisterWorker) ||
           value == static_cast<std::uint8_t>(MessageType::RegisterAck) ||
           value == static_cast<std::uint8_t>(MessageType::InferStream) ||
           value == static_cast<std::uint8_t>(MessageType::InferChunk) ||
           value == static_cast<std::uint8_t>(MessageType::CancelRequest) ||
           value == static_cast<std::uint8_t>(MessageType::CacheCheckpoint) ||
           value == static_cast<std::uint8_t>(MessageType::ResumeRequest) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineSetup) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineActivation) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineToken) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineOutput) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineReady) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineCancel) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineCheckpoint) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineState) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineRestore) ||
           value == static_cast<std::uint8_t>(MessageType::PipelineRestorePrepare) ||
           value == static_cast<std::uint8_t>(MessageType::Error);
}

void validate_prompt_and_tokens(std::string_view prompt, std::uint32_t max_tokens)
{
    if (prompt.empty())
    {
        throw ProtocolError("prompt must not be empty");
    }
    if (!is_valid_utf8(prompt))
    {
        throw ProtocolError("prompt is not valid UTF-8");
    }
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("max_tokens must be between 1 and 256");
    }
    if (prompt.size() > kMaxPayloadSize - 2 * sizeof(std::uint32_t))
    {
        throw ProtocolError("inference request exceeds the 1 MiB payload limit");
    }
}

} // namespace

bool is_valid_utf8(std::string_view text)
{
    const auto *bytes = reinterpret_cast<const unsigned char *>(text.data());
    std::size_t index = 0;
    while (index < text.size())
    {
        const unsigned char first = bytes[index];
        std::size_t count = 0;
        std::uint32_t code_point = 0;
        if (first <= 0x7F)
        {
            ++index;
            continue;
        }
        if ((first & 0xE0U) == 0xC0U)
        {
            count = 2;
            code_point = first & 0x1FU;
        }
        else if ((first & 0xF0U) == 0xE0U)
        {
            count = 3;
            code_point = first & 0x0FU;
        }
        else if ((first & 0xF8U) == 0xF0U)
        {
            count = 4;
            code_point = first & 0x07U;
        }
        else
        {
            return false;
        }
        if (index + count > text.size())
        {
            return false;
        }
        for (std::size_t offset = 1; offset < count; ++offset)
        {
            const unsigned char next = bytes[index + offset];
            if ((next & 0xC0U) != 0x80U)
            {
                return false;
            }
            code_point = (code_point << 6U) | (next & 0x3FU);
        }
        const std::uint32_t minimum = count == 2 ? 0x80U : count == 3 ? 0x800U : 0x10000U;
        if (code_point < minimum || code_point > 0x10FFFFU ||
            (code_point >= 0xD800U && code_point <= 0xDFFFU))
        {
            return false;
        }
        index += count;
    }
    return true;
}

Message make_infer_request(std::string_view prompt, std::uint32_t max_tokens)
{
    if (prompt.empty())
    {
        throw ProtocolError("prompt must not be empty");
    }
    if (!is_valid_utf8(prompt))
    {
        throw ProtocolError("prompt is not valid UTF-8");
    }
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("max_tokens must be between 1 and 256");
    }
    if (prompt.size() > kMaxPayloadSize - sizeof(std::uint32_t))
    {
        throw ProtocolError("inference request exceeds the 1 MiB payload limit");
    }

    Message message{MessageType::InferRequest, {}};
    message.payload.resize(sizeof(std::uint32_t) + prompt.size());
    const std::uint32_t network_tokens = htonl(max_tokens);
    std::memcpy(message.payload.data(), &network_tokens, sizeof(network_tokens));
    std::memcpy(message.payload.data() + sizeof(network_tokens), prompt.data(), prompt.size());
    return message;
}

InferRequest parse_infer_request(const Message &message)
{
    if (message.type != MessageType::InferRequest)
    {
        throw ProtocolError("expected an INFER_REQUEST message");
    }
    if (message.payload.size() <= sizeof(std::uint32_t))
    {
        throw ProtocolError("INFER_REQUEST must contain max_tokens and a prompt");
    }
    std::uint32_t network_tokens = 0;
    std::memcpy(&network_tokens, message.payload.data(), sizeof(network_tokens));
    const std::uint32_t max_tokens = ntohl(network_tokens);
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("max_tokens must be between 1 and 256");
    }
    std::string prompt(message.payload.begin() + sizeof(network_tokens), message.payload.end());
    if (!is_valid_utf8(prompt))
    {
        throw ProtocolError("prompt is not valid UTF-8");
    }
    return {max_tokens, std::move(prompt)};
}

Message make_text_message(MessageType type, std::string_view text)
{
    if (type != MessageType::InferResponse && type != MessageType::Error)
    {
        throw ProtocolError("text messages must be INFER_RESPONSE or ERROR");
    }
    if (text.size() > kMaxPayloadSize)
    {
        throw ProtocolError("text response exceeds the 1 MiB payload limit");
    }
    if (!is_valid_utf8(text))
    {
        throw ProtocolError("text response is not valid UTF-8");
    }
    return {type, std::vector<std::uint8_t>(text.begin(), text.end())};
}

std::string parse_text_message(const Message &message)
{
    if (message.type != MessageType::InferResponse && message.type != MessageType::Error)
    {
        throw ProtocolError("expected an INFER_RESPONSE or ERROR message");
    }
    std::string text(message.payload.begin(), message.payload.end());
    if (!is_valid_utf8(text))
    {
        throw ProtocolError("received text is not valid UTF-8");
    }
    return text;
}

Message make_worker_registration(std::uint16_t callback_port)
{
    if (callback_port == 0)
    {
        throw ProtocolError("worker callback port must be between 1 and 65535");
    }
    const std::uint16_t network_port = htons(callback_port);
    Message message{MessageType::RegisterWorker, {}};
    message.payload.resize(sizeof(network_port));
    std::memcpy(message.payload.data(), &network_port, sizeof(network_port));
    return message;
}

std::uint16_t parse_worker_registration(const Message &message)
{
    return parse_worker_registration_message(message).callback_port;
}

Message make_registration_ack()
{
    return {MessageType::RegisterAck, {}};
}

void parse_registration_ack(const Message &message)
{
    if (message.type != MessageType::RegisterAck || !message.payload.empty())
    {
        throw ProtocolError("expected an empty REGISTER_ACK message");
    }
}

Message make_worker_registration(std::uint16_t callback_port,
                                 const WorkerCapabilities &capabilities)
{
    if (callback_port == 0)
    {
        throw ProtocolError("worker callback port must be between 1 and 65535");
    }
    if (capabilities.slots == 0)
    {
        throw ProtocolError("worker slot count must be positive");
    }
    if (capabilities.max_tokens == 0 || capabilities.max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("worker max tokens must be between 1 and 256");
    }
    if (capabilities.model.size() > kMaxModelNameLength)
    {
        throw ProtocolError("worker model name is too long");
    }
    if (!is_valid_utf8(capabilities.model))
    {
        throw ProtocolError("worker model name is not valid UTF-8");
    }
    if (capabilities.partitioning)
    {
        if (capabilities.model_layers == 0)
        {
            throw ProtocolError("partitioning worker must advertise a positive layer count");
        }
        if (capabilities.last_layer < capabilities.first_layer ||
            capabilities.last_layer >= capabilities.model_layers)
        {
            throw ProtocolError("partitioning worker layer range is outside the model");
        }
    }
    else if (capabilities.model_layers != 0 || capabilities.first_layer != 0 ||
             capabilities.last_layer != 0)
    {
        throw ProtocolError("non-partitioning worker must not advertise a layer range");
    }

    const std::uint16_t network_port = htons(callback_port);
    const std::uint16_t network_slots = htons(capabilities.slots);
    const std::uint32_t network_context = htonl(capabilities.context_size);
    const std::uint16_t network_tokens = htons(capabilities.max_tokens);
    const std::uint16_t network_model_size =
        htons(static_cast<std::uint16_t>(capabilities.model.size()));
    const std::uint8_t flags = capabilities.streaming ? 0x01U : 0x00U;
    const std::uint32_t network_layers = htonl(capabilities.model_layers);
    const std::uint32_t network_first = htonl(capabilities.first_layer);
    const std::uint32_t network_last = htonl(capabilities.last_layer);
    const std::uint8_t partition_flags = capabilities.partitioning ? 0x01U : 0x00U;
    const std::uint32_t network_hash_high =
        htonl(static_cast<std::uint32_t>(capabilities.model_hash >> 32));
    const std::uint32_t network_hash_low =
        htonl(static_cast<std::uint32_t>(capabilities.model_hash));
    if ((capabilities.pipeline_role & ~(kPipelineRoleFirst | kPipelineRoleLast)) != 0)
    {
        throw ProtocolError("worker pipeline role contains unknown flags");
    }

    Message message{MessageType::RegisterWorker, {}};
    message.payload.resize(kRegistrationPrefixSize + capabilities.model.size() +
                           kPartitionSuffixSize + kPipelineSuffixSize);
    std::uint8_t *cursor = message.payload.data();
    std::memcpy(cursor, &network_port, sizeof(network_port));
    cursor += sizeof(network_port);
    *cursor++ = kProtocolVersion;
    std::memcpy(cursor, &network_slots, sizeof(network_slots));
    cursor += sizeof(network_slots);
    std::memcpy(cursor, &network_context, sizeof(network_context));
    cursor += sizeof(network_context);
    std::memcpy(cursor, &network_tokens, sizeof(network_tokens));
    cursor += sizeof(network_tokens);
    *cursor++ = flags;
    std::memcpy(cursor, &network_model_size, sizeof(network_model_size));
    cursor += sizeof(network_model_size);
    if (!capabilities.model.empty())
    {
        std::memcpy(cursor, capabilities.model.data(), capabilities.model.size());
        cursor += capabilities.model.size();
    }
    std::memcpy(cursor, &network_layers, sizeof(network_layers));
    cursor += sizeof(network_layers);
    std::memcpy(cursor, &network_first, sizeof(network_first));
    cursor += sizeof(network_first);
    std::memcpy(cursor, &network_last, sizeof(network_last));
    cursor += sizeof(network_last);
    *cursor++ = partition_flags;
    std::memcpy(cursor, &network_hash_high, sizeof(network_hash_high));
    cursor += sizeof(network_hash_high);
    std::memcpy(cursor, &network_hash_low, sizeof(network_hash_low));
    cursor += sizeof(network_hash_low);
    *cursor++ = capabilities.pipeline_protocol_version;
    *cursor++ = capabilities.state_format_version;
    *cursor++ = capabilities.pipeline_role;
    return message;
}

WorkerRegistration parse_worker_registration_message(const Message &message)
{
    if (message.type != MessageType::RegisterWorker)
    {
        throw ProtocolError("expected a REGISTER_WORKER message");
    }
    if (message.payload.size() == sizeof(std::uint16_t))
    {
        std::uint16_t network_port = 0;
        std::memcpy(&network_port, message.payload.data(), sizeof(network_port));
        const std::uint16_t callback_port = ntohs(network_port);
        if (callback_port == 0)
        {
            throw ProtocolError("worker callback port must be between 1 and 65535");
        }
        // Legacy peers advertise nothing: one slot and the classic response path.
        return {callback_port, WorkerCapabilities{}};
    }
    if (message.payload.size() < kRegistrationPrefixSize)
    {
        throw ProtocolError("REGISTER_WORKER must contain a callback port or a v2 payload");
    }
    const std::uint8_t *cursor = message.payload.data();
    std::uint16_t network_port = 0;
    std::memcpy(&network_port, cursor, sizeof(network_port));
    cursor += sizeof(network_port);
    WorkerRegistration registration;
    registration.callback_port = ntohs(network_port);
    if (registration.callback_port == 0)
    {
        throw ProtocolError("worker callback port must be between 1 and 65535");
    }
    registration.capabilities.protocol_version = *cursor++;
    if (registration.capabilities.protocol_version < 2 ||
        registration.capabilities.protocol_version > kProtocolVersion)
    {
        throw ProtocolError("unsupported worker protocol version");
    }
    std::uint16_t network_slots = 0;
    std::memcpy(&network_slots, cursor, sizeof(network_slots));
    cursor += sizeof(network_slots);
    registration.capabilities.slots = ntohs(network_slots);
    if (registration.capabilities.slots == 0 || registration.capabilities.slots > 256)
    {
        throw ProtocolError("worker slot count must be between 1 and 256");
    }
    std::uint32_t network_context = 0;
    std::memcpy(&network_context, cursor, sizeof(network_context));
    cursor += sizeof(network_context);
    registration.capabilities.context_size = ntohl(network_context);
    std::uint16_t network_tokens = 0;
    std::memcpy(&network_tokens, cursor, sizeof(network_tokens));
    cursor += sizeof(network_tokens);
    registration.capabilities.max_tokens = ntohs(network_tokens);
    if (registration.capabilities.max_tokens == 0 ||
        registration.capabilities.max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("worker max tokens must be between 1 and 256");
    }
    const std::uint8_t flags = *cursor++;
    if ((flags & ~0x01U) != 0)
    {
        throw ProtocolError("worker capabilities contain unknown flags");
    }
    registration.capabilities.streaming = (flags & 0x01U) != 0;
    std::uint16_t network_model_size = 0;
    std::memcpy(&network_model_size, cursor, sizeof(network_model_size));
    cursor += sizeof(network_model_size);
    const std::size_t model_size = ntohs(network_model_size);
    if (model_size > kMaxModelNameLength)
    {
        throw ProtocolError("worker model name is too long");
    }
    const std::size_t base_size = kRegistrationPrefixSize + model_size;
    if (message.payload.size() < base_size)
    {
        throw ProtocolError("REGISTER_WORKER payload is shorter than its model name");
    }
    const std::size_t suffix_size = message.payload.size() - base_size;
    const std::size_t expected_suffix =
        registration.capabilities.protocol_version >= 4 ? kPartitionSuffixSize + kPipelineSuffixSize
        : registration.capabilities.protocol_version >= 3 ? kPartitionSuffixSize
                                                          : 0;
    if (suffix_size != expected_suffix)
    {
        throw ProtocolError("REGISTER_WORKER payload size does not match its model name");
    }
    if (registration.capabilities.protocol_version < 3 && suffix_size != 0)
    {
        throw ProtocolError("partition metadata requires protocol version 3");
    }
    registration.capabilities.model.assign(reinterpret_cast<const char *>(cursor), model_size);
    if (!is_valid_utf8(registration.capabilities.model))
    {
        throw ProtocolError("worker model name is not valid UTF-8");
    }
    if (registration.capabilities.protocol_version >= 3)
    {
        cursor += model_size;
        std::uint32_t network_layers = 0;
        std::uint32_t network_first = 0;
        std::uint32_t network_last = 0;
        std::memcpy(&network_layers, cursor, sizeof(network_layers));
        cursor += sizeof(network_layers);
        std::memcpy(&network_first, cursor, sizeof(network_first));
        cursor += sizeof(network_first);
        std::memcpy(&network_last, cursor, sizeof(network_last));
        cursor += sizeof(network_last);
        registration.capabilities.model_layers = ntohl(network_layers);
        registration.capabilities.first_layer = ntohl(network_first);
        registration.capabilities.last_layer = ntohl(network_last);
        const std::uint8_t partition_flags = *cursor++;
        if ((partition_flags & ~0x01U) != 0)
        {
            throw ProtocolError("worker partition metadata contains unknown flags");
        }
        registration.capabilities.partitioning = (partition_flags & 0x01U) != 0;
        if (registration.capabilities.partitioning)
        {
            if (registration.capabilities.model_layers == 0 ||
                registration.capabilities.last_layer < registration.capabilities.first_layer ||
                registration.capabilities.last_layer >= registration.capabilities.model_layers)
            {
                throw ProtocolError("worker layer range is outside the model");
            }
        }
        else if (registration.capabilities.model_layers != 0 ||
                 registration.capabilities.first_layer != 0 ||
                 registration.capabilities.last_layer != 0)
        {
            throw ProtocolError("non-partitioning worker advertised a layer range");
        }

        if (registration.capabilities.protocol_version >= 4)
        {
            std::uint32_t network_hash_high = 0;
            std::uint32_t network_hash_low = 0;
            std::memcpy(&network_hash_high, cursor, sizeof(network_hash_high));
            cursor += sizeof(network_hash_high);
            std::memcpy(&network_hash_low, cursor, sizeof(network_hash_low));
            cursor += sizeof(network_hash_low);
            registration.capabilities.model_hash =
                (static_cast<std::uint64_t>(ntohl(network_hash_high)) << 32) |
                static_cast<std::uint64_t>(ntohl(network_hash_low));
            registration.capabilities.pipeline_protocol_version = *cursor++;
            registration.capabilities.state_format_version = *cursor++;
            registration.capabilities.pipeline_role = *cursor++;
            if ((registration.capabilities.pipeline_role &
                 ~(kPipelineRoleFirst | kPipelineRoleLast)) != 0)
            {
                throw ProtocolError("worker pipeline role contains unknown flags");
            }
        }
    }
    return registration;
}

Message
make_infer_stream(std::string_view prompt, std::uint32_t max_tokens, std::uint32_t request_id)
{
    validate_prompt_and_tokens(prompt, max_tokens);
    if (request_id == 0)
    {
        throw ProtocolError("stream request id must be non-zero");
    }
    Message message{MessageType::InferStream, {}};
    message.payload.resize(2 * sizeof(std::uint32_t) + prompt.size());
    const std::uint32_t network_request = htonl(request_id);
    const std::uint32_t network_tokens = htonl(max_tokens);
    std::memcpy(message.payload.data(), &network_request, sizeof(network_request));
    std::memcpy(
        message.payload.data() + sizeof(network_request), &network_tokens, sizeof(network_tokens));
    std::memcpy(message.payload.data() + 2 * sizeof(std::uint32_t), prompt.data(), prompt.size());
    return message;
}

StreamRequest parse_infer_stream(const Message &message)
{
    if (message.type != MessageType::InferStream)
    {
        throw ProtocolError("expected an INFER_STREAM message");
    }
    if (message.payload.size() <= 2 * sizeof(std::uint32_t))
    {
        throw ProtocolError("INFER_STREAM must contain a request id, max_tokens, and a prompt");
    }
    std::uint32_t network_request = 0;
    std::uint32_t network_tokens = 0;
    std::memcpy(&network_request, message.payload.data(), sizeof(network_request));
    std::memcpy(
        &network_tokens, message.payload.data() + sizeof(network_request), sizeof(network_tokens));
    const std::uint32_t request_id = ntohl(network_request);
    if (request_id == 0)
    {
        throw ProtocolError("stream request id must be non-zero");
    }
    std::string prompt(message.payload.begin() + 2 * sizeof(std::uint32_t), message.payload.end());
    validate_prompt_and_tokens(prompt, ntohl(network_tokens));
    return {request_id, ntohl(network_tokens), std::move(prompt)};
}

Message make_infer_chunk(const StreamChunk &chunk)
{
    if (chunk.request_id == 0)
    {
        throw ProtocolError("stream chunk request id must be non-zero");
    }
    if (!is_valid_utf8(chunk.text))
    {
        throw ProtocolError("stream chunk is not valid UTF-8");
    }
    if (chunk.text.size() > kMaxPayloadSize - 9)
    {
        throw ProtocolError("stream chunk exceeds the 1 MiB payload limit");
    }
    Message message{MessageType::InferChunk, {}};
    message.payload.resize(9 + chunk.text.size());
    const std::uint32_t network_request = htonl(chunk.request_id);
    const std::uint32_t network_sequence = htonl(chunk.sequence);
    std::memcpy(message.payload.data(), &network_request, sizeof(network_request));
    std::memcpy(message.payload.data() + sizeof(network_request),
                &network_sequence,
                sizeof(network_sequence));
    std::uint8_t flags = 0;
    if (chunk.final)
    {
        flags |= kChunkFinal;
    }
    if (chunk.cancelled)
    {
        flags |= kChunkCancelled;
    }
    message.payload[8] = flags;
    if (!chunk.text.empty())
    {
        std::memcpy(message.payload.data() + 9, chunk.text.data(), chunk.text.size());
    }
    return message;
}

StreamChunk parse_infer_chunk(const Message &message)
{
    if (message.type != MessageType::InferChunk)
    {
        throw ProtocolError("expected an INFER_CHUNK message");
    }
    if (message.payload.size() < 9)
    {
        throw ProtocolError("INFER_CHUNK must contain a request id, sequence, and flags");
    }
    std::uint32_t network_request = 0;
    std::uint32_t network_sequence = 0;
    std::memcpy(&network_request, message.payload.data(), sizeof(network_request));
    std::memcpy(&network_sequence,
                message.payload.data() + sizeof(network_request),
                sizeof(network_sequence));
    const std::uint8_t flags = message.payload[8];
    if ((flags & ~(kChunkFinal | kChunkCancelled)) != 0)
    {
        throw ProtocolError("INFER_CHUNK contains unknown flags");
    }
    StreamChunk chunk;
    chunk.request_id = ntohl(network_request);
    if (chunk.request_id == 0)
    {
        throw ProtocolError("stream chunk request id must be non-zero");
    }
    chunk.sequence = ntohl(network_sequence);
    chunk.final = (flags & kChunkFinal) != 0;
    chunk.cancelled = (flags & kChunkCancelled) != 0;
    chunk.text.assign(reinterpret_cast<const char *>(message.payload.data() + 9),
                      message.payload.size() - 9);
    if (!is_valid_utf8(chunk.text))
    {
        throw ProtocolError("stream chunk is not valid UTF-8");
    }
    return chunk;
}

Message make_cancel_request(std::uint32_t request_id)
{
    if (request_id == 0)
    {
        throw ProtocolError("cancel request id must be non-zero");
    }
    const std::uint32_t network_request = htonl(request_id);
    Message message{MessageType::CancelRequest, {}};
    message.payload.resize(sizeof(network_request));
    std::memcpy(message.payload.data(), &network_request, sizeof(network_request));
    return message;
}

std::uint32_t parse_cancel_request(const Message &message)
{
    if (message.type != MessageType::CancelRequest ||
        message.payload.size() != sizeof(std::uint32_t))
    {
        throw ProtocolError("CANCEL_REQUEST must contain one request id");
    }
    std::uint32_t network_request = 0;
    std::memcpy(&network_request, message.payload.data(), sizeof(network_request));
    const std::uint32_t request_id = ntohl(network_request);
    if (request_id == 0)
    {
        throw ProtocolError("cancel request id must be non-zero");
    }
    return request_id;
}

namespace
{

constexpr std::uint32_t kMaxPipelineTokens = 4096;
constexpr std::uint32_t kMaxPipelineEmbd = 65536;
constexpr std::size_t kPipelineActivationHeader = 3 * sizeof(std::uint32_t) + 1;
constexpr std::size_t kPipelineOutputHeader = 2 * sizeof(std::uint32_t) + 1 + sizeof(std::uint32_t);

void put_u32(std::vector<std::uint8_t> &out, std::size_t offset, std::uint32_t value)
{
    const std::uint32_t network = htonl(value);
    std::memcpy(out.data() + offset, &network, sizeof(network));
}

std::uint32_t get_u32(const std::vector<std::uint8_t> &in, std::size_t offset)
{
    std::uint32_t network = 0;
    std::memcpy(&network, in.data() + offset, sizeof(network));
    return ntohl(network);
}

void put_float(std::vector<std::uint8_t> &out, std::size_t offset, float value)
{
    std::uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    put_u32(out, offset, bits);
}

float get_float(const std::vector<std::uint8_t> &in, std::size_t offset)
{
    const std::uint32_t bits = get_u32(in, offset);
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

} // namespace

Message make_pipeline_setup(const PipelineSetup &setup)
{
    if (setup.request_id == 0)
    {
        throw ProtocolError("pipeline request id must be non-zero");
    }
    if (setup.max_tokens == 0 || setup.max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("pipeline max_tokens must be between 1 and 256");
    }
    if (!setup.prompt.empty() && !is_valid_utf8(setup.prompt))
    {
        throw ProtocolError("pipeline prompt is not valid UTF-8");
    }
    if (setup.prefix_tokens.size() > kMaxPipelineTokens)
    {
        throw ProtocolError("pipeline prefix is too long");
    }
    const std::size_t payload_size = 4 * sizeof(std::uint32_t) + setup.prompt.size() +
                                     sizeof(std::int32_t) * setup.prefix_tokens.size();
    if (payload_size > kMaxPayloadSize)
    {
        throw ProtocolError("pipeline setup exceeds the 1 MiB payload limit");
    }

    Message message{MessageType::PipelineSetup, {}};
    message.payload.resize(payload_size);
    put_u32(message.payload, 0, setup.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), setup.max_tokens);
    put_u32(message.payload,
            2 * sizeof(std::uint32_t),
            static_cast<std::uint32_t>(setup.prompt.size()));
    std::memcpy(message.payload.data() + 3 * sizeof(std::uint32_t),
                setup.prompt.data(),
                setup.prompt.size());
    std::size_t offset = 3 * sizeof(std::uint32_t) + setup.prompt.size();
    put_u32(message.payload, offset, static_cast<std::uint32_t>(setup.prefix_tokens.size()));
    offset += sizeof(std::uint32_t);
    for (const std::int32_t token : setup.prefix_tokens)
    {
        if (token < 0)
        {
            throw ProtocolError("pipeline prefix token must be non-negative");
        }
        put_u32(message.payload, offset, static_cast<std::uint32_t>(token));
        offset += sizeof(std::uint32_t);
    }
    return message;
}

PipelineSetup parse_pipeline_setup(const Message &message)
{
    if (message.type != MessageType::PipelineSetup)
    {
        throw ProtocolError("expected a PIPELINE_SETUP message");
    }
    if (message.payload.size() < 4 * sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_SETUP must contain request id, max_tokens, and prompt");
    }
    PipelineSetup setup;
    setup.request_id = get_u32(message.payload, 0);
    setup.max_tokens = get_u32(message.payload, sizeof(std::uint32_t));
    const std::uint32_t prompt_size = get_u32(message.payload, 2 * sizeof(std::uint32_t));
    if (setup.request_id == 0)
    {
        throw ProtocolError("pipeline request id must be non-zero");
    }
    if (setup.max_tokens == 0 || setup.max_tokens > kMaxGenerationTokens)
    {
        throw ProtocolError("pipeline max_tokens must be between 1 and 256");
    }
    const std::size_t prompt_offset = 3 * sizeof(std::uint32_t);
    if (prompt_size > message.payload.size() - prompt_offset - sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_SETUP prompt length is invalid");
    }
    setup.prompt.assign(reinterpret_cast<const char *>(message.payload.data() + prompt_offset),
                        prompt_size);
    if (!setup.prompt.empty() && !is_valid_utf8(setup.prompt))
    {
        throw ProtocolError("pipeline prompt is not valid UTF-8");
    }
    const std::size_t prefix_offset = prompt_offset + prompt_size;
    const std::uint32_t prefix_count = get_u32(message.payload, prefix_offset);
    if (prefix_count > kMaxPipelineTokens)
    {
        throw ProtocolError("pipeline prefix is too long");
    }
    const std::size_t expected = prefix_offset + sizeof(std::uint32_t) +
                                 sizeof(std::int32_t) * static_cast<std::size_t>(prefix_count);
    if (message.payload.size() != expected)
    {
        throw ProtocolError("PIPELINE_SETUP prefix length is invalid");
    }
    setup.prefix_tokens.resize(prefix_count);
    std::size_t offset = prefix_offset + sizeof(std::uint32_t);
    for (std::int32_t &token : setup.prefix_tokens)
    {
        token = static_cast<std::int32_t>(get_u32(message.payload, offset));
        if (token < 0)
        {
            throw ProtocolError("pipeline prefix token must be non-negative");
        }
        offset += sizeof(std::uint32_t);
    }
    return setup;
}

Message make_pipeline_activation(const PipelineActivation &activation)
{
    if (activation.request_id == 0)
    {
        throw ProtocolError("pipeline activation request id must be non-zero");
    }
    if (activation.n_tokens == 0 || activation.n_tokens > kMaxPipelineTokens)
    {
        throw ProtocolError("pipeline activation token count is invalid");
    }
    if (activation.n_embd == 0 || activation.n_embd > kMaxPipelineEmbd)
    {
        throw ProtocolError("pipeline activation embedding size is invalid");
    }
    if (activation.positions.size() != activation.n_tokens)
    {
        throw ProtocolError("pipeline activation positions do not match token count");
    }
    const std::size_t element_count =
        static_cast<std::size_t>(activation.n_tokens) * activation.n_embd;
    if (activation.data.size() != element_count)
    {
        throw ProtocolError("pipeline activation data does not match shape");
    }
    const std::size_t payload_size = kPipelineActivationHeader +
                                     sizeof(std::int32_t) * activation.n_tokens +
                                     sizeof(float) * element_count;
    if (payload_size > kMaxPayloadSize)
    {
        throw ProtocolError("pipeline activation exceeds the 1 MiB payload limit");
    }

    Message message{MessageType::PipelineActivation, {}};
    message.payload.resize(payload_size);
    put_u32(message.payload, 0, activation.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), activation.n_tokens);
    put_u32(message.payload, 2 * sizeof(std::uint32_t), activation.n_embd);
    message.payload[3 * sizeof(std::uint32_t)] = activation.final_chunk ? 1U : 0U;
    std::size_t offset = kPipelineActivationHeader;
    for (const std::int32_t position : activation.positions)
    {
        put_u32(message.payload, offset, static_cast<std::uint32_t>(position));
        offset += sizeof(std::uint32_t);
    }
    for (const float value : activation.data)
    {
        put_float(message.payload, offset, value);
        offset += sizeof(std::uint32_t);
    }
    return message;
}

PipelineActivation parse_pipeline_activation(const Message &message)
{
    if (message.type != MessageType::PipelineActivation)
    {
        throw ProtocolError("expected a PIPELINE_ACTIVATION message");
    }
    if (message.payload.size() < kPipelineActivationHeader)
    {
        throw ProtocolError("PIPELINE_ACTIVATION is too short");
    }
    PipelineActivation activation;
    activation.request_id = get_u32(message.payload, 0);
    activation.n_tokens = get_u32(message.payload, sizeof(std::uint32_t));
    activation.n_embd = get_u32(message.payload, 2 * sizeof(std::uint32_t));
    const std::uint8_t flags = message.payload[3 * sizeof(std::uint32_t)];
    activation.final_chunk = (flags & 1U) != 0;
    if (activation.request_id == 0)
    {
        throw ProtocolError("pipeline activation request id must be non-zero");
    }
    if (activation.n_tokens == 0 || activation.n_tokens > kMaxPipelineTokens)
    {
        throw ProtocolError("pipeline activation token count is invalid");
    }
    if (activation.n_embd == 0 || activation.n_embd > kMaxPipelineEmbd)
    {
        throw ProtocolError("pipeline activation embedding size is invalid");
    }
    const std::size_t element_count =
        static_cast<std::size_t>(activation.n_tokens) * activation.n_embd;
    const std::size_t expected = kPipelineActivationHeader +
                                 sizeof(std::int32_t) * activation.n_tokens +
                                 sizeof(float) * element_count;
    if (message.payload.size() != expected)
    {
        throw ProtocolError("PIPELINE_ACTIVATION payload size is invalid");
    }
    activation.positions.resize(activation.n_tokens);
    activation.data.resize(element_count);
    std::size_t offset = kPipelineActivationHeader;
    for (std::int32_t &position : activation.positions)
    {
        position = static_cast<std::int32_t>(get_u32(message.payload, offset));
        offset += sizeof(std::uint32_t);
    }
    for (float &value : activation.data)
    {
        value = get_float(message.payload, offset);
        offset += sizeof(std::uint32_t);
    }
    return activation;
}

Message make_pipeline_token(const PipelineToken &token)
{
    if (token.request_id == 0)
    {
        throw ProtocolError("pipeline token request id must be non-zero");
    }
    if (token.token < 0)
    {
        throw ProtocolError("pipeline token id must be non-negative");
    }
    Message message{MessageType::PipelineToken, {}};
    message.payload.resize(2 * sizeof(std::uint32_t));
    put_u32(message.payload, 0, token.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), static_cast<std::uint32_t>(token.token));
    return message;
}

PipelineToken parse_pipeline_token(const Message &message)
{
    if (message.type != MessageType::PipelineToken ||
        message.payload.size() != 2 * sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_TOKEN must contain a request id and a token");
    }
    PipelineToken token;
    token.request_id = get_u32(message.payload, 0);
    token.token = static_cast<std::int32_t>(get_u32(message.payload, sizeof(std::uint32_t)));
    if (token.request_id == 0)
    {
        throw ProtocolError("pipeline token request id must be non-zero");
    }
    if (token.token < 0)
    {
        throw ProtocolError("pipeline token id must be non-negative");
    }
    return token;
}

Message make_pipeline_output(const PipelineOutput &output)
{
    if (output.request_id == 0)
    {
        throw ProtocolError("pipeline output request id must be non-zero");
    }
    if (!is_valid_utf8(output.text))
    {
        throw ProtocolError("pipeline output is not valid UTF-8");
    }
    if (output.text.size() > kMaxPayloadSize - kPipelineOutputHeader)
    {
        throw ProtocolError("pipeline output exceeds the 1 MiB payload limit");
    }
    Message message{MessageType::PipelineOutput, {}};
    message.payload.resize(kPipelineOutputHeader + output.text.size());
    put_u32(message.payload, 0, output.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), static_cast<std::uint32_t>(output.token));
    std::uint8_t flags = 0;
    if (output.final)
    {
        flags |= 1U;
    }
    if (output.cancelled)
    {
        flags |= 2U;
    }
    message.payload[2 * sizeof(std::uint32_t)] = flags;
    put_u32(message.payload,
            2 * sizeof(std::uint32_t) + 1,
            static_cast<std::uint32_t>(output.text.size()));
    std::memcpy(
        message.payload.data() + kPipelineOutputHeader, output.text.data(), output.text.size());
    return message;
}

PipelineOutput parse_pipeline_output(const Message &message)
{
    if (message.type != MessageType::PipelineOutput)
    {
        throw ProtocolError("expected a PIPELINE_OUTPUT message");
    }
    if (message.payload.size() < kPipelineOutputHeader)
    {
        throw ProtocolError("PIPELINE_OUTPUT is too short");
    }
    PipelineOutput output;
    output.request_id = get_u32(message.payload, 0);
    output.token = static_cast<std::int32_t>(get_u32(message.payload, sizeof(std::uint32_t)));
    const std::uint8_t flags = message.payload[2 * sizeof(std::uint32_t)];
    output.final = (flags & 1U) != 0;
    output.cancelled = (flags & 2U) != 0;
    const std::uint32_t text_size = get_u32(message.payload, 2 * sizeof(std::uint32_t) + 1);
    if (output.request_id == 0)
    {
        throw ProtocolError("pipeline output request id must be non-zero");
    }
    if (text_size != message.payload.size() - kPipelineOutputHeader)
    {
        throw ProtocolError("PIPELINE_OUTPUT text length is invalid");
    }
    output.text.assign(
        reinterpret_cast<const char *>(message.payload.data() + kPipelineOutputHeader), text_size);
    if (!is_valid_utf8(output.text))
    {
        throw ProtocolError("pipeline output is not valid UTF-8");
    }
    return output;
}

Message make_pipeline_ready(std::uint32_t request_id)
{
    if (request_id == 0)
    {
        throw ProtocolError("pipeline ready request id must be non-zero");
    }
    Message message{MessageType::PipelineReady, {}};
    message.payload.resize(sizeof(std::uint32_t));
    put_u32(message.payload, 0, request_id);
    return message;
}

std::uint32_t parse_pipeline_ready(const Message &message)
{
    if (message.type != MessageType::PipelineReady ||
        message.payload.size() != sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_READY must contain one request id");
    }
    const std::uint32_t request_id = get_u32(message.payload, 0);
    if (request_id == 0)
    {
        throw ProtocolError("pipeline ready request id must be non-zero");
    }
    return request_id;
}

Message make_pipeline_cancel(std::uint32_t request_id)
{
    if (request_id == 0)
    {
        throw ProtocolError("pipeline cancel request id must be non-zero");
    }
    Message message{MessageType::PipelineCancel, {}};
    message.payload.resize(sizeof(std::uint32_t));
    put_u32(message.payload, 0, request_id);
    return message;
}

std::uint32_t parse_pipeline_cancel(const Message &message)
{
    if (message.type != MessageType::PipelineCancel ||
        message.payload.size() != sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_CANCEL must contain one request id");
    }
    const std::uint32_t request_id = get_u32(message.payload, 0);
    if (request_id == 0)
    {
        throw ProtocolError("pipeline cancel request id must be non-zero");
    }
    return request_id;
}

namespace
{

constexpr std::size_t kPipelineStateHeader = 5 * sizeof(std::uint32_t) + 1 + sizeof(std::uint32_t);
constexpr std::uint32_t kMaxPipelineState = 64U * 1024U * 1024U;

void validate_pipeline_state(const PipelineState &state)
{
    if (state.request_id == 0 || state.checkpoint_id == 0)
    {
        throw ProtocolError("pipeline state ids must be non-zero");
    }
    if (state.total_size == 0 || state.total_size > kMaxPipelineState)
    {
        throw ProtocolError("pipeline state size is invalid");
    }
    if (state.offset > state.total_size || state.data.size() > state.total_size - state.offset)
    {
        throw ProtocolError("pipeline state chunk is out of range");
    }
    if (state.final && state.offset + state.data.size() != state.total_size)
    {
        throw ProtocolError("final pipeline state chunk is incomplete");
    }
    if (!state.final && state.data.empty())
    {
        throw ProtocolError("pipeline state chunk is empty");
    }
}

Message make_state_message(MessageType type, const PipelineState &state)
{
    validate_pipeline_state(state);
    if (state.data.size() > kMaxPayloadSize - kPipelineStateHeader)
    {
        throw ProtocolError("pipeline state chunk exceeds the 1 MiB payload limit");
    }
    Message message{type, {}};
    message.payload.resize(kPipelineStateHeader + state.data.size());
    put_u32(message.payload, 0, state.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), state.checkpoint_id);
    put_u32(message.payload, 2 * sizeof(std::uint32_t), state.position);
    put_u32(message.payload, 3 * sizeof(std::uint32_t), state.total_size);
    put_u32(message.payload, 4 * sizeof(std::uint32_t), state.offset);
    message.payload[5 * sizeof(std::uint32_t)] = state.final ? 1U : 0U;
    put_u32(message.payload,
            5 * sizeof(std::uint32_t) + 1,
            static_cast<std::uint32_t>(state.data.size()));
    std::memcpy(
        message.payload.data() + kPipelineStateHeader, state.data.data(), state.data.size());
    return message;
}

PipelineState parse_state_message(const Message &message, MessageType expected)
{
    if (message.type != expected || message.payload.size() < kPipelineStateHeader)
    {
        throw ProtocolError("invalid pipeline state message");
    }
    PipelineState state;
    state.request_id = get_u32(message.payload, 0);
    state.checkpoint_id = get_u32(message.payload, sizeof(std::uint32_t));
    state.position = get_u32(message.payload, 2 * sizeof(std::uint32_t));
    state.total_size = get_u32(message.payload, 3 * sizeof(std::uint32_t));
    state.offset = get_u32(message.payload, 4 * sizeof(std::uint32_t));
    state.final = (message.payload[5 * sizeof(std::uint32_t)] & 1U) != 0;
    const std::uint32_t data_size = get_u32(message.payload, 5 * sizeof(std::uint32_t) + 1);
    if (data_size != message.payload.size() - kPipelineStateHeader)
    {
        throw ProtocolError("pipeline state data length is invalid");
    }
    state.data.assign(message.payload.begin() + kPipelineStateHeader, message.payload.end());
    validate_pipeline_state(state);
    return state;
}

} // namespace

Message make_pipeline_checkpoint(const PipelineCheckpoint &checkpoint)
{
    if (checkpoint.request_id == 0 || checkpoint.checkpoint_id == 0)
    {
        throw ProtocolError("pipeline checkpoint ids must be non-zero");
    }
    Message message{MessageType::PipelineCheckpoint, {}};
    message.payload.resize(2 * sizeof(std::uint32_t));
    put_u32(message.payload, 0, checkpoint.request_id);
    put_u32(message.payload, sizeof(std::uint32_t), checkpoint.checkpoint_id);
    return message;
}

PipelineCheckpoint parse_pipeline_checkpoint(const Message &message)
{
    if (message.type != MessageType::PipelineCheckpoint ||
        message.payload.size() != 2 * sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_CHECKPOINT must contain two ids");
    }
    PipelineCheckpoint checkpoint;
    checkpoint.request_id = get_u32(message.payload, 0);
    checkpoint.checkpoint_id = get_u32(message.payload, sizeof(std::uint32_t));
    if (checkpoint.request_id == 0 || checkpoint.checkpoint_id == 0)
    {
        throw ProtocolError("pipeline checkpoint ids must be non-zero");
    }
    return checkpoint;
}

Message make_pipeline_state(const PipelineState &state)
{
    return make_state_message(MessageType::PipelineState, state);
}

PipelineState parse_pipeline_state(const Message &message)
{
    return parse_state_message(message, MessageType::PipelineState);
}

Message make_pipeline_restore(const PipelineState &state)
{
    return make_state_message(MessageType::PipelineRestore, state);
}

PipelineState parse_pipeline_restore(const Message &message)
{
    return parse_state_message(message, MessageType::PipelineRestore);
}

Message make_pipeline_restore_prepare(std::uint32_t request_id)
{
    if (request_id == 0)
    {
        throw ProtocolError("pipeline restore request id must be non-zero");
    }
    Message message{MessageType::PipelineRestorePrepare, {}};
    message.payload.resize(sizeof(std::uint32_t));
    put_u32(message.payload, 0, request_id);
    return message;
}

std::uint32_t parse_pipeline_restore_prepare(const Message &message)
{
    if (message.type != MessageType::PipelineRestorePrepare ||
        message.payload.size() != sizeof(std::uint32_t))
    {
        throw ProtocolError("PIPELINE_RESTORE_PREPARE must contain one request id");
    }
    const std::uint32_t request_id = get_u32(message.payload, 0);
    if (request_id == 0)
    {
        throw ProtocolError("pipeline restore request id must be non-zero");
    }
    return request_id;
}

namespace
{

Message make_checkpoint_message(MessageType type, const CacheCheckpoint &checkpoint)
{
    if (checkpoint.key == 0)
    {
        throw ProtocolError("checkpoint key must be non-zero");
    }
    if (checkpoint.revision == 0)
    {
        throw ProtocolError("checkpoint revision must be non-zero");
    }
    const std::uint32_t network_key_high = htonl(static_cast<std::uint32_t>(checkpoint.key >> 32));
    const std::uint32_t network_key_low = htonl(static_cast<std::uint32_t>(checkpoint.key));
    const std::uint32_t network_stage = htonl(checkpoint.stage);
    const std::uint32_t network_tokens = htonl(checkpoint.tokens);
    const std::uint32_t network_revision_high =
        htonl(static_cast<std::uint32_t>(checkpoint.revision >> 32));
    const std::uint32_t network_revision_low =
        htonl(static_cast<std::uint32_t>(checkpoint.revision));
    Message message{type, {}};
    message.payload.resize(6 * sizeof(std::uint32_t));
    std::uint8_t *cursor = message.payload.data();
    const auto put = [&cursor](std::uint32_t value)
    {
        std::memcpy(cursor, &value, sizeof(value));
        cursor += sizeof(value);
    };
    put(network_key_high);
    put(network_key_low);
    put(network_stage);
    put(network_tokens);
    put(network_revision_high);
    put(network_revision_low);
    return message;
}

CacheCheckpoint parse_checkpoint_message(MessageType expected, const Message &message)
{
    if (message.type != expected || message.payload.size() != 6 * sizeof(std::uint32_t))
    {
        throw ProtocolError("checkpoint message has the wrong type or size");
    }
    std::uint32_t values[6] = {};
    std::memcpy(values, message.payload.data(), sizeof(values));
    CacheCheckpoint checkpoint;
    checkpoint.key = (static_cast<std::uint64_t>(ntohl(values[0])) << 32) | ntohl(values[1]);
    checkpoint.stage = ntohl(values[2]);
    checkpoint.tokens = ntohl(values[3]);
    checkpoint.revision = (static_cast<std::uint64_t>(ntohl(values[4])) << 32) | ntohl(values[5]);
    if (checkpoint.key == 0)
    {
        throw ProtocolError("checkpoint key must be non-zero");
    }
    if (checkpoint.revision == 0)
    {
        throw ProtocolError("checkpoint revision must be non-zero");
    }
    return checkpoint;
}

} // namespace

Message make_cache_checkpoint(const CacheCheckpoint &checkpoint)
{
    return make_checkpoint_message(MessageType::CacheCheckpoint, checkpoint);
}

CacheCheckpoint parse_cache_checkpoint(const Message &message)
{
    return parse_checkpoint_message(MessageType::CacheCheckpoint, message);
}

Message make_resume_request(const CacheCheckpoint &checkpoint)
{
    return make_checkpoint_message(MessageType::ResumeRequest, checkpoint);
}

CacheCheckpoint parse_resume_request(const Message &message)
{
    return parse_checkpoint_message(MessageType::ResumeRequest, message);
}

void set_socket_timeouts(int fd, int timeout_seconds)
{
    if (timeout_seconds <= 0)
    {
        throw ProtocolError("timeout must be a positive number of seconds");
    }
    const timeval timeout{timeout_seconds, 0};
    if (::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) < 0 ||
        ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) < 0)
    {
        throw_io_error("setting socket timeout");
    }
}

std::size_t SocketStream::read_some(void *data, std::size_t size)
{
    while (true)
    {
        const ssize_t result = ::recv(fd_, data, size, 0);
        if (result >= 0)
        {
            return static_cast<std::size_t>(result);
        }
        if (errno != EINTR)
        {
            throw_io_error("socket read");
        }
    }
}

std::size_t SocketStream::write_some(const void *data, std::size_t size)
{
    while (true)
    {
        const ssize_t result = ::send(fd_, data, size, MSG_NOSIGNAL);
        if (result >= 0)
        {
            return static_cast<std::size_t>(result);
        }
        if (errno != EINTR)
        {
            throw_io_error("socket write");
        }
    }
}

void write_all(ByteStream &stream, const void *data, std::size_t size)
{
    const auto *bytes = static_cast<const std::uint8_t *>(data);
    std::size_t written = 0;
    while (written < size)
    {
        const std::size_t result = stream.write_some(bytes + written, size - written);
        if (result == 0)
        {
            throw ProtocolError("connection closed while writing a message");
        }
        written += result;
    }
}

void read_exact(ByteStream &stream, void *data, std::size_t size)
{
    auto *bytes = static_cast<std::uint8_t *>(data);
    std::size_t received = 0;
    while (received < size)
    {
        const std::size_t result = stream.read_some(bytes + received, size - received);
        if (result == 0)
        {
            throw ProtocolError("connection closed before a complete message was received");
        }
        received += result;
    }
}

void send_message(ByteStream &stream, const Message &message)
{
    if (message.payload.size() > kMaxPayloadSize ||
        message.payload.size() > std::numeric_limits<std::uint32_t>::max())
    {
        throw ProtocolError("message exceeds the 1 MiB payload limit");
    }
    const auto raw_type = static_cast<std::uint8_t>(message.type);
    if (!is_known_type(raw_type))
    {
        throw ProtocolError("cannot send an unknown message type");
    }
    const std::uint32_t network_size = htonl(static_cast<std::uint32_t>(message.payload.size()));
    std::uint8_t header[kHeaderSize]{};
    header[0] = raw_type;
    std::memcpy(header + 1, &network_size, sizeof(network_size));
    write_all(stream, header, sizeof(header));
    if (!message.payload.empty())
    {
        write_all(stream, message.payload.data(), message.payload.size());
    }
}

Message receive_message(ByteStream &stream)
{
    std::uint8_t header[kHeaderSize]{};
    read_exact(stream, header, sizeof(header));
    if (!is_known_type(header[0]))
    {
        throw ProtocolError("received an unknown message type");
    }
    std::uint32_t network_size = 0;
    std::memcpy(&network_size, header + 1, sizeof(network_size));
    const std::uint32_t payload_size = ntohl(network_size);
    if (payload_size > kMaxPayloadSize)
    {
        throw ProtocolError("received message exceeds the 1 MiB payload limit");
    }
    Message message{static_cast<MessageType>(header[0]), {}};
    message.payload.resize(payload_size);
    if (payload_size != 0)
    {
        read_exact(stream, message.payload.data(), message.payload.size());
    }
    return message;
}

void write_all(int fd, const void *data, std::size_t size)
{
    SocketStream stream(fd);
    write_all(stream, data, size);
}

void read_exact(int fd, void *data, std::size_t size)
{
    SocketStream stream(fd);
    read_exact(stream, data, size);
}

void send_message(int fd, const Message &message)
{
    SocketStream stream(fd);
    send_message(stream, message);
}

Message receive_message(int fd)
{
    SocketStream stream(fd);
    return receive_message(stream);
}

} // namespace shard
