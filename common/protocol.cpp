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
           value == static_cast<std::uint8_t>(MessageType::Error);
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
    if (message.type != MessageType::RegisterWorker)
    {
        throw ProtocolError("expected a REGISTER_WORKER message");
    }
    if (message.payload.size() != sizeof(std::uint16_t))
    {
        throw ProtocolError("REGISTER_WORKER must contain one callback port");
    }
    std::uint16_t network_port = 0;
    std::memcpy(&network_port, message.payload.data(), sizeof(network_port));
    const std::uint16_t callback_port = ntohs(network_port);
    if (callback_port == 0)
    {
        throw ProtocolError("worker callback port must be between 1 and 65535");
    }
    return callback_port;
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
