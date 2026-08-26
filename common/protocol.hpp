#pragma once

#include "common/partition.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace shard
{

inline constexpr std::size_t kHeaderSize = 5;
inline constexpr std::uint32_t kMaxPayloadSize = 1024U * 1024U;
inline constexpr std::uint32_t kMaxGenerationTokens = 256;
inline constexpr std::uint8_t kProtocolVersion = 3;
inline constexpr std::size_t kMaxModelNameLength = 64;

enum class MessageType : std::uint8_t
{
    InferRequest = 0x01,
    InferResponse = 0x02,
    RegisterWorker = 0x03,
    RegisterAck = 0x04,
    InferStream = 0x05,
    InferChunk = 0x06,
    CancelRequest = 0x07,
    CacheCheckpoint = 0x08,
    ResumeRequest = 0x09,
    Error = 0xFF,
};

// Chunk flags carried in every INFER_CHUNK message.
inline constexpr std::uint8_t kChunkFinal = 0x01;
inline constexpr std::uint8_t kChunkCancelled = 0x02;

struct WorkerCapabilities
{
    std::uint8_t protocol_version = 1;
    std::uint16_t slots = 1;
    std::uint32_t context_size = 0;
    std::uint16_t max_tokens = static_cast<std::uint16_t>(kMaxGenerationTokens);
    bool streaming = false;
    // Partitioning metadata. A regular worker leaves these zero. A pipeline
    // stage owns the inclusive layer range [first_layer, last_layer] of a
    // model with model_layers total layers.
    std::uint32_t model_layers = 0;
    std::uint32_t first_layer = 0;
    std::uint32_t last_layer = 0;
    bool partitioning = false;
    std::string model;
};

struct WorkerRegistration
{
    std::uint16_t callback_port = 0;
    WorkerCapabilities capabilities;
};

struct StreamRequest
{
    std::uint32_t request_id;
    std::uint32_t max_tokens;
    std::string prompt;
};

struct StreamChunk
{
    std::uint32_t request_id;
    std::uint32_t sequence;
    bool final = false;
    bool cancelled = false;
    std::string text;
};

struct Message
{
    MessageType type;
    std::vector<std::uint8_t> payload;
};

struct InferRequest
{
    std::uint32_t max_tokens;
    std::string prompt;
};

class ProtocolError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class ByteStream
{
public:
    virtual ~ByteStream() = default;

    [[nodiscard]] virtual std::size_t read_some(void *data, std::size_t size) = 0;
    [[nodiscard]] virtual std::size_t write_some(const void *data, std::size_t size) = 0;
};

class SocketStream final : public ByteStream
{
public:
    explicit SocketStream(int fd) noexcept : fd_(fd)
    {
    }

    [[nodiscard]] std::size_t read_some(void *data, std::size_t size) override;
    [[nodiscard]] std::size_t write_some(const void *data, std::size_t size) override;

private:
    int fd_;
};

[[nodiscard]] bool is_valid_utf8(std::string_view text);
[[nodiscard]] Message make_infer_request(std::string_view prompt, std::uint32_t max_tokens);
[[nodiscard]] InferRequest parse_infer_request(const Message &message);
[[nodiscard]] Message make_text_message(MessageType type, std::string_view text);
[[nodiscard]] std::string parse_text_message(const Message &message);
[[nodiscard]] Message make_worker_registration(std::uint16_t callback_port);
[[nodiscard]] Message make_worker_registration(std::uint16_t callback_port,
                                               const WorkerCapabilities &capabilities);
[[nodiscard]] std::uint16_t parse_worker_registration(const Message &message);
[[nodiscard]] WorkerRegistration parse_worker_registration_message(const Message &message);
[[nodiscard]] Message make_registration_ack();
void parse_registration_ack(const Message &message);

[[nodiscard]] Message
make_infer_stream(std::string_view prompt, std::uint32_t max_tokens, std::uint32_t request_id);
[[nodiscard]] StreamRequest parse_infer_stream(const Message &message);
[[nodiscard]] Message make_infer_chunk(const StreamChunk &chunk);
[[nodiscard]] StreamChunk parse_infer_chunk(const Message &message);
[[nodiscard]] Message make_cancel_request(std::uint32_t request_id);
[[nodiscard]] std::uint32_t parse_cancel_request(const Message &message);

// KV checkpoint metadata. CacheCheckpoint reports a stage's progress; the
// ResumeRequest asks a replacement stage whether it can continue that key.
[[nodiscard]] Message make_cache_checkpoint(const CacheCheckpoint &checkpoint);
[[nodiscard]] CacheCheckpoint parse_cache_checkpoint(const Message &message);
[[nodiscard]] Message make_resume_request(const CacheCheckpoint &checkpoint);
[[nodiscard]] CacheCheckpoint parse_resume_request(const Message &message);

void set_socket_timeouts(int fd, int timeout_seconds);
void write_all(ByteStream &stream, const void *data, std::size_t size);
void read_exact(ByteStream &stream, void *data, std::size_t size);
void send_message(ByteStream &stream, const Message &message);
[[nodiscard]] Message receive_message(ByteStream &stream);

void write_all(int fd, const void *data, std::size_t size);
void read_exact(int fd, void *data, std::size_t size);
void send_message(int fd, const Message &message);
[[nodiscard]] Message receive_message(int fd);

} // namespace shard
