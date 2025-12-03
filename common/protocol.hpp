#pragma once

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

enum class MessageType : std::uint8_t
{
    InferRequest = 0x01,
    InferResponse = 0x02,
    RegisterWorker = 0x03,
    RegisterAck = 0x04,
    Error = 0xFF,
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
[[nodiscard]] std::uint16_t parse_worker_registration(const Message &message);
[[nodiscard]] Message make_registration_ack();
void parse_registration_ack(const Message &message);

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
