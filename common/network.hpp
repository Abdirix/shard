#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace shard
{

class ByteStream;

struct Endpoint
{
    std::string host;
    std::uint16_t port;
};

class RemoteWorkerError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

// A peer could not be reached before an inference request was written. Unlike
// RemoteWorkerError, this failure is safe to retry on another worker.
class WorkerUnavailable : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};

class UniqueFd
{
public:
    UniqueFd() = default;
    explicit UniqueFd(int fd) noexcept : fd_(fd)
    {
    }
    ~UniqueFd();

    UniqueFd(const UniqueFd &) = delete;
    UniqueFd &operator=(const UniqueFd &) = delete;
    UniqueFd(UniqueFd &&other) noexcept;
    UniqueFd &operator=(UniqueFd &&other) noexcept;

    [[nodiscard]] int get() const noexcept
    {
        return fd_;
    }
    [[nodiscard]] explicit operator bool() const noexcept
    {
        return fd_ >= 0;
    }
    [[nodiscard]] int release() noexcept;
    void reset(int fd = -1) noexcept;

private:
    int fd_ = -1;
};

[[nodiscard]] Endpoint parse_endpoint(std::string_view endpoint);
[[nodiscard]] std::string format_endpoint(const Endpoint &endpoint);
[[nodiscard]] UniqueFd connect_tcp(const Endpoint &endpoint, int timeout_seconds);
[[nodiscard]] UniqueFd connect_tcp(const Endpoint &endpoint,
                                   int connect_timeout_seconds,
                                   int io_timeout_seconds);
[[nodiscard]] UniqueFd create_tcp_listener(const Endpoint &endpoint, int backlog = 8);
[[nodiscard]] std::uint16_t listener_port(int fd);
[[nodiscard]] std::string peer_host(int fd);
[[nodiscard]] std::string
infer_remote(ByteStream &stream, std::string_view prompt, std::uint32_t max_tokens);
[[nodiscard]] std::string infer_remote(const Endpoint &endpoint,
                                       std::string_view prompt,
                                       std::uint32_t max_tokens,
                                       int timeout_seconds);

} // namespace shard
