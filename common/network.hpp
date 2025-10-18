#pragma once

#include <cstdint>
#include <string>
#include <string_view>

namespace shard
{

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

[[nodiscard]] std::uint16_t parse_loopback_endpoint(std::string_view endpoint);
[[nodiscard]] UniqueFd connect_loopback(std::uint16_t port, int timeout_seconds);
[[nodiscard]] UniqueFd create_loopback_listener(std::uint16_t port, int backlog = 8);
[[nodiscard]] std::uint16_t listener_port(int fd);
[[nodiscard]] std::string infer_remote(std::uint16_t port,
                                       std::string_view prompt,
                                       std::uint32_t max_tokens,
                                       int timeout_seconds);

} // namespace shard
