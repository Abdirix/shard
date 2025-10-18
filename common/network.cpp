#include "common/network.hpp"

#include "common/protocol.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <limits>
#include <netinet/in.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace shard
{

UniqueFd::~UniqueFd()
{
    reset();
}

UniqueFd::UniqueFd(UniqueFd &&other) noexcept : fd_(other.release())
{
}

UniqueFd &UniqueFd::operator=(UniqueFd &&other) noexcept
{
    if (this != &other)
    {
        reset(other.release());
    }
    return *this;
}

int UniqueFd::release() noexcept
{
    const int result = fd_;
    fd_ = -1;
    return result;
}

void UniqueFd::reset(int fd) noexcept
{
    if (fd_ >= 0)
    {
        ::close(fd_);
    }
    fd_ = fd;
}

std::uint16_t parse_loopback_endpoint(std::string_view endpoint)
{
    const std::size_t colon = endpoint.rfind(':');
    if (colon == std::string_view::npos)
    {
        throw std::invalid_argument("worker endpoint must be HOST:PORT");
    }
    const std::string_view host = endpoint.substr(0, colon);
    if (host != "127.0.0.1" && host != "localhost")
    {
        throw std::invalid_argument("V0 only permits the localhost worker address");
    }
    const std::string port_text(endpoint.substr(colon + 1));
    if (port_text.empty())
    {
        throw std::invalid_argument("worker port is missing");
    }
    std::size_t consumed = 0;
    unsigned long value = 0;
    try
    {
        value = std::stoul(port_text, &consumed);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument("worker port is not a number");
    }
    if (consumed != port_text.size() || value == 0 ||
        value > std::numeric_limits<std::uint16_t>::max())
    {
        throw std::invalid_argument("worker port must be between 1 and 65535");
    }
    return static_cast<std::uint16_t>(value);
}

UniqueFd connect_loopback(std::uint16_t port, int timeout_seconds)
{
    UniqueFd socket(::socket(AF_INET, SOCK_STREAM, 0));
    if (!socket)
    {
        throw std::runtime_error(std::string("could not create socket: ") + std::strerror(errno));
    }
    set_socket_timeouts(socket.get(), timeout_seconds);
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(socket.get(), reinterpret_cast<const sockaddr *>(&address), sizeof(address)) < 0)
    {
        throw std::runtime_error(std::string("could not connect to 127.0.0.1:") +
                                 std::to_string(port) + ": " + std::strerror(errno));
    }
    return socket;
}

UniqueFd create_loopback_listener(std::uint16_t port, int backlog)
{
    UniqueFd socket(::socket(AF_INET, SOCK_STREAM, 0));
    if (!socket)
    {
        throw std::runtime_error(std::string("could not create socket: ") + std::strerror(errno));
    }
    const int reuse = 1;
    if (::setsockopt(socket.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0)
    {
        throw std::runtime_error(std::string("could not set SO_REUSEADDR: ") +
                                 std::strerror(errno));
    }
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(socket.get(), reinterpret_cast<const sockaddr *>(&address), sizeof(address)) < 0)
    {
        throw std::runtime_error(std::string("could not bind 127.0.0.1:") + std::to_string(port) +
                                 ": " + std::strerror(errno));
    }
    if (::listen(socket.get(), backlog) < 0)
    {
        throw std::runtime_error(std::string("could not listen: ") + std::strerror(errno));
    }
    return socket;
}

std::uint16_t listener_port(int fd)
{
    sockaddr_in address{};
    socklen_t length = sizeof(address);
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) < 0)
    {
        throw std::runtime_error(std::string("getsockname failed: ") + std::strerror(errno));
    }
    return ntohs(address.sin_port);
}

std::string infer_remote(std::uint16_t port,
                         std::string_view prompt,
                         std::uint32_t max_tokens,
                         int timeout_seconds)
{
    UniqueFd socket = connect_loopback(port, timeout_seconds);
    send_message(socket.get(), make_infer_request(prompt, max_tokens));
    const Message response = receive_message(socket.get());
    if (response.type == MessageType::Error)
    {
        throw std::runtime_error("worker error: " + parse_text_message(response));
    }
    if (response.type != MessageType::InferResponse)
    {
        throw ProtocolError("worker returned an unexpected message type");
    }
    return parse_text_message(response);
}

} // namespace shard
