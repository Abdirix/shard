#include "common/network.hpp"

#include "common/protocol.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <netdb.h>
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

Endpoint parse_endpoint(std::string_view endpoint)
{
    const std::size_t colon = endpoint.rfind(':');
    if (colon == std::string_view::npos)
    {
        throw std::invalid_argument("endpoint must be HOST:PORT");
    }
    const std::string_view host = endpoint.substr(0, colon);
    if (host.empty())
    {
        throw std::invalid_argument("endpoint host is missing");
    }
    if (host.find(':') != std::string_view::npos)
    {
        throw std::invalid_argument("IPv6 endpoint syntax is not supported");
    }
    const std::string_view port_text = endpoint.substr(colon + 1);
    if (port_text.empty())
    {
        throw std::invalid_argument("endpoint port is missing");
    }
    std::uint32_t value = 0;
    const auto [end, error] =
        std::from_chars(port_text.data(), port_text.data() + port_text.size(), value);
    if (error != std::errc{} || end != port_text.data() + port_text.size())
    {
        throw std::invalid_argument("endpoint port is not a number");
    }
    if (value == 0 || value > 65535)
    {
        throw std::invalid_argument("endpoint port must be between 1 and 65535");
    }
    return {std::string(host), static_cast<std::uint16_t>(value)};
}

std::string format_endpoint(const Endpoint &endpoint)
{
    return endpoint.host + ':' + std::to_string(endpoint.port);
}

UniqueFd connect_tcp(const Endpoint &endpoint, int timeout_seconds)
{
    if (endpoint.host.empty() || endpoint.port == 0)
    {
        throw std::invalid_argument("connection endpoint must contain a host and non-zero port");
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *addresses = nullptr;
    const std::string port = std::to_string(endpoint.port);
    const int lookup = ::getaddrinfo(endpoint.host.c_str(), port.c_str(), &hints, &addresses);
    if (lookup != 0)
    {
        throw std::runtime_error("could not resolve " + format_endpoint(endpoint) + ": " +
                                 ::gai_strerror(lookup));
    }
    int last_error = 0;
    for (const addrinfo *address = addresses; address != nullptr; address = address->ai_next)
    {
        UniqueFd socket(::socket(address->ai_family, address->ai_socktype, address->ai_protocol));
        if (!socket)
        {
            last_error = errno;
            continue;
        }
        set_socket_timeouts(socket.get(), timeout_seconds);
        if (::connect(socket.get(), address->ai_addr, address->ai_addrlen) == 0)
        {
            ::freeaddrinfo(addresses);
            return socket;
        }
        last_error = errno;
    }
    ::freeaddrinfo(addresses);
    throw std::runtime_error("could not connect to " + format_endpoint(endpoint) + ": " +
                             std::strerror(last_error));
}

UniqueFd create_tcp_listener(const Endpoint &endpoint, int backlog)
{
    if (endpoint.host.empty())
    {
        throw std::invalid_argument("listener endpoint must contain a host");
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    addrinfo *addresses = nullptr;
    const std::string port = std::to_string(endpoint.port);
    const int lookup = ::getaddrinfo(endpoint.host.c_str(), port.c_str(), &hints, &addresses);
    if (lookup != 0)
    {
        throw std::runtime_error("could not resolve " + format_endpoint(endpoint) + ": " +
                                 ::gai_strerror(lookup));
    }
    int last_error = 0;
    for (const addrinfo *address = addresses; address != nullptr; address = address->ai_next)
    {
        UniqueFd socket(::socket(address->ai_family, address->ai_socktype, address->ai_protocol));
        if (!socket)
        {
            last_error = errno;
            continue;
        }
        const int reuse = 1;
        if (::setsockopt(socket.get(), SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0)
        {
            last_error = errno;
            continue;
        }
        if (::bind(socket.get(), address->ai_addr, address->ai_addrlen) < 0 ||
            ::listen(socket.get(), backlog) < 0)
        {
            last_error = errno;
            continue;
        }
        ::freeaddrinfo(addresses);
        return socket;
    }
    ::freeaddrinfo(addresses);
    throw std::runtime_error("could not listen on " + format_endpoint(endpoint) + ": " +
                             std::strerror(last_error));
}

std::uint16_t listener_port(int fd)
{
    sockaddr_storage address{};
    socklen_t length = sizeof(address);
    if (::getsockname(fd, reinterpret_cast<sockaddr *>(&address), &length) < 0)
    {
        throw std::runtime_error(std::string("getsockname failed: ") + std::strerror(errno));
    }
    if (address.ss_family == AF_INET)
    {
        return ntohs(reinterpret_cast<const sockaddr_in *>(&address)->sin_port);
    }
    if (address.ss_family == AF_INET6)
    {
        return ntohs(reinterpret_cast<const sockaddr_in6 *>(&address)->sin6_port);
    }
    throw std::runtime_error("listener does not use an IP socket");
}

std::string peer_host(int fd)
{
    sockaddr_storage address{};
    socklen_t length = sizeof(address);
    if (::getpeername(fd, reinterpret_cast<sockaddr *>(&address), &length) < 0)
    {
        throw std::runtime_error(std::string("getpeername failed: ") + std::strerror(errno));
    }
    std::array<char, NI_MAXHOST> host{};
    const int result = ::getnameinfo(reinterpret_cast<const sockaddr *>(&address),
                                     length,
                                     host.data(),
                                     host.size(),
                                     nullptr,
                                     0,
                                     NI_NUMERICHOST);
    if (result != 0)
    {
        throw std::runtime_error(std::string("could not read peer address: ") +
                                 ::gai_strerror(result));
    }
    return host.data();
}

std::string infer_remote(const Endpoint &endpoint,
                         std::string_view prompt,
                         std::uint32_t max_tokens,
                         int timeout_seconds)
{
    UniqueFd socket = connect_tcp(endpoint, timeout_seconds);
    SocketStream stream(socket.get());
    return infer_remote(stream, prompt, max_tokens);
}

std::string infer_remote(ByteStream &stream, std::string_view prompt, std::uint32_t max_tokens)
{
    send_message(stream, make_infer_request(prompt, max_tokens));
    const Message response = receive_message(stream);
    if (response.type == MessageType::Error)
    {
        throw RemoteWorkerError(parse_text_message(response));
    }
    if (response.type != MessageType::InferResponse)
    {
        throw ProtocolError("worker returned an unexpected message type");
    }
    return parse_text_message(response);
}

} // namespace shard
