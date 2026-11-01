#include "common/network.hpp"

#include "common/protocol.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <netdb.h>
#include <poll.h>
#include <stdexcept>
#include <sys/socket.h>
#include <unistd.h>

namespace shard
{
namespace
{

struct AddrInfoDeleter
{
    void operator()(addrinfo *info) const noexcept
    {
        if (info != nullptr)
        {
            ::freeaddrinfo(info);
        }
    }
};

using AddrInfoPtr = std::unique_ptr<addrinfo, AddrInfoDeleter>;

} // namespace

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
    return connect_tcp(endpoint, timeout_seconds, timeout_seconds);
}

UniqueFd connect_tcp(const Endpoint &endpoint, int connect_timeout_seconds, int io_timeout_seconds)
{
    if (endpoint.host.empty() || endpoint.port == 0)
    {
        throw std::invalid_argument("connection endpoint must contain a host and non-zero port");
    }
    if (connect_timeout_seconds <= 0 || io_timeout_seconds <= 0)
    {
        throw std::invalid_argument("connection and I/O timeouts must be positive");
    }
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo *resolved = nullptr;
    const std::string port = std::to_string(endpoint.port);
    const int lookup = ::getaddrinfo(endpoint.host.c_str(), port.c_str(), &hints, &resolved);
    if (lookup != 0)
    {
        throw WorkerUnavailable("could not resolve " + format_endpoint(endpoint) + ": " +
                                ::gai_strerror(lookup));
    }
    const AddrInfoPtr addresses(resolved);

    const int max_milliseconds = std::numeric_limits<int>::max();
    const int connect_milliseconds = connect_timeout_seconds > max_milliseconds / 1000
                                         ? max_milliseconds
                                         : connect_timeout_seconds * 1000;
    int last_error = ECONNREFUSED;
    for (const addrinfo *address = addresses.get(); address != nullptr; address = address->ai_next)
    {
        UniqueFd socket(::socket(address->ai_family, address->ai_socktype, address->ai_protocol));
        if (!socket)
        {
            last_error = errno;
            continue;
        }
        const int flags = ::fcntl(socket.get(), F_GETFL, 0);
        if (flags < 0 || ::fcntl(socket.get(), F_SETFL, flags | O_NONBLOCK) < 0)
        {
            last_error = errno;
            continue;
        }
        const int result = ::connect(socket.get(), address->ai_addr, address->ai_addrlen);
        if (result != 0)
        {
            if (errno != EINPROGRESS && errno != EAGAIN && errno != EALREADY && errno != EINTR)
            {
                last_error = errno;
                continue;
            }
            pollfd descriptor{socket.get(), POLLOUT, 0};
            int ready = 0;
            while (true)
            {
                ready = ::poll(&descriptor, 1, connect_milliseconds);
                if (ready >= 0 || errno != EINTR)
                {
                    break;
                }
            }
            if (ready < 0)
            {
                last_error = errno;
                continue;
            }
            if (ready == 0)
            {
                last_error = ETIMEDOUT;
                continue;
            }
            int connect_error = 0;
            socklen_t length = sizeof(connect_error);
            if (::getsockopt(socket.get(), SOL_SOCKET, SO_ERROR, &connect_error, &length) < 0)
            {
                last_error = errno;
                continue;
            }
            if (connect_error != 0)
            {
                last_error = connect_error;
                continue;
            }
        }
        if (::fcntl(socket.get(), F_SETFL, flags & ~O_NONBLOCK) < 0)
        {
            last_error = errno;
            continue;
        }
        try
        {
            set_socket_timeouts(socket.get(), io_timeout_seconds);
        }
        catch (const std::exception &error)
        {
            throw WorkerUnavailable(std::string("could not configure connection to ") +
                                    format_endpoint(endpoint) + ": " + error.what());
        }
        return socket;
    }
    throw WorkerUnavailable("could not connect to " + format_endpoint(endpoint) + ": " +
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
    addrinfo *resolved = nullptr;
    const std::string port = std::to_string(endpoint.port);
    const int lookup = ::getaddrinfo(endpoint.host.c_str(), port.c_str(), &hints, &resolved);
    if (lookup != 0)
    {
        throw std::runtime_error("could not resolve " + format_endpoint(endpoint) + ": " +
                                 ::gai_strerror(lookup));
    }
    const AddrInfoPtr addresses(resolved);
    int last_error = 0;
    for (const addrinfo *address = addresses.get(); address != nullptr; address = address->ai_next)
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
        return socket;
    }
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

StreamResult infer_remote_stream(ByteStream &stream,
                                 std::string_view prompt,
                                 std::uint32_t max_tokens,
                                 const StreamHooks &hooks)
{
    if (hooks.request_id == 0)
    {
        throw std::invalid_argument("stream request id must be non-zero");
    }
    send_message(stream, make_infer_stream(prompt, max_tokens, hooks.request_id));
    StreamResult result;
    std::uint32_t expected_sequence = 0;
    while (true)
    {
        if (hooks.cancel_requested && hooks.cancel_requested())
        {
            throw StreamCancelled();
        }
        const Message response = receive_message(stream);
        if (response.type == MessageType::Error)
        {
            throw RemoteWorkerError(parse_text_message(response));
        }
        const StreamChunk chunk = parse_infer_chunk(response);
        if (chunk.request_id != hooks.request_id)
        {
            throw ProtocolError("stream chunk belongs to a different request");
        }
        if (chunk.sequence != expected_sequence)
        {
            throw ProtocolError("stream chunk sequence is out of order");
        }
        ++expected_sequence;
        if (!chunk.text.empty())
        {
            if (result.text.size() + chunk.text.size() > kMaxPayloadSize)
            {
                throw ProtocolError("streamed response exceeds the 1 MiB payload limit");
            }
            result.text.append(chunk.text);
            if (hooks.on_chunk)
            {
                hooks.on_chunk(chunk.text);
            }
        }
        if (chunk.cancelled)
        {
            result.cancelled = true;
            return result;
        }
        if (chunk.final)
        {
            return result;
        }
    }
}

void cancel_remote(ByteStream &stream, std::uint32_t request_id)
{
    send_message(stream, make_cancel_request(request_id));
}

ConnectionPool::ConnectionPool(std::size_t max_idle_per_endpoint)
    : max_idle_per_endpoint_(max_idle_per_endpoint)
{
    if (max_idle_per_endpoint_ == 0)
    {
        throw std::invalid_argument("connection pool size must be positive");
    }
}

ConnectionPool::~ConnectionPool()
{
    std::lock_guard lock(mutex_);
    for (auto &[endpoint, sockets] : idle_)
    {
        (void)endpoint;
        for (const int fd : sockets)
        {
            ::close(fd);
        }
    }
}

UniqueFd ConnectionPool::acquire(const Endpoint &endpoint, int connect_timeout_seconds)
{
    const std::string key = format_endpoint(endpoint);
    {
        std::lock_guard lock(mutex_);
        auto idle = idle_.find(key);
        if (idle != idle_.end() && !idle->second.empty())
        {
            const int fd = idle->second.back();
            idle->second.pop_back();
            ++reuse_count_;
            return UniqueFd(fd);
        }
    }
    return connect_tcp(endpoint, connect_timeout_seconds);
}

void ConnectionPool::release(const Endpoint &endpoint, UniqueFd socket)
{
    if (!socket)
    {
        return;
    }
    std::lock_guard lock(mutex_);
    auto &idle = idle_[format_endpoint(endpoint)];
    if (idle.size() >= max_idle_per_endpoint_)
    {
        return;
    }
    idle.push_back(socket.release());
}

std::size_t ConnectionPool::idle_count(const Endpoint &endpoint) const
{
    std::lock_guard lock(mutex_);
    const auto idle = idle_.find(format_endpoint(endpoint));
    return idle == idle_.end() ? 0 : idle->second.size();
}

std::size_t ConnectionPool::reuse_count() const
{
    std::lock_guard lock(mutex_);
    return reuse_count_;
}

} // namespace shard
