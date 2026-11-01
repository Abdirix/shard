#include "common/network.hpp"
#include "common/protocol.hpp"

#include <cerrno>
#include <chrono>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace
{

struct SocketPair
{
    int value[2] = {-1, -1};
    SocketPair()
    {
        if (::socketpair(AF_UNIX, SOCK_STREAM, 0, value) != 0)
        {
            throw std::runtime_error("socketpair failed");
        }
    }
    ~SocketPair()
    {
        ::close(value[0]);
        ::close(value[1]);
    }
};

int failures = 0;

void check(bool condition, const char *expression, int line)
{
    if (!condition)
    {
        std::cerr << "FAIL line " << line << ": " << expression << '\n';
        ++failures;
    }
}
#define CHECK(expression) check((expression), #expression, __LINE__)

template <typename Function> void expect_error(Function &&function, std::string_view fragment)
{
    try
    {
        function();
        CHECK(false);
    }
    catch (const std::exception &error)
    {
        CHECK(std::string_view(error.what()).find(fragment) != std::string_view::npos);
    }
}

void test_endpoint_parser()
{
    const shard::Endpoint loopback = shard::parse_endpoint("127.0.0.1:9000");
    CHECK(loopback.host == "127.0.0.1");
    CHECK(loopback.port == 9000);
    const shard::Endpoint hostname = shard::parse_endpoint("worker.local:65535");
    CHECK(hostname.host == "worker.local");
    CHECK(hostname.port == 65535);
    CHECK(shard::format_endpoint(hostname) == "worker.local:65535");
    expect_error([] { (void)shard::parse_endpoint("9000"); }, "HOST:PORT");
    expect_error([] { (void)shard::parse_endpoint(":9000"); }, "host");
    expect_error([] { (void)shard::parse_endpoint("localhost:0"); }, "between");
    expect_error([] { (void)shard::parse_endpoint("localhost:nope"); }, "number");
    expect_error([] { (void)shard::parse_endpoint("[::1]:9000"); }, "IPv6");
}

void test_mock_worker_response()
{
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const std::uint16_t port = shard::listener_port(listener.get());
    std::exception_ptr server_error;
    std::thread server(
        [&]
        {
            try
            {
                shard::UniqueFd client(::accept(listener.get(), nullptr, nullptr));
                if (!client)
                {
                    throw std::runtime_error("accept failed");
                }
                shard::set_socket_timeouts(client.get(), 2);
                const auto request =
                    shard::parse_infer_request(shard::receive_message(client.get()));
                CHECK(request.prompt == "What is Linux?");
                CHECK(request.max_tokens == 12);
                shard::send_message(
                    client.get(),
                    shard::make_text_message(shard::MessageType::InferResponse, "A kernel."));
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });
    const std::string response = shard::infer_remote({"127.0.0.1", port}, "What is Linux?", 12, 2);
    server.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }
    CHECK(response == "A kernel.");
}

void test_worker_error_propagation()
{
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const std::uint16_t port = shard::listener_port(listener.get());
    std::thread server(
        [&]
        {
            shard::UniqueFd client(::accept(listener.get(), nullptr, nullptr));
            (void)shard::receive_message(client.get());
            shard::send_message(
                client.get(),
                shard::make_text_message(shard::MessageType::Error, "context capacity exceeded"));
        });
    expect_error([&] { (void)shard::infer_remote({"127.0.0.1", port}, "prompt", 3, 2); },
                 "context capacity exceeded");
    server.join();
}

void test_connection_failure()
{
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const std::uint16_t unused_port = shard::listener_port(listener.get());
    listener.reset();
    expect_error([&] { (void)shard::infer_remote({"127.0.0.1", unused_port}, "prompt", 3, 1); },
                 "could not connect");
}

void test_connect_timeout_is_bounded()
{
    const auto start = std::chrono::steady_clock::now();
    bool threw = false;
    try
    {
        (void)shard::connect_tcp({"192.0.2.1", 9}, 1, 1);
    }
    catch (const shard::WorkerUnavailable &)
    {
        threw = true;
    }
    catch (const std::exception &)
    {
        threw = true;
    }
    const auto elapsed = std::chrono::steady_clock::now() - start;
    CHECK(threw);
    CHECK(elapsed < std::chrono::seconds{5});
}

void test_streaming_round_trip()
{
    SocketPair sockets;
    std::string seen_prompt;
    std::thread worker(
        [&]
        {
            const shard::StreamRequest request =
                shard::parse_infer_stream(shard::receive_message(sockets.value[1]));
            seen_prompt = request.prompt;
            shard::send_message(
                sockets.value[1],
                shard::make_infer_chunk({request.request_id, 0, false, false, "Hel"}));
            shard::send_message(
                sockets.value[1],
                shard::make_infer_chunk({request.request_id, 1, false, false, "lo"}));
            shard::send_message(sockets.value[1],
                                shard::make_infer_chunk({request.request_id, 2, true, false, "!"}));
        });

    std::string streamed;
    shard::SocketStream stream(sockets.value[0]);
    shard::StreamResult result = shard::infer_remote_stream(
        stream,
        "stream prompt",
        4,
        {42, [&](std::string_view chunk) { streamed.append(chunk); }, {}});
    worker.join();

    CHECK(seen_prompt == "stream prompt");
    CHECK(result.text == "Hello!");
    CHECK(streamed == "Hello!");
    CHECK(!result.cancelled);
}

void test_streaming_sequence_and_cancel()
{
    {
        SocketPair sockets;
        std::thread worker(
            [&]
            {
                const shard::StreamRequest request =
                    shard::parse_infer_stream(shard::receive_message(sockets.value[1]));
                shard::send_message(
                    sockets.value[1],
                    shard::make_infer_chunk({request.request_id, 5, true, false, "gap"}));
            });
        shard::SocketStream stream(sockets.value[0]);
        expect_error([&] { (void)shard::infer_remote_stream(stream, "prompt", 1, {42, {}, {}}); },
                     "out of order");
        worker.join();
    }
    {
        SocketPair sockets;
        std::thread worker(
            [&]
            {
                const shard::StreamRequest request =
                    shard::parse_infer_stream(shard::receive_message(sockets.value[1]));
                shard::send_message(
                    sockets.value[1],
                    shard::make_infer_chunk({request.request_id, 0, true, true, ""}));
            });
        shard::SocketStream stream(sockets.value[0]);
        const shard::StreamResult result =
            shard::infer_remote_stream(stream, "prompt", 1, {42, {}, {}});
        CHECK(result.cancelled);
        worker.join();
    }
    {
        SocketPair sockets;
        std::thread worker([&] { (void)shard::receive_message(sockets.value[1]); });
        shard::SocketStream stream(sockets.value[0]);
        try
        {
            (void)shard::infer_remote_stream(stream, "prompt", 1, {42, {}, [] { return true; }});
            CHECK(false);
        }
        catch (const shard::StreamCancelled &)
        {
            CHECK(true);
        }
        worker.join();
    }
}

void test_connection_pool_reuses_sockets()
{
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const shard::Endpoint endpoint{"127.0.0.1", shard::listener_port(listener.get())};
    shard::ConnectionPool pool(2);
    shard::UniqueFd first = pool.acquire(endpoint, 2);
    CHECK(static_cast<bool>(first));
    CHECK(pool.idle_count(endpoint) == 0);
    pool.release(endpoint, std::move(first));
    CHECK(pool.idle_count(endpoint) == 1);
    shard::UniqueFd second = pool.acquire(endpoint, 2);
    CHECK(static_cast<bool>(second));
    CHECK(pool.reuse_count() == 1);
    CHECK(pool.idle_count(endpoint) == 0);
    expect_error([&] { (void)pool.acquire({"127.0.0.1", 1}, 1); }, "connect");
}

} // namespace

int main()
{
    try
    {
        test_endpoint_parser();
        test_mock_worker_response();
        test_worker_error_propagation();
        test_connection_failure();
        test_connect_timeout_is_bounded();
        test_streaming_round_trip();
        test_streaming_sequence_and_cancel();
        test_connection_pool_reuses_sockets();
    }
    catch (const std::exception &error)
    {
        std::cerr << "Unexpected test error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0)
    {
        std::cerr << failures << " network test(s) failed\n";
        return 1;
    }
    std::cout << "All network integration tests passed\n";
    return 0;
}
