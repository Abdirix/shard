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

namespace
{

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
