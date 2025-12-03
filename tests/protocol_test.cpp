#include "common/protocol.hpp"

#include <arpa/inet.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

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

void test_request_round_trip()
{
    SocketPair sockets;
    const auto request = shard::make_infer_request("Hello, 世界", 42);
    std::thread sender([&] { shard::send_message(sockets.value[0], request); });
    const auto received = shard::receive_message(sockets.value[1]);
    sender.join();
    const auto decoded = shard::parse_infer_request(received);
    CHECK(decoded.max_tokens == 42);
    CHECK(decoded.prompt == "Hello, 世界");
}

void test_fragmented_read()
{
    SocketPair sockets;
    const auto request = shard::make_infer_request("fragment me", 8);
    const std::uint32_t network_size = htonl(static_cast<std::uint32_t>(request.payload.size()));
    std::vector<std::uint8_t> bytes{static_cast<std::uint8_t>(request.type)};
    const auto *size_bytes = reinterpret_cast<const std::uint8_t *>(&network_size);
    bytes.insert(bytes.end(), size_bytes, size_bytes + sizeof(network_size));
    bytes.insert(bytes.end(), request.payload.begin(), request.payload.end());
    std::thread sender(
        [&]
        {
            for (const std::uint8_t byte : bytes)
            {
                shard::write_all(sockets.value[0], &byte, 1);
            }
        });
    const auto decoded = shard::parse_infer_request(shard::receive_message(sockets.value[1]));
    sender.join();
    CHECK(decoded.prompt == "fragment me");
    CHECK(decoded.max_tokens == 8);
}

void test_large_message_write_loop()
{
    SocketPair sockets;
    const int send_buffer_size = 1024;
    if (::setsockopt(
            sockets.value[0], SOL_SOCKET, SO_SNDBUF, &send_buffer_size, sizeof(send_buffer_size)) !=
        0)
    {
        throw std::runtime_error("setsockopt(SO_SNDBUF) failed");
    }

    const std::string text(shard::kMaxPayloadSize, 'x');
    const auto response = shard::make_text_message(shard::MessageType::InferResponse, text);
    std::exception_ptr sender_error;
    std::thread sender(
        [&]
        {
            try
            {
                shard::send_message(sockets.value[0], response);
            }
            catch (...)
            {
                sender_error = std::current_exception();
            }
        });

    const auto received = shard::receive_message(sockets.value[1]);
    sender.join();
    if (sender_error)
    {
        std::rethrow_exception(sender_error);
    }
    CHECK(received.type == shard::MessageType::InferResponse);
    CHECK(received.payload.size() == shard::kMaxPayloadSize);
    CHECK(received.payload.front() == static_cast<std::uint8_t>('x'));
    CHECK(received.payload.back() == static_cast<std::uint8_t>('x'));
}

void test_validation()
{
    expect_error([] { (void)shard::make_infer_request("", 1); }, "empty");
    expect_error([] { (void)shard::make_infer_request("x", 0); }, "between");
    expect_error([] { (void)shard::make_infer_request("x", 257); }, "between");
    const std::string invalid("\xC0\xAF", 2);
    expect_error([&] { (void)shard::make_infer_request(invalid, 1); }, "UTF-8");
    CHECK(shard::is_valid_utf8("plain text"));
    CHECK(shard::is_valid_utf8("snowman: \xE2\x98\x83"));
    CHECK(!shard::is_valid_utf8(std::string("\xED\xA0\x80", 3)));

    shard::Message short_request{shard::MessageType::InferRequest, {0, 0, 0, 1}};
    expect_error([&] { (void)shard::parse_infer_request(short_request); }, "prompt");

    shard::Message excessive_tokens{shard::MessageType::InferRequest,
                                    {0, 0, 1, 1, static_cast<std::uint8_t>('x')}};
    expect_error([&] { (void)shard::parse_infer_request(excessive_tokens); }, "between");

    shard::Message invalid_text{shard::MessageType::InferResponse, {0xED, 0xA0, 0x80}};
    expect_error([&] { (void)shard::parse_text_message(invalid_text); }, "UTF-8");
}

void test_registration_messages()
{
    const shard::Message registration = shard::make_worker_registration(9123);
    CHECK(registration.type == shard::MessageType::RegisterWorker);
    CHECK(shard::parse_worker_registration(registration) == 9123);
    expect_error([] { (void)shard::make_worker_registration(0); }, "between");
    shard::Message invalid_registration{shard::MessageType::RegisterWorker, {0}};
    expect_error([&] { (void)shard::parse_worker_registration(invalid_registration); },
                 "callback port");

    const shard::Message ack = shard::make_registration_ack();
    shard::parse_registration_ack(ack);
    shard::Message invalid_ack{shard::MessageType::RegisterAck, {1}};
    expect_error([&] { shard::parse_registration_ack(invalid_ack); }, "REGISTER_ACK");
}

void test_oversize_rejected_before_body()
{
    SocketPair sockets;
    std::uint8_t header[shard::kHeaderSize]{};
    header[0] = static_cast<std::uint8_t>(shard::MessageType::InferRequest);
    const std::uint32_t size = htonl(shard::kMaxPayloadSize + 1);
    std::memcpy(header + 1, &size, sizeof(size));
    shard::write_all(sockets.value[0], header, sizeof(header));
    expect_error([&] { (void)shard::receive_message(sockets.value[1]); }, "1 MiB");
}

void test_bad_type_and_disconnect()
{
    SocketPair sockets;
    const std::uint8_t bad_header[shard::kHeaderSize] = {0x44, 0, 0, 0, 0};
    shard::write_all(sockets.value[0], bad_header, sizeof(bad_header));
    expect_error([&] { (void)shard::receive_message(sockets.value[1]); }, "unknown");

    SocketPair partial;
    const std::uint8_t byte = static_cast<std::uint8_t>(shard::MessageType::InferRequest);
    shard::write_all(partial.value[0], &byte, 1);
    ::shutdown(partial.value[0], SHUT_WR);
    expect_error([&] { (void)shard::receive_message(partial.value[1]); }, "closed");

    SocketPair partial_body;
    std::uint8_t header[shard::kHeaderSize]{};
    header[0] = static_cast<std::uint8_t>(shard::MessageType::InferResponse);
    const std::uint32_t body_size = htonl(8);
    std::memcpy(header + 1, &body_size, sizeof(body_size));
    shard::write_all(partial_body.value[0], header, sizeof(header));
    const std::uint8_t body[3] = {'b', 'a', 'd'};
    shard::write_all(partial_body.value[0], body, sizeof(body));
    ::shutdown(partial_body.value[0], SHUT_WR);
    expect_error([&] { (void)shard::receive_message(partial_body.value[1]); }, "closed");
}

void test_read_timeout()
{
    SocketPair sockets;
    shard::set_socket_timeouts(sockets.value[1], 1);
    expect_error([&] { (void)shard::receive_message(sockets.value[1]); }, "timed out");
}

} // namespace

int main()
{
    test_request_round_trip();
    test_fragmented_read();
    test_large_message_write_loop();
    test_validation();
    test_registration_messages();
    test_oversize_rejected_before_body();
    test_bad_type_and_disconnect();
    test_read_timeout();
    if (failures != 0)
    {
        std::cerr << failures << " protocol test(s) failed\n";
        return 1;
    }
    std::cout << "All protocol tests passed\n";
    return 0;
}
