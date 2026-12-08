#include "common/protocol.hpp"
#include "common/tls.hpp"

#include <exception>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace
{

int failures = 0;
std::string certificate_directory;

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
        shard::set_socket_timeouts(value[0], 2);
        shard::set_socket_timeouts(value[1], 2);
    }

    ~SocketPair()
    {
        ::close(value[0]);
        ::close(value[1]);
    }
};

std::string path(std::string_view file)
{
    return certificate_directory + '/' + std::string(file);
}

shard::TlsCredentials credentials(std::string_view identity, std::string_view authority = "ca.crt")
{
    return {path(std::string(identity) + ".crt"),
            path(std::string(identity) + ".key"),
            path(authority)};
}

void test_mutual_tls_round_trip()
{
    SocketPair sockets;
    shard::TlsContext server(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext client(shard::TlsRole::Client, credentials("worker-one"));
    std::exception_ptr server_error;
    std::string client_identity;
    std::thread server_thread(
        [&]
        {
            try
            {
                shard::TlsStream stream = server.accept(sockets.value[0]);
                client_identity = stream.peer_identity();
                const shard::Message request = shard::receive_message(stream);
                shard::send_message(
                    stream,
                    shard::make_text_message(shard::MessageType::InferResponse,
                                             shard::parse_infer_request(request).prompt));
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });

    shard::TlsStream stream = client.connect(sockets.value[1], "shard-coordinator");
    CHECK(stream.peer_identity() == "shard-coordinator");
    CHECK(stream.peer_fingerprint().size() == 64);
    shard::send_message(stream, shard::make_infer_request("encrypted", 4));
    CHECK(shard::parse_text_message(shard::receive_message(stream)) == "encrypted");
    server_thread.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }
    CHECK(client_identity == "worker-one");
}

void test_stream_owns_duplicated_socket()
{
    SocketPair sockets;
    shard::TlsContext server(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext client(shard::TlsRole::Client, credentials("worker-one"));
    std::promise<void> accepted;
    std::exception_ptr server_error;
    std::string server_reply;
    std::thread server_thread(
        [&]
        {
            try
            {
                shard::TlsStream stream = server.accept(sockets.value[0]);
                accepted.set_value();
                const shard::Message request = shard::receive_message(stream);
                shard::send_message(
                    stream,
                    shard::make_text_message(shard::MessageType::InferResponse,
                                             shard::parse_infer_request(request).prompt));
            }
            catch (...)
            {
                server_error = std::current_exception();
                accepted.set_value();
            }
        });

    shard::TlsStream stream = client.connect(sockets.value[1], "shard-coordinator");
    accepted.get_future().wait();
    // The caller's descriptors can close now; each TlsStream owns a duplicate.
    ::close(sockets.value[0]);
    sockets.value[0] = -1;
    ::close(sockets.value[1]);
    sockets.value[1] = -1;
    shard::send_message(stream, shard::make_infer_request("survives close", 4));
    server_reply = shard::parse_text_message(shard::receive_message(stream));
    server_thread.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }
    CHECK(server_reply == "survives close");
}

void test_untrusted_client_rejected()
{
    SocketPair sockets;
    shard::TlsContext server(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext client(shard::TlsRole::Client, credentials("untrusted-worker", "ca.crt"));
    std::exception_ptr server_error;
    std::thread server_thread(
        [&]
        {
            try
            {
                (void)server.accept(sockets.value[0]);
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });
    try
    {
        (void)client.connect(sockets.value[1], "shard-coordinator");
    }
    catch (const std::exception &)
    {
    }
    server_thread.join();
    CHECK(server_error != nullptr);
}

void test_missing_client_certificate_rejected()
{
    SocketPair sockets;
    shard::TlsContext server(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext client(shard::TlsRole::Client, {"", "", path("ca.crt")});
    std::exception_ptr server_error;
    std::thread server_thread(
        [&]
        {
            try
            {
                (void)server.accept(sockets.value[0]);
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });
    try
    {
        (void)client.connect(sockets.value[1], "shard-coordinator");
    }
    catch (const std::exception &)
    {
    }
    server_thread.join();
    CHECK(server_error != nullptr);
}

void test_fingerprint_mismatch_rejected()
{
    SocketPair sockets;
    shard::TlsContext server(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext client(shard::TlsRole::Client, credentials("worker-one"));
    std::thread server_thread([&] { (void)server.accept(sockets.value[0]); });
    shard::TlsStream stream = client.connect(sockets.value[1], "shard-coordinator");
    expect_error([&] { stream.verify_peer_fingerprint(std::string(64, '0')); }, "fingerprint");
    server_thread.join();
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: tls-tests CERTIFICATE_DIRECTORY\n";
        return 2;
    }
    certificate_directory = argv[1];
    try
    {
        test_mutual_tls_round_trip();
        test_stream_owns_duplicated_socket();
        test_untrusted_client_rejected();
        test_missing_client_certificate_rejected();
        test_fingerprint_mismatch_rejected();
    }
    catch (const std::exception &error)
    {
        std::cerr << "Unexpected test error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0)
    {
        std::cerr << failures << " TLS test(s) failed\n";
        return 1;
    }
    std::cout << "All mutual TLS tests passed\n";
    return 0;
}
