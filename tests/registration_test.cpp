#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "coordinator/registration.hpp"
#include "coordinator/registry.hpp"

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

std::string path(std::string_view file)
{
    return certificate_directory + '/' + std::string(file);
}

shard::TlsCredentials credentials(std::string_view identity)
{
    return {
        path(std::string(identity) + ".crt"), path(std::string(identity) + ".key"), path("ca.crt")};
}

void test_authenticated_registration()
{
    shard::WorkerRegistry registry;
    shard::TlsContext coordinator_tls(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext worker_tls(shard::TlsRole::Client, credentials("worker-one"));
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const shard::Endpoint endpoint{"127.0.0.1", shard::listener_port(listener.get())};
    std::exception_ptr server_error;
    std::thread server_thread(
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
                (void)shard::handle_worker_registration(client.get(), coordinator_tls, registry);
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });

    shard::UniqueFd socket = shard::connect_tcp(endpoint, 2);
    shard::TlsStream stream = worker_tls.connect(socket.get(), "shard-coordinator");
    shard::send_message(stream, shard::make_worker_registration(9123));
    shard::parse_registration_ack(shard::receive_message(stream));
    server_thread.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }

    const auto registered = registry.first_worker();
    CHECK(registered.has_value());
    CHECK(registered->identity == "worker-one");
    CHECK(registered->fingerprint.size() == 64);
    CHECK(registered->endpoint.host == "127.0.0.1");
    CHECK(registered->endpoint.port == 9123);
}

void test_capability_registration()
{
    shard::WorkerRegistry registry;
    shard::TlsContext coordinator_tls(shard::TlsRole::Server, credentials("shard-coordinator"));
    shard::TlsContext worker_tls(shard::TlsRole::Client, credentials("worker-one"));
    shard::UniqueFd listener = shard::create_tcp_listener({"127.0.0.1", 0});
    const shard::Endpoint endpoint{"127.0.0.1", shard::listener_port(listener.get())};
    std::exception_ptr server_error;
    std::thread server_thread(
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
                (void)shard::handle_worker_registration(client.get(), coordinator_tls, registry);
            }
            catch (...)
            {
                server_error = std::current_exception();
            }
        });

    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = 3;
    capabilities.context_size = 8192;
    capabilities.max_tokens = 256;
    capabilities.streaming = true;
    capabilities.model = "qwen2.5-1.5b-instruct-q4_k_m.gguf";
    capabilities.partitioning = true;
    capabilities.model_layers = 24;
    capabilities.first_layer = 8;
    capabilities.last_layer = 15;

    shard::UniqueFd socket = shard::connect_tcp(endpoint, 2);
    shard::TlsStream stream = worker_tls.connect(socket.get(), "shard-coordinator");
    shard::send_message(stream, shard::make_worker_registration(9123, capabilities));
    shard::parse_registration_ack(shard::receive_message(stream));
    server_thread.join();
    if (server_error)
    {
        std::rethrow_exception(server_error);
    }

    const auto registered = registry.first_worker();
    CHECK(registered.has_value());
    CHECK(registered->capabilities.protocol_version == shard::kProtocolVersion);
    CHECK(registered->capabilities.slots == 3);
    CHECK(registered->capabilities.context_size == 8192);
    CHECK(registered->capabilities.streaming);
    CHECK(registered->capabilities.model == capabilities.model);
    CHECK(registered->capabilities.partitioning);
    CHECK(registered->capabilities.model_layers == 24);
    CHECK(registered->capabilities.first_layer == 8);
    CHECK(registered->capabilities.last_layer == 15);
}

} // namespace

int main(int argc, char **argv)
{
    if (argc != 2)
    {
        std::cerr << "Usage: registration-tests CERTIFICATE_DIRECTORY\n";
        return 2;
    }
    certificate_directory = argv[1];
    try
    {
        test_authenticated_registration();
        test_capability_registration();
    }
    catch (const std::exception &error)
    {
        std::cerr << "Unexpected test error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0)
    {
        std::cerr << failures << " registration test(s) failed\n";
        return 1;
    }
    std::cout << "Authenticated worker registration passed\n";
    return 0;
}
