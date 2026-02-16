#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "worker/inference.hpp"

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace
{

volatile std::sig_atomic_t stop_requested = 0;

void handle_signal(int)
{
    stop_requested = 1;
}

struct Options
{
    std::string model_path;
    shard::Endpoint listen{"0.0.0.0", 9001};
    shard::Endpoint coordinator{"", 0};
    shard::TlsCredentials tls;
    std::uint32_t context_size = 2048;
    int threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    int timeout_seconds = 300;
    int heartbeat_seconds = 30;
    bool once = false;
};

bool sleep_stoppable(std::chrono::seconds duration)
{
    for (std::chrono::seconds elapsed{0}; elapsed < duration && !stop_requested; ++elapsed)
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    return !stop_requested;
}

unsigned long parse_number(std::string_view text, std::string_view name)
{
    std::size_t consumed = 0;
    unsigned long value = 0;
    try
    {
        value = std::stoul(std::string(text), &consumed);
    }
    catch (const std::exception &)
    {
        throw std::invalid_argument(std::string(name) + " must be a number");
    }
    if (consumed != text.size())
    {
        throw std::invalid_argument(std::string(name) + " must be a number");
    }
    return value;
}

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " --model FILE.gguf --coordinator HOST:PORT [--listen HOST:PORT]"
           " [--context TOKENS] [--threads N] [--heartbeat SECONDS]"
           " [--timeout SECONDS] [--once] --cert FILE --key FILE --ca FILE\n";
    std::exit(status);
}

Options parse_options(int argc, char **argv)
{
    Options options;
    for (int index = 1; index < argc; ++index)
    {
        const std::string_view argument = argv[index];
        if (argument == "--help" || argument == "-h")
        {
            usage(argv[0], 0);
        }
        if (argument == "--once")
        {
            options.once = true;
            continue;
        }
        if (index + 1 >= argc)
        {
            throw std::invalid_argument(std::string(argument) + " requires a value");
        }
        const std::string_view value = argv[++index];
        if (argument == "--model")
        {
            options.model_path = value;
        }
        else if (argument == "--listen")
        {
            options.listen = shard::parse_endpoint(value);
        }
        else if (argument == "--coordinator")
        {
            options.coordinator = shard::parse_endpoint(value);
        }
        else if (argument == "--context")
        {
            const auto parsed = parse_number(value, "context");
            if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument("context must be a positive 32-bit value");
            }
            options.context_size = static_cast<std::uint32_t>(parsed);
        }
        else if (argument == "--threads")
        {
            const auto parsed = parse_number(value, "threads");
            if (parsed == 0 || parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("threads must be a positive integer");
            }
            options.threads = static_cast<int>(parsed);
        }
        else if (argument == "--heartbeat")
        {
            const auto parsed = parse_number(value, "heartbeat");
            if (parsed == 0 || parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("heartbeat must be a positive number of seconds");
            }
            options.heartbeat_seconds = static_cast<int>(parsed);
        }
        else if (argument == "--timeout")
        {
            const auto parsed = parse_number(value, "timeout");
            if (parsed == 0 || parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("timeout must be a positive number of seconds");
            }
            options.timeout_seconds = static_cast<int>(parsed);
        }
        else if (argument == "--cert")
        {
            options.tls.certificate = value;
        }
        else if (argument == "--key")
        {
            options.tls.private_key = value;
        }
        else if (argument == "--ca")
        {
            options.tls.certificate_authority = value;
        }
        else
        {
            throw std::invalid_argument("unknown option: " + std::string(argument));
        }
    }
    if (options.model_path.empty())
    {
        throw std::invalid_argument("--model is required");
    }
    if (options.coordinator.host.empty())
    {
        throw std::invalid_argument("--coordinator is required");
    }
    if (options.tls.certificate.empty() || options.tls.private_key.empty() ||
        options.tls.certificate_authority.empty())
    {
        throw std::invalid_argument("--cert, --key, and --ca are required");
    }
    return options;
}

void send_error(shard::ByteStream &stream, std::string message) noexcept
{
    try
    {
        if (message.size() > shard::kMaxPayloadSize)
        {
            message.resize(shard::kMaxPayloadSize);
        }
        shard::send_message(stream, shard::make_text_message(shard::MessageType::Error, message));
    }
    catch (...)
    {
    }
}

void serve_connection(shard::ByteStream &stream, shard::InferenceEngine &engine)
{
    try
    {
        const shard::Message message = shard::receive_message(stream);
        const shard::InferRequest request = shard::parse_infer_request(message);
        const std::string output = engine.generate(request.prompt, request.max_tokens);
        shard::send_message(stream,
                            shard::make_text_message(shard::MessageType::InferResponse, output));
    }
    catch (const std::exception &error)
    {
        send_error(stream, error.what());
        throw;
    }
}

bool register_with_coordinator(const Options &options,
                               std::uint16_t callback_port,
                               const shard::TlsContext &tls)
{
    while (!stop_requested)
    {
        try
        {
            shard::UniqueFd socket =
                shard::connect_tcp(options.coordinator, options.timeout_seconds);
            shard::TlsStream stream = tls.connect(socket.get(), "shard-coordinator");
            shard::send_message(stream, shard::make_worker_registration(callback_port));
            const shard::Message response = shard::receive_message(stream);
            if (response.type == shard::MessageType::Error)
            {
                throw std::runtime_error(shard::parse_text_message(response));
            }
            shard::parse_registration_ack(response);
            std::cout << "[INFO] Registered with " << shard::format_endpoint(options.coordinator)
                      << '\n';
            return true;
        }
        catch (const std::exception &error)
        {
            std::cerr << "[WARN] Registration failed: " << error.what()
                      << "; retrying in 5 seconds\n";
            for (int second = 0; second < 5 && !stop_requested; ++second)
            {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
    }
    return false;
}

void heartbeat_loop(const Options &options,
                    std::uint16_t callback_port,
                    const shard::TlsContext &tls)
{
    while (!stop_requested)
    {
        if (!sleep_stoppable(std::chrono::seconds(options.heartbeat_seconds)))
        {
            return;
        }
        try
        {
            shard::UniqueFd socket =
                shard::connect_tcp(options.coordinator, options.timeout_seconds);
            shard::TlsStream stream = tls.connect(socket.get(), "shard-coordinator");
            shard::send_message(stream, shard::make_worker_registration(callback_port));
            const shard::Message response = shard::receive_message(stream);
            if (response.type == shard::MessageType::Error)
            {
                throw std::runtime_error(shard::parse_text_message(response));
            }
            shard::parse_registration_ack(response);
        }
        catch (const std::exception &error)
        {
            std::cerr << "[WARN] Heartbeat failed: " << error.what() << '\n';
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Options options = parse_options(argc, argv);

        struct sigaction action{};
        action.sa_handler = handle_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        sigaction(SIGINT, &action, nullptr);
        sigaction(SIGTERM, &action, nullptr);

        std::cout << "[INFO] Loading model " << options.model_path << '\n';
        shard::InferenceEngine engine(options.model_path, options.context_size, options.threads);
        std::cout << "[INFO] Model loaded (context " << engine.context_size() << ")\n";
        shard::TlsContext callback_tls(shard::TlsRole::Server, options.tls);
        shard::TlsContext registration_tls(shard::TlsRole::Client, options.tls);
        shard::UniqueFd listener = shard::create_tcp_listener(options.listen);
        std::cout << "[INFO] Listening on " << shard::format_endpoint(options.listen) << '\n';
        const std::uint16_t callback_port = shard::listener_port(listener.get());
        if (!register_with_coordinator(options, callback_port, registration_tls))
        {
            return 0;
        }
        std::thread heartbeat_thread(
            [&options, callback_port, &registration_tls]
            { heartbeat_loop(options, callback_port, registration_tls); });

        do
        {
            shard::UniqueFd client(::accept(listener.get(), nullptr, nullptr));
            if (!client)
            {
                if (errno == EINTR && stop_requested)
                {
                    break;
                }
                std::cerr << "[WARN] accept failed: " << std::strerror(errno) << '\n';
                continue;
            }
            try
            {
                shard::set_socket_timeouts(client.get(), options.timeout_seconds);
                shard::TlsStream stream = callback_tls.accept(client.get());
                stream.verify_peer_identity("shard-coordinator");
                serve_connection(stream, engine);
                std::cout << "[INFO] Inference request completed\n";
            }
            catch (const std::exception &error)
            {
                std::cerr << "[WARN] Request rejected: " << error.what() << '\n';
            }
            if (options.once)
            {
                break;
            }
        } while (!stop_requested);
        stop_requested = 1;
        if (heartbeat_thread.joinable())
        {
            heartbeat_thread.join();
        }
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
