#include "common/network.hpp"
#include "common/protocol.hpp"
#include "worker/inference.hpp"

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <netinet/in.h>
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
    std::uint16_t port = 9000;
    std::uint32_t context_size = 2048;
    int threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    int timeout_seconds = 300;
    bool once = false;
};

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
        << " --model FILE.gguf [--port PORT] [--context TOKENS] [--threads N]"
           " [--timeout SECONDS] [--once]\n";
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
        else if (argument == "--port")
        {
            const auto parsed = parse_number(value, "port");
            if (parsed == 0 || parsed > 65535)
            {
                throw std::invalid_argument("port must be between 1 and 65535");
            }
            options.port = static_cast<std::uint16_t>(parsed);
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
        else if (argument == "--timeout")
        {
            const auto parsed = parse_number(value, "timeout");
            if (parsed == 0 || parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("timeout must be a positive number of seconds");
            }
            options.timeout_seconds = static_cast<int>(parsed);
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
    return options;
}

void send_error(int fd, std::string message) noexcept
{
    try
    {
        if (message.size() > shard::kMaxPayloadSize)
        {
            message.resize(shard::kMaxPayloadSize);
        }
        shard::send_message(fd, shard::make_text_message(shard::MessageType::Error, message));
    }
    catch (...)
    {
    }
}

void serve_connection(int fd, shard::InferenceEngine &engine, int timeout_seconds)
{
    shard::set_socket_timeouts(fd, timeout_seconds);
    try
    {
        const shard::Message message = shard::receive_message(fd);
        const shard::InferRequest request = shard::parse_infer_request(message);
        const std::string output = engine.generate(request.prompt, request.max_tokens);
        shard::send_message(fd,
                            shard::make_text_message(shard::MessageType::InferResponse, output));
    }
    catch (const std::exception &error)
    {
        send_error(fd, error.what());
        throw;
    }
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Options options = parse_options(argc, argv);
        std::cout << "[INFO] Loading model " << options.model_path << '\n';
        shard::InferenceEngine engine(options.model_path, options.context_size, options.threads);
        std::cout << "[INFO] Model loaded (context " << engine.context_size() << ")\n";
        shard::UniqueFd listener = shard::create_loopback_listener(options.port);
        std::cout << "[INFO] Listening on 127.0.0.1:" << options.port << '\n';

        struct sigaction action{};
        action.sa_handler = handle_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        sigaction(SIGINT, &action, nullptr);
        sigaction(SIGTERM, &action, nullptr);

        do
        {
            sockaddr_in peer{};
            socklen_t peer_length = sizeof(peer);
            shard::UniqueFd client(
                ::accept(listener.get(), reinterpret_cast<sockaddr *>(&peer), &peer_length));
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
                serve_connection(client.get(), engine, options.timeout_seconds);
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
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
