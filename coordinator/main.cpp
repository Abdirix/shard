#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace
{

struct Options
{
    shard::Endpoint worker{"127.0.0.1", 9000};
    shard::TlsCredentials tls;
    std::string prompt;
    std::uint32_t max_tokens = 64;
    int timeout_seconds = 300;
};

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " --worker HOST:PORT --prompt TEXT [--max-tokens 1..256]"
           " [--timeout SECONDS] --cert FILE --key FILE --ca FILE\n";
    std::exit(status);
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

Options parse_options(int argc, char **argv)
{
    Options options;
    bool worker_set = false;
    for (int index = 1; index < argc; ++index)
    {
        const std::string_view argument = argv[index];
        if (argument == "--help" || argument == "-h")
        {
            usage(argv[0], 0);
        }
        if (index + 1 >= argc)
        {
            throw std::invalid_argument(std::string(argument) + " requires a value");
        }
        const std::string_view value = argv[++index];
        if (argument == "--worker")
        {
            options.worker = shard::parse_endpoint(value);
            worker_set = true;
        }
        else if (argument == "--prompt")
        {
            options.prompt = value;
        }
        else if (argument == "--max-tokens")
        {
            const auto parsed = parse_number(value, "max-tokens");
            if (parsed == 0 || parsed > shard::kMaxGenerationTokens)
            {
                throw std::invalid_argument("max-tokens must be between 1 and 256");
            }
            options.max_tokens = static_cast<std::uint32_t>(parsed);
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
    if (!worker_set)
    {
        throw std::invalid_argument("--worker is required");
    }
    if (options.prompt.empty())
    {
        throw std::invalid_argument("--prompt is required and must not be empty");
    }
    if (options.tls.certificate.empty() || options.tls.private_key.empty() ||
        options.tls.certificate_authority.empty())
    {
        throw std::invalid_argument("--cert, --key, and --ca are required");
    }
    return options;
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        const Options options = parse_options(argc, argv);
        shard::TlsContext tls(shard::TlsRole::Client, options.tls);
        shard::UniqueFd socket = shard::connect_tcp(options.worker, options.timeout_seconds);
        shard::TlsStream stream = tls.connect(socket.get());
        std::cout << "[TX] Sending inference request\n";
        const std::string response =
            shard::infer_remote(stream, options.prompt, options.max_tokens);
        std::cout << "[RX] Inference response received\n"
                  << response << "\n[PASS] Remote inference completed\n";
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
