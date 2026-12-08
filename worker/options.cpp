#include "worker/options.hpp"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace shard
{
namespace
{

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

LayerRange parse_layer_range(std::string_view text)
{
    const std::size_t dash = text.find('-');
    if (dash == std::string_view::npos || dash == 0 || dash + 1 == text.size())
    {
        throw std::invalid_argument("layers must be written FIRST-LAST");
    }
    const auto first = parse_number(text.substr(0, dash), "first layer");
    const auto last = parse_number(text.substr(dash + 1), "last layer");
    if (last < first || last > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layer range must be ordered and fit in 32 bits");
    }
    return {static_cast<std::uint32_t>(first), static_cast<std::uint32_t>(last)};
}

int parse_gpu_layers(std::string_view text)
{
    if (text == "all")
    {
        return -1;
    }
    if (text.empty() || text.front() == '-')
    {
        throw std::invalid_argument("gpu layers must be 0, a positive integer, or all");
    }
    const auto parsed = parse_number(text, "gpu layers");
    if (parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
    {
        throw std::invalid_argument("gpu layers must fit in a 32-bit integer");
    }
    return static_cast<int>(parsed);
}

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " --model FILE.gguf --coordinator HOST:PORT [--listen HOST:PORT]"
           " [--context TOKENS] [--slots N] [--threads N] [--heartbeat SECONDS]"
           " [--timeout SECONDS] [--model-layers N] [--layers FIRST-LAST]"
           " [--gpu-layers N|all] [--once]"
           " --cert FILE --key FILE --ca FILE\n";
    std::exit(status);
}

} // namespace

WorkerOptions parse_worker_options(int argc, char **argv)
{
    WorkerOptions options;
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
            options.listen = parse_endpoint(value);
        }
        else if (argument == "--coordinator")
        {
            options.coordinator = parse_endpoint(value);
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
        else if (argument == "--slots")
        {
            const auto parsed = parse_number(value, "slots");
            if (parsed == 0 || parsed > 64)
            {
                throw std::invalid_argument("slots must be between 1 and 64");
            }
            options.slots = static_cast<std::uint32_t>(parsed);
        }
        else if (argument == "--model-layers")
        {
            const auto parsed = parse_number(value, "model layers");
            if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument("model layers must be a positive 32-bit value");
            }
            options.model_layers = static_cast<std::uint32_t>(parsed);
        }
        else if (argument == "--layers")
        {
            options.layers = parse_layer_range(value);
            options.has_explicit_layers = true;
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
        else if (argument == "--gpu-layers")
        {
            options.gpu_layers = parse_gpu_layers(value);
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
    if (options.has_explicit_layers && options.model_layers == 0)
    {
        throw std::invalid_argument("--layers requires --model-layers");
    }
    if (options.model_layers > 0)
    {
        if (!options.has_explicit_layers)
        {
            options.layers = {0, options.model_layers - 1};
        }
        if (options.layers.last >= options.model_layers)
        {
            throw std::invalid_argument("layer range must stay inside --model-layers");
        }
    }
    return options;
}

} // namespace shard
