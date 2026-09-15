#include "common/network.hpp"
#include "common/partition.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "worker/inference.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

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
    std::uint32_t slots = 1;
    int threads = static_cast<int>(std::max(1U, std::thread::hardware_concurrency()));
    int timeout_seconds = 300;
    int heartbeat_seconds = 30;
    bool once = false;
    // Optional pipeline-stage metadata. When model_layers is set the worker
    // advertises the inclusive layer range it owns.
    std::uint32_t model_layers = 0;
    shard::LayerRange layers;
    bool has_explicit_layers = false;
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

shard::LayerRange parse_layer_range(std::string_view text)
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

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " --model FILE.gguf --coordinator HOST:PORT [--listen HOST:PORT]"
           " [--context TOKENS] [--slots N] [--threads N] [--heartbeat SECONDS]"
           " [--timeout SECONDS] [--model-layers N] [--layers FIRST-LAST] [--once]"
           " --cert FILE --key FILE --ca FILE\n";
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

std::string model_display_name(const std::string &path)
{
    const std::size_t slash = path.find_last_of('/');
    const std::string name = slash == std::string::npos ? path : path.substr(slash + 1);
    if (name.size() > shard::kMaxModelNameLength)
    {
        return name.substr(0, shard::kMaxModelNameLength);
    }
    return name;
}

// Cancel requests arrive on a second connection while a stream is generating,
// so the generation thread only reads this shared set between tokens.
class CancelRegistry
{
public:
    void request(std::uint32_t request_id)
    {
        std::lock_guard lock(mutex_);
        cancelled_.insert(request_id);
    }

    [[nodiscard]] bool contains(std::uint32_t request_id)
    {
        std::lock_guard lock(mutex_);
        return cancelled_.count(request_id) != 0;
    }

    void clear(std::uint32_t request_id)
    {
        std::lock_guard lock(mutex_);
        cancelled_.erase(request_id);
    }

private:
    std::mutex mutex_;
    std::set<std::uint32_t> cancelled_;
};

struct WorkerState
{
    explicit WorkerState(shard::InferenceEngine &inference_engine) : engine(inference_engine)
    {
    }

    shard::InferenceEngine &engine;
    CancelRegistry cancels;
};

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

void serve_stream(shard::ByteStream &stream,
                  WorkerState &state,
                  const shard::StreamRequest &request)
{
    std::uint32_t sequence = 0;
    const auto send_chunk = [&](std::string_view text, bool final, bool cancelled)
    {
        shard::send_message(
            stream,
            shard::make_infer_chunk(
                {request.request_id, sequence++, final, cancelled, std::string(text)}));
    };
    try
    {
        (void)state.engine.generate(
            request.prompt,
            request.max_tokens,
            [&](std::string_view piece) { send_chunk(piece, false, false); },
            [&] { return state.cancels.contains(request.request_id); });
        send_chunk({}, true, false);
    }
    catch (const shard::GenerationCancelled &)
    {
        send_chunk({}, true, true);
    }
    state.cancels.clear(request.request_id);
}

void serve_connection(shard::ByteStream &stream, WorkerState &state)
{
    try
    {
        const shard::Message message = shard::receive_message(stream);
        if (message.type == shard::MessageType::CancelRequest)
        {
            state.cancels.request(shard::parse_cancel_request(message));
            return;
        }
        if (message.type == shard::MessageType::CacheCheckpoint)
        {
            const shard::CacheCheckpoint checkpoint = shard::parse_cache_checkpoint(message);
            state.engine.checkpoints().save(checkpoint, {});
            shard::send_message(
                stream,
                shard::make_text_message(shard::MessageType::InferResponse, "checkpoint stored"));
            return;
        }
        if (message.type == shard::MessageType::ResumeRequest)
        {
            const shard::CacheCheckpoint checkpoint = shard::parse_resume_request(message);
            if (!state.engine.checkpoints().prompt_for(checkpoint).has_value())
            {
                throw std::runtime_error("no matching KV checkpoint for resume");
            }
            shard::send_message(
                stream,
                shard::make_text_message(shard::MessageType::InferResponse,
                                         "resumed stage " + std::to_string(checkpoint.stage) +
                                             " at " + std::to_string(checkpoint.tokens) +
                                             " tokens"));
            return;
        }
        if (message.type == shard::MessageType::InferStream)
        {
            serve_stream(stream, state, shard::parse_infer_stream(message));
            return;
        }
        const shard::InferRequest request = shard::parse_infer_request(message);
        const std::string output = state.engine.generate(request.prompt, request.max_tokens);
        shard::send_message(stream,
                            shard::make_text_message(shard::MessageType::InferResponse, output));
    }
    catch (const std::exception &error)
    {
        send_error(stream, error.what());
        throw;
    }
}

shard::Message registration_message(const Options &options,
                                    std::uint16_t callback_port,
                                    const shard::InferenceEngine &engine)
{
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = static_cast<std::uint16_t>(options.slots);
    capabilities.context_size = engine.context_size();
    capabilities.max_tokens = static_cast<std::uint16_t>(shard::kMaxGenerationTokens);
    capabilities.streaming = true;
    capabilities.model = model_display_name(options.model_path);
    if (options.model_layers > 0)
    {
        capabilities.partitioning = true;
        capabilities.model_layers = options.model_layers;
        capabilities.first_layer = options.layers.first;
        capabilities.last_layer = options.layers.last;
    }
    return shard::make_worker_registration(callback_port, capabilities);
}

bool register_with_coordinator(const Options &options,
                               const shard::Message &registration,
                               const shard::TlsContext &tls)
{
    while (!stop_requested)
    {
        try
        {
            shard::UniqueFd socket =
                shard::connect_tcp(options.coordinator, options.timeout_seconds);
            shard::TlsStream stream = tls.connect(socket.get(), "shard-coordinator");
            shard::send_message(stream, registration);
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
                    const shard::Message &registration,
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
            shard::send_message(stream, registration);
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
        shard::InferenceEngine engine(
            options.model_path, options.context_size, options.threads, options.slots);
        std::cout << "[INFO] Model loaded (context " << engine.context_size() << ", slots "
                  << engine.slot_count() << ")\n";
        shard::TlsContext callback_tls(shard::TlsRole::Server, options.tls);
        shard::TlsContext registration_tls(shard::TlsRole::Client, options.tls);
        shard::UniqueFd listener = shard::create_tcp_listener(options.listen);
        std::cout << "[INFO] Listening on " << shard::format_endpoint(options.listen) << '\n';
        const std::uint16_t callback_port = shard::listener_port(listener.get());
        const shard::Message registration = registration_message(options, callback_port, engine);
        if (!register_with_coordinator(options, registration, registration_tls))
        {
            return 0;
        }
        std::thread heartbeat_thread([&options, &registration, &registration_tls]
                                     { heartbeat_loop(options, registration, registration_tls); });

        WorkerState state{engine};
        std::mutex connections_mutex;
        std::vector<std::thread> connection_threads;
        std::mutex active_mutex;
        std::set<int> active_fds;

        const auto shutdown_connections = [&]()
        {
            {
                std::lock_guard lock(active_mutex);
                for (const int fd : active_fds)
                {
                    ::shutdown(fd, SHUT_RDWR);
                }
            }
            std::vector<std::thread> pending;
            {
                std::lock_guard lock(connections_mutex);
                pending.swap(connection_threads);
            }
            for (auto &thread : pending)
            {
                if (thread.joinable())
                {
                    thread.join();
                }
            }
        };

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
            {
                std::lock_guard lock(active_mutex);
                active_fds.insert(client.get());
            }
            {
                std::lock_guard lock(connections_mutex);
                connection_threads.emplace_back(
                    [&, client = std::move(client)]() mutable
                    {
                        const int fd = client.get();
                        try
                        {
                            shard::set_socket_timeouts(fd, options.timeout_seconds);
                            shard::TlsStream stream = callback_tls.accept(fd);
                            stream.verify_peer_identity("shard-coordinator");
                            serve_connection(stream, state);
                            std::cout << "[INFO] Request completed\n";
                        }
                        catch (const std::exception &error)
                        {
                            std::cerr << "[WARN] Request rejected: " << error.what() << '\n';
                        }
                        std::lock_guard lock(active_mutex);
                        active_fds.erase(fd);
                    });
            }
            if (options.once)
            {
                break;
            }
        } while (!stop_requested);
        stop_requested = 1;
        shutdown_connections();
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
