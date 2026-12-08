#include "common/network.hpp"
#include "common/partition.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "worker/inference.hpp"
#include "worker/options.hpp"
#include "worker/pipeline.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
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

bool sleep_stoppable(std::chrono::seconds duration)
{
    for (std::chrono::seconds elapsed{0}; elapsed < duration && !stop_requested; ++elapsed)
    {
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }
    return !stop_requested;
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
    explicit WorkerState(shard::InferenceEngine &inference_engine) : engine(&inference_engine)
    {
    }

    WorkerState(shard::PipelineModel &pipeline, const shard::WorkerOptions &worker_options)
        : pipeline_model(&pipeline), options(&worker_options)
    {
    }

    // Pre-create pipeline contexts so failover restore does not pay context
    // creation cost. The pool size follows --slots.
    void prepare_warm_pool()
    {
        if (pipeline_model == nullptr || options == nullptr)
        {
            return;
        }
        warm_limit = std::max<std::size_t>(1, options->slots);
        for (std::size_t index = 0; index < warm_limit; ++index)
        {
            warm.push_back(make_engine());
        }
        std::cout << "[INFO] warm pipeline contexts: " << warm.size() << '\n';
    }

    std::unique_ptr<shard::PipelineEngine> acquire_engine()
    {
        {
            std::lock_guard lock(warm_mutex);
            if (!warm.empty())
            {
                std::unique_ptr<shard::PipelineEngine> engine = std::move(warm.back());
                warm.pop_back();
                return engine;
            }
        }
        return make_engine();
    }

    void release_engine(std::unique_ptr<shard::PipelineEngine> engine)
    {
        if (!engine)
        {
            return;
        }
        engine->reset();
        std::lock_guard lock(warm_mutex);
        if (warm.size() < warm_limit)
        {
            warm.push_back(std::move(engine));
        }
    }

    shard::InferenceEngine *engine = nullptr;
    shard::PipelineModel *pipeline_model = nullptr;
    const shard::WorkerOptions *options = nullptr;
    CancelRegistry cancels;

private:
    std::unique_ptr<shard::PipelineEngine> make_engine() const
    {
        return std::make_unique<shard::PipelineEngine>(*pipeline_model,
                                                       options->context_size,
                                                       options->threads,
                                                       options->layers.first,
                                                       options->layers.last);
    }

    std::size_t warm_limit = 1;
    std::mutex warm_mutex;
    std::vector<std::unique_ptr<shard::PipelineEngine>> warm;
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
        (void)state.engine->generate(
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

std::uint32_t pipeline_chunk_tokens(std::uint32_t n_embd)
{
    const std::size_t per_token =
        sizeof(float) * static_cast<std::size_t>(n_embd) + sizeof(std::int32_t);
    if (per_token == 0)
    {
        return 1;
    }
    const std::size_t fit =
        (static_cast<std::size_t>(shard::kMaxPayloadSize) - 3 * sizeof(std::uint32_t) - 1) /
        per_token;
    return static_cast<std::uint32_t>(std::max<std::size_t>(1, std::min<std::size_t>(32, fit)));
}

void send_activation_chunks(shard::ByteStream &stream,
                            const shard::PipelineActivation &activation,
                            std::uint32_t request_id)
{
    if (activation.n_tokens == 0)
    {
        return;
    }
    const std::uint32_t chunk = pipeline_chunk_tokens(activation.n_embd);
    for (std::uint32_t offset = 0; offset < activation.n_tokens; offset += chunk)
    {
        const std::uint32_t count = std::min(chunk, activation.n_tokens - offset);
        shard::PipelineActivation part;
        part.request_id = request_id;
        part.n_tokens = count;
        part.n_embd = activation.n_embd;
        part.final_chunk = activation.final_chunk && (offset + count == activation.n_tokens);
        part.positions.assign(activation.positions.begin() + offset,
                              activation.positions.begin() + offset + count);
        const std::size_t base = static_cast<std::size_t>(offset) * activation.n_embd;
        const std::size_t elements = static_cast<std::size_t>(count) * activation.n_embd;
        part.data.assign(activation.data.begin() + base, activation.data.begin() + base + elements);
        shard::send_message(stream, shard::make_pipeline_activation(part));
    }
}

void send_pipeline_output(shard::ByteStream &stream,
                          std::uint32_t request_id,
                          int token,
                          bool final,
                          bool cancelled,
                          std::string text)
{
    shard::PipelineOutput output;
    output.request_id = request_id;
    output.token = token;
    output.final = final;
    output.cancelled = cancelled;
    output.text = std::move(text);
    shard::send_message(stream, shard::make_pipeline_output(output));
}

// KV state can exceed one frame, so split it into bounded chunks.
void send_state_chunks(shard::ByteStream &stream,
                       std::uint32_t request_id,
                       std::uint32_t checkpoint_id,
                       std::uint32_t position,
                       const std::vector<std::uint8_t> &state)
{
    constexpr std::size_t kChunkSize = 256 * 1024;
    for (std::size_t offset = 0; offset < state.size(); offset += kChunkSize)
    {
        const std::size_t count = std::min(kChunkSize, state.size() - offset);
        shard::PipelineState chunk;
        chunk.request_id = request_id;
        chunk.checkpoint_id = checkpoint_id;
        chunk.position = position;
        chunk.total_size = static_cast<std::uint32_t>(state.size());
        chunk.offset = static_cast<std::uint32_t>(offset);
        chunk.final = offset + count == state.size();
        chunk.data.assign(state.begin() + offset, state.begin() + offset + count);
        shard::send_message(stream, shard::make_pipeline_state(chunk));
    }
}

void serve_pipeline_connection(shard::ByteStream &stream, WorkerState &state)
{
    if (state.pipeline_model == nullptr || state.options == nullptr)
    {
        throw std::runtime_error("pipeline worker is not configured");
    }

    std::unique_ptr<shard::PipelineEngine> engine;
    std::uint32_t request_id = 0;
    std::uint32_t max_tokens = 0;
    std::uint32_t generated = 0;
    std::string pending_text;
    std::vector<std::uint8_t> restore_buffer;
    std::uint32_t restore_checkpoint = 0;
    std::uint32_t restore_position = 0;

    struct EngineRecycler
    {
        WorkerState &state;
        std::unique_ptr<shard::PipelineEngine> &engine;
        ~EngineRecycler()
        {
            if (engine)
            {
                state.release_engine(std::move(engine));
            }
        }
    } recycler{state, engine};

    const auto new_engine = [&]()
    {
        if (engine)
        {
            state.release_engine(std::move(engine));
        }
        engine = state.acquire_engine();
    };

    const auto complete_text = [&pending_text](std::string piece)
    {
        pending_text += piece;
        if (shard::is_valid_utf8(pending_text))
        {
            std::string text = std::move(pending_text);
            pending_text.clear();
            return text;
        }
        for (std::size_t trim = 1; trim <= 3 && trim < pending_text.size(); ++trim)
        {
            std::string candidate = pending_text.substr(0, pending_text.size() - trim);
            if (shard::is_valid_utf8(candidate))
            {
                pending_text.erase(0, candidate.size());
                return candidate;
            }
        }
        return std::string{};
    };

    const auto finish_text = [&]()
    {
        if (shard::is_valid_utf8(pending_text))
        {
            std::string text = std::move(pending_text);
            pending_text.clear();
            return text;
        }
        pending_text.clear();
        return std::string{};
    };

    const auto finish = [&](int token, bool force_final)
    {
        const bool eog = engine->is_eog(token);
        ++generated;
        const bool final = force_final || eog || generated >= max_tokens;
        std::string text = eog ? finish_text() : complete_text(engine->token_text(token));
        if (final)
        {
            text += finish_text();
        }
        send_pipeline_output(stream, request_id, token, final, false, std::move(text));
        return final;
    };

    while (true)
    {
        const shard::Message message = shard::receive_message(stream);
        try
        {
            if (message.type == shard::MessageType::PipelineSetup)
            {
                const shard::PipelineSetup setup = shard::parse_pipeline_setup(message);
                request_id = setup.request_id;
                max_tokens = setup.max_tokens;
                generated = 0;
                pending_text.clear();
                restore_buffer.clear();
                new_engine();
                if (!engine->is_first())
                {
                    shard::send_message(stream, shard::make_pipeline_ready(request_id));
                    continue;
                }
                shard::PipelineActivation activation =
                    engine->prefill(setup.prompt, setup.prefix_tokens);
                activation.request_id = request_id;
                activation.final_chunk = true;
                if (engine->is_last())
                {
                    if (finish(engine->sample(), false))
                    {
                        return;
                    }
                }
                else
                {
                    send_activation_chunks(stream, activation, request_id);
                }
            }
            else if (message.type == shard::MessageType::PipelineRestorePrepare)
            {
                request_id = shard::parse_pipeline_restore_prepare(message);
                max_tokens = shard::kMaxGenerationTokens;
                generated = 0;
                pending_text.clear();
                restore_buffer.clear();
                restore_checkpoint = 0;
                restore_position = 0;
                new_engine();
                shard::send_message(stream, shard::make_pipeline_ready(request_id));
            }
            else if (message.type == shard::MessageType::PipelineCheckpoint)
            {
                const shard::PipelineCheckpoint checkpoint =
                    shard::parse_pipeline_checkpoint(message);
                if (!engine || checkpoint.request_id != request_id)
                {
                    throw std::runtime_error("pipeline checkpoint without an active session");
                }
                const std::vector<std::uint8_t> state = engine->save_state();
                send_state_chunks(stream,
                                  checkpoint.request_id,
                                  checkpoint.checkpoint_id,
                                  static_cast<std::uint32_t>(engine->position()),
                                  state);
            }
            else if (message.type == shard::MessageType::PipelineRestore)
            {
                const shard::PipelineState frame = shard::parse_pipeline_restore(message);
                if (!engine || frame.request_id != request_id)
                {
                    throw std::runtime_error("pipeline restore without an active session");
                }
                if (frame.checkpoint_id != restore_checkpoint)
                {
                    restore_buffer.clear();
                    restore_checkpoint = frame.checkpoint_id;
                    restore_position = frame.position;
                }
                if (frame.offset != restore_buffer.size() || frame.position != restore_position)
                {
                    throw std::runtime_error("pipeline restore chunk is out of order");
                }
                restore_buffer.insert(restore_buffer.end(), frame.data.begin(), frame.data.end());
                if (frame.final)
                {
                    if (restore_buffer.size() != frame.total_size)
                    {
                        throw std::runtime_error("pipeline restore state is incomplete");
                    }
                    engine->restore_state(restore_buffer, static_cast<int>(frame.position));
                    restore_buffer.clear();
                    restore_checkpoint = 0;
                    shard::send_message(stream, shard::make_pipeline_ready(request_id));
                }
            }
            else if (message.type == shard::MessageType::PipelineActivation)
            {
                if (!engine)
                {
                    throw std::runtime_error("pipeline activation arrived before setup");
                }
                const shard::PipelineActivation input = shard::parse_pipeline_activation(message);
                if (input.request_id != request_id)
                {
                    throw std::runtime_error("pipeline activation request id mismatch");
                }
                shard::PipelineActivation output = engine->decode_activation(input);
                if (engine->is_last())
                {
                    if (!input.final_chunk)
                    {
                        shard::send_message(stream, shard::make_pipeline_ready(request_id));
                        continue;
                    }
                    if (finish(engine->sample(), false))
                    {
                        return;
                    }
                }
                else
                {
                    output.request_id = request_id;
                    output.final_chunk = input.final_chunk;
                    send_activation_chunks(stream, output, request_id);
                }
            }
            else if (message.type == shard::MessageType::PipelineToken)
            {
                if (!engine || !engine->is_first())
                {
                    throw std::runtime_error("pipeline token arrived at a non-first stage");
                }
                const shard::PipelineToken token = shard::parse_pipeline_token(message);
                if (token.request_id != request_id)
                {
                    throw std::runtime_error("pipeline token request id mismatch");
                }
                shard::PipelineActivation output = engine->decode_token(token.token);
                if (engine->is_last())
                {
                    if (finish(engine->sample(), false))
                    {
                        return;
                    }
                }
                else
                {
                    output.request_id = request_id;
                    output.final_chunk = true;
                    send_activation_chunks(stream, output, request_id);
                }
            }
            else if (message.type == shard::MessageType::PipelineCancel)
            {
                (void)shard::parse_pipeline_cancel(message);
                return;
            }
            else
            {
                throw std::runtime_error("unexpected pipeline message");
            }
        }
        catch (const std::exception &error)
        {
            send_error(stream, error.what());
            throw;
        }
    }
}

void serve_connection(shard::ByteStream &stream, WorkerState &state)
{
    if (state.pipeline_model != nullptr)
    {
        serve_pipeline_connection(stream, state);
        return;
    }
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
            state.engine->checkpoints().save(checkpoint, {});
            shard::send_message(
                stream,
                shard::make_text_message(shard::MessageType::InferResponse, "checkpoint stored"));
            return;
        }
        if (message.type == shard::MessageType::ResumeRequest)
        {
            const shard::CacheCheckpoint checkpoint = shard::parse_resume_request(message);
            if (!state.engine->checkpoints().prompt_for(checkpoint).has_value())
            {
                throw std::runtime_error("no matching KV checkpoint for resume");
            }
            shard::send_message(stream,
                                shard::make_text_message(
                                    shard::MessageType::InferResponse,
                                    "resumed stage " + std::to_string(checkpoint.stage) + " at " +
                                        std::to_string(checkpoint.tokens) + " tokens"));
            return;
        }
        if (message.type == shard::MessageType::InferStream)
        {
            serve_stream(stream, state, shard::parse_infer_stream(message));
            return;
        }
        const shard::InferRequest request = shard::parse_infer_request(message);
        const std::string output = state.engine->generate(request.prompt, request.max_tokens);
        shard::send_message(stream,
                            shard::make_text_message(shard::MessageType::InferResponse, output));
    }
    catch (const std::exception &error)
    {
        send_error(stream, error.what());
        throw;
    }
}

// Stable content fingerprint used to reject mismatched pipeline stages.
std::uint64_t model_fingerprint(const std::string &path)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
    {
        throw std::runtime_error("could not hash model: " + path);
    }
    std::uint64_t hash = 1469598103934665603ULL;
    char buffer[1 << 20];
    while (input)
    {
        input.read(buffer, sizeof(buffer));
        const std::streamsize count = input.gcount();
        for (std::streamsize index = 0; index < count; ++index)
        {
            hash ^= static_cast<unsigned char>(buffer[index]);
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

shard::Message registration_message(const shard::WorkerOptions &options,
                                    std::uint16_t callback_port,
                                    std::uint32_t context_size)
{
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = static_cast<std::uint16_t>(options.model_layers > 0 ? 1 : options.slots);
    capabilities.context_size = context_size;
    capabilities.max_tokens = static_cast<std::uint16_t>(shard::kMaxGenerationTokens);
    capabilities.streaming = true;
    capabilities.model = model_display_name(options.model_path);
    if (options.model_layers > 0)
    {
        capabilities.partitioning = true;
        capabilities.model_layers = options.model_layers;
        capabilities.first_layer = options.layers.first;
        capabilities.last_layer = options.layers.last;
        capabilities.pipeline_protocol_version = shard::kPipelineProtocolVersion;
        capabilities.state_format_version = shard::kStateFormatVersion;
        capabilities.model_hash = model_fingerprint(options.model_path);
        if (options.layers.first == 0)
        {
            capabilities.pipeline_role |= shard::kPipelineRoleFirst;
        }
        if (options.layers.last + 1 == options.model_layers)
        {
            capabilities.pipeline_role |= shard::kPipelineRoleLast;
        }
    }
    return shard::make_worker_registration(callback_port, capabilities);
}

bool register_with_coordinator(const shard::WorkerOptions &options,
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

void heartbeat_loop(const shard::WorkerOptions &options,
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
        std::signal(SIGPIPE, SIG_IGN);
        const shard::WorkerOptions options = shard::parse_worker_options(argc, argv);

        struct sigaction action{};
        action.sa_handler = handle_signal;
        sigemptyset(&action.sa_mask);
        action.sa_flags = 0;
        sigaction(SIGINT, &action, nullptr);
        sigaction(SIGTERM, &action, nullptr);

        std::cout << "[INFO] Loading model " << options.model_path << '\n';
        std::unique_ptr<shard::InferenceEngine> engine;
        std::unique_ptr<shard::PipelineModel> pipeline_model;
        std::uint32_t context_size = options.context_size;
        std::uint32_t slots = options.slots;
        if (options.model_layers > 0)
        {
            pipeline_model = std::make_unique<shard::PipelineModel>(
                options.model_path, options.gpu_layers, options.layers.first, options.layers.last);
            if (pipeline_model->n_layer() != static_cast<int>(options.model_layers))
            {
                throw std::runtime_error("model has " + std::to_string(pipeline_model->n_layer()) +
                                         " layers but --model-layers is " +
                                         std::to_string(options.model_layers));
            }
            context_size = static_cast<std::uint32_t>(pipeline_model->n_ctx_train());
            slots = 1;
        }
        else
        {
            engine = std::make_unique<shard::InferenceEngine>(options.model_path,
                                                              options.context_size,
                                                              options.threads,
                                                              options.slots,
                                                              options.gpu_layers);
            context_size = engine->context_size();
            slots = engine->slot_count();
        }
        std::cout << "[INFO] Model loaded (context " << context_size << ", slots " << slots
                  << ", gpu layers "
                  << (options.gpu_layers < 0 ? std::string("all")
                                             : std::to_string(options.gpu_layers))
                  << ")\n";
        shard::TlsContext callback_tls(shard::TlsRole::Server, options.tls);
        shard::TlsContext registration_tls(shard::TlsRole::Client, options.tls);
        shard::UniqueFd listener = shard::create_tcp_listener(options.listen);
        std::cout << "[INFO] Listening on " << shard::format_endpoint(options.listen) << '\n';
        const std::uint16_t callback_port = shard::listener_port(listener.get());
        const shard::Message registration =
            registration_message(options, callback_port, context_size);
        if (!register_with_coordinator(options, registration, registration_tls))
        {
            return 0;
        }
        std::thread heartbeat_thread([&options, &registration, &registration_tls]
                                     { heartbeat_loop(options, registration, registration_tls); });

        WorkerState state = pipeline_model != nullptr ? WorkerState(*pipeline_model, options)
                                                      : WorkerState(*engine);
        state.prepare_warm_pool();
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
