#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "coordinator/pipeline_jobs.hpp"
#include "coordinator/registration.hpp"
#include "coordinator/registry.hpp"
#include "coordinator/scheduler.hpp"
#include "coordinator/session_journal.hpp"

#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#include <thread>
#include <utility>
#include <vector>

namespace
{

struct Options
{
    shard::Endpoint listen{"0.0.0.0", 9000};
    shard::TlsCredentials tls;
    int timeout_seconds = 300;
    int connect_timeout_seconds = 10;
    int lease_seconds = 0;
    int retries = 1;
    std::size_t job_history = 1000;
    std::size_t queue_limit = 64;
    std::string session_journal;
    std::string ha_lock;
    bool standby = false;
    bool pipeline_only = false;
    enum class ExecutionMode
    {
        Pipeline,
        Worker,
    };
    ExecutionMode execution = ExecutionMode::Pipeline;
    std::uint32_t pipeline_layers = 0;
};

std::mutex output_mutex;
// Serialize standby promotion so concurrent batch sessions do not restore onto
// the same standby at the same time.
std::mutex pipeline_recovery_mutex;
std::unique_ptr<shard::SessionJournal> session_journal;
volatile std::sig_atomic_t stop_requested = 0;

void handle_stop(int)
{
    stop_requested = 1;
}

// The active coordinator holds an exclusive flock for its lifetime. A standby
// blocks until the kernel releases it, then takes over the same lock.
std::optional<shard::UniqueFd> acquire_ha_lock(const std::string &path, bool standby)
{
    const int fd = ::open(path.c_str(), O_CREAT | O_RDWR, 0600);
    if (fd < 0)
    {
        throw std::runtime_error("could not open HA lock file: " + path);
    }
    shard::UniqueFd lock(fd);
    bool announced = false;
    while (!stop_requested)
    {
        if (::flock(fd, LOCK_EX | LOCK_NB) == 0)
        {
            return std::optional<shard::UniqueFd>(std::move(lock));
        }
        if (errno != EWOULDBLOCK)
        {
            throw std::runtime_error("could not lock HA file: " +
                                     std::string(std::strerror(errno)));
        }
        if (!standby)
        {
            throw std::runtime_error("another coordinator holds the HA lock");
        }
        if (!announced)
        {
            std::cout << "[INFO] standby waiting for the active coordinator\n";
            announced = true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
    return std::nullopt;
}

void sleep_stoppable(std::chrono::milliseconds duration, const std::atomic_bool &stop)
{
    constexpr auto step = std::chrono::milliseconds(100);
    for (auto elapsed = std::chrono::milliseconds{0}; elapsed < duration && !stop.load();
         elapsed += step)
    {
        const auto remaining = duration - elapsed;
        std::this_thread::sleep_for(remaining < step ? remaining : step);
    }
}

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " [--listen HOST:PORT] [--timeout SECONDS] [--connect-timeout SECONDS]"
           " [--lease SECONDS] [--retries N] [--job-history N] [--queue-limit N]"
           " [--session-journal FILE]"
           " [--ha-lock FILE] [--standby] [--pipeline-only]"
           " [--execution pipeline|worker] [--pipeline-layers N]"
           " --cert FILE --key FILE --ca FILE\n";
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
    for (int index = 1; index < argc; ++index)
    {
        const std::string_view argument = argv[index];
        if (argument == "--help" || argument == "-h")
        {
            usage(argv[0], 0);
        }
        if (argument == "--standby")
        {
            options.standby = true;
            continue;
        }
        if (argument == "--pipeline-only")
        {
            options.pipeline_only = true;
            options.execution = Options::ExecutionMode::Pipeline;
            continue;
        }
        if (index + 1 >= argc)
        {
            throw std::invalid_argument(std::string(argument) + " requires a value");
        }
        const std::string_view value = argv[++index];
        if (argument == "--listen")
        {
            options.listen = shard::parse_endpoint(value);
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
        else if (argument == "--connect-timeout")
        {
            const auto parsed = parse_number(value, "connect timeout");
            if (parsed == 0 || parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("connect timeout must be a positive number of seconds");
            }
            options.connect_timeout_seconds = static_cast<int>(parsed);
        }
        else if (argument == "--lease")
        {
            const auto parsed = parse_number(value, "lease");
            if (parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("lease is too large");
            }
            options.lease_seconds = static_cast<int>(parsed);
        }
        else if (argument == "--retries")
        {
            const auto parsed = parse_number(value, "retries");
            if (parsed > static_cast<unsigned long>(std::numeric_limits<int>::max()))
            {
                throw std::invalid_argument("retries is too large");
            }
            options.retries = static_cast<int>(parsed);
        }
        else if (argument == "--job-history")
        {
            const auto parsed = parse_number(value, "job history");
            if (parsed == 0)
            {
                throw std::invalid_argument("job history must be a positive number");
            }
            options.job_history = static_cast<std::size_t>(parsed);
        }
        else if (argument == "--queue-limit")
        {
            const auto parsed = parse_number(value, "queue limit");
            if (parsed == 0)
            {
                throw std::invalid_argument("queue limit must be a positive number");
            }
            options.queue_limit = static_cast<std::size_t>(parsed);
        }
        else if (argument == "--session-journal")
        {
            options.session_journal = value;
        }
        else if (argument == "--ha-lock")
        {
            options.ha_lock = value;
        }
        else if (argument == "--execution")
        {
            if (value == "pipeline")
            {
                options.execution = Options::ExecutionMode::Pipeline;
            }
            else if (value == "worker")
            {
                options.execution = Options::ExecutionMode::Worker;
            }
            else
            {
                throw std::invalid_argument("--execution must be pipeline or worker");
            }
        }
        else if (argument == "--pipeline-layers")
        {
            const auto parsed = parse_number(value, "pipeline layers");
            if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max())
            {
                throw std::invalid_argument(
                    "pipeline layers must be a positive 32-bit value");
            }
            options.pipeline_layers = static_cast<std::uint32_t>(parsed);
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
    if (options.tls.certificate.empty() || options.tls.private_key.empty() ||
        options.tls.certificate_authority.empty())
    {
        throw std::invalid_argument("--cert, --key, and --ca are required");
    }
    if (options.standby && (options.ha_lock.empty() || options.session_journal.empty()))
    {
        throw std::invalid_argument(
            "--standby requires --ha-lock and --session-journal");
    }
    if (options.pipeline_only && options.execution == Options::ExecutionMode::Worker)
    {
        throw std::invalid_argument(
            "--pipeline-only cannot be combined with --execution worker");
    }
    return options;
}

void registration_loop(int listener_fd,
                       const shard::TlsContext &tls,
                       shard::WorkerRegistry &registry,
                       std::atomic_bool &stop,
                       int timeout_seconds)
{
    while (!stop.load())
    {
        shard::UniqueFd client(::accept(listener_fd, nullptr, nullptr));
        if (!client)
        {
            if (stop.load())
            {
                return;
            }
            std::lock_guard lock(output_mutex);
            std::cerr << "\n[WARN] Registration accept failed: " << std::strerror(errno) << '\n';
            continue;
        }
        try
        {
            shard::set_socket_timeouts(client.get(), timeout_seconds);
            const shard::HandledRegistration registration =
                shard::handle_worker_registration(client.get(), tls, registry);
            std::lock_guard lock(output_mutex);
            std::cout << "\n[INFO] "
                      << (registration.result == shard::RegistrationResult::Added ? "Registered "
                                                                                  : "Refreshed ")
                      << registration.worker.identity << " at "
                      << shard::format_endpoint(registration.worker.endpoint) << '\n';
        }
        catch (const std::exception &error)
        {
            std::lock_guard lock(output_mutex);
            std::cerr << "\n[WARN] Registration rejected: " << error.what() << '\n';
        }
    }
}

void maintenance_loop(shard::WorkerRegistry &registry,
                      std::chrono::seconds lease,
                      std::atomic_bool &stop)
{
    constexpr auto check_interval = std::chrono::milliseconds(500);
    while (!stop.load())
    {
        sleep_stoppable(check_interval, stop);
        if (stop.load())
        {
            return;
        }
        for (const auto &worker : registry.prune_expired(lease))
        {
            std::lock_guard lock(output_mutex);
            std::cout << "\n[INFO] Pruned stale worker " << worker.identity << '\n';
        }
    }
}

// Only pre-request work is wrapped here. Once the inference request has been
// written, failures stay as their original error types and are not retried.
shard::TlsStream connect_worker(const shard::WorkerRecord &worker,
                                const shard::TlsContext &tls,
                                int connect_timeout_seconds,
                                int io_timeout_seconds)
{
    try
    {
        shard::UniqueFd socket =
            shard::connect_tcp(worker.endpoint, connect_timeout_seconds, io_timeout_seconds);
        shard::TlsStream stream = tls.connect(socket.get());
        stream.verify_peer_fingerprint(worker.fingerprint);
        return stream;
    }
    catch (const shard::WorkerUnavailable &)
    {
        throw;
    }
    catch (const std::exception &error)
    {
        throw shard::WorkerUnavailable("worker " + worker.identity +
                                       " unavailable: " + error.what());
    }
}

void print_help(bool include_legacy)
{
    std::cout << "Commands (primary path: pipeline):\n"
                 "  workers                 List registered workers\n"
                 "  topology LAYERS [MODEL] Show pipeline stages and standbys\n"
                 "  infer MAX_TOKENS PROMPT Run a pipeline inference job\n"
                 "  stream MAX_TOKENS PROMPT Stream a pipeline inference job\n"
                 "  pipeline LAYERS MAX_TOKENS PROMPT\n"
                 "                          Run a synchronous pipeline request\n"
                 "  pipeline-batch COUNT LAYERS MAX_TOKENS PROMPT[;PROMPT...]\n"
                 "                          Run concurrent pipeline requests\n"
                 "  sessions                List interrupted pipeline sessions\n"
                 "  resume SESSION_ID       Resume an interrupted pipeline session\n"
                 "  stats                   Show job latency and status totals\n"
                 "  jobs                    Show inference jobs and results\n"
                 "  cancel JOB_ID           Cancel a queued or running job\n"
                 "  help [legacy]           Show help, or hidden legacy commands\n"
                 "  quit                    Stop the coordinator\n";
    if (include_legacy)
    {
        std::cout << "Legacy commands:\n"
                     "  plan LAYERS [MODEL]     Show the partition plan\n"
                     "  partition LAYERS MAX_TOKENS PROMPT\n"
                     "                          Run text-based simulated stages\n"
                     "  hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]\n"
                     "                          Run text-based hybrid replicas\n";
    }
}

void list_workers(const shard::WorkerRegistry &registry)
{
    const auto workers = registry.workers();
    if (workers.empty())
    {
        std::cout << "No workers registered\n";
        return;
    }
    for (const auto &worker : workers)
    {
        std::cout << worker.identity << "  " << shard::format_endpoint(worker.endpoint) << "  "
                  << (worker.has_free_slot() ? "ready" : "busy") << "  active "
                  << worker.active_jobs << '/' << worker.capacity() << "  age "
                  << shard::worker_age(worker).count() << "s";
        if (!worker.capabilities.model.empty())
        {
            std::cout << "  model " << worker.capabilities.model;
        }
        if (worker.capabilities.partitioning)
        {
            std::cout << "  layers " << worker.capabilities.first_layer << '-'
                      << worker.capabilities.last_layer << '/'
                      << worker.capabilities.model_layers << "  partition";
        }
        std::cout << "  context " << worker.capabilities.context_size << "  slots "
                  << worker.capabilities.slots << "  "
                  << (worker.capabilities.streaming ? "streaming" : "batch-only") << '\n';
    }
}

void show_partition_plan(std::string_view arguments, const shard::WorkerRegistry &registry)
{
    std::istringstream input{std::string(arguments)};
    std::string layer_text;
    input >> layer_text;
    std::string model;
    std::getline(input >> std::ws, model);
    if (layer_text.empty())
    {
        throw std::invalid_argument("usage: plan LAYERS [MODEL]");
    }
    const unsigned long parsed = parse_number(layer_text, "layers");
    if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    const shard::PartitionPlan plan =
        registry.partition_plan(static_cast<std::uint32_t>(parsed), model);
    std::cout << shard::format_partition_plan(plan) << '\n';
}

void show_pipeline_topology(std::string_view arguments,
                            const shard::WorkerRegistry &registry)
{
    std::istringstream input{std::string(arguments)};
    std::string layer_text;
    input >> layer_text;
    std::string model;
    std::getline(input >> std::ws, model);
    if (layer_text.empty())
    {
        throw std::invalid_argument("usage: topology LAYERS [MODEL]");
    }
    const unsigned long parsed = parse_number(layer_text, "layers");
    if (parsed == 0 || parsed > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    const shard::PipelineTopology topology =
        registry.pipeline_topology(static_cast<std::uint32_t>(parsed), model);
    std::cout << topology.stages.size() << " stages, "
              << topology.total_layers << " layers\n";
    for (std::size_t index = 0; index < topology.stages.size(); ++index)
    {
        const auto &stage = topology.stages[index];
        std::cout << "  stage " << index << " layers " << stage.layers.first << '-'
                  << stage.layers.last << "  active " << stage.replicas.front().identity;
        if (stage.replicas.size() > 1)
        {
            std::cout << "  standby";
            for (std::size_t replica = 1; replica < stage.replicas.size(); ++replica)
            {
                std::cout << ' ' << stage.replicas[replica].identity;
            }
        }
        std::cout << '\n';
    }
}

void run_partition(std::string_view arguments, shard::PipelineScheduler &pipeline,
                   const shard::WorkerRegistry &registry)
{
    std::istringstream input{std::string(arguments)};
    std::string layer_text;
    std::string token_text;
    input >> layer_text >> token_text;
    std::string prompt;
    std::getline(input >> std::ws, prompt);
    if (layer_text.empty() || token_text.empty() || prompt.empty())
    {
        throw std::invalid_argument("usage: partition LAYERS MAX_TOKENS PROMPT");
    }
    const unsigned long layers = parse_number(layer_text, "layers");
    const unsigned long tokens = parse_number(token_text, "max tokens");
    if (layers == 0 || layers > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    if (tokens == 0 || tokens > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    const shard::PartitionPlan plan =
        registry.partition_plan(static_cast<std::uint32_t>(layers));
    const shard::PipelineResult result =
        pipeline.run_recovering(plan, prompt, static_cast<std::uint32_t>(tokens));
    for (const auto &stage : result.stages)
    {
        std::cout << stage.worker << ": " << stage.output << '\n';
    }
    std::cout << "Pipeline revision " << result.revision;
    if (!result.recovered.empty())
    {
        std::cout << " recovered";
        for (const auto &worker : result.recovered)
        {
            std::cout << ' ' << worker;
        }
    }
    std::cout << "\nPipeline response:\n" << result.text << '\n';
}

shard::Message receive_pipeline_message(shard::ByteStream &stream)
{
    shard::Message message = shard::receive_message(stream);
    if (message.type == shard::MessageType::Error)
    {
        throw std::runtime_error(shard::parse_text_message(message));
    }
    return message;
}

// Identifies the stage whose connection failed so the session can promote a
// standby replica.
struct PipelineStageError : std::runtime_error
{
    PipelineStageError(std::size_t index, std::string message)
        : std::runtime_error(std::move(message)), stage(index)
    {
    }
    std::size_t stage;
};

// KV state and the generated token that is not represented by that state yet.
struct PipelineSnapshot
{
    std::uint32_t id = 0;
    std::uint32_t replay_index = 0;
    std::uint32_t position = 0;
    std::vector<std::vector<std::uint8_t>> states;
};

PipelineSnapshot capture_checkpoint(
    const std::vector<std::unique_ptr<shard::TlsStream>> &streams,
    std::uint32_t request_id,
    std::uint32_t checkpoint_id,
    std::uint32_t replay_index)
{
    PipelineSnapshot snapshot;
    snapshot.id = checkpoint_id;
    snapshot.replay_index = replay_index;
    snapshot.states.resize(streams.size());
    for (std::size_t stage = 0; stage < streams.size(); ++stage)
    {
        try
        {
            shard::send_message(
                *streams[stage],
                shard::make_pipeline_checkpoint({request_id, checkpoint_id}));
        }
        catch (const std::exception &error)
        {
            throw PipelineStageError(stage, error.what());
        }
        std::vector<std::uint8_t> state;
        std::uint32_t position = 0;
        std::uint32_t total_size = 0;
        while (true)
        {
            shard::Message response;
            try
            {
                response = receive_pipeline_message(*streams[stage]);
            }
            catch (const std::exception &error)
            {
                throw PipelineStageError(stage, error.what());
            }
            try
            {
                const shard::PipelineState frame =
                    shard::parse_pipeline_state(response);
                if (frame.request_id != request_id ||
                    frame.checkpoint_id != checkpoint_id ||
                    frame.offset != state.size())
                {
                    throw std::runtime_error("pipeline checkpoint frame mismatch");
                }
                if (state.empty())
                {
                    position = frame.position;
                }
                else if (frame.position != position)
                {
                    throw std::runtime_error("pipeline checkpoint position changed");
                }
                state.insert(state.end(), frame.data.begin(), frame.data.end());
                total_size = frame.total_size;
                if (frame.final)
                {
                    break;
                }
            }
            catch (const std::exception &error)
            {
                throw PipelineStageError(stage, error.what());
            }
        }
        if (state.size() != total_size)
        {
            throw PipelineStageError(stage, "pipeline checkpoint is incomplete");
        }
        if (stage > 0 && position != snapshot.position)
        {
            throw PipelineStageError(stage, "pipeline checkpoint positions differ");
        }
        snapshot.position = position;
        snapshot.states[stage] = std::move(state);
    }
    return snapshot;
}

void restore_checkpoint(const std::vector<std::unique_ptr<shard::TlsStream>> &streams,
                        std::uint32_t request_id,
                        const PipelineSnapshot &snapshot)
{
    for (std::size_t stage = 0; stage < streams.size(); ++stage)
    {
        try
        {
            shard::send_message(*streams[stage],
                                shard::make_pipeline_restore_prepare(request_id));
            const shard::Message response = receive_pipeline_message(*streams[stage]);
            if (response.type != shard::MessageType::PipelineReady ||
                shard::parse_pipeline_ready(response) != request_id)
            {
                throw std::runtime_error("stage did not prepare for restore");
            }
        }
        catch (const std::exception &error)
        {
            throw PipelineStageError(stage, error.what());
        }
    }
    for (std::size_t stage = 0; stage < streams.size(); ++stage)
    {
        const std::vector<std::uint8_t> &state = snapshot.states[stage];
        for (std::size_t offset = 0; offset < state.size(); offset += 256 * 1024)
        {
            const std::size_t count = std::min<std::size_t>(256 * 1024, state.size() - offset);
            shard::PipelineState frame;
            frame.request_id = request_id;
            frame.checkpoint_id = snapshot.id;
            frame.position = snapshot.position;
            frame.total_size = static_cast<std::uint32_t>(state.size());
            frame.offset = static_cast<std::uint32_t>(offset);
            frame.final = offset + count == state.size();
            frame.data.assign(state.begin() + offset, state.begin() + offset + count);
            try
            {
                shard::send_message(*streams[stage],
                                    shard::make_pipeline_restore(frame));
                if (frame.final)
                {
                    const shard::Message response =
                        receive_pipeline_message(*streams[stage]);
                    if (response.type != shard::MessageType::PipelineReady ||
                        shard::parse_pipeline_ready(response) != request_id)
                    {
                        throw std::runtime_error("stage did not restore state");
                    }
                }
            }
            catch (const std::exception &error)
            {
                throw PipelineStageError(stage, error.what());
            }
        }
    }
}

std::optional<shard::PipelineOutput> forward_pipeline_activation(
    const std::vector<std::unique_ptr<shard::TlsStream>> &streams,
    std::size_t stage,
    const shard::PipelineActivation &activation)
{
    if (stage >= streams.size())
    {
        throw std::runtime_error("pipeline activation has no destination stage");
    }
    try
    {
        shard::send_message(*streams[stage], shard::make_pipeline_activation(activation));
    }
    catch (const std::exception &error)
    {
        throw PipelineStageError(stage, error.what());
    }
    shard::Message response;
    try
    {
        response = receive_pipeline_message(*streams[stage]);
    }
    catch (const std::exception &error)
    {
        throw PipelineStageError(stage, error.what());
    }
    const bool last_stage = stage + 1 == streams.size();
    try
    {
        if (response.type == shard::MessageType::PipelineActivation)
        {
            if (last_stage)
            {
                throw std::runtime_error("last pipeline stage returned hidden states");
            }
            return forward_pipeline_activation(
                streams, stage + 1, shard::parse_pipeline_activation(response));
        }
        if (response.type == shard::MessageType::PipelineOutput)
        {
            if (!last_stage)
            {
                throw std::runtime_error("non-last pipeline stage returned text");
            }
            return shard::parse_pipeline_output(response);
        }
        if (response.type == shard::MessageType::PipelineReady)
        {
            if (!last_stage)
            {
                throw std::runtime_error("pipeline stage acknowledged without hidden states");
            }
            (void)shard::parse_pipeline_ready(response);
            return std::nullopt;
        }
        throw std::runtime_error("unexpected pipeline stage response");
    }
    catch (const PipelineStageError &)
    {
        throw;
    }
    catch (const std::exception &error)
    {
        throw PipelineStageError(stage, error.what());
    }
}

std::string execute_pipeline(std::string_view prompt,
                             std::uint32_t layers,
                             std::uint32_t tokens,
                             const shard::WorkerRegistry &registry,
                             const shard::TlsContext &tls,
                             const Options &options,
                             std::uint32_t request_id,
                             const std::vector<std::int32_t> &initial_tokens = {},
                             const std::function<void(std::int32_t)> &on_token = {},
                             const std::function<void(std::string_view)> &on_text = {},
                             const std::shared_ptr<std::atomic_bool> &cancelled = {})
{
    const shard::PipelineTopology topology = registry.pipeline_topology(layers);
    if (topology.stages.empty())
    {
        throw std::runtime_error("pipeline requires at least one stage");
    }
    std::vector<std::size_t> active(topology.stages.size(), 0);
    std::size_t max_attempts = 2;
    for (const auto &stage : topology.stages)
    {
        max_attempts += stage.replicas.size() - 1;
    }

    std::string result;
    std::vector<std::int32_t> generated = initial_tokens;
    if (generated.size() >= tokens)
    {
        return result;
    }
    const std::uint32_t new_tokens = tokens - static_cast<std::uint32_t>(generated.size());
    std::optional<PipelineSnapshot> checkpoint;
    std::uint32_t next_checkpoint = 1;
    bool restore_attempted = false;
    std::size_t restore_failures = 0;
    std::unique_lock<std::mutex> recovery_lock(pipeline_recovery_mutex,
                                              std::defer_lock);

    const auto handle_output = [&](const shard::PipelineOutput &output)
    {
        if (output.request_id != request_id)
        {
            throw std::runtime_error("pipeline output request id mismatch");
        }
        if (!output.text.empty())
        {
            result += output.text;
            if (on_text)
            {
                on_text(output.text);
            }
        }
        if (output.token >= 0)
        {
            generated.push_back(output.token);
            if (on_token)
            {
                on_token(output.token);
            }
        }
        return output.final || output.cancelled || generated.size() >= tokens;
    };

    const auto check_cancel = [&]()
    {
        if (cancelled && cancelled->load())
        {
            throw std::runtime_error("pipeline cancelled");
        }
    };

    const auto maybe_checkpoint =
        [&](const std::vector<std::unique_ptr<shard::TlsStream>> &streams)
    {
        // Keep the last token outside the state so restore has one token to
        // replay. Checkpoint every other token to bound the cost.
        if (streams.size() < 2 || generated.empty() || generated.size() % 2 != 0)
        {
            return;
        }
        try
        {
            checkpoint = capture_checkpoint(
                streams, request_id, next_checkpoint++, generated.size() - 1);
        }
        catch (const PipelineStageError &)
        {
            throw;
        }
        catch (const std::exception &error)
        {
            std::cerr << "[WARN] checkpoint failed: " << error.what() << '\n';
        }
    };

    for (std::size_t attempt = 0; attempt < max_attempts; ++attempt)
    {
        check_cancel();
        const bool use_restore =
            checkpoint.has_value() && !restore_attempted && topology.stages.size() > 1;
        std::cerr << "[INFO] pipeline attempt " << attempt + 1
                  << (use_restore ? " restoring checkpoint" : " replaying prefix")
                  << " (" << generated.size() << " tokens)\n";

        std::vector<std::unique_ptr<shard::TlsStream>> streams;
        streams.reserve(topology.stages.size());
        try
        {
            for (std::size_t stage = 0; stage < topology.stages.size(); ++stage)
            {
                const shard::WorkerRecord &worker =
                    topology.stages[stage].replicas[active[stage]];
                try
                {
                    streams.push_back(std::make_unique<shard::TlsStream>(
                        connect_worker(worker,
                                       tls,
                                       options.connect_timeout_seconds,
                                       options.timeout_seconds)));
                }
                catch (const std::exception &error)
                {
                    throw PipelineStageError(stage, error.what());
                }
            }

            std::optional<shard::PipelineOutput> output;
            bool done = false;

            if (use_restore)
            {
                restore_checkpoint(streams, request_id, *checkpoint);
                for (std::size_t index = checkpoint->replay_index;
                     index < generated.size();
                     ++index)
                {
                    check_cancel();
                    try
                    {
                        shard::send_message(
                            *streams[0],
                            shard::make_pipeline_token({request_id, generated[index]}));
                        const shard::Message response =
                            receive_pipeline_message(*streams[0]);
                        if (response.type != shard::MessageType::PipelineActivation)
                        {
                            throw std::runtime_error(
                                "first stage returned text during replay");
                        }
                        output = forward_pipeline_activation(
                            streams, 1, shard::parse_pipeline_activation(response));
                    }
                    catch (const PipelineStageError &)
                    {
                        throw;
                    }
                    catch (const std::exception &error)
                    {
                        throw PipelineStageError(0, error.what());
                    }
                    if (index + 1 == generated.size())
                    {
                        if (!output)
                        {
                            throw PipelineStageError(0, "replay did not return a token");
                        }
                        done = handle_output(*output);
                        if (done)
                        {
                            return result;
                        }
                        maybe_checkpoint(streams);
                    }
                }
                if (!output)
                {
                    throw PipelineStageError(0, "restore produced no output");
                }
            }
            else
            {
                for (std::size_t stage = 0; stage < topology.stages.size(); ++stage)
                {
                    const std::string stage_prompt =
                        stage == 0 ? std::string(prompt) : std::string();
                    const std::vector<std::int32_t> prefix =
                        stage == 0 ? generated : std::vector<std::int32_t>{};
                    try
                    {
                        shard::send_message(
                            *streams[stage],
                            shard::make_pipeline_setup(
                                {request_id, new_tokens, stage_prompt, prefix}));
                    }
                    catch (const std::exception &error)
                    {
                        throw PipelineStageError(stage, error.what());
                    }
                }

                if (streams.size() == 1)
                {
                    shard::Message first;
                    try
                    {
                        first = receive_pipeline_message(*streams[0]);
                    }
                    catch (const std::exception &error)
                    {
                        throw PipelineStageError(0, error.what());
                    }
                    if (first.type != shard::MessageType::PipelineOutput)
                    {
                        throw PipelineStageError(
                            0, "single-stage pipeline did not return text");
                    }
                    shard::PipelineOutput single = shard::parse_pipeline_output(first);
                    bool single_done = handle_output(single);
                    while (!single_done)
                    {
                        check_cancel();
                        try
                        {
                            shard::send_message(
                                *streams[0],
                                shard::make_pipeline_token({request_id, single.token}));
                            const shard::Message next =
                                receive_pipeline_message(*streams[0]);
                            if (next.type != shard::MessageType::PipelineOutput)
                            {
                                throw std::runtime_error(
                                    "single-stage pipeline returned hidden states");
                            }
                            single = shard::parse_pipeline_output(next);
                        }
                        catch (const std::exception &error)
                        {
                            throw PipelineStageError(0, error.what());
                        }
                        single_done = handle_output(single);
                    }
                    return result;
                }

                for (std::size_t stage = 1; stage < streams.size(); ++stage)
                {
                    shard::Message response;
                    try
                    {
                        response = receive_pipeline_message(*streams[stage]);
                    }
                    catch (const std::exception &error)
                    {
                        throw PipelineStageError(stage, error.what());
                    }
                    if (response.type != shard::MessageType::PipelineReady ||
                        shard::parse_pipeline_ready(response) != request_id)
                    {
                        throw PipelineStageError(stage, "stage did not acknowledge setup");
                    }
                }

                shard::Message first;
                try
                {
                    first = receive_pipeline_message(*streams[0]);
                }
                catch (const std::exception &error)
                {
                    throw PipelineStageError(0, error.what());
                }
                if (first.type != shard::MessageType::PipelineActivation)
                {
                    throw PipelineStageError(
                        0, "first stage did not return hidden states");
                }
                shard::PipelineActivation activation =
                    shard::parse_pipeline_activation(first);
                while (true)
                {
                    check_cancel();
                    output = forward_pipeline_activation(streams, 1, activation);
                    if (activation.final_chunk)
                    {
                        if (!output)
                        {
                            throw PipelineStageError(0, "no token after prefill");
                        }
                        break;
                    }
                    if (output)
                    {
                        throw PipelineStageError(
                            0, "token returned before prefill finished");
                    }
                    try
                    {
                        activation = shard::parse_pipeline_activation(
                            receive_pipeline_message(*streams[0]));
                    }
                    catch (const std::exception &error)
                    {
                        throw PipelineStageError(0, error.what());
                    }
                }
                done = handle_output(*output);
                if (done)
                {
                    return result;
                }
                maybe_checkpoint(streams);
            }

            while (!done)
            {
                check_cancel();
                try
                {
                    shard::send_message(
                        *streams[0],
                        shard::make_pipeline_token({request_id, output->token}));
                    const shard::Message response = receive_pipeline_message(*streams[0]);
                    if (response.type != shard::MessageType::PipelineActivation)
                    {
                        throw std::runtime_error(
                            "first stage returned text during decode");
                    }
                    output = forward_pipeline_activation(
                        streams, 1, shard::parse_pipeline_activation(response));
                }
                catch (const PipelineStageError &)
                {
                    throw;
                }
                catch (const std::exception &error)
                {
                    throw PipelineStageError(0, error.what());
                }
                if (!output)
                {
                    throw PipelineStageError(0, "decode did not return a token");
                }
                done = handle_output(*output);
                if (!done)
                {
                    maybe_checkpoint(streams);
                }
            }
            return result;
        }
        catch (const PipelineStageError &error)
        {
            if (use_restore)
            {
                // A restore can fail because a second stage died while we were
                // connecting. Promote it and try the same checkpoint again once.
                if (++restore_failures >= 2)
                {
                    restore_attempted = true;
                    checkpoint.reset();
                }
            }
            const bool has_standby =
                error.stage < topology.stages.size() &&
                active[error.stage] + 1 < topology.stages[error.stage].replicas.size();
            if (!has_standby || attempt + 1 >= max_attempts)
            {
                throw std::runtime_error("pipeline stage " + std::to_string(error.stage) +
                                         " failed with no standby: " + error.what());
            }
            if (!recovery_lock.owns_lock())
            {
                recovery_lock.lock();
            }
            ++active[error.stage];
            std::cerr << "[WARN] pipeline stage " << error.stage << " failed: "
                      << error.what() << "; promoting "
                      << topology.stages[error.stage].replicas[active[error.stage]].identity
                      << '\n';
        }
    }
    throw std::runtime_error("pipeline recovery attempts exhausted");
}

void run_pipeline(std::string_view arguments,
                  const shard::WorkerRegistry &registry,
                  const shard::TlsContext &tls,
                  const Options &options,
                  shard::SessionJournal *journal)
{
    std::istringstream input{std::string(arguments)};
    std::string layer_text;
    std::string token_text;
    input >> layer_text >> token_text;
    std::string prompt;
    std::getline(input >> std::ws, prompt);
    if (layer_text.empty() || token_text.empty() || prompt.empty())
    {
        throw std::invalid_argument("usage: pipeline LAYERS MAX_TOKENS PROMPT");
    }
    const unsigned long layers = parse_number(layer_text, "layers");
    const unsigned long tokens = parse_number(token_text, "max tokens");
    if (layers == 0 || layers > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    if (tokens == 0 || tokens > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }

    const std::uint32_t session_id =
        journal != nullptr && journal->enabled()
            ? journal->start(static_cast<std::uint32_t>(layers),
                             static_cast<std::uint32_t>(tokens),
                             prompt)
            : 1;
    const auto on_token = journal != nullptr && journal->enabled()
                              ? std::function<void(std::int32_t)>(
                                    [journal, session_id](std::int32_t token)
                                    { journal->token(session_id, token); })
                              : std::function<void(std::int32_t)>{};
    try
    {
        const std::string result =
            execute_pipeline(prompt,
                             static_cast<std::uint32_t>(layers),
                             static_cast<std::uint32_t>(tokens),
                             registry,
                             tls,
                             options,
                             session_id,
                             {},
                             on_token);
        if (journal != nullptr && journal->enabled())
        {
            journal->finish(session_id, true);
        }
        std::cout << result << '\n';
    }
    catch (...)
    {
        if (journal != nullptr && journal->enabled())
        {
            journal->finish(session_id, false);
        }
        throw;
    }
}

void list_sessions(shard::SessionJournal *journal)
{
    if (journal == nullptr || !journal->enabled())
    {
        std::cout << "Session journal is disabled\n";
        return;
    }
    const auto entries = journal->active();
    if (entries.empty())
    {
        std::cout << "No interrupted sessions\n";
        return;
    }
    for (const auto &entry : entries)
    {
        std::cout << entry.id << "  layers " << entry.layers << "  tokens "
                  << entry.tokens.size() << '/' << entry.max_tokens << "  "
                  << entry.prompt << '\n';
    }
}

void resume_session(std::string_view arguments,
                    const shard::WorkerRegistry &registry,
                    const shard::TlsContext &tls,
                    const Options &options,
                    shard::SessionJournal *journal)
{
    if (journal == nullptr || !journal->enabled())
    {
        throw std::runtime_error("session journal is disabled");
    }
    const std::string text(arguments);
    if (text.empty())
    {
        throw std::invalid_argument("usage: resume SESSION_ID");
    }
    const unsigned long parsed = parse_number(text, "session id");
    const auto entry = journal->get(static_cast<std::uint32_t>(parsed));
    if (!entry)
    {
        throw std::runtime_error("unknown session id");
    }
    if (entry->done)
    {
        throw std::runtime_error("session is already finished");
    }
    if (entry->tokens.size() >= entry->max_tokens)
    {
        throw std::runtime_error("session already reached its token limit");
    }
    const auto on_token = [journal, id = entry->id](std::int32_t token)
    { journal->token(id, token); };
    const std::string result =
        execute_pipeline(entry->prompt,
                         entry->layers,
                         entry->max_tokens,
                         registry,
                         tls,
                         options,
                         entry->id,
                         entry->tokens,
                         on_token);
    journal->finish(entry->id, true);
    std::cout << result << '\n';
}

// Standby takeover: wait for workers, then continue every interrupted session
// from its journaled token prefix.
void resume_journal_sessions(shard::WorkerRegistry &registry,
                             const shard::TlsContext &tls,
                             const Options &options,
                             shard::SessionJournal &journal,
                             const std::atomic_bool &stop)
{
    for (const auto &entry : journal.active())
    {
        if (entry.tokens.size() >= entry.max_tokens)
        {
            journal.finish(entry.id, true);
            continue;
        }
        std::cout << "[INFO] standby resuming session " << entry.id << '\n';
        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(120);
        bool ready = false;
        while (!stop.load() && !stop_requested &&
               std::chrono::steady_clock::now() < deadline)
        {
            try
            {
                const auto topology = registry.pipeline_topology(entry.layers);
                if (!topology.stages.empty())
                {
                    ready = true;
                    break;
                }
            }
            catch (const std::exception &)
            {
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
        }
        if (!ready)
        {
            std::cerr << "[ERROR] standby could not find workers for session "
                      << entry.id << '\n';
            continue;
        }
        const auto on_token = [&journal, id = entry.id](std::int32_t token)
        { journal.token(id, token); };
        try
        {
            const std::string result =
                execute_pipeline(entry.prompt,
                                 entry.layers,
                                 entry.max_tokens,
                                 registry,
                                 tls,
                                 options,
                                 entry.id,
                                 entry.tokens,
                                 on_token);
            journal.finish(entry.id, true);
            std::cout << "[INFO] standby finished session " << entry.id << ":\n"
                      << result << '\n';
        }
        catch (const std::exception &error)
        {
            std::cerr << "[ERROR] standby resume failed for session " << entry.id
                      << ": " << error.what() << '\n';
        }
    }
}

void run_pipeline_batch(std::string_view arguments,
                        const shard::WorkerRegistry &registry,
                        const shard::TlsContext &tls,
                        const Options &options,
                        shard::SessionJournal *journal)
{
    std::istringstream input{std::string(arguments)};
    std::string count_text;
    std::string layer_text;
    std::string token_text;
    input >> count_text >> layer_text >> token_text;
    std::string prompt_line;
    std::getline(input >> std::ws, prompt_line);
    if (count_text.empty() || layer_text.empty() || token_text.empty() || prompt_line.empty())
    {
        throw std::invalid_argument(
            "usage: pipeline-batch COUNT LAYERS MAX_TOKENS PROMPT[;PROMPT...]");
    }
    const unsigned long count = parse_number(count_text, "count");
    const unsigned long layers = parse_number(layer_text, "layers");
    const unsigned long tokens = parse_number(token_text, "max tokens");
    if (count == 0 || count > 8)
    {
        throw std::invalid_argument("pipeline batch count must be between 1 and 8");
    }
    if (layers == 0 || layers > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    if (tokens == 0 || tokens > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }

    std::vector<std::string> prompts;
    std::size_t start = 0;
    while (start <= prompt_line.size())
    {
        const std::size_t separator = prompt_line.find(';', start);
        std::string prompt = prompt_line.substr(start, separator - start);
        if (!prompt.empty())
        {
            prompts.push_back(std::move(prompt));
        }
        if (separator == std::string::npos)
        {
            break;
        }
        start = separator + 1;
    }
    if (prompts.empty())
    {
        throw std::invalid_argument("pipeline batch requires at least one prompt");
    }

    const std::size_t requests = static_cast<std::size_t>(count);
    std::vector<std::string> results(requests);
    std::vector<std::exception_ptr> errors(requests);
    std::vector<double> durations(requests, 0.0);
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::thread> threads;
    threads.reserve(requests);
    for (std::size_t index = 0; index < requests; ++index)
    {
        threads.emplace_back(
            [&, index]()
            {
                try
                {
                    const auto request_started = std::chrono::steady_clock::now();
                    const std::string &prompt = prompts[index % prompts.size()];
                    const std::uint32_t session_id =
                        journal != nullptr && journal->enabled()
                            ? journal->start(static_cast<std::uint32_t>(layers),
                                             static_cast<std::uint32_t>(tokens),
                                             prompt)
                            : static_cast<std::uint32_t>(1000 + index);
                    const auto on_token =
                        journal != nullptr && journal->enabled()
                            ? std::function<void(std::int32_t)>(
                                  [journal, session_id](std::int32_t token)
                                  { journal->token(session_id, token); })
                            : std::function<void(std::int32_t)>{};
                    results[index] = execute_pipeline(prompt,
                                                      static_cast<std::uint32_t>(layers),
                                                      static_cast<std::uint32_t>(tokens),
                                                      registry,
                                                      tls,
                                                      options,
                                                      session_id,
                                                      {},
                                                      on_token);
                    if (journal != nullptr && journal->enabled())
                    {
                        journal->finish(session_id, true);
                    }
                    durations[index] =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - request_started)
                            .count();
                }
                catch (...)
                {
                    errors[index] = std::current_exception();
                }
            });
    }
    for (auto &thread : threads)
    {
        thread.join();
    }
    for (const auto &error : errors)
    {
        if (error)
        {
            std::rethrow_exception(error);
        }
    }
    const double total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
            .count();
    for (std::size_t index = 0; index < results.size(); ++index)
    {
        std::cout << "pipeline batch " << index + 1 << " (" << durations[index] << " ms):\n"
                  << results[index] << '\n';
    }
    std::cout << "pipeline batch " << requests << " requests in " << total_ms << " ms ("
              << (static_cast<double>(requests) * 1000.0 / total_ms) << " req/s)\n";
}

void show_stats(const shard::InferenceScheduler &scheduler,
                const shard::PipelineJobManager &pipeline_jobs,
                const Options &options)
{
    if (options.execution == Options::ExecutionMode::Pipeline)
    {
        const shard::PipelineJobStats stats = pipeline_jobs.stats();
        std::cout << "jobs " << stats.total << "  queued " << stats.queued << "  running "
                  << stats.running << "  succeeded " << stats.succeeded << "  failed "
                  << stats.failed << "  cancelled " << stats.cancelled << "  avg queue "
                  << stats.average_queue_ms << "ms  avg runtime "
                  << stats.average_runtime_ms << "ms\n";
        return;
    }
    const shard::SchedulerStats stats = scheduler.stats();
    std::cout << "jobs " << stats.total << "  queued " << stats.queued << "  running "
              << stats.running << "  succeeded " << stats.succeeded << "  failed "
              << stats.failed << "  cancelled " << stats.cancelled << "  avg queue "
              << stats.average_queue_ms << "ms  avg runtime " << stats.average_runtime_ms
              << "ms\n";
}

void run_hybrid(std::string_view arguments,
                shard::HybridScheduler &hybrid,
                const shard::WorkerRegistry &registry)
{
    std::istringstream input{std::string(arguments)};
    std::string layer_text;
    std::string replica_text;
    std::string token_text;
    input >> layer_text >> replica_text >> token_text;
    std::string prompt_line;
    std::getline(input >> std::ws, prompt_line);
    if (layer_text.empty() || replica_text.empty() || token_text.empty() || prompt_line.empty())
    {
        throw std::invalid_argument(
            "usage: hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]");
    }
    const unsigned long layers = parse_number(layer_text, "layers");
    const unsigned long replicas = parse_number(replica_text, "replicas");
    const unsigned long tokens = parse_number(token_text, "max tokens");
    if (layers == 0 || layers > std::numeric_limits<std::uint32_t>::max())
    {
        throw std::invalid_argument("layers must be a positive 32-bit value");
    }
    if (replicas == 0 || replicas > shard::kMaxReplicasPerStage)
    {
        throw std::invalid_argument("replicas must be between 1 and 16");
    }
    if (tokens == 0 || tokens > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    std::vector<std::string> prompts;
    std::size_t start = 0;
    while (start <= prompt_line.size())
    {
        const std::size_t separator = prompt_line.find(';', start);
        std::string prompt = prompt_line.substr(
            start, separator == std::string::npos ? std::string::npos : separator - start);
        const std::size_t first = prompt.find_first_not_of(" \t");
        const std::size_t last = prompt.find_last_not_of(" \t");
        if (first != std::string::npos)
        {
            prompts.push_back(prompt.substr(first, last - first + 1));
        }
        if (separator == std::string::npos)
        {
            break;
        }
        start = separator + 1;
    }
    if (prompts.empty())
    {
        throw std::invalid_argument("hybrid requires at least one non-empty prompt");
    }
    std::vector<std::string> workers;
    for (const auto &worker : registry.workers())
    {
        workers.push_back(worker.identity);
    }
    const shard::HybridPlan plan =
        shard::make_hybrid_plan(static_cast<std::uint32_t>(layers),
                                workers,
                                static_cast<std::uint32_t>(replicas));
    const shard::HybridResult result =
        hybrid.run(plan, prompts, static_cast<std::uint32_t>(tokens));
    for (std::size_t index = 0; index < result.outputs.size(); ++index)
    {
        std::cout << "prompt " << index + 1 << ":\n" << result.outputs[index] << '\n';
    }
}

std::uint32_t resolve_pipeline_layers(const shard::WorkerRegistry &registry,
                                      std::uint32_t configured)
{
    if (configured > 0)
    {
        return configured;
    }
    std::set<std::uint32_t> layers;
    for (const auto &worker : registry.workers())
    {
        if (worker.capabilities.partitioning && worker.capabilities.model_layers > 0)
        {
            layers.insert(worker.capabilities.model_layers);
        }
    }
    return layers.size() == 1 ? *layers.begin() : 0;
}

void submit_job(std::string_view arguments,
                shard::InferenceScheduler &scheduler,
                shard::PipelineJobManager &pipeline_jobs,
                const shard::WorkerRegistry &registry,
                const Options &options,
                bool streaming)
{
    std::istringstream input{std::string(arguments)};
    std::string token_text;
    input >> token_text;
    std::string prompt;
    std::getline(input >> std::ws, prompt);
    if (token_text.empty() || prompt.empty())
    {
        throw std::invalid_argument(streaming ? "usage: stream MAX_TOKENS PROMPT"
                                              : "usage: infer MAX_TOKENS PROMPT");
    }
    const unsigned long parsed = parse_number(token_text, "max tokens");
    if (parsed == 0 || parsed > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    shard::ChunkSink on_chunk;
    shard::PipelineJobManager::TextSink on_text;
    if (streaming)
    {
        on_chunk = [](std::string_view chunk)
        {
            std::lock_guard lock(output_mutex);
            std::cout << chunk << std::flush;
        };
        on_text = [](std::string_view chunk)
        {
            std::lock_guard lock(output_mutex);
            std::cout << chunk << std::flush;
        };
        std::cout << "Streaming response:\n";
    }

    if (options.execution == Options::ExecutionMode::Pipeline)
    {
        const std::uint32_t layers =
            resolve_pipeline_layers(registry, options.pipeline_layers);
        if (layers == 0)
        {
            throw std::runtime_error(
                "no pipeline topology: start stage workers with "
                "--model-layers/--layers or pass --pipeline-layers");
        }
        const std::uint32_t job_id = pipeline_jobs.submit(
            std::move(prompt), layers, static_cast<std::uint32_t>(parsed), on_text);
        std::cout << "Started job " << job_id << '\n';
        return;
    }

    const std::uint64_t job_id = scheduler.submit(
        std::move(prompt), static_cast<std::uint32_t>(parsed), std::move(on_chunk));
    if (streaming)
    {
        std::lock_guard lock(output_mutex);
        std::cout << "\nJob " << job_id << " finished streaming\n";
        return;
    }
    std::cout << "Started job " << job_id << '\n';
}

void cancel_job(std::string_view argument,
                shard::InferenceScheduler &scheduler,
                shard::PipelineJobManager &pipeline_jobs,
                const Options &options)
{
    const std::string text(argument);
    if (text.empty())
    {
        throw std::invalid_argument("usage: cancel JOB_ID");
    }
    const unsigned long job_id = parse_number(text, "job id");
    const bool cancelled =
        options.execution == Options::ExecutionMode::Pipeline
            ? pipeline_jobs.cancel(static_cast<std::uint32_t>(job_id))
            : scheduler.cancel(job_id);
    if (!cancelled)
    {
        throw std::runtime_error("job " + text + " is not running");
    }
    std::cout << "Cancellation requested for job " << job_id << '\n';
}

void list_jobs(const shard::InferenceScheduler &scheduler,
               const shard::PipelineJobManager &pipeline_jobs,
               const Options &options)
{
    if (options.execution == Options::ExecutionMode::Pipeline)
    {
        const auto jobs = pipeline_jobs.jobs();
        if (jobs.empty())
        {
            std::cout << "No jobs submitted\n";
            return;
        }
        for (const auto &job : jobs)
        {
            std::cout << job.id << "  " << shard::pipeline_job_status_name(job.status)
                      << "  " << job.detail << '\n';
        }
        return;
    }
    const auto jobs = scheduler.jobs();
    if (jobs.empty())
    {
        std::cout << "No jobs submitted\n";
        return;
    }
    for (const auto &job : jobs)
    {
        std::cout << job.id << "  " << job.worker << "  " << shard::job_status_name(job.status)
                  << "  " << job.detail << '\n';
    }
}

void run_console(shard::WorkerRegistry &registry,
                 shard::InferenceScheduler &scheduler,
                 shard::PipelineScheduler &pipeline,
                 shard::HybridScheduler &hybrid,
                 shard::PipelineJobManager &pipeline_jobs,
                 const shard::TlsContext &callback_tls,
                 const Options &options,
                 shard::SessionJournal *journal)
{
    print_help(false);
    std::string line;
    while (std::cout << "shard> " && std::getline(std::cin, line))
    {
        const std::size_t separator = line.find_first_of(" \t");
        const std::string command = line.substr(0, separator);
        const std::string_view arguments = separator == std::string::npos
                                               ? std::string_view{}
                                               : std::string_view(line).substr(separator + 1);
        try
        {
            if (command == "quit" || command == "exit")
            {
                return;
            }
            const bool legacy_command =
                command == "plan" || command == "partition" || command == "hybrid";
            if (options.pipeline_only && legacy_command)
            {
                std::cerr << "[ERROR] legacy command disabled in pipeline-only mode\n";
                continue;
            }
            if (command == "help")
            {
                print_help(arguments == "legacy");
            }
            else if (command == "workers")
            {
                list_workers(registry);
            }
            else if (command == "jobs")
            {
                list_jobs(scheduler, pipeline_jobs, options);
            }
            else if (command == "plan")
            {
                show_partition_plan(arguments, registry);
            }
            else if (command == "topology")
            {
                show_pipeline_topology(arguments, registry);
            }
            else if (command == "partition")
            {
                run_partition(arguments, pipeline, registry);
            }
            else if (command == "pipeline")
            {
                run_pipeline(arguments, registry, callback_tls, options, journal);
            }
            else if (command == "pipeline-batch")
            {
                run_pipeline_batch(arguments, registry, callback_tls, options, journal);
            }
            else if (command == "sessions")
            {
                list_sessions(journal);
            }
            else if (command == "resume")
            {
                resume_session(arguments, registry, callback_tls, options, journal);
            }
            else if (command == "hybrid")
            {
                run_hybrid(arguments, hybrid, registry);
            }
            else if (command == "stats")
            {
                show_stats(scheduler, pipeline_jobs, options);
            }
            else if (command == "infer")
            {
                submit_job(arguments, scheduler, pipeline_jobs, registry, options, false);
            }
            else if (command == "stream")
            {
                submit_job(arguments, scheduler, pipeline_jobs, registry, options, true);
            }
            else if (command == "cancel")
            {
                cancel_job(arguments, scheduler, pipeline_jobs, options);
            }
            else if (!command.empty())
            {
                std::cerr << "Unknown command. Type 'help' for usage.\n";
            }
        }
        catch (const std::exception &error)
        {
            std::cerr << "[ERROR] " << error.what() << '\n';
        }
    }
}

} // namespace

int main(int argc, char **argv)
{
    try
    {
        // A dead stage must surface as an I/O error, not terminate the process.
        std::signal(SIGPIPE, SIG_IGN);
        std::signal(SIGINT, handle_stop);
        std::signal(SIGTERM, handle_stop);
        const Options options = parse_options(argc, argv);
        std::optional<shard::UniqueFd> ha_lock;
        if (!options.ha_lock.empty())
        {
            ha_lock = acquire_ha_lock(options.ha_lock, options.standby);
            if (!ha_lock)
            {
                return 0;
            }
            std::cout << "[INFO] "
                      << (options.standby ? "standby acquired" : "active holds")
                      << " the HA lock\n";
        }
        if (!options.session_journal.empty())
        {
            session_journal =
                std::make_unique<shard::SessionJournal>(options.session_journal);
            const auto active = session_journal->active();
            if (!active.empty())
            {
                std::cout << "[INFO] journal has " << active.size()
                          << " interrupted session(s)\n";
            }
        }
        shard::TlsContext registration_tls(shard::TlsRole::Server, options.tls);
        shard::TlsContext callback_tls(shard::TlsRole::Client, options.tls);
        shard::UniqueFd listener = shard::create_tcp_listener(options.listen);
        shard::WorkerRegistry registry;
        shard::InferenceScheduler scheduler(
            registry,
            [&](const shard::WorkerRecord &worker,
                std::string_view prompt,
                std::uint32_t max_tokens,
                const shard::StreamHooks &hooks) -> std::string
            {
                shard::TlsStream stream = connect_worker(
                    worker, callback_tls, options.connect_timeout_seconds, options.timeout_seconds);
                if (!hooks.on_chunk)
                {
                    return shard::infer_remote(stream, prompt, max_tokens);
                }
                if (!worker.capabilities.streaming)
                {
                    throw shard::RemoteWorkerError("worker does not support token streaming");
                }
                try
                {
                    shard::StreamResult result =
                        shard::infer_remote_stream(stream, prompt, max_tokens, hooks);
                    if (result.cancelled)
                    {
                        throw shard::StreamCancelled();
                    }
                    return result.text;
                }
                catch (const shard::StreamCancelled &)
                {
                    // Ask the worker to stop on a separate control connection;
                    // this one may still be busy writing chunks.
                    try
                    {
                        shard::TlsStream control = connect_worker(worker,
                                                                  callback_tls,
                                                                  options.connect_timeout_seconds,
                                                                  options.timeout_seconds);
                        shard::cancel_remote(control, hooks.request_id);
                    }
                    catch (const std::exception &)
                    {
                    }
                    throw;
                }
            },
            static_cast<std::size_t>(options.retries),
            options.job_history,
            options.queue_limit);
        shard::PipelineScheduler pipeline(
            registry,
            [&](const shard::WorkerRecord &worker,
                std::string_view input,
                std::uint32_t max_tokens) -> std::string
            {
                shard::TlsStream stream = connect_worker(
                    worker, callback_tls, options.connect_timeout_seconds, options.timeout_seconds);
                return shard::infer_remote(stream, input, max_tokens);
            });
        shard::HybridScheduler hybrid(
            registry,
            [&](const shard::WorkerRecord &worker,
                std::string_view input,
                std::uint32_t max_tokens) -> std::string
            {
                shard::TlsStream stream = connect_worker(
                    worker, callback_tls, options.connect_timeout_seconds, options.timeout_seconds);
                return shard::infer_remote(stream, input, max_tokens);
            });
        shard::PipelineJobManager pipeline_jobs(
            [&](std::string_view prompt,
                std::uint32_t layers,
                std::uint32_t max_tokens,
                std::uint32_t request_id,
                shard::PipelineJobManager::TextSink on_text,
                std::shared_ptr<std::atomic_bool> cancelled) -> std::string
            {
                return execute_pipeline(prompt,
                                        layers,
                                        max_tokens,
                                        registry,
                                        callback_tls,
                                        options,
                                        request_id,
                                        {},
                                        {},
                                        on_text,
                                        cancelled);
            },
            options.queue_limit,
            options.job_history);
        std::atomic_bool stop = false;
        std::thread registration_thread(registration_loop,
                                        listener.get(),
                                        std::cref(registration_tls),
                                        std::ref(registry),
                                        std::ref(stop),
                                        options.timeout_seconds);
        std::thread maintenance_thread;
        if (options.lease_seconds > 0)
        {
            maintenance_thread = std::thread(maintenance_loop,
                                             std::ref(registry),
                                             std::chrono::seconds(options.lease_seconds),
                                             std::ref(stop));
        }
        const auto shutdown = [&]()
        {
            stop.store(true);
            ::shutdown(listener.get(), SHUT_RDWR);
            if (registration_thread.joinable())
            {
                registration_thread.join();
            }
            if (maintenance_thread.joinable())
            {
                maintenance_thread.join();
            }
            scheduler.wait();
            pipeline_jobs.wait();
        };
        std::cout << "[INFO] Execution mode: "
                  << (options.execution == Options::ExecutionMode::Pipeline
                          ? "pipeline (one active)"
                          : "single-worker baseline")
                  << '\n';
        std::cout << "[INFO] Listening for workers on " << shard::format_endpoint(options.listen)
                  << '\n';
        if (options.lease_seconds > 0)
        {
            std::cout << "[INFO] Pruning workers idle for " << options.lease_seconds << "s\n";
        }
        try
        {
            if (options.standby)
            {
                resume_journal_sessions(registry,
                                        callback_tls,
                                        options,
                                        *session_journal,
                                        stop);
                while (!stop.load() && !stop_requested)
                {
                    std::this_thread::sleep_for(std::chrono::milliseconds(200));
                }
            }
            else
            {
                run_console(registry, scheduler, pipeline, hybrid, pipeline_jobs,
                            callback_tls, options, session_journal.get());
            }
        }
        catch (...)
        {
            shutdown();
            throw;
        }
        shutdown();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
