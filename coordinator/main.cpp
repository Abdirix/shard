#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "coordinator/registration.hpp"
#include "coordinator/registry.hpp"
#include "coordinator/scheduler.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <sys/socket.h>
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
};

std::mutex output_mutex;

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

void print_help()
{
    std::cout << "Commands:\n"
                 "  workers                 List registered workers\n"
                 "  plan LAYERS [MODEL]     Show the partition plan for a model\n"
                 "  partition LAYERS MAX_TOKENS PROMPT\n"
                 "                          Run a prompt through pipeline stages\n"
                 "  hybrid LAYERS REPLICAS MAX_TOKENS PROMPT[;PROMPT...]\n"
                 "                          Run prompts across hybrid replicas\n"
                 "  stats                   Show job latency and status totals\n"
                 "  infer MAX_TOKENS PROMPT Start an inference job\n"
                 "  stream MAX_TOKENS PROMPT Start a streaming inference job\n"
                 "  cancel JOB_ID           Cancel a queued or running job\n"
                 "  jobs                    Show inference jobs and results\n"
                 "  help                    Show this help\n"
                 "  quit                    Stop the coordinator\n";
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

void show_stats(const shard::InferenceScheduler &scheduler)
{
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

void submit_job(std::string_view arguments, shard::InferenceScheduler &scheduler, bool streaming)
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
    if (streaming)
    {
        on_chunk = [](std::string_view chunk)
        {
            std::lock_guard lock(output_mutex);
            std::cout << chunk << std::flush;
        };
        std::cout << "Streaming response:\n";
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

void cancel_job(std::string_view argument, shard::InferenceScheduler &scheduler)
{
    const std::string text(argument);
    if (text.empty())
    {
        throw std::invalid_argument("usage: cancel JOB_ID");
    }
    const unsigned long job_id = parse_number(text, "job id");
    if (!scheduler.cancel(job_id))
    {
        throw std::runtime_error("job " + text + " is not running");
    }
    std::cout << "Cancellation requested for job " << job_id << '\n';
}

void list_jobs(const shard::InferenceScheduler &scheduler)
{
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
                 shard::HybridScheduler &hybrid)
{
    print_help();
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
            if (command == "help")
            {
                print_help();
            }
            else if (command == "workers")
            {
                list_workers(registry);
            }
            else if (command == "jobs")
            {
                list_jobs(scheduler);
            }
            else if (command == "plan")
            {
                show_partition_plan(arguments, registry);
            }
            else if (command == "partition")
            {
                run_partition(arguments, pipeline, registry);
            }
            else if (command == "hybrid")
            {
                run_hybrid(arguments, hybrid, registry);
            }
            else if (command == "stats")
            {
                show_stats(scheduler);
            }
            else if (command == "infer")
            {
                submit_job(arguments, scheduler, false);
            }
            else if (command == "stream")
            {
                submit_job(arguments, scheduler, true);
            }
            else if (command == "cancel")
            {
                cancel_job(arguments, scheduler);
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
        const Options options = parse_options(argc, argv);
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
        };
        std::cout << "[INFO] Listening for workers on " << shard::format_endpoint(options.listen)
                  << '\n';
        if (options.lease_seconds > 0)
        {
            std::cout << "[INFO] Pruning workers idle for " << options.lease_seconds << "s\n";
        }
        try
        {
            run_console(registry, scheduler, pipeline, hybrid);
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
