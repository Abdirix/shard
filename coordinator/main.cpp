#include "common/network.hpp"
#include "common/protocol.hpp"
#include "common/tls.hpp"
#include "coordinator/registration.hpp"
#include "coordinator/registry.hpp"
#include "coordinator/scheduler.hpp"

#include <atomic>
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

namespace
{

struct Options
{
    shard::Endpoint listen{"0.0.0.0", 9000};
    shard::TlsCredentials tls;
    int timeout_seconds = 300;
};

std::mutex output_mutex;

[[noreturn]] void usage(const char *program, int status)
{
    std::ostream &out = status == 0 ? std::cout : std::cerr;
    out << "Usage: " << program
        << " [--listen HOST:PORT] [--timeout SECONDS] --cert FILE --key FILE --ca FILE\n";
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

void print_help()
{
    std::cout << "Commands:\n"
                 "  workers                 List registered workers\n"
                 "  infer MAX_TOKENS PROMPT Start an inference job\n"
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
                  << (worker.busy ? "busy" : "ready") << '\n';
    }
}

void infer(std::string_view arguments, shard::InferenceScheduler &scheduler)
{
    std::istringstream input{std::string(arguments)};
    std::string token_text;
    input >> token_text;
    std::string prompt;
    std::getline(input >> std::ws, prompt);
    if (token_text.empty() || prompt.empty())
    {
        throw std::invalid_argument("usage: infer MAX_TOKENS PROMPT");
    }
    const unsigned long parsed = parse_number(token_text, "max tokens");
    if (parsed == 0 || parsed > shard::kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    const std::uint64_t job_id =
        scheduler.submit(std::move(prompt), static_cast<std::uint32_t>(parsed));
    std::cout << "Started job " << job_id << '\n';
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

void run_console(shard::WorkerRegistry &registry, shard::InferenceScheduler &scheduler)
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
            else if (command == "infer")
            {
                infer(arguments, scheduler);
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
                std::uint32_t max_tokens)
            {
                shard::UniqueFd socket =
                    shard::connect_tcp(worker.endpoint, options.timeout_seconds);
                shard::TlsStream stream = callback_tls.connect(socket.get());
                stream.verify_peer_fingerprint(worker.fingerprint);
                return shard::infer_remote(stream, prompt, max_tokens);
            });
        std::atomic_bool stop = false;
        std::thread registration_thread(registration_loop,
                                        listener.get(),
                                        std::cref(registration_tls),
                                        std::ref(registry),
                                        std::ref(stop),
                                        options.timeout_seconds);
        std::cout << "[INFO] Listening for workers on " << shard::format_endpoint(options.listen)
                  << '\n';
        try
        {
            run_console(registry, scheduler);
        }
        catch (...)
        {
            stop.store(true);
            ::shutdown(listener.get(), SHUT_RDWR);
            registration_thread.join();
            scheduler.wait();
            throw;
        }
        stop.store(true);
        ::shutdown(listener.get(), SHUT_RDWR);
        registration_thread.join();
        scheduler.wait();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "[ERROR] " << error.what() << '\n';
        return 1;
    }
}
