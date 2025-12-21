#include "common/network.hpp"
#include "coordinator/registry.hpp"
#include "coordinator/scheduler.hpp"

#include <condition_variable>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace
{

int failures = 0;

void check(bool condition, const char *expression, int line)
{
    if (!condition)
    {
        std::cerr << "FAIL line " << line << ": " << expression << '\n';
        ++failures;
    }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

template <typename Function> void expect_error(Function &&function, std::string_view fragment)
{
    try
    {
        function();
        CHECK(false);
    }
    catch (const std::exception &error)
    {
        CHECK(std::string_view(error.what()).find(fragment) != std::string_view::npos);
    }
}

void test_parallel_round_robin_and_busy_rejection()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    (void)registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});

    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable release;
    int started = 0;
    bool released = false;
    std::vector<std::string> selected;
    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &worker, std::string_view prompt, std::uint32_t)
        {
            std::unique_lock lock(mutex);
            selected.push_back(worker.identity);
            ++started;
            ready.notify_all();
            release.wait(lock, [&] { return released; });
            return std::string(prompt);
        });

    const std::uint64_t first = scheduler.submit("first", 4);
    const std::uint64_t second = scheduler.submit("second", 4);
    expect_error([&] { (void)scheduler.submit("third", 4); }, "busy");
    {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return started == 2; });
        released = true;
    }
    release.notify_all();
    scheduler.wait();

    CHECK(first == 1);
    CHECK(second == 2);
    CHECK(selected.size() == 2);
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 2);
    CHECK(jobs[0].worker == "worker-one");
    CHECK(jobs[0].status == shard::JobStatus::Succeeded);
    CHECK(jobs[0].detail == "first");
    CHECK(jobs[1].worker == "worker-two");
    CHECK(jobs[1].status == shard::JobStatus::Succeeded);
    CHECK(jobs[1].detail == "second");
    const auto workers = registry.workers();
    CHECK(!workers[0].busy);
    CHECK(!workers[1].busy);
}

void test_failure_classification()
{
    shard::WorkerRegistry application_registry;
    (void)application_registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    shard::InferenceScheduler application_scheduler(
        application_registry,
        [](const shard::WorkerRecord &, std::string_view, std::uint32_t) -> std::string
        { throw shard::RemoteWorkerError("model rejected request"); });
    (void)application_scheduler.submit("prompt", 4);
    application_scheduler.wait();
    CHECK(application_registry.workers().size() == 1);
    CHECK(!application_registry.workers().front().busy);
    CHECK(application_scheduler.jobs().front().detail.find("worker error") != std::string::npos);

    shard::WorkerRegistry transport_registry;
    (void)transport_registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});
    shard::InferenceScheduler transport_scheduler(
        transport_registry,
        [](const shard::WorkerRecord &, std::string_view, std::uint32_t) -> std::string
        { throw std::runtime_error("connection lost"); });
    (void)transport_scheduler.submit("prompt", 4);
    transport_scheduler.wait();
    CHECK(transport_registry.workers().empty());
    CHECK(transport_scheduler.jobs().front().detail.find("transport error") != std::string::npos);
}

} // namespace

int main()
{
    test_parallel_round_robin_and_busy_rejection();
    test_failure_classification();
    if (failures != 0)
    {
        std::cerr << failures << " scheduler test(s) failed\n";
        return 1;
    }
    std::cout << "All parallel scheduler tests passed\n";
    return 0;
}
