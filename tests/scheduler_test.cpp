#include "common/network.hpp"
#include "coordinator/registry.hpp"
#include "coordinator/scheduler.hpp"

#include <condition_variable>
#include <algorithm>
#include <atomic>
#include <chrono>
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

void test_parallel_round_robin_and_queueing()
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
    shard::InferenceScheduler scheduler(registry,
                                        [&](const shard::WorkerRecord &worker,
                                            std::string_view prompt,
                                            std::uint32_t,
                                            const shard::StreamHooks &)
                                        {
                                            std::unique_lock lock(mutex);
                                            selected.push_back(worker.identity + ':' +
                                                               std::string(prompt));
                                            ++started;
                                            ready.notify_all();
                                            release.wait(lock, [&] { return released; });
                                            return std::string(prompt);
                                        });

    const std::uint64_t first = scheduler.submit("first", 4);
    const std::uint64_t second = scheduler.submit("second", 4);
    {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return started == 2; });
    }
    const std::uint64_t third = scheduler.submit("third", 4);
    {
        const auto jobs = scheduler.jobs();
        CHECK(jobs.size() == 3);
        CHECK(jobs[2].status == shard::JobStatus::Queued);
        CHECK(jobs[2].detail.find("waiting") != std::string::npos);
    }
    {
        std::unique_lock lock(mutex);
        released = true;
    }
    release.notify_all();
    scheduler.wait();

    CHECK(first == 1);
    CHECK(second == 2);
    CHECK(third == 3);
    CHECK(selected.size() == 3);
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 3);
    CHECK(jobs[0].status == shard::JobStatus::Succeeded);
    CHECK(jobs[0].detail == "first");
    CHECK(jobs[1].status == shard::JobStatus::Succeeded);
    CHECK(jobs[1].detail == "second");
    CHECK(jobs[2].status == shard::JobStatus::Succeeded);
    CHECK(jobs[2].detail == "third");
    CHECK(jobs[0].worker == "worker-one");
    CHECK(jobs[1].worker == "worker-two");
    CHECK(!jobs[2].worker.empty());
    const auto workers = registry.workers();
    CHECK(workers[0].active_jobs == 0);
    CHECK(workers[1].active_jobs == 0);
}

void test_failure_classification()
{
    shard::WorkerRegistry application_registry;
    (void)application_registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    shard::InferenceScheduler application_scheduler(
        application_registry,
        [](const shard::WorkerRecord &, std::string_view, std::uint32_t, const shard::StreamHooks &)
            -> std::string { throw shard::RemoteWorkerError("model rejected request"); });
    (void)application_scheduler.submit("prompt", 4);
    application_scheduler.wait();
    CHECK(application_registry.workers().size() == 1);
    CHECK(application_registry.workers().front().active_jobs == 0);
    CHECK(application_scheduler.jobs().front().detail.find("worker error") != std::string::npos);

    shard::WorkerRegistry transport_registry;
    (void)transport_registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});
    shard::InferenceScheduler transport_scheduler(
        transport_registry,
        [](const shard::WorkerRecord &, std::string_view, std::uint32_t, const shard::StreamHooks &)
            -> std::string { throw std::runtime_error("connection lost"); });
    (void)transport_scheduler.submit("prompt", 4);
    transport_scheduler.wait();
    CHECK(transport_registry.workers().empty());
    CHECK(transport_scheduler.jobs().front().detail.find("transport error") != std::string::npos);
}

void test_retry_on_worker_unavailable()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    (void)registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});

    std::atomic<int> attempts{0};
    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &worker,
            std::string_view prompt,
            std::uint32_t,
            const shard::StreamHooks &) -> std::string
        {
            ++attempts;
            if (worker.identity == "worker-one")
            {
                throw shard::WorkerUnavailable("connection refused");
            }
            return std::string(prompt);
        },
        1,
        100);

    const std::uint64_t job_id = scheduler.submit("retry", 2);
    scheduler.wait();
    const auto jobs = scheduler.jobs();
    CHECK(job_id == 1);
    CHECK(attempts.load() == 2);
    CHECK(jobs.size() == 1);
    CHECK(jobs[0].status == shard::JobStatus::Succeeded);
    CHECK(jobs[0].detail == "retry");
    CHECK(jobs[0].worker == "worker-two");
    for (const auto &worker : registry.workers())
    {
        CHECK(worker.active_jobs == 0);
    }
    CHECK(registry.workers().size() == 2);
}

void test_retries_disabled()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    (void)registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});

    std::atomic<int> attempts{0};
    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &,
            std::string_view,
            std::uint32_t,
            const shard::StreamHooks &) -> std::string
        {
            ++attempts;
            throw shard::WorkerUnavailable("connection refused");
        },
        0,
        100);

    (void)scheduler.submit("no-retry", 2);
    scheduler.wait();
    const auto jobs = scheduler.jobs();
    CHECK(attempts.load() == 1);
    CHECK(jobs.size() == 1);
    CHECK(jobs[0].status == shard::JobStatus::Failed);
    CHECK(jobs[0].detail.find("retries exhausted") != std::string::npos);
    // A retryable failure does not remove the worker record.
    CHECK(registry.workers().size() == 2);
}

void test_job_history_limit()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    shard::InferenceScheduler scheduler(
        registry,
        [](const shard::WorkerRecord &,
           std::string_view prompt,
           std::uint32_t,
           const shard::StreamHooks &) { return std::string(prompt); },
        0,
        2);

    for (int index = 0; index < 5; ++index)
    {
        (void)scheduler.submit("job", 1);
        scheduler.wait();
    }
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 2);
    CHECK(jobs.front().id == 4);
    CHECK(jobs.back().id == 5);
}

void test_running_jobs_are_not_evicted()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    (void)registry.register_worker({"worker-two", "two", {"127.0.0.1", 9002}});

    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable release;
    int started = 0;
    bool released = false;
    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &,
            std::string_view prompt,
            std::uint32_t,
            const shard::StreamHooks &)
        {
            std::unique_lock lock(mutex);
            ++started;
            ready.notify_all();
            release.wait(lock, [&] { return released; });
            return std::string(prompt);
        },
        0,
        1);

    (void)scheduler.submit("first", 1);
    (void)scheduler.submit("second", 1);
    {
        std::unique_lock lock(mutex);
        ready.wait(lock, [&] { return started == 2; });
        CHECK(scheduler.jobs().size() == 2);
        released = true;
    }
    release.notify_all();
    scheduler.wait();
    CHECK(scheduler.jobs().size() == 1);
}

void test_streaming_hooks_and_cancel()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});

    std::mutex mutex;
    std::condition_variable started_condition;
    bool started = false;
    bool request_id_seen = false;
    std::string received;

    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &,
            std::string_view,
            std::uint32_t,
            const shard::StreamHooks &hooks) -> std::string
        {
            request_id_seen = hooks.request_id != 0;
            hooks.on_chunk("Hel");
            hooks.on_chunk("lo");
            std::unique_lock lock(mutex);
            started = true;
            started_condition.notify_all();
            while (!hooks.cancel_requested())
            {
                started_condition.wait_for(lock, std::chrono::milliseconds(10));
            }
            throw shard::StreamCancelled();
        },
        0,
        10);

    const std::uint64_t job_id =
        scheduler.submit("stream", 1, [&](std::string_view chunk) { received.append(chunk); });
    {
        std::unique_lock lock(mutex);
        started_condition.wait(lock, [&] { return started; });
    }
    CHECK(scheduler.cancel(job_id));
    scheduler.wait();

    CHECK(request_id_seen);
    CHECK(received == "Hello");
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 1);
    CHECK(jobs[0].status == shard::JobStatus::Cancelled);
    CHECK(jobs[0].detail == "cancelled");
    CHECK(registry.workers().front().active_jobs == 0);
    // A finished job cannot be cancelled again.
    CHECK(!scheduler.cancel(job_id));
}

void test_queue_limit_and_queued_cancel()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});

    std::mutex mutex;
    std::condition_variable started_condition;
    std::condition_variable release_condition;
    bool started = false;
    bool released = false;

    shard::InferenceScheduler scheduler(
        registry,
        [&](const shard::WorkerRecord &,
            std::string_view prompt,
            std::uint32_t,
            const shard::StreamHooks &) -> std::string
        {
            std::unique_lock lock(mutex);
            started = true;
            started_condition.notify_all();
            release_condition.wait(lock, [&] { return released; });
            return std::string(prompt);
        },
        0,
        10,
        1);

    (void)scheduler.submit("first", 1);
    {
        std::unique_lock lock(mutex);
        started_condition.wait(lock, [&] { return started; });
    }
    const std::uint64_t queued = scheduler.submit("second", 1);
    expect_error([&] { (void)scheduler.submit("third", 1); }, "queue is full");
    {
        const auto jobs = scheduler.jobs();
        CHECK(jobs.size() == 2);
        CHECK(jobs[1].status == shard::JobStatus::Queued);
    }
    CHECK(scheduler.cancel(queued));
    {
        const auto jobs = scheduler.jobs();
        CHECK(jobs[1].status == shard::JobStatus::Cancelled);
        CHECK(jobs[1].detail == "cancelled before dispatch");
    }
    {
        std::unique_lock lock(mutex);
        released = true;
    }
    release_condition.notify_all();
    scheduler.wait();
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 2);
    CHECK(jobs[0].status == shard::JobStatus::Succeeded);
    CHECK(jobs[1].status == shard::JobStatus::Cancelled);
    CHECK(registry.workers().front().active_jobs == 0);
}

void test_worker_slots_allow_parallel_jobs()
{
    shard::WorkerRegistry registry;
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = 2;
    capabilities.context_size = 2048;
    capabilities.max_tokens = 256;
    capabilities.streaming = true;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}, capabilities});

    std::mutex mutex;
    std::condition_variable started_condition;
    std::condition_variable release_condition;
    int started = 0;
    int active = 0;
    int peak = 0;
    bool released = false;

    shard::InferenceScheduler scheduler(registry,
                                        [&](const shard::WorkerRecord &,
                                            std::string_view prompt,
                                            std::uint32_t,
                                            const shard::StreamHooks &) -> std::string
                                        {
                                            std::unique_lock lock(mutex);
                                            ++started;
                                            ++active;
                                            peak = std::max(peak, active);
                                            started_condition.notify_all();
                                            release_condition.wait(lock, [&] { return released; });
                                            --active;
                                            return std::string(prompt);
                                        });

    (void)scheduler.submit("first", 1);
    (void)scheduler.submit("second", 1);
    (void)scheduler.submit("third", 1);
    {
        std::unique_lock lock(mutex);
        started_condition.wait(lock, [&] { return started == 2; });
    }
    CHECK(registry.workers().front().active_jobs == 2);
    CHECK(!registry.workers().front().has_free_slot());
    {
        const auto jobs = scheduler.jobs();
        CHECK(jobs.size() == 3);
        CHECK(jobs[2].status == shard::JobStatus::Queued);
    }
    {
        std::unique_lock lock(mutex);
        released = true;
    }
    release_condition.notify_all();
    scheduler.wait();

    CHECK(peak == 2);
    CHECK(registry.workers().front().active_jobs == 0);
    const auto jobs = scheduler.jobs();
    CHECK(jobs.size() == 3);
    for (const auto &job : jobs)
    {
        CHECK(job.status == shard::JobStatus::Succeeded);
    }
}

shard::WorkerCapabilities pipeline_capabilities(std::uint32_t first, std::uint32_t last)
{
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = 1;
    capabilities.context_size = 4096;
    capabilities.max_tokens = 64;
    capabilities.streaming = true;
    capabilities.model = "pipe.gguf";
    capabilities.partitioning = true;
    capabilities.model_layers = 24;
    capabilities.first_layer = first;
    capabilities.last_layer = last;
    return capabilities;
}

void test_pipeline_stages_run_in_layer_order()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker(
        {"stage-c", "c", {"127.0.0.1", 9003}, pipeline_capabilities(16, 23)});
    (void)registry.register_worker(
        {"stage-a", "a", {"127.0.0.1", 9001}, pipeline_capabilities(0, 7)});
    (void)registry.register_worker(
        {"stage-b", "b", {"127.0.0.1", 9002}, pipeline_capabilities(8, 15)});

    const shard::PartitionPlan plan = registry.partition_plan(24, "pipe.gguf");
    std::vector<std::string> visited;
    shard::PipelineScheduler pipeline(
        registry,
        [&](const shard::WorkerRecord &worker, std::string_view input, std::uint32_t max_tokens)
        {
            CHECK(max_tokens == 12);
            visited.push_back(worker.identity);
            return std::string(input) + "->" + worker.identity;
        });

    const shard::PipelineResult result = pipeline.run(plan, "start", 12);
    CHECK(visited.size() == 3);
    CHECK(visited[0] == "stage-a");
    CHECK(visited[1] == "stage-b");
    CHECK(visited[2] == "stage-c");
    CHECK(result.stages.size() == 3);
    CHECK(result.text == "start->stage-a->stage-b->stage-c");

    shard::PartitionPlan invalid = plan;
    invalid.assignments.pop_back();
    expect_error([&] { (void)pipeline.run(invalid, "x", 1); }, "cover");
}

void test_pipeline_recovery_repartitions_after_failure()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker(
        {"stage-a", "a", {"127.0.0.1", 9001}, pipeline_capabilities(0, 7)});
    (void)registry.register_worker(
        {"stage-b", "b", {"127.0.0.1", 9002}, pipeline_capabilities(8, 15)});
    (void)registry.register_worker(
        {"stage-c", "c", {"127.0.0.1", 9003}, pipeline_capabilities(16, 23)});

    const shard::PartitionPlan plan = registry.partition_plan(24, "pipe.gguf");
    bool failed_once = false;
    std::vector<std::string> visited;
    shard::PipelineScheduler pipeline(
        registry,
        [&](const shard::WorkerRecord &worker, std::string_view input, std::uint32_t)
        {
            visited.push_back(worker.identity);
            if (worker.identity == "stage-b" && !failed_once)
            {
                failed_once = true;
                throw std::runtime_error("stage-b lost its KV cache");
            }
            return std::string(input) + "->" + worker.identity;
        });

    const shard::PipelineResult result = pipeline.run_recovering(plan, "start", 8);
    CHECK(failed_once);
    CHECK(result.revision == shard::kInitialPartitionRevision + 1);
    CHECK(result.recovered.size() == 1);
    CHECK(result.recovered.front() == "stage-b");
    CHECK(result.stages.size() == 2);
    CHECK(result.text == "start->stage-a->stage-c");
    CHECK(visited.size() >= 4);

    // Removing the only remaining worker cannot be recovered.
    shard::WorkerRegistry single;
    (void)single.register_worker(
        {"only", "o", {"127.0.0.1", 9004}, pipeline_capabilities(0, 23)});
    shard::PipelineScheduler doomed(single,
                                    [](const shard::WorkerRecord &,
                                       std::string_view,
                                       std::uint32_t) -> std::string
                                    {
                                        throw std::runtime_error("always fails");
                                    });
    expect_error([&] { (void)doomed.run_recovering(single.partition_plan(24, "pipe.gguf"),
                                                   "x",
                                                   1); },
                 "recovery");
}

void test_hybrid_scheduler_uses_replicas()
{
    shard::WorkerRegistry registry;
    for (int index = 0; index < 4; ++index)
    {
        shard::WorkerCapabilities capabilities = pipeline_capabilities(0, 23);
        const std::string identity = "replica-" + std::to_string(index);
        (void)registry.register_worker(
            {identity, identity, {"127.0.0.1", static_cast<std::uint16_t>(9100 + index)},
             capabilities});
    }
    const shard::HybridPlan plan =
        shard::make_hybrid_plan(24, {"replica-0", "replica-1", "replica-2", "replica-3"}, 2);
    std::mutex mutex;
    std::vector<std::string> used;
    shard::HybridScheduler scheduler(registry,
                                     [&](const shard::WorkerRecord &worker,
                                         std::string_view input,
                                         std::uint32_t)
                                     {
                                         {
                                             std::lock_guard lock(mutex);
                                             used.push_back(worker.identity);
                                         }
                                         return std::string(input) + "->" + worker.identity;
                                     });
    const shard::HybridResult result =
        scheduler.run(plan, {"one", "two", "three", "four"}, 8);
    CHECK(result.outputs.size() == 4);
    CHECK(result.outputs[0] == "one->replica-0->replica-2");
    CHECK(result.outputs[1] == "two->replica-1->replica-3");
    CHECK(result.outputs[2] == "three->replica-0->replica-2");
    CHECK(result.outputs[3] == "four->replica-1->replica-3");
    CHECK(used.size() == 8);
    CHECK(result.workers.size() == 8);
    expect_error([&] { (void)scheduler.run(plan, {}, 8); }, "at least one prompt");
}

void test_stats_track_queue_and_runtime()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "one", {"127.0.0.1", 9001}});
    shard::InferenceScheduler scheduler(registry,
                                        [](const shard::WorkerRecord &,
                                           std::string_view prompt,
                                           std::uint32_t,
                                           const shard::StreamHooks &)
                                        { return std::string(prompt); });
    const std::uint64_t job = scheduler.submit("stats", 4);
    CHECK(job == 1);
    scheduler.wait();
    const shard::SchedulerStats stats = scheduler.stats();
    CHECK(stats.total == 1);
    CHECK(stats.succeeded == 1);
    CHECK(stats.queued == 0);
    CHECK(stats.running == 0);
    CHECK(stats.average_queue_ms >= 0);
    CHECK(stats.average_runtime_ms >= 0);
}

} // namespace

int main()
{
    test_parallel_round_robin_and_queueing();
    test_failure_classification();
    test_retry_on_worker_unavailable();
    test_retries_disabled();
    test_job_history_limit();
    test_running_jobs_are_not_evicted();
    test_streaming_hooks_and_cancel();
    test_queue_limit_and_queued_cancel();
    test_worker_slots_allow_parallel_jobs();
    test_pipeline_stages_run_in_layer_order();
    test_pipeline_recovery_repartitions_after_failure();
    test_hybrid_scheduler_uses_replicas();
    test_stats_track_queue_and_runtime();
    if (failures != 0)
    {
        std::cerr << failures << " scheduler test(s) failed\n";
        return 1;
    }
    std::cout << "All parallel scheduler tests passed\n";
    return 0;
}
