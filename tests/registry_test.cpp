#include "coordinator/registry.hpp"

#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <string_view>
#include <thread>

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

void test_registration_lifecycle()
{
    shard::WorkerRegistry registry;
    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.2", 9001}}) ==
          shard::RegistrationResult::Added);
    CHECK(registry.workers().size() == 1);

    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.3", 9002}}) ==
          shard::RegistrationResult::Refreshed);
    const auto refreshed = registry.first_worker();
    CHECK(refreshed.has_value());
    CHECK(refreshed->endpoint.host == "10.0.0.3");
    CHECK(refreshed->endpoint.port == 9002);

    expect_error(
        [&]
        { (void)registry.register_worker({"worker-one", "fingerprint-b", {"10.0.0.4", 9003}}); },
        "another certificate");
    CHECK(registry.workers().size() == 1);

    registry.remove("worker-one", "wrong-fingerprint");
    CHECK(registry.workers().size() == 1);
    registry.remove("worker-one", "fingerprint-a");
    CHECK(registry.workers().empty());
}

void test_last_seen_and_lease_pruning()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.2", 9001}});
    const auto fresh = registry.first_worker();
    CHECK(fresh.has_value());
    CHECK(shard::worker_age(*fresh) <= std::chrono::seconds{1});

    // A disabled lease never removes anything.
    CHECK(registry.prune_expired(std::chrono::seconds{0}).empty());
    CHECK(registry.prune_expired(std::chrono::seconds{-5}).empty());
    CHECK(registry.workers().size() == 1);

    // A fresh worker survives a lease that has not elapsed.
    CHECK(registry.prune_expired(std::chrono::seconds{60}).empty());
    CHECK(registry.workers().size() == 1);

    // A heartbeat refresh pushes last_seen forward.
    std::this_thread::sleep_for(std::chrono::milliseconds{1100});
    CHECK(registry.register_worker({"worker-one", "fingerprint-a", {"10.0.0.3", 9002}}) ==
          shard::RegistrationResult::Refreshed);
    CHECK(registry.prune_expired(std::chrono::seconds{1}).empty());
    CHECK(registry.workers().size() == 1);

    // Without a refresh the same worker becomes stale and is pruned.
    std::this_thread::sleep_for(std::chrono::milliseconds{1100});
    const auto removed = registry.prune_expired(std::chrono::seconds{1});
    CHECK(removed.size() == 1);
    CHECK(removed.front().identity == "worker-one");
    CHECK(registry.workers().empty());
}

void test_capacity_and_matching()
{
    shard::WorkerRegistry registry;
    shard::WorkerCapabilities small;
    small.protocol_version = shard::kProtocolVersion;
    small.slots = 2;
    small.context_size = 2048;
    small.max_tokens = 128;
    small.model = "small.gguf";
    (void)registry.register_worker({"worker-small", "small", {"10.0.0.2", 9001}, small});

    shard::WorkerCapabilities large;
    large.protocol_version = shard::kProtocolVersion;
    large.slots = 1;
    large.context_size = 8192;
    large.max_tokens = 256;
    large.model = "large.gguf";
    (void)registry.register_worker({"worker-large", "large", {"10.0.0.3", 9002}, large});

    // Least-loaded placement spreads the first two jobs across both workers.
    const auto first = registry.acquire_worker_matching({});
    const auto second = registry.acquire_worker_matching({});
    CHECK(first.has_value());
    CHECK(second.has_value());
    CHECK(first->identity != second->identity);
    CHECK(registry.active_job_count() == 2);

    // The small worker has a second slot; the large worker is full.
    const auto third = registry.acquire_worker_matching({});
    CHECK(third.has_value());
    CHECK(third->identity == "worker-small");
    CHECK(registry.active_job_count() == 3);
    CHECK(!registry.acquire_worker_matching({}).has_value());

    // Model and context constraints select a compatible worker.
    CHECK(!registry.acquire_worker_matching({"large.gguf", 4096, 256, {}}).has_value());
    registry.release_worker("worker-large", "large");
    const auto large_worker = registry.acquire_worker_matching({"large.gguf", 4096, 256, {}});
    CHECK(large_worker.has_value());
    CHECK(large_worker->identity == "worker-large");
    CHECK(registry.active_job_count() == 3);

    // Requests larger than a worker's advertised token limit do not match it.
    registry.release_worker("worker-small", "small");
    registry.release_worker("worker-small", "small");
    registry.release_worker("worker-large", "large");
    const auto big = registry.acquire_worker_matching({{}, 0, 200, {}});
    CHECK(big.has_value());
    CHECK(big->identity == "worker-large");
    CHECK(registry.active_job_count() == 1);

    registry.release_worker("worker-large", "large");
    CHECK(registry.active_job_count() == 0);
}

shard::WorkerCapabilities partition_stage(const std::string &model,
                                          std::uint32_t total,
                                          std::uint32_t first,
                                          std::uint32_t last)
{
    shard::WorkerCapabilities capabilities;
    capabilities.protocol_version = shard::kProtocolVersion;
    capabilities.slots = 1;
    capabilities.context_size = 4096;
    capabilities.max_tokens = 128;
    capabilities.streaming = true;
    capabilities.model = model;
    capabilities.partitioning = true;
    capabilities.model_layers = total;
    capabilities.first_layer = first;
    capabilities.last_layer = last;
    capabilities.model_hash = 0xABCDULL;
    return capabilities;
}

void test_partition_plan()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker(
        {"stage-a", "a", {"10.0.0.2", 9001}, partition_stage("model.gguf", 24, 0, 7)});
    (void)registry.register_worker(
        {"stage-c", "c", {"10.0.0.4", 9003}, partition_stage("model.gguf", 24, 16, 23)});
    (void)registry.register_worker(
        {"stage-b", "b", {"10.0.0.3", 9002}, partition_stage("model.gguf", 24, 8, 15)});
    // A stage for another model is ignored.
    (void)registry.register_worker(
        {"other", "d", {"10.0.0.5", 9004}, partition_stage("other.gguf", 24, 0, 23)});

    const shard::PartitionPlan plan = registry.partition_plan(24, "model.gguf");
    CHECK(plan.assignments.size() == 3);
    CHECK(plan.assignments[0].worker == "stage-a");
    CHECK(plan.assignments[1].worker == "stage-b");
    CHECK(plan.assignments[2].worker == "stage-c");
    CHECK(shard::format_partition_plan(plan) ==
          "24 layers: stage-a=0-7 stage-b=8-15 stage-c=16-23");

    expect_error([&] { (void)registry.partition_plan(16, "model.gguf"); }, "no assignments");
    expect_error([&] { (void)registry.partition_plan(24, "missing.gguf"); }, "no assignments");

    // A gap is rejected instead of silently dropping layers.
    shard::WorkerRegistry gapped;
    (void)gapped.register_worker(
        {"stage-a", "a", {"10.0.0.2", 9001}, partition_stage("model.gguf", 24, 0, 7)});
    (void)gapped.register_worker(
        {"stage-b", "b", {"10.0.0.3", 9002}, partition_stage("model.gguf", 24, 9, 23)});
    expect_error([&] { (void)gapped.partition_plan(24, "model.gguf"); }, "not contiguous");
}

void test_pipeline_topology()
{
    shard::WorkerRegistry registry;
    (void)registry.register_worker(
        {"stage-a", "a", {"10.0.0.2", 9001}, partition_stage("model.gguf", 16, 0, 7)});
    (void)registry.register_worker(
        {"stage-b", "b", {"10.0.0.3", 9002}, partition_stage("model.gguf", 16, 0, 7)});
    (void)registry.register_worker(
        {"stage-c", "c", {"10.0.0.4", 9003}, partition_stage("model.gguf", 16, 8, 15)});

    const shard::PipelineTopology topology = registry.pipeline_topology(16);
    CHECK(topology.stages.size() == 2);
    CHECK(topology.stages[0].layers.first == 0);
    CHECK(topology.stages[0].layers.last == 7);
    CHECK(topology.stages[0].replicas.size() == 2);
    CHECK(topology.stages[0].replicas.front().identity == "stage-a");
    CHECK(topology.stages[1].replicas.size() == 1);
    CHECK(topology.stages[1].replicas.front().identity == "stage-c");

    auto wrong_hash = partition_stage("model.gguf", 16, 0, 7);
    wrong_hash.model_hash = 0xFFFFULL;
    (void)registry.register_worker({"stage-d", "d", {"10.0.0.5", 9004}, wrong_hash});
    expect_error([&] { (void)registry.pipeline_topology(16); }, "different model hashes");
}

} // namespace

int main()
{
    test_registration_lifecycle();
    test_last_seen_and_lease_pruning();
    test_capacity_and_matching();
    test_partition_plan();
    test_pipeline_topology();
    if (failures != 0)
    {
        std::cerr << failures << " registry test(s) failed\n";
        return 1;
    }
    std::cout << "All worker registry tests passed\n";
    return 0;
}
