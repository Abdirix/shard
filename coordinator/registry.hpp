#pragma once

#include "common/network.hpp"
#include "common/partition.hpp"
#include "common/protocol.hpp"

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace shard
{

struct WorkerRecord
{
    std::string identity;
    std::string fingerprint;
    Endpoint endpoint;
    WorkerCapabilities capabilities;
    std::size_t active_jobs = 0;
    std::chrono::steady_clock::time_point last_seen = std::chrono::steady_clock::now();

    WorkerRecord() = default;
    WorkerRecord(std::string id,
                 std::string certificate_fingerprint,
                 Endpoint worker_endpoint,
                 WorkerCapabilities worker_capabilities = {})
        : identity(std::move(id)), fingerprint(std::move(certificate_fingerprint)),
          endpoint(std::move(worker_endpoint)), capabilities(std::move(worker_capabilities))
    {
    }

    [[nodiscard]] std::size_t capacity() const noexcept
    {
        return capabilities.slots == 0 ? 1 : capabilities.slots;
    }
    [[nodiscard]] bool has_free_slot() const noexcept
    {
        return active_jobs < capacity();
    }
};

// Placement constraints for a job. Empty or zero values match any worker.
struct WorkerQuery
{
    std::string_view required_model;
    std::uint32_t min_context = 0;
    std::uint16_t required_max_tokens = 0;
    std::string_view excluded_identity;
};

// Age of a registry record at the time of the call.
[[nodiscard]] std::chrono::seconds worker_age(const WorkerRecord &worker);

// One pipeline stage and its interchangeable replicas. The first replica is
// the active one; the rest can be promoted after a failure.
struct PipelineStage
{
    LayerRange layers;
    std::vector<WorkerRecord> replicas;
    std::uint64_t model_hash = 0;
};

struct PipelineTopology
{
    std::uint32_t total_layers = 0;
    std::vector<PipelineStage> stages;
};

enum class RegistrationResult
{
    Added,
    Refreshed,
};

class WorkerRegistry
{
public:
    [[nodiscard]] RegistrationResult register_worker(WorkerRecord worker);
    [[nodiscard]] std::vector<WorkerRecord> workers() const;
    [[nodiscard]] std::optional<WorkerRecord> first_worker() const;
    // When excluded_identity is set, that worker is skipped (used to move a
    // failed job to another ready worker).
    [[nodiscard]] std::optional<WorkerRecord>
    acquire_worker(std::string_view excluded_identity = {});
    // As above, but also applies model/context/token constraints and chooses
    // the least-loaded matching worker.
    [[nodiscard]] std::optional<WorkerRecord> acquire_worker_matching(const WorkerQuery &query);
    // Builds a pipeline plan from ready workers that advertise partitioning
    // for the given model and total layer count. Throws when the advertised
    // ranges do not form one contiguous, complete model.
    [[nodiscard]] PartitionPlan partition_plan(std::uint32_t total_layers,
                                               std::string_view model = {}) const;
    // Builds the real pipeline topology, grouping workers that advertise the
    // same layer range into active/standby replicas.
    [[nodiscard]] PipelineTopology
    pipeline_topology(std::uint32_t total_layers,
                      std::string_view model = {},
                      std::uint64_t required_model_hash = 0) const;
    // Number of jobs currently holding a slot on any worker.
    [[nodiscard]] std::size_t active_job_count() const;
    void release_worker(std::string_view identity, std::string_view fingerprint);
    void remove(std::string_view identity, std::string_view fingerprint);
    [[nodiscard]] std::vector<WorkerRecord> prune_expired(std::chrono::seconds lease);

private:
    mutable std::mutex mutex_;
    std::vector<WorkerRecord> workers_;
    std::size_t next_worker_ = 0;
};

} // namespace shard
