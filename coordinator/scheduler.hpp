#pragma once

#include "coordinator/registry.hpp"

#include <chrono>
#include <condition_variable>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace shard
{

enum class JobStatus
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
};

struct JobSnapshot
{
    std::uint64_t id;
    std::string worker;
    JobStatus status;
    std::string detail;
    std::chrono::milliseconds queue_wait{0};
    std::chrono::milliseconds runtime{0};
};

struct SchedulerStats
{
    std::size_t total = 0;
    std::size_t queued = 0;
    std::size_t running = 0;
    std::size_t succeeded = 0;
    std::size_t failed = 0;
    std::size_t cancelled = 0;
    double average_queue_ms = 0;
    double average_runtime_ms = 0;
};

[[nodiscard]] std::string_view job_status_name(JobStatus status);

// One stage of a pipeline job. Until tensor handoff is available, the output
// text of a stage is passed to the next stage as its prompt.
struct PipelineStageResult
{
    std::string worker;
    std::string output;
};

struct PipelineResult
{
    std::string text;
    std::vector<PipelineStageResult> stages;
    std::uint64_t revision = kInitialPartitionRevision;
    std::vector<std::string> recovered;
};

struct HybridResult
{
    std::vector<std::string> outputs;
    std::vector<std::string> workers;
};

// Runs several prompts through a hybrid plan. Each prompt uses one replica per
// stage, chosen round-robin so replicas serve separate prompts concurrently.
class HybridScheduler
{
public:
    using StageCallback = std::function<std::string(
        const WorkerRecord &, std::string_view, std::uint32_t)>;

    HybridScheduler(WorkerRegistry &registry, StageCallback callback);

    [[nodiscard]] HybridResult run(const HybridPlan &plan,
                                   const std::vector<std::string> &prompts,
                                   std::uint32_t max_tokens) const;

private:
    WorkerRegistry &registry_;
    StageCallback callback_;
};

// Runs a prompt through the workers in a partition plan in layer order.
class PipelineScheduler
{
public:
    using StageCallback = std::function<std::string(
        const WorkerRecord &, std::string_view, std::uint32_t)>;

    PipelineScheduler(WorkerRegistry &registry, StageCallback callback);

    [[nodiscard]] PipelineResult
    run(const PartitionPlan &plan, std::string_view prompt, std::uint32_t max_tokens) const;

    // Runs a pipeline and, when a stage fails, removes that stage, re-splits
    // the remaining workers, and replays the prompt on the new revision.
    [[nodiscard]] PipelineResult run_recovering(const PartitionPlan &plan,
                                                std::string_view prompt,
                                                std::uint32_t max_tokens,
                                                std::size_t max_attempts = 3) const;

private:
    WorkerRegistry &registry_;
    StageCallback callback_;
};

class InferenceScheduler
{
public:
    using Callback = std::function<std::string(
        const WorkerRecord &, std::string_view, std::uint32_t, const StreamHooks &)>;

    InferenceScheduler(WorkerRegistry &registry,
                       Callback callback,
                       std::size_t retries = 1,
                       std::size_t job_history_limit = 1000,
                       std::size_t queue_limit = 64);
    ~InferenceScheduler();

    InferenceScheduler(const InferenceScheduler &) = delete;
    InferenceScheduler &operator=(const InferenceScheduler &) = delete;

    [[nodiscard]] std::uint64_t
    submit(std::string prompt, std::uint32_t max_tokens, ChunkSink on_chunk = {});
    // Requests cancellation of a queued or running job. Returns false for
    // unknown or already finished jobs.
    [[nodiscard]] bool cancel(std::uint64_t job_id);
    [[nodiscard]] std::vector<JobSnapshot> jobs() const;
    [[nodiscard]] SchedulerStats stats() const;
    // Waits until the queue is empty and no job is running.
    void wait();

private:
    struct PendingJob
    {
        std::uint64_t id = 0;
        std::uint32_t request_id = 0;
        std::string prompt;
        std::uint32_t max_tokens = 0;
        ChunkSink on_chunk;
        std::shared_ptr<std::atomic_bool> cancelled;
        std::chrono::steady_clock::time_point queued_at = std::chrono::steady_clock::now();
    };

    void dispatch_loop() noexcept;
    void start_job_locked(PendingJob job, WorkerRecord worker);
    void notify_capacity();
    void run(std::uint64_t job_id,
             WorkerRecord worker,
             std::string prompt,
             std::uint32_t max_tokens,
             std::uint32_t request_id,
             ChunkSink on_chunk,
             std::shared_ptr<std::atomic_bool> cancelled) noexcept;
    void finish_job(std::uint64_t job_id, JobStatus status, std::string detail) noexcept;
    void set_job_worker(std::uint64_t job_id, std::string_view worker);
    void evict_history_locked();

    WorkerRegistry &registry_;
    Callback callback_;
    std::size_t retries_;
    std::size_t job_history_limit_;
    std::size_t queue_limit_;
    mutable std::mutex mutex_;
    std::condition_variable idle_;
    std::condition_variable work_;
    std::map<std::uint64_t, JobSnapshot> jobs_;
    std::map<std::uint64_t, std::shared_ptr<std::atomic_bool>> cancel_flags_;
    std::map<std::uint64_t, std::chrono::steady_clock::time_point> running_since_;
    std::deque<PendingJob> queue_;
    std::thread dispatcher_;
    std::size_t active_jobs_ = 0;
    bool stopping_ = false;
    std::uint64_t next_job_id_ = 1;
    std::uint32_t next_request_id_ = 1;
};

} // namespace shard
