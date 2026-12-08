#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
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

enum class PipelineJobStatus
{
    Queued,
    Running,
    Succeeded,
    Failed,
    Cancelled,
};

struct PipelineJobSnapshot
{
    std::uint32_t id = 0;
    PipelineJobStatus status = PipelineJobStatus::Queued;
    std::string detail;
    std::chrono::milliseconds queue_wait{0};
    std::chrono::milliseconds runtime{0};
};

struct PipelineJobStats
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

[[nodiscard]] std::string_view pipeline_job_status_name(PipelineJobStatus status);

// Runs one pipeline job at a time. Submissions wait in a bounded queue.
class PipelineJobManager
{
public:
    using TextSink = std::function<void(std::string_view)>;
    using Executor = std::function<std::string(std::string_view prompt,
                                               std::uint32_t layers,
                                               std::uint32_t max_tokens,
                                               std::uint32_t request_id,
                                               TextSink on_text,
                                               std::shared_ptr<std::atomic_bool> cancelled)>;

    PipelineJobManager(Executor executor,
                       std::size_t queue_limit = 64,
                       std::size_t history_limit = 1000);
    ~PipelineJobManager();

    PipelineJobManager(const PipelineJobManager &) = delete;
    PipelineJobManager &operator=(const PipelineJobManager &) = delete;

    [[nodiscard]] std::uint32_t submit(std::string prompt,
                                       std::uint32_t layers,
                                       std::uint32_t max_tokens,
                                       TextSink on_text = {});
    [[nodiscard]] bool cancel(std::uint32_t id);
    [[nodiscard]] std::vector<PipelineJobSnapshot> jobs() const;
    [[nodiscard]] PipelineJobStats stats() const;
    void wait();

private:
    struct Job
    {
        std::uint32_t id = 0;
        std::string prompt;
        std::uint32_t layers = 0;
        std::uint32_t max_tokens = 0;
        TextSink on_text;
        std::shared_ptr<std::atomic_bool> cancelled;
        PipelineJobStatus status = PipelineJobStatus::Queued;
        std::string detail;
        std::chrono::steady_clock::time_point queued_at = std::chrono::steady_clock::now();
        std::chrono::steady_clock::time_point running_at;
        std::chrono::milliseconds queue_wait{0};
        std::chrono::milliseconds runtime{0};
    };

    void dispatch_loop();
    void evict_history_locked();

    Executor executor_;
    std::size_t queue_limit_;
    std::size_t history_limit_;
    mutable std::mutex mutex_;
    std::condition_variable work_;
    std::condition_variable idle_;
    std::deque<std::shared_ptr<Job>> queue_;
    std::map<std::uint32_t, std::shared_ptr<Job>> jobs_;
    std::shared_ptr<Job> active_;
    std::uint32_t next_id_ = 1;
    bool stopping_ = false;
    std::thread worker_;
};

} // namespace shard
