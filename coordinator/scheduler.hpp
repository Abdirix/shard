#pragma once

#include "coordinator/registry.hpp"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace shard
{

enum class JobStatus
{
    Running,
    Succeeded,
    Failed,
};

struct JobSnapshot
{
    std::uint64_t id;
    std::string worker;
    JobStatus status;
    std::string detail;
};

[[nodiscard]] std::string_view job_status_name(JobStatus status);

class InferenceScheduler
{
public:
    using Callback =
        std::function<std::string(const WorkerRecord &, std::string_view, std::uint32_t)>;

    InferenceScheduler(WorkerRegistry &registry,
                       Callback callback,
                       std::size_t retries = 1,
                       std::size_t job_history_limit = 1000);
    ~InferenceScheduler();

    InferenceScheduler(const InferenceScheduler &) = delete;
    InferenceScheduler &operator=(const InferenceScheduler &) = delete;

    [[nodiscard]] std::uint64_t submit(std::string prompt, std::uint32_t max_tokens);
    [[nodiscard]] std::vector<JobSnapshot> jobs() const;
    void wait();

private:
    void run(std::uint64_t job_id,
             WorkerRecord worker,
             std::string prompt,
             std::uint32_t max_tokens) noexcept;
    void finish_job(std::uint64_t job_id, JobStatus status, std::string detail) noexcept;
    void set_job_worker(std::uint64_t job_id, std::string_view worker);
    void evict_history_locked();

    WorkerRegistry &registry_;
    Callback callback_;
    std::size_t retries_;
    std::size_t job_history_limit_;
    mutable std::mutex mutex_;
    std::condition_variable idle_;
    std::map<std::uint64_t, JobSnapshot> jobs_;
    std::size_t active_jobs_ = 0;
    std::uint64_t next_job_id_ = 1;
};

} // namespace shard
