#include "coordinator/scheduler.hpp"

#include "common/network.hpp"
#include "common/protocol.hpp"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace shard
{

std::string_view job_status_name(JobStatus status)
{
    switch (status)
    {
    case JobStatus::Running:
        return "running";
    case JobStatus::Succeeded:
        return "succeeded";
    case JobStatus::Failed:
        return "failed";
    case JobStatus::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

InferenceScheduler::InferenceScheduler(WorkerRegistry &registry,
                                       Callback callback,
                                       std::size_t retries,
                                       std::size_t job_history_limit)
    : registry_(registry), callback_(std::move(callback)), retries_(retries),
      job_history_limit_(job_history_limit)
{
    if (!callback_)
    {
        throw std::invalid_argument("inference scheduler requires a callback");
    }
    if (job_history_limit_ == 0)
    {
        throw std::invalid_argument("job history limit must be positive");
    }
}

InferenceScheduler::~InferenceScheduler()
{
    wait();
}

std::uint64_t
InferenceScheduler::submit(std::string prompt, std::uint32_t max_tokens, ChunkSink on_chunk)
{
    if (prompt.empty())
    {
        throw std::invalid_argument("prompt must not be empty");
    }
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    const auto worker = registry_.acquire_worker();
    if (!worker)
    {
        if (registry_.workers().empty())
        {
            throw std::runtime_error("no workers are registered");
        }
        throw std::runtime_error("all registered workers are busy");
    }

    auto cancelled = std::make_shared<std::atomic_bool>(false);
    std::lock_guard lock(mutex_);
    const std::uint64_t job_id = next_job_id_++;
    const std::uint32_t request_id = next_request_id_++;
    jobs_.emplace(job_id,
                  JobSnapshot{job_id, worker->identity, JobStatus::Running, "inference running"});
    cancel_flags_[job_id] = cancelled;
    evict_history_locked();
    ++active_jobs_;
    try
    {
        std::thread thread(&InferenceScheduler::run,
                           this,
                           job_id,
                           *worker,
                           std::move(prompt),
                           max_tokens,
                           request_id,
                           std::move(on_chunk),
                           cancelled);
        thread.detach();
    }
    catch (...)
    {
        --active_jobs_;
        jobs_.erase(job_id);
        cancel_flags_.erase(job_id);
        registry_.release_worker(worker->identity, worker->fingerprint);
        idle_.notify_all();
        throw;
    }
    return job_id;
}

bool InferenceScheduler::cancel(std::uint64_t job_id)
{
    std::lock_guard lock(mutex_);
    const auto flag = cancel_flags_.find(job_id);
    if (flag == cancel_flags_.end())
    {
        return false;
    }
    flag->second->store(true);
    return true;
}

std::vector<JobSnapshot> InferenceScheduler::jobs() const
{
    std::lock_guard lock(mutex_);
    std::vector<JobSnapshot> result;
    result.reserve(jobs_.size());
    for (const auto &[id, job] : jobs_)
    {
        (void)id;
        result.push_back(job);
    }
    return result;
}

void InferenceScheduler::wait()
{
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return active_jobs_ == 0; });
}

void InferenceScheduler::evict_history_locked()
{
    while (jobs_.size() > job_history_limit_)
    {
        const auto oldest = std::find_if(jobs_.begin(),
                                         jobs_.end(),
                                         [](const auto &entry)
                                         { return entry.second.status != JobStatus::Running; });
        if (oldest == jobs_.end())
        {
            return;
        }
        jobs_.erase(oldest);
    }
}

void InferenceScheduler::set_job_worker(std::uint64_t job_id, std::string_view worker)
{
    std::lock_guard lock(mutex_);
    const auto job = jobs_.find(job_id);
    if (job != jobs_.end())
    {
        job->second.worker = worker;
    }
}

void InferenceScheduler::finish_job(std::uint64_t job_id,
                                    JobStatus status,
                                    std::string detail) noexcept
{
    {
        std::lock_guard lock(mutex_);
        const auto job = jobs_.find(job_id);
        if (job != jobs_.end())
        {
            job->second.status = status;
            job->second.detail = std::move(detail);
        }
        cancel_flags_.erase(job_id);
        if (active_jobs_ > 0)
        {
            --active_jobs_;
        }
        evict_history_locked();
    }
    idle_.notify_all();
}

void InferenceScheduler::run(std::uint64_t job_id,
                             WorkerRecord worker,
                             std::string prompt,
                             std::uint32_t max_tokens,
                             std::uint32_t request_id,
                             ChunkSink on_chunk,
                             std::shared_ptr<std::atomic_bool> cancelled) noexcept
{
    JobStatus status = JobStatus::Succeeded;
    std::string detail;
    const StreamHooks hooks{
        request_id, std::move(on_chunk), [cancelled] { return cancelled->load(); }};
    try
    {
        std::size_t attempt = 0;
        while (true)
        {
            if (cancelled->load())
            {
                registry_.release_worker(worker.identity, worker.fingerprint);
                status = JobStatus::Cancelled;
                detail = "cancelled before dispatch";
                break;
            }
            try
            {
                detail = callback_(worker, prompt, max_tokens, hooks);
                registry_.release_worker(worker.identity, worker.fingerprint);
                break;
            }
            catch (const StreamCancelled &)
            {
                registry_.release_worker(worker.identity, worker.fingerprint);
                status = JobStatus::Cancelled;
                detail = "cancelled";
                break;
            }
            catch (const WorkerUnavailable &error)
            {
                registry_.release_worker(worker.identity, worker.fingerprint);
                if (attempt >= retries_)
                {
                    status = JobStatus::Failed;
                    detail = "worker unavailable, retries exhausted: " + std::string(error.what());
                    break;
                }
                ++attempt;
                auto next = registry_.acquire_worker(worker.identity);
                if (!next)
                {
                    next = registry_.acquire_worker();
                }
                if (!next)
                {
                    status = JobStatus::Failed;
                    detail = "worker unavailable, retries exhausted: no ready worker (" +
                             std::string(error.what()) + ")";
                    break;
                }
                worker = *next;
                set_job_worker(job_id, worker.identity);
            }
            catch (const RemoteWorkerError &error)
            {
                registry_.release_worker(worker.identity, worker.fingerprint);
                status = JobStatus::Failed;
                detail = "worker error: " + std::string(error.what());
                break;
            }
            catch (const std::exception &error)
            {
                registry_.remove(worker.identity, worker.fingerprint);
                status = JobStatus::Failed;
                detail = "transport error: " + std::string(error.what());
                break;
            }
            catch (...)
            {
                registry_.remove(worker.identity, worker.fingerprint);
                status = JobStatus::Failed;
                detail = "transport error: unknown failure";
                break;
            }
        }
    }
    catch (...)
    {
        status = JobStatus::Failed;
        detail = "transport error: unknown failure";
    }
    finish_job(job_id, status, std::move(detail));
}

} // namespace shard
