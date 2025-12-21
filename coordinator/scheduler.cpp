#include "coordinator/scheduler.hpp"

#include "common/network.hpp"
#include "common/protocol.hpp"

#include <exception>
#include <stdexcept>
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
    }
    return "unknown";
}

InferenceScheduler::InferenceScheduler(WorkerRegistry &registry, Callback callback)
    : registry_(registry), callback_(std::move(callback))
{
    if (!callback_)
    {
        throw std::invalid_argument("inference scheduler requires a callback");
    }
}

InferenceScheduler::~InferenceScheduler()
{
    wait();
}

std::uint64_t InferenceScheduler::submit(std::string prompt, std::uint32_t max_tokens)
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

    std::lock_guard lock(mutex_);
    const std::uint64_t job_id = next_job_id_++;
    jobs_.emplace(job_id,
                  JobSnapshot{job_id, worker->identity, JobStatus::Running, "inference running"});
    try
    {
        threads_.emplace_back(
            &InferenceScheduler::run, this, job_id, *worker, std::move(prompt), max_tokens);
    }
    catch (...)
    {
        jobs_.erase(job_id);
        registry_.release_worker(worker->identity, worker->fingerprint);
        throw;
    }
    return job_id;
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
    std::vector<std::thread> threads;
    {
        std::lock_guard lock(mutex_);
        threads.swap(threads_);
    }
    for (std::thread &thread : threads)
    {
        if (thread.joinable())
        {
            thread.join();
        }
    }
}

void InferenceScheduler::run(std::uint64_t job_id,
                             WorkerRecord worker,
                             std::string prompt,
                             std::uint32_t max_tokens) noexcept
{
    JobStatus status = JobStatus::Succeeded;
    std::string detail;
    bool remove_worker = false;
    try
    {
        detail = callback_(worker, prompt, max_tokens);
    }
    catch (const RemoteWorkerError &error)
    {
        status = JobStatus::Failed;
        detail = "worker error: " + std::string(error.what());
    }
    catch (const std::exception &error)
    {
        status = JobStatus::Failed;
        detail = "transport error: " + std::string(error.what());
        remove_worker = true;
    }
    catch (...)
    {
        status = JobStatus::Failed;
        detail = "transport error: unknown failure";
        remove_worker = true;
    }

    if (remove_worker)
    {
        registry_.remove(worker.identity, worker.fingerprint);
    }
    else
    {
        registry_.release_worker(worker.identity, worker.fingerprint);
    }
    std::lock_guard lock(mutex_);
    const auto job = jobs_.find(job_id);
    if (job != jobs_.end())
    {
        job->second.status = status;
        job->second.detail = std::move(detail);
    }
}

} // namespace shard
