#include "coordinator/pipeline_jobs.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>

namespace shard
{

std::string_view pipeline_job_status_name(PipelineJobStatus status)
{
    switch (status)
    {
    case PipelineJobStatus::Queued:
        return "queued";
    case PipelineJobStatus::Running:
        return "running";
    case PipelineJobStatus::Succeeded:
        return "succeeded";
    case PipelineJobStatus::Failed:
        return "failed";
    case PipelineJobStatus::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

PipelineJobManager::PipelineJobManager(Executor executor,
                                       std::size_t queue_limit,
                                       std::size_t history_limit)
    : executor_(std::move(executor)), queue_limit_(queue_limit), history_limit_(history_limit)
{
    if (!executor_)
    {
        throw std::invalid_argument("pipeline job manager requires an executor");
    }
    if (queue_limit_ == 0)
    {
        throw std::invalid_argument("pipeline queue limit must be positive");
    }
    worker_ = std::thread(&PipelineJobManager::dispatch_loop, this);
}

PipelineJobManager::~PipelineJobManager()
{
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    work_.notify_all();
    if (worker_.joinable())
    {
        worker_.join();
    }
}

std::uint32_t PipelineJobManager::submit(std::string prompt,
                                         std::uint32_t layers,
                                         std::uint32_t max_tokens,
                                         TextSink on_text)
{
    std::lock_guard lock(mutex_);
    if (queue_.size() >= queue_limit_)
    {
        throw std::runtime_error("pipeline queue is full");
    }
    auto job = std::make_shared<Job>();
    job->id = next_id_++;
    job->prompt = std::move(prompt);
    job->layers = layers;
    job->max_tokens = max_tokens;
    job->on_text = std::move(on_text);
    job->cancelled = std::make_shared<std::atomic_bool>(false);
    job->queued_at = std::chrono::steady_clock::now();
    jobs_[job->id] = job;
    queue_.push_back(job);
    evict_history_locked();
    work_.notify_one();
    return job->id;
}

bool PipelineJobManager::cancel(std::uint32_t id)
{
    std::lock_guard lock(mutex_);
    const auto entry = jobs_.find(id);
    if (entry == jobs_.end())
    {
        return false;
    }
    const auto &job = entry->second;
    if (job->status == PipelineJobStatus::Queued)
    {
        queue_.erase(std::remove(queue_.begin(), queue_.end(), job), queue_.end());
        job->status = PipelineJobStatus::Cancelled;
        job->detail = "cancelled before dispatch";
        idle_.notify_all();
        return true;
    }
    if (job->status == PipelineJobStatus::Running)
    {
        job->cancelled->store(true);
        return true;
    }
    return false;
}

std::vector<PipelineJobSnapshot> PipelineJobManager::jobs() const
{
    std::lock_guard lock(mutex_);
    std::vector<PipelineJobSnapshot> out;
    out.reserve(jobs_.size());
    for (const auto &[id, job] : jobs_)
    {
        out.push_back({id, job->status, job->detail, job->queue_wait, job->runtime});
    }
    return out;
}

PipelineJobStats PipelineJobManager::stats() const
{
    std::lock_guard lock(mutex_);
    PipelineJobStats result;
    result.total = jobs_.size();
    double queue_sum = 0;
    double runtime_sum = 0;
    std::size_t finished = 0;
    for (const auto &[id, job] : jobs_)
    {
        (void)id;
        switch (job->status)
        {
        case PipelineJobStatus::Queued:
            ++result.queued;
            break;
        case PipelineJobStatus::Running:
            ++result.running;
            break;
        case PipelineJobStatus::Succeeded:
            ++result.succeeded;
            break;
        case PipelineJobStatus::Failed:
            ++result.failed;
            break;
        case PipelineJobStatus::Cancelled:
            ++result.cancelled;
            break;
        }
        if (job->status == PipelineJobStatus::Succeeded ||
            job->status == PipelineJobStatus::Failed || job->status == PipelineJobStatus::Cancelled)
        {
            queue_sum += static_cast<double>(job->queue_wait.count());
            runtime_sum += static_cast<double>(job->runtime.count());
            ++finished;
        }
    }
    if (finished > 0)
    {
        result.average_queue_ms = queue_sum / static_cast<double>(finished);
        result.average_runtime_ms = runtime_sum / static_cast<double>(finished);
    }
    return result;
}

void PipelineJobManager::wait()
{
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return queue_.empty() && !active_; });
}

void PipelineJobManager::evict_history_locked()
{
    while (jobs_.size() > history_limit_)
    {
        const auto oldest =
            std::find_if(jobs_.begin(),
                         jobs_.end(),
                         [](const auto &entry)
                         {
                             return entry.second->status != PipelineJobStatus::Queued &&
                                    entry.second->status != PipelineJobStatus::Running;
                         });
        if (oldest == jobs_.end())
        {
            return;
        }
        jobs_.erase(oldest);
    }
}

void PipelineJobManager::dispatch_loop()
{
    while (true)
    {
        std::shared_ptr<Job> job;
        {
            std::unique_lock lock(mutex_);
            work_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
            if (stopping_ && queue_.empty())
            {
                return;
            }
            job = queue_.front();
            queue_.pop_front();
            job->status = PipelineJobStatus::Running;
            job->running_at = std::chrono::steady_clock::now();
            job->queue_wait = std::chrono::duration_cast<std::chrono::milliseconds>(
                job->running_at - job->queued_at);
            active_ = job;
        }

        bool ok = false;
        std::string text;
        std::string error;
        try
        {
            text = executor_(
                job->prompt, job->layers, job->max_tokens, job->id, job->on_text, job->cancelled);
            ok = true;
        }
        catch (const std::exception &exception)
        {
            error = exception.what();
        }

        {
            std::lock_guard lock(mutex_);
            const auto finished_at = std::chrono::steady_clock::now();
            job->runtime = std::chrono::duration_cast<std::chrono::milliseconds>(finished_at -
                                                                                 job->running_at);
            if (job->cancelled->load())
            {
                job->status = PipelineJobStatus::Cancelled;
                job->detail = "cancelled";
            }
            else if (ok)
            {
                job->status = PipelineJobStatus::Succeeded;
                job->detail = std::move(text);
            }
            else
            {
                job->status = PipelineJobStatus::Failed;
                job->detail = std::move(error);
            }
            active_.reset();
            idle_.notify_all();
        }
    }
}

} // namespace shard
