#include "coordinator/scheduler.hpp"

#include "common/network.hpp"
#include "common/protocol.hpp"

#include <algorithm>
#include <chrono>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace shard
{

std::string_view job_status_name(JobStatus status)
{
    switch (status)
    {
    case JobStatus::Queued:
        return "queued";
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

HybridScheduler::HybridScheduler(WorkerRegistry &registry, StageCallback callback)
    : registry_(registry), callback_(std::move(callback))
{
    if (!callback_)
    {
        throw std::invalid_argument("hybrid scheduler requires a stage callback");
    }
}

HybridResult HybridScheduler::run(const HybridPlan &plan,
                                  const std::vector<std::string> &prompts,
                                  std::uint32_t max_tokens) const
{
    validate_hybrid_plan(plan);
    if (prompts.empty())
    {
        throw std::invalid_argument("hybrid run requires at least one prompt");
    }
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw std::invalid_argument("max tokens must be between 1 and 256");
    }
    const auto workers = registry_.workers();
    const auto find_worker = [&](const std::string &identity) -> const WorkerRecord &
    {
        const auto worker = std::find_if(workers.begin(),
                                         workers.end(),
                                         [&](const WorkerRecord &candidate)
                                         { return candidate.identity == identity; });
        if (worker == workers.end())
        {
            throw std::runtime_error("hybrid stage worker is not registered: " + identity);
        }
        return *worker;
    };

    HybridResult result;
    result.outputs.resize(prompts.size());
    result.workers.reserve(prompts.size() * plan.stages.size());
    std::vector<std::exception_ptr> errors(prompts.size());
    std::atomic_size_t next{0};
    const std::size_t thread_count = std::min(prompts.size(), std::size_t{8});
    std::vector<std::thread> threads;
    threads.reserve(thread_count);
    const auto work = [&]
    {
        while (true)
        {
            const std::size_t index = next.fetch_add(1);
            if (index >= prompts.size())
            {
                return;
            }
            try
            {
                std::string input = prompts[index];
                for (const auto &stage : plan.stages)
                {
                    const std::string &identity = stage.replicas[index % stage.replicas.size()];
                    const WorkerRecord &worker = find_worker(identity);
                    if (!worker.has_free_slot())
                    {
                        throw std::runtime_error("hybrid stage worker is busy: " + identity);
                    }
                    input = callback_(worker, input, max_tokens);
                }
                result.outputs[index] = std::move(input);
            }
            catch (...)
            {
                errors[index] = std::current_exception();
            }
        }
    };
    try
    {
        for (std::size_t index = 0; index < thread_count; ++index)
        {
            threads.emplace_back(work);
        }
    }
    catch (...)
    {
        for (auto &thread : threads)
        {
            thread.join();
        }
        throw;
    }
    for (auto &thread : threads)
    {
        thread.join();
    }
    for (const auto &error : errors)
    {
        if (error)
        {
            std::rethrow_exception(error);
        }
    }
    for (std::size_t index = 0; index < prompts.size(); ++index)
    {
        for (const auto &stage : plan.stages)
        {
            result.workers.push_back(stage.replicas[index % stage.replicas.size()]);
        }
    }
    return result;
}

PipelineScheduler::PipelineScheduler(WorkerRegistry &registry, StageCallback callback)
    : registry_(registry), callback_(std::move(callback))
{
    if (!callback_)
    {
        throw std::invalid_argument("pipeline scheduler requires a stage callback");
    }
}

PipelineResult PipelineScheduler::run(const PartitionPlan &plan,
                                      std::string_view prompt,
                                      std::uint32_t max_tokens) const
{
    validate_partition_plan(plan);
    const auto workers = registry_.workers();
    PipelineResult result;
    std::string input(prompt);
    for (const auto &assignment : plan.assignments)
    {
        const auto worker =
            std::find_if(workers.begin(),
                         workers.end(),
                         [&](const WorkerRecord &candidate)
                         { return candidate.identity == assignment.worker; });
        if (worker == workers.end())
        {
            throw std::runtime_error("pipeline stage worker is not registered: " +
                                     assignment.worker);
        }
        if (!worker->has_free_slot())
        {
            throw std::runtime_error("pipeline stage worker is busy: " + assignment.worker);
        }
        std::string output = callback_(*worker, input, max_tokens);
        result.stages.push_back({assignment.worker, output});
        input = std::move(output);
    }
    result.text = std::move(input);
    return result;
}

PipelineResult PipelineScheduler::run_recovering(const PartitionPlan &plan,
                                                  std::string_view prompt,
                                                  std::uint32_t max_tokens,
                                                  std::size_t max_attempts) const
{
    validate_partition_plan(plan);
    if (max_attempts == 0)
    {
        throw std::invalid_argument("pipeline recovery requires at least one attempt");
    }
    PartitionPlan current = plan;
    PipelineResult result;
    std::string last_error;
    for (std::size_t attempt = 0; attempt < max_attempts; ++attempt)
    {
        const auto workers = registry_.workers();
        std::string input(prompt);
        result.stages.clear();
        bool restarted = false;
        for (const auto &assignment : current.assignments)
        {
            const auto worker =
                std::find_if(workers.begin(),
                             workers.end(),
                             [&](const WorkerRecord &candidate)
                             { return candidate.identity == assignment.worker; });
            try
            {
                if (worker == workers.end())
                {
                    throw std::runtime_error("pipeline stage worker is not registered: " +
                                             assignment.worker);
                }
                if (!worker->has_free_slot())
                {
                    throw std::runtime_error("pipeline stage worker is busy: " +
                                             assignment.worker);
                }
                std::string output = callback_(*worker, input, max_tokens);
                result.stages.push_back({assignment.worker, output});
                input = std::move(output);
            }
            catch (const std::exception &error)
            {
                last_error = error.what();
                result.recovered.push_back(assignment.worker);
                try
                {
                    current = repartition_without(current, assignment.worker);
                }
                catch (const std::exception &repartition_error)
                {
                    throw std::runtime_error("pipeline recovery failed after " +
                                             assignment.worker + ": " +
                                             repartition_error.what() + "; last error: " +
                                             last_error);
                }
                ++result.revision;
                restarted = true;
                break;
            }
        }
        if (!restarted)
        {
            result.text = std::move(input);
            return result;
        }
    }
    throw std::runtime_error("pipeline recovery attempts exhausted; last error: " + last_error);
}

InferenceScheduler::InferenceScheduler(WorkerRegistry &registry,
                                       Callback callback,
                                       std::size_t retries,
                                       std::size_t job_history_limit,
                                       std::size_t queue_limit)
    : registry_(registry), callback_(std::move(callback)), retries_(retries),
      job_history_limit_(job_history_limit), queue_limit_(queue_limit)
{
    if (!callback_)
    {
        throw std::invalid_argument("inference scheduler requires a callback");
    }
    if (job_history_limit_ == 0)
    {
        throw std::invalid_argument("job history limit must be positive");
    }
    if (queue_limit_ == 0)
    {
        throw std::invalid_argument("job queue limit must be positive");
    }
    dispatcher_ = std::thread(&InferenceScheduler::dispatch_loop, this);
}

InferenceScheduler::~InferenceScheduler()
{
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        for (auto &job : queue_)
        {
            const auto snapshot = jobs_.find(job.id);
            if (snapshot != jobs_.end())
            {
                snapshot->second.status = JobStatus::Cancelled;
                snapshot->second.detail = "cancelled at shutdown";
            }
            cancel_flags_.erase(job.id);
        }
        queue_.clear();
    }
    work_.notify_all();
    idle_.notify_all();
    if (dispatcher_.joinable())
    {
        dispatcher_.join();
    }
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

    auto cancelled = std::make_shared<std::atomic_bool>(false);
    std::lock_guard lock(mutex_);
    if (queue_.size() >= queue_limit_)
    {
        throw std::runtime_error("job queue is full (" + std::to_string(queue_limit_) +
                                 " waiting jobs)");
    }
    PendingJob job;
    job.id = next_job_id_++;
    job.request_id = next_request_id_++;
    job.prompt = std::move(prompt);
    job.max_tokens = max_tokens;
    job.on_chunk = std::move(on_chunk);
    job.cancelled = cancelled;
    const std::uint64_t job_id = job.id;

    jobs_.emplace(job_id, JobSnapshot{job_id, {}, JobStatus::Queued, "waiting for a worker"});
    cancel_flags_[job_id] = cancelled;
    queue_.push_back(std::move(job));
    evict_history_locked();
    work_.notify_all();
    return job_id;
}

bool InferenceScheduler::cancel(std::uint64_t job_id)
{
    bool changed = false;
    {
        std::lock_guard lock(mutex_);
        const auto job = jobs_.find(job_id);
        if (job == jobs_.end())
        {
            return false;
        }
        if (job->second.status == JobStatus::Queued)
        {
            const auto queued =
                std::find_if(queue_.begin(),
                             queue_.end(),
                             [&](const PendingJob &pending) { return pending.id == job_id; });
            if (queued == queue_.end())
            {
                return false;
            }
            queue_.erase(queued);
            job->second.status = JobStatus::Cancelled;
            job->second.detail = "cancelled before dispatch";
            cancel_flags_.erase(job_id);
            changed = true;
        }
        else if (job->second.status == JobStatus::Running)
        {
            const auto flag = cancel_flags_.find(job_id);
            if (flag == cancel_flags_.end())
            {
                return false;
            }
            flag->second->store(true);
            changed = true;
        }
    }
    if (changed)
    {
        work_.notify_all();
        idle_.notify_all();
    }
    return changed;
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

SchedulerStats InferenceScheduler::stats() const
{
    std::lock_guard lock(mutex_);
    SchedulerStats result;
    result.total = jobs_.size();
    double queue_sum = 0;
    double runtime_sum = 0;
    std::size_t finished = 0;
    for (const auto &[id, job] : jobs_)
    {
        (void)id;
        switch (job.status)
        {
        case JobStatus::Queued:
            ++result.queued;
            break;
        case JobStatus::Running:
            ++result.running;
            break;
        case JobStatus::Succeeded:
            ++result.succeeded;
            ++finished;
            queue_sum += static_cast<double>(job.queue_wait.count());
            runtime_sum += static_cast<double>(job.runtime.count());
            break;
        case JobStatus::Failed:
            ++result.failed;
            ++finished;
            queue_sum += static_cast<double>(job.queue_wait.count());
            runtime_sum += static_cast<double>(job.runtime.count());
            break;
        case JobStatus::Cancelled:
            ++result.cancelled;
            break;
        }
    }
    if (finished > 0)
    {
        result.average_queue_ms = queue_sum / static_cast<double>(finished);
        result.average_runtime_ms = runtime_sum / static_cast<double>(finished);
    }
    return result;
}

void InferenceScheduler::wait()
{
    std::unique_lock lock(mutex_);
    idle_.wait(lock, [this] { return queue_.empty() && active_jobs_ == 0; });
}

void InferenceScheduler::notify_capacity()
{
    work_.notify_all();
}

void InferenceScheduler::dispatch_loop() noexcept
{
    std::unique_lock lock(mutex_);
    while (true)
    {
        work_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
        if (stopping_)
        {
            return;
        }

        bool placed = false;
        for (auto job = queue_.begin(); job != queue_.end();)
        {
            WorkerQuery query;
            query.required_max_tokens = static_cast<std::uint16_t>(job->max_tokens);
            auto worker = registry_.acquire_worker_matching(query);
            if (!worker)
            {
                ++job;
                continue;
            }
            PendingJob pending = std::move(*job);
            job = queue_.erase(job);
            start_job_locked(std::move(pending), *worker);
            placed = true;
            break;
        }
        if (!placed)
        {
            // A release or registration may free capacity; poll is a fallback
            // because registration does not notify the scheduler.
            (void)work_.wait_for(lock, std::chrono::milliseconds(100));
        }
    }
}

void InferenceScheduler::start_job_locked(PendingJob job, WorkerRecord worker)
{
    const auto snapshot = jobs_.find(job.id);
    if (snapshot != jobs_.end())
    {
        snapshot->second.worker = worker.identity;
        snapshot->second.status = JobStatus::Running;
        snapshot->second.detail = "inference running";
        const auto now = std::chrono::steady_clock::now();
        snapshot->second.queue_wait =
            std::chrono::duration_cast<std::chrono::milliseconds>(now - job.queued_at);
        running_since_[job.id] = now;
    }
    else
    {
        running_since_[job.id] = std::chrono::steady_clock::now();
    }
    ++active_jobs_;
    try
    {
        std::thread thread(&InferenceScheduler::run,
                           this,
                           job.id,
                           worker,
                           std::move(job.prompt),
                           job.max_tokens,
                           job.request_id,
                           std::move(job.on_chunk),
                           job.cancelled);
        thread.detach();
    }
    catch (...)
    {
        registry_.release_worker(worker.identity, worker.fingerprint);
        if (snapshot != jobs_.end())
        {
            snapshot->second.status = JobStatus::Failed;
            snapshot->second.detail = "could not start an inference thread";
        }
        cancel_flags_.erase(job.id);
        if (active_jobs_ > 0)
        {
            --active_jobs_;
        }
        idle_.notify_all();
    }
}

void InferenceScheduler::evict_history_locked()
{
    while (jobs_.size() > job_history_limit_)
    {
        const auto oldest = std::find_if(jobs_.begin(),
                                         jobs_.end(),
                                         [](const auto &entry)
                                         {
                                             return entry.second.status != JobStatus::Running &&
                                                    entry.second.status != JobStatus::Queued;
                                         });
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
        const auto started = running_since_.find(job_id);
        if (job != jobs_.end())
        {
            job->second.status = status;
            job->second.detail = std::move(detail);
            if (started != running_since_.end())
            {
                job->second.runtime = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - started->second);
            }
        }
        running_since_.erase(job_id);
        cancel_flags_.erase(job_id);
        if (active_jobs_ > 0)
        {
            --active_jobs_;
        }
        evict_history_locked();
    }
    idle_.notify_all();
    work_.notify_all();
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
    const auto release_current = [&]()
    {
        registry_.release_worker(worker.identity, worker.fingerprint);
        notify_capacity();
    };
    const auto remove_current = [&]()
    {
        registry_.remove(worker.identity, worker.fingerprint);
        notify_capacity();
    };
    try
    {
        std::size_t attempt = 0;
        while (true)
        {
            if (cancelled->load())
            {
                release_current();
                status = JobStatus::Cancelled;
                detail = "cancelled before dispatch";
                break;
            }
            try
            {
                detail = callback_(worker, prompt, max_tokens, hooks);
                release_current();
                break;
            }
            catch (const StreamCancelled &)
            {
                release_current();
                status = JobStatus::Cancelled;
                detail = "cancelled";
                break;
            }
            catch (const WorkerUnavailable &error)
            {
                release_current();
                if (attempt >= retries_)
                {
                    status = JobStatus::Failed;
                    detail = "worker unavailable, retries exhausted: " + std::string(error.what());
                    break;
                }
                ++attempt;
                const WorkerQuery query{
                    {}, 0, static_cast<std::uint16_t>(max_tokens), worker.identity};
                auto next = registry_.acquire_worker_matching(query);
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
                release_current();
                status = JobStatus::Failed;
                detail = "worker error: " + std::string(error.what());
                break;
            }
            catch (const std::exception &error)
            {
                remove_current();
                status = JobStatus::Failed;
                detail = "transport error: " + std::string(error.what());
                break;
            }
            catch (...)
            {
                remove_current();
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
