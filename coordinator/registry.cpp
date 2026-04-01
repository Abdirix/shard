#include "coordinator/registry.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace shard
{

RegistrationResult WorkerRegistry::register_worker(WorkerRecord worker)
{
    std::lock_guard lock(mutex_);
    const auto seen = std::chrono::steady_clock::now();
    worker.last_seen = seen;
    const auto existing = std::find_if(workers_.begin(),
                                       workers_.end(),
                                       [&](const WorkerRecord &candidate)
                                       { return candidate.identity == worker.identity; });
    if (existing == workers_.end())
    {
        workers_.push_back(std::move(worker));
        return RegistrationResult::Added;
    }
    if (existing->fingerprint != worker.fingerprint)
    {
        throw std::runtime_error("worker identity is already registered with another certificate");
    }
    existing->endpoint = std::move(worker.endpoint);
    existing->capabilities = std::move(worker.capabilities);
    existing->last_seen = seen;
    return RegistrationResult::Refreshed;
}

std::chrono::seconds worker_age(const WorkerRecord &worker)
{
    const auto now = std::chrono::steady_clock::now();
    if (now <= worker.last_seen)
    {
        return std::chrono::seconds{0};
    }
    return std::chrono::duration_cast<std::chrono::seconds>(now - worker.last_seen);
}

std::vector<WorkerRecord> WorkerRegistry::workers() const
{
    std::lock_guard lock(mutex_);
    return workers_;
}

std::optional<WorkerRecord> WorkerRegistry::first_worker() const
{
    std::lock_guard lock(mutex_);
    if (workers_.empty())
    {
        return std::nullopt;
    }
    return workers_.front();
}

std::optional<WorkerRecord> WorkerRegistry::acquire_worker(std::string_view excluded_identity)
{
    std::lock_guard lock(mutex_);
    if (workers_.empty())
    {
        return std::nullopt;
    }
    for (std::size_t offset = 0; offset < workers_.size(); ++offset)
    {
        const std::size_t index = (next_worker_ + offset) % workers_.size();
        if (!workers_[index].busy &&
            (excluded_identity.empty() || workers_[index].identity != excluded_identity))
        {
            workers_[index].busy = true;
            next_worker_ = (index + 1) % workers_.size();
            return workers_[index];
        }
    }
    return std::nullopt;
}

void WorkerRegistry::release_worker(std::string_view identity, std::string_view fingerprint)
{
    std::lock_guard lock(mutex_);
    const auto worker = std::find_if(
        workers_.begin(),
        workers_.end(),
        [&](const WorkerRecord &candidate)
        { return candidate.identity == identity && candidate.fingerprint == fingerprint; });
    if (worker != workers_.end())
    {
        worker->busy = false;
    }
}

std::vector<WorkerRecord> WorkerRegistry::prune_expired(std::chrono::seconds lease)
{
    std::vector<WorkerRecord> removed;
    if (lease <= std::chrono::seconds{0})
    {
        return removed;
    }
    std::lock_guard lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    for (auto worker = workers_.begin(); worker != workers_.end();)
    {
        if (now - worker->last_seen >= lease)
        {
            removed.push_back(std::move(*worker));
            worker = workers_.erase(worker);
        }
        else
        {
            ++worker;
        }
    }
    next_worker_ = workers_.empty() ? 0 : next_worker_ % workers_.size();
    return removed;
}

void WorkerRegistry::remove(std::string_view identity, std::string_view fingerprint)
{
    std::lock_guard lock(mutex_);
    const auto worker = std::find_if(
        workers_.begin(),
        workers_.end(),
        [&](const WorkerRecord &candidate)
        { return candidate.identity == identity && candidate.fingerprint == fingerprint; });
    if (worker == workers_.end())
    {
        return;
    }
    const std::size_t index = static_cast<std::size_t>(worker - workers_.begin());
    workers_.erase(worker);
    if (index < next_worker_ && next_worker_ != 0)
    {
        --next_worker_;
    }
    if (workers_.empty() || next_worker_ >= workers_.size())
    {
        next_worker_ = 0;
    }
}

} // namespace shard
