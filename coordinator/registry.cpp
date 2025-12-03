#include "coordinator/registry.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace shard
{

RegistrationResult WorkerRegistry::register_worker(WorkerRecord worker)
{
    std::lock_guard lock(mutex_);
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
    return RegistrationResult::Refreshed;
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

void WorkerRegistry::remove(std::string_view identity, std::string_view fingerprint)
{
    std::lock_guard lock(mutex_);
    std::erase_if(workers_,
                  [&](const WorkerRecord &worker)
                  { return worker.identity == identity && worker.fingerprint == fingerprint; });
}

} // namespace shard
