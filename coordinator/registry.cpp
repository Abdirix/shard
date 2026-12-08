#include "coordinator/registry.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace shard
{

namespace
{

bool matches_query(const WorkerRecord &worker, const WorkerQuery &query)
{
    if (!query.excluded_identity.empty() && worker.identity == query.excluded_identity)
    {
        return false;
    }
    if (!worker.has_free_slot())
    {
        return false;
    }
    if (!query.required_model.empty() && worker.capabilities.model != query.required_model)
    {
        return false;
    }
    if (query.min_context > 0 && worker.capabilities.context_size < query.min_context)
    {
        return false;
    }
    if (query.required_max_tokens > 0 && worker.capabilities.max_tokens < query.required_max_tokens)
    {
        return false;
    }
    return true;
}

} // namespace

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
    return acquire_worker_matching(WorkerQuery{{}, 0, 0, excluded_identity});
}

std::optional<WorkerRecord> WorkerRegistry::acquire_worker_matching(const WorkerQuery &query)
{
    std::lock_guard lock(mutex_);
    if (workers_.empty())
    {
        return std::nullopt;
    }
    std::optional<std::size_t> best;
    for (std::size_t offset = 0; offset < workers_.size(); ++offset)
    {
        const std::size_t index = (next_worker_ + offset) % workers_.size();
        if (!matches_query(workers_[index], query))
        {
            continue;
        }
        if (!best || workers_[index].active_jobs < workers_[*best].active_jobs)
        {
            best = index;
        }
    }
    if (!best)
    {
        return std::nullopt;
    }
    WorkerRecord &selected = workers_[*best];
    ++selected.active_jobs;
    next_worker_ = (*best + 1) % workers_.size();
    return selected;
}

PartitionPlan WorkerRegistry::partition_plan(std::uint32_t total_layers,
                                             std::string_view model) const
{
    if (total_layers == 0)
    {
        throw std::invalid_argument("partition layer count must be positive");
    }
    std::vector<WorkerRecord> candidates;
    {
        std::lock_guard lock(mutex_);
        for (const auto &worker : workers_)
        {
            if (!worker.capabilities.partitioning)
            {
                continue;
            }
            if (worker.capabilities.model_layers != total_layers)
            {
                continue;
            }
            if (!model.empty() && worker.capabilities.model != model)
            {
                continue;
            }
            candidates.push_back(worker);
        }
    }
    std::sort(candidates.begin(),
              candidates.end(),
              [](const WorkerRecord &left, const WorkerRecord &right)
              {
                  if (left.capabilities.first_layer != right.capabilities.first_layer)
                  {
                      return left.capabilities.first_layer < right.capabilities.first_layer;
                  }
                  return left.identity < right.identity;
              });
    PartitionPlan plan;
    plan.total_layers = total_layers;
    plan.assignments.reserve(candidates.size());
    for (const auto &worker : candidates)
    {
        plan.assignments.push_back(
            {worker.identity, {worker.capabilities.first_layer, worker.capabilities.last_layer}});
    }
    validate_partition_plan(plan);
    return plan;
}

PipelineTopology WorkerRegistry::pipeline_topology(std::uint32_t total_layers,
                                                   std::string_view model,
                                                   std::uint64_t required_model_hash) const
{
    if (total_layers == 0)
    {
        throw std::invalid_argument("pipeline layer count must be positive");
    }
    std::vector<WorkerRecord> candidates;
    {
        std::lock_guard lock(mutex_);
        for (const auto &worker : workers_)
        {
            if (!worker.capabilities.partitioning ||
                worker.capabilities.model_layers != total_layers)
            {
                continue;
            }
            if (!model.empty() && worker.capabilities.model != model)
            {
                continue;
            }
            if (required_model_hash != 0 && worker.capabilities.model_hash != required_model_hash)
            {
                continue;
            }
            candidates.push_back(worker);
        }
    }
    std::sort(candidates.begin(),
              candidates.end(),
              [](const WorkerRecord &left, const WorkerRecord &right)
              {
                  if (left.capabilities.first_layer != right.capabilities.first_layer)
                  {
                      return left.capabilities.first_layer < right.capabilities.first_layer;
                  }
                  return left.identity < right.identity;
              });

    PipelineTopology topology;
    topology.total_layers = total_layers;
    std::uint32_t expected_first = 0;
    for (const auto &worker : candidates)
    {
        const LayerRange range{worker.capabilities.first_layer, worker.capabilities.last_layer};
        if (topology.stages.empty() || topology.stages.back().layers.first != range.first ||
            topology.stages.back().layers.last != range.last)
        {
            if (range.first != expected_first)
            {
                throw std::runtime_error("pipeline worker ranges are not contiguous");
            }
            if (worker.capabilities.model_hash == 0)
            {
                throw std::runtime_error("pipeline worker did not advertise a model hash");
            }
            topology.stages.push_back({range, {worker}, worker.capabilities.model_hash});
            expected_first = range.last + 1;
        }
        else
        {
            auto &stage = topology.stages.back();
            if (stage.model_hash != worker.capabilities.model_hash)
            {
                throw std::runtime_error("pipeline replicas have different model hashes");
            }
            stage.replicas.push_back(worker);
        }
    }
    if (topology.stages.empty())
    {
        throw std::runtime_error("no pipeline stages are registered");
    }
    if (expected_first != total_layers)
    {
        throw std::runtime_error("pipeline worker ranges do not cover the model");
    }
    // Keep the least-busy replica first; the rest are standbys.
    for (auto &stage : topology.stages)
    {
        std::stable_sort(stage.replicas.begin(),
                         stage.replicas.end(),
                         [](const WorkerRecord &left, const WorkerRecord &right)
                         {
                             if (left.active_jobs != right.active_jobs)
                             {
                                 return left.active_jobs < right.active_jobs;
                             }
                             return left.identity < right.identity;
                         });
    }
    return topology;
}

std::size_t WorkerRegistry::active_job_count() const
{
    std::lock_guard lock(mutex_);
    std::size_t total = 0;
    for (const auto &worker : workers_)
    {
        total += worker.active_jobs;
    }
    return total;
}

void WorkerRegistry::release_worker(std::string_view identity, std::string_view fingerprint)
{
    std::lock_guard lock(mutex_);
    const auto worker = std::find_if(
        workers_.begin(),
        workers_.end(),
        [&](const WorkerRecord &candidate)
        { return candidate.identity == identity && candidate.fingerprint == fingerprint; });
    if (worker != workers_.end() && worker->active_jobs > 0)
    {
        --worker->active_jobs;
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
