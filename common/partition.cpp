#include "common/partition.hpp"

#include <algorithm>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace shard
{

PartitionPlan
make_partition_plan(std::uint32_t total_layers, const std::vector<std::string> &workers)
{
    if (total_layers == 0)
    {
        throw std::invalid_argument("total layer count must be positive");
    }
    if (workers.empty())
    {
        throw std::invalid_argument("at least one worker is required to build a partition plan");
    }
    if (workers.size() > kMaxPartitionWorkers)
    {
        throw std::invalid_argument("partition plan supports at most " +
                                    std::to_string(kMaxPartitionWorkers) + " workers");
    }
    if (workers.size() > total_layers)
    {
        throw std::invalid_argument("cannot split " + std::to_string(total_layers) +
                                    " layers across " + std::to_string(workers.size()) +
                                    " workers");
    }
    std::set<std::string> unique;
    for (const auto &worker : workers)
    {
        if (worker.empty())
        {
            throw std::invalid_argument("partition worker name must not be empty");
        }
        if (!unique.insert(worker).second)
        {
            throw std::invalid_argument("partition plan contains duplicate worker: " + worker);
        }
    }

    const std::uint32_t base = total_layers / static_cast<std::uint32_t>(workers.size());
    const std::uint32_t extra = total_layers % static_cast<std::uint32_t>(workers.size());

    PartitionPlan plan;
    plan.total_layers = total_layers;
    plan.assignments.reserve(workers.size());
    std::uint32_t next_layer = 0;
    for (std::size_t index = 0; index < workers.size(); ++index)
    {
        const std::uint32_t count =
            base + (static_cast<std::uint32_t>(index) < extra ? 1U : 0U);
        PartitionAssignment assignment;
        assignment.worker = workers[index];
        assignment.layers.first = next_layer;
        assignment.layers.last = next_layer + count - 1;
        next_layer += count;
        plan.assignments.push_back(std::move(assignment));
    }
    return plan;
}

void validate_partition_plan(const PartitionPlan &plan)
{
    if (plan.total_layers == 0)
    {
        throw std::invalid_argument("partition plan must cover at least one layer");
    }
    if (plan.assignments.empty())
    {
        throw std::invalid_argument("partition plan has no assignments");
    }
    if (plan.assignments.size() > kMaxPartitionWorkers)
    {
        throw std::invalid_argument("partition plan has too many assignments");
    }

    std::set<std::string> unique;
    std::uint32_t expected_first = 0;
    for (const auto &assignment : plan.assignments)
    {
        if (assignment.worker.empty())
        {
            throw std::invalid_argument("partition worker name must not be empty");
        }
        if (!unique.insert(assignment.worker).second)
        {
            throw std::invalid_argument("partition plan contains duplicate worker: " +
                                        assignment.worker);
        }
        if (assignment.layers.first != expected_first)
        {
            throw std::invalid_argument("partition layers are not contiguous at " +
                                        assignment.worker);
        }
        if (assignment.layers.last < assignment.layers.first)
        {
            throw std::invalid_argument("partition layer range is empty for " +
                                        assignment.worker);
        }
        if (assignment.layers.last >= plan.total_layers)
        {
            throw std::invalid_argument("partition layer range exceeds the model for " +
                                        assignment.worker);
        }
        expected_first = assignment.layers.last + 1;
    }
    if (expected_first != plan.total_layers)
    {
        throw std::invalid_argument("partition plan does not cover every model layer");
    }
}

std::string format_partition_plan(const PartitionPlan &plan)
{
    std::string text = std::to_string(plan.total_layers) + " layers:";
    for (const auto &assignment : plan.assignments)
    {
        text += ' ';
        text += assignment.worker;
        text += '=';
        text += std::to_string(assignment.layers.first);
        text += '-';
        text += std::to_string(assignment.layers.last);
    }
    return text;
}

HybridPlan make_hybrid_plan(std::uint32_t total_layers,
                            const std::vector<std::string> &workers,
                            std::uint32_t replicas_per_stage)
{
    if (total_layers == 0)
    {
        throw std::invalid_argument("total layer count must be positive");
    }
    if (workers.empty())
    {
        throw std::invalid_argument("at least one worker is required to build a hybrid plan");
    }
    if (replicas_per_stage == 0 || replicas_per_stage > kMaxReplicasPerStage)
    {
        throw std::invalid_argument("replicas per stage must be between 1 and " +
                                    std::to_string(kMaxReplicasPerStage));
    }
    if (workers.size() % replicas_per_stage != 0)
    {
        throw std::invalid_argument("worker count must divide evenly into replica groups");
    }
    const std::size_t stage_count = workers.size() / replicas_per_stage;
    if (stage_count > total_layers)
    {
        throw std::invalid_argument("cannot split " + std::to_string(total_layers) +
                                    " layers across " + std::to_string(stage_count) + " stages");
    }
    std::set<std::string> unique;
    for (const auto &worker : workers)
    {
        if (worker.empty())
        {
            throw std::invalid_argument("hybrid worker name must not be empty");
        }
        if (!unique.insert(worker).second)
        {
            throw std::invalid_argument("hybrid plan contains duplicate worker: " + worker);
        }
    }

    const std::uint32_t base = total_layers / static_cast<std::uint32_t>(stage_count);
    const std::uint32_t extra = total_layers % static_cast<std::uint32_t>(stage_count);
    HybridPlan plan;
    plan.total_layers = total_layers;
    plan.stages.reserve(stage_count);
    std::uint32_t next_layer = 0;
    for (std::size_t stage = 0; stage < stage_count; ++stage)
    {
        const std::uint32_t count =
            base + (static_cast<std::uint32_t>(stage) < extra ? 1U : 0U);
        HybridStage entry;
        entry.layers.first = next_layer;
        entry.layers.last = next_layer + count - 1;
        next_layer += count;
        const auto begin = workers.begin() + static_cast<std::ptrdiff_t>(stage * replicas_per_stage);
        entry.replicas.assign(begin,
                              begin + static_cast<std::ptrdiff_t>(replicas_per_stage));
        plan.stages.push_back(std::move(entry));
    }
    return plan;
}

void validate_hybrid_plan(const HybridPlan &plan)
{
    if (plan.total_layers == 0)
    {
        throw std::invalid_argument("hybrid plan must cover at least one layer");
    }
    if (plan.stages.empty())
    {
        throw std::invalid_argument("hybrid plan has no stages");
    }
    std::set<std::string> unique;
    std::uint32_t expected_first = 0;
    for (const auto &stage : plan.stages)
    {
        if (stage.replicas.empty() || stage.replicas.size() > kMaxReplicasPerStage)
        {
            throw std::invalid_argument("hybrid stage has an invalid replica count");
        }
        if (stage.layers.first != expected_first)
        {
            throw std::invalid_argument("hybrid layers are not contiguous");
        }
        if (stage.layers.last < stage.layers.first || stage.layers.last >= plan.total_layers)
        {
            throw std::invalid_argument("hybrid layer range is outside the model");
        }
        expected_first = stage.layers.last + 1;
        for (const auto &replica : stage.replicas)
        {
            if (replica.empty())
            {
                throw std::invalid_argument("hybrid replica name must not be empty");
            }
            if (!unique.insert(replica).second)
            {
                throw std::invalid_argument("hybrid plan contains duplicate worker: " + replica);
            }
        }
    }
    if (expected_first != plan.total_layers)
    {
        throw std::invalid_argument("hybrid plan does not cover every model layer");
    }
}

std::string format_hybrid_plan(const HybridPlan &plan)
{
    std::string text = std::to_string(plan.total_layers) + " layers:";
    for (const auto &stage : plan.stages)
    {
        text += " [";
        for (std::size_t index = 0; index < stage.replicas.size(); ++index)
        {
            if (index != 0)
            {
                text += ',';
            }
            text += stage.replicas[index];
        }
        text += "]=";
        text += std::to_string(stage.layers.first);
        text += '-';
        text += std::to_string(stage.layers.last);
    }
    return text;
}

PartitionPlan repartition_without(const PartitionPlan &current, std::string_view failed_worker)
{
    std::vector<std::string> remaining;
    remaining.reserve(current.assignments.size());
    for (const auto &assignment : current.assignments)
    {
        if (assignment.worker != failed_worker)
        {
            remaining.push_back(assignment.worker);
        }
    }
    if (remaining.size() == current.assignments.size())
    {
        throw std::invalid_argument("failed worker is not part of the partition plan");
    }
    if (remaining.empty())
    {
        throw std::invalid_argument("cannot repartition without any workers");
    }
    return make_partition_plan(current.total_layers, remaining);
}

std::uint64_t checkpoint_key(std::string_view model, std::string_view prompt)
{
    // FNV-1a keeps the key stable across runs and hosts.
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::string_view text)
    {
        for (const unsigned char byte : text)
        {
            hash ^= byte;
            hash *= 1099511628211ULL;
        }
    };
    mix(model);
    mix(std::string_view{"\x1f"});
    mix(prompt);
    return hash;
}

CheckpointStore::CheckpointStore(std::size_t limit) : limit_(limit)
{
    if (limit_ == 0)
    {
        throw std::invalid_argument("checkpoint store limit must be positive");
    }
}

void CheckpointStore::save(const CacheCheckpoint &checkpoint, std::string prompt)
{
    std::lock_guard lock(mutex_);
    if (entries_.size() >= limit_ && entries_.find(checkpoint.key) == entries_.end())
    {
        const auto oldest = std::min_element(
            entries_.begin(),
            entries_.end(),
            [](const auto &left, const auto &right)
            { return left.second.sequence < right.second.sequence; });
        if (oldest != entries_.end())
        {
            entries_.erase(oldest);
        }
    }
    entries_[checkpoint.key] = {checkpoint, std::move(prompt), next_sequence_++};
}

std::optional<std::string> CheckpointStore::prompt_for(const CacheCheckpoint &checkpoint) const
{
    std::lock_guard lock(mutex_);
    const auto entry = entries_.find(checkpoint.key);
    if (entry == entries_.end())
    {
        return std::nullopt;
    }
    if (entry->second.checkpoint.stage != checkpoint.stage ||
        entry->second.checkpoint.revision != checkpoint.revision)
    {
        return std::nullopt;
    }
    return entry->second.prompt;
}

std::size_t CheckpointStore::size() const
{
    std::lock_guard lock(mutex_);
    return entries_.size();
}

void CheckpointStore::clear()
{
    std::lock_guard lock(mutex_);
    entries_.clear();
}

} // namespace shard
