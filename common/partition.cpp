#include "common/partition.hpp"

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

} // namespace shard
