#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace shard
{

// Inclusive layer range. `last` is the last layer the worker owns.
struct LayerRange
{
    std::uint32_t first = 0;
    std::uint32_t last = 0;
};

struct PartitionAssignment
{
    std::string worker;
    LayerRange layers;
};

// Pipeline order: assignments are contiguous and cover every layer exactly
// once, starting at layer 0.
struct PartitionPlan
{
    std::uint32_t total_layers = 0;
    std::vector<PartitionAssignment> assignments;
};

inline constexpr std::size_t kMaxPartitionWorkers = 64;

// Splits [0, total_layers) into contiguous ranges, one per worker, as evenly as
// possible. Earlier workers receive the extra layer when the split is uneven.
[[nodiscard]] PartitionPlan
make_partition_plan(std::uint32_t total_layers, const std::vector<std::string> &workers);

// Throws std::invalid_argument unless the plan covers every layer once with
// distinct, non-empty worker names in pipeline order.
void validate_partition_plan(const PartitionPlan &plan);

[[nodiscard]] std::string format_partition_plan(const PartitionPlan &plan);

} // namespace shard
