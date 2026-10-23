#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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

// V6 hybrid plan: pipeline stages where each stage has several interchangeable
// replicas. Replicas share a layer range and can serve separate prompts in
// parallel.
struct HybridStage
{
    LayerRange layers;
    std::vector<std::string> replicas;
};

struct HybridPlan
{
    std::uint32_t total_layers = 0;
    std::vector<HybridStage> stages;
};

inline constexpr std::size_t kMaxReplicasPerStage = 16;

[[nodiscard]] HybridPlan make_hybrid_plan(std::uint32_t total_layers,
                                         const std::vector<std::string> &workers,
                                         std::uint32_t replicas_per_stage);

void validate_hybrid_plan(const HybridPlan &plan);

[[nodiscard]] std::string format_hybrid_plan(const HybridPlan &plan);

// Rebuilds a plan over the workers that remain after `failed_worker` is
// removed. Layer ranges are re-split evenly; the revision identifies the new
// topology for cache validation.
[[nodiscard]] PartitionPlan repartition_without(const PartitionPlan &current,
                                                std::string_view failed_worker);

inline constexpr std::uint64_t kInitialPartitionRevision = 1;

// Stable cache key for a prompt within a model, so a replacement stage can
// decide whether its KV checkpoint still applies.
[[nodiscard]] std::uint64_t checkpoint_key(std::string_view model, std::string_view prompt);

struct CacheCheckpoint
{
    std::uint64_t key = 0;
    std::uint32_t stage = 0;
    std::uint32_t tokens = 0;
    std::uint64_t revision = kInitialPartitionRevision;
};

// Bounded in-memory store used by workers to keep KV checkpoints across a
// repartition. The real KV pages arrive with tensor handoff; this records the
// metadata and the prompt needed to replay a stage.
class CheckpointStore
{
public:
    explicit CheckpointStore(std::size_t limit = 64);

    void save(const CacheCheckpoint &checkpoint, std::string prompt);
    [[nodiscard]] std::optional<std::string> prompt_for(const CacheCheckpoint &checkpoint) const;
    [[nodiscard]] std::size_t size() const;
    void clear();

private:
    struct Entry
    {
        CacheCheckpoint checkpoint;
        std::string prompt;
        std::uint64_t sequence = 0;
    };

    std::size_t limit_;
    mutable std::mutex mutex_;
    std::map<std::uint64_t, Entry> entries_;
    std::uint64_t next_sequence_ = 1;
};

} // namespace shard
