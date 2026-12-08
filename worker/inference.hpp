#pragma once

#include "common/partition.hpp"

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

struct llama_context;
struct llama_model;

namespace shard
{

using TokenCallback = std::function<void(std::string_view)>;
using CancelCheck = std::function<bool()>;

// Raised when generation stopped because the caller cancelled it.
class GenerationCancelled : public std::runtime_error
{
public:
    GenerationCancelled() : std::runtime_error("generation cancelled")
    {
    }
};

class InferenceEngine
{
public:
    // slots controls how many requests can decode concurrently. Each slot owns
    // its own llama.cpp context and KV cache; the model weights are shared.
    // gpu_layers is 0 for CPU-only execution, a positive layer count, or a
    // negative value (from --gpu-layers all) to offload every layer.
    InferenceEngine(std::string model_path,
                    std::uint32_t context_size,
                    int threads,
                    std::uint32_t slots = 1,
                    int gpu_layers = 0);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine &) = delete;
    InferenceEngine &operator=(const InferenceEngine &) = delete;

    // Emits UTF-8 complete token pieces through on_piece as they are produced.
    [[nodiscard]] std::string generate(std::string_view prompt,
                                       std::uint32_t max_tokens,
                                       const TokenCallback &on_piece = {},
                                       const CancelCheck &cancelled = {});
    [[nodiscard]] std::uint32_t context_size() const noexcept;
    [[nodiscard]] std::uint32_t slot_count() const noexcept;
    // Metadata for V5 KV checkpoint recovery. Tensor pages are not persisted
    // yet; the coordinator replays the prompt on the new revision.
    [[nodiscard]] CheckpointStore &checkpoints() noexcept;
    [[nodiscard]] const CheckpointStore &checkpoints() const noexcept;

private:
    void release_slot(std::size_t index) noexcept;

    llama_model *model_ = nullptr;
    std::vector<llama_context *> contexts_;
    std::vector<bool> busy_;
    CheckpointStore checkpoints_{64};
    std::mutex slots_mutex_;
    std::condition_variable slots_cv_;
    bool backend_initialized_ = false;
};

} // namespace shard
