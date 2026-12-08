#pragma once

#include "common/protocol.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

struct llama_batch;
struct llama_context;
struct llama_model;
struct llama_sampler;
struct llama_vocab;

namespace shard
{

// Loads one GGUF model per worker. Pipeline contexts share it, just like
// regular worker slots.
class PipelineModel
{
public:
    PipelineModel(std::string model_path, int gpu_layers, int first_layer, int last_layer);
    ~PipelineModel();

    PipelineModel(const PipelineModel &) = delete;
    PipelineModel &operator=(const PipelineModel &) = delete;

    [[nodiscard]] llama_model *raw() const noexcept;
    [[nodiscard]] const llama_vocab *vocab() const noexcept;
    [[nodiscard]] int n_layer() const noexcept;
    [[nodiscard]] int n_embd() const noexcept;
    [[nodiscard]] int n_ctx_train() const noexcept;

private:
    llama_model *model_ = nullptr;
    bool backend_initialized_ = false;
    int n_layer_ = 0;
    int n_embd_ = 0;
    int n_ctx_train_ = 0;
};

// A single pipeline stage: owns layers [first_layer, last_layer] of the model.
// First stages tokenize; last stages logits/sample. Middle stages consume and
// emit hidden states.
class PipelineEngine
{
public:
    PipelineEngine(PipelineModel &model,
                   std::uint32_t context_size,
                   int threads,
                   int first_layer,
                   int last_layer);
    ~PipelineEngine();

    PipelineEngine(const PipelineEngine &) = delete;
    PipelineEngine &operator=(const PipelineEngine &) = delete;

    [[nodiscard]] bool is_first() const noexcept;
    [[nodiscard]] bool is_last() const noexcept;
    [[nodiscard]] int n_embd() const noexcept;

    // Tokenize and run the prompt. On non-last stages the returned activation
    // holds hidden states for every prompt token; on the last stage it is
    // empty and the caller should sample(). prefix_tokens are already-sampled
    // tokens appended for replay.
    [[nodiscard]] PipelineActivation prefill(std::string_view prompt,
                                             const std::vector<std::int32_t> &prefix_tokens = {});

    // Decode one sampled token (first stage) and return hidden states on
    // non-last stages.
    [[nodiscard]] PipelineActivation decode_token(int token);

    // Decode precomputed hidden states (non-first stages) and return hidden
    // states on non-last stages.
    [[nodiscard]] PipelineActivation decode_activation(const PipelineActivation &input);

    [[nodiscard]] int sample();
    [[nodiscard]] std::string token_text(int token) const;
    [[nodiscard]] bool is_eog(int token) const;
    [[nodiscard]] int position() const noexcept;

    // Sequence KV state used by checkpoint/restore. position is the number of
    // tokens represented by the restored state.
    [[nodiscard]] std::vector<std::uint8_t> save_state() const;
    void restore_state(const std::vector<std::uint8_t> &state, int position);
    // Clear KV state so the context can be reused by another session.
    void reset();

private:
    void decode_batch(llama_batch &batch);
    [[nodiscard]] PipelineActivation
    collect_hidden(int n_tokens, const std::vector<std::int32_t> &positions) const;

    PipelineModel &model_;
    llama_context *context_ = nullptr;
    llama_sampler *sampler_ = nullptr;
    int first_layer_ = 0;
    int last_layer_ = 0;
    int n_embd_ = 0;
    int n_past_ = 0;
};

} // namespace shard
