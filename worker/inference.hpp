#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>

struct llama_context;
struct llama_model;

namespace shard {

class InferenceEngine {
  public:
    InferenceEngine(std::string model_path, std::uint32_t context_size, int threads);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine&) = delete;
    InferenceEngine& operator=(const InferenceEngine&) = delete;

    [[nodiscard]] std::string generate(std::string_view prompt,
                                       std::uint32_t max_tokens);
    [[nodiscard]] std::uint32_t context_size() const noexcept;

  private:
    llama_model* model_ = nullptr;
    llama_context* context_ = nullptr;
    bool backend_initialized_ = false;
};

}  // namespace shard
