#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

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
    InferenceEngine(std::string model_path, std::uint32_t context_size, int threads);
    ~InferenceEngine();

    InferenceEngine(const InferenceEngine &) = delete;
    InferenceEngine &operator=(const InferenceEngine &) = delete;

    // Emits UTF-8 complete token pieces through on_piece as they are produced.
    [[nodiscard]] std::string generate(std::string_view prompt,
                                       std::uint32_t max_tokens,
                                       const TokenCallback &on_piece = {},
                                       const CancelCheck &cancelled = {});
    [[nodiscard]] std::uint32_t context_size() const noexcept;

private:
    llama_model *model_ = nullptr;
    llama_context *context_ = nullptr;
    bool backend_initialized_ = false;
};

} // namespace shard
