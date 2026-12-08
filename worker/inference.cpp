#include "worker/inference.hpp"

#include "common/protocol.hpp"
#include "llama.h"

#include <algorithm>
#include <climits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace shard
{
namespace
{

// Largest prefix of text that ends on a complete UTF-8 code point. Token
// pieces may split a multi-byte character, so chunks must wait for the rest.
std::size_t complete_utf8_prefix(std::string_view text)
{
    if (is_valid_utf8(text))
    {
        return text.size();
    }
    for (std::size_t trim = 1; trim <= 3 && trim < text.size(); ++trim)
    {
        const std::string_view candidate = text.substr(0, text.size() - trim);
        if (is_valid_utf8(candidate))
        {
            return candidate.size();
        }
    }
    return 0;
}

} // namespace

InferenceEngine::InferenceEngine(std::string model_path,
                                 std::uint32_t context_size,
                                 int threads,
                                 std::uint32_t slots,
                                 int gpu_layers)
{
    if (gpu_layers < -1)
    {
        throw std::invalid_argument("gpu layers must be 0, a positive count, or all");
    }
    if (gpu_layers != 0 && !llama_supports_gpu_offload())
    {
        throw std::runtime_error("GPU offload requested but this build has no CUDA support");
    }
    if (slots == 0)
    {
        throw std::invalid_argument("inference slots must be positive");
    }
    llama_backend_init();
    backend_initialized_ = true;
    try
    {
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = gpu_layers;
        model_ = llama_model_load_from_file(model_path.c_str(), model_params);
        if (model_ == nullptr)
        {
            throw std::runtime_error("could not load GGUF model: " + model_path);
        }

        const int trained_context = llama_model_n_ctx_train(model_);
        if (context_size == 0)
        {
            context_size =
                trained_context > 0 ? static_cast<std::uint32_t>(trained_context) : 2048U;
        }
        if (trained_context > 0 && context_size > static_cast<std::uint32_t>(trained_context))
        {
            throw std::runtime_error("requested context exceeds the model training context");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = context_size;
        context_params.n_batch = context_size;
        context_params.n_threads = threads;
        context_params.n_threads_batch = threads;
        context_params.no_perf = true;
        contexts_.reserve(slots);
        busy_.assign(slots, false);
        for (std::uint32_t slot = 0; slot < slots; ++slot)
        {
            llama_context *context = llama_init_from_model(model_, context_params);
            if (context == nullptr)
            {
                throw std::runtime_error("could not create llama.cpp inference context " +
                                         std::to_string(slot + 1) + " of " + std::to_string(slots));
            }
            contexts_.push_back(context);
        }
    }
    catch (...)
    {
        for (llama_context *context : contexts_)
        {
            llama_free(context);
        }
        contexts_.clear();
        if (model_ != nullptr)
        {
            llama_model_free(model_);
            model_ = nullptr;
        }
        llama_backend_free();
        backend_initialized_ = false;
        throw;
    }
}

InferenceEngine::~InferenceEngine()
{
    for (llama_context *context : contexts_)
    {
        llama_free(context);
    }
    if (model_ != nullptr)
    {
        llama_model_free(model_);
    }
    if (backend_initialized_)
    {
        llama_backend_free();
    }
}

std::uint32_t InferenceEngine::context_size() const noexcept
{
    return contexts_.empty() ? 0U : llama_n_ctx(contexts_.front());
}

std::uint32_t InferenceEngine::slot_count() const noexcept
{
    return static_cast<std::uint32_t>(contexts_.size());
}

CheckpointStore &InferenceEngine::checkpoints() noexcept
{
    return checkpoints_;
}

const CheckpointStore &InferenceEngine::checkpoints() const noexcept
{
    return checkpoints_;
}

void InferenceEngine::release_slot(std::size_t index) noexcept
{
    {
        std::lock_guard lock(slots_mutex_);
        if (index < busy_.size())
        {
            busy_[index] = false;
        }
    }
    slots_cv_.notify_one();
}

std::string InferenceEngine::generate(std::string_view prompt,
                                      std::uint32_t max_tokens,
                                      const TokenCallback &on_piece,
                                      const CancelCheck &cancelled)
{
    if (prompt.empty() || !is_valid_utf8(prompt))
    {
        throw std::invalid_argument("prompt must be non-empty valid UTF-8");
    }
    if (max_tokens == 0 || max_tokens > kMaxGenerationTokens)
    {
        throw std::invalid_argument("max_tokens must be between 1 and 256");
    }

    std::size_t slot = busy_.size();
    {
        std::unique_lock lock(slots_mutex_);
        while (true)
        {
            if (cancelled && cancelled())
            {
                throw GenerationCancelled();
            }
            for (std::size_t index = 0; index < busy_.size(); ++index)
            {
                if (!busy_[index])
                {
                    slot = index;
                    busy_[index] = true;
                    break;
                }
            }
            if (slot != busy_.size())
            {
                break;
            }
            slots_cv_.wait_for(lock, std::chrono::milliseconds(50));
        }
    }
    struct SlotGuard
    {
        InferenceEngine *engine;
        std::size_t index;
        ~SlotGuard()
        {
            engine->release_slot(index);
        }
    } slot_guard{this, slot};
    llama_context *context = contexts_[slot];

    const llama_vocab *vocab = llama_model_get_vocab(model_);
    const int required = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, false);
    if (required == INT32_MIN || required >= 0)
    {
        throw std::runtime_error("could not determine prompt token count");
    }
    std::vector<llama_token> tokens(static_cast<std::size_t>(-required));
    const int token_count = llama_tokenize(vocab,
                                           prompt.data(),
                                           static_cast<int32_t>(prompt.size()),
                                           tokens.data(),
                                           static_cast<int32_t>(tokens.size()),
                                           true,
                                           false);
    if (token_count < 0)
    {
        throw std::runtime_error("could not tokenize prompt");
    }
    tokens.resize(static_cast<std::size_t>(token_count));
    if (tokens.empty())
    {
        throw std::runtime_error("prompt produced no tokens");
    }
    if (tokens.size() + max_tokens > context_size())
    {
        throw std::invalid_argument("prompt and requested output exceed model context capacity");
    }

    llama_memory_clear(llama_get_memory(context), true);
    llama_sampler *sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (sampler == nullptr)
    {
        throw std::runtime_error("could not create llama.cpp sampler");
    }
    struct SamplerGuard
    {
        llama_sampler *value;
        ~SamplerGuard()
        {
            llama_sampler_free(value);
        }
    } sampler_guard{sampler};
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
    llama_token generated_token = LLAMA_TOKEN_NULL;
    if (llama_model_has_encoder(model_))
    {
        if (llama_encode(context, batch) != 0)
        {
            throw std::runtime_error("llama.cpp failed to encode the prompt");
        }
        generated_token = llama_model_decoder_start_token(model_);
        if (generated_token == LLAMA_TOKEN_NULL)
        {
            generated_token = llama_vocab_bos(vocab);
        }
        batch = llama_batch_get_one(&generated_token, 1);
    }

    std::string output;
    std::size_t emitted = 0;
    for (std::uint32_t index = 0; index < max_tokens; ++index)
    {
        if (cancelled && cancelled())
        {
            throw GenerationCancelled();
        }
        const int decode_result = llama_decode(context, batch);
        if (decode_result != 0)
        {
            throw std::runtime_error("llama.cpp decode failed with code " +
                                     std::to_string(decode_result));
        }
        generated_token = llama_sampler_sample(sampler, context, -1);
        if (llama_vocab_is_eog(vocab, generated_token))
        {
            break;
        }

        char small_buffer[256];
        int piece_size = llama_token_to_piece(
            vocab, generated_token, small_buffer, sizeof(small_buffer), 0, false);
        if (piece_size < 0)
        {
            std::vector<char> piece(static_cast<std::size_t>(-piece_size));
            piece_size = llama_token_to_piece(
                vocab, generated_token, piece.data(), static_cast<int32_t>(piece.size()), 0, false);
            if (piece_size < 0)
            {
                throw std::runtime_error("could not convert generated token to UTF-8");
            }
            output.append(piece.data(), static_cast<std::size_t>(piece_size));
        }
        else
        {
            output.append(small_buffer, static_cast<std::size_t>(piece_size));
        }
        if (output.size() > kMaxPayloadSize)
        {
            throw std::runtime_error("generated response exceeds the 1 MiB payload limit");
        }
        if (on_piece)
        {
            const std::size_t complete = complete_utf8_prefix(output);
            if (complete > emitted)
            {
                on_piece(std::string_view(output).substr(emitted, complete - emitted));
                emitted = complete;
            }
        }
        batch = llama_batch_get_one(&generated_token, 1);
    }
    if (!is_valid_utf8(output))
    {
        throw std::runtime_error("model generated invalid UTF-8 output");
    }
    if (on_piece && emitted < output.size())
    {
        on_piece(std::string_view(output).substr(emitted));
    }
    return output;
}

} // namespace shard
