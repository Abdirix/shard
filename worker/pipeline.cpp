#include "worker/pipeline.hpp"

#include "llama.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace shard
{

PipelineModel::PipelineModel(std::string model_path,
                             int gpu_layers,
                             int first_layer,
                             int last_layer)
{
    llama_backend_init();
    backend_initialized_ = true;
    llama_model_params params = llama_model_default_params();
    params.n_gpu_layers = gpu_layers;
    params.pipeline_first_layer = first_layer;
    params.pipeline_last_layer = last_layer;
    model_ = llama_model_load_from_file(model_path.c_str(), params);
    if (model_ == nullptr)
    {
        llama_backend_free();
        backend_initialized_ = false;
        throw std::runtime_error("could not load GGUF model: " + model_path);
    }
    n_layer_ = llama_model_n_layer(model_);
    n_embd_ = llama_model_n_embd(model_);
    n_ctx_train_ = llama_model_n_ctx_train(model_);
}

PipelineModel::~PipelineModel()
{
    if (model_ != nullptr)
    {
        llama_model_free(model_);
    }
    if (backend_initialized_)
    {
        llama_backend_free();
    }
}

llama_model *PipelineModel::raw() const noexcept
{
    return model_;
}

const llama_vocab *PipelineModel::vocab() const noexcept
{
    return llama_model_get_vocab(model_);
}

int PipelineModel::n_layer() const noexcept
{
    return n_layer_;
}

int PipelineModel::n_embd() const noexcept
{
    return n_embd_;
}

int PipelineModel::n_ctx_train() const noexcept
{
    return n_ctx_train_;
}

PipelineEngine::PipelineEngine(
    PipelineModel &model, std::uint32_t context_size, int threads, int first_layer, int last_layer)
    : model_(model), first_layer_(first_layer),
      last_layer_(last_layer < 0 ? model.n_layer() - 1 : last_layer), n_embd_(model.n_embd())
{
    if (first_layer_ < 0 || last_layer_ >= model_.n_layer() || first_layer_ > last_layer_)
    {
        throw std::invalid_argument("invalid pipeline layer range");
    }
    if (context_size == 0)
    {
        context_size = static_cast<std::uint32_t>(std::max(1, model_.n_ctx_train()));
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx = context_size;
    params.n_batch = context_size;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.no_perf = true;
    params.embeddings = !is_last();
    params.pipeline_first_layer = first_layer_;
    params.pipeline_last_layer = last_layer_;
    context_ = llama_init_from_model(model_.raw(), params);
    if (context_ == nullptr)
    {
        throw std::runtime_error("could not create pipeline context");
    }

    sampler_ = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (sampler_ == nullptr)
    {
        llama_free(context_);
        context_ = nullptr;
        throw std::runtime_error("could not create pipeline sampler");
    }
    llama_sampler_chain_add(sampler_, llama_sampler_init_greedy());
}

PipelineEngine::~PipelineEngine()
{
    if (sampler_ != nullptr)
    {
        llama_sampler_free(sampler_);
    }
    if (context_ != nullptr)
    {
        llama_free(context_);
    }
}

bool PipelineEngine::is_first() const noexcept
{
    return first_layer_ == 0;
}

bool PipelineEngine::is_last() const noexcept
{
    return last_layer_ == model_.n_layer() - 1;
}

int PipelineEngine::n_embd() const noexcept
{
    return n_embd_;
}

void PipelineEngine::decode_batch(llama_batch &batch)
{
    if (llama_decode(context_, batch) != 0)
    {
        throw std::runtime_error("llama.cpp pipeline decode failed");
    }
}

PipelineActivation PipelineEngine::collect_hidden(int n_tokens,
                                                  const std::vector<std::int32_t> &positions) const
{
    PipelineActivation output;
    output.n_tokens = static_cast<std::uint32_t>(n_tokens);
    output.n_embd = static_cast<std::uint32_t>(n_embd_);
    output.positions = positions;
    output.data.resize(static_cast<std::size_t>(n_tokens) * n_embd_);
    for (int index = 0; index < n_tokens; ++index)
    {
        const float *row = llama_get_embeddings_ith(context_, index);
        if (row == nullptr)
        {
            throw std::runtime_error("pipeline stage did not produce hidden states");
        }
        std::memcpy(output.data.data() + static_cast<std::size_t>(index) * n_embd_,
                    row,
                    sizeof(float) * static_cast<std::size_t>(n_embd_));
    }
    return output;
}

PipelineActivation PipelineEngine::prefill(std::string_view prompt,
                                           const std::vector<std::int32_t> &prefix_tokens)
{
    if (prompt.empty() || !is_valid_utf8(prompt))
    {
        throw std::invalid_argument("pipeline prompt must be non-empty valid UTF-8");
    }
    const llama_vocab *vocab = model_.vocab();
    const int required = llama_tokenize(
        vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, false);
    if (required >= 0 || required == INT32_MIN)
    {
        throw std::runtime_error("could not determine pipeline prompt token count");
    }
    std::vector<llama_token> tokens(static_cast<std::size_t>(-required));
    const int count = llama_tokenize(vocab,
                                     prompt.data(),
                                     static_cast<int32_t>(prompt.size()),
                                     tokens.data(),
                                     static_cast<int32_t>(tokens.size()),
                                     true,
                                     false);
    if (count <= 0)
    {
        throw std::runtime_error("could not tokenize pipeline prompt");
    }
    tokens.resize(static_cast<std::size_t>(count));
    const int vocab_size = llama_vocab_n_tokens(vocab);
    for (const std::int32_t token : prefix_tokens)
    {
        if (token < 0 || token >= vocab_size)
        {
            throw std::invalid_argument("pipeline prefix token is outside the vocabulary");
        }
        tokens.push_back(static_cast<llama_token>(token));
    }
    if (static_cast<std::uint32_t>(tokens.size()) >=
        static_cast<std::uint32_t>(llama_n_ctx(context_)))
    {
        throw std::invalid_argument("pipeline prompt exceeds the context size");
    }

    llama_memory_clear(llama_get_memory(context_), true);

    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index)
    {
        batch.token[index] = tokens[index];
        batch.pos[index] = static_cast<llama_pos>(index);
        batch.n_seq_id[index] = 1;
        batch.seq_id[index][0] = 0;
        batch.logits[index] = (index + 1 == tokens.size()) ? 1 : 0;
    }
    try
    {
        decode_batch(batch);
    }
    catch (...)
    {
        llama_batch_free(batch);
        throw;
    }
    llama_batch_free(batch);
    n_past_ = static_cast<int>(tokens.size());

    if (is_last())
    {
        return {};
    }
    std::vector<std::int32_t> positions(tokens.size());
    for (std::size_t index = 0; index < tokens.size(); ++index)
    {
        positions[index] = static_cast<std::int32_t>(index);
    }
    return collect_hidden(static_cast<int>(tokens.size()), positions);
}

PipelineActivation PipelineEngine::decode_token(int token)
{
    const int position = n_past_++;
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.token[0] = token;
    batch.pos[0] = position;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    try
    {
        decode_batch(batch);
    }
    catch (...)
    {
        llama_batch_free(batch);
        throw;
    }
    llama_batch_free(batch);

    if (is_last())
    {
        return {};
    }
    return collect_hidden(1, {position});
}

PipelineActivation PipelineEngine::decode_activation(const PipelineActivation &input)
{
    if (input.n_tokens == 0 || input.n_tokens != input.positions.size())
    {
        throw std::invalid_argument("pipeline activation shape is invalid");
    }
    if (input.n_embd != static_cast<std::uint32_t>(n_embd_))
    {
        throw std::invalid_argument("pipeline activation embedding size does not match");
    }
    if (input.data.size() != static_cast<std::size_t>(input.n_tokens) * n_embd_)
    {
        throw std::invalid_argument("pipeline activation data size does not match");
    }

    llama_batch batch = llama_batch_init(static_cast<int32_t>(input.n_tokens), n_embd_, 1);
    batch.n_tokens = static_cast<int32_t>(input.n_tokens);
    std::memcpy(batch.embd,
                input.data.data(),
                sizeof(float) * static_cast<std::size_t>(input.n_tokens) * n_embd_);
    std::int32_t max_position = 0;
    for (std::uint32_t index = 0; index < input.n_tokens; ++index)
    {
        batch.pos[index] = input.positions[index];
        batch.n_seq_id[index] = 1;
        batch.seq_id[index][0] = 0;
        batch.logits[index] = (index + 1 == input.n_tokens) ? 1 : 0;
        max_position = std::max(max_position, input.positions[index]);
    }
    try
    {
        decode_batch(batch);
    }
    catch (...)
    {
        llama_batch_free(batch);
        throw;
    }
    llama_batch_free(batch);
    n_past_ = std::max(n_past_, static_cast<int>(max_position) + 1);

    if (is_last())
    {
        return {};
    }
    return collect_hidden(static_cast<int>(input.n_tokens), input.positions);
}

int PipelineEngine::sample()
{
    return llama_sampler_sample(sampler_, context_, -1);
}

std::string PipelineEngine::token_text(int token) const
{
    std::string text;
    char buffer[256];
    int size = llama_token_to_piece(model_.vocab(), token, buffer, sizeof(buffer), 0, false);
    if (size < 0)
    {
        std::vector<char> piece(static_cast<std::size_t>(-size));
        size = llama_token_to_piece(
            model_.vocab(), token, piece.data(), static_cast<int32_t>(piece.size()), 0, false);
        if (size < 0)
        {
            throw std::runtime_error("could not convert pipeline token to UTF-8");
        }
        text.assign(piece.data(), static_cast<std::size_t>(size));
    }
    else
    {
        text.assign(buffer, static_cast<std::size_t>(size));
    }
    return text;
}

bool PipelineEngine::is_eog(int token) const
{
    return llama_vocab_is_eog(model_.vocab(), token);
}

int PipelineEngine::position() const noexcept
{
    return n_past_;
}

std::vector<std::uint8_t> PipelineEngine::save_state() const
{
    const std::size_t size = llama_state_seq_get_size(context_, 0);
    if (size == 0)
    {
        throw std::runtime_error("pipeline state is empty");
    }
    std::vector<std::uint8_t> state(size);
    const std::size_t written = llama_state_seq_get_data(context_, state.data(), state.size(), 0);
    if (written != state.size())
    {
        throw std::runtime_error("could not save pipeline state");
    }
    return state;
}

void PipelineEngine::reset()
{
    llama_memory_clear(llama_get_memory(context_), true);
    n_past_ = 0;
}

void PipelineEngine::restore_state(const std::vector<std::uint8_t> &state, int position)
{
    if (state.empty() || position < 0)
    {
        throw std::invalid_argument("pipeline state is invalid");
    }
    const std::size_t read = llama_state_seq_set_data(context_, state.data(), state.size(), 0);
    if (read != state.size())
    {
        throw std::runtime_error("could not restore pipeline state");
    }
    n_past_ = position;
}

} // namespace shard
