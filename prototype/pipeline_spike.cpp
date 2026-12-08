// Standalone M1 spike: split a Llama model at layer L and pass hidden states
// between two contexts. Compares logits against a full-model reference.
//
// Build against a patched llama.cpp tree:
//   g++ -std=c++17 -O2 prototype/pipeline_spike.cpp \
//     -I "$LLAMA/include" -I "$LLAMA/ggml/include" \
//     -L "$LLAMA/build/bin" -llama -Wl,-rpath,"$LLAMA/build/bin" \
//     -o build/pipeline_spike

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace
{

struct Contexts
{
    llama_context *full = nullptr;
    llama_context *first = nullptr;
    llama_context *second = nullptr;
};

Contexts make_contexts(llama_model *model, int split, int threads)
{
    const int n_layer = llama_model_n_layer(model);
    if (split <= 0 || split >= n_layer)
    {
        std::fprintf(stderr, "invalid split %d for %d layers\n", split, n_layer);
        std::exit(2);
    }

    llama_context_params params = llama_context_default_params();
    params.n_ctx = 2048;
    params.n_batch = 2048;
    params.n_threads = threads;
    params.n_threads_batch = threads;
    params.no_perf = true;

    Contexts ctx;
    ctx.full = llama_init_from_model(model, params);

    params.embeddings = true;
    params.pipeline_first_layer = 0;
    params.pipeline_last_layer = split - 1;
    ctx.first = llama_init_from_model(model, params);

    params.embeddings = false;
    params.pipeline_first_layer = split;
    params.pipeline_last_layer = -1;
    ctx.second = llama_init_from_model(model, params);

    if (!ctx.full || !ctx.first || !ctx.second)
    {
        std::fprintf(stderr, "failed to create contexts\n");
        std::exit(2);
    }
    return ctx;
}

std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &prompt)
{
    const int required =
        llama_tokenize(vocab, prompt.data(), static_cast<int32_t>(prompt.size()), nullptr, 0, true, false);
    if (required >= 0)
    {
        std::fprintf(stderr, "unexpected tokenizer result %d\n", required);
        std::exit(2);
    }
    std::vector<llama_token> tokens(static_cast<std::size_t>(-required));
    const int count = llama_tokenize(vocab,
                                     prompt.data(),
                                     static_cast<int32_t>(prompt.size()),
                                     tokens.data(),
                                     static_cast<int32_t>(tokens.size()),
                                     true,
                                     false);
    if (count < 0)
    {
        std::fprintf(stderr, "tokenize failed\n");
        std::exit(2);
    }
    tokens.resize(static_cast<std::size_t>(count));
    return tokens;
}

std::vector<float> embeddings(llama_context *ctx, int n_tokens, int n_embd)
{
    std::vector<float> out(static_cast<std::size_t>(n_tokens) * n_embd);
    for (int i = 0; i < n_tokens; ++i)
    {
        const float *row = llama_get_embeddings_ith(ctx, i);
        if (!row)
        {
            std::fprintf(stderr, "missing embedding %d\n", i);
            std::exit(2);
        }
        std::memcpy(out.data() + static_cast<std::size_t>(i) * n_embd, row,
                    sizeof(float) * n_embd);
    }
    return out;
}

int argmax(const float *logits, int n_vocab)
{
    int best = 0;
    for (int i = 1; i < n_vocab; ++i)
    {
        if (logits[i] > logits[best])
        {
            best = i;
        }
    }
    return best;
}

void decode_tokens(llama_context *ctx, const std::vector<llama_token> &tokens, int n_past)
{
    llama_batch batch = llama_batch_init(static_cast<int32_t>(tokens.size()), 0, 1);
    batch.n_tokens = static_cast<int32_t>(tokens.size());
    for (std::size_t i = 0; i < tokens.size(); ++i)
    {
        batch.token[i] = tokens[i];
        batch.pos[i] = n_past + static_cast<int>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == tokens.size()) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0)
    {
        std::fprintf(stderr, "decode tokens failed\n");
        std::exit(2);
    }
    llama_batch_free(batch);
}

void decode_embeddings(llama_context *ctx,
                       const std::vector<float> &data,
                       int n_tokens,
                       int n_embd,
                       int n_past)
{
    llama_batch batch = llama_batch_init(n_tokens, n_embd, 1);
    batch.n_tokens = n_tokens;
    std::memcpy(batch.embd, data.data(), sizeof(float) * data.size());
    for (int i = 0; i < n_tokens; ++i)
    {
        batch.pos[i] = n_past + i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 == n_tokens) ? 1 : 0;
    }
    if (llama_decode(ctx, batch) != 0)
    {
        std::fprintf(stderr, "decode embeddings failed\n");
        std::exit(2);
    }
    llama_batch_free(batch);
}

float max_abs_diff(const float *a, const float *b, int n)
{
    float diff = 0.0f;
    for (int i = 0; i < n; ++i)
    {
        diff = std::max(diff, std::fabs(a[i] - b[i]));
    }
    return diff;
}

} // namespace

int main(int argc, char **argv)
{
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: %s MODEL.gguf [SPLIT_LAYER] [THREADS]\n", argv[0]);
        return 2;
    }
    const char *model_path = argv[1];
    const int threads = argc > 3 ? std::atoi(argv[3]) : 4;

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model *model = llama_model_load_from_file(model_path, model_params);
    if (!model)
    {
        std::fprintf(stderr, "could not load %s\n", model_path);
        return 2;
    }

    const int n_layer = llama_model_n_layer(model);
    const int n_embd = llama_model_n_embd(model);
    const int split = argc > 2 ? std::atoi(argv[2]) : std::max(1, n_layer / 2);
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::printf("model layers=%d embd=%d split=%d threads=%d\n", n_layer, n_embd, split, threads);
    Contexts ctx = make_contexts(model, split, threads);

    const std::string prompt = "The capital of France is";
    const auto tokens = tokenize(llama_model_get_vocab(model), prompt);
    std::printf("prompt tokens=%zu\n", tokens.size());
    if (tokens.empty() || static_cast<int>(tokens.size()) >= 2048)
    {
        std::fprintf(stderr, "prompt too long or empty\n");
        return 2;
    }

    // Full-model reference.
    decode_tokens(ctx.full, tokens, 0);
    const float *full_logits = llama_get_logits_ith(ctx.full, -1);
    const int full_next = argmax(full_logits, n_vocab);

    // Stage 1: prompt through layers [0, split).
    decode_tokens(ctx.first, tokens, 0);
    std::vector<float> hidden = embeddings(ctx.first, static_cast<int>(tokens.size()), n_embd);

    // Stage 2: hidden states through layers [split, n_layer).
    decode_embeddings(ctx.second, hidden, static_cast<int>(tokens.size()), n_embd, 0);
    const float *split_logits = llama_get_logits_ith(ctx.second, -1);
    const int split_next = argmax(split_logits, n_vocab);

    const float diff = max_abs_diff(full_logits, split_logits, n_vocab);
    std::printf("next token full=%d split=%d match=%s max_abs_diff=%.6f\n",
                full_next,
                split_next,
                full_next == split_next ? "yes" : "no",
                diff);

    // Greedy continuation through the split pipeline for a few tokens.
    int n_past = static_cast<int>(tokens.size());
    int token_full = full_next;
    int token_split = split_next;
    bool matched = token_full == token_split;
    for (int step = 0; step < 4; ++step)
    {
        decode_tokens(ctx.full, {static_cast<llama_token>(token_full)}, n_past);
        const float *logits_full = llama_get_logits_ith(ctx.full, -1);
        const int next_full = argmax(logits_full, n_vocab);

        // First stage: embed the sampled token and run its layers.
        decode_tokens(ctx.first, {static_cast<llama_token>(token_split)}, n_past);
        std::vector<float> one = embeddings(ctx.first, 1, n_embd);
        decode_embeddings(ctx.second, one, 1, n_embd, n_past);
        const float *logits_split = llama_get_logits_ith(ctx.second, -1);
        const int next_split = argmax(logits_split, n_vocab);

        matched = matched && next_full == next_split;
        std::printf("step %d full=%d split=%d match=%s diff=%.6f\n",
                    step + 1,
                    next_full,
                    next_split,
                    next_full == next_split ? "yes" : "no",
                    max_abs_diff(logits_full, logits_split, n_vocab));
        token_full = next_full;
        token_split = next_split;
        ++n_past;
    }

    llama_free(ctx.full);
    llama_free(ctx.first);
    llama_free(ctx.second);
    llama_model_free(model);
    llama_backend_free();

    if (token_full != token_split || !matched)
    {
        std::fprintf(stderr, "pipeline mismatch\n");
        return 1;
    }
    std::printf("pipeline matches full model\n");
    return 0;
}
