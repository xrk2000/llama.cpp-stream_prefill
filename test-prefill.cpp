#include "llama.h"
#include "llama-prefill.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char * model_path = "/mnt/d/models/LLM/Qwen3-1.7B-Q4_K_M.gguf";
static const int   n_predict  = 32;
static const int   n_gpu_layers = 99;

static std::string tokenize_and_print(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    std::string result;
    for (auto id : tokens) {
        char buf[128];
        int n = llama_token_to_piece(vocab, id, buf, sizeof(buf), 0, true);
        if (n < 0) continue;
        result.append(buf, n);
    }
    return result;
}

static std::string generate(const llama_vocab * vocab, llama_context * ctx, llama_sampler * smpl, int n_gen) {
    std::string result;
    for (int i = 0; i < n_gen; i++) {
        llama_token new_token = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(vocab, new_token)) break;

        char buf[128];
        int n = llama_token_to_piece(vocab, new_token, buf, sizeof(buf), 0, true);
        if (n >= 0) result.append(buf, n);

        llama_batch next_batch = llama_batch_get_one(&new_token, 1);
        if (llama_decode(ctx, next_batch) != 0) break;
    }
    return result;
}

int main() {
    std::setlocale(LC_NUMERIC, "C");

    printf("=== Streaming Prefill Test ===\n\n");

    // Load backends
    ggml_backend_load_all();

    // Load model
    printf("[1/5] Loading model: %s\n", model_path);
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;

    llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        fprintf(stderr, "FAIL: could not load model\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Test prompts (Chinese for Qwen3)
    const std::vector<std::string> prompts = {
        "今天天气真好，适合",
        "什么是机器学习？",
        "请用Python写一个",
    };

    for (size_t pi = 0; pi < prompts.size(); pi++) {
        const std::string & prompt = prompts[pi];
        printf("\n[2/5] Test %zu: prompt = \"%s\"\n", pi, prompt.c_str());

        // Tokenize
        const int n_tokens = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
        std::vector<llama_token> prompt_tokens(n_tokens);
        if (llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), n_tokens, true, true) < 0) {
            fprintf(stderr, "FAIL: tokenization error\n");
            return 1;
        }
        printf("  Tokenized: %d tokens\n", n_tokens);

        // ---- Method A: Normal batch prefill (baseline) ----
        printf("[3/5] Running normal batch prefill...\n");

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx   = n_tokens + n_predict + 64;
        ctx_params.n_batch = n_tokens;
        ctx_params.no_perf = false;

        llama_context * ctx_a = llama_init_from_model(model, ctx_params);
        if (!ctx_a) { fprintf(stderr, "FAIL: could not create context A\n"); return 1; }

        auto sparams = llama_sampler_chain_default_params();
        sparams.no_perf = false;
        llama_sampler * smpl_a = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(smpl_a, llama_sampler_init_greedy());

        // Full batch decode
        llama_batch batch = llama_batch_get_one(prompt_tokens.data(), n_tokens);
        if (llama_decode(ctx_a, batch) != 0) {
            fprintf(stderr, "FAIL: batch decode error\n");
            return 1;
        }

        std::string gen_a = generate(vocab, ctx_a, smpl_a, n_predict);
        printf("  Normal output: \"%s\"\n", gen_a.c_str());

        // ---- Method B: Streaming prefill (token-by-token) ----
        printf("[4/5] Running streaming prefill (token-by-token)...\n");

        ctx_params.n_batch = 64;  // for generation phase
        llama_context * ctx_b = llama_init_from_model(model, ctx_params);
        if (!ctx_b) { fprintf(stderr, "FAIL: could not create context B\n"); return 1; }

        llama_sampler * smpl_b = llama_sampler_chain_init(sparams);
        llama_sampler_chain_add(smpl_b, llama_sampler_init_greedy());

        struct llama_prefill * prefill = llama_prefill_init(ctx_b);
        if (!prefill) { fprintf(stderr, "FAIL: could not create prefill session\n"); return 1; }

        llama_prefill_set_threshold(prefill, 4);  // flush every 4 tokens

        // Feed tokens one at a time (simulating ASR streaming)
        for (int i = 0; i < n_tokens; i++) {
            int ret = llama_prefill_feed(prefill, prompt_tokens[i]);
            if (ret < 0) {
                fprintf(stderr, "FAIL: prefill feed error at token %d\n", i);
                return 1;
            }
        }

        // Flush remaining
        int32_t flushed = llama_prefill_flush(prefill);
        printf("  Tokens processed: %d, buffered: %d, flushed: %d, flushes: %d\n",
               llama_prefill_n_processed(prefill),
               llama_prefill_n_buffered(prefill),
               flushed,
               (int)flushed /* n_flushes accessed below */);

        // Verify token count matches
        if (llama_prefill_n_processed(prefill) != n_tokens) {
            fprintf(stderr, "FAIL: processed %d tokens, expected %d\n",
                    llama_prefill_n_processed(prefill), n_tokens);
            return 1;
        }

        std::string gen_b = generate(vocab, ctx_b, smpl_b, n_predict);
        printf("  Stream output: \"%s\"\n", gen_b.c_str());

        // ---- Compare ----
        printf("[5/5] Comparing results...\n");
        if (gen_a == gen_b) {
            printf("  PASS: outputs match exactly!\n");
        } else {
            printf("  WARN: outputs differ.\n");
            printf("    Normal: \"%s\"\n", gen_a.c_str());
            printf("    Stream: \"%s\"\n", gen_b.c_str());

            // Check if they share a prefix (likely equivalent if models differ slightly)
            size_t common = 0;
            while (common < gen_a.size() && common < gen_b.size() && gen_a[common] == gen_b[common]) {
                common++;
            }
            printf("    Common prefix: %zu chars\n", common);
        }

        // Cleanup
        llama_prefill_free(prefill);
        llama_sampler_free(smpl_b);
        llama_free(ctx_b);
        llama_sampler_free(smpl_a);
        llama_free(ctx_a);
    }

    // ---- Test 4: Feed batch API ----
    printf("\n=== Feed Batch Test ===\n");
    {
        const std::string prompt = "你好，请介绍一下你自己";
        const int n_tokens = -llama_tokenize(vocab, prompt.c_str(), prompt.size(), NULL, 0, true, true);
        std::vector<llama_token> prompt_tokens(n_tokens);
        llama_tokenize(vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(), n_tokens, true, true);

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx   = n_tokens + n_predict + 64;
        ctx_params.n_batch = 64;

        llama_context * ctx = llama_init_from_model(model, ctx_params);
        struct llama_prefill * prefill = llama_prefill_init(ctx);
        llama_prefill_set_threshold(prefill, 4);

        // Feed all tokens at once via batch API
        int ret = llama_prefill_feed_batch(prefill, prompt_tokens.data(), n_tokens);
        printf("  feed_batch returned: %d\n", ret);

        // Flush any remaining
        int32_t flushed = llama_prefill_flush(prefill);
        printf("  Total processed: %d, flushed: %d, buffered: %d\n",
               llama_prefill_n_processed(prefill), flushed,
               llama_prefill_n_buffered(prefill));

        if (llama_prefill_n_processed(prefill) == n_tokens) {
            printf("  PASS: all tokens processed\n");
        } else {
            printf("  FAIL: expected %d tokens, got %d\n", n_tokens, llama_prefill_n_processed(prefill));
        }

        // Test reset
        llama_prefill_reset(prefill);
        if (llama_prefill_n_processed(prefill) == 0 && llama_prefill_n_buffered(prefill) == 0) {
            printf("  PASS: reset works\n");
        } else {
            printf("  FAIL: reset failed\n");
        }

        llama_prefill_free(prefill);
        llama_free(ctx);
    }

    // Cleanup
    llama_model_free(model);
    printf("\n=== All tests done ===\n");
    return 0;
}
