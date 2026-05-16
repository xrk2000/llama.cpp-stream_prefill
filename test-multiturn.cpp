#include "llama.h"
#include "llama-prefill.h"

#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char * model_path = "/mnt/d/models/LLM/Qwen3-1.7B-Q4_K_M.gguf";
static const int   n_gpu_layers = 99;

static std::string generate(const llama_vocab * v, llama_context * ctx,
                            llama_sampler * smpl, int n) {
    std::string out;
    for (int i = 0; i < n; i++) {
        llama_token tok = llama_sampler_sample(smpl, ctx, -1);
        if (llama_vocab_is_eog(v, tok)) break;
        char buf[128];
        int len = llama_token_to_piece(v, tok, buf, sizeof(buf), 0, true);
        if (len >= 0) out.append(buf, len);
        llama_batch next = llama_batch_get_one(&tok, 1);
        if (llama_decode(ctx, next) != 0) break;
    }
    return out;
}

int main() {
    std::setlocale(LC_NUMERIC, "C");
    printf("=== Multi-Turn KV Cache Reuse Demo ===\n\n");

    ggml_backend_load_all();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "FAIL\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;

    // ==========================================
    // Multi-turn setup: use a SINGLE context for all turns
    // ==========================================
    const int n_ctx = 512;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = 64;
    cp.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cp);
    auto * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // ==========================================
    // Turn 1: "今天天气怎么样"
    // ==========================================
    printf("=== Turn 1 ===\n");

    // 1a. Streaming prefill of user input
    auto * pf1 = llama_prefill_init(ctx);
    llama_prefill_set_threshold(pf1, 1);

    // Simulate ASR streaming "今天天气怎么样"
    const char * turn1_text = "今天天气怎么样";
    int n1 = -llama_tokenize(vocab, turn1_text, strlen(turn1_text), NULL, 0, true, true);
    std::vector<llama_token> toks1(n1);
    llama_tokenize(vocab, turn1_text, strlen(turn1_text), toks1.data(), n1, true, true);

    printf("Turn 1 tokens: %d, positions 0-%d\n", n1, n1-1);
    for (int i = 0; i < n1; i++) {
        llama_prefill_feed(pf1, toks1[i]);
    }
    llama_prefill_flush(pf1);
    llama_prefill_free(pf1);

    // 1b. Generate response
    std::string resp1 = generate(vocab, ctx, smpl, 50);
    printf("User:   %s\n", turn1_text);
    printf("Assistant: %s\n\n", resp1.c_str());

    // Check: how many tokens are now in the KV cache?
    llama_memory_t mem = llama_get_memory(ctx);
    llama_pos pos_after_t1 = llama_memory_seq_pos_max(mem, 0);
    printf("KV cache position after turn 1: %d\n\n", pos_after_t1);

    // ==========================================
    // Turn 2: "那明天呢"
    // KEY: prefill session auto-starts from KV cache end
    // ==========================================
    printf("=== Turn 2 ===\n");

    auto * pf2 = llama_prefill_init(ctx);
    llama_prefill_set_threshold(pf2, 1);

    const char * turn2_text = "那明天呢";
    int n2 = -llama_tokenize(vocab, turn2_text, strlen(turn2_text), NULL, 0, true, true);
    std::vector<llama_token> toks2(n2);
    llama_tokenize(vocab, turn2_text, strlen(turn2_text), toks2.data(), n2, true, true);

    printf("Turn 2 tokens: %d\n", n2);
    printf("Turn 1 ended at position %d\n", pos_after_t1);

    // Check what position the prefill thinks it starts at
    // llama_prefill_init calls llama_prefill_init_pos on first feed,
    // which queries llama_memory_seq_pos_max(mem, 0) + 1
    // This correctly starts after the last token of turn 1

    for (int i = 0; i < n2; i++) {
        llama_prefill_feed(pf2, toks2[i]);
    }
    llama_prefill_flush(pf2);
    llama_prefill_free(pf2);

    llama_pos pos_after_t2 = llama_memory_seq_pos_max(mem, 0);

    // Verify: position should be pos_after_t1 + n2 + generated_tokens_from_t1
    printf("Turn 2 tokens placed at positions starting from %d\n", pos_after_t1 + 1);
    printf("KV cache position after turn 2 prefill: %d\n\n", pos_after_t2);

    // 2b. Generate response
    std::string resp2 = generate(vocab, ctx, smpl, 50);
    printf("User:   %s\n", turn2_text);
    printf("Assistant: %s\n\n", resp2.c_str());

    // ==========================================
    // Performance comparison
    // ==========================================
    printf("=== Performance Analysis ===\n");
    printf("Without KV cache reuse, turn 2 would re-process:\n");
    printf("  Turn 1 tokens + Turn 1 response + Turn 2 new = many tokens\n");
    printf("With KV cache reuse, turn 2 only processes:\n");
    printf("  Turn 2 new tokens (%d tokens)\n", n2);
    printf("  This is prompt caching + streaming prefill working together.\n\n");

    printf("=== Key points ===\n");
    printf("1. llama_prefill_init() auto-detects KV cache end via\n");
    printf("   llama_memory_seq_pos_max() — no manual position tracking.\n");
    printf("2. Each turn creates a NEW prefill session.\n");
    printf("3. The old session is freed after flush; KV cache persists.\n");
    printf("4. For text-level API, feed only the NEW user message,\n");
    printf("   not the full conversation history.\n");

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
