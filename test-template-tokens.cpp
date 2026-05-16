#include "llama.h"
#include "llama-prefill.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static const char * model_path = "/mnt/d/models/LLM/Qwen3-1.7B-Q4_K_M.gguf";
static const int   n_gpu_layers = 99;
static const int   n_gen = 32;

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

// Build Qwen3 chat template tokens for a user message
static void build_qwen3_template(const llama_vocab * vocab,
                                  std::vector<llama_token> & prefix,
                                  std::vector<llama_token> & suffix) {
    // Prefix: <|im_start|>user\n
    const char * pre = "<|im_start|>user\n";
    int n_pre = -llama_tokenize(vocab, pre, strlen(pre), NULL, 0, true, true);
    prefix.resize(n_pre);
    llama_tokenize(vocab, pre, strlen(pre), prefix.data(), n_pre, true, true);

    // Suffix: <|im_end|>\n<|im_start|>assistant\n
    const char * suf = "<|im_end|>\n<|im_start|>assistant\n";
    int n_suf = -llama_tokenize(vocab, suf, strlen(suf), NULL, 0, true, true);
    suffix.resize(n_suf);
    llama_tokenize(vocab, suf, strlen(suf), suffix.data(), n_suf, true, true);
}

static bool logits_match(llama_context * a, llama_context * b, int n_vocab) {
    float * la = llama_get_logits_ith(a, -1);
    float * lb = llama_get_logits_ith(b, -1);
    int top_a = 0, top_b = 0;
    float max_a = -1e9, max_b = -1e9;
    double max_diff = 0;
    for (int i = 0; i < n_vocab; i++) {
        float diff = fabsf(la[i] - lb[i]);
        if (diff > max_diff) max_diff = diff;
        if (la[i] > max_a) { max_a = la[i]; top_a = i; }
        if (lb[i] > max_b) { max_b = lb[i]; top_b = i; }
    }
    printf("    Top-1: %d vs %d [%s]  max_diff=%.4f\n",
           top_a, top_b, top_a == top_b ? "MATCH" : "DIFF", max_diff);
    return (top_a == top_b);
}

int main() {
    std::setlocale(LC_NUMERIC, "C");
    printf("=== Template Token Integration Test ===\n\n");

    ggml_backend_load_all();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "FAIL\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    // Build Qwen3 template tokens
    std::vector<llama_token> t_prefix, t_suffix;
    build_qwen3_template(vocab, t_prefix, t_suffix);

    printf("Template tokens: prefix=%zu, suffix=%zu\n",
           t_prefix.size(), t_suffix.size());
    printf("Prefix: \"<|im_start|>user\\n\"\n");
    printf("Suffix: \"<|im_end|>\\n<|im_start|>assistant\\n\"\n\n");

    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;

    // ---- Test: full template with streaming prefill ----
    printf("--- Test: template prefix + streaming text + template suffix ---\n");

    const char * user_text = "今天天气真好适合出去散步";

    // Baseline: tokenize the FULL template
    std::string full_prompt = "<|im_start|>user\n"
                              + std::string(user_text)
                              + "<|im_end|>\n<|im_start|>assistant\n";
    int n_batch = -llama_tokenize(vocab, full_prompt.c_str(), full_prompt.size(),
                                  NULL, 0, true, true);
    std::vector<llama_token> full_toks(n_batch);
    llama_tokenize(vocab, full_prompt.c_str(), full_prompt.size(),
                   full_toks.data(), n_batch, true, true);
    printf("Full template: %d tokens\n", n_batch);

    // Baseline context
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_batch + n_gen + 16;
    cp.n_batch = n_batch + n_gen;
    cp.no_perf = false;
    llama_context * ctx_a = llama_init_from_model(model, cp);
    llama_batch batch = llama_batch_get_one(full_toks.data(), n_batch);
    llama_decode(ctx_a, batch);

    // Streaming context: template tokens + text + template tokens
    llama_context * ctx_b = llama_init_from_model(model, cp);
    auto * ts = llama_prefill_text_init(ctx_b, vocab, 2);

    // Step 1: prefix template tokens (fixed)
    int n1 = llama_prefill_text_append_tokens(ts, t_prefix.data(), t_prefix.size());
    printf("  append_tokens(prefix): +%d\n", n1);

    // Step 2: streaming user text
    int n2 = llama_prefill_text_append(ts, user_text);
    printf("  append(\"%s\"): +%d\n", user_text, n2);

    // Step 3: suffix template tokens (fixed)
    int n3 = llama_prefill_text_append_tokens(ts, t_suffix.data(), t_suffix.size());
    printf("  append_tokens(suffix): +%d\n", n3);

    // Step 4: finish
    int total = llama_prefill_text_finish(ts);
    printf("  finish: total=%d\n", total);

    if (logits_match(ctx_a, ctx_b, n_vocab)) {
        printf("  PASS: logits match full-template baseline\n");
    } else {
        printf("  FAIL\n");
    }

    llama_prefill_text_free(ts);
    llama_free(ctx_b);
    llama_free(ctx_a);

    // ---- Multi-turn test ----
    printf("\n--- Multi-turn with template tokens ---\n");

    cp.n_ctx = 512;
    cp.n_batch = 64;
    llama_context * ctx_mt = llama_init_from_model(model, cp);
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // Turn 1
    {
        auto * ts1 = llama_prefill_text_init(ctx_mt, vocab, 2);
        llama_prefill_text_append_tokens(ts1, t_prefix.data(), t_prefix.size());
        llama_prefill_text_append(ts1, "你好");
        llama_prefill_text_append_tokens(ts1, t_suffix.data(), t_suffix.size());
        llama_prefill_text_finish(ts1);
        llama_prefill_text_free(ts1);

        std::string resp = generate(vocab, ctx_mt, smpl, 30);
        printf("Turn 1: \"你好\" → \"%s\"\n", resp.c_str());
    }

    // Turn 2 — only new user text + template tokens (history in KV cache)
    {
        auto * ts2 = llama_prefill_text_init(ctx_mt, vocab, 2);
        llama_prefill_text_append_tokens(ts2, t_prefix.data(), t_prefix.size());
        llama_prefill_text_append(ts2, "那明天呢");
        llama_prefill_text_append_tokens(ts2, t_suffix.data(), t_suffix.size());
        llama_prefill_text_finish(ts2);
        llama_prefill_text_free(ts2);

        std::string resp = generate(vocab, ctx_mt, smpl, 30);
        printf("Turn 2: \"那明天呢\" → \"%s\"\n", resp.c_str());
    }

    llama_sampler_free(smpl);
    llama_free(ctx_mt);
    llama_model_free(model);
    printf("\n=== Done ===\n");
    return 0;
}
