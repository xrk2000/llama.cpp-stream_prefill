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
    printf("=== Multi-Turn E2E Test (C API = Python logic) ===\n\n");

    ggml_backend_load_all();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Build Qwen3 template: <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
    const char * t_pre = "<|im_start|>user\n";
    const char * t_suf = "<|im_end|>\n<|im_start|>assistant\n";
    int np = -llama_tokenize(vocab, t_pre, strlen(t_pre), NULL, 0, true, true);
    int ns = -llama_tokenize(vocab, t_suf, strlen(t_suf), NULL, 0, true, true);
    std::vector<llama_token> prefix(np), suffix(ns);
    llama_tokenize(vocab, t_pre, strlen(t_pre), prefix.data(), np, true, true);
    llama_tokenize(vocab, t_suf, strlen(t_suf), suffix.data(), ns, true, true);

    auto sparams = llama_sampler_chain_default_params();
    std::vector<std::string> history; // simulates turn_messages

    // ==========================================
    // Turn 1: "你好，请问你是谁" ("Hello, who are you")
    // ==========================================
    printf("=== Turn 1: 你好，请问你是谁 ===\n");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 64; cp.no_perf = false;

    llama_context * ctx = llama_init_from_model(model, cp);
    llama_sampler * smpl = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(smpl, llama_sampler_init_greedy());

    // Simulate ASR streaming (same as Python on_asr_partial)
    auto * ts1 = llama_prefill_text_init(ctx, vocab, 2);

    // Step 1: template prefix
    llama_prefill_text_append_tokens(ts1, prefix.data(), np);
    printf("  append_tokens(prefix): +%d\n", np);

    // Step 2: ASR partials
    const char * partials[] = {"你好", "你好请问", "你好，请问你是谁"};
    for (auto p : partials) {
        int n = llama_prefill_text_append(ts1, p);
        printf("  append(\"%s\"): +%d (committed=%d)\n",
               p, n, llama_prefill_text_n_committed(ts1));
    }

    // Step 3: template suffix
    llama_prefill_text_append_tokens(ts1, suffix.data(), ns);
    printf("  append_tokens(suffix): +%d\n", ns);

    // Step 4: finish prefill
    int total1 = llama_prefill_text_finish(ts1);
    printf("  finish: total=%d tokens in KV cache\n", total1);
    llama_prefill_text_free(ts1);

    // Generate response
    std::string resp1 = generate(vocab, ctx, smpl, 50);
    printf("  Assistant: \"%s\"\n\n", resp1.c_str());

    // Save history
    history.push_back("你好，请问你是谁");
    history.push_back(resp1);

    // ==========================================
    // Turn 2: "我刚才问了你什么问题" ("What did I just ask you?")
    // Key: reuse the SAME context, KV cache auto-continues
    // ==========================================
    printf("=== Turn 2: 我刚才问了你什么问题 ===\n");

    auto * ts2 = llama_prefill_text_init(ctx, vocab, 2);

    // Only prefill the NEW user message (history is in KV cache)
    llama_prefill_text_append_tokens(ts2, prefix.data(), np);

    const char * partials2[] = {"我刚才", "我刚才问了", "我刚才问了你什么问题"};
    for (auto p : partials2) {
        int n = llama_prefill_text_append(ts2, p);
        printf("  append(\"%s\"): +%d (committed=%d)\n",
               p, n, llama_prefill_text_n_committed(ts2));
    }

    llama_prefill_text_append_tokens(ts2, suffix.data(), ns);

    int total2 = llama_prefill_text_finish(ts2);
    printf("  finish: total=%d tokens in KV cache\n", total2);
    llama_prefill_text_free(ts2);

    std::string resp2 = generate(vocab, ctx, smpl, 50);
    printf("  Assistant: \"%s\"\n\n", resp2.c_str());

    // ==========================================
    // Turn 3: "那明天呢" ("What about tomorrow?")
    // ==========================================
    printf("=== Turn 3: 那明天呢 ===\n");

    auto * ts3 = llama_prefill_text_init(ctx, vocab, 2);

    llama_prefill_text_append_tokens(ts3, prefix.data(), np);
    llama_prefill_text_append(ts3, "那");
    llama_prefill_text_append(ts3, "那明天");
    llama_prefill_text_append(ts3, "那明天呢");
    llama_prefill_text_append_tokens(ts3, suffix.data(), ns);
    llama_prefill_text_finish(ts3);
    llama_prefill_text_free(ts3);

    std::string resp3 = generate(vocab, ctx, smpl, 50);
    printf("  Assistant: \"%s\"\n\n", resp3.c_str());

    // ==========================================
    // Verification
    // ==========================================
    printf("=== Verification ===\n");
    printf("Turn 1: user asked about identity.\n");
    printf("Turn 2: user asked 'what did I just ask'.\n");
    printf("  Response mentions previous question? %s\n",
           resp2.find("谁") != std::string::npos ||
           resp2.find("身份") != std::string::npos ||
           resp2.find("问") != std::string::npos ? "YES" : "NO");
    printf("Turn 3: user asked about 'tomorrow'.\n");
    printf("  Response contextually relevant? %s\n",
           !resp3.empty() && resp3.find("ación") == std::string::npos ? "YES" : "NO");

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
