#include "llama.h"
#include "llama-prefill.h"

#include <algorithm>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char * model_path = "/mnt/d/models/LLM/Qwen3-1.7B-Q4_K_M.gguf";
static const int   n_gpu_layers = 99;

using Clock = std::chrono::high_resolution_clock;

// Time a single-batch prefill
static double bench_batch(llama_context * ctx, llama_token * tokens, int n_tokens) {
    llama_batch batch = llama_batch_get_one(tokens, n_tokens);
    auto t0 = Clock::now();
    llama_decode(ctx, batch);
    auto t1 = Clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}

int main() {
    std::setlocale(LC_NUMERIC, "C");
    printf("=== Streaming Prefill Benchmark ===\n\n");

    ggml_backend_load_all();

    // Load model
    printf("Loading model...\n");
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, model_params);
    if (!model) { fprintf(stderr, "FAIL: load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    // Build a ~20 token Chinese prompt (realistic single utterance)
    const std::string prompt_text = "今天天气真好适合出去散步我觉得可以去公园走走";
    int n_prompt = -llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), NULL, 0, true, true);
    std::vector<llama_token> prompt_tokens(n_prompt);
    llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), prompt_tokens.data(), n_prompt, true, true);
    printf("Prompt: %d tokens\n\n", n_prompt);

    const int n_gen = 64; // room for generation

    // ===== 1. Baseline: single batch =====
    printf("===== 1. Baseline (single batch) =====\n");
    double baseline_ms = 0;
    {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = n_prompt + n_gen;
        p.n_batch = n_prompt;
        p.no_perf = false;
        llama_context * ctx = llama_init_from_model(model, p);

        // Warmup
        bench_batch(ctx, prompt_tokens.data(), n_prompt);
        // Measure
        baseline_ms = bench_batch(ctx, prompt_tokens.data(), n_prompt);
        printf("  Compute: %.2f ms  (%.1f tok/ms)\n\n", baseline_ms, n_prompt / baseline_ms);
        llama_free(ctx);
    }

    // ===== 2. Streaming: varying thresholds (no ASR delay) =====
    printf("===== 2. Streaming Prefill (no ASR delay, pure throughput) =====\n");
    printf("  %-8s  %10s  %10s  %10s  %10s\n", "thresh", "compute ms", "flushes", "slowdown", "tok/ms");

    const std::vector<int> thresholds = {1, 2, 3, 4, 5, 8, 16};

    for (int thresh : thresholds) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = n_prompt + n_gen;
        p.n_batch = thresh + 32;
        p.no_perf = false;
        llama_context * ctx = llama_init_from_model(model, p);

        auto * pf = llama_prefill_init(ctx);
        llama_prefill_set_threshold(pf, thresh);

        // Feed all tokens
        auto t0 = Clock::now();
        for (int i = 0; i < n_prompt; i++) {
            llama_prefill_feed(pf, prompt_tokens[i]);
        }
        llama_prefill_flush(pf);
        auto t1 = Clock::now();
        double compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        double slowdown = compute_ms / baseline_ms;
        printf("  %-8d  %10.2f  %10d  %9.2fx  %10.1f\n",
               thresh, compute_ms, (n_prompt + thresh - 1) / thresh, slowdown, n_prompt / compute_ms);

        llama_prefill_free(pf);
        llama_free(ctx);
    }

    // ===== 3. Streaming: realistic speech rate, varying thresholds =====
    const double speech_interval = 500.0; // 2 tokens/s, realistic speech
    printf("\n===== 3. Realistic Speech (2 t/s, %.0f ms/token, %d tokens) =====\n",
           speech_interval, n_prompt);
    printf("  %-12s  %10s  %10s  %10s  %12s\n",
           "thresh", "wall ms", "compute ms", "flushes", "after-last*");

    const std::vector<int> speech_thresholds = {1, 2, 3, 4, 8, 16};

    for (int thresh : speech_thresholds) {
        llama_context_params p = llama_context_default_params();
        p.n_ctx = n_prompt + n_gen;
        p.n_batch = thresh + 16;
        p.no_perf = false;
        llama_context * ctx = llama_init_from_model(model, p);

        auto * pf = llama_prefill_init(ctx);
        llama_prefill_set_threshold(pf, thresh);

        double asr_delay = 0.0;
        auto t0 = Clock::now();
        auto t_last_flush = t0;

        for (int i = 0; i < n_prompt; i++) {
            // Simulate ASR delay before each token
            auto ts = Clock::now();
            std::this_thread::sleep_for(
                std::chrono::microseconds((int64_t)(speech_interval * 1000.0)));
            asr_delay += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();

            int ret = llama_prefill_feed(pf, prompt_tokens[i]);
            if (ret == 1) {
                // A batch was just flushed — record the time
                t_last_flush = Clock::now();
            }
        }

        auto t_before_final = Clock::now();
        llama_prefill_flush(pf);
        auto t1 = Clock::now();

        double wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        double compute_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() - asr_delay;

        // Time from last ASR token to prefill complete (key latency metric)
        double after_last_ms = std::chrono::duration<double, std::milli>(t1 - t_before_final).count();

        // Number of actual flushes (auto + final)
        int n_auto_flushes = (n_prompt + thresh - 1) / thresh - 1;
        int n_flushes = n_auto_flushes + 1;

        printf("  %-12d  %10.2f  %10.2f  %10d  %10.2f ms\n",
               thresh, wall_ms, compute_ms, n_flushes, after_last_ms);

        llama_prefill_free(pf);
        llama_free(ctx);
    }

    printf("\n  * Time from last token arriving to prefill complete.\n");
    printf("  Baseline (batch): after last ASR token, wait %.2f ms for prefill.\n", baseline_ms);
    printf("  Streaming: after last token, just the final flush time (\"after-last\" column).\n");

    // Cleanup
    llama_model_free(model);
    printf("\n=== Done ===\n");
    return 0;
}
