#include "llama.h"
#include "llama-prefill.h"

#include <chrono>
#include <clocale>
#include <cstdio>
#include <string>
#include <thread>
#include <vector>

using Clock = std::chrono::high_resolution_clock;

static const int   n_gpu_layers = 99;
static const double speak_interval = 500.0; // ms per token (2 t/s realistic speech)
static const int   n_gen     = 64;

struct ModelInfo {
    const char * path;
    const char * name;
};

static const ModelInfo models[] = {
    {"/mnt/d/models/LLM/Qwen3-1.7B-Q4_K_M.gguf",           "Qwen3-1.7B"},
    {"/mnt/d/models/LLM/Qwen3-4B-Instruct-2507-Q4_K_M.gguf","Qwen3-4B"},
    {"/mnt/d/models/LLM/Qwen3-8B-Q4_K_M.gguf",             "Qwen3-8B"},
};

struct Result {
    double batch_ms;        // single-batch prefill time
    double batch_tok_ms;    // tokens/ms for batch
    double stream_wall_ms;  // wall-clock with ASR simulation
    double stream_comp_ms;  // actual GPU/CPU compute time
    double after_last_ms;   // time from last token to prefill done
    int    n_flushes;
    double compute_overhead_ms; // extra compute vs batch
};

static Result bench_one(llama_model * model, const llama_vocab * vocab,
                        const std::vector<llama_token> & tokens, int n_tokens,
                        const char * lib_path) {
    Result r = {};

    // -- Batch baseline --
    {
        llama_context_params p = llama_context_default_params();
        p.n_ctx   = n_tokens + n_gen;
        p.n_batch = n_tokens;
        p.no_perf = false;

        llama_context * ctx = llama_init_from_model(model, p);
        if (!ctx) { fprintf(stderr, "FAIL ctx\n"); return r; }

        llama_batch batch = llama_batch_get_one(const_cast<llama_token*>(tokens.data()), n_tokens);

        // warmup
        llama_decode(ctx, batch);
        // measure
        auto t0 = Clock::now();
        llama_decode(ctx, batch);
        auto t1 = Clock::now();
        r.batch_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        r.batch_tok_ms = n_tokens / r.batch_ms;

        llama_free(ctx);
    }

    // -- Streaming with realistic speech (thresh=1, token-at-a-time) --
    {
        llama_context_params p = llama_context_default_params();
        p.n_ctx   = n_tokens + n_gen;
        p.n_batch = n_tokens + 16; // for generation phase
        p.no_perf = false;

        llama_context * ctx = llama_init_from_model(model, p);
        if (!ctx) { fprintf(stderr, "FAIL ctx stream\n"); return r; }

        auto * pf = llama_prefill_init(ctx);
        llama_prefill_set_threshold(pf, 1); // token-at-a-time

        double asr_delay = 0.0;

        auto t0 = Clock::now();

        for (int i = 0; i < n_tokens; i++) {
            // Simulate speech gap
            auto ts = Clock::now();
            std::this_thread::sleep_for(
                std::chrono::microseconds((int64_t)(speak_interval * 1000.0)));
            asr_delay += std::chrono::duration<double, std::milli>(Clock::now() - ts).count();

            llama_prefill_feed(pf, tokens[i]);
        }

        auto t_before_final = Clock::now();
        llama_prefill_flush(pf);
        auto t1 = Clock::now();

        r.stream_wall_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        r.stream_comp_ms = r.stream_wall_ms - asr_delay;
        r.after_last_ms  = std::chrono::duration<double, std::milli>(t1 - t_before_final).count();
        r.n_flushes      = n_tokens; // thresh=1, every token triggers a flush + final flush (empty)
        r.compute_overhead_ms = r.stream_comp_ms - r.batch_ms;

        llama_prefill_free(pf);
        llama_free(ctx);
    }

    return r;
}

int main() {
    std::setlocale(LC_NUMERIC, "C");

    // Build the test prompt
    const std::string prompt_text = "今天天气真好适合出去散步我觉得可以去公园走走";
    // Models need to be loaded first to tokenize, so we'll do per-model

    printf("=== Realistic Speech Benchmark ===\n");
    printf("Prompt: \"%s\"\n", prompt_text.c_str());
    printf("Speech rate: %.0f ms/token (%.1f t/s)\n", speak_interval, 1000.0/speak_interval);
    printf("\n");

    // Header
    printf("%-14s %-6s  %10s  %10s  %10s  %10s  %10s  %10s\n",
           "Model", "Device", "batch ms", "tok/ms",
           "wall ms", "comp ms", "after-last", "overhead");
    printf("%-14s %-6s  %10s  %10s  %10s  %10s  %10s  %10s\n",
           "------", "------", "--------", "------",
           "-------", "-------", "----------", "--------");

    for (const auto & m : models) {
        // -- GPU --
        {
            ggml_backend_load_all();

            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = n_gpu_layers;
            llama_model * model = llama_model_load_from_file(m.path, mp);
            if (!model) { printf("  %-12s GPU: FAIL load\n", m.name); continue; }
            const llama_vocab * vocab = llama_model_get_vocab(model);

            // Tokenize
            int n_tok = -llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), NULL, 0, true, true);
            std::vector<llama_token> toks(n_tok);
            llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), toks.data(), n_tok, true, true);

            printf("  %-12s GPU    ", m.name);
            fflush(stdout);
            auto r = bench_one(model, vocab, toks, n_tok, nullptr);
            printf("%10.2f  %10.1f  %10.1f  %10.2f  %10.2f  %+10.2f\n",
                   r.batch_ms, r.batch_tok_ms,
                   r.stream_wall_ms, r.stream_comp_ms,
                   r.after_last_ms, r.compute_overhead_ms);

            llama_model_free(model);
        }

        // -- CPU --
        {
            // Reload with n_gpu_layers=0 to force CPU
            llama_model_params mp = llama_model_default_params();
            mp.n_gpu_layers = 0;
            llama_model * model = llama_model_load_from_file(m.path, mp);
            if (!model) { printf("  %-12s CPU: FAIL load\n", m.name); continue; }
            const llama_vocab * vocab = llama_model_get_vocab(model);

            int n_tok = -llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), NULL, 0, true, true);
            std::vector<llama_token> toks(n_tok);
            llama_tokenize(vocab, prompt_text.c_str(), prompt_text.size(), toks.data(), n_tok, true, true);

            printf("  %-12s CPU    ", m.name);
            fflush(stdout);
            auto r = bench_one(model, vocab, toks, n_tok, nullptr);
            printf("%10.2f  %10.1f  %10.1f  %10.2f  %10.2f  %+10.2f\n",
                   r.batch_ms, r.batch_tok_ms,
                   r.stream_wall_ms, r.stream_comp_ms,
                   r.after_last_ms, r.compute_overhead_ms);

            llama_model_free(model);
        }
    }

    // Summary
    printf("\n=== Summary ===\n");
    printf("Key metric: 'after-last' = how long after user stops speaking until LLM is ready.\n");
    printf("Batch approach: user waits full batch prefill time.\n");
    printf("Streaming (thresh=1): prefill done before or right after last token arrives.\n");
    printf("'overhead' = extra compute time of streaming vs batch (negligible at real speech rates).\n");

    return 0;
}
