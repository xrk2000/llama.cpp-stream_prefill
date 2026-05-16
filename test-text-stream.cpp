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

// Compare logits of last token between two contexts
static bool logits_match(llama_context * a, llama_context * b, int n_vocab) {
    float * la = llama_get_logits_ith(a, -1);
    float * lb = llama_get_logits_ith(b, -1);

    int top_a = 0, top_b = 0;
    float max_a = -1e9, max_b = -1e9;
    double sum_diff = 0, max_diff = 0;

    for (int i = 0; i < n_vocab; i++) {
        float diff = fabsf(la[i] - lb[i]);
        sum_diff += diff;
        if (diff > max_diff) max_diff = diff;

        if (la[i] > max_a) { max_a = la[i]; top_a = i; }
        if (lb[i] > max_b) { max_b = lb[i]; top_b = i; }
    }

    double avg_diff = sum_diff / n_vocab;
    const char * match = (top_a == top_b) ? "MATCH" : "DIFF";
    printf("  Top-1: %d vs %d [%s]  avg_diff=%.4f  max_diff=%.4f\n",
           top_a, top_b, match, avg_diff, max_diff);

    return (top_a == top_b) && (max_diff < 1.0);
}

int main() {
    std::setlocale(LC_NUMERIC, "C");
    printf("=== Text Streaming Prefill Test (Logit Comparison) ===\n\n");

    ggml_backend_load_all();

    printf("Loading model...\n");
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "FAIL\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_vocab = llama_vocab_n_tokens(vocab);

    struct TestCase {
        const char * name;
        const char * text;
        std::vector<const char *> partials;
    };

    std::vector<TestCase> tests = {
        {"Short",
         "今天天气真好适合出去散步",
         {"今天", "今天天气", "今天天气真好", "今天天气真好适合",
          "今天天气真好适合出去", "今天天气真好适合出去散步"}},

        {"Ambiguous boundary",
         "我想了解一下关于机器学习",
         {"我想", "我想了解", "我想了解一下",
          "我想了解一下关于", "我想了解一下关于机器学习"}},

        {"4-char tokens",
         "我们需要进一步讨论这个问题",
         {"我们", "我们需要", "我们需要进一步",
          "我们需要进一步讨论", "我们需要进一步讨论这个问题"}},
    };

    int passed = 0, failed = 0;

    for (auto & tc : tests) {
        printf("\n--- %s: \"%s\" ---\n", tc.name, tc.text);

        // Tokenize
        int n_tok = -llama_tokenize(vocab, tc.text, strlen(tc.text), NULL, 0, true, true);
        std::vector<llama_token> toks(n_tok);
        llama_tokenize(vocab, tc.text, strlen(tc.text), toks.data(), n_tok, true, true);
        printf("Total tokens: %d\n", n_tok);

        // Baseline: single batch
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_tok + n_gen + 16;
        cp.n_batch = n_tok + n_gen;
        cp.no_perf = false;

        llama_context * ctx_a = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_get_one(toks.data(), n_tok);
        llama_decode(ctx_a, b);

        // Streaming text
        llama_context * ctx_b = llama_init_from_model(model, cp);
        auto * ts = llama_prefill_text_init(ctx_b, vocab, 2);

        for (size_t pi = 0; pi < tc.partials.size(); pi++) {
            int n = llama_prefill_text_append(ts, tc.partials[pi]);
            printf("  partial[%zu] \"%s\" → +%d (committed=%d)\n",
                   pi, tc.partials[pi], n, llama_prefill_text_n_committed(ts));
        }
        int total = llama_prefill_text_finish(ts);
        printf("  finish → total=%d\n", total);

        // Compare logits
        if (logits_match(ctx_a, ctx_b, n_vocab)) {
            printf("PASS\n");
            passed++;
        } else {
            printf("FAIL\n");
            failed++;
        }

        llama_prefill_text_free(ts);
        llama_free(ctx_b);
        llama_free(ctx_a);
    }

    // Edge: char-by-char
    printf("\n--- Char-by-char ---\n");
    {
        const char * text = "今天天气真好";
        int n_tok = -llama_tokenize(vocab, text, strlen(text), NULL, 0, true, true);
        std::vector<llama_token> toks(n_tok);
        llama_tokenize(vocab, text, strlen(text), toks.data(), n_tok, true, true);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_tok + n_gen + 16;
        cp.n_batch = n_tok + n_gen;
        cp.no_perf = false;

        llama_context * ctx_a = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_get_one(toks.data(), n_tok);
        llama_decode(ctx_a, b);

        llama_context * ctx_b = llama_init_from_model(model, cp);
        auto * ts = llama_prefill_text_init(ctx_b, vocab, 2);

        std::string acc;
        for (size_t i = 0; i < strlen(text); ) {
            unsigned char c = text[i];
            int adv = (c < 0x80) ? 1 : 3;
            acc += std::string(text + i, adv);
            i += adv;
            int n = llama_prefill_text_append(ts, acc.c_str());
            if (n > 0) printf("  +%d at \"%s\"\n", n, acc.c_str());
        }
        llama_prefill_text_finish(ts);

        if (logits_match(ctx_a, ctx_b, n_vocab)) {
            printf("PASS\n"); passed++;
        } else {
            printf("FAIL\n"); failed++;
        }

        llama_prefill_text_free(ts);
        llama_free(ctx_b);
        llama_free(ctx_a);
    }

    // Edge: single update (entire text at once)
    printf("\n--- Single update ---\n");
    {
        const char * text = "人工智能近年来发展非常迅速";
        int n_tok = -llama_tokenize(vocab, text, strlen(text), NULL, 0, true, true);
        std::vector<llama_token> toks(n_tok);
        llama_tokenize(vocab, text, strlen(text), toks.data(), n_tok, true, true);

        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = n_tok + n_gen + 16;
        cp.n_batch = n_tok + n_gen;
        cp.no_perf = false;

        llama_context * ctx_a = llama_init_from_model(model, cp);
        llama_batch b = llama_batch_get_one(toks.data(), n_tok);
        llama_decode(ctx_a, b);

        llama_context * ctx_b = llama_init_from_model(model, cp);
        auto * ts = llama_prefill_text_init(ctx_b, vocab, 2);
        int n = llama_prefill_text_append(ts, text);
        printf("  single update → +%d tokens\n", n);
        llama_prefill_text_finish(ts);

        if (logits_match(ctx_a, ctx_b, n_vocab)) {
            printf("PASS\n"); passed++;
        } else {
            printf("FAIL\n"); failed++;
        }

        llama_prefill_text_free(ts);
        llama_free(ctx_b);
        llama_free(ctx_a);
    }

    printf("\n=== %d passed, %d failed ===\n", passed, failed);
    llama_model_free(model);
    return failed > 0 ? 1 : 0;
}
