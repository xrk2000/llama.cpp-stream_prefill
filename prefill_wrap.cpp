// Minimal C++ wrappers for Python ctypes
#include "llama.h"
#include "llama-prefill.h"
#include <cstring>

extern "C" {

void prefill_load_all() { ggml_backend_load_all(); }

llama_model * prefill_load_model(const char * path, int ngl) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    return llama_model_load_from_file(path, mp);
}

llama_context * prefill_make_context(llama_model * m, int n_ctx, int n_batch) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = n_batch; cp.no_perf = false;
    return llama_init_from_model(m, cp);
}

const llama_vocab * prefill_get_vocab(llama_model * m) {
    return llama_model_get_vocab(m);
}

int prefill_tokenize(const llama_vocab * v, const char * text, llama_token * out, int out_max) {
    int n = -llama_tokenize(v, text, strlen(text), NULL, 0, true, true);
    if (n > out_max) n = out_max;
    return llama_tokenize(v, text, strlen(text), out, n, true, true);
}

llama_prefill_text * prefill_text_init(llama_context * ctx, const llama_vocab * v, int margin) {
    return llama_prefill_text_init(ctx, v, margin);
}

int prefill_text_append_tokens(llama_prefill_text * ts, const llama_token * toks, int n) {
    return llama_prefill_text_append_tokens(ts, toks, n);
}

int prefill_text_append(llama_prefill_text * ts, const char * text) {
    return llama_prefill_text_append(ts, text);
}

int prefill_text_finish(llama_prefill_text * ts) {
    return llama_prefill_text_finish(ts);
}

int prefill_text_n_committed(llama_prefill_text * ts) {
    return llama_prefill_text_n_committed(ts);
}

void prefill_text_free(llama_prefill_text * ts) {
    llama_prefill_text_free(ts);
}

llama_token prefill_sample(llama_sampler * smpl, llama_context * ctx) {
    return llama_sampler_sample(smpl, ctx, -1);
}

int prefill_vocab_is_eog(const llama_vocab * v, llama_token tok) {
    return llama_vocab_is_eog(v, tok);
}

int prefill_token_to_piece(const llama_vocab * v, llama_token tok, char * buf, int sz) {
    return llama_token_to_piece(v, tok, buf, sz, 0, true);
}

llama_sampler * prefill_sampler_init() {
    auto sp = llama_sampler_chain_default_params();
    sp.no_perf = false;
    auto * s = llama_sampler_chain_init(sp);
    llama_sampler_chain_add(s, llama_sampler_init_greedy());
    return s;
}

void prefill_decode(llama_context * ctx, llama_token tok) {
    llama_batch b = llama_batch_get_one(&tok, 1);
    llama_decode(ctx, b);
}

void prefill_model_free(llama_model * m) { llama_model_free(m); }
void prefill_free(llama_context * c) { llama_free(c); }
void prefill_sampler_free(llama_sampler * s) { llama_sampler_free(s); }

} // extern "C"
