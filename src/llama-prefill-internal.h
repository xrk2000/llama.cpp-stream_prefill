#pragma once

#include "llama.h"

#include <vector>

// Internal struct definition for llama_prefill.
// Users interact via the opaque C API in llama-prefill.h.

struct llama_prefill {
    struct llama_context * ctx;

    // Incoming token buffer (tokens that haven't been flushed yet)
    std::vector<llama_token> token_buf;

    // Next position to write tokens at
    llama_pos pos;

    // Whether pos has been initialized from KV cache state
    bool pos_initialized;

    // Number of tokens that trigger an automatic flush
    int32_t threshold;

    // Total tokens processed via llama_decode so far
    int32_t n_processed;

    // Number of llama_decode calls made
    int32_t n_flushes;

    // Reusable batch object (allocated once, reused across flushes)
    struct llama_batch batch;
    bool batch_initialized;

    // Size of the most recent flush (for debugging)
    int32_t last_flush_size;
};
