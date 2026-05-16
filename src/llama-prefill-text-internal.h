#pragma once

#include "llama.h"
#include "llama-prefill.h"

#include <string>
#include <vector>

struct llama_prefill_text {
    struct llama_context *  ctx;
    const struct llama_vocab * vocab;

    // Underlying token-buffer prefill session
    struct llama_prefill *   prefill;

    // Tokens that have been committed to the KV cache (stable prefix)
    std::vector<llama_token> committed;

    // Last full text received
    std::string              last_text;

    // Text-only committed count (excludes template tokens).
    // Used by append_tokens to flush pending margin tokens before templates.
    int32_t                  n_committed_text = 0;

    // Number of trailing tokens to keep un-prefilled (safety margin, default 2)
    int32_t                  pending_margin;
};
