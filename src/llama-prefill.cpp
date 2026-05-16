#include "llama-prefill-internal.h"
#include "llama-prefill-text-internal.h"
#include "llama-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstring>

//
// helpers
//

static void llama_prefill_init_pos(struct llama_prefill * prefill) {
    if (prefill->pos_initialized) {
        return;
    }

    llama_memory_t mem = llama_get_memory(prefill->ctx);

    if (!mem) {
        prefill->pos = 0;
    } else {
        const llama_pos max_pos = llama_memory_seq_pos_max(mem, 0);
        prefill->pos = (max_pos < 0) ? 0 : max_pos + 1;
    }

    prefill->pos_initialized = true;
}

// Build and flush the current token buffer via llama_decode().
static int llama_prefill_do_flush(struct llama_prefill * prefill) {
    if (prefill->token_buf.empty()) {
        return 0;
    }

    const int32_t n_tokens = (int32_t)prefill->token_buf.size();

    prefill->batch.n_tokens = n_tokens;

    std::memcpy(prefill->batch.token, prefill->token_buf.data(),
                n_tokens * sizeof(llama_token));

    for (int32_t i = 0; i < n_tokens; i++) {
        prefill->batch.pos[i]        = prefill->pos + i;
        prefill->batch.n_seq_id[i]   = 1;
        prefill->batch.seq_id[i][0]  = 0;
        prefill->batch.logits[i]     = (i == n_tokens - 1) ? 1 : 0;
    }

    prefill->pos          += n_tokens;
    prefill->n_processed  += n_tokens;

    const int ret = llama_decode(prefill->ctx, prefill->batch);

    if (ret < 0) {
        LLAMA_LOG_WARN("%s: llama_decode failed with error %d\n", __func__, ret);
        prefill->pos          -= n_tokens;
        prefill->n_processed  -= n_tokens;
        return -1;
    }

    prefill->n_flushes++;
    prefill->last_flush_size = n_tokens;

    prefill->token_buf.clear();

    return 0;
}

//
// public API
//

extern "C" {

#include "llama-prefill.h"

struct llama_prefill * llama_prefill_init(struct llama_context * ctx) {
    if (!ctx) {
        LLAMA_LOG_WARN("%s: null context\n", __func__);
        return nullptr;
    }

    auto * prefill = new llama_prefill();

    prefill->ctx               = ctx;
    prefill->pos               = 0;
    prefill->pos_initialized   = false;
    prefill->threshold         = 16;
    prefill->n_processed       = 0;
    prefill->n_flushes         = 0;
    prefill->last_flush_size   = 0;
    prefill->batch_initialized = false;

    prefill->batch = llama_batch_init(prefill->threshold, 0, 1);
    prefill->batch_initialized = true;

    return prefill;
}

void llama_prefill_free(struct llama_prefill * prefill) {
    if (!prefill) {
        return;
    }

    if (prefill->batch_initialized) {
        llama_batch_free(prefill->batch);
    }

    delete prefill;
}

int llama_prefill_feed(struct llama_prefill * prefill, llama_token token) {
    if (!prefill) {
        return -1;
    }

    llama_prefill_init_pos(prefill);

    prefill->token_buf.push_back(token);

    if ((int32_t)prefill->token_buf.size() >= prefill->threshold) {
        const int ret = llama_prefill_do_flush(prefill);
        if (ret < 0) {
            return -1;
        }
        return 1;
    }

    return 0;
}

int llama_prefill_feed_batch(
        struct llama_prefill * prefill,
        const llama_token * tokens,
        int32_t n_tokens) {
    if (!prefill || !tokens || n_tokens <= 0) {
        return -1;
    }

    llama_prefill_init_pos(prefill);

    int any_flushed = 0;

    for (int32_t i = 0; i < n_tokens; i++) {
        prefill->token_buf.push_back(tokens[i]);

        if ((int32_t)prefill->token_buf.size() >= prefill->threshold) {
            const int ret = llama_prefill_do_flush(prefill);
            if (ret < 0) {
                return -1;
            }
            any_flushed = 1;
        }
    }

    return any_flushed;
}

int32_t llama_prefill_flush(struct llama_prefill * prefill) {
    if (!prefill) {
        return -1;
    }

    if (prefill->token_buf.empty()) {
        return 0;
    }

    const int32_t n_buf = (int32_t)prefill->token_buf.size();

    const int ret = llama_prefill_do_flush(prefill);
    if (ret < 0) {
        return -1;
    }

    return n_buf;
}

void llama_prefill_set_threshold(struct llama_prefill * prefill, int32_t threshold) {
    if (!prefill || threshold < 1) {
        return;
    }

    const int32_t old_capacity = prefill->batch_initialized
        ? prefill->batch.n_tokens : 0;

    prefill->threshold = threshold;

    if (prefill->batch_initialized && threshold > old_capacity) {
        llama_batch_free(prefill->batch);
        prefill->batch = llama_batch_init(threshold, 0, 1);
    }
}

int32_t llama_prefill_get_threshold(const struct llama_prefill * prefill) {
    return prefill ? prefill->threshold : -1;
}

int32_t llama_prefill_n_buffered(const struct llama_prefill * prefill) {
    return prefill ? (int32_t)prefill->token_buf.size() : -1;
}

int32_t llama_prefill_n_processed(const struct llama_prefill * prefill) {
    return prefill ? prefill->n_processed : -1;
}

void llama_prefill_reset(struct llama_prefill * prefill) {
    if (!prefill) {
        return;
    }

    prefill->token_buf.clear();
    prefill->pos_initialized = false;
    prefill->n_processed     = 0;
    prefill->n_flushes       = 0;
}

//
// text streaming prefill
//

struct llama_prefill_text * llama_prefill_text_init(
        struct llama_context * ctx,
        const struct llama_vocab * vocab,
        int32_t pending_margin) {
    if (!ctx || !vocab) {
        LLAMA_LOG_WARN("%s: null ctx or vocab\n", __func__);
        return nullptr;
    }

    auto * s = new llama_prefill_text();
    s->ctx    = ctx;
    s->vocab  = vocab;
    s->pending_margin = (pending_margin >= 0) ? pending_margin : 2;
    s->prefill = llama_prefill_init(ctx);

    if (!s->prefill) {
        LLAMA_LOG_WARN("%s: failed to create prefill session\n", __func__);
        delete s;
        return nullptr;
    }

    return s;
}

void llama_prefill_text_free(struct llama_prefill_text * session) {
    if (!session) return;
    llama_prefill_free(session->prefill);
    delete session;
}

int32_t llama_prefill_text_append(
        struct llama_prefill_text * session,
        const char * text) {
    if (!session || !text || !text[0]) return -1;

    const size_t text_len = std::strlen(text);

    // If same or shorter text, nothing new to process
    if (text_len <= session->last_text.size()) {
        return 0;
    }

    session->last_text = text;

    // Tokenize full text from the beginning
    int n_tokens = -llama_tokenize(
        session->vocab, text, text_len, NULL, 0, true, true);
    if (n_tokens <= 0) return 0;

    std::vector<llama_token> tokens(n_tokens);
    int actual = llama_tokenize(
        session->vocab, text, text_len, tokens.data(), n_tokens, true, true);
    if (actual < 0) return -1;

    // Use n_committed_text as the text-only offset.
    // committed may also contain template tokens (from append_tokens),
    // so committed.size() cannot be used as a text-token index.
    int text_committed = session->n_committed_text;

    // Verify stability: the first text_committed tokens should match
    if (text_committed > n_tokens) {
        LLAMA_LOG_WARN("%s: text truncated (had %d tokens, now %d)\n",
                       __func__, text_committed, n_tokens);
        // Rollback not supported here; reset prefill state
        llama_prefill_reset(session->prefill);
        session->committed.clear();
        session->n_committed_text = 0;
        text_committed = 0;
    }

    // Determine stable tokens: all but the last pending_margin
    int stable_count = n_tokens - session->pending_margin;
    if (stable_count < 0) stable_count = 0;

    // New text tokens to feed
    int new_tokens = stable_count - text_committed;
    if (new_tokens > 0) {
        int ret = llama_prefill_feed_batch(
            session->prefill,
            tokens.data() + text_committed,
            new_tokens);
        if (ret < 0) {
            LLAMA_LOG_WARN("%s: prefill feed_batch failed\n", __func__);
            return -1;
        }

        // Update committed state
        // Use n_committed_text as offset into the text-only token array,
    // NOT committed.size() which includes template tokens
    int text_offset = session->n_committed_text;

    session->committed.insert(
            session->committed.end(),
            tokens.begin() + text_offset,
            tokens.begin() + stable_count);

        // Track text-only committed count (excludes template tokens)
        session->n_committed_text = stable_count;
    }

    return new_tokens;
}

int32_t llama_prefill_text_finish(struct llama_prefill_text * session) {
    if (!session) return -1;

    // Flush any remaining buffered tokens from prefill
    llama_prefill_flush(session->prefill);

    // Tokenize final text and feed any text tokens not yet committed.
    // n_committed_text tracks text-only tokens already in KV cache
    // (which may include tokens flushed by a prior append_tokens call).
    const size_t text_len = session->last_text.size();
    if (text_len > 0) {
        int n_tokens = -llama_tokenize(
            session->vocab, session->last_text.c_str(), text_len, NULL, 0, true, true);
        if (n_tokens > 0) {
            std::vector<llama_token> tokens(n_tokens);
            llama_tokenize(
                session->vocab, session->last_text.c_str(), text_len,
                tokens.data(), n_tokens, true, true);

            // Feed only text tokens not yet committed
            int remaining = n_tokens - session->n_committed_text;
            if (remaining > 0) {
                int ret = llama_prefill_feed_batch(
                    session->prefill,
                    tokens.data() + session->n_committed_text, remaining);
                if (ret < 0) {
                    LLAMA_LOG_WARN("%s: prefill feed_batch failed at finish\n", __func__);
                    return -1;
                }
                llama_prefill_flush(session->prefill);
            }

            session->n_committed_text = n_tokens;
        }
    }

    return (int32_t)session->committed.size();
}

int32_t llama_prefill_text_n_committed(
        const struct llama_prefill_text * session) {
    return session ? (int32_t)session->committed.size() : -1;
}

void llama_prefill_text_set_threshold(
        struct llama_prefill_text * session,
        int32_t threshold) {
    if (!session) return;
    llama_prefill_set_threshold(session->prefill, threshold);
}

int32_t llama_prefill_text_append_tokens(
        struct llama_prefill_text * session,
        const llama_token * tokens,
        int32_t n_tokens) {
    if (!session || !tokens || n_tokens <= 0) return -1;

    // Flush any pending (margin) text tokens from the last append.
    // Without this, suffix tokens like <|im_end|> would be interleaved
    // between stable text tokens and their trailing margin tokens,
    // breaking the token order in the KV cache.
    if (!session->last_text.empty()) {
        // Re-tokenize to get the full text token list
        int nt = -llama_tokenize(session->vocab,
            session->last_text.c_str(), session->last_text.size(),
            NULL, 0, true, true);
        if (nt > 0) {
            std::vector<llama_token> text_toks(nt);
            llama_tokenize(session->vocab,
                session->last_text.c_str(), session->last_text.size(),
                text_toks.data(), nt, true, true);

            // Feed and commit any tokens not yet committed as text
            if (session->n_committed_text < nt) {
                int pending_start = session->n_committed_text;
                int pending_count = nt - pending_start;

                int ret = llama_prefill_feed_batch(
                    session->prefill,
                    text_toks.data() + pending_start, pending_count);
                if (ret < 0) return -1;

                session->committed.insert(
                    session->committed.end(),
                    text_toks.begin() + pending_start,
                    text_toks.end());

                session->n_committed_text = nt;
            }
        }
    }

    // Feed template tokens directly — no tokenization or stability check
    int ret = llama_prefill_feed_batch(session->prefill, tokens, n_tokens);
    if (ret < 0) return -1;

    session->committed.insert(
        session->committed.end(), tokens, tokens + n_tokens);

    return n_tokens;
}

} // extern "C"
