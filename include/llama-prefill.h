#ifndef LLAMA_PREFILL_H
#define LLAMA_PREFILL_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

    // Opaque handle for a streaming prefill session.
    // Allows feeding tokens incrementally (e.g. from a streaming ASR system)
    // and flushes them to the model in efficient batch sizes.
    struct llama_prefill;

    // Create a prefill session bound to a context.
    // The context must have a KV cache (memory) allocated.
    // Returns NULL on failure.
    LLAMA_API struct llama_prefill * llama_prefill_init(
            struct llama_context * ctx);

    // Free the prefill session and its internal buffers.
    // Does NOT free the underlying context or its KV cache.
    LLAMA_API void llama_prefill_free(
            struct llama_prefill * prefill);

    // Feed a single token into the prefill buffer.
    // If the buffer reaches the flush threshold, the batch is automatically
    // processed via llama_decode() and the buffer is cleared.
    // Returns:
    //    0 - token buffered, no batch processed
    //    1 - batch was processed (logits available via llama_get_logits_ith)
    //   -1 - error (context overflow or decode failure)
    LLAMA_API int llama_prefill_feed(
            struct llama_prefill * prefill,
            llama_token token);

    // Feed multiple tokens at once. Tokens are buffered and flushed in
    // batches of the configured threshold size.
    // Returns:
    //    0 - all tokens buffered, no batch processed
    //    1 - at least one batch was processed
    //   -1 - error
    LLAMA_API int llama_prefill_feed_batch(
            struct llama_prefill * prefill,
            const llama_token * tokens,
            int32_t n_tokens);

    // Flush any remaining buffered tokens.
    // Call this at end-of-utterance to process the final partial batch.
    // After flush, logits for the last prompt token are available via
    // llama_get_logits_ith(ctx, -1).
    // Returns number of tokens flushed (0 if buffer was empty).
    LLAMA_API int32_t llama_prefill_flush(
            struct llama_prefill * prefill);

    // Set the flush threshold (number of buffered tokens that trigger
    // automatic flush). Default: 16. Recommended range: 8-32.
    // Changing the threshold will reallocate the internal batch buffer
    // if the new threshold exceeds the previous capacity.
    LLAMA_API void llama_prefill_set_threshold(
            struct llama_prefill * prefill,
            int32_t threshold);

    // Get the current flush threshold.
    LLAMA_API int32_t llama_prefill_get_threshold(
            const struct llama_prefill * prefill);

    // Get the number of tokens currently buffered but not yet flushed.
    LLAMA_API int32_t llama_prefill_n_buffered(
            const struct llama_prefill * prefill);

    // Get the total number of tokens processed (flushed) so far.
    LLAMA_API int32_t llama_prefill_n_processed(
            const struct llama_prefill * prefill);

    // Reset the prefill session for a new utterance:
    //   - Clears the token buffer (discards unflushed tokens)
    //   - Resets the position counter to the current KV cache end
    //   - Keeps the KV cache intact (previously processed tokens remain)
    LLAMA_API void llama_prefill_reset(
            struct llama_prefill * prefill);

    // -------------------------------------------------------------------------
    // Text-streaming prefill session.
    // Designed for streaming ASR where partial text arrives incrementally.
    //
    // Handles tokenization stability automatically:
    //   - Re-tokenizes the full text on each partial update
    //   - Keeps the last N tokens as "pending" (not yet prefilled) to avoid
    //     boundary instability from BPE tokenization
    //   - Only prefills tokens that are guaranteed stable
    //
    // Usage:
    //   session = llama_prefill_text_init(ctx, vocab);
    //   on_asr_partial(text): llama_prefill_text_append(session, text);
    //   on_speech_end():       llama_prefill_text_finish(session);
    //                           ... now sample and generate ...
    //   llama_prefill_text_free(session);

    struct llama_prefill_text;

    // Create a text-streaming prefill session.
    // pending_margin: how many trailing tokens to keep un-prefilled (default 2).
    // Use 0 to disable (all tokens prefilled immediately, may need KV rollback).
    LLAMA_API struct llama_prefill_text * llama_prefill_text_init(
            struct llama_context * ctx,
            const struct llama_vocab * vocab,
            int32_t pending_margin);

    // Free the text-streaming session.
    LLAMA_API void llama_prefill_text_free(
            struct llama_prefill_text * session);

    // Feed a new partial ASR result.
    // The text should be the COMPLETE utterance so far (not just the delta).
    // The function re-tokenizes, finds newly stable tokens, and prefills them.
    // Returns the number of new tokens prefilled (may be 0 if no new stable tokens).
    // Returns -1 on error.
    LLAMA_API int32_t llama_prefill_text_append(
            struct llama_prefill_text * session,
            const char * text);

    // Signal end of utterance.
    // Prefills all remaining pending tokens.
    // After this, logits are available for sampling.
    // Returns total number of tokens committed.
    LLAMA_API int32_t llama_prefill_text_finish(
            struct llama_prefill_text * session);

    // Get number of tokens committed to the KV cache so far.
    LLAMA_API int32_t llama_prefill_text_n_committed(
            const struct llama_prefill_text * session);

    // Set the underlying prefill batch threshold (passed through to llama_prefill).
    LLAMA_API void llama_prefill_text_set_threshold(
            struct llama_prefill_text * session,
            int32_t threshold);

    // Append pre-tokenized tokens directly to the KV cache.
    // Unlike llama_prefill_text_append, these tokens bypass tokenization and
    // the stability margin — they are assumed to be fixed/correct.
    // Use this for chat template tokens (e.g. <|im_start|>user\n) that are
    // known in advance and do not change with streaming input.
    // Returns the number of tokens appended, or -1 on error.
    LLAMA_API int32_t llama_prefill_text_append_tokens(
            struct llama_prefill_text * session,
            const llama_token * tokens,
            int32_t n_tokens);

#ifdef __cplusplus
}
#endif

#endif // LLAMA_PREFILL_H
