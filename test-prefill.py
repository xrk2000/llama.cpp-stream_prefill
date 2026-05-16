#!/usr/bin/env python3
"""Multi-turn streaming prefill test via Python ctypes + minimal C wrapper."""

import ctypes

WRAP = ctypes.CDLL("/home/inwinic/libprefill_wrap.so")
LLAMA = ctypes.CDLL("/home/inwinic/llama-build-gpu/bin/libllama.so")

llama_token = ctypes.c_int

# ============================================
# Wrapper functions (fixed-arg, no complex structs)
# ============================================
WRAP.prefill_load_all.argtypes = []
WRAP.prefill_load_all()

WRAP.prefill_load_model.argtypes = [ctypes.c_char_p, ctypes.c_int]
WRAP.prefill_load_model.restype = ctypes.c_void_p

WRAP.prefill_make_context.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
WRAP.prefill_make_context.restype = ctypes.c_void_p

WRAP.prefill_get_vocab.argtypes = [ctypes.c_void_p]
WRAP.prefill_get_vocab.restype = ctypes.c_void_p

WRAP.prefill_tokenize.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
                                   ctypes.POINTER(llama_token), ctypes.c_int]
WRAP.prefill_tokenize.restype = ctypes.c_int

WRAP.prefill_text_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
WRAP.prefill_text_init.restype = ctypes.c_void_p

WRAP.prefill_text_append_tokens.argtypes = [ctypes.c_void_p,
                                             ctypes.POINTER(llama_token), ctypes.c_int]
WRAP.prefill_text_append_tokens.restype = ctypes.c_int

WRAP.prefill_text_append.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
WRAP.prefill_text_append.restype = ctypes.c_int

WRAP.prefill_text_finish.argtypes = [ctypes.c_void_p]
WRAP.prefill_text_finish.restype = ctypes.c_int

WRAP.prefill_text_n_committed.argtypes = [ctypes.c_void_p]
WRAP.prefill_text_n_committed.restype = ctypes.c_int

WRAP.prefill_text_free.argtypes = [ctypes.c_void_p]

WRAP.prefill_sampler_init.argtypes = []
WRAP.prefill_sampler_init.restype = ctypes.c_void_p

WRAP.prefill_sample.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
WRAP.prefill_sample.restype = llama_token

WRAP.prefill_vocab_is_eog.argtypes = [ctypes.c_void_p, llama_token]
WRAP.prefill_vocab_is_eog.restype = ctypes.c_int

WRAP.prefill_token_to_piece.argtypes = [ctypes.c_void_p, llama_token,
                                         ctypes.c_char_p, ctypes.c_int]
WRAP.prefill_token_to_piece.restype = ctypes.c_int

WRAP.prefill_decode.argtypes = [ctypes.c_void_p, llama_token]

WRAP.prefill_model_free.argtypes = [ctypes.c_void_p]
WRAP.prefill_free.argtypes = [ctypes.c_void_p]
WRAP.prefill_sampler_free.argtypes = [ctypes.c_void_p]


# ============================================
# Helpers
# ============================================
def tokenize(vocab, text):
    n = WRAP.prefill_tokenize(vocab, text.encode(), None, 0)
    n = -n
    toks = (llama_token * n)()
    WRAP.prefill_tokenize(vocab, text.encode(), toks, n)
    return list(toks)

def token_to_str(vocab, tok):
    buf = ctypes.create_string_buffer(128)
    n = WRAP.prefill_token_to_piece(vocab, tok, buf, 128)
    return buf.value[:n].decode() if n > 0 else ""

def generate(vocab, ctx, smpl, max_tokens=40):
    out = []
    for _ in range(max_tokens):
        tok = WRAP.prefill_sample(smpl, ctx)
        if WRAP.prefill_vocab_is_eog(vocab, tok):
            break
        out.append(token_to_str(vocab, tok))
        WRAP.prefill_decode(ctx, tok)
    return "".join(out)


# ============================================
# Main: multi-turn conversation
# ============================================
def main():
    print("=== Python Multi-Turn Streaming Prefill (ctypes) ===\n")

    model = WRAP.prefill_load_model(b"/home/inwinic/model.gguf", 99)
    vocab = WRAP.prefill_get_vocab(model)
    print("Model loaded\n")

    # Template tokens
    prefix = tokenize(vocab, "<|im_start|>user\n")
    suffix = tokenize(vocab, "<|im_end|>\n<|im_start|>assistant\n")
    print(f"Template: prefix={len(prefix)}, suffix={len(suffix)}\n")

    ctx = WRAP.prefill_make_context(model, 1024, 64)
    smpl = WRAP.prefill_sampler_init()

    # ============================================
    # Turn 1
    # ============================================
    print("=== Turn 1: 你好，请问你是谁 ===\n")

    ts = WRAP.prefill_text_init(ctx, vocab, 2)

    arr = (llama_token * len(prefix))(*prefix)
    WRAP.prefill_text_append_tokens(ts, arr, len(prefix))

    for text in ["你好", "你好请问", "你好，请问你是谁"]:
        n = WRAP.prefill_text_append(ts, text.encode())
        comm = WRAP.prefill_text_n_committed(ts)
        print(f"  ASR '{text}': +{n} new (total committed={comm})")

    arr_s = (llama_token * len(suffix))(*suffix)
    WRAP.prefill_text_append_tokens(ts, arr_s, len(suffix))

    total = WRAP.prefill_text_finish(ts)
    print(f"  Prefill done: {total} tokens in KV cache")
    WRAP.prefill_text_free(ts)

    resp1 = generate(vocab, ctx, smpl)
    print(f"  Assistant: \"{resp1}\"\n")

    # ============================================
    # Turn 2
    # ============================================
    print("=== Turn 2: 我刚才问了你什么问题 ===\n")

    ts2 = WRAP.prefill_text_init(ctx, vocab, 2)
    WRAP.prefill_text_append_tokens(ts2, arr, len(prefix))

    for text in ["我刚才", "我刚才问了", "我刚才问了你什么问题"]:
        n = WRAP.prefill_text_append(ts2, text.encode())
        print(f"  ASR '{text}': +{n} new (committed={WRAP.prefill_text_n_committed(ts2)})")

    WRAP.prefill_text_append_tokens(ts2, arr_s, len(suffix))
    total = WRAP.prefill_text_finish(ts2)
    print(f"  Prefill done: {total} tokens")
    WRAP.prefill_text_free(ts2)

    resp2 = generate(vocab, ctx, smpl)
    print(f"  Assistant: \"{resp2}\"\n")

    # ============================================
    # Turn 3
    # ============================================
    print("=== Turn 3: 那明天呢 ===\n")

    ts3 = WRAP.prefill_text_init(ctx, vocab, 2)
    WRAP.prefill_text_append_tokens(ts3, arr, len(prefix))
    for text in ["那", "那明天", "那明天呢"]:
        WRAP.prefill_text_append(ts3, text.encode())
    WRAP.prefill_text_append_tokens(ts3, arr_s, len(suffix))
    WRAP.prefill_text_finish(ts3)
    WRAP.prefill_text_free(ts3)

    resp3 = generate(vocab, ctx, smpl)
    print(f"  Assistant: \"{resp3}\"\n")

    # ============================================
    # Verify
    # ============================================
    print("=== Verification ===")
    t2_ok = any(w in resp2 for w in ["谁", "问", "身份", "什么"])
    t3_ok = resp3 and "ación" not in resp3
    print(f"Turn 2: {'PASS' if t2_ok else 'FAIL'} (context-aware response)")
    print(f"Turn 3: {'PASS' if t3_ok else 'FAIL'} (coherent response)")

    WRAP.prefill_sampler_free(smpl)
    WRAP.prefill_free(ctx)
    WRAP.prefill_model_free(model)
    print("\nDone.")


if __name__ == "__main__":
    main()
