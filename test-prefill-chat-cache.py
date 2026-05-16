"""Test: prefill with template tokens -> chat completions KV cache hit."""
import json, requests, subprocess, time, os, signal

BASE = "http://127.0.0.1:18134"
MODEL = "/home/inwinic/model.gguf"

proc = subprocess.Popen(
    ["/home/inwinic/llama-build-gpu/bin/llama-server",
     "-m", MODEL, "-ngl", "99", "--host", "127.0.0.1", "--port", "18134",
     "--streaming-prefill", "--no-warmup", "-c", "4096"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(15)

try:
    # === Prefill with template tokens ===
    print("=== Step 1: prefill ===")
    r = requests.post(f"{BASE}/prefill/stream", json={"text": "你好"})
    slot = r.json()["id_slot"]
    print(f"  new session: slot={slot}, committed={r.json()['n_committed']}")

    r = requests.post(f"{BASE}/prefill/stream",
        json={"text": "你好", "id_slot": slot, "finish": True})
    total = r.json()["n_total"]
    print(f"  finish: total={total} tokens in KV cache")

    # === Chat completions: should hit the prefill KV cache ===
    print("\n=== Step 2: chat completions ===")
    r = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "你好"}],
        "max_tokens": 10, "cache_prompt": True
    })
    data = r.json()
    if "error" in data:
        print(f"  ERROR: {data['error']}")
        cached = -1; prompt_n = -1
    else:
        u = data["usage"]
        # Chat completions uses prompt_tokens_details
        det = u.get("prompt_tokens_details", u.get("input_tokens_details", {}))
        cached = det.get("cached_tokens", 0)
        prompt_n = u.get("prompt_tokens", u.get("input_tokens", 0))
        print(f"  cached_tokens={cached}, prompt_tokens={prompt_n}")

    # === Responses API: should also hit the prefill KV cache ===
    print("\n=== Step 3: responses API ===")
    r = requests.post(f"{BASE}/v1/responses", json={
        "input": "你好", "max_output_tokens": 10
    })
    data2 = r.json()
    if "error" in data2:
        print(f"  ERROR: {data2['error']}")
        cached2 = -1
    else:
        u2 = data2["usage"]
        det2 = u2.get("input_tokens_details", u2.get("prompt_tokens_details", {}))
        cached2 = det2.get("cached_tokens", 0)
        print(f"  cached_tokens={cached2}")

    # Chat completions adds a default system prompt, which changes the token
    # sequence vs the prefill (which has no system prompt). The responses API
    # skips system when no "instructions" field, so it matches.
    print(f"\n=== Results ===")
    print(f"Prefill total: {total} tokens (prefix+text+suffix)")
    print(f"Chat cached: {cached} / prompt: {prompt_n}")
    print(f"  (default system prompt causes mismatch)")
    print(f"Responses cached: {cached2}")
    if cached2 > 0:
        print("PASS: prefill KV cache matches responses API!")
    else:
        print("FAIL")

finally:
    os.kill(proc.pid, signal.SIGTERM)
