"""Test: prefill with system_prompt -> chat/responses KV cache match."""
import json, requests, subprocess, time, os, signal

BASE = "http://127.0.0.1:18135"
MODEL = "/home/inwinic/model.gguf"

proc = subprocess.Popen(
    ["/home/inwinic/llama-build-gpu/bin/llama-server",
     "-m", MODEL, "-ngl", "99", "--host", "127.0.0.1", "--port", "18135",
     "--streaming-prefill", "--no-warmup", "-c", "4096"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(15)

def usage(r):
    data = r.json()
    if "error" in data: return -1, -1
    u = data["usage"]
    det = u.get("prompt_tokens_details", u.get("input_tokens_details", {}))
    return det.get("cached_tokens", 0), u.get("prompt_tokens", u.get("input_tokens", 0))

SYS = "你是一个简洁的助手，用中文回答，不超过一句话。"
TEXT = "今天天气怎么样"

try:
    # === 1. Prefill with system_prompt ===
    print(f"=== 1. Prefill (system_prompt={repr(SYS)}) ===")
    r = requests.post(f"{BASE}/prefill/stream", json={
        "text": TEXT, "system_prompt": SYS
    })
    slot = r.json()["id_slot"]
    print(f"  slot={slot}, committed={r.json()['n_committed']}")

    r = requests.post(f"{BASE}/prefill/stream", json={
        "text": TEXT, "id_slot": slot, "finish": True
    })
    total = r.json()["n_total"]
    print(f"  finish: total={total} tokens")

    # === 2. Chat completions with matching system ===
    print("\n=== 2. Chat completions (matching system) ===")
    r = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": TEXT}
        ],
        "max_tokens": 10, "cache_prompt": True
    })
    c, p = usage(r)
    print(f"  cached={c}, prompt={p}")

    # === 3. Chat completions WITHOUT system ===
    print("\n=== 3. Chat completions (no system) ===")
    r = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": [{"role": "user", "content": TEXT}],
        "max_tokens": 10, "cache_prompt": True
    })
    c2, p2 = usage(r)
    print(f"  cached={c2}, prompt={p2}")

    # === 4. Responses with instructions ===
    print("\n=== 4. Responses (instructions) ===")
    r = requests.post(f"{BASE}/v1/responses", json={
        "input": TEXT, "instructions": SYS, "max_output_tokens": 10
    })
    c3, p3 = usage(r)
    print(f"  cached={c3}, input={p3}")

    # === 5. Responses WITHOUT instructions ===
    print("\n=== 5. Responses (no instructions) ===")
    r = requests.post(f"{BASE}/v1/responses", json={
        "input": TEXT, "max_output_tokens": 10
    })
    c4, p4 = usage(r)
    print(f"  cached={c4}, input={p4}")

    print(f"\n=== Summary ===")
    print(f"1. Chat + matching system: cached={c}")
    print(f"2. Chat no system:         cached={c2}")
    print(f"3. Responses + instruct:    cached={c3}")
    print(f"4. Responses no instruct:   cached={c4}")

    ok = (c > 0 or c3 > 0)
    print(f"\n{'PASS' if ok else 'FAIL'}: system prompt prefill matches configured APIs")

finally:
    os.kill(proc.pid, signal.SIGTERM)
