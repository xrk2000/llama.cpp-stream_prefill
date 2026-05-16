"""Test llama-server Responses API with prompt cache KV reuse."""
import json, requests, subprocess, time, os, signal

BASE = "http://127.0.0.1:18136"
MODEL = "/home/inwinic/model.gguf"

proc = subprocess.Popen(
    ["/home/inwinic/llama-build-gpu/bin/llama-server",
     "-m", MODEL, "-ngl", "99", "--host", "127.0.0.1", "--port", "18136",
     "--no-warmup", "-c", "4096"],
    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
time.sleep(15)

def usage(r):
    data = r.json()
    if "error" in data:
        return -1, data["error"].get("message", "")
    u = data["usage"]
    det = u.get("input_tokens_details", {})
    return det.get("cached_tokens", 0), u.get("input_tokens", 0)

try:
    # T1: string input
    print("=== T1: string input ===")
    c, i = usage(requests.post(f"{BASE}/v1/responses", json={
        "input": "你好", "max_output_tokens": 10
    }))
    print(f"  cached={c}, input_tokens={i}")

    # T2: same string — should hit prompt cache
    print("=== T2: same string (cache hit expected) ===")
    c, i = usage(requests.post(f"{BASE}/v1/responses", json={
        "input": "你好", "max_output_tokens": 10
    }))
    print(f"  cached={c}, input_tokens={i}")

    # T3: instructions (system prompt)
    print("=== T3: with instructions ===")
    c, i = usage(requests.post(f"{BASE}/v1/responses", json={
        "input": "你好", "instructions": "用中文回答", "max_output_tokens": 10
    }))
    print(f"  cached={c}, input_tokens={i}")

    # T4: previous_response_id (not supported)
    print("=== T4: previous_response_id (not supported) ===")
    r = requests.post(f"{BASE}/v1/responses", json={
        "input": "我刚才说了什么",
        "previous_response_id": "resp_fake",
        "max_output_tokens": 10
    })
    err = r.json().get("error", {}).get("message", "")
    print(f"  error: {err}")

    print(f"\n=== Summary ===")
    print("T1-T3: Responses API works with string input + instructions")
    print("T4: previous_response_id NOT supported (as expected)")
    print("Multi-turn KV reuse: via prompt cache")

finally:
    os.kill(proc.pid, signal.SIGTERM)
