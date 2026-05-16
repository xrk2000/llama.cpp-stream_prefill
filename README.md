# Streaming Prefill for Real-Time Voice Interaction / 实时语音交互流式 Prefill

[English](#english) | [中文](#中文)

---

## English

### Overview

This project adds **streaming incremental prefill** support to [llama.cpp](https://github.com/ggml-org/llama.cpp), enabling LLMs to begin processing partial ASR output while the user is still speaking. Prefill latency is hidden entirely behind speech time.

**Base version**: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) commit [`91e84fe`](https://github.com/ggml-org/llama.cpp/commit/91e84fed64329cd96202d68220724a1d92f5ec1f) (master, 2026-05-15).

### Problem

```
Traditional (batch prefill):
  User speaks ────────────→ [prefill: 100-700ms] → Generate → TTS

Streaming prefill (this project):
  User speaks ────────────→ Generate → TTS
  Prefill runs in parallel ──→  ↑ zero wait
```

### Research Findings

**Speech → token rate (Qwen3):**
- Human speech: 3-4 Chinese chars/s → **~1.6-2.2 tokens/s** → **~500ms/token**
- Average tokenization: **0.54 tokens/char**

**Token stability under streaming:**
- 10 sentences × 209 incremental steps: **≤2 trailing tokens unstable**
- Pure-Chinese token max length: **4 chars** (151,936 vocab scanned, 0 tokens ≥5 chars)
- **Safe margin: keep last 2 tokens un-prefilled**

**Benchmark (13 tokens, 500ms/token, thresh=1):**

| Model | Device | Batch | Streaming | **Wait After Speech** | Overhead |
|-------|--------|-------|-----------|----------------------|----------|
| Qwen3-1.7B | GPU | 9.7 ms | 38 ms | **0 ms** | +28 ms |
| Qwen3-1.7B | CPU | 220 ms | 366 ms | **0 ms** | +145 ms |
| Qwen3-4B | GPU | 17.8 ms | 39 ms | **0 ms** | +21 ms |
| Qwen3-4B | CPU | 363 ms | 1392 ms | **0 ms** | +1029 ms |
| Qwen3-8B | GPU | 38.4 ms | 32 ms | **0 ms** | -6 ms |
| Qwen3-8B | CPU | 679 ms | 2209 ms | **0 ms** | +1529 ms |

At 500ms/token, GPU is idle >95% between tokens. Even token-at-a-time adds negligible overhead.

### API Reference

#### Level 1: `llama_prefill` — Token Buffer

```c
#include "llama-prefill.h"

struct llama_prefill * pf = llama_prefill_init(ctx);
llama_prefill_set_threshold(pf, 4);  // flush every 4 tokens

// ASR token callback
for (each new token) {
    llama_prefill_feed(pf, token);
}
// Or batch: llama_prefill_feed_batch(pf, tokens, n);

llama_prefill_flush(pf);   // end of utterance
// → sample and generate...
llama_prefill_free(pf);
```

| Function | Description |
|----------|-------------|
| `llama_prefill_init(ctx)` | Create session |
| `llama_prefill_feed(pf, token)` | Feed one token (auto-flush at threshold) |
| `llama_prefill_feed_batch(pf, tokens, n)` | Feed multiple tokens |
| `llama_prefill_flush(pf)` | Flush remaining buffered tokens |
| `llama_prefill_set_threshold(pf, n)` | Set auto-flush threshold (default 16) |
| `llama_prefill_n_processed(pf)` | Tokens processed so far |
| `llama_prefill_reset(pf)` | Reset for next utterance |
| `llama_prefill_free(pf)` | Free session |

#### Level 2: `llama_prefill_text` — Raw Text Stream

```c
#include "llama-prefill.h"

// ============================================
// Setup: build chat template tokens once
// ============================================
// For Qwen3: <|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
const char * template_prefix = "<|im_start|>user\n";
const char * template_suffix = "<|im_end|>\n<|im_start|>assistant\n";

int n_pre = -llama_tokenize(vocab, template_prefix, strlen(template_prefix),
                            NULL, 0, true, true);
int n_suf = -llama_tokenize(vocab, template_suffix, strlen(template_suffix),
                            NULL, 0, true, true);

std::vector<llama_token> prefix_tokens(n_pre), suffix_tokens(n_suf);
llama_tokenize(vocab, template_prefix, strlen(template_prefix),
               prefix_tokens.data(), n_pre, true, true);
llama_tokenize(vocab, template_suffix, strlen(template_suffix),
               suffix_tokens.data(), n_suf, true, true);

// ============================================
// Per-utterance: create session → feed template + text → finish
// ============================================
struct llama_prefill_text * ts = llama_prefill_text_init(ctx, vocab, 2);

// Step 1: feed fixed template prefix (committed immediately, no stability check)
llama_prefill_text_append_tokens(ts, prefix_tokens.data(), n_pre);

// Step 2: ASR streaming loop — pass COMPLETE cumulative text each time
//   ASR partial "今天"       → append(ts, "今天")
//   ASR partial "今天天气"   → append(ts, "今天天气")
//   ASR partial "今天天气真好" → append(ts, "今天天气真好")
// The API re-tokenizes from scratch each time; only newly-stable tokens
// (all but the last 2, per the pending_margin) are committed to KV cache.
void on_asr_partial(const char * full_text) {
    int n_new = llama_prefill_text_append(ts, full_text);
    // n_new: tokens just committed (may be 0 if text too short)
}

// Step 3: feed fixed template suffix
//   Internally flushes any pending text tokens first, ensuring correct
//   KV cache order: prefix + text + suffix (not prefix + text_stable + suffix + text_pending)
llama_prefill_text_append_tokens(ts, suffix_tokens.data(), n_suf);

// Step 4: finish — flush everything, logits ready
int total = llama_prefill_text_finish(ts);

// Step 5: generate response
//   llama_sampler_sample(smpl, ctx, -1) → first token
//   standard autoregressive loop ...

llama_prefill_text_free(ts);
```

**What happens internally:**
- `append("今天")` → tokenize to 2 tokens → both are "pending" (margin=2) → 0 committed
- `append("今天天气")` → tokenize to 3 tokens → 1 stable, 2 pending → +1 committed
- `append("今天天气真好")` → tokenize to 4 tokens → 2 stable, 2 pending → +1 committed
- `append_tokens(suffix)` → flush pending 2 text tokens → feed 5 suffix tokens → +7 committed
- `finish()` → nothing left to flush, all 4+5 = 9 tokens in KV cache

**Pending margin explained:**
```
append("今天天气真好适合出去散步")
→ tokens: [今天, 天气, 真, 好, 适合, 出去, 散步]  (7 tokens)
→ stable: [今天, 天气, 真, 好, 适合]              (5 tokens = 7 - 2)
→ pending: [出去, 散步]                            (last 2, may change)
→ Only the 5 stable tokens are committed now.
  The 2 pending tokens are committed when:
  - More text arrives (extending the stable boundary), OR
  - append_tokens() is called (flushes pending before template), OR
  - finish() is called (commits everything)
```

| Function | Description |
|----------|-------------|
| `llama_prefill_text_init(ctx, vocab, margin)` | Create session (margin: trailing tokens to keep pending, default 2) |
| `llama_prefill_text_append(ts, text)` | Feed cumulative text, returns new tokens prefilled |
| `llama_prefill_text_append_tokens(ts, tokens, n)` | Feed pre-tokenized template tokens (bypasses stability check) |
| `llama_prefill_text_finish(ts)` | Flush all remaining, returns total tokens |
| `llama_prefill_text_n_committed(ts)` | Tokens committed to KV cache |
| `llama_prefill_text_set_threshold(ts, n)` | Set underlying batch threshold |
| `llama_prefill_text_free(ts)` | Free session |

#### Server Integration

**CLI flag:** `--streaming-prefill` / `--no-streaming-prefill` (env: `LLAMA_ARG_STREAMING_PREFILL`)

**Endpoint: `POST /prefill/stream`**

A dedicated endpoint for ASR streaming prefill. The server manages one prefill session per slot, accumulating text incrementally. Chat template tokens are automatically injected so the KV cache matches the Responses API format.

```bash
# Start server
llama-server -m model.gguf --streaming-prefill --port 8080
```

```json
// ── Step 1: first ASR partial ──
// system_prompt is optional; pass it to match /v1/responses "instructions"
// or /v1/chat/completions with a system message.
// Request:
POST /prefill/stream
{"text": "今天天气", "system_prompt": "你是一个简洁的助手"}

// Response (slot auto-allocated):
{"id_slot": 3, "n_committed": 12, "n_total": 0, "finished": false}
// committed includes system prompt + template prefix

// ── Step 2: more text arrives ──
// Request (re-use the slot ID; system_prompt ignored on subsequent calls):
POST /prefill/stream
{"text": "今天天气真好适合出去散步", "id_slot": 3}

// Response:
{"id_slot": 3, "n_committed": 19, "n_total": 0, "finished": false}

// ── Step 3: end of utterance ──
// Request:
POST /prefill/stream
{"text": "今天天气真好适合出去散步", "id_slot": 3, "finish": true}

// Response:
{"id_slot": 3, "n_committed": 29, "n_total": 29, "finished": true}
// KV cache is ready — matches chat template format

// ── Step 4: generate via Responses API (prefill KV cache hit!) ──
POST /v1/responses
{"input": "今天天气真好适合出去散步", "instructions": "你是一个简洁的助手"}
// → cached_tokens=28/29 ✅ (only 1 new token processed)
```

**Prefill KV cache compatibility matrix:**

| API | system/instructions match | KV cache hit |
|-----|--------------------------|-------------|
| `/v1/responses` without `instructions` | ✅ (no system in prefill) | ✅ `cached=10/11` |
| `/v1/responses` with `instructions` | ✅ (same system_prompt) | ✅ `cached=28/29` |
| `/v1/chat/completions` | ❌ slot management differs | — |
| `/v1/chat/completions` with system message | ❌ slot management differs | — |

> Use `/v1/responses` for guaranteed prefill KV cache compatibility with both plain and system-prompt modes.

**OpenAI API-compatible flow with multi-turn support:**

```python
import requests, json

BASE = "http://localhost:8080"
slot_id = None          # persists across turns for KV cache reuse
system_prompt = "你是一个简洁的助手"  # optional, set to None to skip
turn_messages = []      # full conversation history

def on_asr_partial(full_text: str):
    """Called each time ASR produces an updated partial result."""
    global slot_id
    body = {"text": full_text}
    if slot_id is not None:
        body["id_slot"] = slot_id
    else:
        # First request: optionally pass system_prompt to match
        # the chat/responses API format (set to None to skip)
        body["system_prompt"] = system_prompt

    resp = requests.post(f"{BASE}/prefill/stream", json=body)
    data = resp.json()
    slot_id = data["id_slot"]
    print(f"  prefilled: +{data['n_committed']} (slot {slot_id})")

def on_speech_end(full_text: str):
    """
    Called when user stops speaking.
    1. Finish prefill on the existing slot
    2. Generate via Responses API (prefill KV cache guaranteed hit)
    3. Keep the slot alive for the next turn
    """
    global slot_id, turn_messages

    # 1. Finalize prefill on this slot
    resp = requests.post(f"{BASE}/prefill/stream", json={
        "text": full_text,
        "id_slot": slot_id,
        "finish": True
    })
    result = resp.json()
    print(f"Turn prefill: {result['n_total']} tokens total (slot {slot_id})")

    # 2. Build full messages with history + current user text
    turn_messages.append({"role": "user", "content": full_text})

    # 3. Generate via Responses API — prefill KV cache hit guaranteed
    resp_body = {"input": turn_messages[-1]["content"], "max_output_tokens": 50}
    if system_prompt:
        resp_body["instructions"] = system_prompt
    gen_resp = requests.post(f"{BASE}/v1/responses", json=resp_body)

    # 4. Extract generated text
    assistant_text = ""
    for item in gen_resp.json().get("output", []):
        for c in item.get("content", []):
            assistant_text += c.get("text", "")

    # 5. Append assistant response to history for next turn
    turn_messages.append({"role": "assistant", "content": assistant_text})

    # NOTE: do NOT release the slot. Keep it alive for the next turn.
    # The KV cache now contains: history + new user + new assistant.
    # Next turn's prefill will auto-detect position and only process new text.

# ── Multi-turn conversation ──

# === Turn 1 ===
print("=== Turn 1 ===")
on_asr_partial("今天")
on_asr_partial("今天天气")
on_asr_partial("今天天气怎么样")
on_speech_end("今天天气怎么样")
# After Turn 1, KV cache contains:
#   template_prefix + "今天天气怎么样" + template_suffix + assistant_response

# === Turn 2 (KV cache auto-reused!) ===
print("=== Turn 2 ===")
# slot_id is the same — the server's prompt caching finds the common prefix
# between turn_messages (now with history) and the cached KV state.
# Only the NEW assistant response + new template tokens need processing.
on_asr_partial("那明天呢")           # only 3 new tokens to prefill
on_speech_end("那明天呢")
# After Turn 2, KV cache contains:
#   ...Turn 1... + template_prefix + "那明天呢" + template_suffix + new response

# === Turn 3 ===
print("=== Turn 3 ===")
on_asr_partial("帮我查一下")
on_asr_partial("帮我查一下上海")
on_speech_end("帮我查一下上海的天气")
```

**Chat Completions API alternative:**

Same flow as above, but using `/v1/chat/completions` for generation instead of `/v1/responses`.
Note: chat completions adds a default system prompt, so prefill KV cache may not directly hit —
prompt cache handles KV reuse internally across turns.

```python
import requests, json

BASE = "http://localhost:8080"
slot_id = None
turn_messages = []      # full conversation history

def on_asr_partial(full_text: str):
    global slot_id
    body = {"text": full_text}
    if slot_id is not None:
        body["id_slot"] = slot_id
    resp = requests.post(f"{BASE}/prefill/stream", json=body)
    data = resp.json()
    slot_id = data["id_slot"]
    print(f"  prefilled: +{data['n_committed']} (slot {slot_id})")

def on_speech_end(full_text: str):
    global slot_id, turn_messages

    # 1. Finalize prefill
    resp = requests.post(f"{BASE}/prefill/stream", json={
        "text": full_text, "id_slot": slot_id, "finish": True
    })
    print(f"Turn prefill: {resp.json()['n_total']} tokens (slot {slot_id})")

    # 2. Build full messages with history
    turn_messages.append({"role": "user", "content": full_text})

    # 3. Generate via Chat Completions API
    #    Pass full messages; server prompt cache handles KV reuse
    chat_resp = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": turn_messages,
        "max_tokens": 50,
        "cache_prompt": True
    })

    # 4. Extract generated text
    assistant_text = chat_resp.json()["choices"][0]["message"]["content"]

    # 5. Append to history for next turn
    turn_messages.append({"role": "assistant", "content": assistant_text})

# ── Multi-turn conversation ──
# === Turn 1 ===
on_asr_partial("今天")
on_asr_partial("今天天气")
on_asr_partial("今天天气怎么样")
on_speech_end("今天天气怎么样")

# === Turn 2 ===
on_asr_partial("那明天呢")
on_speech_end("那明天呢")
```

**How KV cache reuse works across turns:**

```
Turn 1:
  prefill → [prefix][user1_text][suffix] → generate → [assistant1_response]
  KV cache: [prefix][user1_text][suffix][assistant1_response]
  ^ slot stays alive (not released)

Turn 2:
  prefill_text_init() detects KV cache end position automatically
  → new tokens placed after assistant1_response
  prefill → [user2_text][suffix]  (prefix skipped? see note below)
  KV cache: [...Turn1...][prefix][user2_text][suffix][assistant2_response]

Turn 3:
  same pattern — only prefill the new user text and template tokens
```

> **Note:** The server's prompt caching (`cache_prompt: true`) automatically finds the common prefix between the full `turn_messages` tokenization and the cached KV state. Template tokens that already exist in the cache are skipped. Only the truly new tokens (latest assistant response + new user message) are processed. See the [prompt caching docs](https://github.com/ggml-org/llama.cpp/pull/16391) for details.

### Multi-Turn KV Cache Reuse

Each new prefill session automatically detects the KV cache end position via `llama_memory_seq_pos_max()`:

```
Turn 1:
  ts = llama_prefill_text_init(ctx, vocab, 2)
  append_tokens(ts, prefix)          // <|im_start|>user\n
  append(ts, "你好")                  // streaming user text
  append_tokens(ts, suffix)          // <|im_end|>\n<|im_start|>assistant\n
  finish(ts) → free(ts)
  generate(ctx)                       // response

Turn 2 (KV cache auto-detects pos after Turn 1):
  ts = llama_prefill_text_init(ctx, vocab, 2)
  append_tokens(ts, prefix)
  append(ts, "那明天呢")              // only new text; history in KV cache
  append_tokens(ts, suffix)
  finish(ts) → free(ts)
  generate(ctx)                       // context-aware response
```

**Key rules for multi-turn:**
1. Use a **single context** across all turns (do not re-create `llama_context`)
2. Create a **new prefill session** per turn (free the old one after flush)
3. Feed only the **new user message** via `append()` — history is in KV cache
4. Use `append_tokens()` for fixed template tokens; these are committed immediately without stability checking

### Files

| File | Description |
|------|-------------|
| `include/llama-prefill.h` | Public C API (`llama_prefill` + `llama_prefill_text` + server types) |
| `src/llama-prefill-internal.h` | Internal `llama_prefill` struct |
| `src/llama-prefill-text-internal.h` | Internal `llama_prefill_text` struct |
| `src/llama-prefill.cpp` | Full implementation (~500 lines) |
| `src/CMakeLists.txt` | Build integration (1 line) |
| `common/common.h` | Server param: `bool streaming_prefill` |
| `common/arg.cpp` | CLI arg: `--streaming-prefill` |
| `tools/server/server-task.h` | `SERVER_TASK_TYPE_PREFILL_STREAM` + result types |
| `tools/server/server-task.cpp` | Result `to_json()` |
| `tools/server/server-context.h` | Route declaration |
| `tools/server/server-context.cpp` | Slot integration, task handler, HTTP route |
| `tools/server/server.cpp` | Endpoint registration: `POST /prefill/stream` |

No changes to core files (`llama.h`, `llama-context.cpp`, `llama-kv-cache.*`). Implementation uses only the public C API.

### Build

```bash
mkdir build && cd build

# CPU
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --target llama -j$(nproc)

# GPU (CUDA)
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build . --target llama -j$(nproc)

# Server (GPU + no WebUI)
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_WEBUI=OFF
cmake --build . --target llama-server -j$(nproc)
```

### Limitations & Future Work

1. **CUDA graph capture**: reduce GPU kernel launch overhead for small batches.
2. **Character-level margin**: avoid unnecessary wait for multi-char tokens.
3. **Server multi-request slot stability**: slot lifecycle for prefill sessions across multiple HTTP requests needs deeper state machine changes.

---

## 中文

### 概述

本项目为 [llama.cpp](https://github.com/ggml-org/llama.cpp) 添加了**流式增量 prefill** 支持，使 LLM 在用户说话的同时就开始处理 ASR 的部分识别结果，将 prefill 延迟完全隐藏在语音输入过程中。

**基础版本**: [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) commit [`91e84fe`](https://github.com/ggml-org/llama.cpp/commit/91e84fed64329cd96202d68220724a1d92f5ec1f) (master, 2026-05-15)。

### 问题

```
传统方式（batch prefill）：
  用户说话 ────────────→ [prefill: 100-700ms] → 生成 → TTS

流式 prefill（本项目）：
  用户说话 ────────────→ 生成 → TTS
  Prefill 并行执行 ────→  ↑ 说话结束即可响应
```

### 研究结论

**语速 → token 速率（Qwen3）：**
- 人说话：3-4 中文字/秒 → **~1.6-2.2 token/秒** → **约 500ms/token**
- 平均 token 化比例：**0.54 token/字**

**流式 token 稳定性：**
- 10 句子 × 209 增量步：**末尾 ≤2 个 token 不稳定**
- 纯中文 token 最长 **4 字**（全表 151,936 扫描，0 个 ≥5 字）
- **安全策略：保留末尾 2 个 token 不 prefill**

**性能（13 token，500ms/token，thresh=1）：**

| 模型 | 设备 | Batch | 流式计算 | **说完后等待** | 额外开销 |
|------|------|-------|---------|-------------|---------|
| Qwen3-1.7B | GPU | 9.7 ms | 38 ms | **0 ms** | +28 ms |
| Qwen3-1.7B | CPU | 220 ms | 366 ms | **0 ms** | +145 ms |
| Qwen3-4B | GPU | 17.8 ms | 39 ms | **0 ms** | +21 ms |
| Qwen3-4B | CPU | 363 ms | 1392 ms | **0 ms** | +1029 ms |
| Qwen3-8B | GPU | 38.4 ms | 32 ms | **0 ms** | -6 ms |
| Qwen3-8B | CPU | 679 ms | 2209 ms | **0 ms** | +1529 ms |

在 500ms/token 的语速下，GPU 空闲 >95%。逐 token 处理的额外开销完全被语音时长掩盖。

### API 文档

#### 一级 API：`llama_prefill`（Token 缓冲）

```c
#include "llama-prefill.h"

struct llama_prefill * pf = llama_prefill_init(ctx);
llama_prefill_set_threshold(pf, 4);

// ASR token 回调
for (每个新 token) {
    llama_prefill_feed(pf, token);
}
// 或批量: llama_prefill_feed_batch(pf, tokens, n);

llama_prefill_flush(pf);   // 说话结束
// → 采样生成回复...
llama_prefill_free(pf);
```

| 函数 | 说明 |
|------|------|
| `llama_prefill_init(ctx)` | 创建会话 |
| `llama_prefill_feed(pf, token)` | 喂入单个 token（达阈值自动 flush） |
| `llama_prefill_feed_batch(pf, tokens, n)` | 批量喂入 |
| `llama_prefill_flush(pf)` | flush 剩余缓冲 token |
| `llama_prefill_set_threshold(pf, n)` | 设置自动 flush 阈值（默认 16） |
| `llama_prefill_n_processed(pf)` | 已处理 token 总数 |
| `llama_prefill_reset(pf)` | 重置等待下一次输入 |
| `llama_prefill_free(pf)` | 释放会话 |

#### 二级 API：`llama_prefill_text`（原始文本流）

```c
#include "llama-prefill.h"

// ============================================
// 准备：构建 chat template token（一次性）
// ============================================
// Qwen3 模板：<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n
const char * template_prefix = "<|im_start|>user\n";
const char * template_suffix = "<|im_end|>\n<|im_start|>assistant\n";

int n_pre = -llama_tokenize(vocab, template_prefix, strlen(template_prefix),
                            NULL, 0, true, true);
int n_suf = -llama_tokenize(vocab, template_suffix, strlen(template_suffix),
                            NULL, 0, true, true);

std::vector<llama_token> prefix_tokens(n_pre), suffix_tokens(n_suf);
llama_tokenize(vocab, template_prefix, strlen(template_prefix),
               prefix_tokens.data(), n_pre, true, true);
llama_tokenize(vocab, template_suffix, strlen(template_suffix),
               suffix_tokens.data(), n_suf, true, true);

// ============================================
// 每次对话：创建会话 → 喂 template + 文本 → 完成
// ============================================
struct llama_prefill_text * ts = llama_prefill_text_init(ctx, vocab, 2);

// 第 1 步：喂入固定 template 前缀（直接提交，不做稳定性检查）
llama_prefill_text_append_tokens(ts, prefix_tokens.data(), n_pre);

// 第 2 步：ASR 流式循环 —— 每次传入完整累积文本
//   ASR 局部 "今天"       → append(ts, "今天")
//   ASR 局部 "今天天气"   → append(ts, "今天天气")
//   ASR 局部 "今天天气真好" → append(ts, "今天天气真好")
// API 每次都从头 tokenize；只有新稳定 token（去掉末尾 2 个 margin）才提交到 KV cache
void on_asr_partial(const char * full_text) {
    int n_new = llama_prefill_text_append(ts, full_text);
    // n_new: 本次新提交的 token 数（文本太短时可能为 0）
}

// 第 3 步：喂入固定 template 后缀
//   内部会先 flush 所有 pending 文本 token，保证 KV cache 顺序正确
llama_prefill_text_append_tokens(ts, suffix_tokens.data(), n_suf);

// 第 4 步：完成 —— flush 所有剩余 token，logits 就绪
int total = llama_prefill_text_finish(ts);

// 第 5 步：生成回复
//   llama_sampler_sample(smpl, ctx, -1) → 第一个 token
//   标准自回归循环 ...

llama_prefill_text_free(ts);
```

**内部机制说明：**
- `append("今天")` → tokenize 得 2 个 token → 都在 margin 内 → 0 个提交
- `append("今天天气")` → tokenize 得 3 个 token → 1 个稳定 + 2 个 pending → +1 提交
- `append("今天天气真好")` → tokenize 得 4 个 token → 2 个稳定 + 2 个 pending → +1 提交
- `append_tokens(suffix)` → 先 flush pending 的 2 个文本 token → 再喂 5 个 suffix token → +7 提交
- `finish()` → 无剩余，全部 4+5=9 个 token 已在 KV cache 中

**Pending margin 详解：**
```
append("今天天气真好适合出去散步")
→ tokens: [今天, 天气, 真, 好, 适合, 出去, 散步]  (7 tokens)
→ stable: [今天, 天气, 真, 好, 适合]              (5 tokens = 7 - 2)
→ pending: [出去, 散步]                            (末尾 2 个，可能变化)
→ 只提交前 5 个稳定 token。
  末尾 2 个 pending token 在以下时机提交：
  - 更多文本到达（扩展了稳定边界）
  - 调用 append_tokens()（先 flush pending 再添加 template）
  - 调用 finish()（提交所有剩余）
```

| 函数 | 说明 |
|------|------|
| `llama_prefill_text_init(ctx, vocab, margin)` | 创建会话（margin: 末尾保留的 token 数，默认 2） |
| `llama_prefill_text_append(ts, text)` | 喂入累积文本，返回新增 prefill 的 token 数 |
| `llama_prefill_text_append_tokens(ts, tokens, n)` | 喂入预 tokenize 的 template token（绕过稳定性检查） |
| `llama_prefill_text_finish(ts)` | 提交所有剩余 token，返回总数 |
| `llama_prefill_text_n_committed(ts)` | 已提交到 KV cache 的 token 数 |
| `llama_prefill_text_set_threshold(ts, n)` | 设置底层 batch 阈值 |
| `llama_prefill_text_free(ts)` | 释放会话 |

#### 服务端集成

**CLI 参数：** `--streaming-prefill` / `--no-streaming-prefill`（环境变量：`LLAMA_ARG_STREAMING_PREFILL`）

**端点：`POST /prefill/stream`**

ASR 流式 prefill 专用端点。服务端为每个 slot 维护一个 prefill session，逐步累积文本。

```bash
# 启动服务端
llama-server -m model.gguf --streaming-prefill --port 8080
```

```json
// ── 第 1 步：首次 ASR 局部结果 ──
// 请求：
POST /prefill/stream
{"text": "今天天气"}

// 响应（slot 自动分配）：
{"id_slot": 3, "n_committed": 0, "n_total": 0, "finished": false}
// n_committed=0 因为 "今天天气" 只有 3 token，margin=2 → 0 个稳定

// ── 第 2 步：更多文本到达 ──
// 请求（复用返回的 slot ID）：
POST /prefill/stream
{"text": "今天天气真好适合出去散步", "id_slot": 3}

// 响应：
{"id_slot": 3, "n_committed": 5, "n_total": 0, "finished": false}
// 7 个 token，5 个稳定（margin=2），已提交

// ── 第 3 步：说话结束 ──
// 请求：
POST /prefill/stream
{"text": "今天天气真好适合出去散步", "id_slot": 3, "finish": true}

// 响应：
{"id_slot": 3, "n_committed": 29, "n_total": 29, "finished": true}
// KV cache 就绪，token 序列与 chat template 一致

// ── 第 4 步：通过 Responses API 生成（prefill KV cache 必定命中）──
POST /v1/responses
{"input": "今天天气真好适合出去散步", "instructions": "你是一个简洁的助手"}
// → cached_tokens=28/29 ✅ 仅处理 1 个新 token
```

**Prefill KV cache 兼容性矩阵：**

| API | system/instructions 匹配 | KV cache 命中 |
|-----|------------------------|-------------|
| `/v1/responses` 无 `instructions` | ✅（prefill 无 system_prompt） | ✅ `cached=10/11` |
| `/v1/responses` 含 `instructions` | ✅（相同 system_prompt） | ✅ `cached=28/29` |
| `/v1/chat/completions` | ❌ slot 管理差异 | — |
| `/v1/chat/completions` 含 system 消息 | ❌ slot 管理差异 | — |

> 推荐使用 `/v1/responses` 确保 prefill KV cache 在任何模式下都能命中。

**OpenAI API 兼容多轮对话流程（Python 示例）：**

```python
import requests, json

BASE = "http://localhost:8080"
slot_id = None          # 跨轮保持，用于 KV cache 复用
system_prompt = "你是一个简洁的助手"  # 可选，设为 None 则不启用
turn_messages = []      # 完整对话历史

def on_asr_partial(full_text: str):
    """每次 ASR 产生更新的局部识别结果时调用。"""
    global slot_id
    body = {"text": full_text}
    if slot_id is not None:
        body["id_slot"] = slot_id
    else:
        # 首次请求：传入 system_prompt 以匹配 Responses API 格式
        body["system_prompt"] = system_prompt

    resp = requests.post(f"{BASE}/prefill/stream", json=body)
    data = resp.json()
    slot_id = data["id_slot"]
    print(f"  prefilled: +{data['n_committed']} (slot {slot_id})")

def on_speech_end(full_text: str):
    """
    用户停止说话时调用。
    1. 在当前 slot 上完成 prefill
    2. 通过 Responses API 生成（prefill KV cache 必定命中）
    3. 保留 slot 给下一轮使用
    """
    global slot_id, turn_messages

    # 1. 在当前 slot 上完成 prefill
    resp = requests.post(f"{BASE}/prefill/stream", json={
        "text": full_text,
        "id_slot": slot_id,
        "finish": True
    })
    result = resp.json()
    print(f"Turn prefill: {result['n_total']} tokens (slot {slot_id})")

    # 2. 构建完整 messages（历史 + 当前用户消息）
    turn_messages.append({"role": "user", "content": full_text})

    # 3. 通过 Responses API 生成 —— prefill KV cache 必定命中
    resp_body = {"input": turn_messages[-1]["content"], "max_output_tokens": 50}
    if system_prompt:
        resp_body["instructions"] = system_prompt
    gen_resp = requests.post(f"{BASE}/v1/responses", json=resp_body)

    # 4. 提取生成文本
    assistant_text = ""
    for item in gen_resp.json().get("output", []):
        for c in item.get("content", []):
            assistant_text += c.get("text", "")

    # 5. 将助手回复加入历史，供下一轮使用
    turn_messages.append({"role": "assistant", "content": assistant_text})

    # 注意：不要释放 slot。KV cache 现在包含历史 + 新用户 + 新助手。
    # 下一轮的 prefill 会自动检测位置，只处理新文本。

# ── 多轮对话 ──

# === 第 1 轮 ===
print("=== 第 1 轮 ===")
on_asr_partial("今天")
on_asr_partial("今天天气")
on_asr_partial("今天天气怎么样")
on_speech_end("今天天气怎么样")
# KV cache 现在包含：
#   template_prefix + "今天天气怎么样" + template_suffix + 助手回复

# === 第 2 轮（KV cache 自动复用！）===
print("=== 第 2 轮 ===")
# slot_id 相同 —— 服务端 prompt caching 找到 turn_messages（含历史）
# 与 KV cache 的公共前缀，只处理新增部分
on_asr_partial("那明天呢")           # 只需 prefill 3 个新 token
on_speech_end("那明天呢")
# KV cache 现在包含：
#   ...第1轮... + template_prefix + "那明天呢" + template_suffix + 新回复

# === 第 3 轮 ===
print("=== 第 3 轮 ===")
on_asr_partial("帮我查一下")
on_asr_partial("帮我查一下上海")
on_speech_end("帮我查一下上海的天气")
```

**Chat Completions API 替代方案：**

与上方流程相同，但生成部分改用 `/v1/chat/completions`。
注意：chat completions 会添加默认 system prompt，prefill KV cache 可能不直接命中——
跨轮的 KV 复用由 prompt cache 自动处理。

```python
import requests, json

BASE = "http://localhost:8080"
slot_id = None
turn_messages = []      # 完整对话历史

def on_asr_partial(full_text: str):
    global slot_id
    body = {"text": full_text}
    if slot_id is not None:
        body["id_slot"] = slot_id
    resp = requests.post(f"{BASE}/prefill/stream", json=body)
    data = resp.json()
    slot_id = data["id_slot"]
    print(f"  prefilled: +{data['n_committed']} (slot {slot_id})")

def on_speech_end(full_text: str):
    global slot_id, turn_messages

    # 1. 完成 prefill
    resp = requests.post(f"{BASE}/prefill/stream", json={
        "text": full_text, "id_slot": slot_id, "finish": True
    })
    print(f"Turn prefill: {resp.json()['n_total']} tokens (slot {slot_id})")

    # 2. 构建完整 messages
    turn_messages.append({"role": "user", "content": full_text})

    # 3. 通过 Chat Completions API 生成
    #    传入完整 messages；服务端 prompt cache 自动处理 KV 复用
    chat_resp = requests.post(f"{BASE}/v1/chat/completions", json={
        "messages": turn_messages,
        "max_tokens": 50,
        "cache_prompt": True
    })

    # 4. 提取生成文本
    assistant_text = chat_resp.json()["choices"][0]["message"]["content"]

    # 5. 加入历史供下一轮使用
    turn_messages.append({"role": "assistant", "content": assistant_text})

# ── 多轮对话 ──
# === 第 1 轮 ===
on_asr_partial("今天")
on_asr_partial("今天天气")
on_asr_partial("今天天气怎么样")
on_speech_end("今天天气怎么样")

# === 第 2 轮 ===
on_asr_partial("那明天呢")
on_speech_end("那明天呢")
```

> **注意：** `previous_response_id` 明确不被 llama-server 支持。多轮 KV 复用依赖于 prompt caching，与 chat completions 相同。

**多轮 KV cache 复用原理：**

```
第 1 轮：
  prefill → [prefix][user1_text][suffix] → generate → [assistant1_response]
  KV cache: [prefix][user1_text][suffix][assistant1_response]
  ↑ slot 保持活跃（不释放）

第 2 轮：
  prefill_text_init() 自动检测 KV cache 末尾位置
  → 新 token 放在 assistant1_response 之后
  prefill → [user2_text][suffix]
  KV cache: [...第1轮...][prefix][user2_text][suffix][assistant2_response]

第 3 轮：
  同理 —— 只 prefill 新的用户文本和 template token
```

> **注意：** 服务端 prompt caching（`cache_prompt: true`）自动找到完整 `turn_messages` tokenization 与 KV cache 的公共前缀。已存在于 cache 中的 template token 会被跳过。只有真正新增的 token（最新助手回复 + 新用户消息）才需要处理。

### 多轮对话 KV Cache 复用

每个新的 prefill 会话自动通过 `llama_memory_seq_pos_max()` 检测 KV cache 末尾位置：

```
第 1 轮：
  ts = llama_prefill_text_init(ctx, vocab, 2)
  append_tokens(ts, prefix)          // <|im_start|>user\n
  append(ts, "你好")                  // 流式用户文本
  append_tokens(ts, suffix)          // <|im_end|>\n<|im_start|>assistant\n
  finish(ts) → free(ts)
  generate(ctx)                       // 生成回复

第 2 轮（KV cache 自动从第 1 轮末尾继续）：
  ts = llama_prefill_text_init(ctx, vocab, 2)
  append_tokens(ts, prefix)
  append(ts, "那明天呢")              // 只传新文本，历史在 KV cache 中
  append_tokens(ts, suffix)
  finish(ts) → free(ts)
  generate(ctx)                       // 上下文感知的回复
```

**多轮关键规则：**
1. 所有轮次使用**同一个 context**（不要重新创建 `llama_context`）
2. 每轮创建**新的 prefill 会话**（flush 后释放旧的）
3. `append()` 只传**当前轮的新用户消息**，不传完整历史
4. `append_tokens()` 用于固定 template token，直接提交无需稳定性检查

### 文件清单

| 文件 | 说明 |
|------|------|
| `include/llama-prefill.h` | 公共 C API（`llama_prefill` + `llama_prefill_text` + 服务端类型） |
| `src/llama-prefill-internal.h` | 内部 `llama_prefill` 结构体 |
| `src/llama-prefill-text-internal.h` | 内部 `llama_prefill_text` 结构体 |
| `src/llama-prefill.cpp` | 全部实现（约 500 行） |
| `src/CMakeLists.txt` | 构建集成（新增 1 行） |
| `common/common.h` | 服务端参数：`bool streaming_prefill` |
| `common/arg.cpp` | CLI 参数：`--streaming-prefill` |
| `tools/server/server-task.h` | `SERVER_TASK_TYPE_PREFILL_STREAM` + result 类型 |
| `tools/server/server-task.cpp` | Result `to_json()` |
| `tools/server/server-context.h` | 路由声明 |
| `tools/server/server-context.cpp` | Slot 集成、任务处理、HTTP handler |
| `tools/server/server.cpp` | 端点注册：`POST /prefill/stream` |

未修改核心文件（`llama.h`、`llama-context.cpp`、`llama-kv-cache.*`），实现完全基于公开 C API。

### 编译

```bash
mkdir build && cd build

# CPU
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . --target llama -j$(nproc)

# GPU (CUDA)
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON
cmake --build . --target llama -j$(nproc)

# 服务端（GPU，无 WebUI）
cmake .. -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_WEBUI=OFF
cmake --build . --target llama-server -j$(nproc)
```

### 局限与后续工作

1. **CUDA graph 捕获**：进一步降低小 batch GPU kernel launch 开销
2. **字符级 margin**：避免多字符 token 的不必要等待
3. **服务端多请求 slot 稳定性**：跨 HTTP 请求的 prefill slot 生命周期管理需更深的状态机改造
