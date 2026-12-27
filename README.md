<h1 align="center">KVMem for Qwen4 NVFP4 GGUF + DFlash2 + Built-in MTP + Vision</h1>

<p align="center">
  <a href="./README.md"><kbd><b>&nbsp; EN &nbsp;</b></kbd></a>
  &nbsp;|&nbsp;
  <a href="./README_ZH.md"><kbd>&nbsp; 中文 &nbsp;</kbd></a>
</p>

<p align="center">
  <b>Pre-compiled Windows x64 (<code>sm_120a</code> / CUDA 13.2) Ready to Run</b> &middot;
  <b><code>KVMem v0.20.poly1</code> &rarr; <code>llama.cpp b13024</code></b> &middot;
  <b>256K–1M Context + NVFP4 + DFlash2 / Built-in MTP + Vision on Single 32 GB RTX 5090</b> &middot;
  <b>NEW: Probation/Protected + Logical-Clock GDSF KV Retention</b>
</p>

<p align="center">
  <b>Companion NVFP4 GGUF Bundle (Hugging Face):</b>
  <a href="https://huggingface.co/IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF"><code>IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF</code></a><br/>
  <b>Pre-compiled Windows RTX 5090 Release:</b>
  <a href="https://github.com/IcPick/kvmem-qwen4-nvfp4/releases"><code>kvmem-qwen4-win-x64-cu132-sm120a.zip</code></a>
</p>

> **Latest Upgrade — Logical-Clock GDSF + Probation / Protected KV Retention (see [Section 3](#3-multi-session-kv-retention-probation--protected--logical-clock-gdsf)):**
> Replaces pure-LRU Host-RAM session eviction (`--kvmem-sessions`) with a zero-partition, zero-client-tag two-tier retention policy for long main-session KV caches. One-shot/headless background requests (title generation, memory extraction, summarization — even when sharing an identical system prompt) stay in **Probation** (`reuse == 0`) without advancing the decay clock or displacing a **Protected** 256K–1M main conversation KV cache, while a genuinely active new multi-turn session cleanly dethrones an abandoned main session after ~10 turns and resuming the old session restores #1 priority immediately.

---

## 1. Quick Start (Pre-compiled Windows Build)

1. Download **`kvmem-qwen4-win-x64-cu132-sm120a.zip`** from [Releases](https://github.com/IcPick/kvmem-qwen4-nvfp4/releases) and extract it into the GGUF folder (same directory as the `.gguf` files from [Hugging Face](https://huggingface.co/IcPick/Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4-GGUF)).
2. **Prerequisites**:
   - NVIDIA Blackwell GPU (`sm_120a`: RTX 5090 / RTX 5080 / RTX PRO 6000 Blackwell) + recent NVIDIA Driver
   - **CUDA 13.2 Runtime** (`cublas64_13.dll`, `cublasLt64_13.dll` on `PATH` or next to `llama-kvmem-server.exe`)
   - Visual C++ 2022/2026 x64 Redistributable
3. Double-click the launcher matching the target workflow in `launch-scripts/` (all `v2` launchers target the universal single-file `Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4.gguf`, 39.67 GiB / 42.6 GB on disk → ~21.0–23.2 GiB GPU VRAM with 256K–1M KV offloaded to Host RAM, no `--ple` required; `--ple`/`--shard` remains supported for split PLE workflows):
   - `run_kvmem_v2_256k_dflash2_vision.bat` — **Recommended Daily Driver**: 256K KVMem + DFlash2-Q8 + Vision (~22.5–23.2 GiB net VRAM, **250–269 tok/s** text/math, 2.82s Vision OCR).
   - `run_kvmem_v2_256k_mtp_vision.bat` — **Vision/OCR-Heavy Mode**: 256K KVMem + Built-in MTP + Vision (~24.3 GiB net VRAM, **148 tok/s Vision OCR @ 48.2% draft accept**, zero external draft file).
   - `run_kvmem_v2_1m_dflash2.bat` — **Full 1M Context (Text Only)**: 1,048,576 context + DFlash2-Q8 (~21.9 GiB net VRAM, **244.6 tok/s**).
   - `run_kvmem_v2_1m_dflash2_vision.bat` — **Full 1M Context + DFlash2-Q8 + Vision**: 1,048,576 context + DFlash2-Q8 + Vision (~23.2 GiB peak net VRAM, **249.8 tok/s** math / 2.81s OCR).
   - `run_kvmem_v2_1m_mtp_vision.bat` — **Full 1M Context + Built-in MTP + Vision**: 1,048,576 context + Built-in MTP (`--spec-kv-dtype q8_0`) + Vision (~26–27 GiB peak net VRAM, verified on 32 GB RTX 5090).
   - `run_llamacpp_v2_dflash2.bat` — Stock `llama.cpp >= b13004` non-KVMem max-throughput mode (up to **296.7 tok/s**).

*(If host RAM is ≤ 32 GB, remove `-lzm off -ot per_layer_token_embd=CPU` so default `-lzm auto` streams the 19.07 GiB FP8 PLE table lazily off NVMe SSD with ~1% throughput difference.)*

### Official Qwen4 Sampling Parameters & Auto Thinking

Patched `llama-kvmem-server.exe` defaults to **`--reasoning auto`** (detects Qwen4 thinking automatically, resolves per-request `reasoning_effort` across `xhigh`/`high`/`low`/`off`/`none` without Jinja conflicts, and automatically switches between both official `Qwen/Qwen4-35B-A3B` sampling profiles per request without hardcoding CLI `--temp`):

| Mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repeat_penalty` | Thinking Switch |
|---|---:|---:|---:|---:|---:|---:|---|
| **Thinking (Default)** | `1.0` | `0.95` | `20` | `0.05` *(launcher default)* / `0.0` *(upstream)* | `0.0` | `1.0` | Automatic (`--reasoning auto` default; or `--enable-thinking`) |
| **Non-thinking (Direct)** | `0.7` | `0.80` | `20` | `0.05` *(launcher default)* / `0.0` *(upstream)* | `1.5` | `1.0` | Per-request `reasoning_effort="off"/"none"`, `enable_thinking=false`, or `--no-think` |

*(Note: All `launch-scripts/*.bat` preset `MIN_P=0.05` (`--min-p 0.05`) to trim low-probability isolated English word bleed during Chinese generation without losing prose variety; edit `MIN_P=0.0` inside any `.bat` for strict upstream `min_p=0.0`. For LM Studio Windows users, select **`CUDA 13 llama.cpp (Windows)` >= `2.86.0`** in Settings → Runtime. Stock `run_llamacpp_v2_dflash2.bat` explicitly passes Thinking flags since stock `llama-server.exe` defaults to `temp=0.80, top_k=40`.)*

---

## 2. Why This Project Exists & Architecture Deep-Dive

Upstream [**KVMem v0.20.poly1**](https://github.com/kvmem/kvmem) supports Qwen4 via its **PolyStrata** backend (which only supports conventional GGUFs and explicitly disables external `--spec-type draft-dflash`), whereas its `llama.cpp` backend predated `b13024` (lacking `qwen4exp`, companion `.scale` NVFP4, split `--ple`, and DFlash2).

This repository upgrades KVMem's `llama.cpp` backend to **`b13024`** and bridges all missing pieces into one native binary:

### A. New `llama_memory_kvmem_hybrid_idx` Adapter (`src/adapter/llama-memory-kvmem-hybrid-idx.{h,cpp}`)
- `qwen4exp.cpp` hardcodes `static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx)` (lines 470 & 627), so routing `LLM_ARCH_QWEN4EXP` to KVMem's existing `llama_memory_kvmem_hybrid` causes immediate UB/crash.
- `llama_memory_kvmem_hybrid_idx` subclasses `llama_memory_hybrid_idx` with **`filter_idx = nullptr`** (`mctx_idx == nullptr`), which `qwen4exp.cpp` natively supports by falling back to dense `build_attn(...)` over KVMem's selected GPU working set — hitting KVMem's `kvmem_capture_q/k/v` hooks cleanly with zero `kpool` slot-remap conflict.
- All **30 GDN recurrent layers + PLE `conv1d` states (`get_p_l(il)`)** remain intact inside `llama_memory_recurrent` with `b13024`'s native `cparams.rs_replay` rollback.
- Added Q/K/V capture hooks (`kvmem_capture_q/k/v`) in `backends/llamacpp/src/models/qwen4exp.cpp` on all 10 full-attention layers.

### B. Qwen4 Memory & Speculation CLI Extensions (`tools/llama-kvmem-server.cpp`)
- Added **`--ple, --shard PATH,...`** (loads split FP8 PLE shard via `common_model_load` / `llama_model_load_from_splits`).
- Added **`-ot, --override-tensor PATTERN=BUFT,...`** (e.g. `-ot per_layer_token_embd=CPU` to keep the 19.07 GiB PLE table resident in host RAM).
- Added **`-lzm, --lazy-mode on|off|auto`** (explicit control over on-demand SSD lazy PLE streaming vs RAM-resident PLE).
- Auto-bypasses legacy Qwen3.5 `ReplaySSM` `n_max<=5` startup guard when `--spec-type draft-dflash` is selected (unlocks `n_max=7` for Qwen4's `block_size=8` DFlash2).

### C. Why Qwen4 + KVMem PCIe Offload Incurs Near-Zero Throughput Loss (Memory Budget Breakdown)

Qwen4-35B-A3B is uniquely well-matched to host-RAM KV offloading:
- **Sparse 35B-A3B Active Compute**: 40 trunk layers × 256 routed experts with only **8 routed + 1 shared expert active per token (~3B active parameters)** — only ~3.1% of MoE weights are touched per decode step.
- **Only 1/4 of Layers Produce KV Cache**: 30 of 40 layers are **Gated DeltaNet (GDN)** linear-recurrence layers occupying a constant **62.8 MiB** O(1) GPU state (`recurrent_bytes = 62,914,560`, `conv_bytes = 2,949,120`). Only **10 of 40 layers (1/4)** are full-attention QSA layers (`2 KV heads × 256 head_dim`):
  - **Per-token KV size**: exact **10.625 KiB/token** in `q8_0` (**20.0 KiB/token** in `f16`).
  - **Full Host-RAM KV footprint (`q8_0`)**: **2.66 GiB @ 256K**, **5.31 GiB @ 512K**, **10.63 GiB @ 1M** (vs ~170–181 MiB resident on GPU for the fixed `--kvmem-budget 16384` active window).
- **Minimal PCIe Transfer per Turn**: Retrieving and staging top-scored pages from Host RAM into the 16K GPU working window (e.g., `stage_in = 240` blocks × 32 tokens = 7,680 tokens in the 83K needle run) transfers only **~79.7 MiB** across PCIe (< 3 ms on PCIe 4.0/5.0 x16). Combined with GPU-resident GDN states, decode stays at **171–209 tok/s** even at **203K tokens** (12.4× GPU window) and prefill hits **5,941 tok/s**.
- **20.5B FP8 PLE Offload (`per_layer_token_embd`, 19.07 GiB `F8_E4M3`)**: Sparse O(1) row lookup per token; offloading from VRAM to RAM (`-lzm off -ot per_layer_token_embd=CPU`) or NVMe SSD (`-lzm auto`) removes 19.07 GiB from GPU VRAM with **~1% throughput difference** (`295.5` vs `292.4 tok/s`).

#### End-to-End VRAM & Host RAM Budget (RTX 5090 32 GB, Single-File `NVFP4` 39.67 GiB / 42.6 GB, `q8_0` KV)

| Context & Speculation Mode | GPU VRAM (Net) | Host RAM — RAM-Resident PLE (`-lzm off -ot`) | Host RAM — NVMe Lazy PLE (`-lzm auto`) | Recommended System RAM |
|---|---:|---:|---:|---|
| 256K KVMem + DFlash2-Q8 + Vision | ~23.2 GiB | ~22–25 GiB *(19.1G PLE + ~2.7G KV)* | ~5–8 GiB *(PLE mmap on SSD)* | 32 GB (`-lzm auto`) / 48–64 GB (RAM PLE) |
| 256K KVMem + Built-in MTP + Vision | ~24.3 GiB | ~22–25 GiB | ~5–8 GiB | 32 GB (`-lzm auto`) / 48–64 GB (RAM PLE) |
| 512K KVMem + DFlash2-Q8 (203K verified) | ~22.1 GiB | ~25–28 GiB *(19.1G PLE + ~5.3G KV)* | ~8–11 GiB | 32 GB (`-lzm auto`) / 48–64 GB (RAM PLE) |
| 1M KVMem + DFlash2-Q8 (+ Vision) | ~21.9–23.2 GiB | ~31–35 GiB *(19.1G PLE + ~10.6G KV)* | ~13–17 GiB | 32 GB (`-lzm auto`) / 64 GB (RAM PLE + multi-session) |
| 1M KVMem + Built-in MTP + Vision | ~26–27 GiB (`--spec-kv-dtype q8_0`) | ~31–35 GiB | ~13–17 GiB | 32 GB (`-lzm auto`) / 64 GB (RAM PLE) |

*(Note: KVMem defaults to `--kvmem-host-mib 16384` [16 GiB shared host KV cap] across `--kvmem-sessions 4`. Increase `--kvmem-host-mib` if retaining multiple simultaneous 1M sessions in RAM.)*

---

## 3. Multi-Session KV Retention: Probation / Protected + Logical-Clock GDSF

### Why Pure-LRU Breaks Personal & Agent Workloads

Under KVMem, the full 256K–1M KV history lives paged in Host RAM (`--kvmem-host-mib`), while the GPU holds only the active working set (`--kvmem-budget`, e.g. `16K` = `170 MiB` or `128K` = `1.33 GiB` on Qwen4 `q8_0`). On a single serial lane (`-np 1`), switching out the active conversation (`detach_conv`) skips every block already mirrored in Host RAM (`raw_->has_k_gpu / has_v_gpu` → near-zero D2H copy), and switching back (`attach_conv`) performs a single-way H2D restore of only the hot working set (~3–8 ms @ `16K`, ~30–65 ms @ `128K` on PCIe 4.0/5.0 x16).

The real bottleneck was **Host-RAM retention directory eviction** (`--kvmem-sessions`, default `4`): upstream `plan_content_group_publication()` and `select_content_eviction()` used **pure timestamp LRU** blind to token cost and multi-turn reuse. Four consecutive one-shot headless calls (title generation, memory extraction, translation, summarization) filled all 4 slots and wiped a 500K–1M main conversation KV cache out of Host RAM completely, forcing a full multi-second recompute.

### Scheduling & Eviction Topology

```mermaid
flowchart TD
    REQ["Incoming Request (Chat / Tool / Headless)"] --> GPU["Single-Lane GPU Working Set (-np 1, No Fixed Sub-Partition)<br/>16K (~170 MiB) or 128K (~1.33 GiB) Hot Pages"]
    GPU -->|"detach_conv: already-harvested blocks skipped (n_skip)"| PARK["Host RAM Paged Store (--kvmem-host-mib)<br/>Full 256K-1M History (32-tok blocks)"]
    PARK -->|"attach_conv: single-way H2D hot working set (~3-65 ms)"| GPU

    GPU --> GATE{"observe_reuse(): Verified Continuation?<br/>(action == extend AND lcp >= input_end)"}

    GATE -->|"No: Fresh Turn-1 or Shared-System-Prompt Only"| PROB["Probation Tier (reuse_count == 0)<br/>Snapshots active_tick = protected_clock<br/>Does NOT tick protected_clock"]
    GATE -->|"Yes: True Multi-Turn Continuation / Resume"| PROT["Protected Tier (reuse_count = source + 1)<br/>Advances ++protected_clock<br/>Sets active_tick = protected_clock (decay = 1.0)"]

    PROB --> DIR["Host RAM Retention Directory (--kvmem-sessions N)"]
    PROT --> DIR

    DIR --> FULL{"Group Quota or Byte Cap Full?"}
    FULL -->|"No"| KEEP["Coexist in Host RAM"]
    FULL -->|"Yes"| EVICT["Eviction Priority Order<br/>1. Redundant older snapshot of a multi-version group<br/>2. Probation Tier (reuse == 0) lowest GDSF score<br/>3. Protected Tier (reuse > 0) lowest decayed GDSF score<br/>4. Oldest last_used tie-breaker"]
```

### Retention Score Formula & Behavior

Instead of rigid client tags, hardcoded slot locks, or wall-clock TTLs, each retained group/snapshot is scored on demand inside [`kvmem/include/kvmem/content_cache.hpp`](kvmem/include/kvmem/content_cache.hpp) and [`tools/kvmem-lane-conversations.h`](tools/kvmem-lane-conversations.h):

$$\text{Score} = \log_2\!\left(1 + \frac{\text{tokens}}{1024}\right) \times \big(1 + \ln(1 + \text{reuse})\big) \times 0.85^{(\text{protected\_clock} - \text{active\_tick})}$$

- **Sublinear cost (`log2`)**: Separates expensive long contexts from 500-token one-shot noise without granting a 1M abandoned corpse an insurmountable 50× monopoly over an active 20K new main conversation.
- **Strict continuation gate (`op.is_continuation`)**: One-shot headless requests that merely share the same system prompt (`lcp < input_end`) still reuse the shared prefix KV for prefill speed, but remain in **Probation** (`reuse == 0`) and never advance `protected_clock`.
- **Logical protected-turn clock (`0.85^age`)**: Decays only when other real multi-turn conversations advance, avoiding wall-clock expiration while idle/asleep.

| Real-World Scenario | Mechanism Response | Result |
|---|---|---|
| **Overnight idle (8 h) + 50 one-shot headless calls** | Headless calls stay in Probation (`reuse == 0`); `protected_clock` stays frozen (`0.85^0 = 1.0`) | 1M main session stays #1 untouched |
| **3-turn short side chat (`4K`, `reuse=3`)** | Main session decays only $0.85^3 = 0.61$; score remains >6× higher than side chat | Main session survives; side chat yields first under pressure |
| **Abandon 1M session, chat 10 turns in new `20K` main session** | `log2` cost compression (~2× gap) + $0.85^{10} \approx 0.20$ decay drops old session below new session | New active main session cleanly takes over when space is needed |
| **Resume old main session with 1 message before eviction** | `active_tick = ++protected_clock` resets decay to $0.85^0 = 1.0$ | Old main session snaps back to #1 immediately |

**Live Observability (`/slots`):** Each lane's `kvmem.conversations` JSON now reports `"eviction_policy": "probation_gdsf"`, `"protected_clock"`, `"protected_groups"`, and `"probation_groups"`. Verified via `content_cache_test`, `kvmem-lane-conversations-test`, and `conversation-store-test` (all passing; legacy zero-metadata callers automatically preserve exact LRU fallback).

---

## 4. Complete Engineering Report: 8 Real Bugs Found & Fixed

Every bug below was caught by end-to-end hardware verification on RTX 5090 and patched cleanly:

| # | Component & File | Root Cause | Impact If Unfixed | Fix |
|---|---|---|---|---|
| 1 | **`llama.cpp b13024` converter**<br>`conversion/base.py:1506` | `_include_ple_tensor` matched only `per_layer_token_embd.weight`, omitting `.scale` (`0.00512695`). | `--ple-only` split FP8 PLE silently dropped `.scale`, scaling PLE outputs **195× too large**. | Included both `.weight` and `.scale` in `_include_ple_tensor` (`patches/llamacpp-b13024-converter-fixes.patch`). |
| 2 | **`llama.cpp b13024` converter**<br>`conversion/qwen.py:930`, `qwen4exp.py:64` | `DFlashModel.set_vocab` called `Qwen4ExpTextModel.set_vocab(self)` unbound, crashing on zero-arg `super()` and skipping `get_vocab_base_pre` (`"qwen4"`). | Impossible to convert `RadixArk/Qwen4-35B-A3B-Dflash2` into valid `qwen4`-pre GGUF. | Switched to explicit `TextModel.set_vocab(self)` + forwarded `target_cls.get_vocab_base_pre` (`patches/llamacpp-b13024-converter-fixes.patch`). |
| 3 | **KVMem + `b13024` DFlash2**<br>`common/speculative.cpp:1256` | `b13024`'s new GPU-direct `use_dev_features` path (`add_embd_row`) did not copy `logical_pos` into `batch_inject.tokens[idx]`. | Switching from text turns to Vision M-RoPE turns left stale rows in `ctx_dft` (`X=99 > Y=93`, HTTP 500). | Propagated `batch_inject.tokens[idx].logical_pos = batch_in.tokens[row].logical_pos`. |
| 4 | **KVMem + `b13024` Vision**<br>`tools/server/server-common.cpp:1590` | `oaicompat_chat_process_media` called `get_media_marker(false)` (per-call random token) while `kvmem-vision.cpp` initialized `mtmd` with `get_media_marker(true)`. | Every Vision request returned HTTP 400 (`number of media markers in text (0) does not match number of bitmaps (1)`). | Aligned `oaicompat_chat_process_media` to `get_media_marker(true)`. |
| 5 | **KVMem + `qwen4exp` Built-in MTP**<br>`src/adapter/llama-memory-kvmem.cpp:5643` | `llama_kvmem_remove_logical(ctx_dft, ...)` routed independent native `qwen4exp` MTP contexts (`llama_memory_hybrid_idx`) into the target's KVMem store instead of trimming `ctx_dft`. | Built-in MTP crashed on verify (`X=93 > Y=91`, HTTP 500). | Checked whether `ctx` actually owns KVMem memory; independent native `llama_memory_hybrid_idx` MTP contexts now trim their own KV + `mem_idx` + recurrent state cleanly. |
| 6 | **KVMem + `b13024` PEG Chat Parser**<br>`tools/llama-kvmem-server.cpp` | `b13024`'s `qwen3-coder.cpp` matches `<think>`, `</think>`, `<tool_call>` via token-aware PEG (`p.token(...)` checking `ctx.tokens[pos]`), while KVMem passed string-only `common_chat_input` with `LLAMA_TOKEN_NULL` tokens. | Neither `<think>` (`reasoning_content`) nor `<tool_call>` (`tool_calls`) was extracted in streaming or non-streaming frontends; raw XML tags leaked into `content`. | Tokenized `pp.generation_prompt` via `common_chat_input_tokenize(vocab, ...)` and fed `(piece, token_id)` pairs into `StreamChatOut`, `ResponsesStreamOut`, and `parse_assistant_output`. |
| 7 | **KVMem Thinking & `reasoning_effort` Auto Mode**<br>`tools/kvmem-chat-template.h`, `tools/llama-kvmem-server.cpp` | Server defaulted `enable_thinking=false` and injected it alongside client `reasoning_effort` without auto-aligning `enable_thinking` or handling `"off"`. | Frontends sending `reasoning_effort=xhigh/high/low` (or `off` when thinking was on) hit Qwen4's strict Jinja exception (`Conflicting thinking settings`). | Auto-detected thinking from chat template (`--reasoning auto` default), auto-synced `enable_thinking` with `reasoning_effort` (`xhigh/high/low` → `true`, `off/none` → `false`), unlocking automatic per-request dual-mode Qwen4 sampling. |
| 8 | **KVMem Multi-Turn Tool-Continuation Pressure Eviction**<br>`src/adapter/llama-memory-kvmem.cpp`, `tools/llama-kvmem-driver.cpp`, `src/adapter/llama-kvmem-hooks.h` | When a multi-turn agent prompt (`> 16K` budget) hit a post-decode cached tip (`state_.output > 0`), newly prefilled `role="tool"` blocks received `0.0` pressure score and were evicted once past `recent_tokens=1024`, while `turn_tool_continuation` froze retrieval (`retrieve=false`). | Any tool result `> 1,024` tokens silently lost its earlier half before token #1 was generated, causing severe blindness, hallucinated IDs/URLs, and thinking loops on both Stock and Direct Qwen4. | Added `turn_spans_.pressure_keep` protecting resident blocks of the active user query and arriving turn payload during prefill/decode pressure (capped at 3/4 of budget, skipping media groups). Verified 100% recall on 30K–192K tool continuations (up to 12.2K–165K single tool payloads) + 65K mid-document needle on default `--kvmem-budget 16384`. |

---

## 5. Deep-Dive Comparison: DFlash2 vs Built-in MTP (With Vision)

Why is DFlash often described as *"unsupported for Vision, use MTP instead"*? Both modes were benchmarked side-by-side inside `llama-kvmem-server.exe` on identical prompts and images (2,114-token dense infographic OCR turn):

| Mode (KVMem 256K + V2 NVFP4 + `ple-FP8` + Vision) | Net VRAM | Math / Code `tg` | Tech Prose (512 tok) `tg` | **Vision OCR `tg` & Wall** | **Vision OCR Draft Accept** |
|---|---:|---:|---:|---:|---:|
| **DFlash2-Q8 (`n_max=7`, 411 MiB extra)** | **+23.2 GiB** | **269.2 tok/s** *(37.3%)* | 164.4 tok/s *(14.6%)* | 127.9 tok/s (3.01s) | **13.6%** (`124/910`) |
| **Built-in MTP (`n_max=3`, 0 MiB extra)** | +24.3 GiB | 193.3 tok/s *(54.1%)* | **170.9 tok/s** *(42.2%)* | **148.1 tok/s (2.81s)** | **48.2%** (`151/313`) |

**Technical Explanation:**
1. **DFlash2 + Vision runs cleanly without crashing or corrupting output** once Bug #3 (`logical_pos`) and Bug #4 (`media_marker`) are fixed. However, DFlash2 is a text-only drafter whose windowed draft cache intentionally skips pinned M-RoPE image patch rows (`common/speculative.cpp:1242`) and only ingests target hidden features for text tokens. During pure pixel-reading OCR, the drafter cannot attend to image patches, so acceptance drops to **13.6%** (~128 tok/s). As soon as the conversation continues with text/code/math, DFlash2 returns to **269 tok/s** while saving **1.1 GiB VRAM**.
2. **Built-in MTP + Vision** feeds directly from the target model's final hidden state (which has attended to all 2,076 vision tokens), maintaining **48.2% draft acceptance** even during dense image OCR (**148.1 tok/s**, +16% faster than DFlash2 on Vision turns) and requiring zero external draft GGUF.

---

## 6. Full RTX 5090 (32 GB, Blackwell `sm_120a`) Experimental Report

Hardware: Single NVIDIA GeForce RTX 5090 (32,607 MiB VRAM), CUDA 13.2, VS2026 BuildTools v18.7.2, `BLACKWELL_NATIVE_FP4 = 1`, `NATIVE_FP8 = 1`, FlashAttention ON, KV `q8_0/q8_0`.

### A. Patched KVMem (`llama-kvmem-server.exe`, `--kvmem-budget 16384`)
| Test ID | Configuration | Logical `-c` | Prompt Tokens | Peak Net VRAM | Prefill `pp` | Decode `tg` | Ground-Truth Proof |
|---|---|---:|---:|---:|---:|---:|---|
| `K1` | V2 + `ple-FP8` + Vision (83K 3-Needle, 5.1× GPU budget) | 262,144 | 83,225 | +21.8 GiB | 4,311.7 tok/s (19.3s) | 98.8 (T1) / 127.7 (T2) | **3/3 verbatim hit**, `stage_in=240`, T2 prefix hit **83,225/83,384** (3.31s), cross-needle sum ✅ |
| `K2` | **V2 + `ple-FP8` + `DFlash2-Q8` + Vision (5-Way)** | 262,144 | 92–2,114 | **+23.2 GiB** | 994.4 tok/s | **269.2** (Math) / 164.4 (Tech) / 127.9 (Vis) | Math✅ Tool✅ EN/ZH✅ Vision OCR✅ (3.01s) |
| `K2b` | **V2 + `ple-FP8` + Built-in `MTP` + Vision** | 262,144 | 92–2,114 | +24.3 GiB | 994.3 tok/s | 193.3 (Math) / **170.9** (Tech) / **148.1** (Vis) | Math✅ Tool✅ EN/ZH✅ Vision OCR✅ (**48.2% accept**, 2.81s) |
| `K3` | **V2 + `ple-FP8` + `DFlash2-Q8` (203K 3-Needle, 12.4× GPU budget)** | **524,288** | **202,868** | **+22.1 GiB** | **5,941.0 tok/s** (34.1s) | **171.0 (T1) / 209.4 (T2)** | **3/3 verbatim hit @ 20K / 101K / 178K**, T2 prefix hit **202,867/203,041** (2.25s), `7419+9931=17350` ✅ |
| `K3m` | **V2 `NVFP4` + `DFlash2-Q8` + Vision (Full 1M Context)** | **1,048,576** | 92–2,114 | **+23.2 GiB** | 851.6 tok/s | **249.8 tok/s** | 1M + Vision verified with **5.9 GiB VRAM free** ✅ |
| `K3mt` | **V2 `NVFP4` + Built-in `MTP` + Vision (Full 1M Context)** | **1,048,576** | 92–2,114 | +27.7 GiB (`f16` draft) | 996.9 tok/s | 143.0 (Math) / 136.2 (Tech) | 1M + MTP + Vision OCR verified (2.89s); `--spec-kv-dtype q8_0` saves ~1.5 GiB |
| `K2s` | **Single-File `NVFP4` (no `--ple`) + `DFlash2-Q8` + Vision** | 262,144 | 92–2,114 | **+23.2 GiB** | 840.9 tok/s | **250.0 tok/s** | Identical VRAM to split V2; 2.82s Vision OCR ✅ |
| `LMS` | **LM Studio `0.4.30+2` (`CUDA 2.86.0`) + Single-File `NVFP4` (`lazyMode: Auto`) + `DFlash2-Q8` + Vision** | 32,768 | 92–4,076 | +23.0–24.3 GiB | 708.3 tok/s | **213.1 tok/s** (Tech) | Default `On-Demand Tensor Loading: Auto`, Vision OCR 3.72s ✅ |
| `K4` | V1 (`BF16Dense`) + `DFlash2-Q8` | 262,144 | 96 | +23.9 GiB | 890.5 tok/s | 209.5 tok/s | Math✅ Tool✅ EN/ZH✅ |

### B. Stock `llama.cpp b13024` Baseline & Variant 1 vs Variant 2 Accuracy Check (`-c 32768 -np 1`)
| Configuration | Net VRAM | Math/Think `tg` | Tech/Code `tg` | Prompt `pp` | Draft Accept (t0 / t4) | PPL (10K tok, 5×2048) |
|---|---:|---:|---:|---:|---|---:|
| V1 (`BF16Dense`) + Vision (no spec) | +24.2 GiB | 118.8 tok/s | 122.2 tok/s | 671.2 tok/s | — | `3.4640 ± 0.1189` (`0.92 s/pass`) |
| V1 + `DFlash2-BF16` (`n_max=7`) | +24.2 GiB | 198.6 tok/s | 131.4 tok/s | 753.4 tok/s | 42.8% (3.99) / 20.0% (2.39) | — |
| V1 + `DFlash2-Q8_0` (`n_max=7`) | +24.0 GiB | 238.1 tok/s | 149.3 tok/s | 808.1 tok/s | 42.4% (3.96) / 19.5% (2.35) | — |
| V1 + Built-in `MTP` (`n_max=3`) | +24.9 GiB | 146.6 tok/s | 159.7 tok/s | 967.7 tok/s | 60.1% (2.79) / 51.5% (2.54) | — |
| V2 (`NVFP4` + `ple-FP8`) + Vision (no spec) | **+22.0 GiB** | 156.3 tok/s | 156.2 tok/s | 886.1 tok/s | — | **`3.4440 ± 0.1173`** (`0.78 s/pass`) |
| V2 + Built-in `MTP` (`n_max=3`) | +22.1 GiB | 233.1 tok/s | **188.8 tok/s** | 895.7 tok/s | 65.8% (2.97) / 45.4% (2.36) | — |
| V2 + `DFlash2-BF16` (SSD lazy PLE) | +22.3 GiB | 292.4 tok/s | 182.2 tok/s | 858.9 tok/s | 42.5% (3.96) / 20.3% (2.41) | — |
| V2 + `DFlash2-BF16` (RAM PLE `-lzm off -ot`) | +22.3 GiB | 295.5 tok/s | 185.2 tok/s | 798.1 tok/s | 42.5% (3.96) / 20.3% (2.41) | — |
| **V2 + `DFlash2-Q8_0` (RAM PLE)** | **+21.9 GiB** | **296.7 tok/s** | **188.0 tok/s** | 782.6 tok/s | 41.6% (3.92) / 20.1% | — |

**Key Takeaway on Variant 1 vs Variant 2:** Quantizing dense layers + MTP to `Q8_0` while keeping all 120 MoE expert tensors lossless `NVFP4` and the 19.07 GiB PLE table lossless `F8_E4M3` (with `.scale` intact) yields **zero PPL degradation (`3.4440` vs `3.4640`)**, **-2.2 GiB VRAM**, **+15% faster prefill**, and **+28% faster decode**.

---

## 7. Build From Source (Windows / Linux / Any CUDA Arch)

1. Clone this repository and fetch stock `llama.cpp` tag `b13024` into `backends/llamacpp/`:
   ```bash
   git clone --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp.git backends/llamacpp
   ```
2. Apply the consolidated `b13024` patch (dry-run verified 0 rejects across all 51 files):
   ```bash
   git -C backends/llamacpp apply ../../patches/llamacpp-b13024-kvmem-qwen4.patch
   ```
3. Run `build_kvmem_qwen4.cmd` (edit `-DCMAKE_CUDA_ARCHITECTURES=120a` to `89` for Ada/RTX 4090 or `90a` for Hopper, and adjust CUDA Toolkit / VS BuildTools paths if needed).

---

## 8. Repository Structure & Credits

```text
.
├── src/adapter/
│   ├── llama-memory-kvmem-hybrid-idx.{h,cpp}   # NEW: qwen4exp hybrid_idx KVMem adapter
│   ├── llama-memory-kvmem.{h,cpp}              # Dispatches qwen4exp, tool-continuation pressure keep, native MTP trim
│   └── ...
├── tools/
│   ├── llama-kvmem-server.cpp                  # --ple/--shard, -ot, -lzm, DFlash2 n_max=7, token-aware PEG, --reasoning auto
│   ├── kvmem-lane-conversations.h              # NEW: Probation/Protected tiering, protected_clock, /slots policy telemetry
│   ├── kvmem-chat-template.h                   # Auto reasoning_effort <-> enable_thinking alignment (zero Jinja conflicts)
│   ├── kvmem-vision.cpp                        # b13024 get_media_marker() compatibility
│   └── llama-kvmem-driver.cpp                  # b13024 common_chat_prompt_part::is_input() + pressure_keep spans
├── kvmem/
│   ├── include/kvmem/content_cache.hpp         # NEW: Probation/Protected + logical-clock GDSF retention scoring & eviction
│   └── ...                                     # Upstream KVMem core (v0.20.poly1)
├── patches/
│   ├── llamacpp-b13024-kvmem-qwen4.patch       # Consolidated KVMem + Qwen4 patch vs llama.cpp b13024
│   └── llamacpp-b13024-converter-fixes.patch   # Upstream b13024 --ple-only & DFlash2 converter fixes
├── launch-scripts/                             # 6 turnkey Windows .bat launchers
├── build_kvmem_qwen4.cmd                       # Reproducible Windows Ninja + CUDA 13.2 build script
└── CMakeLists.txt
```

- Built on [**kvmem/kvmem**](https://github.com/kvmem/kvmem) (`v0.20.poly1`) and [**ggml-org/llama.cpp**](https://github.com/ggml-org/llama.cpp) (`b13024`).
- Retains upstream licensing (`LICENSE`).
