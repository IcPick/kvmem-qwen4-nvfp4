# KVMem for Qwen4 NVFP4 GGUF + DFlash2 (`llama.cpp b13024` / Blackwell `sm_120a`)

Patched & pre-compiled [**KVMem**](https://github.com/kvmem/kvmem) (`v0.20.poly1`) upgraded to **`llama.cpp b13024`** with native **`qwen4exp` (`llama_memory_kvmem_hybrid_idx`)**, **Blackwell NVFP4 `.scale` GGUF**, **split FP8 PLE (`--ple` / `-ot` / `-lzm`)**, **DFlash2 speculative decoding**, and **Qwen4-VL Vision (`--mmproj`)** all running simultaneously on a single **32 GB RTX 5090**.

本项目将上游 `KVMem v0.20.poly1` 的 `llama.cpp` 后端升级至 **`b13024`** 并补齐了 `qwen4exp` 的 `llama_memory_kvmem_hybrid_idx` 适配器，填补了上游 PolyStrata 后端不支持 NVFP4 GGUF 与外挂 DFlash2 的空白；同时提供 **Windows x64 CUDA 13.2 (`sm_120a`) 预编译包** 与 **完整可复现源码/补丁**，开箱即用。

---

## Why This Repo Exists / 解决了什么问题

Upstream `KVMem v0.20.poly1` supports Qwen4 via PolyStrata (conventional GGUFs only; blocks `--spec-type draft-dflash`), while its `llama.cpp` backend lagged behind `b13024` (missing `qwen4exp`, companion `.scale` NVFP4, split `--ple`, and DFlash2).

This build bridges everything in one binary (`llama-kvmem-server.exe`):
1. **New `llama_memory_kvmem_hybrid_idx` adapter** (`src/adapter/llama-memory-kvmem-hybrid-idx.{h,cpp}`):
   - Subclasses `llama_memory_hybrid_idx` with `filter_idx = nullptr` so `qwen4exp.cpp`'s `static_cast<const llama_memory_hybrid_idx_context *>` succeeds cleanly and falls back to dense attention over KVMem's selected GPU working set (zero `kpool` slot-remap conflict).
   - Preserves all 30 GDN recurrent layers + PLE `conv1d` states (`get_p_l(il)`) in `llama_memory_recurrent` with native `b13024` `cparams.rs_replay` rollback.
   - Injects KVMem Q/K/V capture hooks (`kvmem_capture_q/k/v`) into `src/models/qwen4exp.cpp` on all 10 full-attention layers.
2. **Added Qwen4 memory-management CLI flags to `llama-kvmem-server`**:
   - `--ple, --shard PATH,...` (multi-shard split FP8 PLE loading via `common_model_load`)
   - `-ot, --override-tensor PATTERN=BUFT,...` (e.g., `-ot per_layer_token_embd=CPU` for RAM-resident PLE)
   - `-lzm, --lazy-mode on|off|auto` (toggle NVMe on-demand lazy PLE vs RAM-resident PLE)
   - Auto-disables legacy Qwen3.5 `ReplaySSM` `n_max<=5` guard when using `--spec-type draft-dflash` (unlocks `n_max=7` for Qwen4 `block_size=8` DFlash2).
3. **Fixed 2 subtle `b13024` integration bugs in KVMem**:
   - **DFlash2 device-feature `logical_pos` bug** (`backends/llamacpp/common/speculative.cpp`): `b13024`'s new GPU-direct `use_dev_features` path (`add_embd_row`) forgot to copy `logical_pos`, breaking `llama_kvmem_remove_logical` on multimodal M-RoPE turns. Fixed cleanly.
   - **Vision media marker mismatch** (`backends/llamacpp/tools/server/server-common.cpp`): `oaicompat_chat_process_media` called `get_media_marker(false)` (per-call random marker) while `kvmem-vision.cpp` used `get_media_marker(true)`. Aligned to global marker so Vision OCR works seamlessly alongside KVMem + DFlash2.
4. **Bonus upstream `llama.cpp b13024` converter bug fixes** (`patches/llamacpp-b13024-converter-fixes.patch`):
   - Fixed `--ple-only` dropping `per_layer_token_embd.scale` (`0.00512695`).
   - Fixed `DFlash2` conversion crashing on `Qwen4ExpTextModel.set_vocab` `super()` & missing `pre=qwen4`.

---

## Verified RTX 5090 (32 GB, `sm_120a`) Results

Tested with `Qwen4-35B-A3B-Heretic-NVFP4` GGUFs (`-fa on -ctk q8_0 -ctv q8_0 --kvmem-budget 16384`):

| Scenario | Logical `-c` | Prompt Tokens | Peak Net VRAM | Prefill `pp` | Decode `tg` | Verification |
|---|---:|---:|---:|---:|---:|---|
| V2 + `ple-FP8` + Vision (83K 3-Needle, 5.1× GPU window) | 262,144 | 83,225 | +21.8 GiB | 4,311.7 tok/s | 98.8 / 127.7 (T2) | **3/3 verbatim hit**, `stage_in=240`, T2 cache hit **83,225/83,384** (3.31s) |
| **V2 + `ple-FP8` + `DFlash2-Q8_0` + Vision (5-Way Stack)** | 262,144 | 92–2,114 | **+23.2 GiB** | 994.4 tok/s | **269.2** (Math) / 127.9 (Vis) | Math ✅ Tool ✅ EN/ZH ✅ Vision OCR ✅ (3.01s; 13.6% pixel accept) |
| **V2 + `ple-FP8` + Embedded `MTP` (`n_max=3`) + Vision** | 262,144 | 92–2,114 | +24.3 GiB | 994.3 tok/s | 193.3 (Math) / **148.1** (Vis) | Math ✅ Tool ✅ EN/ZH ✅ Vision OCR ✅ (2.81s; **48.2% pixel accept!**) |
| **V2 + `ple-FP8` + `DFlash2-Q8_0` (203K 3-Needle, 12.4× GPU window)** | **524,288** | **202,868** | **+22.1 GiB** | **5,941.0 tok/s** (34.1s) | **171.0 (T1) / 209.4 (T2)** | **3/3 verbatim hit @ 20K/101K/178K**, T2 cache hit **202,867/203,041** (2.25s), math ✅ |
| **V2 + `ple-FP8` + `DFlash2-Q8_0` (Full 1M Context)** | **1,048,576** | 96 | **+21.9 GiB** | 788.3 tok/s | **244.6 tok/s** | Full 1M logical context initialized & verified ✅ |
| V1 (`BF16Dense`) + `DFlash2-Q8_0` | 262,144 | 96 | +23.9 GiB | 890.5 tok/s | 209.5 tok/s | Math ✅ Tool ✅ EN/ZH ✅ |

---

## Pre-compiled Windows Release (`sm_120a` Blackwell)

Download **`kvmem-qwen4-win-x64-cu132-sm120a.zip`** from the [Releases](../../releases) page:
- Contains `llama-kvmem-server.exe`, `llama-kvmem-cli.exe`, turnkey `launch-scripts/*.bat`, and `SHA256SUMS.txt`.
- **Prerequisites**:
  - NVIDIA Blackwell GPU (`sm_120a`: RTX 5090 / RTX 5080 / RTX PRO 6000 Blackwell) + recent NVIDIA Driver
  - **CUDA 13.2 Runtime** (`cublas64_13.dll`, `cublasLt64_13.dll` in `PATH` or beside the `.exe`)
  - Visual C++ 2022/2026 x64 Redistributable

---

## Build From Source (Windows / Any CUDA Arch)

1. Clone this repository and place clean `llama.cpp` tag `b13024` under `backends/llamacpp/`:
   ```bash
   git clone --depth 1 --branch b13024 https://github.com/ggml-org/llama.cpp.git backends/llamacpp
   ```
2. Apply our consolidated `b13024` KVMem + Qwen4 patch:
   ```bash
   git -C backends/llamacpp apply ../../patches/llamacpp-b13024-kvmem-qwen4.patch
   ```
3. Run `build_kvmem_qwen4.cmd` (edit `-DCMAKE_CUDA_ARCHITECTURES=120a` to e.g. `89` for RTX 4090 or `90a` for Hopper, and adjust CUDA Toolkit / VS BuildTools paths as needed).

---

## Repository Structure

```text
.
├── src/adapter/
│   ├── llama-memory-kvmem-hybrid-idx.h      # NEW: qwen4exp hybrid_idx KVMem adapter
│   ├── llama-memory-kvmem-hybrid-idx.cpp    # NEW: qwen4exp hybrid_idx KVMem adapter
│   ├── llama-memory-kvmem.{h,cpp}           # Dispatches LLM_ARCH_QWEN4EXP -> hybrid_idx
│   └── ...
├── tools/
│   ├── llama-kvmem-server.cpp               # Added --ple/--shard, -ot, -lzm, DFlash2 n_max=7
│   ├── kvmem-vision.cpp                     # b13024 get_media_marker() compatibility
│   └── llama-kvmem-driver.cpp               # b13024 common_chat_prompt_part::is_input()
├── kvmem/                                   # Upstream KVMem core (v0.20.poly1)
├── patches/
│   ├── llamacpp-b13024-kvmem-qwen4.patch    # Consolidated patch vs llama.cpp b13024
│   └── llamacpp-b13024-converter-fixes.patch# Upstream b13024 DFlash2 & --ple-only fixes
├── launch-scripts/                          # Turnkey Windows .bat launchers
├── build_kvmem_qwen4.cmd                    # Reproducible Windows Ninja + CUDA 13.2 build script
└── CMakeLists.txt
```

## Upstream Credits & License

- Built on [**kvmem/kvmem**](https://github.com/kvmem/kvmem) (`v0.20.poly1`) and [**ggml-org/llama.cpp**](https://github.com/ggml-org/llama.cpp) (`b13024`).
- Retains upstream licensing (`LICENSE`).
