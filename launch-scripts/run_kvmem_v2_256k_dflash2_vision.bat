@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM  256K KVMem + Single-File NVFP4 + DFlash2-Q8_0 + Vision mmproj (Main Recommended)
REM  Verified RTX 5090 (32 GB): ~22.5-23.2 GiB net VRAM, 250-269 tok/s math/code, 2.82s Vision OCR
REM
REM  [Quick Tuning Knobs - edit the set lines below to match your hardware]
REM  1) SAMPLING_MODE (Official Qwen4-35B-A3B Best-Practice Parameters):
REM     - auto     : (Recommended) Native per-request auto-switch in llama-kvmem-server:
REM                  Thinking     : temp=1.0, top_p=0.95, top_k=20, min_p=0.05 (via MIN_P knob; trims EN tail bleed in ZH prose; set 0.0 for upstream)
REM                  Non-thinking : temp=0.7, top_p=0.80, top_k=20, min_p=0.05 (via MIN_P knob), presence=1.5, repeat=1.0
REM                  Note: Do NOT hardcode --temp on CLI if you want per-request auto-switch!
REM     - thinking : Force thinking on and lock CLI defaults to Official Thinking preset
REM     - nonthink : Force thinking off and lock CLI defaults to Official Daily/Direct preset
REM  2) PLE_ARGS (19.07 GiB FP8 per_layer_token_embd lookup table):
REM     - Default locks PLE in host RAM (recommended for 48-64 GB+ RAM, ~1% faster)
REM     - On 32 GB RAM machines, clear PLE_ARGS (set "PLE_ARGS=") to stream PLE via -lzm auto from NVMe
REM  3) KVMem GPU Window and Host RAM Pool (Qwen4 has only 10 QSA layers = 10.625 KiB/tok at q8_0):
REM     - KVMEM_BUDGET   : Active GPU KV window (tokens; GPU KV = (BUDGET + RESERVE) * 10.625 KiB).
REM     - KVMEM_RESERVE  : Per-turn decode workspace before mid-turn re-selection (NOT an output cap).
REM     - KVMEM_HOST_MIB : Shared host RAM KV pool (1 full 256K session ~= 2.66 GiB host RAM at q8_0).
REM     - Keep -ctk q8_0 -ctv q8_0 and default --kvmem-block-tokens 32 (no need to degrade V to q5_0 on Qwen4).
REM     - Recommended Manual Tiers (edit the 3 set lines below to match your GPU VRAM & System RAM):
REM       [Tier 1 - Safe Default | 24-32 GB GPU / 32 GB RAM]:
REM         BUDGET=16384  RESERVE=4096   HOST_MIB=16384  (~0.21 GiB GPU KV | ~6x full 256K sessions in RAM)
REM       [Tier 2 - 32 GB RTX 5090 + 64 GB RAM Sweet Spot (Recommended)]:
REM         BUDGET=81920  RESERVE=32768  HOST_MIB=32768  (~1.16 GiB GPU KV, +0.95 GiB VRAM | 80K zero-paging + 32K gen + ~12x 256K in RAM)
REM       [Tier 3 - 32 GB GPU + 96 GB+ RAM Ultra-Wide Window (B+R <= 262144)]:
REM         BUDGET=163840 RESERVE=32768  HOST_MIB=40960  (~1.99 GiB GPU KV, +1.78 GiB VRAM | 160K zero-paging window)
REM  Vision   : Enabled on GPU (mmproj ~861 MiB; avoid --no-mmproj-offload or low --image-max-tokens unless VRAM-starved)
REM  4) Throughput and Safety Defaults:
REM     - -b 4096 -ub 1024 : Faster long-prompt prefill with bounded peak activation VRAM
REM     - -np 1 -n 32768   : Single-slot VRAM guard + 32K default max-tokens safety cap (overridable per request)
REM ============================================================================

set "PORT=8081"
set "HOST=127.0.0.1"
set "SAMPLING_MODE=auto"
set "MIN_P=0.05"
set "PLE_ARGS=-lzm off -ot per_layer_token_embd=CPU"
set "KVMEM_BUDGET=16384"
set "KVMEM_RESERVE=4096"
set "KVMEM_HOST_MIB=16384"

set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

set "SAMPLING_ARGS=--reasoning auto --reasoning-budget -1 --min-p %MIN_P%"
if /i "%SAMPLING_MODE%"=="thinking" (
  set "SAMPLING_ARGS=--reasoning on --reasoning-budget -1 --temp 1.0 --top-p 0.95 --top-k 20 --min-p %MIN_P% --presence-penalty 0.0 --repeat-penalty 1.0"
)
if /i "%SAMPLING_MODE%"=="nonthink" (
  set "SAMPLING_ARGS=--reasoning off --temp 0.7 --top-p 0.80 --top-k 20 --min-p %MIN_P% --presence-penalty 1.5 --repeat-penalty 1.0"
)

title Qwen4-35B-A3B abliterated-Dflash2-1M-KV-Tuned-NVFP4 - 256K KVMem + DFlash2 + Vision (Port %PORT%)
echo ============================================================================
echo  Qwen4-35B-A3B abliterated-Dflash2-1M-KV-Tuned-NVFP4 ^| 256K KVMem + DFlash2 + Vision
echo  Spec    : DFlash2-Q8 (n_max=7, fastest text/code/math)
echo  KVMem   : -c 262144 ^| GPU Budget=%KVMEM_BUDGET% + Reserve=%KVMEM_RESERVE% ^| Host Pool=%KVMEM_HOST_MIB% MiB
echo  Sampling: %SAMPLING_MODE% (Thinking: 1.0/0.95/20/%MIN_P%/p=0.0 ^| Direct: 0.7/0.80/20/%MIN_P%/p=1.5)
echo  URL     : http://%HOST%:%PORT%  (WebUI / OpenAI API)
echo ============================================================================
echo.

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-BF16.gguf" ^
  %PLE_ARGS% -ngl 99 -c 262144 -n 32768 -b 4096 -ub 1024 -np 1 ^
  -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget %KVMEM_BUDGET% --kvmem-gen-reserve %KVMEM_RESERVE% --kvmem-host-mib %KVMEM_HOST_MIB% ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\Qwen4-35B-A3B-speculative-dflash2-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  %SAMPLING_ARGS% --host %HOST% --port %PORT%

echo.
echo [Server exited with code %ERRORLEVEL%]
pause
