@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM  Full 1M Logical Context + Single-File NVFP4 + DFlash2-Q8_0 + Vision mmproj
REM  Verified RTX 5090 (32 GB): ~23.2 GiB peak net VRAM, 249.8 tok/s math / 2.81s Vision OCR
REM
REM  [Quick Tuning Knobs - edit the set lines below to match your hardware]
REM  1) SAMPLING_MODE (Official Qwen4-35B-A3B Best-Practice Parameters):
REM     - auto     : (Recommended) Native per-request auto-switch in llama-kvmem-server:
REM                  Thinking     : temp=1.0, top_p=0.95, top_k=20, min_p=0.05 (via MIN_P knob; trims EN tail bleed in ZH prose; set 0.0 for upstream)
REM                  Non-thinking : temp=0.7, top_p=0.80, top_k=20, min_p=0.05 (via MIN_P knob), presence=1.5, repeat=1.0
REM                  Note: Do NOT hardcode --temp on CLI if you want per-request auto-switch!
REM     - thinking : Force thinking on and lock CLI defaults to Official Thinking preset
REM     - nonthink : Force thinking off and lock CLI defaults to Official Daily/Direct preset
REM  2) PLE_ARGS (19.53 GiB FP8 per_layer_token_embd lookup table):
REM     - Default locks PLE in host RAM (recommended for 48-64 GB+ RAM, ~1% faster)
REM     - On 32 GB RAM machines, clear PLE_ARGS (set "PLE_ARGS=") to stream PLE via -lzm auto from NVMe
REM  3) KVMem GPU Window and Host RAM Pool (Qwen4 has only 10 QSA layers = 10.625 KiB/tok at q8_0):
REM     - KVMEM_BUDGET   : Active GPU KV window (16384 = ~170 MiB VRAM). On 32 GB RTX 5090 with spare VRAM,
REM                        you can raise this to 65536 (~0.66 GiB) or 163840 (~1.66 GiB) to reduce paging.
REM     - KVMEM_RESERVE  : Per-turn generation headroom before re-selection (4096 = ~43 MiB; raise to 16384-32768
REM                        for very long single-turn essays/code when using a large KVMEM_BUDGET).
REM     - KVMEM_HOST_MIB : Shared host RAM KV pool (1 full 1M session uses ~10.63 GiB host RAM (q8_0 KV); raise to 32768-40960 on 64-96 GB RAM for multiple 1M sessions).
REM     - Keep -ctk q8_0 -ctv q8_0 and default --kvmem-block-tokens 32 (no need to degrade V to q5_0 on Qwen4).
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

title Qwen4-35B-A3B Direct-Thinking-NVFP4 - 1M KVMem + DFlash2 + Vision (Port %PORT%)
echo ============================================================================
echo  Qwen4-35B-A3B Direct-Thinking-NVFP4 ^| 1M KVMem + DFlash2 + Vision
echo  Spec    : DFlash2-Q8 (n_max=7, fastest text/code/math)
echo  KVMem   : -c 1048576 ^| GPU Budget=%KVMEM_BUDGET% + Reserve=%KVMEM_RESERVE% ^| Host Pool=%KVMEM_HOST_MIB% MiB
echo  Sampling: %SAMPLING_MODE% (Thinking: 1.0/0.95/20/%MIN_P%/p=0.0 ^| Direct: 0.7/0.80/20/%MIN_P%/p=1.5)
echo  URL     : http://%HOST%:%PORT%  (WebUI / OpenAI API)
echo ============================================================================
echo.

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Direct-Thinking-NVFP4.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-BF16.gguf" ^
  %PLE_ARGS% -ngl 99 -c 1048576 -n 32768 -b 4096 -ub 1024 -np 1 ^
  -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget %KVMEM_BUDGET% --kvmem-gen-reserve %KVMEM_RESERVE% --kvmem-host-mib %KVMEM_HOST_MIB% ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\Qwen4-35B-A3B-speculative-dflash2-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  %SAMPLING_ARGS% --host %HOST% --port %PORT%

echo.
echo [Server exited with code %ERRORLEVEL%]
pause
