@echo off
setlocal
chcp 65001 >nul

REM ============================================================================
REM  Stock llama.cpp (b13004+ REQUIRED) High-Speed Mode on RTX 5090 (No KVMem)
REM  Single-File NVFP4 (39.7 GiB, ~21.9-23.0 GiB VRAM) + DFlash2-Q8_0 + Vision
REM
REM  [Quick Tuning Knobs - edit the set lines below to match your hardware]
REM  1) SAMPLING_MODE (Official Qwen4-35B-A3B Best-Practice Parameters):
REM     Unlike llama-kvmem-server, stock llama-server defaults to temp=0.80/top_k=40/min_p=0.05,
REM     so official Qwen4 sampling parameters are explicitly passed below:
REM     - thinking : (Default) Thinking preset (1.0 / 0.95 / top_k=20 / min_p=0.05 [via MIN_P knob; reduces EN tail bleed in ZH; set 0.0 for upstream])
REM     - nonthink : Non-thinking / Daily Direct preset (--reasoning off + 0.7 / 0.80 / top_k=20 / min_p=0.05 / presence=1.5 / repeat=1.0)
REM  2) PLE_ARGS (19.07 GiB FP8 per_layer_token_embd lookup table):
REM     - Default locks PLE in host RAM (recommended for 48-64 GB+ RAM, ~1% faster)
REM     - On 32 GB RAM machines, clear PLE_ARGS (set "PLE_ARGS=") to stream PLE via -lzm auto from NVMe
REM  3) Context and Batch (Qwen4 q8_0 KV is only 10.625 KiB/tok: 32K = ~0.33 GiB, 128K = ~1.33 GiB VRAM):
REM     - CTX_SIZE         : Raise to 65536 or 131072 on 32 GB RTX 5090 for longer pure-VRAM context
REM     - -b 4096 -ub 1024 : Faster long-prompt prefill with bounded peak activation VRAM
REM     - -np 1 -n 32768   : Single-slot VRAM guard + 32K default max-tokens safety cap
REM ============================================================================

set "PORT=8081"
set "HOST=127.0.0.1"
set "CTX_SIZE=32768"
set "SAMPLING_MODE=thinking"
set "MIN_P=0.05"
set "PLE_ARGS=-lzm off -ot per_layer_token_embd=CPU"

set "MODEL_DIR=%~dp0.."
set "LLAMA_BIN=llama-server.exe"

set "SAMPLING_ARGS=--temp 1.0 --top-p 0.95 --top-k 20 --min-p %MIN_P% --presence-penalty 0.0 --repeat-penalty 1.0"
if /i "%SAMPLING_MODE%"=="nonthink" (
  set "SAMPLING_ARGS=--reasoning off --temp 0.7 --top-p 0.80 --top-k 20 --min-p %MIN_P% --presence-penalty 1.5 --repeat-penalty 1.0"
)

title Qwen4-35B-A3B abliterated-Dflash2-1M-KV-Tuned-NVFP4 - Stock llama.cpp DFlash2 + Vision (Port %PORT%)
echo ============================================================================
echo  Qwen4-35B-A3B abliterated-Dflash2-1M-KV-Tuned-NVFP4 ^| Stock llama.cpp High-Speed Mode
echo  Spec    : DFlash2-Q8 (n_max=7) + Vision mmproj ^| Context=%CTX_SIZE% (VRAM KV q8_0)
echo  Sampling: %SAMPLING_MODE% (Thinking: 1.0/0.95/20/%MIN_P%/p=0.0 ^| Direct: 0.7/0.80/20/%MIN_P%/p=1.5)
echo  URL     : http://%HOST%:%PORT%  (WebUI / OpenAI API)
echo ============================================================================
echo.

"%LLAMA_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-abliterated-Dflash2-1M-KV-Tuned-NVFP4.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-BF16.gguf" ^
  %PLE_ARGS% -ngl 99 -c %CTX_SIZE% -n 32768 -b 4096 -ub 1024 -np 1 ^
  -fa on -ctk q8_0 -ctv q8_0 ^
  --spec-type draft-dflash2 ^
  --spec-draft-model "%MODEL_DIR%\Qwen4-35B-A3B-speculative-dflash2-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  %SAMPLING_ARGS% --host %HOST% --port %PORT%

echo.
echo [Server exited with code %ERRORLEVEL%]
pause
