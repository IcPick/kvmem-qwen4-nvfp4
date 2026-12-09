@echo off
REM Full 1M Logical Context + Single-File NVFP4 + DFlash2-Q8_0 + Vision mmproj
REM Verified RTX 5090 (32 GB): ~23.2 GiB peak net VRAM, 249.8 tok/s math / 2.81s Vision OCR
REM Auto Thinking & Dual-Mode Sampling: --reasoning auto (default) auto-enables Qwen4 thinking,
REM syncs reasoning_effort (xhigh/high/low/off/none) with zero Jinja conflicts, and auto-switches
REM official Qwen4 sampling (Thinking: 1.0/0.95/20/0.0 <-> Non-thinking: 0.7/0.80/20/1.5) per request.
REM Tip: If host RAM <= 32 GB, omit "-lzm off -ot per_layer_token_embd=CPU" (default -lzm auto streams PLE off NVMe SSD).
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Direct-abliterated-NVFP4.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 1048576 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\Qwen4-35B-A3B-speculative-dflash2-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --host 127.0.0.1 --port 8081
