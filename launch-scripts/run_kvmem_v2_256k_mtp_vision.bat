@echo off
REM 256K KVMem + Single-File Q8Dense + Embedded MTP (n_max=3) + Vision mmproj (0 extra draft file)
REM Verified RTX 5090 (32 GB): ~24.3 GiB net VRAM, 193 tok/s math / 171 tok/s prose / 148 tok/s Vision OCR (48.2% accept)
REM Auto Thinking & Dual-Mode Sampling: --reasoning auto (default) auto-enables Qwen4 thinking,
REM syncs reasoning_effort (xhigh/high/low/off/none) with zero Jinja conflicts, and auto-switches
REM official Qwen4 sampling (Thinking: 1.0/0.95/20/0.0 <-> Non-thinking: 0.7/0.80/20/1.5) per request.
REM Tip: If host RAM <= 32 GB, omit "-lzm off -ot per_layer_token_embd=CPU" (default -lzm auto streams PLE off NVMe SSD).
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 262144 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-mtp --spec-draft-n-max 3 --kvmem-mtp-state snapshots ^
  --host 127.0.0.1 --port 8081
