@echo off
REM Full 1M Logical Context + Single-File Q8Dense + DFlash2-Q8_0 + Vision mmproj
REM Verified RTX 5090 (32 GB): ~23.2 GiB peak net VRAM, 249.8 tok/s math / 2.81s Vision OCR
REM Official Qwen4 Thinking Mode defaults: --enable-thinking --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0
REM For Non-thinking Mode, replace --enable-thinking with --no-think and switch to: --temp 0.7 --top-p 0.80 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-penalty 1.0
REM Tip: If host RAM <= 32 GB, omit "-lzm off -ot per_layer_token_embd=CPU" (default -lzm auto streams PLE off NVMe SSD).
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 1048576 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\dflash2-Qwen4-35B-A3B-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --enable-thinking ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 ^
  --host 127.0.0.1 --port 8081
