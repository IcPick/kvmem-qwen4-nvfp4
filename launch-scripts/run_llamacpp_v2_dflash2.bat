@echo off
REM Stock llama.cpp (>= b13004 / 2026-12-04 REQUIRED) High-Speed Mode on RTX 5090
REM Single-File NVFP4 (39.7 GiB, ~21.9-23.0 GiB VRAM) + DFlash2-Q8_0 + Vision mmproj
REM Official Qwen4 Thinking Mode defaults: --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0
REM For Non-thinking Mode, add --reasoning off and switch to: --temp 0.7 --top-p 0.80 --top-k 20 --min-p 0.0 --presence-penalty 1.5 --repeat-penalty 1.0
REM Tip: If host RAM <= 32 GB, omit "-lzm off -ot per_layer_token_embd=CPU" (default -lzm auto streams PLE off NVMe SSD).
setlocal
set "MODEL_DIR=%~dp0.."
set "LLAMA_BIN=llama-server.exe"

"%LLAMA_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Direct-abliterated-NVFP4.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 ^
  --spec-type draft-dflash2 ^
  --spec-draft-model "%MODEL_DIR%\Qwen4-35B-A3B-speculative-dflash2-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0 ^
  --host 127.0.0.1 --port 8081
