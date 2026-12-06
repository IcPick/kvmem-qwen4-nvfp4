@echo off
REM Stock llama.cpp (>= b13004 / 2026-12-04 REQUIRED) High-Speed Mode on RTX 5090
REM Single-File Q8Dense (39.7 GiB, ~21.9-23.0 GiB VRAM) + DFlash2-Q8_0 + Vision mmproj
setlocal
set "MODEL_DIR=%~dp0.."
set "LLAMA_BIN=llama-server.exe"

"%LLAMA_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 32768 -np 1 -fa on -ctk q8_0 -ctv q8_0 ^
  --spec-type draft-dflash2 ^
  --spec-draft-model "%MODEL_DIR%\dflash2-Qwen4-35B-A3B-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --host 127.0.0.1 --port 8081
