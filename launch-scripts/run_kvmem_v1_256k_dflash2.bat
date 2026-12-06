@echo off
REM Lossless Single-File Variant 1 (BF16Dense + Embedded FP8 PLE) + KVMem 256K + DFlash2-Q8_0
REM Verified RTX 5090: ~23.6 GiB net VRAM, 209 tok/s decode
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-BF16Dense.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 262144 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\dflash2-Qwen4-35B-A3B-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --host 127.0.0.1 --port 8081
