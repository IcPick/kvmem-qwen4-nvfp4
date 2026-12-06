@echo off
REM Full 1M Logical Context Mode on RTX 5090 (32 GB VRAM) + >=48 GB RAM
REM Variant 2 (Q8Dense + split FP8 PLE) + KVMem 1M (1,048,576) + DFlash2-Q8_0
REM Verified RTX 5090: ~21.5 GiB net VRAM, 244 tok/s decode, 203K needle 3/3 100% hit
REM Tip: If your RAM is <=32 GB, replace "-lzm off -ot per_layer_token_embd=CPU" with "-lzm auto" (SSD lazy PLE).
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense-NoPLE.gguf" ^
  --ple "%MODEL_DIR%\ple-Qwen4-35B-A3B-Heretic-FP8.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 1048576 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-dflash ^
  --spec-draft-model "%MODEL_DIR%\dflash2-Qwen4-35B-A3B-Q8_0.gguf" ^
  --spec-draft-n-max 7 ^
  --host 127.0.0.1 --port 8081
