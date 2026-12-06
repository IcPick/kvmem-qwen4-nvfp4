@echo off
REM Vision-Heavy / Zero-Extra-Draft Mode on RTX 5090 (32 GB VRAM) + >=32 GB RAM
REM Variant 2 (Q8Dense + split FP8 PLE) + KVMem 256K + Embedded MTP (n_max=3) + Vision mmproj
REM Verified RTX 5090: ~23.5 GiB net VRAM, 193 tok/s math / 171 tok/s prose / 148 tok/s Vision OCR (48.2% accept!)
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense-NoPLE.gguf" ^
  --ple "%MODEL_DIR%\ple-Qwen4-35B-A3B-Heretic-FP8.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 262144 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-mtp --spec-draft-n-max 3 --kvmem-mtp-state snapshots ^
  --host 127.0.0.1 --port 8081
