@echo off
REM Full 1M Logical Context + Embedded MTP (n_max=3) + Vision mmproj on RTX 5090 (32 GB VRAM) + >=48 GB RAM
REM Variant 2 (Q8Dense + split FP8 PLE) + KVMem 1M (1,048,576) + Built-in MTP + Vision (48% Vision OCR draft accept)
REM Tip: If system RAM <=32 GB, omit "-lzm off -ot per_layer_token_embd=CPU" (default -lzm auto streams PLE from NVMe SSD).
setlocal
set "MODEL_DIR=%~dp0.."
set "KVMEM_BIN=%MODEL_DIR%\llama-kvmem-server.exe"
if not exist "%KVMEM_BIN%" set "KVMEM_BIN=llama-kvmem-server.exe"

"%KVMEM_BIN%" ^
  -m "%MODEL_DIR%\Qwen4-35B-A3B-Heretic-NVFP4-Q8Dense-NoPLE.gguf" ^
  --ple "%MODEL_DIR%\ple-Qwen4-35B-A3B-Heretic-FP8.gguf" ^
  --mmproj "%MODEL_DIR%\mmproj-Qwen4-35B-A3B-Heretic-BF16.gguf" ^
  -lzm off -ot per_layer_token_embd=CPU ^
  -ngl 99 -c 1048576 -fa on -ctk q8_0 -ctv q8_0 ^
  --kvmem --kvmem-budget 16384 --kvmem-gen-reserve 1024 ^
  --spec-type draft-mtp --spec-draft-n-max 3 --spec-kv-dtype q8_0 --kvmem-mtp-state snapshots ^
  --host 127.0.0.1 --port 8081
