@echo off
cd /d C:\q4work
call "C:\Program Files (x86)\Microsoft Visual Studio\18\BuildTools\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 exit /b 1
set SRC=C:\q4work\kvmem-qwen4
set BUILD=C:\q4work\kvmem-qwen4\build-llamacpp
echo === CONFIGURE KVMem Qwen4 (llama.cpp b13024 / sm_120a / CUDA 13.2) ===
"C:\Program Files\CMake\bin\cmake.exe" -S "%SRC%" -B "%BUILD%" -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DKVMEM_BUILD_LLAMA=ON ^
  -DGGML_CUDA=ON ^
  -DGGML_CUDA_FA_QUANTS=all ^
  -DBUILD_SHARED_LIBS=OFF ^
  -DCMAKE_CUDA_ARCHITECTURES=120a ^
  -DCMAKE_CUDA_COMPILER="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2\bin\nvcc.exe" ^
  -DCUDAToolkit_ROOT="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.2" ^
  -DLLAMA_BUILD_TESTS=OFF ^
  -DLLAMA_BUILD_EXAMPLES=OFF
if errorlevel 1 exit /b 2
echo === BUILD llama-kvmem-server + llama-kvmem-cli ===
"C:\Program Files\CMake\bin\cmake.exe" --build "%BUILD%" --parallel 16 --target llama-kvmem-server llama-kvmem-cli
exit /b %errorlevel%
