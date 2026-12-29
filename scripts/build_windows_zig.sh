#!/bin/sh
# Cross-compile 64-bit Windows barq.dll, barq.lib, and barq.exe with runtime AVX2/SSE2 dispatch.
# Needs zig on PATH or pip install ziglang
set -eu
cd "$(dirname "$0")/.."
mkdir -p build/windows
if command -v zig >/dev/null 2>&1; then
  ZIG_CXX="zig c++"
else
  ZIG_CXX="python3 -m ziglang c++"
fi
BASE_FLAGS="-target x86_64-windows-gnu -O3 -std=c++17 -DBARQ_RUNTIME_AVX2=1 -fno-rtti -ffunction-sections -fdata-sections -fvisibility=hidden -fvisibility-inlines-hidden -Icpp/include"
$ZIG_CXX $BASE_FLAGS -DTASHKEEL_EXPORTS -DBARQ_EXPORTS -c cpp/src/diacritizer.cpp -o build/windows/diacritizer.obj
$ZIG_CXX $BASE_FLAGS -march=x86_64_v3 -DTASHKEEL_EXPORTS -DBARQ_EXPORTS -c cpp/src/neural_irab_avx2.cpp -o build/windows/neural_irab_avx2.obj
$ZIG_CXX -target x86_64-windows-gnu -O3 -std=c++17 -DBARQ_RUNTIME_AVX2=1 -fno-rtti -shared \
  -DTASHKEEL_EXPORTS -DBARQ_EXPORTS -Icpp/include build/windows/diacritizer.obj build/windows/neural_irab_avx2.obj cpp/src/c_api.cpp \
  -Wl,--out-implib,build/windows/barq.lib -Wl,--gc-sections -Wl,-s -o build/windows/barq.dll
$ZIG_CXX -target x86_64-windows-gnu -O3 -std=c++17 -DBARQ_RUNTIME_AVX2=1 -fno-rtti \
  -Icpp/include build/windows/diacritizer.obj build/windows/neural_irab_avx2.obj cpp/src/cli.cpp \
  -Wl,--gc-sections -Wl,-s -o build/windows/barq.exe
echo "Built Windows: build/windows/barq.dll, barq.lib, barq.exe"
