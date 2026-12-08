#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then echo "usage: bash um790pro/recipe/recorder_build.sh OUTPUT" >&2; exit 2; fi
cd "$(dirname "$0")/../.."
mkdir -p "$1"
out=$(realpath "$1")
if [ -e "$out/recorder-source" ]; then echo "recorder-source already exists" >&2; exit 1; fi
cp -a engine "$out/recorder-source"
if [ ! -e "$out/terminal" ]; then ln -s "$(realpath terminal)" "$out/terminal"; fi
python3 um790pro/recipe/recorder_patch.py "$out/recorder-source"
cmake -S "$out/recorder-source" -B "$out/recorder-build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DSTRATA_GEOMETRY=q4_lite -DSTRATA_780M=ON \
  -DSTRATA_ENABLE_HIP=ON -DSTRATA_ENABLE_CUDA=OFF \
  -DCMAKE_HIP_ARCHITECTURES=gfx1103 -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_HIP_COMPILER_ROCM_ROOT=/opt/rocm -DCMAKE_PREFIX_PATH=/opt/rocm \
  "-DCMAKE_HIP_FLAGS=--rocm-path=/opt/rocm --rocm-device-lib-path=/opt/rocm/lib/llvm/amdgcn/bitcode"
ninja -C "$out/recorder-build" -j 12 -k 0 strata
