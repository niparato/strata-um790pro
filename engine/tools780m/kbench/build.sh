#!/usr/bin/env bash
# Builds <engine>/build-kbench/kbench in the ROCm container: the bench, every file in variants/, and one shared library with
# the engine's own decode kernels, linked from the object files of a finished engine build (nothing of the engine is compiled
# again). Only what changed is compiled. From the main PC:
#   tools/kdev.sh sync <name> <worktree>/engine
#   tools/kdev.sh run  <name> 'tools780m/kbench/build.sh && build-kbench/kbench --cases qkv --variants mine 2>/dev/null'
#   SRC="src/kernels/cuda/native_mmvq.cu" ./build.sh    compile these engine files from this tree instead of using the built ones
#   ENGINE_BUILD=/path ./build.sh                       another engine build (default ../../build-engine)
#   ISA="variants/mine.cu" ./build.sh                   also the assembly, with registers and code size of every kernel
set -euo pipefail
cd "$(dirname "$0")"
here=$PWD
engine=$(cd ../.. && pwd)
out=${OUT:-$engine/build-kbench}
if [ -z "${ENGINE_BUILD:-}" ]; then
  (cd "$engine/.." && bash um790pro/build.sh)
fi
lib=${ENGINE_BUILD:-$engine/../build-engine}
rocm=${ROCM:-/opt/rocm}
cxx=$rocm/lib/llvm/bin/clang++
mkdir -p "$out"

# the flags of the engine's own files (ninja -C build-780m -t commands strata_kernels)
common=(-O3 -DNDEBUG -std=c++20 -fPIC -Wall -Wextra -Wno-missing-designated-field-initializers -DSTRATA_HAVE_DFLASH2=1 '-DSTRATA_HIP_ARCHS="gfx1103"'
  -DSTRATA_NATIVE_EXPERTS=1 -DSTRATA_OWN_CPU_QUANT=1 -DSTRATA_Q6K_EXPERTS=1 -DSTRATA_USE_HIP=1 -DSTRATA_VERIFY_MAX_T=16 '-DSTRATA_VERSION="kbench"'
  -DSTRATA_WMMA_GFX11=1 -DUSE_PROF_API=1 -D__HIP_PLATFORM_AMD__=1 -D__HIP_ROCclr__=1 -I"$engine/third_party/ggml" -I"$engine/include"
  -I"$engine/third_party/strata-ggml/ggml/include" -I"$engine/include/strata/hip_compat" -include "$engine/include/strata/hip_compat/cuda_runtime.h")
hip=(-x hip --offload-arch=gfx1103 --rocm-path="$rocm" --rocm-device-lib-path="$rocm/lib/llvm/amdgcn/bitcode")
read -ra extra <<< "${HIPFLAGS:-}"; hip+=("${extra[@]}")   # e.g. HIPFLAGS=-Rpass-analysis=kernel-resource-usage
host=(-x c++ -march=native -isystem "$rocm/include")

jobs=() ; bench=() ; engine_objs=()
# what an object was made of: the command and the contents of every file of this tree it read (not their times: a sync
# brings the times of another machine)
key() { { echo "$cmd"; grep -o "$engine/[^ :]*" "$1.d" | grep -v "^$out/" | sort -u | xargs cat; } 2>/dev/null | sha256sum; }
compile() {   # compile <source> <object> <flags...>
  local src=$1 obj=$2; shift 2
  local cmd="$cxx ${common[*]} $*"
  if [ -f "$obj" ] && [ "$(key "$obj")" = "$(cat "$obj.key" 2>/dev/null)" ]; then return 0; fi
  echo "compile ${src#"$engine"/}"
  ( "$cxx" "${common[@]}" "$@" -MD -MF "$obj.d" -c "$src" -o "$obj" && key "$obj" > "$obj.key" ) &
  jobs+=($!)
}
for f in kbench.cpp variants/*.cpp; do o=$out/$(basename "$f").o; compile "$here/$f" "$o" "${host[@]}"; bench+=("$o"); done
# a variant's own flags: a line "// kbench flags: ..."
own() { sed -n 's|^// kbench flags: ||p' "$1"; }
for f in roof.cu variants/*.cu; do o=$out/$(basename "$f").o; compile "$here/$f" "$o" "${hip[@]}" $(own "$f"); bench+=("$o"); done
compile "$here/strata_api.cpp" "$out/strata_api.o" "${host[@]}"
for f in ${SRC:-}; do o=$out/engine.$(basename "$f").o; compile "$engine/$f" "$o" "${hip[@]}"; engine_objs+=("$o"); done
for j in "${jobs[@]}"; do wait "$j"; done
for f in ${ISA:-}; do   # the assembly of a variant in build-kbench/<file>.s, and one line a kernel: registers, spills, code bytes
  s=$out/$(basename "$f").s
  "$cxx" "${common[@]}" "${hip[@]}" $(own "$f") --cuda-device-only -S "$here/$f" -o "$s"
  paste <(sed -n 's/^; codeLenInByte = //p' "$s") <(awk '/^ +\.name: +_Z/ {n = $2} /\.(sgpr_count|sgpr_spill_count|vgpr_count|vgpr_spill_count):/ {v[$1] = $2}
    /\.wavefront_size:/ {print "vgpr " v[".vgpr_count:"] " spilled " v[".vgpr_spill_count:"] ", sgpr " v[".sgpr_count:"] " spilled " v[".sgpr_spill_count:"] "  " n}' "$s")
done

"$cxx" -shared -o "$out/libkb_strata.so" "$out/strata_api.o" "${engine_objs[@]}" -Wl,--start-group "$lib"/libstrata_kernels.a "$lib"/libstrata_core.a "$lib"/libstrata_kernels_cpu.a \
  -Wl,--end-group -Wl,-Bsymbolic -Wl,--exclude-libs,ALL -Wl,-z,defs -L"$rocm/lib" -lamdhip64 -ldl -lpthread -Wl,-rpath,"$rocm/lib"
"$cxx" -o "$out/kbench" "${bench[@]}" -L"$rocm/lib" -lamdhip64 -ldl -lpthread -Wl,-rpath,"$rocm/lib"
echo "built $out/kbench (engine kernels from $lib${SRC:+, $SRC from this tree})"
