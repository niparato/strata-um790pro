#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 1 ]; then echo 'usage: bash um790pro/recipe/download.sh OUTPUT' >&2; exit 2; fi
root=$(cd "$(dirname "$0")/../.." && pwd)
mkdir -p "$1/tokenizer" "$1/bf16"
out=$(realpath "$1")
repo=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c
model=https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8
fetch() {
  local url=$1 target=$2 hash=$3
  if [ ! -f "$target" ] || ! echo "$hash  $target" | sha256sum -c --status; then
    curl --fail --location --retry 3 --output "$target.part" "$url"
    echo "$hash  $target.part" | sha256sum -c
    mv "$target.part" "$target"
  fi
  echo "$hash  $target" | sha256sum -c
}
fetch "$repo/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" "$out/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" c70ce391c1a6bb464837e52c5c5648292cb48b7ab38fb01b2238ed0676b97cb8
fetch "$repo/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" "$out/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
fetch "$repo/Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" "$out/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf" f39d36937454185d1b29cd90efba3a00ab83ff99e21dccd63df153948a8909f8
fetch "$repo/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" "$out/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf" 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e
fetch "$repo/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" "$out/mtp-Qwen4-35B-A3B-Q8_0.gguf" 397b01d27efe1fc0f3f53bafb33f9d4f065cb1c22d7e4b5d042823e03b571f89
fetch "$model/tokenizer-compat/tokenizer.json" "$out/tokenizer/tokenizer.json" acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e
fetch "$model/tokenizer-compat/chat_template.jinja" "$out/tokenizer/chat_template.jinja" 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0
fetch "$model/tokenizer-compat/tokenizer_config.json" "$out/tokenizer/tokenizer_config.json" 316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9
head="$out/bf16/output.weight.bin"
sha=a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3
if [ ! -f "$head" ] || ! echo "$sha  $head" | sha256sum -c --status; then
  python3 "$root/um790pro/recipe/fetch_tensor.py" Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8 lm_head.weight "$head.part"
  echo "$sha  $head.part" | sha256sum -c
  mv "$head.part" "$head"
fi
echo "$sha  $head" | sha256sum -c
hf download yasutoshi-lab/qwen3.8-flash-next-self-distillation --repo-type dataset --revision 3eaf695874aac1766fb9b094ce1910eb3f98c03c --local-dir "$out/calibration-dataset"
