#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: bash um790pro/recipe/base.sh DOWNLOADS OUTPUT" >&2; exit 2; fi
cd "$(dirname "$0")/../.."
downloads=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
python3 um790pro/recipe/split.py "$downloads" "$out/views"
python3 terminal/tools/iq_pack.py --gguf "$out/views/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --out "$out/viewpack" --compat-bf16
cp "$downloads/tokenizer/chat_template.jinja" "$out/viewpack/tokenizer/chat_template.jinja"
