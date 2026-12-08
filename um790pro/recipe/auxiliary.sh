#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: bash um790pro/recipe/auxiliary.sh DOWNLOADS OUTPUT" >&2; exit 2; fi
cd "$(dirname "$0")/../.."
downloads=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
python3 um790pro/recipe/profile.py "$out/profile.bin"
python3 um790pro/recipe/mtp.py "$downloads/mtp-Qwen4-35B-A3B-Q8_0.gguf" "$out/mtp"
python3 engine/tools780m/make_zh_ban.py "$downloads/tokenizer/tokenizer.json" "$out/zh_ban.bin" 248320
