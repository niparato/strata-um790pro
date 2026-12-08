#!/usr/bin/env bash
set -euo pipefail
if (( $# != 2 )); then echo "usage: $0 DOWNLOADS OUTPUT" >&2; exit 2; fi
downloads=$(realpath "$1"); mkdir -p "$2"; out=$(realpath "$2")
root=$(cd "$(dirname "$0")/../.." && pwd); cd "$root"
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
bash um790pro/recipe/base.sh "$downloads" "$out"
bash um790pro/recipe/auxiliary.sh "$downloads" "$out"
python3 um790pro/recipe/calibration/make_calibration_set.py --dataset "$downloads/calibration-dataset" --tokenizer "$out/viewpack/tokenizer" --out "$out/calibration"
bash um790pro/recipe/recorder_build.sh "$out"
python3 um790pro/recipe/record_experts.py "$out" "$out/calibration/train" "$out/expert-recordings"
python3 um790pro/recipe/dense_hessians.py "$out" "$out/calibration/train" "$out/hessians"
for layer in $(seq 0 39); do python3 um790pro/recipe/experts.py "$downloads" "$out" "$layer"; done
python3 um790pro/recipe/assemble_experts.py "$out"
python3 um790pro/recipe/dense.py "$downloads" "$out" "$out/overlays"
python3 um790pro/recipe/champion_pack.py "$out"
python3 um790pro/recipe/head.py "$downloads" "$out"
python3 um790pro/recipe/quality_ref.py "$downloads" "$out"
