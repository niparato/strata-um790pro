#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 2 ]; then echo "usage: bash um790pro/check/unit.sh HEAD_FILE BAN_FILE" >&2; exit 2; fi
root=$(cd "$(dirname "$0")/../.." && pwd)
"$root/build-engine/gdn_780m_test"
"$root/build-engine/head_test" "$1"
"$root/build-engine/moe_front_test"
"$root/build-engine/zh_ban_test" "$2"
STRATA_780M_DENSE56=1 "$root/build-engine/dense56_parity"
