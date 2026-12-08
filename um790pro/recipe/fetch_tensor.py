"""Download one tensor of a sharded safetensors model on Hugging Face, by range requests (standard library only).

  python3 fetch_tensor.py <repo> <revision> <tensor name> <out file>

Writes the tensor's raw bytes (row-major, in its stored dtype) and prints its dtype, shape and sha256. The head step uses it for
lm_head.weight of Qwen/Qwen4-35B-A3B (BF16 [248320, 2048], 1,017,118,720 bytes) instead of downloading the whole 33-shard model."""
import hashlib
import json
import struct
import sys
import urllib.request

repo, rev, name, out = sys.argv[1:5]
base = f"https://huggingface.co/{repo}/resolve/{rev}/"


def get(url, lo=None, hi=None):
    """the whole file, or its bytes lo .. hi - 1"""
    headers = {"User-Agent": "fetch-tensor"}
    if lo is not None:
        headers["Range"] = f"bytes={lo}-{hi - 1}"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
        return r.read()


shard = base + json.loads(get(base + "model.safetensors.index.json"))["weight_map"][name]
size = struct.unpack("<Q", get(shard, 0, 8))[0]          # a safetensors file starts with the length of its JSON header
t = json.loads(get(shard, 8, 8 + size))[name]
lo, hi = (8 + size + x for x in t["data_offsets"])
h = hashlib.sha256()
with open(out, "wb") as f:
    for a in range(lo, hi, 64 << 20):
        b = get(shard, a, min(a + (64 << 20), hi))
        if len(b) != min(a + (64 << 20), hi) - a:
            raise SystemExit(f"short read at byte {a} of {shard}")
        f.write(b)
        h.update(b)
print(name, t["dtype"], t["shape"], hi - lo, "bytes, sha256", h.hexdigest())
