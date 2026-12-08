#!/usr/bin/env python3
"""Record calibration inputs and routing probabilities using the base UD pack."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import numpy as np

if len(sys.argv) != 4:
    raise SystemExit('usage: record_experts.py MODEL CALIBRATION_TRAIN OUTPUT')
model, source, out = (Path(p).resolve() for p in sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()):
    raise RuntimeError('refusing to append to existing recordings')
# Original run: 210k requested rows, plus a final document and 2 GiB margin.
if shutil.disk_usage(out).free <= (210000 + 4096) * 166400 + 2 * (1 << 30):
    raise RuntimeError('insufficient space for expert recordings')
for name, expected in {
    'tokens.i32': '32042afea3dc94df4b53c1516011c0c87c8c1d02f3b730f24a2d6c288711aa98',
    'documents.i64': '039c66ffb13729c13686c47146e0aeb1e80f0c8bd636969e404c2389969eb0eb',
    'assistant.u8': '8afdd3ed33539db3f6f161a0d36373584df583f2fef6715ac8bc750b9b073e69',
    'kinds.json': 'd308f4ca57330852f5c251da3b4ce2a9c9bcc2b96fcaed7e825310e435fa0bba',
}.items():
    h = hashlib.sha256()
    with (source / name).open('rb') as f:
        while b := f.read(16 << 20): h.update(b)
    if h.hexdigest() != expected: raise RuntimeError('calibration SHA-256 mismatch: ' + name)
ids = np.memmap(source / 'tokens.i32', '<i4', 'r')
docs = np.fromfile(source / 'documents.i64', '<i8')
assert docs[0] == 0 and docs[-1] == len(ids) and np.all(np.diff(docs) > 0)
train = [i for i in range(len(docs)-1) if i % 32 != 0 and docs[i+1]-docs[i] >= 32]
(out / 'heldout-documents.json').write_text(json.dumps([i for i in range(len(docs)-1) if i % 32 == 0]) + '\n')
args = [str(model/'recorder-build/strata'), '--pack', str(model/'viewpack'), '--native', str(model/'views/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'), '--mmap-experts', '--expert-cache', '10240', '--expert-profile', str(model/'profile.bin'), '--prefill', 'auto', '--spec', '2', '--lookup-chain', '0', '--suffix-draft', '0', '--max-context', '8192', '--kv', 'int8', '--kv-resident', '8192', '--vram-reserve-mib', '700', '--pool-workers', '2', '--conversation-cache-mib', '0', '--serve']
env = {**os.environ, 'STRATA_ARENA_RAM_WAIT_S':'0', 'STRATA_IO_PREFETCH':'0', 'STRATA_DUMP_MOE_INPUT':str(out/'moe'), 'STRATA_DUMP_MOE_LAYER':'every'}
have = 0
t0 = time.perf_counter()
with (out/'engine.log').open('w') as err, (out/'documents.jsonl').open('w') as record:
    p = subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True)
    try:
        for line in p.stdout:
            if line.startswith('READY'): break
        else: raise RuntimeError('engine did not become READY: ' + (out/'engine.log').read_text(errors='replace')[-4000:])
        for at, i in enumerate(train):
            if have >= 210000: break
            x = ids[docs[i]:min(docs[i+1], docs[i]+4096)]
            assert (x >= 0).all() and (x < 248320).all()
            p.stdin.write('GEN 1 ckpt=0 ' + ','.join(map(str, x)) + '\n'); p.stdin.flush()
            for line in p.stdout:
                if line.startswith('ERR'): raise RuntimeError(line)
                if line.startswith('DONE'): break
            else: raise RuntimeError('engine ended during document ' + str(i))
            have += len(x)
            record.write(json.dumps(dict(document=i, start=int(docs[i]), tokens=len(x))) + '\n'); record.flush()
            if at % 20 == 0: print('experts', at+1, 'documents', have, 'tokens', round(time.perf_counter()-t0, 1), 'seconds', flush=True)
        assert have >= 210000
        p.stdin.write('QUIT\n'); p.stdin.flush(); assert p.wait(60) == 0
    finally:
        if p.poll() is None: p.kill(); p.wait()
counts = []
for layer in range(40):
    path = out/f'moe.L{layer}'; rows = 0
    with path.open('rb') as f:
        while h := f.read(24):
            assert len(h) == 24
            T, n, k = struct.unpack('<3q', h); assert n == 2048 and k == 8 and T > 0
            f.seek(T*(2*n+4*k), 1); rows += T
        assert f.tell() == path.stat().st_size
    counts.append(rows); prows = 0
    with (out/f'moe.L{layer}.probs').open('rb') as f:
        while h := f.read(24):
            T, k, kind = struct.unpack('<3q', h); assert k == 8 and kind == 2 and T > 0
            q = np.frombuffer(f.read(T*k*4), '<f4').reshape(T, k)
            assert np.isfinite(q).all() and (q >= 0).all() and (q.sum(1) > 0).all()
            prows += T
    assert prows == rows and rows >= 200000
inv = []
for path in sorted(out.iterdir()):
    assert path.is_file() and path.stat().st_size < 4*(1<<30)
    h = hashlib.sha256()
    with path.open('rb') as f:
        while b := f.read(16<<20): h.update(b)
    inv.append(dict(path=path.name, bytes=path.stat().st_size, sha256=h.hexdigest()))
(out/'inventory.json').write_text(json.dumps(dict(requested=have, expert_rows=counts, files=inv, seconds=time.perf_counter()-t0), indent=2)+'\n')
print('EXPERT RECORDINGS COMPLETE', have, counts, flush=True)
