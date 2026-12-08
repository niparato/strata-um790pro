#!/usr/bin/env python3
"""Capture the 80 dense calibration Hessians, in two 20-layer batches."""
import hashlib
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import numpy as np

if len(sys.argv) != 4:
    raise SystemExit('usage: dense_hessians.py MODEL CALIBRATION_TRAIN OUTPUT')
model, source, out = (Path(p).resolve() for p in sys.argv[1:])
root = Path(__file__).resolve().parents[2]
for name in ('STRATA_HIP_WMMA STRATA_PF_GEMM STRATA_PA_FAST STRATA_SELECT_WMMA STRATA_PF_FUSED STRATA_HC_UPMIX STRATA_GDN_HEAD STRATA_GDN_CONVL2 STRATA_GDN_NOY STRATA_PF_PAD STRATA_MMVF_ROWS STRATA_ATTN_LANECELL STRATA_TSUM STRATA_LFUSE STRATA_GDN_SPLIT STRATA_QFUSE STRATA_PLE_BATCH STRATA_SH_STREAM STRATA_Q6_PACKED STRATA_HC_Q8 STRATA_KFD_QUIET_LEND').split():
    os.environ[name] = '1'
os.environ['STRATA_GDN_PP'] = '2'
os.environ['STRATA_HIPBLASLT_TUNING'] = str(root/'terminal/tools/hip/gfx1103-hipblaslt-100401.txt')
out.mkdir(parents=True, exist_ok=True)
if any(out.iterdir()): raise RuntimeError('Hessian output must be empty')
for name, expected in {
    'tokens.i32': '32042afea3dc94df4b53c1516011c0c87c8c1d02f3b730f24a2d6c288711aa98',
    'documents.i64': '039c66ffb13729c13686c47146e0aeb1e80f0c8bd636969e404c2389969eb0eb',
}.items():
    h = hashlib.sha256()
    with (source/name).open('rb') as f:
        while b := f.read(16 << 20): h.update(b)
    if h.hexdigest() != expected: raise RuntimeError('calibration SHA-256 mismatch: ' + name)
tokens = np.memmap(source/'tokens.i32', '<i4', 'r')
docs = np.fromfile(source/'documents.i64', '<i8')
chosen, total = [], 0
for doc in range(len(docs)-1):
    if doc % 32 == 0 or docs[doc+1]-docs[doc] < 64: continue
    x = np.asarray(tokens[docs[doc]:min(docs[doc+1], docs[doc]+2048)])
    chosen.append((doc, x)); total += len(x)-1
    if total >= 16384: break
assert total >= 16384
for batch, (l0, l1) in enumerate(((0, 20), (20, 40))):
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='hess-', dir=out) as tmp:
        fifo = Path(tmp); specs = []; states = {}
        for layer in range(l0, l1):
            p = f'blk.{layer}.'
            i = p + ('attn_q.weight' if layer % 4 == 3 else 'attn_qkv.weight')
            o = p + ('attn_output.weight' if layer % 4 == 3 else 'ssm_out.weight')
            states[i] = {'n':2048, 'H':np.zeros((2048, 2048), dtype=np.float64), 'count':0}
            states[o] = {'n':4096, 'H':np.zeros((4096, 4096), dtype=np.float64), 'count':0}
            specs.extend((f'{i}:1', f'{o}:2'))
        errors = queue.Queue(); box = [None]
        def consume(name, path):
            s = states[name]
            try:
                with os.fdopen(os.open(path, os.O_RDWR), 'rb') as f:
                    while True:
                        h = f.read(24); assert len(h) == 24
                        T, n, k = struct.unpack('<3q', h)
                        if T == 0: break
                        assert n == s['n'] and k in (0, 1, 2)
                        b = f.read(T*n*(4 if k == 2 else 2))
                        if k == 0: a = (np.frombuffer(b, '<u2').astype('<u4') << 16).view('<f4')
                        elif k == 1: a = np.frombuffer(b, '<f2').astype('<f4')
                        else: a = np.frombuffer(b, '<f4')
                        a = a.reshape(T, n)
                        s['H'] += (a.T @ a).astype(np.float64); s['count'] += T
            except BaseException:
                errors.put(traceback.format_exc())
                if box[0] is not None: box[0].kill()
        threads = []
        for name in states:
            fp = fifo/name; os.mkfifo(fp)
            t = threading.Thread(target=consume, args=(name, fp), daemon=True); t.start(); threads.append((t, fp))
        args = [str(model/'recorder-build/strata'), '--pack', str(model/'viewpack'), '--native', str(model/'views/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'), '--mmap-experts', '--expert-cache', '10240', '--expert-profile', str(model/'profile.bin'), '--prefill', 'auto', '--spec', '2', '--lookup-chain', '0', '--suffix-draft', '0', '--max-context', '4096', '--kv', 'int8', '--kv-resident', '4096', '--vram-reserve-mib', '700', '--pool-workers', '2', '--conversation-cache-mib', '0', '--serve']
        env = {**os.environ, 'STRATA_ARENA_RAM_WAIT_S':'0', 'STRATA_IO_PREFETCH':'0', 'STRATA_DUMP_DENSE':str(fifo), 'STRATA_DUMP_DENSE_NAMES':','.join(specs)}
        with (fifo/'engine.log').open('w') as log:
            proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=env); box[0] = proc
            try:
                for line in proc.stdout:
                    if line.startswith('READY'): break
                else: raise RuntimeError('recorder did not become ready')
                for doc, x in chosen:
                    proc.stdin.write('GEN 1 ckpt=0 ' + ','.join(map(str, x)) + '\n'); proc.stdin.flush()
                    while True:
                        line = proc.stdout.readline()
                        if not line: raise RuntimeError('recorder died: ' + (fifo/'engine.log').read_text(errors='replace')[-2000:])
                        if line.startswith('ERR'): raise RuntimeError(line)
                        if line.startswith('DONE'): break
                proc.stdin.write('QUIT\n'); proc.stdin.flush()
                if proc.wait(timeout=180) != 0: raise RuntimeError('recorder failed')
            finally:
                if proc.poll() is None: proc.kill(); proc.wait()
                for _, fp in threads:
                    fd = os.open(fp, os.O_RDWR); os.write(fd, b'\0'*24); os.close(fd)
                for t, _ in threads: t.join(timeout=300)
        if not errors.empty(): raise RuntimeError('\n'.join(list(errors.queue)))
        for name, s in states.items():
            assert s['count'] > 0
            np.save(out/f'{name}.H.npy', (s['H']/float(s['count'])).astype(np.float32))
    print('batch', batch, 'Hessians', len(states), 'seconds', time.perf_counter()-t0, flush=True)
