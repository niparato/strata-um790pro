"""Rebuild the output head from the original BF16 output weight."""
import ctypes
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

if len(sys.argv) != 3:
    raise SystemExit('usage: head.py DOWNLOADS OUTPUT')
root = Path(__file__).resolve().parents[2]
downloads, out = (Path(s).resolve() for s in sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
source = downloads / 'bf16/output.weight.bin'
hash_expected = 'a29b3d574cd7253a4c0dee370b69f27ce6cfbed69bc537c6680423ed0e4d54e3'
h = hashlib.sha256()
with source.open('rb') as f:
    while b := f.read(8 << 20): h.update(b)
if source.stat().st_size != 248320 * 2048 * 2 or h.hexdigest() != hash_expected:
    raise ValueError('unexpected BF16 head input')
libfile = out / 'head_encode.so'
subprocess.run(['g++', '-O3', '-mavx2', '-mfma', '-fopenmp', '-shared', '-fPIC', '-std=c++17', '-I' + str(root / 'engine/include'), str(root / 'um790pro/recipe/head_encode.cpp'), '-o', str(libfile)], check=True)
lib = ctypes.CDLL(str(libfile))
lib.head_encode.restype = ctypes.c_float
lib.head_encode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
rows, n = 248320, 2048
t0 = time.time()
bf = np.memmap(source, dtype='<u2', mode='r', shape=(rows, n))
wpath = out / 'head-f32.tmp'
w = np.memmap(wpath, dtype='<f4', mode='w+', shape=(rows, n))
for at in range(0, rows, 8192):
    w[at:at+8192] = (bf[at:at+8192].astype('<u4') << 16).view('<f4')
w.flush()
size = rows * (n // 128) * (1 + 4 * 8)
coarse = np.empty(size, dtype='u1')
base = lib.head_encode(w.ctypes.data, rows, n, coarse.ctypes.data)
if not base > 0: raise RuntimeError('head encoder failed')
pos = 4096
exact = (pos + size + 4095) // 4096 * 4096
row_bytes = n + 2 * (n // 32)
target = out / 'head.bin'
temp = out / 'head.bin.tmp'
with temp.open('wb') as f:
    f.write(b'HEAD7801' + struct.pack('<iiiffi4q', n, rows, 28, base, 0., 0, pos, size, exact, rows * row_bytes))
    f.seek(pos); f.write(coarse); f.seek(exact)
    for at in range(0, rows, 8192):
        b = np.asarray(w[at:at+8192]).reshape(-1, n // 32, 32)
        scales = (np.max(np.abs(b), axis=2) / np.float32(127)).astype('<f2')
        scales[scales == 0] = np.finfo(np.float16).smallest_subnormal
        if not np.isfinite(scales).all(): raise ValueError('non-finite scale')
        q = np.clip(np.rint(b / scales.astype('<f4')[:, :, None]), -127, 127).astype('i1')
        raw = np.concatenate([q.reshape(len(b), n).view('u1'), scales.view('u1').reshape(len(b), n // 16)], axis=1)
        f.write(raw.tobytes())
    assert f.tell() == exact + rows * row_bytes
os.replace(temp, target)
del w
wpath.unlink()
print('head', target.stat().st_size, 'seconds', time.time()-t0, flush=True)
