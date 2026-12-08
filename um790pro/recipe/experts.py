#!/usr/bin/env python3
"""Encode one layer of Q5_K/Q6_K experts from the Q8 weights and recordings."""
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np

if len(sys.argv) != 4: raise SystemExit('usage: experts.py DOWNLOADS OUTPUT LAYER')
downloads, out = (Path(x).resolve() for x in sys.argv[1:3]); layer = int(sys.argv[3])
if not 0 <= layer < 40: raise ValueError('layer out of range')
root = Path(__file__).resolve().parents[2]; sys.path.insert(0,str(root/'terminal/tools'))
from gguf_reader import GGUFFile
out.mkdir(parents=True,exist_ok=True)
libpath=out/'gptq_k.so'
subprocess.run(['g++','-O3','-ffast-math','-march=native','-shared','-fPIC','-pthread',str(root/'um790pro/recipe/gptq_k.cpp'),'-o',str(libpath)],check=True)
lib=ctypes.CDLL(str(libpath)); lib.dequant_q8_0.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int]
for name in ('gptq_q5_K_matrix','gptq_q6_K_matrix'):
    getattr(lib,name).argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
idx={}; maps={}
for k in (1,2):
    p=downloads/f'Qwen4-35B-A3B-Q8_0-{k:05d}-of-00002.gguf'; g=GGUFFile(p); maps[p]=np.memmap(p,mode='r',dtype=np.uint8)
    for t in g.tensors:
        if '_exps.' in t.name: idx[t.name]=(p,g.data_start+t.offset,t.shape,t.type_id)
def chol(H32):
    n=H32.shape[0]; hd=np.maximum(np.diag(H32).astype(np.float32),1e-12); damp=0.05*float(np.mean(hd))
    for mult in (1.,5.,20.):
        try:
            Ht=H32.astype(np.float32,copy=True); Ht[np.arange(n),np.arange(n)]+=np.float32(mult*damp)
            L=np.linalg.cholesky(Ht); Li=np.linalg.inv(L); U=np.linalg.cholesky(Li.T@Li).T
            return np.ascontiguousarray(U,dtype=np.float32),np.ascontiguousarray(hd,dtype=np.float32)
        except np.linalg.LinAlgError: continue
    H64=H32.astype(np.float64); H64[np.arange(n),np.arange(n)]+=20.*damp
    L=np.linalg.cholesky(H64); Li=np.linalg.inv(L); U=np.linalg.cholesky(Li.T@Li).T
    return np.ascontiguousarray(U,dtype=np.float32),np.ascontiguousarray(hd,dtype=np.float32)
t0=time.perf_counter(); cal=out/'expert-recordings'; has_cal=layer!=0
if has_cal:
    xs=[]; ids=[]; ps=[]; got=0; chunk=0
    with (cal/f'moe.L{layer}').open('rb') as f,(cal/f'moe.L{layer}.probs').open('rb') as pf:
        while h:=f.read(24):
            assert len(h)==24
            T,n,k=struct.unpack('<3q',h); assert n==2048 and k==8 and T>0
            if chunk%3==0:
                b=f.read(T*n*2); ib=f.read(T*k*4); ph=pf.read(24); pb=pf.read(T*k*4)
                assert struct.unpack('<3q',ph)==(T,k,2)
                xs.append((np.frombuffer(b,'<u2',count=T*n).astype('<u4')<<16).view('<f4').reshape(T,n))
                ids.append(np.frombuffer(ib,'<i4',count=T*k).reshape(T,k)); ps.append(np.frombuffer(pb,'<f4',count=T*k).reshape(T,k)); got+=T
            else: f.seek(T*n*2+T*k*4,1); pf.seek(24+T*k*4,1)
            chunk+=1
    X=np.concatenate(xs); IDS=np.concatenate(ids); PS=np.concatenate(ps)
    U_layer,hd_layer=chol((X.T@X)/float(got)); flat_e=IDS.ravel(); flat_t=np.repeat(np.arange(got,dtype=np.int32),8); flat_p=PS.ravel()
    order=np.argsort(flat_e,kind='mergesort'); flat_e=flat_e[order]; flat_t=flat_t[order]; flat_p=flat_p[order]; bounds=np.searchsorted(flat_e,np.arange(257))
else:
    got=0; U_layer=np.eye(2048,dtype=np.float32); hd_layer=np.ones(2048,dtype=np.float32)
eye512=np.eye(512,dtype=np.float32); ones512=np.ones(512,dtype=np.float32)
sources=[idx[f'blk.{layer}.ffn_{role}_exps.weight'] for role in ('gate','up','down')]
assert all(q[3]==8 for q in sources)
Wg=np.empty((512,2048),dtype=np.float32); Wu=np.empty_like(Wg); Wd=np.empty((2048,512),dtype=np.float32)
gu=512*(2048//256)*176; dn=2048*(512//256)*210; exp=(512*2048//32)*34
buffers=[np.empty(256*gu,dtype=np.uint8),np.empty(256*gu,dtype=np.uint8),np.empty(256*dn,dtype=np.uint8)]
for e in range(256):
    for (p,off,_,_),w in zip(sources,(Wg,Wu,Wd)):
        src=np.ascontiguousarray(maps[p][off+e*exp:off+(e+1)*exp]); lib.dequant_q8_0(src.ctypes.data,w.ctypes.data,512*2048//32,16)
    dg=buffers[0][e*gu:(e+1)*gu]; du=buffers[1][e*gu:(e+1)*gu]; dd=buffers[2][e*dn:(e+1)*dn]
    if has_cal:
        s0,s1=int(bounds[e]),int(bounds[e+1]); ne=s1-s0
        if ne>0:
            te=flat_t[s0:s1]; pe=flat_p[s0:s1]; Xe=X[te]; Xw=Xe*pe[:,None]; wsum=float(np.dot(pe,pe))
            hd_gu=np.ascontiguousarray(np.maximum((np.sum(Xw*Xw,axis=0)+16.*hd_layer)/float(wsum+16.),1e-12),dtype=np.float32)
        else: hd_gu=hd_layer
    else: ne=0; hd_gu=hd_layer
    lib.gptq_q5_K_matrix(Wg.ctypes.data,512,2048,U_layer.ctypes.data,hd_gu.ctypes.data,dg.ctypes.data,16)
    lib.gptq_q5_K_matrix(Wu.ctypes.data,512,2048,U_layer.ctypes.data,hd_gu.ctypes.data,du.ctypes.data,16)
    if ne>=16:
        gv=Xe@Wg.T; uv=Xe@Wu.T; hv=(gv/(1.0+np.exp(-np.clip(gv,-40.,40.))))*uv; hw=hv*pe[:,None]
        U_dn,hd_dn=chol((hw.T@hw)/float(wsum))
    else: U_dn,hd_dn=eye512,ones512
    lib.gptq_q6_K_matrix(Wd.ctypes.data,2048,512,U_dn.ctypes.data,hd_dn.ctypes.data,dd.ctypes.data,16)
    if e%32==0: print('layer',layer,'expert',e,'seconds',round(time.perf_counter()-t0,1),flush=True)
parts=out/'expert-parts'; parts.mkdir(exist_ok=True); target=parts/f'{layer:02d}.bin'; tmp=target.with_suffix('.tmp')
with tmp.open('wb') as f:
    for b in buffers: f.write(memoryview(b)); f.write(b'\0'*(-f.tell()%32))
os.replace(tmp,target)
print('layer',layer,'rows',got,'bytes',target.stat().st_size,'seconds',round(time.perf_counter()-t0,1),flush=True)
