#!/usr/bin/env python3
"""Reconstruct the Q5 dense, Q4 attention-gate and shared-expert champion."""
import ctypes
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np

if len(sys.argv)!=4: raise SystemExit('usage: dense.py DOWNLOADS MODEL OUTPUT')
downloads,model,out=(Path(x).resolve() for x in sys.argv[1:]); root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/'terminal/tools')); from gguf_reader import GGUFFile
out.mkdir(parents=True,exist_ok=True)
for src,lib,flags in (('gptq_k.cpp','gptq_k.so',['-ffast-math','-pthread']),('shared_encode.cpp','shared_encode.so',['-fopenmp'])):
    subprocess.run(['g++','-O3','-march=native','-shared','-fPIC',*flags,str(root/'um790pro/recipe'/src),'-o',str(out/lib)],check=True)
k=ctypes.CDLL(str(out/'gptq_k.so')); s=ctypes.CDLL(str(out/'shared_encode.so'))
k.dequant_q8_0.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64,ctypes.c_int]
for typ in (4,5): getattr(k,f'gptq_q{typ}_K_matrix').argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
s.gptq_sh5_matrix.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
ud=model/'views/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'; q8=downloads/'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
gu,g8=GGUFFile(ud),GGUFFile(q8); um=np.memmap(ud,mode='r',dtype=np.uint8); qm=np.memmap(q8,mode='r',dtype=np.uint8)
u={t.name:t for t in gu.tensors}; q={t.name:t for t in g8.tensors}
blobs={}; t0=time.perf_counter(); hdir=model/'hessians'; cdir=model/'expert-recordings'
def dequant(t,mm,g):
    size=t.expected_bytes(); a=np.ascontiguousarray(mm[g.data_start+t.offset:g.data_start+t.offset+size]); n_in,n_out=t.shape
    w=np.empty((n_out,n_in),dtype=np.float32); k.dequant_q8_0(a.ctypes.data,w.ctypes.data,n_in*n_out//32,16); return w
def chol_dense(name,damp):
    H=np.load(hdir/(name+'.H.npy')).astype(np.float64); n=H.shape[0]; hd=np.maximum(np.diag(H).copy(),1e-12); d=damp*float(np.mean(hd)); H[np.arange(n),np.arange(n)]+=d
    L=np.linalg.cholesky(H); Li=np.linalg.inv(L); U=np.linalg.cholesky(Li.T@Li).T
    return np.ascontiguousarray(U,dtype=np.float32),np.ascontiguousarray(hd,dtype=np.float32)
def chol_shared(H):
    n=H.shape[0]; hd=np.maximum(np.diag(H).astype(np.float32),1e-12); d=0.05*float(np.mean(hd))
    for mult in (1.,5.,20.):
        try:
            ht=H.astype(np.float32,copy=True); ht[np.arange(n),np.arange(n)]+=np.float32(mult*d); L=np.linalg.cholesky(ht); Li=np.linalg.inv(L); U=np.linalg.cholesky(Li.T@Li).T
            return np.ascontiguousarray(U,dtype=np.float32),np.ascontiguousarray(hd,dtype=np.float32)
        except np.linalg.LinAlgError: continue
    ht=H.astype(np.float64); ht[np.arange(n),np.arange(n)]+=20*d; L=np.linalg.cholesky(ht); Li=np.linalg.inv(L); U=np.linalg.cholesky(Li.T@Li).T
    return np.ascontiguousarray(U,dtype=np.float32),np.ascontiguousarray(hd,dtype=np.float32)
def quant(w,U,hd,typ):
    nout,nin=w.shape; b=np.empty(nout*nin//256*(144 if typ==4 else 176),dtype=np.uint8)
    getattr(k,f'gptq_q{typ}_K_matrix')(w.ctypes.data,nout,nin,U.ctypes.data,hd.ctypes.data,b.ctypes.data,16); return b
def shquant(w,U,hd):
    nout,nin=w.shape; b=np.empty(nout*nin//32*34,dtype=np.uint8); deq=np.empty_like(w)
    s.gptq_sh5_matrix(w.ctypes.data,nout,nin,U.ctypes.data if U is not None else 0,hd.ctypes.data if hd is not None else 0,b.ctypes.data,deq.ctypes.data,16); return b,deq
for layer in range(40):
    prefix=f'blk.{layer}.'; inp=prefix+('attn_q.weight' if layer%4==3 else 'attn_qkv.weight'); output=prefix+('attn_output.weight' if layer%4==3 else 'ssm_out.weight')
    U,hd=chol_dense(inp,0.01)
    for name in (inp,): blobs[name]=(13,quant(dequant(u[name],um,gu),U,hd,5))
    gate=prefix+'attn_gate.weight'
    if gate in u:
        U4,hd4=chol_dense(inp,0.05); blobs[gate]=(12,quant(dequant(u[gate],um,gu),U4,hd4,4)); del U4,hd4
    del U,hd
    U,hd=chol_dense(output,0.01); blobs[output]=(13,quant(dequant(u[output],um,gu),U,hd,5)); del U,hd
    names=[prefix+f'ffn_{r}_shexp.weight' for r in ('gate','up','down')]; ws=[dequant(q[n],qm,g8) for n in names]
    if layer:
        xs=[]; count=0
        with (cdir/f'moe.L{layer}').open('rb') as f:
            while h:=f.read(24):
                T,n,ntop=struct.unpack('<3q',h)
                if count%3==0:
                    b=f.read(T*n*2); f.seek(T*ntop*4,1); xs.append((np.frombuffer(b,'<u2').astype('<u4')<<16).view('<f4').reshape(T,n))
                else: f.seek(T*n*2+T*ntop*4,1)
                count+=1
        X=np.concatenate(xs); U,hd=chol_shared((X.T@X)/float(len(X))); gb,wg=shquant(ws[0],U,hd); ub,wu=shquant(ws[1],U,hd); del U,hd
        xs=X[::4]; gv=xs@wg.T; uv=xs@wu.T; hv=(gv/(1.+np.exp(-np.clip(gv,-40.,40.))))*uv; U,hd=chol_shared((hv.T@hv)/float(len(hv))); db,_=shquant(ws[2],U,hd)
        del X,xs,gv,uv,hv,U,hd
    else: gb,_=shquant(ws[0],None,None); ub,_=shquant(ws[1],None,None); db,_=shquant(ws[2],None,None)
    for n,b in zip(names,(gb,ub,db)): blobs[n]=(8,b)
    print('layer',layer,'seconds',round(time.perf_counter()-t0,1),flush=True)
# Original writer used metadata from UD, set the shard tensor count to 912.
with ud.open('rb') as f:
    _,_,_,nmeta=struct.unpack('<4sIQQ',f.read(24)); r=GGUFFile.__new__(GGUFFile); r._size=ud.stat().st_size; r._pos=24; edits=[]
    for _ in range(nmeta):
        name=r._str(f); pos=r._pos; r._value(f)
        if name=='split.tensors.count': edits.append(pos)
    end=r._pos; f.seek(24); meta=bytearray(f.read(end-24))
for pos in edits:
    assert struct.unpack_from('<I',meta,pos-24)[0]==5
    struct.pack_into('<i',meta,pos-20,912)
sel=[]
for t in gu.tensors:
    if any(x in t.name for x in ('.ffn_gate_exps.','.ffn_up_exps.','.ffn_down_exps.')) or t.name.startswith('blk.40.') or t.name.startswith('unused.pad.'): continue
    if t.name in blobs: typ,view=blobs[t.name]
    elif t.name in ('token_embd.weight','output.weight'):
        z=q[t.name]; typ=z.type_id; view=qm[g8.data_start+z.offset:g8.data_start+z.offset+z.expected_bytes()]
    else: typ=t.type_id; view=um[gu.data_start+t.offset:gu.data_start+t.offset+t.expected_bytes()]
    sel.append((t.name,t.shape,typ,view))
assert len(sel)<=911
for i in range(911-len(sel)): sel.append((f'unused.pad.{i}',(1,),0,b'\0'*4))
target=out/'gptq_g4_gsh5_q8e-00001-of-00002.gguf'; tmp=target.with_suffix('.tmp')
with tmp.open('wb') as f:
    f.write(struct.pack('<4sIQQ',b'GGUF',3,len(sel),nmeta)); f.write(meta); off=0
    for name,dims,typ,v in sel:
        n=name.encode(); f.write(struct.pack('<Q',len(n))+n+struct.pack('<I',len(dims))+struct.pack('<'+'Q'*len(dims),*dims)+struct.pack('<IQ',typ,off)); off=(off+len(v)+31)//32*32
    f.write(b'\0'*(-f.tell()%gu.alignment)); base=f.tell()
    for name,dims,typ,v in sel:
        f.write(memoryview(v)); f.write(b'\0'*(-(f.tell()-base)%gu.alignment))
os.replace(tmp,target)
link=out/'gptq_g4_gsh5_q8e-00002-of-00002.gguf'; link.unlink(missing_ok=True); link.symlink_to(os.path.relpath(downloads/'Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf',out))
print(target,target.stat().st_size,'seconds',round(time.perf_counter()-t0,1),flush=True)
