#!/usr/bin/env python3
"""Assemble encoded layer parts into the two expert GGUF shards."""
from pathlib import Path
import shutil
import struct
import sys
import time

if len(sys.argv)!=2: raise SystemExit('usage: assemble_experts.py OUTPUT')
out=Path(sys.argv[1]).resolve(); parts=out/'expert-parts'; dest=out/'overlays'; dest.mkdir(parents=True,exist_ok=True)
gu=512*(2048//256)*176; dn=2048*(512//256)*210; layerbytes=256*(2*gu+dn)
for first,last,name in ((0,24,'gptq_exps_inv_q56.gguf'),(24,40,'gptq_exps_inv_q56_full_hi.gguf')):
    target=dest/name; tmp=target.with_suffix('.tmp'); ts=[]; off=0; t0=time.perf_counter()
    for L in range(first,last):
        for role,dims,typ,nbytes in (('gate',(2048,512,256),13,256*gu),('up',(2048,512,256),13,256*gu),('down',(512,2048,256),14,256*dn)):
            ts.append((f'blk.{L}.ffn_{role}_exps.weight',dims,typ,off)); off=(off+nbytes+31)//32*32
    with tmp.open('wb') as f:
        f.write(struct.pack('<4sIQQ',b'GGUF',3,len(ts),0))
        for n,d,t,o in ts:
            b=n.encode(); f.write(struct.pack('<Q',len(b))+b+struct.pack('<I',len(d))+struct.pack('<'+'Q'*len(d),*d)+struct.pack('<IQ',t,o))
        f.write(b'\0'*(-f.tell()%32))
        for L in range(first,last):
            p=parts/f'{L:02d}.bin'
            if p.stat().st_size!=layerbytes: raise ValueError(f'unexpected layer size: {p}')
            with p.open('rb') as src: shutil.copyfileobj(src,f,16<<20)
    tmp.replace(target)
    print(target,target.stat().st_size,'seconds',round(time.perf_counter()-t0,1),flush=True)
