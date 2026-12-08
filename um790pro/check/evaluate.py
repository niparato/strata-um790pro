#!/usr/bin/env python3
"""Check Q8 reference KL, greedy draft parity, and interleaved decode speed."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import numpy as np

root=Path(__file__).resolve().parents[2]; sys.path[:0]=[str(root/'terminal'),str(root/'terminal/tools')]
import strata_tokenizer as ST
from serve.frontend import ChatTemplate
p=argparse.ArgumentParser(); p.add_argument('--model',required=True,type=Path); p.add_argument('check',choices=['kl','speed','greedy','all']); a=p.parse_args(); model=a.model.resolve()
exe=root/'build-engine/strata'; tk=model/'viewpack/tokenizer'; vocab=json.loads((tk/'vocab.json').read_text()); tokens=[None]*len(vocab)
for t,i in vocab.items(): tokens[i]=t
tok=ST.Tokenizer(tokens,(tk/'merges.txt').read_text().splitlines(),json.loads((tk/'token_type.json').read_text()),'qwen4'); tpl=ChatTemplate(tk/'chat_template.jinja')
prompts={name:tok.encode(tpl.render([{'role':'user','content':q}],enable_thinking=False),parse_special=True) for name,q in {
 'ja':'日本の四季それぞれについて、気候と行事と食べ物を、ですます調で少し詳しく説明してください。',
 'en':'Explain why the sky looks blue in clear weather.',
 'code':'Write a Python class LRUCache with get and put in O(1), a size limit and type hints, then six assert tests that cover eviction order.',
 'json':'Return only JSON: an array of 12 objects for fictional employees with the keys id, name, department, salary, start_date and skills (3 strings).',
 'edit':'Rewrite this sentence to be more concise and professional: I was just wondering if perhaps you might possibly be able to send me the report sometime today.'}.items()}
env=dict(os.environ); env.update({k:'1' for k in ('STRATA_HIP_WMMA STRATA_PF_GEMM STRATA_PA_FAST STRATA_SELECT_WMMA STRATA_PF_FUSED STRATA_HC_UPMIX STRATA_GDN_HEAD STRATA_GDN_CONVL2 STRATA_GDN_NOY STRATA_PF_PAD STRATA_MMVF_ROWS STRATA_ATTN_LANECELL STRATA_TSUM STRATA_LFUSE STRATA_GDN_SPLIT STRATA_QFUSE STRATA_PLE_BATCH STRATA_SH_STREAM STRATA_Q6_PACKED STRATA_HC_Q8 STRATA_KFD_QUIET_LEND').split()}); env.update(STRATA_ARENA_RAM_WAIT_S='0',STRATA_GDN_PP='2',STRATA_HIPBLASLT_TUNING=str(root/'terminal/tools/hip/gfx1103-hipblaslt-100401.txt'))
def config(champion,drafts=True):
    pack=model/('champion-pack' if champion else 'viewpack'); native=model/('overlays/gptq_g4_gsh5_q8e-00001-of-00002.gguf' if champion else 'views/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf')
    args=['--pack',str(pack),'--native',str(native),'--mmap-experts','--expert-cache','10240','--expert-profile',str(model/'profile.bin'),'--prefill','auto','--max-context','16384','--kv','int8','--kv-resident','16384','--vram-reserve-mib','700','--pool-workers','2','--lookup-chain','0','--suffix-draft','0','--adapt-every','0','--ple-io','direct','--conversation-cache-mib','0']
    if drafts: args+=['--spec','3','--spec-min-p','0.3','--mtp',str(model/'mtp'),'--mtp-draft-vocab',str(root/'um790pro/recipe/draft_vocab/draft_ja_32k.bin'),'--mtp-hnorm','stream','--mtp-q4','all']
    else: args+=['--spec','2']
    e=env.copy()
    if champion:
        e.update({k:'1' for k in ('STRATA_780M_HC STRATA_780M_MOE STRATA_780M_DENSE56 STRATA_780M_GDN').split()}); e.update(STRATA_780M_HEAD=str(model/'head.bin'),STRATA_780M_HEAD_MARGIN='10',STRATA_780M_SH_BITS='5')
    return args,e
def serve(champion,drafts=True):
    args,e=config(champion,drafts); results={}; texts={}
    with tempfile.TemporaryFile(mode='w+') as err:
        proc=subprocess.Popen([str(exe),*args,'--serve'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=err,text=True,env=e)
        try:
            for line in proc.stdout:
                if line.startswith('READY'): break
                if line.startswith('ERR'): raise RuntimeError(line)
            else: raise RuntimeError('engine failed to become ready')
            for name,ids in prompts.items():
                proc.stdin.write(f"GEN 256 {','.join(map(str,ids))}\n"); proc.stdin.flush(); output=[]
                for line in proc.stdout:
                    if line.startswith('T '): output.append(int(line.split()[1]))
                    elif line.startswith('DONE '): break
                    elif line.startswith('ERR'): raise RuntimeError(line)
                else: raise RuntimeError('engine ended')
                w=line.split(); results[name]=1000*(int(w[1])-1)/float(w[4]); texts[name]=output
            proc.stdin.write('QUIT\n'); proc.stdin.flush()
            if proc.wait(timeout=60): raise RuntimeError('engine failed')
        except BaseException:
            proc.kill(); proc.wait(); err.seek(0); print(err.read()[-5000:],file=sys.stderr); raise
    return results,texts
if a.check in ('kl','all'):
    quality=model/'quality'; d=json.loads((quality/'ref.json').read_text()); ids=d['ids']; first=d['spans'][0][0]; at=np.load(quality/'ref_at.npy'); ref=np.load(quality/'ref.npy',mmap_mode='r'); assert len(at)==3120 and np.all(at>=0)
    args,e=config(True,False)
    with tempfile.TemporaryDirectory(prefix='strata-check-') as temp:
        temp=Path(temp); (temp/'ids').write_text(','.join(map(str,ids[:first]))); (temp/'follow').write_text(','.join(map(str,ids[first:]))); e['STRATA_LOGITS_DUMP']=str(temp/'logits')
        result=subprocess.run([str(exe),*args,'--tokens-file',str(temp/'ids'),'--max-new',str(len(ids)-first),'--spec-follow',str(temp/'follow')],env=e,text=True,capture_output=True)
        if result.returncode: raise RuntimeError(result.stderr[-5000:])
        raw=np.memmap(temp/'logits',dtype=np.uint8,mode='r'); pos=0; rows={}
        while pos<raw.size:
            _,n,v,_=(int(x) for x in raw[pos:pos+16].view('<i4')); begin=int(raw[pos+16:pos+24].view('<i8')[0]); vals=raw[pos+24:pos+24+4*n*v].view('<f4').reshape(n,v)
            for i in range(n): rows[begin+i]=vals[i]
            pos+=24+4*n*v
        kl=[]
        for i,x in enumerate(at):
            if int(x) not in rows: raise RuntimeError(f'missing logit row {x}')
            u=ref[i].astype(np.float64); v=rows[int(x)].astype(np.float64); u-=np.logaddexp.reduce(u); v-=np.logaddexp.reduce(v); kl.append(float((np.exp(u)*(u-v)).sum()))
        print('KL positions',len(kl),'mean',float(np.mean(kl)),flush=True)
        if np.mean(kl)>.0480: raise RuntimeError('KL exceeds 0.0480')
if a.check in ('greedy','all'):
    _,x=serve(True,False); _,y=serve(True,True)
    for name in prompts:
        print('greedy',name,'identical',x[name]==y[name],flush=True)
        if x[name]!=y[name]: raise RuntimeError('drafts changed greedy output')
if a.check in ('speed','all'):
    results={who:{name:[] for name in prompts} for who in ('stock','champion')}
    for rep in range(5):
        for who in (('stock','champion') if rep%2==0 else ('champion','stock')):
            speeds,_=serve(who=='champion'); print('rep',rep,who,speeds,flush=True)
            for name in prompts: results[who][name].append(speeds[name])
    for who in results:
        med={name:statistics.median(v) for name,v in results[who].items()}; print('median',who,med,'mean',statistics.mean(med.values()),flush=True)
