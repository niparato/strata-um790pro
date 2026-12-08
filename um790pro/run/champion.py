"""Run the measured configuration. See the recipe for the model layout."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'terminal'), str(ROOT / 'terminal/tools')]
import strata_tokenizer as ST
from serve.frontend import ChatTemplate

p = argparse.ArgumentParser()
p.add_argument('mode', choices=['generate', 'serve'])
p.add_argument('--model', required=True, type=Path)
p.add_argument('--prompt')
p.add_argument('--max-new', type=int, default=256)
p.add_argument('--host', default='127.0.0.1')
p.add_argument('--port', type=int, default=8080)
a = p.parse_args()
model = a.model.resolve()
pack = model / 'champion-pack'
exe = ROOT / 'build-engine/strata'
native = model / 'overlays/gptq_g4_gsh5_q8e-00001-of-00002.gguf'
head = model / 'head.bin'
profile = model / 'profile.bin'
vocab = ROOT / 'um790pro/recipe/draft_vocab/draft_ja_32k.bin'
args = ['--pack', str(pack), '--native', str(native), '--mmap-experts', '--expert-cache', '10240', '--expert-profile', str(profile), '--prefill', 'auto', '--max-context', '16384', '--kv', 'int8', '--kv-resident', '16384', '--vram-reserve-mib', '700', '--pool-workers', '2', '--lookup-chain', '0', '--suffix-draft', '0', '--adapt-every', '0', '--ple-io', 'direct', '--conversation-cache-mib', '0', '--spec', '3', '--spec-min-p', '0.3', '--mtp', str(model / 'mtp'), '--mtp-draft-vocab', str(vocab), '--mtp-hnorm', 'stream', '--mtp-q4', 'all']
env = dict(os.environ)
env.update({k: '1' for k in ('STRATA_HIP_WMMA STRATA_PF_GEMM STRATA_PA_FAST STRATA_SELECT_WMMA STRATA_PF_FUSED STRATA_HC_UPMIX STRATA_GDN_HEAD STRATA_GDN_CONVL2 STRATA_GDN_NOY STRATA_PF_PAD STRATA_MMVF_ROWS STRATA_ATTN_LANECELL STRATA_TSUM STRATA_LFUSE STRATA_GDN_SPLIT STRATA_QFUSE STRATA_PLE_BATCH STRATA_SH_STREAM STRATA_Q6_PACKED STRATA_HC_Q8 STRATA_KFD_QUIET_LEND STRATA_780M_HC STRATA_780M_MOE STRATA_780M_DENSE56 STRATA_780M_GDN').split()})
env.update(STRATA_ARENA_RAM_WAIT_S='0', STRATA_GDN_PP='2', STRATA_780M_HEAD=str(head), STRATA_780M_HEAD_MARGIN='10', STRATA_780M_SH_BITS='5', STRATA_HIPBLASLT_TUNING=str(ROOT / 'terminal/tools/hip/gfx1103-hipblaslt-100401.txt'))
if a.mode == 'serve':
    if not env.get('STRATA_API_KEY'):
        p.error('set STRATA_API_KEY before starting the server')
    cfg = {'exe': str(exe), 'args': args, 'cwd': str(ROOT), 'tokenizer': str(pack / 'tokenizer'), 'model_name': 'qwen4-35b', 'backend': 'hip', 'user_args': []}
    with tempfile.TemporaryDirectory(prefix='strata-serve-') as temp:
        config = Path(temp) / 'config.json'
        config.write_text(json.dumps(cfg))
        raise SystemExit(subprocess.call([sys.executable, str(ROOT / 'terminal/serve/server.py'), '--engine', 'strata', '--config', str(config), '--host', a.host, '--port', str(a.port)], env=env))
if a.prompt is None:
    p.error('--prompt is required in generate mode')
tk = pack / 'tokenizer'
v = json.loads((tk / 'vocab.json').read_text(encoding='utf-8'))
tokens = [None] * len(v)
for text, i in v.items():
    tokens[i] = text
tokenizer = ST.Tokenizer(tokens, (tk / 'merges.txt').read_text(encoding='utf-8').splitlines(), json.loads((tk / 'token_type.json').read_text()), 'qwen4')
template = ChatTemplate(tk / 'chat_template.jinja')
ids = tokenizer.encode(template.render([{'role': 'user', 'content': a.prompt}], enable_thinking=False), parse_special=True)
with tempfile.TemporaryDirectory(prefix='strata-generate-') as temp:
    path = Path(temp) / 'ids.txt'
    path.write_text(','.join(map(str, ids)))
    result = subprocess.run([str(exe), *args, '--tokens-file', str(path), '--max-new', str(a.max_new)], env=env, text=True, capture_output=True, check=True)
    print(result.stderr, file=sys.stderr)
    for line in result.stdout.splitlines():
        if line.startswith('output  :'):
            print(tokenizer.decode([int(x) for x in line.partition(':')[2].split()]))
        else:
            print(line)
