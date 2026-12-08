"""Build the Q8 reference conversation and next-token logits."""
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'terminal'), str(ROOT / 'terminal/tools')]
import iq_pack as IQ
import strata_tokenizer as ST
from serve.frontend import ChatTemplate

ASKS = [
    ('ja', False, '京都に2泊3日で一人旅をします。混雑を避けたいので、朝と夕方を中心にした回り方を、理由も付けて提案してください。'),
    ('code', False, 'Write a Python function that merges overlapping intervals given as a list of (start, end) tuples, with type hints and a docstring. Then write five assert tests that cover edge cases.'),
    ('ja_think', True, 'ある店で、定価の2割引きで売ると原価の12%の利益が出ます。定価は原価の何%増しですか。途中の式も書いてください。'),
    ('en', False, 'Explain to a curious teenager why the sky is blue but sunsets are red. Use one everyday analogy and avoid formulas.'),
    ('json', False, 'Return only JSON: an object with the key "books", an array of 8 fictional novels with title, author, year, genre and a one-sentence summary.'),
    ('ja', False, '「さすが」「なかなか」「けっこう」の使い分けを、日本語を学んでいる人に例文つきで説明してください。'),
    ('edit', False, "Add input validation and logging to this function, keep the behaviour for valid input, and return the whole file:\n\nimport csv\n\ndef load(path):\n    rows = []\n    with open(path) as f:\n        for row in csv.DictReader(f):\n            row['price'] = float(row['price'])\n            rows.append(row)\n    return rows\n"),
    ('code_think', True, 'In Rust, why does this not compile and what are two idiomatic ways to fix it?\n\nfn longest(a: &str, b: &str) -> &str { if a.len() > b.len() { a } else { b } }'),
    ('ja', False, '小さな町の図書館が、高校生にもっと来てもらうための企画を3つ考えてください。それぞれに必要な準備と、うまくいかない時の直し方も書いてください。'),
    ('en_think', True, 'A train leaves Aville at 9:10 at 80 km/h. Another leaves Bford, 260 km away, at 9:40 towards it at 100 km/h. When and where do they meet?'),
    ('code', False, 'Write a bash script that finds the ten largest files below a given directory, prints their sizes in a human readable form and refuses to run on the root directory.'),
    ('ja_think', True, '次の文の誤りを直して、どこがなぜおかしいか説明してください。「私の夢は、将来医者になりたいです。そのために毎日勉強を頑張っていて、成績が上がることを目指す。」'),
]

if len(sys.argv) != 3:
    raise SystemExit('usage: quality_ref.py DOWNLOADS OUTPUT')
downloads, out = (Path(s).resolve() for s in sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
views = out / 'q8views'
q8 = views / 'Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf'
if not q8.exists():
    subprocess.run([sys.executable, str(ROOT / 'um790pro/recipe/split.py'), str(downloads), str(views), 'Qwen4-35B-A3B-Q8_0'], check=True)
pack = out / 'q8pack'
pack.mkdir(exist_ok=True)
model = IQ.Model(q8)
model.where = {k: v for k, v in model.where.items() if not k.startswith('blk.40.')}
layout = IQ.expert_layout(model, q8)
assert not isinstance(layout, str), layout
aliases = {}
for key, (g, t, mm, path) in model.where.items():
    suffix = key.split('.', 2)[-1]
    split = {'hc_attn_down_inject.weight': ('hc_attn_down.weight', 256, 'hc_attn_inject.weight', 4), 'hc_ffn_down_inject.weight': ('hc_ffn_down.weight', 256, 'hc_ffn_inject.weight', 4), 'ssm_beta_alpha.weight': ('ssm_beta.weight', 32, 'ssm_alpha.weight', 32), 'attn_qkv_gate.weight': ('attn_qkv.weight', 8192, 'attn_gate.weight', 4096)}.get(suffix)
    if split is None:
        aliases[key] = (g, t, mm, path)
        continue
    a, rows, b, tail = split
    assert t.shape[1] == rows + tail
    row = t.expected_bytes() // t.shape[1]
    prefix = key.rsplit('.', 2)[0] + '.'
    for name, count, at in ((prefix + a, rows, t.offset), (prefix + b, tail, t.offset + row * rows)):
        aliases[name] = (g, replace(t, name=name, shape=[t.shape[0], count], offset=at), mm, path)
model.where = aliases
assert IQ.index_standalone(q8, pack, model, True) == 0
(pack / 'native_experts.txt').write_text(layout[1])
tk = out / 'viewpack/tokenizer'
if not (pack / 'tokenizer').exists():
    (pack / 'tokenizer').symlink_to(tk, target_is_directory=True)
vocab = json.loads((tk / 'vocab.json').read_text(encoding='utf-8'))
tokens = [None] * len(vocab)
for t, i in vocab.items(): tokens[i] = t
tok = ST.Tokenizer(tokens, (tk / 'merges.txt').read_text(encoding='utf-8').splitlines(), json.loads((tk / 'token_type.json').read_text()), 'qwen4')
tpl = ChatTemplate(tk / 'chat_template.jinja')
folder = out / 'quality'
folder.mkdir(exist_ok=True)
dump = folder / 'ref.logits'
dump.unlink(missing_ok=True)
args = ['--pack', str(pack), '--native', str(q8), '--mmap-experts', '--expert-cache', '7000', '--expert-profile', str(out / 'profile.bin'), '--prefill', 'auto', '--spec', '2', '--max-context', '16384', '--kv', 'int8', '--kv-resident', '16384', '--vram-reserve-mib', '700', '--pool-workers', '8', '--lookup-chain', '0', '--suffix-draft', '0', '--ple-io', 'direct', '--conversation-cache-mib', '0']
env = dict(os.environ)
env.update({k: '1' for k in ('STRATA_HIP_WMMA STRATA_PF_GEMM STRATA_PA_FAST STRATA_SELECT_WMMA STRATA_PF_FUSED STRATA_HC_UPMIX STRATA_GDN_HEAD STRATA_GDN_CONVL2 STRATA_GDN_NOY STRATA_PF_PAD STRATA_MMVF_ROWS STRATA_ATTN_LANECELL STRATA_TSUM STRATA_LFUSE STRATA_GDN_SPLIT STRATA_QFUSE STRATA_PLE_BATCH STRATA_SH_STREAM STRATA_Q6_PACKED STRATA_HC_Q8 STRATA_KFD_QUIET_LEND').split()})
env.update(STRATA_ARENA_RAM_WAIT_S='0', STRATA_GDN_PP='2', STRATA_HIPBLASLT_TUNING=str(ROOT / 'terminal/tools/hip/gfx1103-hipblaslt-100401.txt'), STRATA_LOGITS_DUMP=str(dump))
t0 = time.time()
with (folder / 'ref.err').open('w') as err:
    p = subprocess.Popen([str(ROOT / 'build-engine/strata'), *args, '--serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=env)
    def wait(expected):
        result = []
        for line in p.stdout:
            if line.startswith('T '): result.append(int(line.split()[1]))
            elif line.startswith(expected): return result
            elif line.startswith('ERR'): raise RuntimeError(line)
        raise RuntimeError('engine ended: ' + (folder / 'ref.err').read_text(errors='replace')[-3000:])
    wait('READY')
    ids, spans = [], []
    end = tok.encode('<|im_end|>\n', parse_special=True)
    for kind, thinking, question in ASKS:
        if ids:
            if ids[-1] == end[0]: ids = ids[:-1]
            ids += end
        ids += tok.encode(tpl.render([{'role': 'user', 'content': question}], enable_thinking=thinking), parse_special=True)
        start = len(ids)
        p.stdin.write(f"GEN 260 {','.join(map(str, ids))}\n")
        p.stdin.flush()
        ids += wait('DONE')
        spans.append((start, len(ids)))
        print(kind, start, len(ids), flush=True)
    p.stdin.write('QUIT\n'); p.stdin.flush()
    if p.wait(timeout=60): raise RuntimeError('engine failed')
(folder / 'ref.json').write_text(json.dumps({'ids': ids, 'spans': spans}))
raw = np.fromfile(dump, np.uint8)
at, rows = 0, {}
while at < raw.size:
    _, count, v, _ = (int(x) for x in raw[at:at+16].view('<i4'))
    position = int(raw[at+16:at+24].view('<i8')[0])
    values = raw[at+24:at+24+4*count*v].view('<f4').reshape(count, v)
    for i in range(count): rows[position+i] = values[i]
    at += 24 + 4*count*v
positions = [p for a, b in spans for p in range(a-1, b-1)]
missing = {p for p in positions if p not in rows}
output = np.lib.format.open_memmap(folder / 'ref.npy', 'w+', '<f4', (len(positions), len(rows[positions[-1]])))
for i, pos in enumerate(positions):
    if pos in rows: output[i] = rows[pos]
output.flush()
np.save(folder / 'ref_at.npy', np.array([-1 if pos in missing else pos for pos in positions]))
dump.unlink()
print('reference', len(positions), 'missing', len(missing), 'seconds', time.time()-t0, flush=True)
