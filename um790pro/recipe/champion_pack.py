#!/usr/bin/env python3
"""Index both expert shards and assemble the final inference pack."""
import os
from pathlib import Path
import sys

if len(sys.argv) != 2: raise SystemExit('usage: champion_pack.py OUTPUT')
sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'terminal/tools'))
from gguf_reader import GGUFFile
out = Path(sys.argv[1]).resolve(); base = out/'viewpack'; overlays = out/'overlays'; pack = out/'champion-pack'
shards = [overlays/'gptq_exps_inv_q56.gguf', overlays/'gptq_exps_inv_q56_full_hi.gguf']
gg = [GGUFFile(p) for p in shards]
indexes = [{t.name:t for t in g.tensors} for g in gg]
lines = []; offset = 0
for layer in range(40):
    i = 0 if layer < 24 else 1
    tensors = [indexes[i][f'blk.{layer}.ffn_{role}_exps.weight'] for role in ('gate', 'up', 'down')]
    assert [t.type_id for t in tensors] == [13, 13, 14]
    sizes = [t.expected_bytes() for t in tensors]
    assert all(s and s % 256 == 0 for s in sizes)
    blob = sum(sizes)//256
    positions = [gg[i].data_start+t.offset for t in tensors]
    lines.append(f'{layer} 13 14 {offset} {blob} ' + ' '.join(map(str, positions)) + f' {shards[i].name}')
    offset += blob*256
header = f'# strata native experts v3: layer gu_type d_type offset blob_bytes gate_off up_off down_off [shard] (n_expert 256, total {offset}; inv_q56_full)'
pack.mkdir(parents=True, exist_ok=True)
for name in ('compat-bf16.json', 'conversions.json', 'dense.bin', 'index.txt', 'tokenizer'):
    dst = pack/name
    if dst.exists() or dst.is_symlink(): dst.unlink()
    dst.symlink_to(os.path.relpath(base/name, pack))
(pack/'native_experts.txt').write_text(header+'\n'+'\n'.join(lines)+'\n')
print(pack/'native_experts.txt', 'layers', len(lines), 'logical bytes', offset)
