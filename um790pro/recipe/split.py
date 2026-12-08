"""Create trunk tensor views while retaining the source GGUF weight bytes."""
import re
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'terminal/tools'))
from gguf_reader import GGUFFile

source, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
stem = sys.argv[3] if len(sys.argv) > 3 else 'Qwen4-35B-A3B-UD-Q4_K_XL'
paths = [source / f'{stem}-{i:05d}-of-00002.gguf' for i in (1, 2)]
files = [GGUFFile(p) for p in paths]
md = files[0].metadata
n = md['qwen4exp.block_count'] - md.get('qwen4exp.nextn_predict_layers', 0)
h = md['qwen4exp.hyper_connection.count']
r = md['qwen4exp.hyper_connection.low_rank']
sv = md['qwen4exp.ssm.time_step_rank']
inner = md['qwen4exp.ssm.inner_size']
conv = 2 * md['qwen4exp.ssm.state_size'] * md['qwen4exp.ssm.group_count'] + inner


def entries(g):
    for t in g.tensors:
        m = re.match(r'blk\.(\d+)\.(.*)', t.name)
        if m and int(m.group(1)) >= n:
            continue
        suffix = m.group(2) if m else ''
        split = {'hc_attn_down_inject.weight': ('hc_attn_down.weight', r, 'hc_attn_inject.weight', h),
                 'hc_ffn_down_inject.weight': ('hc_ffn_down.weight', r, 'hc_ffn_inject.weight', h),
                 'ssm_beta_alpha.weight': ('ssm_beta.weight', sv, 'ssm_alpha.weight', sv),
                 'attn_qkv_gate.weight': ('attn_qkv.weight', conv, 'attn_gate.weight', inner)}.get(suffix)
        if not split:
            yield t.name, t.shape, t.type_id, t.offset
            continue
        a, na, b, nb = split
        if len(t.shape) != 2 or t.shape[1] != na + nb:
            raise ValueError(f'{t.name}: unexpected shape {t.shape}')
        row = t.expected_bytes() // t.shape[1]
        prefix = f'blk.{m.group(1)}.'
        yield prefix + a, [t.shape[0], na], t.type_id, t.offset
        yield prefix + b, [t.shape[0], nb], t.type_id, t.offset + row * na


all_entries = [list(entries(g)) for g in files]
total = sum(map(len, all_entries))
for src, g, tensors in zip(paths, files, all_entries):
    dst = out / src.name
    with src.open('rb') as f:
        reader = GGUFFile.__new__(GGUFFile)
        reader._size, reader._pos = src.stat().st_size, 0
        reader._read(f, 24)
        with src.open('rb') as header:
            nmeta = struct.unpack('<Q', header.read(24)[16:24])[0]
        changes = []
        for _ in range(nmeta):
            key = reader._str(f)
            value_start = reader._pos
            reader._value(f)
            if key == 'split.tensors.count':
                changes.append(value_start)
        meta_end = reader._pos
        f.seek(24)
        metadata = bytearray(f.read(meta_end - 24))
        for at in changes:
            typ = struct.unpack_from('<I', metadata, at - 24)[0]
            if typ != 5:
                raise ValueError('unexpected split.tensors.count type')
            struct.pack_into('<i', metadata, at - 20, total)
        with dst.open('wb') as w:
            w.write(struct.pack('<IIQQ', 0x46554747, 3, len(tensors), nmeta))
            w.write(metadata)
            for name, shape, typ, offset in tensors:
                encoded = name.encode()
                w.write(struct.pack('<Q', len(encoded)) + encoded + struct.pack('<I', len(shape)))
                w.write(struct.pack('<' + 'Q' * len(shape), *shape))
                w.write(struct.pack('<IQ', typ, offset))
            w.write(b'\0' * (-w.tell() % g.alignment))
            f.seek(g.data_start)
            while data := f.read(16 << 20):
                w.write(data)
    print(dst, len(tensors), dst.stat().st_size, flush=True)
