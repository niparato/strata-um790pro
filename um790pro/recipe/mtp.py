"""Convert the MTP GGUF into the runtime pack without changing quantized blocks."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'terminal/tools'))
from gguf_reader import GGUFFile
from iq_pack import bf16_bytes

path, out = map(Path, sys.argv[1:3])
out.mkdir(parents=True, exist_ok=True)
g = GGUFFile(path)
tensors = {t.name: t for t in g.tensors}
prefix = 'blk.40.'
N, FF, NE, HC, R = 2048, 512, 256, 4, 256


def data(name):
    t = tensors[prefix + name]
    with path.open('rb') as f:
        f.seek(g.data_start + t.offset)
        raw = f.read(t.expected_bytes())
    if len(raw) != t.expected_bytes():
        raise ValueError('truncated ' + t.name)
    return t, raw


experts = [data(x) for x in ('ffn_gate_exps.weight', 'ffn_up_exps.weight', 'ffn_down_exps.weight')]
for (t, raw), shape in zip(experts, ([N, FF, NE], [N, FF, NE], [FF, N, NE])):
    assert t.shape == shape and t.type_name == 'Q8_0', (t.name, t.shape, t.type_name)
sizes = [len(raw) // NE for _, raw in experts]
with (out / 'experts.bin').open('wb') as f:
    for i in range(NE):
        for (_, raw), size in zip(experts, sizes):
            f.write(raw[i * size:(i + 1) * size])
blob = sum(sizes)
(out / 'experts.txt').write_text(f'format native\ngu_type 8\nd_type 8\nn_expert {NE}\nn_embd {N}\nn_ff {FF}\nblob_bytes {blob}\n')
del experts

items = []
def add(name, kind, rows, cols, raw):
    items.append((name, kind, rows, cols, raw))


def plain(source, dest, kind):
    t, raw = data(source)
    if kind == 'bf16':
        raw = bf16_bytes(np.frombuffer(raw, dtype=np.uint8), t.type_name)
    else:
        assert t.type_name == {'q8_0': 'Q8_0', 'f32': 'F32'}[kind], (source, t.type_name)
    rows, cols = (1, t.shape[0]) if len(t.shape) == 1 else (t.shape[1], t.shape[0])
    add(dest, kind, rows, cols, raw)


for src, dst in [('attn_q.weight','self_attn.q_proj.weight'), ('attn_k.weight','self_attn.k_proj.weight'),
                 ('attn_v.weight','self_attn.v_proj.weight'), ('attn_output.weight','self_attn.o_proj.weight'),
                 ('ffn_gate_shexp.weight','mlp.shared_expert.gate_proj.weight'),
                 ('ffn_up_shexp.weight','mlp.shared_expert.up_proj.weight'),
                 ('ffn_down_shexp.weight','mlp.shared_expert.down_proj.weight')]:
    plain(src, dst, 'q8_0')
for src, dst in [('attn_q_norm.weight','self_attn.q_norm.weight'), ('attn_k_norm.weight','self_attn.k_norm.weight'),
                 ('nextn.enorm.weight','pre_fc_norm_embedding.weight'), ('nextn.hnorm.weight','pre_fc_norm_hidden.weight'),
                 ('hc_attn_norm.weight','attn_hyper_connection.hc_norm.weight'),
                 ('hc_ffn_norm.weight','mlp_hyper_connection.hc_norm.weight'),
                 ('nextn.hc_head_norm.weight','hyper_connection_mixer.hc_norm.weight')]:
    plain(src, dst, 'f32')
for src, dst in [('ffn_gate_inp.weight','mlp.gate.weight'), ('ffn_gate_inp_shexp.weight','mlp.shared_expert_gate.weight'),
                 ('hc_attn_up.weight','attn_hyper_connection.input_mix_weight_up.weight'),
                 ('hc_ffn_up.weight','mlp_hyper_connection.input_mix_weight_up.weight'),
                 ('nextn.hc_head_down.weight','hyper_connection_mixer.input_mix_weight_down.weight'),
                 ('nextn.hc_head_up.weight','hyper_connection_mixer.input_mix_weight_up.weight')]:
    plain(src, dst, 'bf16')
for stage, dest in [('attn', 'attn_hyper_connection'), ('ffn', 'mlp_hyper_connection')]:
    t, raw = data('hc_' + stage + '_down_inject.weight')
    assert t.shape == [N * HC, R + HC] and t.type_name == 'Q8_0'
    row = N * HC // 32 * 34
    add(dest + '.input_mix_weight_down.weight', 'bf16', R, N * HC,
        bf16_bytes(np.frombuffer(raw[:R * row], dtype=np.uint8), 'Q8_0'))
    add(dest + '.block_inject_weight.weight', 'bf16', HC, N * HC,
        bf16_bytes(np.frombuffer(raw[R * row:], dtype=np.uint8), 'Q8_0'))

t, raw = data('nextn.eh_proj.weight')
assert t.shape == [2 * N, N] and t.type_name == 'Q8_0'
row = N // 32 * 34
mat = np.frombuffer(raw, dtype=np.uint8).reshape(N, 2 * row)
add('fc_embedding.weight', 'q8_0', N, N, mat[:, :row].copy().tobytes())
add('fc_hidden.weight', 'q8_0', N, N, mat[:, row:].copy().tobytes())
lines = []
with (out / 'dense.bin').open('wb') as f:
    for name, kind, rows, cols, raw in items:
        f.write(b'\0' * (-f.tell() % 256))
        off = f.tell()
        f.write(raw)
        lines.append(f'{name} {kind} {rows} {cols} {off} {len(raw)}')
(out / 'dense.txt').write_text('\n'.join(lines) + '\n')
print('experts', NE, 'blob bytes', blob, 'dense tensors', len(items), flush=True)
print('\n'.join(lines))
