"""The looped adapter in NumPy, written from the vLLM plugin's modelling code (github.com/alesha-pro/Strata, vllm_looped_qwen38/:
layers.py HCPreFoldedWorkspaceEntry, HCPreFoldedCrossPassMixer, fold_lora_pair; modeling_looped_qwen4_exp.py forward), and what
checks the engine against it.  Everything here is float64 on the checkpoint's own FP32 weights and in its own head order.

  loop_adapter_ref.py kernels  FILE.safetensors CHECK_BINARY PASSES WORKDIR     the GPU code on random rows
  loop_adapter_ref.py capture  FILE.safetensors T1_DIR T2_DIR                   rows a real prompt left (STRATA_KVA_CAPTURE=dir
                               STRATA_KVA_CAPTURE_FP32=1 STRATA_KVA_SPLIT=1) with --loop-passes 1 and 2
  loop_adapter_ref.py identity FILE.safetensors OUT.safetensors [nolora]        an adapter that must change nothing
  loop_adapter_ref.py loud     FILE.safetensors OUT.safetensors FACTOR [NAME,NAME..]  the LoRAs and gates (with NAME in theirs) times FACTOR: a wrong wire shows
"""
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

N, HC, D = 2560, 4, 10240
HK, HV, HD = 16, 48, 128            # GDN key heads, value heads, their width
TARGETS = ["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.out_proj",
           "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate",
           "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"]


class Adapter:
    def __init__(self, path):
        self.path = Path(path)
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.head = json.loads(f.read(n))
            self.data = f.read()
        self.cfg = json.loads(self.path.with_suffix(".json").read_text())["loop_config"]

    def __contains__(self, name):
        return name in self.head

    def get(self, name):
        t = self.head[name]
        a, b = t["data_offsets"]
        assert t["dtype"] == "F32"
        return np.frombuffer(self.data[a:b], "<f4").reshape(t["shape"]).astype(np.float64)


def folded(ad, base, pass_t, rem_t, p, T):
    """base + pass_table[p - 1] + rem_table[T - 1 - p] (the checkpoint's t_max is null: no clamp below the table's end)"""
    a, b = ad.get(pass_t), ad.get(rem_t)
    return (ad.get(base) if base else 1.0) + a[min(p - 1, len(a) - 1)] + b[min(T - 1 - p, len(b) - 1)]


def norm(x, w, eps=1e-6):
    g = x.reshape(len(x), HC, N)
    return (g / np.sqrt(np.mean(g * g, -1, keepdims=True) + eps)).reshape(x.shape) * w


def entry(ad, anchor, s_prev, p, T):
    w = "workspace_entry."
    ns, na = norm(s_prev, ad.get(w + "norm_s.weight")), norm(anchor, ad.get(w + "norm_a.weight"))
    g = anchor.reshape(len(anchor), HC, N)
    s_hat = (ns.reshape(g.shape) * np.sqrt(np.mean(g * g, -1, keepdims=True) + 1e-6)).reshape(ns.shape)
    delta = np.concatenate([ns, na], -1) @ ad.get(w + "entry_a").T @ ad.get(w + "entry_b").T
    gs = np.tanh(folded(ad, w + "g_state_base", w + "g_state_pass", w + "g_state_rem", p, T))
    gm = folded(ad, w + "g_mix_base", w + "g_mix_pass", w + "g_mix_rem", p, T)
    return anchor + gs * (s_hat - anchor) + gm * delta


def mixer(ad, x, m_prev, i, p, T):
    m = f"core_steps.{i}.mixer."
    delta = norm(m_prev, ad.get(m + "norm.weight")) @ ad.get(m + "mix_a").T @ ad.get(m + "mix_b").T
    g = folded(ad, m + "gamma", m + "gamma_pass", m + "gamma_rem", p, T)
    dk = folded(ad, m + "delta_kappa", m + "dkappa_pass", m + "dkappa_rem", p, T)
    return x + dk * x + g * delta


def to_engine_order(v, width, axis=-1):
    """the value heads of the original model (grouped by key head) in the order the GGUF keeps them (tiled)"""
    v = np.moveaxis(v, axis, -1)
    return np.moveaxis(v.reshape(*v.shape[:-1], HK, HV // HK, width).swapaxes(-3, -2).reshape(v.shape), -1, axis)


def lora(ad, x_engine, target, layer, p, T):
    """the delta of one LoRA for activations in the engine's order, the result in the engine's order too"""
    name = TARGETS[target]
    core = p > 0
    pre = f"core_steps.{layer - ad.cfg['core_start']}.layer.{name}" if core else f"coda.{layer - ad.cfg['core_end']}.{name}"
    a, b = ad.get(pre + ".lora_a"), ad.get(pre + ".lora_b")
    gate = folded(ad, "", pre + ".pass_delta", pre + ".rem_delta", p, T) if core else 1.0
    x = x_engine[:, :a.shape[1]]
    if target == 4:                     # out_proj reads the value heads: back to the original order
        k = x.reshape(len(x), HV // HK, HK, HD).swapaxes(1, 2).reshape(x.shape)
        x = k
    y = x @ a.T @ (b * gate * (ad.cfg["lora_alpha"] / len(a))).T
    if target == 0:
        y[:, 2 * HK * HD:] = to_engine_order(y[:, 2 * HK * HD:], HD)
    elif target == 1:
        y = to_engine_order(y, HD)
    elif target in (2, 3):
        y = to_engine_order(y, 1)
    return y


def rms(v):
    return float(np.sqrt(np.mean(np.square(v))))


def report(name, got, ref, start):
    """error against the reference, relative to the rows and to what the step changed"""
    e = got - ref
    print(f"{name:28s} rows rms {rms(ref):9.4f}  change {rms(ref - start):9.3e}  error {rms(e):9.3e} = {rms(e) / rms(ref):8.1e} of the rows, "
          f"{rms(e) / rms(ref - start):8.1e} of the change, worst {np.abs(e).max():9.3e}")
    return rms(e) / rms(ref - start)


def kernels(ad, binary, T, work):
    work = Path(work)
    rng = np.random.default_rng(780)
    n = int(os.environ.get("LOOP_ROWS", "96"))
    # rows shaped like the model's: a few large channels on top of noise, every stream its own size
    size = np.array([1.5, 4.0, 0.3, 11.0]).repeat(N) * np.where(rng.random(D) < 0.002, 30.0, 1.0)
    anchor = (rng.standard_normal((n, D)) * size).astype(np.float32)
    state = (0.6 * anchor + 0.8 * rng.standard_normal((n, D)) * size).astype(np.float32)
    x = (rng.standard_normal((n, 6144)) * np.where(rng.random(6144) < 0.005, 20.0, 1.0)).astype(np.float16).astype(np.float32)
    (work / "in.bin").write_bytes(anchor.tobytes() + state.tobytes() + x.tobytes())
    out = subprocess.run([binary, str(ad.path), str(T), str(work / "in.bin"), str(n), str(work / "out.bin")], check=True,
                         stdout=subprocess.PIPE, text=True).stdout
    data, at = np.fromfile(work / "out.bin", "<f4"), 0
    an, st, xx = anchor.astype(np.float64), state.astype(np.float64), x.astype(np.float64)
    worst = {}
    for line in out.splitlines():
        name, r, c = line.split()
        got = data[at:at + int(r) * int(c)].reshape(int(r), int(c)).astype(np.float64)
        at += got.size
        part = name.split(".")
        if part[0] == "lora":
            p, layer, t = int(part[1][1:]), int(part[2][1:]), int(part[3][1:])
            ref = lora(ad, xx[:len(got)], t, layer, p, T)
            e = report(f"{name} {TARGETS[t].split('.')[-1]}", got, ref, np.zeros_like(ref))
            kind = "LoRA"
        else:
            p, i = int(part[0][1:]), int(part[1][1:])
            a, s = an[:len(got)], st[:len(got)]
            ref = mixer(ad, entry(ad, a, s, p, T) if i == 0 else a, s, i, p, T)
            e = report(name, got, ref, a)
            kind = "entry + mixer, " + part[2] if i == 0 else "mixer, " + part[2]
        worst[kind] = max(worst.get(kind, 0), e)
    assert at == data.size
    print("worst error relative to the change:", {k: f"{v:.1e}" for k, v in worst.items()})


def capture(ad, d1, d2):
    load = lambda d, l: np.fromfile(Path(d) / f"L{l}.bin", "<f4").reshape(-1, D)
    cs, ce = ad.cfg["core_start"], ad.cfg["core_end"]
    anchor, m0 = load(d1, cs), load(d1, ce)          # what enters the core and what enters the layer behind it, one pass
    for l in (1, cs, ce - 1):
        same = np.array_equal(load(d1, l), load(d2, l))
        print(f"rows entering layer {l} on the first pass: one pass and two passes {'bit-identical' if same else 'DIFFER'}")
    got = load(d2, 48 + cs).astype(np.float64)       # entering the core's first layer on the second pass, behind entry and mixer
    a, m = anchor.astype(np.float64), m0.astype(np.float64)
    report("second pass, first layer", got, mixer(ad, entry(ad, a, m, 1, 2), m, 0, 1, 2), a)
    print(f"({len(got)} rows of a real prompt)")


def rewrite(ad, out, change, drop=lambda k: False):
    head, blob, at = {}, [], 0
    for k, t in ad.head.items():
        if k == "__metadata__" or drop(k):
            continue
        a, b = t["data_offsets"]
        v = change(k, np.frombuffer(ad.data[a:b], "<f4").copy()).astype("<f4").tobytes()
        head[k] = {"dtype": "F32", "shape": t["shape"], "data_offsets": [at, at + len(v)]}
        blob.append(v)
        at += len(v)
    h = json.dumps(head).encode()
    h += b" " * (-len(h) % 8)
    Path(out).write_bytes(struct.pack("<Q", len(h)) + h + b"".join(blob))
    shutil.copy(ad.path.with_suffix(".json"), Path(out).with_suffix(".json"))


GATES = ("g_state", "g_mix", "gamma", "kappa", "lora_b")
if __name__ == "__main__":
    cmd, ad, rest = sys.argv[1], Adapter(sys.argv[2]), sys.argv[3:]
    if cmd == "kernels":
        kernels(ad, rest[0], int(rest[1]), rest[2])
    elif cmd == "capture":
        capture(ad, *rest)
    elif cmd == "identity":
        rewrite(ad, rest[0], lambda k, v: v * 0 if any(g in k for g in GATES) else v, lambda k: len(rest) > 1 and "lora" in k)
    elif cmd == "loud":
        only = rest[2].split(",") if len(rest) > 2 else [""]
        rewrite(ad, rest[0], lambda k, v: v * float(rest[1]) if any(g in k for g in GATES) and any(o in k for o in only) else v)
    else:
        raise SystemExit(__doc__)
