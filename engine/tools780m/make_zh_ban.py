"""Build ZHBAN001 from a byte-level BPE tokenizer.json (Python standard codecs).
Usage: python engine/tools780m/make_zh_ban.py tokenizer.json output.bin
The file embeds the codec rule, tokenizer SHA256, byte DFA, token bytes and masks.
"""
import hashlib
import json
import struct
import sys
from pathlib import Path


def characters():
    gb = set()
    for a in range(0xA1, 0xF8):
        for b in range(0xA1, 0xFF):
            try:
                c = bytes((a, b)).decode('gb2312')
            except UnicodeDecodeError:
                continue
            try:
                c.encode('euc_jis_2004')
            except UnicodeEncodeError:
                gb.add(c)
    return gb


def pieces(tok):
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + len(cs) - 188)
    inv = dict(zip(map(chr, cs), bs))
    result = {i: bytes(inv[c] for c in s) for s, i in tok['model']['vocab'].items()}
    for t in tok.get('added_tokens', []):
        result[t['id']] = t['content'].encode('utf-8')
    if sorted(result) != list(range(len(result))):
        raise ValueError('token ids must be contiguous')
    return [result[i] for i in range(len(result))]


def build(source, dest, vocab=None):
    raw = Path(source).read_bytes()
    tok = json.loads(raw)
    data = pieces(tok)
    if vocab is not None:
        if int(vocab) < len(data):
            raise ValueError('model vocabulary smaller than tokenizer')
        data += [b''] * (int(vocab) - len(data))
    bad = {c.encode('utf-8') for c in characters()}
    prefixes = [b''] + sorted({b[:i] for b in bad for i in range(1, len(b))})
    states = {p: i for i, p in enumerate(prefixes)}
    trans = []
    for p in prefixes:
        for b in range(256):
            s = p + bytes((b,))
            hit = s in bad
            while s not in states:
                s = s[1:]
            trans.append(states[s] | (0x8000 if hit else 0))
    words = (len(data) + 31) // 32
    masks = []
    for state in range(len(prefixes)):
        mask = [0] * words
        for i, token in enumerate(data):
            s, hit = state, False
            for b in token:
                t = trans[s * 256 + b]
                hit |= bool(t & 0x8000)
                s = t & 0x7fff
            if hit:
                mask[i // 32] |= 1 << (i % 32)
        masks.extend(mask)
    metadata = json.dumps({'rule': 'GB2312 encodable, euc_jis_2004 unencodable',
                           'tokenizer_sha256': hashlib.sha256(raw).hexdigest(),
                           'generator': 'engine/tools780m/make_zh_ban.py',
                           'python': sys.version, 'characters': len(bad)}, sort_keys=True).encode()
    offsets = [0]
    for t in data:
        offsets.append(offsets[-1] + len(t))
    with open(dest, 'wb') as f:
        f.write(struct.pack('<8sIIII', b'ZHBAN001', len(data), len(prefixes), offsets[-1], len(metadata)))
        f.write(metadata)
        f.write(struct.pack('<' + 'H' * len(trans), *trans))
        f.write(struct.pack('<' + 'I' * len(offsets), *offsets))
        f.write(b''.join(data))
        f.write(struct.pack('<' + 'I' * len(masks), *masks))
    print(json.dumps({'vocab': len(data), 'states': len(prefixes), 'characters': len(bad),
                      'always_banned': sum(x.bit_count() for x in masks[:words]), 'bytes': Path(dest).stat().st_size}))


if __name__ == '__main__':
    build(*sys.argv[1:])
