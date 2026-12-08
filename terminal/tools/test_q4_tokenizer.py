import ast
import json
import random
import unittest
from pathlib import Path

import regex
import strata_tokenizer as ST


class Q4TokenizerTest(unittest.TestCase):
    def test_official_ids(self):
        path = Path(__file__).resolve().parents[2] / 'notes/qwen4-tokenizer/tokenizer.json'
        spec = json.loads(path.read_text(encoding='utf-8'))
        vocab = spec['model']['vocab']
        ranks = {tuple(m.split(' ') if isinstance(m, str) else m): i for i, m in enumerate(spec['model']['merges'])}
        tree = ast.parse((path.parent / 'tokenization_qwen4.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Qwen4Tokenizer')
        pattern = next(ast.literal_eval(n.value) for n in cls.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'pat_str' for t in n.targets))
        def oracle(text):
            out = []
            for piece in regex.findall(pattern, text):
                chars = [ST.BYTE_TO_UNICODE[b] for b in piece.encode('utf-8')]
                while len(chars) > 1:
                    rank, i = min((ranks.get((chars[i], chars[i + 1]), len(ranks)), i) for i in range(len(chars) - 1))
                    if rank == len(ranks):
                        break
                    chars[i:i + 2] = [chars[i] + chars[i + 1]]
                out.extend(vocab[c] for c in chars)
            return out
        ours = ST.Tokenizer.from_hf(path, pre='qwen4')
        parts = ['日本語', 'か\u3099', 'が', 'は\u309a', 'é', 'e\u0301', '😀', '👩‍💻',
                 'def f(x):\n    return x + 1', '0123456789', '  ', '\t', '\r\n', "don't", '🌸']
        rng = random.Random(42)
        samples = parts + [''.join(rng.choices(parts, k=rng.randrange(1, 12))) for _ in range(500)]
        for text in samples:
            self.assertEqual(ours.encode(text), oracle(text), repr(text))
        self.assertNotEqual(ours.encode('が'), ours.encode('か\u3099'))


if __name__ == '__main__':
    unittest.main()
