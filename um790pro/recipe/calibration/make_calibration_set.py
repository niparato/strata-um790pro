"""Build the calibration text that the expert and dense fits read: 2,100 documents of the public dataset
yasutoshi-lab/qwen3.8-flash-next-self-distillation (revision 3eaf695874aac1766fb9b094ce1910eb3f98c03c; prompts from
Apache-2.0 datasets, answers written by Qwen3.8-Flash-Next under the Qwen Community License 1.0), each rendered with
the Flash-Next chat template beside this file and cut into token ids with the model's tokenizer.

  python make_calibration_set.py --dataset DIR --tokenizer DIR --out DIR      (needs pyarrow, numpy>=2, jinja2, regex)

Writes OUT/train/tokens.i32, assistant.u8 (1 = the model wrote it), documents.i64 (starts and the end) and kinds.json.
The fixed seed gives the same bytes every time; RECIPE.md lists their sha256."""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TERMINAL = HERE.parents[2] / "terminal"
sys.path[:0] = [str(TERMINAL), str(TERMINAL / "tools")]
import strata_tokenizer as ST  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--dataset", required=True, type=Path, help="the downloaded dataset (its data/*.parquet)")
p.add_argument("--tokenizer", required=True, type=Path, help="vocab.json, merges.txt and token_type.json: the pack's tokenizer folder")
# Qwen4's own template rejects the efforts low/medium/high of this dataset; the Flash-Next one renders them.
p.add_argument("--template", type=Path, default=HERE / "flash_next_chat_template.jinja")
p.add_argument("--out", required=True, type=Path)
a = p.parse_args()

LONGEST = 2048
# kind -> (domains, mode, most tokens of an answer, documents used, documents skipped before them)
WANTED = {
    "ja": (("japanese",), "no_reasoning", 2500, 900, 40),
    "ja_think": (("japanese",), "reasoning", 2000, 500, 30),
    "code": (("code",), "no_reasoning", 2500, 250, 30),
    "code_think": (("code",), "reasoning", 2000, 80, 0),
    "en": (("english", "general_knowledge"), "no_reasoning", 2500, 250, 30),
    "en_think": (("english", "general_knowledge", "math"), "reasoning", 2000, 120, 0),
}

vocab = json.loads((a.tokenizer / "vocab.json").read_text(encoding="utf-8"))
toks = [None] * len(vocab)
for t, i in vocab.items():
    toks[i] = t
TOK = ST.Tokenizer(toks, (a.tokenizer / "merges.txt").read_text(encoding="utf-8").split("\n"),
                   json.loads((a.tokenizer / "token_type.json").read_text()), "qwen35", None)
TPL = ChatTemplate(a.template)

rows = defaultdict(list)
for f in sorted((a.dataset / "data").glob("*.parquet")):
    for r in pq.read_table(f).to_pylist():
        for kind, (domains, mode, longest, _, _) in WANTED.items():
            if r["domain"] in domains and r["mode"] == mode and 60 <= r["completion_tokens"] <= longest and r["prompt_tokens"] <= 600 and (r["domain"] != "japanese" or r["prompt_lang"] == "ja"):
                rows[kind].append(r)
rng = random.Random(20261203)


def encode(r):
    think = r["mode"] == "reasoning"
    kw = {"enable_thinking": True, "reasoning_effort": r["reasoning_effort"]} if think else {"enable_thinking": False}
    head = TOK.encode(TPL.render([{"role": "user", "content": r["prompt"]}], **kw), parse_special=True)
    body = TOK.encode((r["thinking"].strip() + "\n</think>\n\n" if think else "") + r["response"].strip() + "<|im_end|>", parse_special=True)
    return (head + body)[:LONGEST], len(head)


train = []
for kind, (_, _, _, n, skip) in WANTED.items():
    rng.shuffle(rows[kind])
    # The first `skip` documents of a kind were kept apart as test texts when the set was first made.
    train += [(*encode(r), kind) for r in rows[kind][skip:skip + n]]
rng.shuffle(train)

d = a.out / "train"
d.mkdir(parents=True, exist_ok=True)
ids = np.concatenate([np.array(x, "<i4") for x, _, _ in train])
starts = np.cumsum([0] + [len(x) for x, _, _ in train]).astype("<i8")
mask = np.zeros(len(ids), "u1")
for (x, h, _), s in zip(train, starts):
    mask[s + h:s + len(x)] = 1
ids.tofile(d / "tokens.i32")
mask.tofile(d / "assistant.u8")
starts.tofile(d / "documents.i64")
(d / "kinds.json").write_text(json.dumps([k for _, _, k in train]))
print(f"{len(train)} documents, {len(ids)} tokens, {int(mask.sum())} of them written by the model -> {d}")
