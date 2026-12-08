<div align="center">

# strata-um790pro

### Strata, tuned for a Radeon 780M mini PC

[![HIP](https://img.shields.io/badge/HIP-ROCm%2010.1-ED1C24?style=flat&logo=amd&logoColor=white)](um790pro/build.sh)
[![GPU](https://img.shields.io/badge/GPU-Radeon%20780M%20%28gfx1103%29-ED1C24?style=flat&logo=amd&logoColor=white)](#hardware)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-615CED?style=flat)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

**Qwen4-35B-A3B, closer to Q8_0 than the public 4-bit file and 1.35 times as fast on average**

[日本語](README.md)

---

</div>

## Overview

A fork of [Strata](https://github.com/Niko1221/Strata) (MIT). To run Qwen4-35B-A3B on a MINISFORUM UM790 Pro (Ryzen 9 7940HS, integrated Radeon 780M, 64 GB), it changes two things:

- kernels written for the 780M (HIP)
- how the weights are quantized: fewer bits for the matrices that every decode step reads, more bits for the experts that are read only now and then

No model weights are distributed. You download the official files at pinned revisions and build the weights with the scripts in this repository. The rebuilt files are identical (sha256) to the ones that were measured.

This branch (`um790pro`) is one commit on top of upstream `781d7d55a` (2026-12-03). `main` follows upstream. For the app and the installers, see the [upstream README](https://github.com/Niko1221/Strata#readme).

## Results

| | Public UD-Q4_K_XL | This repository |
|---|---:|---:|
| KL from Q8_0 (3,120 positions) | 0.0480 | **0.0467** |
| Decode speed (mean of 5 kinds) | 33.5 tok/s | **45.2 tok/s** |
| Japanese | 30.3 tok/s | 43.5 tok/s |
| English | 33.1 tok/s | 43.9 tok/s |
| Code | 35.8 tok/s | 47.3 tok/s |
| JSON | 35.8 tok/s | 48.1 tok/s |
| Rewrite | 32.4 tok/s | 43.2 tok/s |

- Speed: 256 generated tokens, both variants interleaved five times, medians. MTP drafts up to 3 (probability 0.3 or more), the same 32k draft vocabulary for both.
- KL: mean over 3,120 positions of Q8_0's own answers to 12 questions, against Q8_0's distributions.
- Greedy output with and without drafts was identical for all 5 prompts.
- The numbers for this repository were measured on 2026-12-09 with files rebuilt by the scripts. The KL of UD-Q4_K_XL was measured with the same yardstick on 2026-12-08.

## Features

| What changed | How |
|---|---|
| Experts | When 3 tokens (with drafts) are verified at once, about 15 of the 256 experts are read on average (6 %). All 40 layers are raised to Q5_K and Q6_K with GPTQ on recorded real inputs |
| Matrices read every step | 80 dense matrices to Q5_K, 30 attn_gate to Q4_K, the shared expert to 5 bits with GPTQ: 551 MB less to read per verification step |
| Embeddings | Back to Q8_0: a verification step reads only about 8 KB of them |
| 780M kernels | Dense matrices (Q4_K to Q6_K, fused), hyper-connections, router and shared expert, GDN layers, output layer (a coarse table picks candidates, the top ones are recomputed at 8 bits) |
| Drafts | The official MTP layer, with the draft vocabulary cut to 32,768 tokens common in Japanese and code |
| No Simplified Chinese (optional) | Tokens with characters that Japanese does not use cannot be chosen |

## Pipeline

```mermaid
flowchart LR
  A[Official files<br>pinned revisions and sha256] --> B[Base pack]
  A --> C[Select calibration text]
  B --> D[Record expert inputs<br>and dense correlations]
  C --> D
  D --> E[GPTQ for<br>experts and dense matrices]
  A --> F[Output layer, MTP,<br>Simplified Chinese table]
  E --> G[Built weights]
  F --> G
  G --> H[Generate / API server]
  G --> I[KL and speed checks]
```

## Hardware

- Radeon 780M (gfx1103) with 64 GB shared memory. Measured on a MINISFORUM UM790 Pro (Ryzen 9 7940HS, DDR5-5600, Arch Linux)
- ROCm 10.1 (clang, CMake, Ninja), Python 3.12 with NumPy (OpenBLAS), g++ with OpenMP (AVX2, FMA)
- curl and `hf` (Hugging Face CLI) for the downloads; pyarrow, jinja2 and regex for the calibration selection only
- Disk: about 100 GB of downloads, and about 180 GB more if every intermediate file is kept

Other GPUs and models were not tested.

## Install

```bash
git clone -b um790pro https://github.com/niparato/strata-um790pro.git
cd strata-um790pro
bash um790pro/build.sh
```

This builds the engine for gfx1103 and the shape of Qwen4-35B-A3B (`q4_lite`), with five GPU tests.

## Usage

### 1. Download

```bash
bash um790pro/recipe/download.sh DOWNLOADS
```

It downloads UD-Q4_K_XL, Q8_0 and MTP from unsloth/Qwen4-35B-A3B-GGUF (revision `85a5118`), the tokenizer and the output layer from Qwen/Qwen4-35B-A3B (revision `c93e56b`), and the calibration dataset. The output layer is fetched alone (1 GB) by range requests. Every file is checked by sha256. The current main of the unsloth repository has a different MTP since 2026-12-07.

### 2. Build the weights

```bash
bash um790pro/recipe/all.sh DOWNLOADS OUTPUT
```

On the UM790 Pro the steps add up to about 45 minutes (downloads not counted). Each step's command, time and output sha256 are in [um790pro/RECIPE.md](um790pro/RECIPE.md). Every step was run and checked on the mini PC one by one; `all.sh` has not yet been run in one go.

### 3. Run

```bash
# one answer
python3 um790pro/run/champion.py generate --model OUTPUT --prompt 'Plan half a day in Kyoto'

# API server (OpenAI-compatible, 127.0.0.1:8080 by default)
export STRATA_API_KEY='a secret of your own'
python3 um790pro/run/champion.py serve --model OUTPUT
```

`champion.py` holds every measured setting (environment variables and flags). The context is 16,384 tokens; a longer one takes more of the shared memory.

To keep Simplified-Chinese-only characters out of Japanese answers, set this before starting:

```bash
export STRATA_ZH_BAN=OUTPUT/zh_ban.bin
```

The numbers above were measured without it.

### 4. Check

```bash
bash um790pro/check/unit.sh OUTPUT/head.bin OUTPUT/zh_ban.bin
python3 um790pro/check/evaluate.py --model OUTPUT all
```

It runs the five GPU tests, the KL over 3,120 positions (passes at 0.0480 or less), the draft/no-draft output comparison, and the speed comparison with UD-Q4_K_XL.

## Attribution

- Engine: [Strata](https://github.com/Niko1221/Strata) (Niko1221 and the Strata contributors, MIT)
- Model: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen, Apache 2.0); GGUF files from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- Calibration text: [yasutoshi-lab/qwen3.8-flash-next-self-distillation](https://huggingface.co/datasets/yasutoshi-lab/qwen3.8-flash-next-self-distillation) (prompts from Apache 2.0 datasets, answers under the Qwen Community License 1.0). The text itself is not in this repository
- Chat template for the calibration text: the one embedded in Unsloth's Qwen3.8-Flash-Next GGUF files (Qwen Community License 1.0, [um790pro/recipe/calibration/](um790pro/recipe/calibration/))
- Draft vocabulary: made from token counts of public texts ([sources and licences](um790pro/recipe/draft_vocab/SOURCES.md))
- Quantization: GPTQ ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323))

## License

MIT ([LICENSE](LICENSE)), including upstream Strata's copyright notice. No model weights are in this repository. When you use the weights you build, follow the licences of Qwen4-35B-A3B (Apache 2.0) and of the data listed above.
