<div align="center">

# strata-um790pro

### Strata を Radeon 780M のミニ PC 向けに作り込んだ LLM 推論エンジン

[![HIP](https://img.shields.io/badge/HIP-ROCm%2010.1-ED1C24?style=flat&logo=amd&logoColor=white)](um790pro/build.sh)
[![GPU](https://img.shields.io/badge/GPU-Radeon%20780M%20%28gfx1103%29-ED1C24?style=flat&logo=amd&logoColor=white)](#動かす機械)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B-615CED?style=flat)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat)](LICENSE)

**Qwen4-35B-A3B を、公開の 4 ビット版より小さいずれのまま、平均 1.35 倍の速さで動かす**

[English](README_en.md)

---

</div>

## 概要

[Strata](https://github.com/Niko1221/Strata) (MIT) のフォークです。MINISFORUM UM790 Pro (Ryzen 9 7940HS、内蔵 GPU Radeon 780M、メモリ 64 GB) で Qwen4-35B-A3B を動かすために、次の 2 つを変えました。

- 780M 専用の計算の部品 (HIP)
- 重みの詰め方。生成の 1 回ごとに必ず読む行列を削り、ときどきしか読まない専門家にビットを回す

重みのファイルは配っていません。公式のファイルを版を決めて取り寄せ、このリポジトリの台本で作ります。作り直したファイルは、測った時のファイルと sha256 まで同じになります。

このブランチ (`um790pro`) は、本家の `781d7d55a` (2026-12-03) に変更を 1 つ載せた物です。`main` は本家のままです。本家のアプリやインストーラーの使い方は、[本家の README](https://github.com/Niko1221/Strata#readme) を見てください。

## 測った結果

| | 公開の UD-Q4_K_XL | このリポジトリ |
|---|---:|---:|
| Q8_0 からのずれ (KL、3,120 か所) | 0.0480 | **0.0467** |
| 生成の速さ (5 種の平均) | 33.5 tok/s | **45.2 tok/s** |
| 日本語 | 30.3 tok/s | 43.5 tok/s |
| 英語 | 33.1 tok/s | 43.9 tok/s |
| コード | 35.8 tok/s | 47.3 tok/s |
| JSON | 35.8 tok/s | 48.1 tok/s |
| 書き直し | 32.4 tok/s | 43.2 tok/s |

- 速さ: 256 トークンの生成を両方 5 回ずつ交互に流した中央値です。MTP の下書きは 3 つまで (確率 0.3 以上)、下書きの語彙 (32k) は両方とも同じ物を使いました。
- KL: 12 本の質問に Q8_0 が答えた文の 3,120 か所で、Q8_0 の出力の分布と比べた平均です。
- 下書きありとなしで、貪欲に選んだ出力は 5 題とも同じでした。
- このリポジトリの数は、台本で作り直したファイルで 2026-12-09 に測った値です。UD-Q4_K_XL の KL は、同じ物差しで 2026-12-08 に測りました。

## 特徴

| 変えた所 | 中身 |
|---|---|
| 専門家 | 下書きを含めて 3 トークンを 1 度に確かめる時、256 個のうち読まれるのは平均約 15 個 (6%)。40 層全部を、実際の入力の相関を使う GPTQ で Q5_K と Q6_K に上げた |
| 必ず読む行列 | 密な行列 80 個を Q5_K、attn_gate 30 個を Q4_K、共有の専門家を GPTQ で 5 ビットにした。1 度の確かめで読む量が 551 MB 減る |
| 埋め込み | 1 度の確かめで約 8 KB しか読まないので、Q8_0 に戻した |
| 780M 専用の部品 | 密な行列 (Q4_K〜Q6_K をまとめて計算)、ハイパーコネクション、振り分けと共有の専門家、GDN の層、出力層 (粗い表で候補を絞り、上位だけ 8 ビットで計算し直す) |
| 下書き | 公式の MTP の層。下書きの語彙を、日本語とコードによく出る 32,768 個に絞る |
| 簡体字を出さない (任意) | 日本語では使わない字を含むトークンを選ばせない |

## 処理フロー

```mermaid
flowchart LR
  A[公式のファイル<br>版と sha256 を固定] --> B[土台の pack]
  A --> C[較正の文章を選ぶ]
  B --> D[専門家の入力と<br>密な行列の相関を記録]
  C --> D
  D --> E[GPTQ で<br>専門家と密な行列を詰める]
  A --> F[出力層・MTP・<br>簡体字の表]
  E --> G[できた重み]
  F --> G
  G --> H[生成・API サーバー]
  G --> I[KL と速さの確かめ]
```

## 動かす機械

- Radeon 780M (gfx1103)、メモリ 64 GB (GPU と共用)。測った機械は MINISFORUM UM790 Pro (Ryzen 9 7940HS、DDR5-5600、Arch Linux)
- ROCm 10.1 (clang・CMake・Ninja)、Python 3.12 と NumPy (OpenBLAS)、g++ と OpenMP (AVX2・FMA)
- 取り寄せに curl と `hf` (Hugging Face の CLI)。較正の文章を選ぶ段だけ pyarrow・jinja2・regex
- ディスク: 取り寄せる物が約 100 GB。作る途中のファイルを全部残すと、さらに約 180 GB

ほかの GPU とモデルでは確かめていません。

## インストール

```bash
git clone -b um790pro https://github.com/niparato/strata-um790pro.git
cd strata-um790pro
bash um790pro/build.sh
```

組み立てるのは、gfx1103 と Qwen4-35B-A3B の形 (`q4_lite`) のエンジンと、GPU の試験 5 つです。

## 使い方

### 1. 取り寄せる

```bash
bash um790pro/recipe/download.sh DOWNLOADS
```

取り寄せるのは、unsloth/Qwen4-35B-A3B-GGUF (版 `85a5118`) の UD-Q4_K_XL・Q8_0・MTP、Qwen/Qwen4-35B-A3B (版 `c93e56b`) の語彙と出力層、較正の元のデータセットです。出力層は 1 GB だけを範囲指定で取り寄せます。どれも sha256 を確かめます。unsloth の今の main は 2026-12-07 に MTP が差し替わっていて、ここで使う物と違います。

### 2. 重みを作る

```bash
bash um790pro/recipe/all.sh DOWNLOADS OUTPUT
```

UM790 Pro では、各段を足して 45 分ほどでした (取り寄せを除く)。段ごとの命令、かかった時間、できるファイルの sha256 は [um790pro/RECIPE.md](um790pro/RECIPE.md) にあります。各段はミニ PC で 1 つずつ流して確かめましたが、`all.sh` で通しに流した事はまだありません。

### 3. 動かす

```bash
# 1 回だけ答えさせる
python3 um790pro/run/champion.py generate --model OUTPUT --prompt '京都を半日で回る順番を考えて'

# API サーバー (OpenAI 互換。既定で 127.0.0.1:8080 だけで受ける)
export STRATA_API_KEY='自分で決めた鍵'
python3 um790pro/run/champion.py serve --model OUTPUT
```

測った時の設定 (環境変数とフラグ) は全部 `champion.py` に入っています。文脈の長さは 16,384 トークンです。長くすると、その分だけ共用のメモリを使います。

簡体字を出さないようにするには、起動の前に次を設定します。

```bash
export STRATA_ZH_BAN=OUTPUT/zh_ban.bin
```

上の表の数は、これを設定しないで測った値です。

### 4. 確かめる

```bash
bash um790pro/check/unit.sh OUTPUT/head.bin OUTPUT/zh_ban.bin
python3 um790pro/check/evaluate.py --model OUTPUT all
```

GPU の試験 5 つ、3,120 か所の KL (0.0480 以下で合格)、下書きありとなしの出力の一致、UD-Q4_K_XL との速さの比べを流します。

## Attribution

- 土台のエンジン: [Strata](https://github.com/Niko1221/Strata) (Niko1221 and the Strata contributors、MIT)
- モデル: [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen、Apache 2.0)。GGUF のファイルは [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
- 較正の文章: [yasutoshi-lab/qwen3.8-flash-next-self-distillation](https://huggingface.co/datasets/yasutoshi-lab/qwen3.8-flash-next-self-distillation) (質問は Apache 2.0 のデータセット、答えは Qwen Community License 1.0)。文章そのものはこのリポジトリに入れていません
- 較正の文章を整える会話の型: Unsloth の Qwen3.8-Flash-Next の GGUF に入っていた物 (Qwen Community License 1.0、[um790pro/recipe/calibration/](um790pro/recipe/calibration/))
- 下書きの語彙: 公開の文章でトークンの数を数えて作った物 ([出どころと許諾](um790pro/recipe/draft_vocab/SOURCES.md))
- 詰め方: GPTQ ([arXiv:2210.17323](https://arxiv.org/abs/2210.17323))

## ライセンス

MIT です ([LICENSE](LICENSE))。本家の Strata の著作権表示を含みます。モデルの重みはこのリポジトリに入っていません。作った重みを使う時は、Qwen4-35B-A3B (Apache 2.0) と、上に挙げた各データの許諾に従ってください。
