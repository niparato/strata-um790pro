# UM790 Pro recipe

The individual model construction steps below were exercised on the target
using verified local copies of the downloads. The network download and the
one-command sequence have not been run end to end.

## Build

Use ROCm 10.1 with clang, CMake and Ninja, then run:

```sh
bash um790pro/build.sh
```

The build selects gfx1103, q4_lite and Release. It also builds the five GPU
tests.

## Inputs and base pack

Download the pinned inputs on a networked machine with `curl`, Python and
`hf` installed. The command checks the SHA-256 of the model files and
extracts only `lm_head.weight` from the original model by range requests:

```sh
bash um790pro/recipe/download.sh DOWNLOADS
```

The GGUF repository `unsloth/Qwen4-35B-A3B-GGUF` is pinned to revision
`85a51187d937d87d799be9a10fa30732ee31432c`. Its UD-Q4_K_XL and Q8_0
shards and MTP file must use this revision: later files differ. The model
`Qwen/Qwen4-35B-A3B` is pinned to `c93e56b88723044caa5fb44d752795e41f7a0cc8`.
Its `tokenizer-compat/` files go under `DOWNLOADS/tokenizer/`; the head weight
comes from `model-00032-of-00033.safetensors` as `bf16/output.weight.bin`.
The calibration dataset is downloaded at the revision below. The download
script contains and verifies the nine file hashes.

Build the base pack:

```sh
bash um790pro/recipe/base.sh DOWNLOADS OUTPUT
```

This writes `OUTPUT/views/` and `OUTPUT/viewpack/`. On the target machine it
used about 35 GiB and took 115 seconds. `compat-bf16.json` records the input
path and therefore differs when built in another directory.

## Calibration selection

The download step places `yasutoshi-lab/qwen3.8-flash-next-self-distillation`
at revision `3eaf695874aac1766fb9b094ce1910eb3f98c03c` in
`DOWNLOADS/calibration-dataset`. Select the calibration inputs with:

```sh
python3 um790pro/recipe/calibration/make_calibration_set.py \
  --dataset DOWNLOADS/calibration-dataset --tokenizer OUTPUT/viewpack/tokenizer --out OUTPUT/calibration
```

This step needs pyarrow, numpy 2, jinja2 and regex. The text is not shipped.
Keep the accompanying Qwen Community License notice. The following hashes
identify the original calibration selection; the target machine's copy was
checked against them. The selection script was not run in the target job.

| File in `OUTPUT/calibration/train` | SHA-256 |
| --- | --- |
| tokens.i32 | 32042afea3dc94df4b53c1516011c0c87c8c1d02f3b730f24a2d6c288711aa98 |
| documents.i64 | 039c66ffb13729c13686c47146e0aeb1e80f0c8bd636969e404c2389969eb0eb |
| assistant.u8 | 8afdd3ed33539db3f6f161a0d36373584df583f2fef6715ac8bc750b9b073e69 |
| kinds.json | d308f4ca57330852f5c251da3b4ce2a9c9bcc2b96fcaed7e825310e435fa0bba |

## Calibration recordings

These independent steps build a private recorder from a copy of the engine,
then record expert inputs and dense Hessians. They do not alter the engine
used for inference. Give `TRAIN` as the selected `OUTPUT/calibration/train`
directory. The expert recording step verifies the four corpus hashes above.

```sh
bash um790pro/recipe/recorder_build.sh OUTPUT
python3 um790pro/recipe/record_experts.py OUTPUT TRAIN OUTPUT/expert-recordings
python3 um790pro/recipe/dense_hessians.py OUTPUT TRAIN OUTPUT/hessians
```

The expert recordings require at least 36 GiB free; all 80 row and probability
files matched the original hashes on the mini. Recording and inventory took
about 8.5 minutes after compilation. Dense Hessian capture needs about 4 GiB
of RAM and 3.1 GiB of disk, and took 150 seconds after compilation. All 80
Hessian hashes matched. The Hessian capture sets the same tuning variables
as the original capture. The fitted overlays are described below.

## Head

```sh
OMP_NUM_THREADS=12 python3 um790pro/recipe/head.py DOWNLOADS OUTPUT
```

This needs NumPy, g++, OpenMP, and AVX2/FMA. It verifies the BF16 input,
then writes `OUTPUT/head.bin`. On the mini it took 24.6 seconds and produced
671,461,376 bytes, SHA-256
`8ee34aadafe610411cb19d6ce6f63fdb6a8b97efcb3ae4d9324a349e1e6ba537`,
identical to the champion's file. Its temporary float buffer uses 1.9 GiB.

## Auxiliary files and reference

After the base pack, run:

```sh
bash um790pro/recipe/auxiliary.sh DOWNLOADS OUTPUT
python3 um790pro/recipe/quality_ref.py DOWNLOADS OUTPUT
```

The auxiliary step writes the neutral expert profile, MTP pack and ban table;
the 32k draft vocabulary and its sources are under `recipe/draft_vocab/`.
The reference maker uses the Q8 shards, makes split Q8 views and writes twelve
reference answers and their 3,120 logit rows in `OUTPUT/quality/`. It needs
the engine build and the profile. Q8 views use 56 GiB, the Q8 pack 741 MiB,
and the reference 2.9 GiB. Once views existed, the reference run took 237 s.

## Expert and dense overlays

Use 16 CPU threads and a NumPy build using OpenBLAS. The fits depend on the
order and precision of floating-point operations. The target's fit matched the
champion byte for byte.

```sh
export OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=16 MKL_NUM_THREADS=16
for layer in $(seq 0 39); do
  python3 um790pro/recipe/experts.py DOWNLOADS OUTPUT "$layer"
done
python3 um790pro/recipe/assemble_experts.py OUTPUT
python3 um790pro/recipe/dense.py DOWNLOADS OUTPUT OUTPUT/overlays
python3 um790pro/recipe/champion_pack.py OUTPUT
```

The first layer was originally fit without calibration; the remaining layers
use every third recording chunk. The expert layer parts used 22 GiB and took
about 20 minutes; assembling them used another 22 GiB and took 69 seconds.
The dense fit took 298 seconds and 2.43 GiB. The low and high expert shards,
dense shard and expert index matched the champion's SHA-256 values. The Q8
second shard is linked, not copied. Fit intermediates must remain available
until their assembly finishes.

To run the entire sequence after building and downloading, in a new output
directory, use `bash um790pro/recipe/all.sh DOWNLOADS OUTPUT`. It includes the
calibration selection and Q8 reference generation. This full command was not
run on the mini, because its job environment lacks pyarrow.

## Run

After constructing the champion pack, overlays, native pair and head, the
wrapper expects these as `OUTPUT/champion-pack/`, `OUTPUT/overlays/` and
`OUTPUT/head.bin`. Run one answer or start the local server:

```sh
python3 um790pro/run/champion.py generate --model OUTPUT --prompt 'こんにちは'
export STRATA_API_KEY='choose-a-secret'
python3 um790pro/run/champion.py serve --model OUTPUT
```

The context is 16,384 tokens. Larger contexts require more KV storage and
reduce the room available to the expert cache in shared GPU memory.

## Check

```sh
bash um790pro/check/unit.sh OUTPUT/head.bin OUTPUT/zh_ban.bin
python3 um790pro/check/evaluate.py --model OUTPUT all
```

The check uses the rebuilt reference and runs the 3,120-position KL gate,
compares greedy output with and without drafts, then interleaves five stock
and champion speed measurements. It uses the shipped 32k draft vocabulary for
both speed cases. The rebuilt release measured KL 0.0466552 and 45.20 tok/s;
the stock speed was 33.48 tok/s. All five greedy answers matched.

## Output hashes

SHA-256 values below are for the target build. `compat-bf16.json` contains an
input path, so its hash changes with the directory. Tokenizer files are listed
individually; source input hashes are in `recipe/download.sh`.

| Output | SHA-256 |
| --- | --- |
| viewpack/dense.bin | 4b32dbcec8515ed55475e3e7c52069bb9df5174d4ed33e601bf1dba164ab893f |
| viewpack/index.txt | a89392f02ebbd4d31bdd07c2c6cc79acaa5044930b88df169acc459a9c773ac3 |
| viewpack/conversions.json | a3286837e56a06daecbdd66e9f41f841f2e1ec8420854b9715679d3c54ae99ff |
| champion-pack/native_experts.txt | 7d9923d9c24d33dc24b5b42bd1912a0642e36ac9f70161bb6ef50edb1776e685 |
| expert low shard | f40e50b40d76866d1677acfa767f13130797493f6ce5f3e0f6d8951631bdb168 |
| expert high shard | dd48ac50f9113769c6b210cbcc16ae5e7e3cdd5c4369378de52fbd70054a9624 |
| dense first shard | d8e944a9defdf248a5f90c6e19b3119977f2c73df65e78987476fcdc1f2ec4bd |
| dense second shard | 537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e |
| head.bin | 8ee34aadafe610411cb19d6ce6f63fdb6a8b97efcb3ae4d9324a349e1e6ba537 |
| profile.bin | 2d2b771dcf90d3a9d56b0ebb4180717eade94adbf4392308dfe90782040a292c |
| zh_ban.bin | 4d08aaed4a26377f26d86aaae5c5bfdea2661092163420299574496d092bbe8a |
| mtp/dense.bin | 7f66207c81857d01fd6c858aa06df140aa8e1cca2d1f039aae25337e5e4215c5 |
| mtp/dense.txt | dd6da01f1d7a57beeb69bb10c70a9cd131989981e45e46fe6a5baf75443a49f6 |
| mtp/experts.bin | 1a5c664e05796ecb46cf2dccf53f0c8b7725862798f740b88df5fae4ee9b067b |
| mtp/experts.txt | 8765f26a2b1733859fac05904299c432a715c48b655ab78bb5e796bd071cb253 |
| draft vocabulary | 15c9e4a4e61a2445fc3f9bdf21b28e430b517b4e4e02f98d668e897af80ab8bd |
| quality/ref.json | 43e2a49eea1835165e558d3675307015edb3d460f21fb2834f7466245472c2c5 |
| quality/ref.npy | d3d56b15ffa561c8ca2e731e673048fcc6ddc5007108f1f141cdb0986734e296 |
| quality/ref_at.npy | 4efa9f2ec13570b4d18b846d6d775158c6154f0c85dd4d638031fccb96646986 |
| tokenizer/merges.txt | 4ba698529766c7a2f5052083ea10cdf2485577f5237a332ee291054eb11e3332 |
| tokenizer/tokenizer.json | c5894062b96f130c3a75cf9542d734ef08272b8ed272c3683e87df7b33a35490 |
| tokenizer/token_type.json | 4b6efcb1612066847b5ad7522d44908d311484f022bd521f470daa621c29db36 |
| tokenizer/chat_template.jinja | 33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0 |
| tokenizer/vocab.json | 4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4 |
