# Paired KV experiments

[Eight seeds at 100M and six-model inference](P079.md) · [Results](results/p079/README.md)

[StarV at 100M and GPU kernel analysis](STAR100.md) · [Results](results/star100/README.md)

[Eight-seed V ablations and Triton](V8.md) · [Results](results/v8/README.md)

[Eight seeds and independent V trees at 20M targets](VSPLIT.md) · [Results](results/vsplit/README.md)

[20M K8/V2, K12/V2, independent V trees and prompt reuse](V2.md) · [Results](results/v2/README.md)

[Grouped decode, block reductions and graph memory](DEEP.md) · [Tree K8/V4 vs GQA-2 results](results/deep/README.md)

[Packed projections, compact graphs and Tree K8/V4](FAST.md) · [Three-seed system comparison](results/fast/README.md)

[Preallocated KV, fused attention and graph replay](GRAPH.md) · [Matched GQA-2 system results](results/graph/README.md)

[BF16 inference and benchmark guide](RUNTIME.md) · [Runtime measurements and shallow-tree screen](results/runtime/README.md)

**[Read the eight-seed results and limitations](results/README.md)**

This directory contains a stand-alone implementation of the [study plan](PLAN.md). Run commands from this directory. The original study reused twelve existing evaluations and trained forty-four additional models. Reproduction from a clean checkout trains all fifty-six. Each model consumes 100 million prediction targets. The same data order is shared across methods and seeds.

## Environment

Use Linux and a CUDA GPU with BF16 and PyTorch CUDA Graph support. The experiment used Python 3.12, a PyTorch 2.7 development build with CUDA 12.8, NumPy 1.26.4, PyArrow 19.0.1 and tokenizers 0.21.4. Install a compatible CUDA-enabled PyTorch build, then install the other packages and run the synthetic checks.

```bash
python -m pip install numpy==1.26.4 pyarrow==19.0.1 tokenizers==0.21.4
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
python -m scripts.check
```

The checks exercise the seven methods, gradients, causal masking and compact versus materialized caches. Duplicating the MQA head should reproduce two-head GQA, and the local CLA implementation should match per-layer attention on its first 32 positions. Keep Python assertions enabled. Different kernels and library versions can change floating-point results.

## Data preparation

Obtain the [pinned FineWeb-Edu sample shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) and the GPT-2 [encoder](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/encoder.json) and [merges](https://openaipublic.blob.core.windows.net/gpt-2/encodings/main/vocab.bpe) under their respective terms. Pass the three local files to the preparation command. It checks the source ranges and builds the frozen train, validation and test streams in the ignored datasets directory.

```bash
python -m scripts.prepare /path/to/000_00000.parquet /path/to/encoder.json /path/to/vocab.bpe
```

The code deduplicates normalized text, IDs and URLs and checks for shared contiguous 64-token spans across splits. This filtering does not rule out paraphrases. It requires host memory for the fingerprint arrays. The repository contains no raw corpus or tokenizer files.

## Training and scoring

For one independent run, execute `python -m scripts.train gqa2_6205`. That command trains a full model. For the complete experiment use the following loop. Independent invocations may share a GPU when memory allows. A run with a final checkpoint is skipped. A rolling recovery checkpoint is used for interrupted work. Only seed 6205 retains optimizer state at the final step.

```bash
set -eu
for seed in 6202 6203 6204 6205 6206 6207 6208 6209; do
  for name in residual residualk12v4 residualk8v4 treek12v4 gqa2 mqa cla2; do
    python -m scripts.train "${name}_${seed}"
  done
done
python -m scripts.evaluate
python -m scripts.summarize
```

The evaluation waits for a full set of final checkpoints by checking that all exist before reading the main test set. Keep datasets and generated files under the ignored directories. The training and scoring scripts write local checkpoints, histories, document-level scores and aggregates to `work/`. The release excludes those local artifacts. Recomputed aggregates are written to `work/summary/`. To start an independent rerun use a fresh working directory.
