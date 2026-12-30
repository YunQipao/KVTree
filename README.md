# KV Cache Reproduction Benchmarks

This repository contains Phase 2 baseline experiments for existing KV cache methods. Read [the baseline register](BASELINES.md), [benchmark protocol](BENCHMARKS.md), and [KVPath reproduction notes](REPRODUCTION.md) for the experiment scope and procedures.

## Phase 2.5 public benchmark tools

Run the [precision audit and decode benchmarks](PUBLIC_BENCHMARKS.md) for GQA, CLA and residual KVPath. The standalone xKV adapters cover reference quality and upstream attention microbenchmarks. The public branch contains code and reproducibility instructions. Checkpoints, evaluation outputs and research logs stay local.

## Phase 3 paired KV experiments

See [Phase 3](phase3/README.md) for a reproducible eight-seed comparison of three residual chains, a balanced tree, two-head grouped-query attention, multi-query attention and a local-window cross-layer baseline. The [study plan](phase3/PLAN.md) describes the paired evaluation, uncertainty estimates and cache accounting. See the [eight-seed results](phase3/results/README.md) for the measured trade-offs and limitations.

The [packed inference study](phase3/FAST.md) adds Tree K8/V4 and compares two tree ranks with equally optimized GQA-2. See the [aggregate measurements](phase3/results/fast/README.md).

The [grouped decoding study](phase3/DEEP.md) evaluates reconstruction fusion, parallel reductions and CUDA Graph allocation. See the [dynamic and optimized baselines](phase3/results/deep/README.md).
