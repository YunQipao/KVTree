# Packed inference results

[Protocol and reproduction](../../FAST.md) · [Earlier graph study](../graph/README.md) · [Original quality comparison](../README.md)

## One sequence, 2,048 prompt tokens, 32 decode updates

All three methods use the same compact implementation on an A100 SXM4 40 GB with CUDA 12.8, PyTorch 2.7 development build and Triton 3.2. Lower is better in all metric columns. The perplexities are from archived held-out evaluations at the original context length. Each row covers the same three seeds.

| Model | Test PPL | Prefill ms | Decode ms/step | KV capacity MiB | Peak allocated MiB | Peak reserved MiB |
|---|---:|---:|---:|---:|---:|---:|
| GQA-2 | 128.46 | 1.909 | 0.690 | 4.06 | 62.41 | 108 |
| Tree K8/V4 | 120.94 | 2.063 | 0.741 | 3.07 | 62.67 | 112 |
| Tree K12/V4 | 120.10 | 2.055 | 0.739 | 3.63 | 63.33 | 112 |

K8/V4 reduced test perplexity by 5.85% against GQA-2 and increased it by 0.70% against K12/V4. The same ordering holds for both replication samples. The mean negative log likelihood across seeds is exponentiated once per evaluation set. The small sample supports descriptive comparisons only. This experiment does not establish a general tree advantage over other topologies.

Relative to the previous hybrid implementation rerun on these seeds, K8/V4 reduced prompt latency by 26.9%, decode latency by 30.3% and peak allocated memory by 3.0%. GQA-2 also benefited. Both trees had higher prompt and decode medians than matched GQA-2 at every tested shape.

| K8/V4 path | Prefill ms | Decode ms/step | Peak allocated MiB |
|---|---:|---:|---:|
| hybrid | 2.821 | 1.064 | 64.64 |
| packed | 2.618 | 0.876 | 70.64 |
| ordered | 2.618 | 0.749 | 70.64 |
| arena | 2.618 | 0.737 | 67.14 |
| compact, additional pass | 2.063 | 0.741 | 62.67 |

Compact favors prefill and peak memory. The small decode difference from arena is inconclusive. K8/V4 had an initial latency shift in the first compact cell. Its original p90 was 2.617 ms prefill and 0.910 ms decode. All trials remain included. A separate 15-warm-up confirmation gave medians of 2.059 and 0.736 ms for K8/V4, 2.052 and 0.735 ms for K12/V4 and 1.904 and 0.689 ms for GQA-2.

## When allocations fell

K8/V4 had a lower peak allocation in three of seven shapes. Relative reductions were 2.97% at 1 × 8,000, 2.66% at 4 × 2,048 and 4.41% at 4 × 4,096. At the last shape, KV capacity decreased from 32.25 to 23.85 MiB, peak allocation from 152.32 to 145.60 MiB and peak reservation increased from 166 to 170 MiB. Decode took 20.5% longer. Smaller KV state alone does not predict the total allocation, reservation or speed. Lengths above 512 are systems stress tests. No long-context quality claim follows.

The independent profiler counted 169 CUDA activities per K8/V4 decode step for hybrid and 101 for compact. Compact GQA-2 also had 101. In this sample attention-related activities summed to 436 µs for K8/V4 and 381 µs for GQA-2. Profiling includes overhead. Category times cannot replace the synchronized latency measurements.

## Aggregate tables

- [Timing and memory](measurements.csv) contains 69 cells, each with 27 timed trials across three seeds. Times are medians with nearest-rank p10 and p90. Memory columns use maxima, including setup for peak and reserved. The arena_bytes_MiB field reports explicit workspace in MiB. Setup depends on compilation state.
- [Relative changes](paired.csv) use 100 × (Tree / GQA-2 − 1) per mode and shape. Negative values favor Tree. Timing wins count paired seeds with lower medians.
- [Longer warm-up check](confirmation.csv) has 45 observations per model, separate from the main matrix.
- [Correctness](correctness.csv) covers 165 shape and implementation cases, including reuse and overflow guards. For each shared workspace mode the two validation prompts per checkpoint produced 594 full-vocabulary comparisons with zero maximum difference and 576 identical greedy token decisions against the frozen BF16 reference.
- [CUDA activity](profile.csv) groups events heuristically by kernel name. Projection includes fused cache writes and MLP matrix products. [Quality](quality.csv) uses the same three endpoints for all models.

All results describe this hardware, fixed-shape runtime and checkpoint set. No serving throughput, external library speed or whole-device memory claim is implied.
