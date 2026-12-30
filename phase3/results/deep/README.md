# Tree K8/V4 and GQA-2 decoding

[Study design and reproduction](../../DEEP.md) · [Previous three-seed quality results](../fast/quality.csv)

All results were measured on an A100 SXM4 40 GB with CUDA 12.8, PyTorch 2.7 development build and Triton 3.2. Each cell covers three paired seeds and 27 timed observations. The seven tested workloads all favored GQA-2 for median prefill and decode time, even when each architecture selects its own fastest tested exact decode variant per shape. Tree used less peak allocated memory in three larger workloads.

## One sequence of 2,048 inputs

The original dynamic-cache comparison quantifies the combined effect of the runtime changes. The graph rows compare the same general engineering choices. Only the tree model reconstructs historical KV from low-rank updates. The split row changes numerical behavior.

| Path | Tree prefill ms | GQA prefill ms | Tree decode ms | GQA decode ms | Tree peak MiB | GQA peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| Dynamic BF16 | 8.202 | 5.728 | 7.842 | 5.289 | 77.32 | 71.96 |
| Previous compact | 2.058 | 1.906 | 0.733 | 0.690 | 62.67 | 62.41 |
| Explicit pool | 2.061 | 1.911 | 0.737 | 0.690 | 61.81 | 61.55 |
| Fused solo | 2.065 | 1.913 | 1.804 | 1.139 | 61.81 | 61.55 |
| Fused group | 2.061 | 1.910 | 1.804 | 1.149 | 61.81 | 61.55 |
| Ordered tiles | 2.060 | 1.910 | 0.747 | 0.731 | 61.81 | 61.55 |
| Relay, follow-up | 2.059 | 1.942 | 0.746 | 0.702 | 61.02 | 60.62 |
| Split, approximate | 2.060 | 1.912 | 0.503 | 0.458 | 61.81 | 61.55 |

Direct fusion cut the number of CUDA activities from 102 to 94 per decode update relative to pool. The long serial scan was slower. Sharing queries alone did little to change this. Parallel tiles with ordered reduction recovered much of that cost. The original compact path remains competitive for latency. The relay follow-up reduced peak allocation but offered no clear speed gain.

The previous study measured test perplexities of 120.94 for Tree and 128.46 for GQA-2, using the same seeds and a training length of 512. Longer prompts are performance stress tests. In the present dynamic-cache run the local residual Chain K8/V4 took 8.215 ms for prefill and 7.855 ms per update, with a 75.33 MiB peak. This is a local architectural control. The original [KVPath study](https://arxiv.org/pdf/2611.16072) used different scales and reported compact cache storage and quality. The authors discuss the absence of throughput benchmarks in Section 4.

## Memory and numerical behavior

At the primary shape, explicit storage reduced graph-private segments from 24 MiB to zero for both methods. The corresponding PyTorch allocation counts inside each captured forward went from 35 to zero. Slot storage still takes memory. Peak reservation for Tree fell from 112 to 88 MiB with pool, and to 78 MiB in the separate relay run. Reservations depend on allocator history.

| Relay workload | Tree allocated MiB | GQA allocated MiB | Tree reserved MiB | GQA reserved MiB | Tree decode overhead |
|---|---:|---:|---:|---:|---:|
| 1 × 8,000 | 88.55 | 91.52 | 98 | 118 | 9.27% |
| 4 × 2,048 | 91.83 | 94.54 | 100 | 118 | 16.74% |
| 4 × 4,096 | 128.71 | 135.86 | 140 | 144 | 20.10% |

Pool, solo, group, tiles and relay reproduced every checked BF16 vocabulary vector. For each model and path the checks covered 802 boundary positions and 396 real-document positions. Greedy comparison covered 384 tokens across 12 continuations. Split changed two fixed-input top predictions per architecture. Free-running greedy output changed in one Tree continuation (26 token positions) and three GQA continuations (50 positions). Split is excluded from all exact speed claims.

## Aggregate files

- [Dynamic cache](dynamic.csv) and [graph implementations](measurements.csv) give median latency, nearest-rank p10 and p90, and maximum allocator peaks. The dynamic cache column measures prompt storage. Graph capacities include room for 32 additional tokens.
- [Relative differences](paired.csv) give 100 × (Tree / GQA-2 − 1) on each path. Negative values favor Tree. Timing wins count seed pairs with lower medians.
- [Correctness](correctness.csv) separates positions with any differing logit, changed top predictions and divergent greedy continuations.
- [Allocation probe](allocator.csv) includes PyTorch requests inside graph capture and separate profiler activity counts. The profiler has overhead and its times do not estimate end-to-end latency.
