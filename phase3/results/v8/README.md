# Eight-seed V study

[Methods](../../V8.md) · [Quality](quality.csv) · [Paired comparisons](pairs.csv) · [Training curves](learning.csv) · [Inference](performance.csv) · [Relative latency and memory](speed_pairs.csv) · [Correctness](checks.csv)

Each run trains on 20M targets. We add 15 runs and reuse 33. Perplexity is the exponential of mean test NLL. Lower is better. Cache capacity is for one BF16 prompt of 2,048 tokens including local tails.

| Model | Original 3 | Added 5 | All 8 | KV MiB | Wins over T82 |
|---|---:|---:|---:|---:|---:|
| Joint | 258.06 | 257.94 | 257.98 | 2.750 | 7 |
| StarV | 258.32 | 257.85 | 258.03 | 2.750 | 7 |
| RankV | 258.31 | 260.89 | 259.92 | 2.750 | 6 |
| T84 | 259.40 | 260.74 | 260.24 | 3.023 | 4 |
| T82 | 260.21 | 260.75 | 260.55 | 2.750 | — |
| C82 | 264.62 | 266.41 | 265.74 | 2.750 | 0 |

StarV and Joint lowered eight-seed perplexity by 0.97% and 0.98% against T82. The paired 95% seed intervals were −1.84% to −0.08% and −1.83% to −0.13%. Both beat C82 in all eight pairs. Joint versus StarV differed by −0.017% with an interval of −0.69% to +0.66%. The five added seeds alone favored both designs on average, with intervals crossing zero. Comparisons are unadjusted for multiplicity and limited to the 20M horizon.

RankV improved the first three seeds by 0.73% on average but regressed 0.057% on the added five. The previous inference that rank redistribution drove most of the gain is unsupported by this replication. StarV achieved comparable quality with uniform ranks. Isolating rank effects within Joint still requires matching its exact shallow topology across all eight seeds.

## BF16 Triton

Compared with T82 in this session, StarV reduced median decode latency by 0.34% to 3.09% across seven workloads. Prefill changed by less than 0.3%. RankV increased decode latency by 1.47% to 4.30%. Peak allocations were effectively unchanged. T82 decode drift between sessions was up to about 0.64%, so small differences warrant caution. At batch 4 and length 4096, StarV used 6.92% less peak allocated memory than historical GQA2 while decode latency was 17.17% higher. All 6,534 fixed positions and 1,152 greedy tokens in the new tests matched their respective BF16 references.

StarV, RankV and T82 were measured here. Joint, GQA2 and T82_prior are historical measurements. Each row summarizes 27 trials and reports medians for time and maxima for memory including graph setup. The GQA2 weights are a systems control only.
