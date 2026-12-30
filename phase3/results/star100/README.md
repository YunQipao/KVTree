# StarV at 100M targets

[Methods](../../STAR100.md) · [All quality results](quality.csv) · [Paired contrasts](pairs.csv) · [Mini-validation curves](learning.csv) · [Timings](performance.csv) · [GPU activities](profile.csv) · [Numerical checks](checks.csv)

| Matched arm | Validation PPL | Test PPL | BF16 prompt MiB |
|---|---:|---:|---:|
| C82 | 116.63 | 120.24 | 2.750 |
| T82 | 117.90 | 121.57 | 2.750 |
| Joint | 118.18 | 121.82 | 2.750 |
| StarV | 118.47 | 121.96 | 2.750 |
| GQA-2 reference | 124.77 | 128.46 | 4.000 |

StarV went from 258.32 vs 264.62 for C82 at 20M to 121.96 vs 120.24 at 100M using the same three seeds. All three long runs favored C82. StarV perplexity was 1.43% higher with a paired 95% seed interval of −0.29% to +3.18%. Against GQA-2, StarV saved 31.26% of prompt cache and lowered mean perplexity by 5.06% with a seed interval of −9.94% to +0.09%. Both intervals include zero. The short and long schedules differ. The learning table uses only the first segment of 128 validation documents within the long schedule.

## System comparison

Residual fusion and remote key reuse reduced StarV median decode latency by 3.72% to 11.10% versus relay. At batch four and prompt length 4096, key reuse alone reduced latency by 9.41% versus fused StarV and borrowed 34.45 MiB from its existing workspace. Compared with fused GQA-2, the combined path used 6.92% less peak allocated memory at this shape but took 6.57% longer per decode step. No measured shape beat fused GQA-2 on latency.

At this same shape, cumulative StarV decode tile activity fell from about 252 to 150 microseconds per step after key reuse. Ordered reduction consumed about 526 microseconds or 49.1% of kernel activity. A separate single-warp reduction probe mismatched three of 132 positions. Six pipeline stages instead of four yielded little benefit in a single-seed spot check. Neither exploratory change is used in the reported benchmarks.

The reference for correctness is each model with its own BF16 weights. Timing uses 27 trials per workload with 32 fixed decode steps per trial. The profile uses a separate pass on one seed. Workspace borrowed for rotated keys cannot be lent to a concurrent request on the same slot.
