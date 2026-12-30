# V2 results

[Methods and rerun commands](../../V2.md) · [Quality](quality.csv) · [Paired intervals](pairs.csv) · [System measurements](performance.csv) · [Relative costs](speed_pairs.csv) · [Checks](checks.csv) · [Stress tests](stress_checks.csv)

## Fixed 20M training budget

Each row combines three matched seeds. Lower test perplexity is better. The cache column uses a single 2,048-token BF16 prompt including local tails. Historical rows were scored with the same corpus, document splits, training schedule and update budget.

| Model | Source | Validation PPL | Test PPL | KV MiB |
|---|---|---:|---:|---:|
| Balanced K8/V2 | Current | 253.52 | 260.21 | 2.750 |
| Balanced K8/V4 | Current | 252.48 | 259.40 | 3.023 |
| Balanced K12/V2 | Current | 252.96 | 259.76 | 3.297 |
| Chain K8/V2 | Current | 257.86 | 264.62 | 2.750 |
| Balanced K8/V8 | Historical | 252.53 | 259.20 | 3.570 |
| Chain K8/V8 | Historical | 258.45 | 265.06 | 3.570 |
| GQA with 5 KV heads | Historical | 249.13 | 256.00 | 10.000 |

T82 reduced cache size by 9.05% versus T84 with 0.31% higher test perplexity. The paired seed interval ranged from −2.68% to +3.40%. Its upper limit exceeded the 1% noninferiority margin. The narrower document interval only describes resampling documents at fixed weights.

T82 improved test perplexity over C82 by 1.67% at equal cache size, winning all three seeds. The paired seed interval was −4.34% to +1.09%, leaving uncertainty across new initializations. Increasing K to rank 12 used 19.89% more cache than T82 for a 0.17% mean improvement.

## Asymmetric V screen

[Screen results](split_quality.csv) · [Mean calibration costs](v_edges.csv)

The selected V parents for layers 1 through 7 were 0, 0, 0, 0, 2, 2, 3. The fixed-budget V ranks were 2, 2, 1, 3, 3, 2, 1. Compared with T82, their combination reduced validation PPL by 2.32% in the 512-update scratch screen and raised it by 0.28% after matched 128-update adaptation from T82. Summed path rank fell from 130 to 123. All six variants stayed within the exploratory screening limits. All six had higher mean PPL after adaptation than the matched control. The starting weights favor the original tree. These short experiments do not determine the outcome of independent 20M training or deployment latency.

## Inference

On an A100 40 GB with the relay path at batch 1 and length 2,048, median decode took 0.7442 ms for T82, 0.7423 ms for T84 and 0.7016 ms for GQA-2. T82 reduced peak allocated memory by 1.36% versus GQA-2 while peak reserved memory increased from 84 to 88 MiB. At batch 4 and length 4,096 the allocated peak fell by 6.76% and decode latency increased by 20.31% versus GQA-2. Across seven relay shapes, T82 decode was within 1% of T84. Reusing prompt ancestors reduced T82 decode latency by 1.35% for the latter batch but gave no benefit at batch 1 and length 8,000.

The GQA-2 timing baseline uses three existing 100M-token endpoints and serves only as a system comparison. For numerical checks we compared against a BF16 implementation using the same weights. An earlier prefix prototype wrote cached parents during the first decode step. It failed a request-reuse check at 8,000 tokens. A separate repeat could not reproduce the failure. The measured version populates all prefix slots in a dedicated prefill kernel and reads them during decode. It passed 72 additional requests across 5,940 checked positions, including tests with poisoned scratch. The original failure remains unexplained.

All files here are aggregates. No training corpus, checkpoint, per-document losses or execution logs are included.
