# Eight-seed replication and V-tree ablation

[Protocol and commands](../../VSPLIT.md) · [Quality](quality.csv) · [Paired comparisons](pairs.csv) · [Interaction](interaction.csv) · [Mini-validation curves](learning.csv)

The experiment adds 27 independent 20M-target endpoints and reuses nine matching ones. The two studies share three T82 controls. Each test score covers 982 documents and 1,012,718 prediction targets. Lower perplexity is better. Cache values refer to one 2,048-token BF16 prompt including local tails.

## P0-1

| Model | Prior 3 test PPL | Added 5 test PPL | All 8 test PPL | KV MiB |
|---|---:|---:|---:|---:|
| Balanced K8/V2 | 260.21 | 260.75 | 260.55 | 2.750 |
| Balanced K8/V4 | 259.40 | 260.74 | 260.24 | 3.023 |
| Chain K8/V2 | 264.62 | 266.41 | 265.74 | 2.750 |

At equal capacity T82 beat C82 on all eight seeds. Relative test PPL fell 1.95% with a paired 95% seed interval of −2.68% to −1.23%. The five additional seeds alone yielded a 2.13% improvement. This is evidence at a fixed training budget. It does not establish a long-training advantage.

T82 saved 9.05% of prompt cache versus T84 with 0.12% higher mean perplexity and four wins in eight pairs. The seed interval of −1.07% to +1.32% exceeded the prespecified 1% upper margin. A narrow document interval cannot compensate for seed uncertainty.

## P0-2

| V design with balanced K | Validation PPL | Test PPL | Relative test PPL | Wins vs T82 | Path rank |
|---|---:|---:|---:|---:|---:|
| Balanced, uniform | 253.52 | 260.21 | Reference | — | 130 |
| Shallow, uniform | 252.97 | 259.65 | −0.22% | 2/3 | 124 |
| Star, uniform | 251.82 | 258.32 | −0.73% | 3/3 | 118 |
| Balanced, per-edge ranks | 251.54 | 258.31 | −0.73% | 2/3 | 129 |
| Shallow, per-edge ranks | 251.71 | 258.06 | −0.83% | 2/3 | 123 |

All five models have 26,532,800 parameters and equal cache capacity. Joint had the lowest mean test perplexity but its seed interval versus T82 ran from −4.19% to +2.66%. The shallow uniform arm alone passed the 1% criterion versus T82. Joint gained only 0.095% over per-edge ranks alone. The interaction was +0.12% with a seed interval of −0.90% to +1.16%. The current evidence does not establish an additional gain from combining the changes. StarV won all three pairs and had the lowest path cost.

## Conditional Triton evaluation

[Performance](performance.csv) · [Relative costs](speed_pairs.csv) · [Numerical checks](checks.csv)

Joint lowered the path proxy by 5.38% versus T82 but increased median per-step decode latency by 0.58% to 4.23% across all seven workloads. Both use identical graph KV capacity. Their peak allocation differed by less than 0.23 MiB. Against GQA-2, Joint at batch 4 and length 4,096 used 6.76% less peak allocated memory with 20.94% higher decode latency. Short single prompts at lengths 128 and 512 used more peak allocated memory than GQA-2. Against each model’s own BF16 reference, all 6,534 checked positions and 1,152 greedy tokens matched, including repeated-request checks for fixed inputs.

The three models use the same general optimizations on one A100. Each workload includes three seeds, 27 timed passes and 32 decode steps per pass. The GQA-2 baseline uses existing 100M-target weights for systems comparisons only. These results cover the fixed Joint design, T82 and GQA-2. StarV and RankV have no measured runtime in this study.
