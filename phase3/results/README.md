# Results from eight paired seeds

**The new five seeds did not reproduce a clear ranking within the residual models.** The four configurations performed better on average than the three additional baselines under this protocol. Only MQA used less persistent KV memory than the lowest-cost residual configuration.

Training used 100 million prediction targets per model and the standard cosine schedule. Twelve of the 56 main endpoints were reused. The remaining 44 were trained for this study. See the [fixed comparisons and decision rules](../PLAN.md).

## Final perplexity and persistent cache

Lower perplexity is better. Columns use the same eight training seeds. Each seed is weighted equally after computing its loss per target. All models use the same feed-forward width. Parameter counts vary. The cache column measures BF16 persistent KV for one sequence at 2,048 positions. A smaller value does not by itself establish faster decoding.

| Method | Main | Replication A | Replication B | Cache (MiB) | Parameters |
|---|---:|---:|---:|---:|---:|
| Chain K12/V4 | 119.96 | 116.13 | 123.98 | 3.570 | 26,606,720 |
| Chain K8/V4 | 120.44 | 116.57 | 124.48 | 3.023 | 26,557,440 |
| Tree K12/V4 | 120.54 | 116.63 | 124.47 | 3.570 | 26,606,720 |
| Chain K8/V8 | 120.90 | 117.05 | 124.91 | 3.570 | 26,606,720 |
| CLA-2 with local window | 124.96 | 120.91 | 128.97 | 5.076 | 26,409,600 |
| GQA with 2 KV heads | 127.96 | 123.69 | 132.11 | 4.000 | 25,918,080 |
| MQA | 129.65 | 125.41 | 133.76 | 2.000 | 25,754,240 |

## Did the earlier effects replicate?

A negative percentage means that the first method had lower perplexity. The interval is a paired 95% t interval on the eight differences in mean negative log likelihood (NLL). These comparisons share training seeds and documents.

| Comparison | First 3 | New 5 | All 8 | Wins | NLL interval |
|---|---:|---:|---:|---:|---:|
| Chain 12/4 vs Chain 8/8 | −2.15% | +0.06% | −0.78% | 5/8 | [−0.02159, +0.00601] |
| Chain 8/4 vs Chain 8/8 | −1.45% | +0.27% | −0.38% | 5/8 | [−0.02178, +0.01423] |
| Tree 12/4 vs Chain 12/4 | +1.35% | −0.02% | +0.49% | 2/8 | [−0.00624, +0.01600] |

None of the three primary comparisons met its decision rule. Chain K8/V4 reduced cache memory by 15.32% relative to Chain K8/V8. Its uncertainty still allows a quality loss. Additional documents do not replace independent training seeds. There is no evidence here for a reliable advantage of tree topology at equal rank.

## Baselines and limits

Tree K12/V4 had lower main-test perplexity than two-head GQA, MQA and the local CLA-2 variant by 5.79%, 7.02% and 3.53% respectively. All eight seeds favored Tree in each comparison. Tree used 10.75% less persistent KV than two-head GQA, 29.67% less than local CLA-2 and 78.50% more than MQA. The symmetric Chain also beat these baselines in all eight seeds, so this evidence does not isolate a benefit of branching. These comparisons are secondary and have no multiplicity correction.

Chain K8/V4 reduced cache by 24.42% and perplexity by 5.88% relative to two-head GQA, winning all eight paired runs. Against local CLA-2 it saved 40.44% and lowered mean perplexity by 3.62%. It won seven of eight. That pair passed the interval-based cache criterion and missed the separate all-seeds quality rule.

All scores came from uncached FP32 evaluation. At 73 validation positions with chunks of 1, 7 and 73, compact vs materialized results exceeded the preset limits in 0/168 FP32 and 1/168 BF16 checks. Against full-sequence computation both cache modes exceeded limits in 3/168 FP32 and 112/168 BF16 checks. Rechecking the four flagged FP32 or same-chunk cases in FP64 gave maximum absolute error below 1.2 × 10⁻¹³. A BF16 same-chunk mismatch changed the highest-scoring token in one position. Deployment consistency remains unresolved.

## Aggregate files

- [Quality](quality.csv) groups all seven methods by cohort. The cohort names prior, new and all identify matched seed groups of 3, 5 and 8. All three external baselines were trained for all eight seeds in this study.
- [Main paired comparisons](comparisons.csv) give NLL differences, percentage changes in perplexity and paired seed, document and joint intervals.
- [Decisions](decisions.csv) list quality and cache decisions using the main and both replication sets. Lower and upper are the extreme paired seed or document interval bounds across the three sets.
- [Cache checks](audit_summary.csv) give aggregate error counts and maxima. The labels same, compact_full and materialized_full identify the comparisons above.

The columns fresh and unseen refer to replication A and B. Both document sets had been used previously. The release includes aggregate statistics only.
