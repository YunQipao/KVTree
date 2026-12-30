# Eight paired seeds and independent V trees

[Aggregate results](results/vsplit/README.md) · [Reference setup](V2.md) · [Training corpus](README.md)

## Design

We retain the [20M-target schedule](V2.md) and preselect all endpoints. P0-1 pairs balanced K8/V2 (T82), balanced K8/V4 (T84) and Chain K8/V2 (C82) across seeds 6202–6209. We reuse the nine matching endpoints for seeds 6202–6204. Report the five additional seeds separately as a check against the original observation.

P0-2 uses 6202–6204 only. It reuses the same T82 control. All four alternatives train independently from initialization through 4,883 updates. Each uses a balanced K tree with rank 8, 14 V ranks in total and the same 32-token local window. The shallow tree and ranks come from the earlier calibration study and remain fixed. For layers 1 through 7 the parent vectors use zero-based layer indices.

| Arm | V parents | V ranks |
|---|---|---|
| T82 | 0 0 1 1 2 2 3 | 2 2 2 2 2 2 2 |
| Shallow | 0 0 0 0 2 2 3 | 2 2 2 2 2 2 2 |
| StarV | 0 0 0 0 0 0 0 | 2 2 2 2 2 2 2 |
| RankV | 0 0 1 1 2 2 3 | 2 2 1 3 3 2 1 |
| Joint | 0 0 0 0 2 2 3 | 2 2 1 3 3 2 1 |

The primary measure is the exponential of mean test NLL over seeds. Report paired seed t intervals and 10,000 paired document bootstrap replicates at fixed endpoints. The two 95% intervals capture different sources of uncertainty. There is no multiplicity adjustment. The 1% noninferiority criterion requires **both** upper bounds to be at most +1%. For the interaction estimate, the NLL difference is Joint − Shallow − RankV + T82. Negative values indicate an improvement beyond addition of the two individual log-scale effects. The path proxy adds each edge rank once per traversing layer and excludes the common root, local window and the other model computations.

The system evaluation gate is fixed in advance. Compare Joint against T82 at the three matched seeds. Trigger a separate Triton benchmark if mean test PPL falls at equal cache size or if the 1% criterion passes with a lower path cost. The trigger alone does not establish statistical superiority.

## Reproduction

Use the same pinned dataset and environment as in [V2](V2.md). First run the V2 training loop and `scripts.v2_eval` as described there if those outputs are missing. Only T82, T84 and C82 are used by this extension. From this folder run

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m scripts.vsplit_trial all
python -m scripts.vsplit_eval
python -m scripts.vsplit_summary
sha256sum -c work/vsplit/retained.sha256
```

Individual runs also accept an arm and seed joined with an underscore, for example `python -m scripts.vsplit_trial Joint_6202`. Completed runs are verified before reuse. Additional endpoints live under `work/vsplit_weights` and new records under `work/vsplit`. The evaluation checks shared initialization hashes, the balanced adaptive forward pass and the presence of all endpoints before test scoring. Full document evaluation uses FP32 and nonoverlapping windows within each document. A mini-validation curve is logged during training and is separate from the complete endpoint evaluation.

## Conditional inference study

Joint met the timing trigger on the three matched test endpoints. Use the corresponding Joint and T82 endpoints and the existing 100M-target GQA-2 control checkpoints. All three use packed projections, a preallocated cache, the relay graph workspace, grouped-query tile sharing and the same ordered reduction. The fixed Joint implementation packs V edges into 14 rank channels without padding to the largest rank. Both prefill and decode use a separate V path with per-edge offsets. The BF16 reference follows K and V parents independently and releases their representations after the final use.

```bash
python -m scripts.vsplit_runtime check
python -m scripts.vsplit_runtime measure
python -m scripts.vsplit_speed
```

The checks compare each graph with a same-weight BF16 reference on fixed prompts, repeated requests and greedy continuations. Run timings alone on one GPU. The seven workloads range from a single 128-token prompt to an 8,000-token prompt or a batch of four 4,096-token prompts. Each seed uses ten warmups followed by nine trials per workload with 32 fixed decode steps per trial. Report the median of 27 timings and the highest allocated and reserved memory including setup. A decode step covers one position in each sequence and includes full-vocabulary logits, excluding sampling. Prompt-only cache size differs from graph capacity, which reserves an additional 32 positions and a local ring. GQA-2 is a timing control only.
