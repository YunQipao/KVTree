# StarV at 100M training targets

[Results](results/star100/README.md) · [Short study](V8.md) · [Shared setup](README.md)

Use the same 100M FineWeb-Edu stream and the GQA-2 control checkpoints from the baseline study. Seeds 6202–6204 use 24,416 updates of 8 × 512 positions with partially masked batches at the original 20M, 50M and 100M boundaries. AdamW warms up for 100 steps to 0.001 and decays to 0.0001 by cosine. Train independently of the earlier 20M endpoints. Use BF16 autocast with FP32 parameters and cross entropy. Evaluate all endpoints in FP32 on fixed documents.

StarV uses balanced K8 parents and V2 edges from layer zero. Joint retains balanced K8, with V parents 0,0,0,0,2,2,3 and ranks 2,2,1,3,3,2,1. T82 and C82 use uniform K8/V2 on the balanced tree and chain. All four have 26,532,800 parameters, with identical cache budgets. Report exp(mean NLL), paired t intervals over seeds, and 10,000 paired document bootstrap replicates. Intervals are unadjusted for multiple comparisons.

Run from this directory with an idle GPU for timing and profiling.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m scripts.star100 all
python -m scripts.star100 eval
python -m scripts.star100_runtime check
python -m scripts.star100_runtime measure
python -m scripts.star100_runtime profile
python -m scripts.star100_summary perf
sha256sum -c work/star100/retained.sha256
```

Optional historical endpoint records are read from work/history_GROUP/evaluation, where GROUP is plus, p0kv or p0base. See PRIOR in the summary script for names. Missing historical families are skipped. The aggregate tables include those baseline results.

## System measurements

Relay is the previous packed, preallocated CUDA Graph implementation. Fused combines the BF16-rounded attention and feed-forward output projections with their residual additions for both architectures. Keys adds StarV-only precomputation of rotated K for immutable remote prompt tiles, traversing shared ancestors once in the prefill scratch arena. Decode reconstructs the remaining tail and applies one rank-two V edge directly from the root. Refill the arena for each new prompt. These slots require one stream and a fixed shape. Measurements cover 32 generated positions. The borrowed key storage occupies existing workspace and must be counted if that workspace is otherwise shared across requests.

Each workload has ten warmups and nine timed passes per seed, with 32 fixed decode inputs per pass. Time full-vocabulary outputs excluding sampling, reporting median latency and maximum allocated and reserved memory including graph capture. Check logits, changed prompts and greedy continuations separately. The CUDA activity profile uses seed 6202, four prefill calls or sixteen decode calls. Per-kernel durations are attributed separately from synchronized latency measurements.
