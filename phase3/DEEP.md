# Grouped decode, block reductions and graph memory

[Measurements](results/deep/README.md) · [Packed projection study](FAST.md)

## Design

This study reuses the 100 million target endpoints for seeds 6202–6204 on the original training schedule. Compare the same model with different runtimes, then compare Tree K8/V4 against GQA-2 with equivalent general optimizations. Tree has five KV heads, GQA-2 has two. Both have ten query heads. Reconstruction and the 32-token local window apply only to Tree child layers. The GQA path directly loads its own K and V. Original BF16 dynamic-cache timings also include the local residual Chain K8/V4 implementation. Its weights and head settings differ from the published KVPath models.

| Path | Decode and memory strategy |
|---|---|
| dynamic | Frozen BF16 implementation with growing caches |
| compact | Previous packed projection and CUDA Graph implementation |
| pool | Reuse preallocated residuals, scratch and output storage across the two graphs. Keep compact's attention path |
| solo | Fuse low-rank reconstruction, rotation and attention in a single scan for each query |
| group | One scan per KV group serves two Tree queries or five GQA queries |
| tiles | In parallel, process 64-position tiles, share KV by group and emit FP32 scores and one BF16 V per KV position. Reduce in order per query |
| split | Exploratory parallel partial softmax states, with FP32 rescaling and merge. Changes the order of BF16 rounding |
| relay | Follow-up after the initial comparison. Share V reads in grouped ordered reduction, separate full remote tiles, reuse the Q and local KV regions during prefill |

The ordered reductions retain the reference normalization sequence. A zero matrix product with the scores as accumulator requests the tensor-core layout for the reduction. Rerun the numerical checks when changing compiler or GPU. The design draws on work on [parallel KV chunks](https://proceedings.mlsys.org/paper_files/paper/2025/file/dbf02b21d77409a2db30e56866a8ab3a-Paper-Conference.pdf) and [softmax synchronization](https://arxiv.org/abs/2311.01282). These are independent Triton implementations.

## Reproduction

Complete the [packed study prerequisites](FAST.md), including the additional K8/V4 seeds. Start from a fresh work/deep directory per independent run. Time measurements resume by filename. Use one otherwise idle GPU with CUDA Graph support and a profiler with CUDA event visibility. Run inside phase3.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
python -m scripts.deep_base
python -m scripts.deep_check
python -m scripts.deep_validate
python -m scripts.deep_bench
python -m scripts.deep_probe
python -m scripts.deep_relay
python -m scripts.deep_summary
python -m scripts.decode_deep treek8v4 15496 11 995 --count 8 --mode relay
```

Validation uses every vocabulary score for the last prompt position and all fixed decode updates. The greedy check compares generated IDs across 32 steps for four validation prompts. Only split allows differences. The timing audit also verifies repeated checksums per seed. Results above training length 512 are system stress tests.

Single-slot serving requires CUDA int64 IDs, an eval model packed by pack_model, inference_mode, fixed batch and prompt length, and at most 8,192 total positions. Use the constructing stream. A new prefill resets the slot. Inputs, KV state and outputs live outside temporary scratch. Outputs are borrowed until the next call. Clone before replay if they must persist. Avoid concurrent reuse of the same slot.

### Protocol

Primary shape is one sequence of 2,048 inputs. Measure all graph variants there. Additional shapes use pool, tiles, split and relay. Relay runs in a separate follow-up pass. Dynamic uses two warm-ups per seed. Graphs use ten. All cells use nine timed trials per seed. Each timed prompt returns its last full-vocabulary vector. Decode times cover 32 sequential updates using fixed token IDs, including the vocabulary head each time. Synchronize at phase boundaries. Hardware setup, graph capture, compilation, tokenization and sampling are outside measured latency. The prompt and decode orders within a trial are fixed. Model order rotates between seeds.

Allocator peaks include graph initialization and the loaded model. Dynamic cache size is reported after the prompt. Fixed capacity includes 32 additional positions. Peak allocation, reservation, and graph-private segments are distinct counters. The separate allocation probe counts PyTorch requests during capture, excluding outer slot allocations. Graph memory is preallocated before capture, without relying on cross-graph reuse of private allocations. GPU driver memory and service concurrency are outside the study.
