# BF16 inference and the shallow-tree follow-up

[Aggregate measurements](results/runtime/README.md) · [Training and data preparation](README.md)

## Corrected inference path

Use the BF16Runtime entry point for cached CUDA inference on these models. This leaves the original forward available for training, FP32 scoring and legacy checks. The two implementations have different rounding behavior. Start a new cache for each request. Do not mix implementations inside a request.

Weights, stored keys, values and low-rank deltas use BF16. Projections use fixed reduction tiles. Attention processes keys in absolute blocks of 64 and keeps the online normalization in FP32. For a child layer, the nearest 32 causal positions use local keys and values. Older positions use the reconstructed global representation. Both contributions share a single softmax. Grouped queries index the appropriate KV head without explicit replication. The compact path still reconstructs historical representations and concatenates tensors on each step.

The use of tiled attention is informed by [FlashAttention, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html). The adjacent-layer control follows the sharing idea in [Cross-Layer Attention, NeurIPS 2024](https://papers.nips.cc/paper_files/paper/2024/hash/9e23d020c18e4c40d81c6a0fc7a46f68-Abstract-Conference.html) with a project-specific local window.

Run from phase3 with the study environment and Triton 3.2.0. Use a single visible GPU. The first command only needs synthetic inputs. The other commands use the checkpoints and validation data from the main study.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python -m scripts.check_runtime
python -m scripts.decode_bf16 treek12v4 15496 11 995 --chunk 1 --count 32
python -m scripts.runtime_audit
python -m scripts.runtime_bench
```

For programmatic use, the prompt and next chunk should contain token IDs on the current CUDA device. The next chunk has the same batch size as the prompt. The output contains the last position's vocabulary logits.

```python
from scripts.runtime_io import setup, load
from src.models.runtime_bf16 import BF16Runtime, TreeCache

setup()
model = load('treek12v4_6205').bfloat16()
run = BF16Runtime(model, capacity=4096)
cache = TreeCache(model.config, 'compact')
logits = run(prompt, cache, last=True)
logits = run(next_chunk, cache, last=True)
```

## Measurement plan

- Reuse 56 final checkpoints. Compare compact and materialized paths, and each against the new full-sequence forward. Use the original 73 validation positions with chunks of 1, 7 and 73. Maximum absolute error must be at most 0.02 and relative L2 at most 0.012. Count argmax disagreements separately. Replay the previously identified legacy case.
- For one preselected checkpoint per method, test 512 positions with chunks of 1, 7, 31, 32, 33, 127 and 512. Also test batch two at 257 positions, the last 32 positions after a synthetic 2,048-token prefix, and the last output at batch four. Measure drift against uncached FP32 on the first 128 validation documents, each capped at 512 targets.
- Time each method alone. Use seeds 6205 and 6208 with reversed method order. Include batches of one at 128, 512 and 2,048 and batches of four at 512 and 2,048. Add materialized Tree and a smaller legacy control. The legacy adapter also restricts the vocabulary head to the final position.
- Use two warm-ups and nine measured trials per checkpoint and case. Synchronize before and after each phase. Time prompt ingestion and then 32 single-token forward calls on predetermined inputs. Decode milliseconds measure one batch step averaged over 32 calls. Throughput includes every sequence. Exclude sampling, tokenization, compilation, loading and host transfers of outputs.
- Record PyTorch peak allocated bytes including parameters, inputs, persistent cache and transient tensors. This excludes idle allocator reserves, driver and context overhead. Use medians over the pooled trials, nearest-rank P10/P90 timings and the maximum observed allocation. Repeats measure jitter on one device. Lengths beyond 512 are systems stress tests only.

## Separate topology screen

Run after the main study so the existing evaluation guard can verify all main checkpoints. These commands train nine 20-million-target models from scratch. The original screen reused the chain and binary tree scores and trained only the three new models.

```bash
python -m scripts.runtime_tree
python -m scripts.runtime_summary
```

The shallow tree has three children of the root with parent array [-1,0,0,0,1,2,3,3]. It retains one more level below them. Match symmetric rank 8, window 32, all shared initialization tensors, training stream, optimizer and update budget across seeds 6202–6204. Use the main and replication A splits, with equal weight per seed and paired 95% t intervals on loss differences. This is exploratory. No new test data or long-budget confirmation is implied.

Raw local files and aggregates go to work/runtime. Use a clean output directory for a different version or device. The historical BF16 aggregate for comparison comes from results/audit_summary.csv.
