# Packed projection and shared scratch space

[Aggregate results](results/fast/README.md) · [Earlier graph study](GRAPH.md)

## Scope

The primary comparison pairs Tree K8/V4 and Tree K12/V4 with two-head GQA on seeds 6202, 6203 and 6204. Every endpoint saw 100 million prediction targets with the standard schedule. The experiment reused all nine endpoints. All three models have eight layers, ten query heads, width 320 and a tied vocabulary head. Tree uses five KV heads and a 32-token local window. GQA uses two KV heads. The models differ in parameter count and in the work required for each attention update.

| Mode | Incremental change |
|---|---|
| hybrid | Previous graph implementation with staged KV reads, extended to rank 8 |
| packed | Pack BF16 weights on the CPU. One projection per layer emits Q, K, V and any low-rank updates, with direct cache writes |
| ordered | Keep the 64-position traversal order. Skip masks and local contributions for complete distant decode tiles |
| arena | Share a BF16 workspace across layers and between prompt and decode graphs |
| compact | Follow-up after observing arena memory costs. Combine the FFN expansion and product, reuse residual storage and write attention results directly in target order. Skip distant local work for prefill too |

The first four modes were fixed in advance for the primary shape of one sequence of 2,048 tokens. The other shapes use hybrid and arena. Compact is an additional exploratory pass over all shapes and models. Small differences across passes can reflect clock variation. Tiled attention draws on the IO approach of [FlashAttention, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html). The code uses custom Triton kernels. Compare [PyTorch graph memory management](https://docs.pytorch.org/docs/main/notes/cuda.html#graph-memory-management).

## Reproduce

From this directory, complete the [original training and evaluation](README.md) first. The optional fast_io entry point runs just the three additional K8/V4 seeds on a clean reproduction and reuses existing endpoints if present. The original study's run list stays fixed. Use a dedicated GPU for timing. CUDA activity profiling requires CUPTI. Keep a fresh work/fast directory for each independent run. Timing, confirmation and profile records are resumable by filename. Never combine output directories from different code versions, machines or settings.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
python -m scripts.fast_io
python -m scripts.fast_quality
python -m scripts.fast_check
python -m scripts.fast_validate
python -m scripts.fast_validate compact
python -m scripts.fast_profile
python -m scripts.fast_bench
python -m scripts.fast_confirm
python -m scripts.fast_summary
python -m scripts.decode_fast treek8v4 15496 11 995 --seed 6202 --count 8
```

The scripts reproduce the full matrix in one pass. The recorded study added compact in a second pass. Each timing cell has two warm-ups and nine synchronized observations per seed. Orders rotate across seeds. Prompt timing ends at the last full-vocabulary vector. Decode timing averages 32 fixed-input updates, each returning all logits. Sampling, network transfers, checkpoint loading and graph setup are outside steady-state latency. Peak allocated and reserved memory include setup, warm-up, capture and replay for a single slot, including model weights. CUDA driver memory is outside these allocator counters. Replay peak can include diagnostic tensors. Capacity includes 32 continuation tokens. Allocator reservations depend on process history.

### Serving contract

Use eval mode and inference_mode, with a CUDA int64 prompt of the declared size and one-token updates on the constructing stream. One slot serves one sequence batch at a time. A new prompt resets the slot. Clone any output that must survive replay. Capacity is at most 8,192 positions. The explicit scratch buffer aliases only temporary storage. Persistent KV state and graph outputs remain separate. Compilation and capture can dominate a single short request.

```python
import torch
from scripts.fast_io import setup, load
from src.models.fast_runtime import pack_model, PackedRuntime

setup()
with torch.inference_mode():
    model = pack_model(load('treek8v4_6202')).cuda()
    slot = PackedRuntime(model, 1, 512, 32, 'compact')
    logits = slot.prefill(torch.arange(512, device='cuda')[None, :])
    for _ in range(32):
        logits = slot.decode(logits.argmax(-1))
```

A separate compact confirmation uses 15 warm-ups and 15 trials per seed at batch 1, length 2,048, after the first timing cell showed a transition in latency. The initial results remain in the main table.

The checks compare complete output vectors on boundary cases, slot reuse and capacity guards. Two validation documents supply 480-token prompts and 32 fixed updates per seed, plus greedy continuations. Accuracy is reported from archived held-out scores. Training used length 512, so longer inputs test system performance only.
