# Fixed-capacity inference, fused attention and CUDA Graphs

[Aggregate results](results/graph/README.md) · [Previous BF16 runtime](RUNTIME.md)

## Run

Use the environment, datasets and pretrained checkpoints from the [eight-seed study](README.md), with CUDA Graph support, Triton 3.2.0 and a working CUDA activity profiler. Execute in the phase3 directory. This experiment reuses weights. Neither training nor optimization of model parameters is required. It targets the exact Tree K12/V4 and two-KV-head GQA configurations. The example below produces token IDs.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 RAYON_NUM_THREADS=6
python -m scripts.decode_graph treek12v4 15496 11 995 --count 32 --variant hybrid
```

For repeated inference, keep the slot alive between requests. Supply CUDA int64 inputs with shape [batch, prompt_length], then [batch, 1] for each decode call. A new prefill resets the slot. Its batch, prompt length, and maximum continuation are fixed. Do not interleave requests on a slot. The graph outputs are borrowed and may be overwritten on replay. Clone an output if it must persist. Graph initialization, compilation and warm-up can dominate one-off requests.

```python
import torch
from scripts.runtime_io import load, setup
from src.models.graph_runtime import GraphRuntime

setup()
with torch.inference_mode():
    model = load('treek12v4_6205').bfloat16()
    slot = GraphRuntime(model, batch=1, prompt=512, steps=32, variant='hybrid')
    x = torch.arange(512, device='cuda')[None, :]
    logits = slot.prefill(x)
    for _ in range(32):
        logits = slot.decode(logits.argmax(-1))
```

## Implementation

| Name | Computation |
|---|---|
| original | Previous BF16Runtime with growing compact history and a last-position output head |
| prealloc | Fixed global buffers and 32-position child rings. Explicit parent reconstruction, new tensor lifetimes and copy operations |
| fused | Reconstruct the relevant edges, rotate and attend in one Triton kernel. Transient attention accumulators use FP32 |
| graph | Same fused path with separate prefill and one-step decode graphs. A CUDA position counter drives writes and masking |
| parallel | Same prefill graph. Decode prepares the current layer's K and V in parallel tiles before the ordered reduction |
| hybrid | Use a single transient K/V layer at prefill as well. All query tiles reuse this layer. Decode follows parallel |

The fused kernel trades less intermediate storage for repeated arithmetic. The last two variants explicitly spend scratch space to increase parallelism. Shared projections, normalization and output heads use the previous implementation. The staged prefill uses its attention kernel too. The new ring stores the current token and 31 predecessors. Prefill at one position uses the same ring path as decode.

Tiling and memory traffic draw on [FlashAttention, NeurIPS 2022](https://papers.nips.cc/paper_files/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract-Conference.html). The distinction between useful cache and reserved memory is informed by [PagedAttention, SOSP 2023](https://arxiv.org/abs/2309.06180). Slots in this implementation use contiguous buffers. There is no serving scheduler or page allocator.

## Validation and benchmark

Run serially on an otherwise idle single-GPU host. Use a separate clean output directory when changing code, GPU or environment. Existing timing records are skipped. Keep assertions enabled.

```bash
python -m scripts.opt_check
python -m scripts.opt_validate
python -m scripts.opt_profile original prealloc fused graph parallel hybrid
python -m scripts.opt_bench
python -m scripts.opt_bench extra
python -m scripts.opt_summary
```

- Checks compare all vocabulary logits at the last input position and after each token against the previous BF16 runtime. Include ring wrap, batch, graph reuse after a different prompt and bounds checks. The original 0.02 maximum absolute and 0.012 relative L2 thresholds are supplemented by an exact-match check. Development found that the previous FP32 denominator used a fused multiply-add. Its single rounding is made explicit. An early split-score prototype changed the reduction order. The reported implementation prepares K/V tiles before the ordered attention reduction.
- Validation uses two prompts from the validation subset, all eight matched seeds, 480 input tokens and 32 follow-up tokens. Compare both fixed-token logits and greedy continuations.
- Profile three prefills and eight decode steps on a 2,048-position prefix. Group CUDA activity events by kernel name. Duration sums can overlap and profiler instrumentation perturbs scheduling. The profiler is separate from formal timing. Timings do not estimate exact CPU percentages.
- Measure each method in isolation at 2,048 prompt tokens and batch one. Measure graph, parallel and hybrid at batch one for 128, 512, 2,048 and 8,000 positions and batch four for 512, 2,048 and 4,096. The two longest cases are extra pressure tests. Lengths above 512 are outside the training context and carry no quality claim.
- Reverse method and variant order on the second checkpoint. Exclude two warm-ups per cell. Pool nine wall-time repetitions per seed across two seeds. Time with GPU synchronization at both ends of each phase, including input copies and graph replay. Prefill returns final-position vocabulary scores. Decode processes 32 fixed tokens in sequence. One step updates all sequences. Exclude sampling, tokenization and setup. Report medians with nearest-rank P10 and P90, and observed setup times separately. Setup can include just-in-time compilation.
- Allocated peak per trial includes the larger of construction peak (including graph warmup and capture) and measured phase peaks. Record reserved allocator memory separately. It includes allocator slack and graph pools. Neither quantity includes all driver allocations. Cache capacities count physical tensor bytes rather than allocator rounding. The original cache grows and the fixed slots reserve room for 32 more tokens on creation. Compare end capacities. Only model weights, cache, inputs and workspaces of the measured method are present.

The five aggregate CSVs are generated in work/gpu_3b_opt. Private timing samples, individual model records, prompts and weights are excluded from the release.
