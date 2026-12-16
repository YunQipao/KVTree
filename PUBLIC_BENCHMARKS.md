# Numerical audit and decode benchmarks

Run modules from the repository root. The CPU tests cover the sliding-window boundary, grouped attention, and the log-sum-exp merge of disjoint attention blocks. CUDA benchmark runs require a compatible PyTorch installation, a CUDA device and the local inputs below. Keep output files from each run in a separate directory. Several runners open their raw logs in exclusive-create mode.

```bash
python -m unittest discover -s tests -v
mkdir -p results/phase2_5
```

## Native models

Use the reduced-scale training procedure in [BENCHMARKS.md](BENCHMARKS.md) with seed 6202, the default delta width and window, and parameter matching. The expected checkpoint files are `gqa-448-6202.pt`, `cla-448-6202.pt` and `res-437-6202.pt` in `checkpoints/`. These are independent small models. No author checkpoint is bundled.

```bash
python -m scripts.native --mode train --device cuda --seed 6202 --match-params \
  --data assets/wikitext2 --out results/phase2_5/train.json
python -m scripts.p25_numeric
python -m scripts.p25_rounding
python -m scripts.p25_native
```

- The numerical audit compares compact and materialized caches at the same chunk size, then compares each to the full sequence. It records unavailable SDPA configurations separately. The rounding probe toggles reduced-precision reductions.
- The incremental decoder compares the existing implementation, a preallocated implementation with native GQA dispatch, and a tiled PyTorch implementation with online softmax. The correctness check uses fixed continuation inputs. The CUDA timing loop resets peak statistics on every repetition.
- For a separate NVTX trace, use `nsys profile --trace=cuda,nvtx --sample=none --output results/phase2_5/decode python -m scripts.p25_probe`. Profile on an idle GPU. Treat profiler output as diagnostic data.

## xKV reference and efficiency paths

Use a separate environment with Transformers 4.51.0 and FlashAttention. Check out [xKV](https://github.com/abdelfattah-lab/xKV/tree/05d91ecb0d698279aa4220fda5d7a5108036d692) at the revision in [configs/resources.json](configs/resources.json) under `third_party/checkouts/xKV`. Follow upstream build instructions for the efficiency extension in that checkout. The extension and its dependencies stay outside this repository.

```bash
python -m scripts.p25_sr
python -m scripts.p25_sr_quality
```

The first command calls the upstream single-layer synthetic benchmark explicitly for each attention mode. It measures attention time and omits full-model prefill. The second command requires local Qwen2.5 Base models under `assets/Qwen2.5-0.5B` and `assets/Qwen2.5-1.5B` plus WikiText-2 under `assets/wikitext2`. It runs the upstream batch-one quality path with a PyTorch RMSNorm adapter, rotary compatibility, head-width scaling and serialized retrieval. Run it in a separate process because the adapters modify the import environment. Inspect JSONL error entries before aggregating results.
