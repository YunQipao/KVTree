# Graph replay and KV reconstruction experiments

[Protocol and code](../../GRAPH.md) · [Prior quality study](../README.md)

**At batch one and 2,048 prompt tokens, the hybrid Tree decoded 7.60 times as fast as the original Tree but took 25.03% longer per step than the equally optimized GQA-2.** Its peak allocated memory was 1.43% higher than that of GQA-2. Prior eight-seed FP32 perplexities were 120.54 and 127.96 respectively, at a scoring context of 512.

## Single sequence with 2,048 prompt tokens

|Tree variant or control|Prefill ms|Decode ms/step|Decode tokens/s|Peak allocated MiB|Peak reserved MiB|
|---|---:|---:|---:|---:|---:|
|original|8.388|8.103|123.4|77.81|86|
|prealloc|9.029|8.939|111.9|68.89|84|
|fused|8.508|5.547|180.3|65.14|76|
|graph|7.894|2.267|441.1|65.08|102|
|parallel|7.867|1.062|941.2|65.08|102|
|hybrid|2.834|1.067|937.5|65.08|104|
|GQA-2 hybrid|2.112|0.853|1172.2|64.16|100|

The original implementation was rerun in this experiment. Each entry is the median of 18 synchronized trials across two checkpoints, with 32 fixed decode steps per trial. Graph initialization and compilation are excluded from latency. Hybrid Tree setup took 146–183 ms in these two instances. Peak allocation includes construction, capture and execution. Reserved memory includes allocator slack and graph pools. Neither measures all driver memory.

The fused attention path reduced per-step activity count from 362 to 160 in the profiler but repeated reconstruction for every prompt query block. Graph replay reduced dispatch cost. Parallel preparation reduced the attention-related activity time in decode from 2.09 to 0.60 ms. Hybrid prefill reuses one temporary K/V layer across query blocks. Profile durations may overlap and are separate from timed measurements.

## Hybrid versus hybrid

|Batch × length|Tree ms/step|GQA ms/step|Tree peak MiB|GQA peak MiB|Tree peak change|
|---|---:|---:|---:|---:|---:|
|1 × 128|0.706|0.613|51.869|50.424|+2.87%|
|1 × 512|0.775|0.628|54.512|53.172|+2.52%|
|1 × 2048|1.067|0.853|65.082|64.165|+1.43%|
|4 × 512|0.808|0.649|65.575|64.274|+2.02%|
|4 × 2048|1.166|0.882|107.622|108.009|-0.36%|
|1 × 8000|2.198|1.695|106.886|107.134|-0.23%|
|4 × 4096|1.659|1.196|164.457|166.321|-1.12%|

Tree had lower peak allocated memory in three cases. No case showed lower reserved memory or lower latency in both phases. Longer prompts are systems probes outside the training context. The benchmark covers fixed-shape inference on a single A100, without request scheduling or sampling.

All 102 checks passed across 6,950 output positions with zero maximum logit difference versus the previous BF16 path. On two validation prompts per checkpoint over all 16 checkpoints, 1,056 fixed-token output vectors and 1,024 greedy continuation tokens agreed. Cross-device behavior and agreement with FP32 are separate questions.

[Timing and memory](measurements.csv) · [Paired changes](paired.csv) · [CUDA activity](profiling.csv) · [Boundary checks](checks.csv) · [Validation](validation.csv)
