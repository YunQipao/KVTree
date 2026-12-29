# Eight-seed KV cache study

## Questions and comparisons

1. At equal cache cost, does allocating rank 12 to K and 4 to V improve a residual chain over rank 8 for each?
2. Can the chain reduce the V rank to 4 while keeping K at 8 and preserve quality at lower cost?
3. At K12/V4, does changing only the parent topology from a chain to a balanced tree improve prediction?

The earlier 6202–6204 results informed candidate selection. Report those three, the independent 6205–6209 replication and the pooled eight separately. The three additional baselines each use all eight seeds. All seven configurations are trained from scratch under the same schedule. The study reused the first three scores for each of the four residual candidates. A clean public rerun recreates them too.

## Methods

| ID | Training name | KV heads | K/V ranks | Local window | Global path |
|---|---|---:|---|---:|---|
| C88 | residual | 5 | 8/8 | 32 | Preceding layer |
| C124 | residualk12v4 | 5 | 12/4 | 32 | Preceding layer |
| C84 | residualk8v4 | 5 | 8/4 | 32 | Preceding layer |
| T124 | treek12v4 | 5 | 12/4 | 32 | Binary tree |
| GQA2 | gqa2 | 2 | — | — | Independent layers |
| MQA | mqa | 1 | — | — | Independent layers |
| CLA2 | cla2 | 5 | — | 32 | Neighboring pairs |

Each residual child adds low-rank K and V projections of its current hidden state to a parent representation. Zero-based tree parents for layers 1 through 7 are 0, 0, 1, 1, 2, 2 and 3. This residual chain serves as a controlled implementation of the mechanism. The CLA-2 variant shares distant K/V within layer pairs and uses the child's own K/V at distances below 32. The GQA and MQA baselines directly project per-layer K/V without a separate local path. Persistent cache counts include all retained compact tensors for batch size 1 and 2,048 positions in BF16, including 31 local positions where applicable. Temporary reconstruction buffers, training memory and runtime costs require separate measurements.

## Fixed training protocol

Use eight layers, width 320, ten query heads, head dimension 32, feed-forward width 1,024, tied embeddings, GPT-2 BPE, 8 sequences of 512 positions per update and exactly 24,416 updates. Padding at segment ends is masked. Use a shared data order, name-specific initialization, AdamW with betas 0.9 and 0.95, weight decay 0.1, gradient norm clipping at 1, linear warmup for 100 updates to 0.001 and cosine decay to 0.0001. Use FP32 parameters and BF16 autocast. Validation at 20M and 50M is diagnostic. Score only the 100M endpoint. The fixed feed-forward size makes parameters and compute differ across methods.

## Evaluation and decisions

Run full-sequence FP32 without a cache. Score validation (1,002 documents), main test (982), replication A (976) and replication B (1,946) separately. The test sets were used in prior work. Denote the last three by test, fresh and unseen in the machine-readable output. Compute NLL by weighting targets within a seed and averaging seeds equally. PPL is the exponential of that mean. Lower is better.

For each comparison subtract the right method's NLL from the left method's on the same document and training seed. Report paired seed t intervals and paired document bootstrap intervals at 95%, with 10,000 draws and random seed 6202. Joint resampling adds seed draws using 1701. Resampling documents does not add training replicates.

An advantage requires a main-test mean NLL difference at most −0.02, every seed lower, both interval upper bounds below zero and consistent mean direction on both replication sets. Reverse comparisons are symmetric. Strict cache savings require fewer measured bytes and nonpositive upper bounds of both intervals on all three test sets. Report inconclusive findings and distinguish these rules from descriptive rankings. Secondary comparisons are exploratory with no correction for multiple testing.
