# Third-party resources

Pinned upstream repositories and model and dataset revisions live in
[configs/resources.json](../configs/resources.json). Fetch a detached checkout
under `third_party/checkouts/`, which Git ignores. Keep adaptations in the
project's source tree. License files are retained in these upstream worktrees.

AQUA-KV, xKV, BellowsKV and RULER use Apache 2.0. MiniCache uses BSD 2-Clause.
KIVI uses MIT. The pinned FusedKV checkout had no standalone license file at the
repository root. Its source remains in the upstream checkout and publication
requires a confirmed license.

Relevant entry points are `aquakv/train_predictors.py`,
`xKV/evaluate/eval_acc.py`, `xKV/xKV/customized_cache/fake_layer_merge_dynamic_cache.py`,
`KIVI/models/llama_kivi.py` and `RULER/scripts/data/synthetic/niah.py`.
The benchmark uses a separate compact post-RoPE xKV-style prefix SVD implementation
and separate uniform affine quantization. The official xKV, KIVI, AQUA-KV,
MiniCache and BellowsKV runtimes have their own dependency profiles.
