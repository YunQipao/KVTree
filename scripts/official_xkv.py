"""Quality adapter for the upstream xKV reference cache, using Transformers 4.51."""
import argparse
from pathlib import Path
import sys

import torch
from transformers import __version__ as transformers_version

from src.cache.storage import storage_bytes
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll, paired_delta
from src.models.frozen import load_model
from src.profiling.timing import memory, timed


@torch.inference_mode()
def run(a):
    sys.path.insert(0, str(Path(a.upstream).resolve()))
    from xKV.attn_patch.qwen import enable_qwen_xKV_eval
    from xKV.configurations import LayerGroup, xKVConfig
    from xKV.customized_cache.fake_layer_merge_dynamic_cache import FakeLayerMergingCache

    model, tokenizer = load_model(a.model, torch.bfloat16, a.device, "sdpa")
    docs = splits(a.data, a.seed)
    samples = fixed_samples(docs["test"], lambda text: tokenizer.encode(text, add_special_tokens=False),
                            a.context + a.score + 1, a.samples)
    results, full_logits, prefill_logits = {}, [], []
    layers = model.config.num_hidden_layers
    for method in ("full", "xkv_official_reference", "minicache_xkv_reference"):
        if method == "xkv_official_reference":
            enable_qwen_xKV_eval(model)
        config = None
        if method != "full":
            slerp = method == "minicache_xkv_reference"
            start = (layers // 2 + 1) // 2 * 2 if slerp else 0
            groups = [LayerGroup(layers=[i, i + 1]) for i in range(start, layers - 1, 2)]
            config = xKVConfig(num_layers=layers, layer_merge_impl="slerp" if slerp else "svd",
                               rank_k=a.rank, rank_v=a.rank, slerp_gamma=0.05, hadamard=False,
                               layer_groups=groups)
        rows = []
        for index, (meta, tokens) in enumerate(samples):
            ids = torch.tensor(tokens, device=a.device)[None]
            cache = FakeLayerMergingCache(config) if config is not None else None
            prefill_result, prefill_s = timed(a.device, lambda: model(ids[:, :a.context], use_cache=True,
                                                                      past_key_values=cache, logits_to_keep=1))
            cache = prefill_result.past_key_values
            count = storage_bytes({"key": cache.key_cache, "value": cache.value_cache})
            if method == "full":
                prefill_logits.append(prefill_result.logits.cpu())
            first_check = logit_metrics(prefill_result.logits.cpu(), prefill_logits[index])
            if first_check["max_abs"] > 0.02 or first_check["relative_l2"] > .012:
                raise RuntimeError(f"Upstream patch changed exact prefill on {meta['id']}: {first_check}")
            output = model(ids[:, a.context:-1], use_cache=True, past_key_values=cache).logits.cpu()
            targets = ids[:, a.context + 1:].cpu()
            if method == "full":
                full_logits.append(output)
            rows.append({**meta, "tokens": targets.numel(), "nll_sum": nll(output, targets),
                         "prefill_s": prefill_s, "actual_prefix_bytes": sum(count.values()),
                         "prefill_correctness": first_check, **logit_metrics(output, full_logits[index])})
        results[method] = rows
        print(method, lm_summary(rows), flush=True)
    save_json(a.out, {
        "evidence": "Official xKV reference code / dense simulated cache; MiniCache is the xKV harness variant",
        "upstream_commit": "05d91ecb0d698279aa4220fda5d7a5108036d692",
        "transformers": transformers_version, "torch": str(torch.__version__), "device": a.device,
        "model": a.model_id, "revision": a.revision, "seed": a.seed, "context": a.context,
        "rank": a.rank, "memory": memory(a.device),
        "methods": {key: {"summary": {**lm_summary(rows), "paired_delta_nll": paired_delta(rows, results["full"])},
                          "rows": rows} for key, rows in results.items()},
    })


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", default="third_party/checkouts/xKV")
    p.add_argument("--model", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--score", type=int, default=64)
    p.add_argument("--samples", type=int, default=12)
    p.add_argument("--seed", type=int, default=6202)
    p.add_argument("--rank", type=int, default=56)
    run(p.parse_args())


if __name__ == "__main__":
    main()
