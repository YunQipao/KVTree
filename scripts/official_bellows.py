"""BellowsKV-A upstream compatibility pilot on a supported cached Mistral model."""
import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version

from src.cache.storage import storage_bytes
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll, paired_delta
from src.profiling.timing import memory, timed


def bytes_bellows(cache):
    fields = ("cK", "sK", "zK", "cV", "sV", "zV")
    return storage_bytes({
        "packed_and_quant_metadata": [[getattr(g, f) for f in fields] for g in cache.groups],
        "exact_window": [(w.K, w.V) for w in cache.windows],
        "tail_latent": [(g.tK, g.tV) for g in cache.groups],
        "intermediate": [(g.acc, g.deq) for g in cache.groups],
        "runtime_factors": [[w.WdK, w.WdV, w.WuK_p, w.WuV_p] for w in cache.rt.layers.values()],
    })


@torch.inference_mode()
def run(a):
    sys.path.insert(0, str(Path(a.upstream).resolve()))
    import bellowskv
    from bellowskv import api, runtime as upstream_runtime

    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, trust_remote_code=False,
                                                torch_dtype=torch.float16, attn_implementation="sdpa").to(a.device).eval()
    cfg = bellowskv.BellowsConfig(group_size=2, r_k=1024, r_v=512, calib_windows=a.fit,
                                 calib_seq=a.context, calib_code_frac=0., decode_block=None)
    data = splits(a.data, a.seed)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    fit = fixed_samples(data["fit"], encode, a.context, a.fit)
    test = fixed_samples(data["test"], encode, a.context + a.score + 1, a.samples)
    def local_windows(*args, **kwargs):
        return [torch.tensor(x) for _, x in fit], {"code": "none", "text": "WikiText-2 Raw train"}
    with patch.object(api, "calibration_windows", side_effect=local_windows):
        _, fit_s = timed(a.device, lambda: bellowskv.enable(model, tokenizer, config=cfg, factors_path=a.factors))
    class CompatibleBellowsLayer(upstream_runtime.BellowsLayer):
        def get_max_cache_shape(self):
            return self.get_max_length()

        def get_mask_sizes(self, cache_position):
            return self.seen + cache_position.numel(), 0

    runtime = model.bellowskv
    first, references, rows = [], [], {"full": [], "bellows_a": []}
    for name in rows:
        for i, (meta, tokens) in enumerate(test):
            ids = torch.tensor(tokens, device=a.device)[None]
            with patch.object(upstream_runtime, "BellowsLayer", CompatibleBellowsLayer):
                method_cache = runtime.new_cache() if name == "bellows_a" else None
            prefix = model(ids[:, :a.context], use_cache=True, logits_to_keep=1, past_key_values=method_cache)
            cache = prefix.past_key_values
            count = (bytes_bellows(cache) if method_cache is not None else
                     storage_bytes({"dense": [(layer.keys, layer.values) for layer in cache.layers]}))
            if name == "full":
                first.append(prefix.logits)
            metrics = logit_metrics(prefix.logits, first[i])
            if metrics["max_abs"] > .0625 or metrics["logits_kl"] > .001:
                raise RuntimeError(f"BellowsKV-A prefill correctness failed: {metrics}")
            cont, target = ids[:, a.context:-1], ids[:, a.context + 1:]
            prediction = []
            for position in range(cont.shape[1]):
                step = model(cont[:, position:position + 1], use_cache=True, logits_to_keep=1, past_key_values=cache)
                prediction.append(step.logits)
                cache = step.past_key_values
            pred = torch.cat(prediction, dim=1)
            if name == "full":
                references.append(pred)
            rows[name].append({**meta, "tokens": target.numel(), "nll_sum": nll(pred, target),
                               "actual_prefix_bytes": sum(count.values()), "byte_components": count,
                               "prefill_correctness": metrics, **logit_metrics(pred, references[i])})
        print(name, lm_summary(rows[name]), flush=True)
    save_json(a.out, {"evidence": "Official BellowsKV-A / reduced calibration and supported model",
                     "upstream_commit": "74cefc5b3e0dafc249e3f5ca7477f9726eb0c809",
                     "model": "Mistral-7B-Instruct-v0.3", "revision": a.revision, "transformers": transformers_version,
                     "torch": str(torch.__version__), "device": a.device, "context": a.context, "seed": a.seed,
                     "fit_manifest": [m for m, _ in fit], "calibration_s": fit_s, "memory": memory(a.device),
                     "methods": {key: {"summary": {**lm_summary(entries), "paired_delta_nll": paired_delta(entries, rows["full"])},
                                       "rows": entries} for key, entries in rows.items()}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", default="third_party/checkouts/BellowsKV")
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--factors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--score", type=int, default=16)
    p.add_argument("--fit", type=int, default=4)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=6202)
    run(p.parse_args())


if __name__ == "__main__":
    main()
