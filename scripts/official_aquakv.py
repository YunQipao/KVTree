"""AQUA-KV upstream training and compact cache, using pinned local WikiText documents."""
import argparse
from functools import partial
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from transformers import __version__ as transformers_version
from transformers import AutoTokenizer, DynamicCache

from src.cache.storage import storage_bytes
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll, paired_delta
from src.models.frozen import load_model
from src.profiling.timing import memory, timed


class OwnedPrefixCache(DynamicCache):
    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        # The stock DynamicCache keeps a view of the first slice when empty.
        return super().update(key_states.clone(), value_states.clone(), layer_idx, cache_kwargs)


def aquakv_bytes(cache, keys, values):
    suffix = cache.suffix_cache
    chunks = suffix.quantized_caches
    return storage_bytes({
        "compressed_and_base": [(c.key_states_cache, c.value_states_cache) for c in chunks],
        "positional_metadata": [(c.cos, c.sin) for c in chunks],
        "held_reconstructions": [(c.previous_key_reconstruction, c.previous_value_reconstruction) for c in chunks],
        "buffer_metadata": suffix.buffer_kwargs,
        "prefix": (cache.prefix_cache.key_cache, cache.prefix_cache.value_cache),
        "buffer": (suffix.buffer_cache.key_cache, suffix.buffer_cache.value_cache),
        "predictors": [list(p.parameters()) for p in (*keys.values(), *values.values())],
    })


def run(a):
    sys.path.insert(0, str(Path(a.upstream).resolve()))
    import train_predictors
    from aquakv import datautils
    from aquakv.cache_utils import PredictorHiggsCache, SingleChunkQuantizedCacheWithPredictors, TreatPrefixSeparately
    from aquakv.quantizers import HiggsQuantizer

    torch.set_num_threads(4)
    seed = 6202
    tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
    manifest = splits(a.data, seed)
    tokenize = lambda text: tokenizer.encode(text, add_special_tokens=False)
    fit = fixed_samples(manifest["fit"], tokenize, a.context, a.fit)
    documents = fixed_samples(manifest["test"], tokenize, a.context + a.score + 1, a.samples)
    training = [torch.tensor(tokens)[None] for _, tokens in fit]
    train_args = ["train_predictors.py", "--model_name", a.model, "--dataset", "local_wikitext",
                  "--devices", a.device, "--model_seqlen", str(a.context), "--seed", str(seed),
                  "--total_nsamples", str(a.fit), "--valid_nsamples", "2",
                  "--torch_dtype", "bfloat16", "--edenn_d", "2", "--edenn_n", "16",
                  "--hadamard_groupsize", "128", "--predictors_output_path", a.predictors,
                  "--not_quantize_first_layer"]
    if not Path(a.predictors).exists():
        from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding
        original_rope = Qwen2RotaryEmbedding.forward

        def align_rotary_device(module, x, position_ids):
            module.to(x.device)
            return original_rope(module, x, position_ids.to(x.device))

        with (patch.object(datautils, "get_loaders", return_value=training), patch.object(sys, "argv", train_args),
              patch.object(Qwen2RotaryEmbedding, "forward", align_rotary_device)):
            _, train_s = timed(a.device, train_predictors.main)
    else:
        train_s = None

    with torch.inference_mode():
        fitted = torch.load(a.predictors, map_location=a.device, weights_only=False)
        keys, values = fitted["key_predictors"], fitted["value_predictors"]
        model, _ = load_model(a.model, torch.bfloat16, a.device, "sdpa")
        channel_size = model.config.num_key_value_heads * model.config.head_dim
        quant = HiggsQuantizer(hadamard_groupsize=128, edenn_d=2, edenn_n=16, channel_size=channel_size)
        create = partial(SingleChunkQuantizedCacheWithPredictors, quantizer=quant,
                         key_predictors=keys, value_predictors=values)
        results = {"full": [], "aquakv": []}
        for meta, tokens in documents:
            ids = torch.tensor(tokens, device=a.device)[None]
            stock = model(ids[:, :a.context], use_cache=True, logits_to_keep=1)
            dense = storage_bytes({"prefix": (stock.past_key_values.key_cache, stock.past_key_values.value_cache)})
            exact = model(ids[:, a.context:-1], use_cache=True, past_key_values=stock.past_key_values).logits
            prefix_cache = OwnedPrefixCache() if a.owned_prefix else DynamicCache()
            cache = TreatPrefixSeparately(prefix_size=4, prefix_cache=prefix_cache,
                                           suffix_cache=PredictorHiggsCache(config=model.config, min_buffer_size=128,
                                                                           make_quantized_cache=create,
                                                                           save_dequantized_values=False))
            prefix, prefill_s = timed(a.device, lambda: model(ids[:, :a.context], use_cache=True,
                                                              past_key_values=cache, logits_to_keep=1))
            equivalence = logit_metrics(prefix.logits, stock.logits)
            if equivalence["max_abs"] > 0.02 or equivalence["relative_l2"] > .012:
                raise RuntimeError(f"Upstream AQUA-KV altered exact prefix logits: {equivalence}")
            measured = aquakv_bytes(cache, keys, values)
            logits, decode_s = timed(a.device, lambda: model(ids[:, a.context:-1], use_cache=True, past_key_values=cache).logits)
            target = ids[:, a.context + 1:]
            for tag, prediction, breakdown in [("full", exact, dense), ("aquakv", logits, measured)]:
                results[tag].append({**meta, "tokens": target.numel(), "nll_sum": nll(prediction, target),
                                     "actual_prefix_bytes": sum(breakdown.values()), "byte_components": breakdown,
                                     "aqua_prefill_s": prefill_s, "aqua_continuation_s": decode_s,
                                     "prefill_correctness": equivalence, **logit_metrics(prediction, exact)})
            print(meta["id"], flush=True)
        save_json(a.out, {"evidence": "Official AQUA-KV predictors and compact reference cache / local data adapter",
                          "upstream_commit": "e744183f2f3a4a90381f20a6975456871fd1ae29",
                          "model": a.model_id, "revision": a.revision, "context": a.context,
                          "device": a.device, "seed": seed, "transformers": transformers_version,
                          "owned_prefix_storage": a.owned_prefix,
                          "torch": str(torch.__version__), "calibration_s": train_s, "memory": memory(a.device),
                          "fit_manifest": [m for m, _ in fit],
                          "methods": {k: {"summary": {**lm_summary(v), "paired_delta_nll": paired_delta(v, results["full"])},
                                          "rows": v} for k, v in results.items()}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--upstream", default="third_party/checkouts/aquakv")
    p.add_argument("--model", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--predictors", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--score", type=int, default=64)
    p.add_argument("--fit", type=int, default=16)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--owned-prefix", action="store_true", help="Release full-storage backing allocations of prefix views")
    run(p.parse_args())


if __name__ == "__main__":
    main()
