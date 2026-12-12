import argparse
import platform
from pathlib import Path
import statistics

import torch

from scripts.frozen import choose_strength, prefill
from src.baselines.frozen import PrefixCodec
from src.evaluation.data import save_json
from src.models.frozen import PrefixReplayCache, cache_pairs, load_model
from src.cache.storage import storage_bytes
from src.profiling.timing import memory, synchronize, timed


def summarize(rows):
    p50 = {key: statistics.median(r[key] for r in rows) for key in rows[0]}
    p95 = {key: sorted(r[key] for r in rows)[max(0, int(.95 * len(rows) + .999999) - 1)] for key in rows[0]}
    return {"p50": p50, "p95_nearest_rank": p95}


@torch.inference_mode()
def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    dtype = getattr(torch, a.dtype)
    (model, _), load_s = timed(a.device, lambda: load_model(a.model, dtype, a.device, a.backend))
    c = model.config
    dims = (c.num_hidden_layers, c.num_key_value_heads, c.hidden_size // c.num_attention_heads,
            torch.empty((), dtype=dtype).element_size())
    if a.prefix + a.output > c.max_position_embeddings:
        raise ValueError("Requested context exceeds model configuration")
    inputs = torch.randint(500, min(12000, c.vocab_size), (a.batch, a.prefix), device=a.device)
    logs = {"evidence": "Pretrained checkpoint / synthetic prompts; wall-clock timings",
            "settings": {k: v for k, v in vars(a).items() if k not in {"model", "out"}},
            "machine": platform.machine(), "os": platform.system(), "torch": str(torch.__version__),
            "model_load_s": load_s, "methods": {}}
    for method in ("stock", "full", "quant", "xkv_prefix"):
        rows = []
        bytes_after = {}
        for repeat in range(a.warmup + a.repeats):
            if a.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats(a.device)
            initial, prefill_s = timed(a.device, lambda: prefill(model, inputs))
            token, first_s = timed(a.device, lambda: initial.logits[:, -1:].argmax(dim=-1))
            original = cache_pairs(initial.past_key_values)
            prefix_total = sum(storage_bytes({"full": original}).values())
            if method == "stock":
                cache, encode_s, prefix_bytes = initial.past_key_values, 0., {"full": prefix_total}
            else:
                strength = choose_strength(method, a.budget, a.prefix, *dims, 32)
                codec, encode_s = timed(a.device, lambda: PrefixCodec(original, method, strength))
                cache, prefix_bytes = PrefixReplayCache(codec), codec.bytes()
                # Only the request cache may own the codec. A loop-local reference
                # otherwise keeps the previous request alive during the next prefill.
                del codec
            del original, initial
            synchronize(a.device)

            def decode():
                last = token
                for _ in range(a.output - 1):
                    step = model(last, past_key_values=cache, use_cache=True, logits_to_keep=1)
                    last = step.logits[:, -1:].argmax(-1)

            _, decode_s = timed(a.device, decode)
            if repeat >= a.warmup:
                ttft = prefill_s + first_s
                total = ttft + encode_s + decode_s
                rows.append({"prefill_s": prefill_s, "ttft_s": ttft,
                             "offline_encode_s": encode_s, "decode_s": decode_s,
                             "tpot_s": decode_s / (a.output - 1), "e2e_s": total,
                             "decode_tokens_s": a.batch * (a.output - 1) / decode_s,
                             "output_tokens_s": a.batch * a.output / total})
                bytes_after = (storage_bytes({"full": cache_pairs(cache)}) if method == "stock" else cache.bytes())
            del cache
        logs["methods"][method] = {**summarize(rows), "raw": rows, "prefix_bytes": prefix_bytes,
                                   "after_generation_bytes": bytes_after, **memory(a.device)}
        save_json(a.out, logs)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p.add_argument("--backend", choices=("sdpa", "eager", "flash_attention_2"), default="sdpa")
    p.add_argument("--prefix", type=int, default=512)
    p.add_argument("--batch", type=int, default=1)
    p.add_argument("--output", type=int, default=32)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=6202)
    p.add_argument("--budget", type=float, default=.33)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    if a.output < 2 or min(a.prefix, a.batch, a.repeats, a.threads) < 1 or a.warmup < 0 or not 0 < a.budget <= 1:
        p.error("Invalid profiling sizes or budget")
    run(a)


if __name__ == "__main__":
    main()
