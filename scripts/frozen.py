import argparse
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch

from src.baselines.frozen import PrefixCodec, fit_bases
from src.cache.storage import storage_bytes
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll, paired_delta
from src.models.frozen import PrefixReplayCache, cache_pairs, load_model
from src.profiling.timing import memory, timed


def choose_strength(method, budget, t, layers, heads, dim, element_bytes, group):
    if method == "full":
        return 0
    if method == "kivi_ref":
        return 2
    if method == "quant":
        return max(1, min(8, math.floor(8 * (budget * element_bytes - 4 / group) + 1e-6)))
    if method == "xkv_prefix":
        groups = (layers + 1) // 2
        return max(1, min(t, (1 if layers == 1 else 2) * heads * dim,
                          math.floor(budget * t * layers * heads * dim / (groups * t + layers * heads * dim))))
    root_ratio = 1 / layers if method == "adjacent" else 0
    return max(1, min(dim, int((budget - root_ratio) / (1 - root_ratio) * dim * t / (t + dim))))


def prefill(model, ids):
    return model(ids, use_cache=True, logits_to_keep=1)


def continuation(model, ids, cache, attention_layer):
    captured = []
    hook = model.model.layers[attention_layer].self_attn.o_proj.register_forward_pre_hook(
        lambda module, inputs: captured.append(inputs[0].detach())
    )
    try:
        logits = model(ids, past_key_values=cache, use_cache=True).logits
    finally:
        hook.remove()
    return logits, captured[0]


def generate(model, tokenizer, initial, cache, tokens):
    first = initial.argmax(-1)
    output = [first.item()]
    for _ in range(tokens - 1):
        first = model(first, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1].argmax(-1)[:, None]
        output.append(first.item())
    return tokenizer.decode(output, skip_special_tokens=True)


def ruler(model, tokenizer, args, methods, bases, dims):
    if not args.ruler:
        return None
    rows = [json.loads(line) for line in Path(args.ruler).read_text().splitlines() if line.strip()][:args.ruler_samples]
    result = {label: [] for label, _, _ in methods}
    if len(rows) != args.ruler_samples:
        raise ValueError("RULER manifest does not contain the requested sample count")
    for row in rows:
        prompt = row["input"] + row["answer_prefix"]
        ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(args.device)
        prefix = prefill(model, ids)
        original = cache_pairs(prefix.past_key_values)
        for label, method, target in methods:
            # Reuse the calibration-fitted strength. The RULER byte ratio is recorded from actual prompt length.
            strength = choose_strength(method, target, args.context, *dims, args.group)
            codec = PrefixCodec(original, method, strength, bases[label], args.group)
            prediction = generate(model, tokenizer, prefix.logits[:, -1:], PrefixReplayCache(codec), args.ruler_decode)
            expected = row["outputs"]
            em = len(expected) == 1 and prediction.strip().split("\n")[0] == expected[0]
            hit = sum(answer.casefold() in prediction.casefold() for answer in expected) / len(expected)
            result[label].append({"id": row["index"], "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                                  "observed_prefix_tokens": ids.shape[1], "prefix_bytes": sum(codec.bytes().values()),
                                  "generated": prediction, "expected": expected, "exact_match": em, "ruler_match": hit})
    return {"manifest_sha256": hashlib.sha256(Path(args.ruler).read_bytes()).hexdigest(),
            "decoded_tokens": args.ruler_decode,
            "methods": {label: {"examples": items, "exact_match": sum(x["exact_match"] for x in items) / len(items),
                                "ruler_match": sum(x["ruler_match"] for x in items) / len(items)}
                        for label, items in result.items()}}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))
    dtype = getattr(torch, args.dtype)
    (model, tokenizer), load_s = timed(args.device, lambda: load_model(args.model, dtype, args.device, args.backend))
    config = model.config
    h = config.num_key_value_heads
    dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    if args.context + args.score + 1 > config.max_position_embeddings:
        raise ValueError("Requested context exceeds model configuration")
    dims = (config.num_hidden_layers, h, dim, torch.empty((), dtype=dtype).element_size())
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    docs = splits(args.data, args.seed)
    fit = fixed_samples(docs["fit"], encode, args.context, args.fit)
    samples = fixed_samples(docs[args.split], encode, args.context + args.score + 1, args.samples)
    if {x["sha256"] for x, _ in fit} & {x["sha256"] for x, _ in samples}:
        raise RuntimeError("Calibration documents overlap evaluation documents")

    started = perf_counter()
    teacher = []
    for _, tokens in fit:
        ids = torch.tensor(tokens, device=args.device)[None]
        teacher.append(cache_pairs(prefill(model, ids).past_key_values))
    methods = [("full", "full", 1.)]
    for target in args.budgets:
        methods.extend((f"{name}@{target:g}", name, target) for name in args.methods)
    if args.kivi_reference:
        methods.append(("kivi_ref", "kivi_ref", None))
    bases, strengths = {}, {}
    for label, method, budget in methods:
        strengths[label] = choose_strength(method, budget, args.context, *dims, args.group)
        bases[label] = (fit_bases(teacher, strengths[label], method, args.seed)
                        if method in {"independent", "adjacent", "random"} else None)
    del teacher
    calibration_s = perf_counter() - started
    results = {label: [] for label, _, _ in methods}
    for meta, tokens in samples:
        ids = torch.tensor(tokens, device=args.device)[None]
        prefix, prefill_s = timed(args.device, lambda: prefill(model, ids[:, :args.context]))
        original = cache_pairs(prefix.past_key_values)
        cont, targets = ids[:, args.context:-1], ids[:, args.context + 1:]
        reference_prefix_bytes = sum(storage_bytes({"full": original}).values())
        # The stock path is also measured to expose prefix replay's concat overhead.
        attention_layer = config.num_hidden_layers // 2
        (stock_logits, stock_attention), stock_s = timed(
            args.device, lambda: continuation(model, cont, prefix.past_key_values, attention_layer)
        )
        reference = None
        for label, method, budget in methods:
            codec, encode_s = timed(args.device, lambda: PrefixCodec(original, method, strengths[label], bases[label], args.group))
            cache = PrefixReplayCache(codec)
            prefix_bytes = codec.bytes()
            (logits, attention), continuation_s = timed(
                args.device, lambda: continuation(model, cont, cache, attention_layer)
            )
            attention_error = ((attention.float() - stock_attention.float()).norm() /
                               stock_attention.float().norm().clamp_min(1e-12)).item()
            if cache.parent is not None:
                raise RuntimeError("A reconstructed parent survived a request step")
            if method == "full":
                check = logit_metrics(logits, stock_logits)
                if check["max_abs"] > 5e-5 or check["relative_l2"] > 1e-5:
                    raise RuntimeError(f"Full replay cache diverges from stock Full KV: {check}")
                reference = logits
            quality = logit_metrics(logits, reference)
            results[label].append({**meta, "tokens": targets.numel(), "nll_sum": nll(logits, targets),
                                   "prefix_bytes": prefix_bytes, "prefix_elements": sum(t.numel() for pair in original for t in pair),
                                   "full_prefix_bytes": reference_prefix_bytes, "post_decode_bytes": cache.bytes(),
                                   "actual_prefix_ratio": sum(prefix_bytes.values()) / reference_prefix_bytes,
                                   "ttft_exact_prefill_s": prefill_s, "offline_encode_s": encode_s,
                                   "teacher_forced_continuation_s": continuation_s,
                                   "stock_continuation_s": stock_s, "cache_update_host_s": cache.reconstruct_host_s,
                                   "attention_output_relative_l2": attention_error, **quality})
        print(args.model_id, args.split, meta["id"], flush=True)
    report = {"evidence": "Independent Reimplementation / frozen prefix replay",
              "model": args.model_id, "revision": args.revision, "data_revision": args.data_revision,
              "device": args.device, "backend": args.backend, "dtype": args.dtype, "seed": args.seed,
              "system": platform.system(), "architecture": platform.machine(), "torch": str(torch.__version__),
              "context": args.context, "split": args.split, "calibration_manifest": [m for m, _ in fit],
              "evaluation_manifest": [m for m, _ in samples], "fit_count": args.fit,
              "max_position_embeddings": config.max_position_embeddings, "layer_count": config.num_hidden_layers,
              "kv_heads": h, "head_dim": dim, "attention_probe_layer": attention_layer,
              "model_load_s": load_s, "calibration_s": calibration_s,
              "memory": memory(args.device), "methods": {}}
    for label, method, budget in methods:
        rows = results[label]
        report["methods"][label] = {"method": method, "target_prefix_ratio": budget, "strength": strengths[label],
                                    "summary": {**lm_summary(rows), "paired_delta_nll": paired_delta(rows, results["full"])},
                                    "rows": rows}
    save_json(args.out, report)
    if args.ruler:
        report["ruler"] = ruler(model, tokenizer, args, methods, bases, dims)
        save_json(args.out, report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--model-id", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--data-revision", default="b08601e04326c79dfdd32d625aee71d232d685c3")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    p.add_argument("--backend", choices=("eager", "sdpa", "flash_attention_2"), default="sdpa")
    p.add_argument("--split", choices=("validation", "test"), default="validation")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--score", type=int, default=64)
    p.add_argument("--fit", type=int, default=8)
    p.add_argument("--samples", type=int, default=8)
    p.add_argument("--methods", choices=("independent", "adjacent", "quant", "random", "xkv_prefix"), nargs="+",
                   default=["independent", "adjacent", "quant", "random", "xkv_prefix"])
    p.add_argument("--budgets", type=float, nargs="+", default=[0.5, 0.33, 0.25])
    p.add_argument("--group", type=int, default=32)
    p.add_argument("--kivi-reference", action="store_true", help="Also run asymmetric 2-bit fixed-prefix reference")
    p.add_argument("--ruler")
    p.add_argument("--ruler-samples", type=int, default=8)
    p.add_argument("--ruler-decode", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=6202)
    args = p.parse_args()
    if min(args.fit, args.samples, args.score, args.context, args.ruler_samples, args.ruler_decode, args.threads) < 1:
        p.error("Sample counts, context, decoding length and threads must be positive")
    if not all(0 < x <= 1 for x in args.budgets) or len(set(args.budgets)) != len(args.budgets):
        p.error("Distinct budgets must be in (0, 1]")
    run(args)


if __name__ == "__main__":
    main()
