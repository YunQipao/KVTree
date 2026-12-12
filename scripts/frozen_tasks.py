"""Fixed, untruncated LongBench v1 diagnostic subsets for the shared cache API.

Prompt and scoring semantics follow THUDM/LongBench (ACL 2024); no chat wrapper
is applied to Base models. This is a subset evaluation, not the leaderboard.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import string
from time import perf_counter

import torch

from scripts.frozen import choose_strength, prefill
from src.baselines.frozen import PrefixCodec, fit_bases
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import logit_metrics
from src.models.frozen import PrefixReplayCache, cache_pairs, load_model
from src.profiling.timing import memory


def score(task, prediction, answer, classes):
    if task == "trec":
        prediction = prediction.lstrip("\n").split("\n")[0]
        matches = [c for c in classes if c in prediction]
        matches = [c for c in matches if c == answer or c not in answer]
        return 1 / len(matches) if answer in matches else 0.
    def normalize(text):
        text = text.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", text).split()
    p, a = normalize(prediction), normalize(answer)
    overlap = sum((Counter(p) & Counter(a)).values())
    return 2 * overlap / (len(p) + len(a)) if overlap else 0.


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    started = perf_counter()
    model, tokenizer = load_model(args.model, torch.bfloat16, "cuda:0", "sdpa")
    model_load_s = perf_counter() - started
    prompts = json.loads(Path(args.prompts).read_text())
    cfg = model.config
    dims = (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads, 2)
    if args.max_context + args.output > min(32768, cfg.max_position_embeddings):
        raise ValueError("Input plus output exceeds approved model context")
    docs = splits(args.calibration, args.seed)
    calibration = fixed_samples(docs["fit"], lambda t: tokenizer.encode(t, add_special_tokens=False), 512, 8)
    cal_hashes = {m["sha256"] for m, _ in calibration}
    strength = choose_strength("adjacent", .33, args.max_context, *dims, 32)
    teacher = [cache_pairs(prefill(model, torch.tensor(t, device="cuda")[None]).past_key_values) for _, t in calibration]
    basis = fit_bases(teacher, strength, "adjacent", args.seed)
    del teacher
    report = {"evidence": "Independent frozen-prefix baseline / LongBench v1 subset",
              "model": args.model_id, "revision": args.revision, "data_revision": args.data_revision,
              "seed": args.seed, "max_context": args.max_context, "output_budget": args.output,
              "sampling": "seeded shuffle; first N unique complete prompts within length cap; no truncation",
              "chat_template": None, "dtype": "bfloat16", "backend": "sdpa",
              "model_load_s": model_load_s, "torch": str(torch.__version__),
              "gpu": torch.cuda.get_device_name(), "calibration_manifest": [m for m, _ in calibration],
              "adjacent_rank": strength, "tasks": {}}
    for task in ("trec", "multifieldqa_en"):
        source = Path(args.data) / f"{task}.jsonl"
        rows = [json.loads(l) for l in source.read_text().splitlines() if l]
        random.Random(args.seed).shuffle(rows)
        chosen, seen = [], set()
        for row in rows:
            prompt = prompts[task].format(**row)
            digest = hashlib.sha256(prompt.encode()).hexdigest()
            context_hash = hashlib.sha256(row["context"].encode()).hexdigest()
            if context_hash in cal_hashes:
                raise ValueError("Calibration text equals evaluation context")
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if 128 <= len(tokens) <= args.max_context and context_hash not in seen:
                seen.add(context_hash)
                chosen.append((row, tokens, digest, context_hash))
            if len(chosen) == args.samples:
                break
        if len(chosen) < args.samples:
            raise ValueError(f"Insufficient unique untruncated {task} examples")
        task_report = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "rows": [], "summary": {}}
        report["tasks"][task] = task_report
        for index, (row, tokens, digest, context_hash) in enumerate(chosen):
            ids = torch.tensor(tokens, device="cuda")[None]
            prefix = prefill(model, ids[:, :-1])
            pairs = cache_pairs(prefix.past_key_values)
            full_bytes = sum(x.nbytes for pair in pairs for x in pair)
            methods = [("full", "full", 0, None), ("quant@0.5", "quant", 7, None),
                       ("kivi_ref", "kivi_ref", 2, None),
                       ("xkv_prefix@0.33", "xkv_prefix", choose_strength("xkv_prefix", .33, len(tokens)-1, *dims, 32), None),
                       ("adjacent@0.33", "adjacent", strength, basis)]
            # Seven-bit payload plus two FP16 metadata values per 32 elements is 50% of BF16.
            bits = choose_strength("quant", .5, len(tokens)-1, *dims, 32)
            methods[1] = ("quant@0.5", "quant", bits, None)
            record = {"id": row["_id"], "prompt_sha256": digest, "context_sha256": context_hash,
                      "input_tokens": len(tokens), "answers": row["answers"], "methods": {}}
            first_ref = None
            for label, method, width, b in methods:
                codec = PrefixCodec(pairs, method, width, b, 32)
                cache = PrefixReplayCache(codec)
                prefix_bytes = codec.bytes()
                # The final prompt token is processed with compressed history; the first answer is affected.
                logits = model(ids[:, -1:], past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1:]
                if method == "full":
                    first_ref = logits
                comparison = logit_metrics(logits, first_ref)
                output, first = [], logits.argmax(-1)
                for step in range(args.output):
                    output.append(first.item())
                    if first.item() == tokenizer.eos_token_id:
                        break
                    if step + 1 < args.output:
                        first = model(first, past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1:].argmax(-1)
                prediction = tokenizer.decode(output, skip_special_tokens=True)
                record["methods"][label] = {"prediction": prediction,
                    "score": max(score(task, prediction, a, row["all_classes"]) for a in row["answers"]),
                    "exact_match": any(prediction.strip() == a.strip() for a in row["answers"]),
                    "prefix_bytes": prefix_bytes, "actual_prefix_ratio": sum(prefix_bytes.values()) / full_bytes,
                    "post_generation_bytes": cache.bytes(), "generated_tokens": len(output),
                    "first_answer_logit_metrics": comparison}
                del codec, cache
            task_report["rows"].append(record)
            save_json(args.out, report)
            print(task, index, len(tokens), {k: v["score"] for k, v in record["methods"].items()}, flush=True)
        for label, _, _, _ in methods:
            values = task_report["rows"]
            # Rotate complete answer sets, a deterministic mismatched-label diagnostic.
            shuffled = [max(score(task, r["methods"][label]["prediction"], a, chosen[(i+1) % len(chosen)][0]["all_classes"])
                            for a in chosen[(i+1) % len(chosen)][0]["answers"]) for i, r in enumerate(values)]
            task_report["summary"][label] = {"n": len(values), "score": sum(r["methods"][label]["score"] for r in values) / len(values),
                "exact_match": sum(r["methods"][label]["exact_match"] for r in values) / len(values),
                "rotated_label_score": sum(shuffled) / len(shuffled),
                "mean_prefix_ratio": sum(r["methods"][label]["actual_prefix_ratio"] for r in values) / len(values)}
    report["elapsed_s"] = perf_counter() - started
    report["memory"] = memory("cuda:0")
    save_json(args.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("model", "model-id", "revision", "data", "prompts", "calibration", "out"):
        p.add_argument("--" + arg, required=True)
    p.add_argument("--data-revision", default="5e628be450b7e67fb7ae6e201bd6d8f7056f7672")
    p.add_argument("--samples", type=int, default=16)
    p.add_argument("--max-context", type=int, default=8192)
    p.add_argument("--output", type=int, default=64)
    p.add_argument("--seed", type=int, default=6202)
    run(p.parse_args())
