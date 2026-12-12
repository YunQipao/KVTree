"""KIVI upstream quality and persistent storage smoke on a supported Mistral checkpoint."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers import __version__ as transformers_version

from src.cache.storage import storage_bytes
from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll, paired_delta
from src.profiling.timing import memory, timed


@torch.inference_mode()
def run(a):
    sys.path.insert(0, str(Path(a.upstream).resolve()))
    from models.mistral_kivi import MistralForCausalLM_KIVI

    if a.inputs:
        source = Path(a.inputs).read_bytes()
        samples = json.loads(source)
        if len(samples) != a.samples or any(len(tokens) != a.context + a.score + 1 for _, tokens in samples):
            raise ValueError("Pretokenized input manifest differs from requested shape")
        input_sha = hashlib.sha256(source).hexdigest()
    else:
        tokenizer = AutoTokenizer.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
        samples = fixed_samples(splits(a.data, a.seed)["test"],
                                lambda text: tokenizer.encode(text, add_special_tokens=False),
                                a.context + a.score + 1, a.samples)
        input_sha = None
    results, first_full, reference = {}, [], []
    for method in ("full", "kivi_official"):
        config = AutoConfig.from_pretrained(a.model, local_files_only=True, trust_remote_code=False)
        if method == "kivi_official":
            config.k_bits = config.v_bits = 2
            config.group_size, config.residual_length, config.use_flash = 32, 128, False
            cls = MistralForCausalLM_KIVI
        else:
            cls = AutoModelForCausalLM
        model = cls.from_pretrained(a.model, config=config, torch_dtype=torch.float16,
                                    local_files_only=True).eval().to(a.device)
        rows = []
        for index, (meta, tokens) in enumerate(samples):
            ids = torch.tensor(tokens, device=a.device)[None]
            prefix = model(ids[:, :a.context], use_cache=True)
            initial = prefix.logits[:, -1:].cpu()
            cache = prefix.past_key_values
            prefix_bytes = sum(storage_bytes({"prefix": cache}).values())
            if method == "full":
                first_full.append(initial)
            first = logit_metrics(initial, first_full[index])
            if first["max_abs"] > 0.0625 or first["logits_kl"] > 0.001:
                raise RuntimeError(f"Exact prefill diverged: {first}")
            del prefix

            def decode():
                nonlocal cache
                logits = []
                for t in range(a.context, ids.shape[-1] - 1):
                    step = model(ids[:, t:t + 1], past_key_values=cache, use_cache=True)
                    cache = step.past_key_values
                    logits.append(step.logits)
                return torch.cat(logits, dim=1)

            logits, decode_s = timed(a.device, decode)
            logits = logits.cpu()
            if method == "full":
                reference.append(logits)
            target = ids[:, a.context + 1:].cpu()
            rows.append({**meta, "tokens": target.numel(), "nll_sum": nll(logits, target),
                         "prefix_bytes": prefix_bytes, "after_bytes": sum(storage_bytes({"kv": cache}).values()),
                         "session_decode_s": decode_s, "prefill_correctness": first,
                         **logit_metrics(logits, reference[index])})
            del cache
        results[method] = rows
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(method, lm_summary(rows), flush=True)
    save_json(a.out, {"evidence": "Official KIVI implementation / supported-model smoke",
                     "upstream_commit": "876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6",
                     "model": "Mistral-7B-Instruct-v0.3", "revision": a.revision,
                     "transformers": transformers_version, "torch": str(torch.__version__),
                     "device": a.device, "context": a.context, "seed": a.seed, "inputs_sha256": input_sha,
                     "memory": memory(a.device),
                     "methods": {method: {"summary": {**lm_summary(rows),
                                                       "paired_delta_nll": paired_delta(rows, results["full"])},
                                           "rows": rows} for method, rows in results.items()}})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--revision", required=True)
    p.add_argument("--upstream", default="third_party/checkouts/KIVI")
    p.add_argument("--data", required=True)
    p.add_argument("--inputs", help="Optional JSON manifest tokenized with the checkpoint-compatible tokenizer")
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--score", type=int, default=32)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--seed", type=int, default=6202)
    run(p.parse_args())


if __name__ == "__main__":
    main()
