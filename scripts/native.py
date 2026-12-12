import argparse
from dataclasses import asdict, replace
from pathlib import Path
import statistics
from time import perf_counter

import torch
from torch.nn import functional as F

from src.evaluation.data import fixed_samples, save_json, splits
from src.evaluation.metrics import lm_summary, logit_metrics, nll
from src.models.native import NativeCache, NativeConfig, NativeLM
from src.profiling.timing import memory, timed


def byte_tokens(text):
    return list(text.encode("utf-8"))


def param_count(model):
    return sum(p.numel() for p in model.parameters())


@torch.inference_mode()
def verify(model):
    c = model.config
    device = next(model.parameters()).device
    ids = torch.randint(c.vocab, (2, 53), device=device)
    ref = model(ids)
    max_abs, relative = (0.02, 0.012) if ref.dtype == torch.bfloat16 else (5e-5, 1e-5)
    results = {}
    for mode in ("materialized", "compact"):
        for chunk in (1, 7, 33, 53):
            cache = NativeCache(c.layers, mode)
            logits = torch.cat([model(block, cache) for block in ids.split(chunk, dim=1)], dim=1)
            metrics = logit_metrics(logits, ref)
            passed = metrics["max_abs"] <= max_abs and metrics["relative_l2"] <= relative
            results[f"{mode}/{chunk}"] = {**metrics, "pass": passed, "cache_bytes": cache.bytes(c.method)}
    return results


@torch.inference_mode()
def system(model, device, length, batch, generated, repeats):
    cfg = model.config
    result = {}
    ids = torch.randint(cfg.vocab, (batch, length), device=device)
    for mode in ("materialized", "compact"):
        rows = []
        for index in range(repeats + 2):
            if torch.device(device).type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            cache = NativeCache(cfg.layers, mode)

            def prefill():
                return model(ids, cache)[:, -1:].argmax(-1)

            first, prefill_time = timed(device, prefill)

            def decode():
                step = first
                for _ in range(generated - 1):
                    step = model(step, cache).argmax(-1)
                return step

            _, decode_time = timed(device, decode)
            if index >= 2:
                rows.append({"ttft_s": prefill_time, "tpot_s": decode_time / (generated - 1),
                             "e2e_s": prefill_time + decode_time,
                             "decode_tokens_s": (generated - 1) * batch / decode_time,
                             "output_tokens_s": generated * batch / (prefill_time + decode_time)})
                peak = memory(device)
        result[mode] = {"raw": rows,
                        "p50": {k: statistics.median(row[k] for row in rows) for k in rows[0]},
                        "p95": {k: sorted(row[k] for row in rows)[-1] if len(rows) < 20 else
                                statistics.quantiles([row[k] for row in rows], n=20, method="inclusive")[-1]
                                for k in rows[0]},
                        "cache_bytes": cache.bytes(cfg.method), **peak}
    return result


@torch.inference_mode()
def evaluate(model, samples, device):
    return lm_summary([{"id": meta["id"], "tokens": len(tokens) - 1,
                        "nll_sum": nll(model(torch.tensor(tokens[:-1], device=device)[None]),
                                       torch.tensor(tokens[1:], device=device)[None])}
                       for meta, tokens in samples])


def train(model, args, docs, evaluation, checkpoint):
    device = args.device
    train_data = torch.tensor(list("\n\n".join(d["text"] for d in docs).encode()[:args.train_tokens + 1]),
                              dtype=torch.uint8)
    tokens_per_step = args.batch * args.train_context
    steps = args.train_tokens // tokens_per_step
    if len(train_data) < steps * tokens_per_step + 1 or steps == 0:
        raise ValueError("Insufficient corpus or training steps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.95))
    start, history, step = perf_counter(), [], 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location=device, weights_only=True)
        if state["config"] != asdict(model.config) or state["settings"] != [args.seed, args.batch, args.train_context, args.train_tokens]:
            raise ValueError("Checkpoint configuration differs")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        step, history = state["step"], state["history"]
    initial_tokens = step * tokens_per_step
    model.train()
    while step < steps:
        left = step * tokens_per_step
        a = train_data[left:left + tokens_per_step].reshape(args.batch, -1).to(device=device, dtype=torch.long)
        b = train_data[left + 1:left + tokens_per_step + 1].reshape(args.batch, -1).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(a).flatten(end_dim=-2), b.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        step += 1
        if step % 100 == 0 or step == steps:
            history.append({"tokens": step * tokens_per_step, "batch_nll": float(loss.detach()),
                            "train_segment_seconds": perf_counter() - start})
            state = {"config": asdict(model.config), "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "step": step, "history": history,
                     "settings": [args.seed, args.batch, args.train_context, args.train_tokens]}
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(state, tmp)
            tmp.replace(checkpoint)
            print(model.config.method, history[-1], flush=True)
    wall = perf_counter() - start
    model.eval()
    return {"train_tokens": step * tokens_per_step, "training_history": history,
            "session_training_seconds": wall,
            "session_training_tokens_s": (step * tokens_per_step - initial_tokens) / wall,
            "quality": {split: evaluate(model, data, device) for split, data in evaluation.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("verify", "train"), required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="float32")
    parser.add_argument("--load-trained", action="store_true", help="Load existing GQA, CLA and ResGQA checkpoints for profiling")

    parser.add_argument("--seed", type=int, default=6202)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--train-tokens", type=int, default=1_000_000)
    parser.add_argument("--train-context", type=int, default=128)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--system-context", type=int, default=512)
    parser.add_argument("--system-batch", type=int, default=1)
    parser.add_argument("--generated", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--match-params", action="store_true")
    parser.add_argument("--delta", type=int, default=8)
    parser.add_argument("--window", type=int, default=32)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    if min(args.system_context, args.system_batch, args.repeats, args.threads) < 1 or args.generated < 2:
        parser.error("Invalid profiling sizes")
    if args.mode == "train" and (args.dtype != "float32" or args.load_trained):
        parser.error("Training uses FP32 and resumes its own checkpoint")
    torch.set_num_threads(args.threads)
    evidence = "Reduced-scale Replication"
    if args.mode == "verify":
        evidence = "Trained Level 0 System Benchmark" if args.load_trained else "Random-weight System Benchmark"
    record = {"evidence": evidence,
              "settings": {k: v for k, v in vars(args).items() if k not in {"data", "out", "checkpoints"}},
              "torch": str(torch.__version__), "models": {}}
    if args.mode == "train":
        if not args.data:
            parser.error("--data is required for training")
        data = splits(args.data, args.seed)
        evaluation = {s: fixed_samples(data[s], byte_tokens, 512, 16) for s in ("validation", "test")}
        record["evaluation_manifest"] = {s: [m for m, _ in items] for s, items in evaluation.items()}
        args.checkpoints.mkdir(parents=True, exist_ok=True)
    base = NativeConfig(method="gqa", delta=args.delta, window=args.window)
    target = param_count(NativeLM(base))
    for method in ("gqa", "cla", "res"):
        config = replace(base, method=method)
        if args.match_params:
            parameter_delta = target - param_count(NativeLM(config))
            config = replace(config, ff=config.ff + round(parameter_delta / (3 * config.width * config.layers)))
        torch.manual_seed(args.seed)
        model = NativeLM(config)
        suffix = "" if (args.delta, args.window) == (8, 32) else f"-delta{args.delta}-win{args.window}"
        path = args.checkpoints / f"{method}-{config.ff}-{args.seed}{suffix}.pt"
        if args.load_trained:
            state = torch.load(path, map_location="cpu", weights_only=True)
            if state["config"] != asdict(config):
                raise ValueError(f"Checkpoint config differs for {method}")
            model.load_state_dict(state["model"])
        model = model.to(device=args.device, dtype=getattr(torch, args.dtype)).eval()
        row = {"parameters": param_count(model), "config": asdict(config), "correctness": verify(model)}
        if not all(item["pass"] for item in row["correctness"].values()):
            record["models"][method] = row
            save_json(args.out, record)
            raise RuntimeError(f"{method} correctness gate failed")
        if args.mode == "verify":
            row["system"] = system(model, args.device, args.system_context, args.system_batch, args.generated, args.repeats)
        else:
            row.update(train(model, args, data["fit"], evaluation, path))
            with torch.inference_mode():
                cache = NativeCache(config.layers, "compact")
                ids = torch.tensor(evaluation["validation"][0][1], device=args.device)[None]
                model(ids, cache)
                row["trained_compact_cache_512_bytes"] = cache.bytes(method)
            row["trained_correctness"] = verify(model)
            if not all(item["pass"] for item in row["trained_correctness"].values()):
                record["models"][method] = row
                save_json(args.out, record)
                raise RuntimeError(f"{method} trained correctness gate failed")
        record["models"][method] = row
        save_json(args.out, record)
        print(method, row.get("quality", "verified"), flush=True)


if __name__ == "__main__":
    main()
