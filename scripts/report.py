"""Aggregate measured Phase 2 JSON files without combining devices or evidence types."""
import argparse
import csv
import json
import random
from pathlib import Path
from statistics import mean


def ci_delta(rows, reference):
    deltas = [(a["nll_sum"] - b["nll_sum"], b["tokens"]) for a, b in zip(rows, reference)]
    if [(r["id"], r["tokens"]) for r in rows] != [(r["id"], r["tokens"]) for r in reference]:
        raise ValueError("Document pairs differ in bootstrap")
    rng = random.Random(6202)
    trials = []
    for _ in range(2000):
        batch = rng.choices(deltas, k=len(deltas))
        trials.append(sum(x[0] for x in batch) / sum(x[1] for x in batch))
    return sorted(trials)[50], sorted(trials)[1949]


def collect(directory):
    frozen, native, systems, retrieval, upstream, longbench = [], [], [], [], [], []
    for path in sorted(directory.glob("*.json")):
        d = json.loads(path.read_text(encoding="utf-8"))
        if "tasks" in d and "model" in d:
            for task, result in d["tasks"].items():
                for name, stats in result["summary"].items():
                    rows = result["rows"]
                    deltas = [r["methods"][name]["score"] - r["methods"]["full"]["score"] for r in rows]
                    rng = random.Random(6202)
                    trials = sorted(mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
                    longbench.append({"artifact": path.stem, "model": d["model"], "task": task,
                                      "method": name, **stats, "paired_score_delta": mean(deltas),
                                      "delta_ci_low": trials[50], "delta_ci_high": trials[1949],
                                      "min_input_tokens": min(r["input_tokens"] for r in rows),
                                      "max_input_tokens": max(r["input_tokens"] for r in rows)})
        elif "split" in d and "methods" in d:
            ref = d["methods"]["full"]["rows"]
            for name, method in d["methods"].items():
                rows = method["rows"]
                lo, hi = ci_delta(rows, ref)
                frozen.append({
                    "artifact": path.stem, "model": d["model"], "device": d["device"], "split": d["split"],
                    "context": d["context"], "method": name, "target_ratio": method["target_prefix_ratio"],
                    "strength": method["strength"], "actual_ratio": mean(r["actual_prefix_ratio"] for r in rows),
                    "nll": method["summary"]["nll"], "ppl": method["summary"]["ppl"],
                    "paired_delta_nll": method["summary"]["paired_delta_nll"], "ci_low": lo, "ci_high": hi,
                    "worst_doc_delta_nll": max((a["nll_sum"] - b["nll_sum"]) / b["tokens"] for a, b in zip(rows, ref)),
                    "mean_kl": mean(r["logits_kl"] for r in rows), "mean_top1": mean(r["top1_agreement"] for r in rows),
                    "documents": len(rows), "scored_tokens": method["summary"]["scored_tokens"],
                })
            for name, r in d.get("ruler", {}).get("methods", {}).items():
                retrieval.append({"artifact": path.stem, "method": name, "samples": len(r["examples"]),
                                  "ruler_match": r["ruler_match"], "exact_match": r["exact_match"]})
        elif "models" in d and isinstance(d["models"], dict):
            for name, model in d["models"].items():
                if "quality" in model:
                    native.append({"artifact": path.stem, "method": name, "device": d["settings"]["device"],
                                   "seed": d["settings"]["seed"], "parameters": model["parameters"],
                                   "ffn_width": model["config"]["ff"], "train_tokens": model["train_tokens"],
                                   "test_nll": model["quality"]["test"]["nll"], "test_ppl": model["quality"]["test"]["ppl"],
                                   "train_time_s": model["session_training_seconds"]})
                for mode, stats in model.get("system", {}).items():
                    systems.append({"artifact": path.stem, "method": f"{name}/{mode}",
                                    "prefix_bytes": "", "after_decode_bytes": sum(stats["cache_bytes"].values()),
                                    "ttft_ms": stats["p50"]["ttft_s"] * 1e3, "tpot_ms": stats["p50"]["tpot_s"] * 1e3,
                                    "tpot_p95_ms": stats["p95"]["tpot_s"] * 1e3,
                                    "decode_tokens_s": stats["p50"]["decode_tokens_s"],
                                    "encode_ms": "", "peak_gpu_allocated": stats.get("gpu_peak_allocated", ""),
                                    "peak_gpu_reserved": stats.get("gpu_peak_reserved", "")})
        elif "settings" in d and "methods" in d:
            for name, stats in d["methods"].items():
                systems.append({"artifact": path.stem, "method": name, "prefix_bytes": sum(stats["prefix_bytes"].values()),
                                "after_decode_bytes": sum(stats["after_generation_bytes"].values()),
                                "ttft_ms": stats["p50"]["ttft_s"] * 1e3, "tpot_ms": stats["p50"]["tpot_s"] * 1e3,
                                "tpot_p95_ms": stats["p95_nearest_rank"]["tpot_s"] * 1e3,
                                "decode_tokens_s": stats["p50"]["decode_tokens_s"],
                                "encode_ms": stats["p50"]["offline_encode_s"] * 1e3,
                                "peak_gpu_allocated": stats.get("gpu_peak_allocated", ""),
                                "peak_gpu_reserved": stats.get("gpu_peak_reserved", "")})
        elif "upstream_commit" in d:
            for name, stats in d["methods"].items():
                upstream.append({"artifact": path.stem, "method": name, "nll": stats["summary"]["nll"],
                                 "ppl": stats["summary"]["ppl"], "paired_delta_nll": stats["summary"]["paired_delta_nll"],
                                 "actual_prefix_bytes": stats["rows"][0].get("actual_prefix_bytes", stats["rows"][0].get("prefix_bytes"))})
    return {"frozen_quality": frozen, "native_quality": native, "system": systems,
            "ruler": retrieval, "upstream": upstream, "longbench": longbench}


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    candidates = [r for r in rows if r["split"] == "test" and r["context"] == 512]
    devices = [r["device"] for r in candidates]
    if not devices:
        return
    device = next((d for d in devices if d.startswith("cuda")), devices[0])
    models = sorted({r["model"] for r in candidates if r["device"] == device})
    fig, axs = plt.subplots(1, len(models), figsize=(6.1 * len(models), 4.3), squeeze=False, layout="constrained")
    methods = [("independent", "Independent PCA"), ("adjacent", "Adjacent residual"), ("quant", "Packed uniform"),
               ("random", "Random projection"), ("xkv_prefix", "xKV-style SVD"), ("kivi_ref", "KIVI-style")]
    for model, ax in zip(models, axs[0]):
        subset = [r for r in candidates if r["device"] == device and r["model"] == model]
        for prefix, label in methods:
            values = sorted((r for r in subset if r["method"].split("@")[0] == prefix), key=lambda r: r["actual_ratio"])
            if values:
                ax.plot([r["actual_ratio"] for r in values], [r["paired_delta_nll"] for r in values], "o-", label=label)
        ax.axhline(0, linestyle=":", color="0.45", label="Full KV")
        ax.xaxis.set_major_formatter(PercentFormatter(1.))
        ax.grid(alpha=.25)
        ax.set(title=model.split("/")[-1], xlabel="Measured persistent KV bytes / Full KV",
               ylabel="Paired delta NLL (nats/token)")
    axs[0][-1].legend(fontsize=8)
    fig.suptitle(f"WikiText-2 held-out continuation after 512-token prefill · {device}")
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("results/phase2"))
    p.add_argument("--figure", action="store_true")
    a = p.parse_args()
    tables = collect(a.root / "raw")
    (a.root / "tables").mkdir(parents=True, exist_ok=True)
    for key, rows in tables.items():
        if rows:
            with (a.root / "tables" / f"{key}.csv").open("w", newline="", encoding="utf-8") as f:
                out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
                out.writeheader()
                out.writerows(rows)
    if a.figure:
        (a.root / "figures").mkdir(parents=True, exist_ok=True)
        plot(tables["frozen_quality"], a.root / "figures" / "quality_cache_512.png")


if __name__ == "__main__":
    main()
