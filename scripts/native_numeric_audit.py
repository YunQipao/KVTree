"""Diagnose shape-dependent BF16 arithmetic without changing the frozen gate."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.native import param_count
from src.evaluation.data import save_json
from src.evaluation.metrics import logit_metrics
from src.models.native import NativeCache, NativeConfig, NativeLM


@torch.inference_mode()
def audit(args):
    torch.set_num_threads(4)
    base = NativeConfig(method="gqa")
    target = param_count(NativeLM(base))
    report = {"evidence": "Trained Level 0 numerical diagnosis", "seed": 6202,
              "torch": str(torch.__version__), "device": torch.cuda.get_device_name(),
              "threshold": {"max_abs": 0.02, "relative_l2": 0.012}, "models": {}}
    for method in ("gqa", "cla", "res"):
        config = replace(base, method=method)
        config = replace(config, ff=config.ff + round((target - param_count(NativeLM(config))) / (3 * config.width * config.layers)))
        state = torch.load(Path(args.checkpoints) / f"{method}-{config.ff}-6202.pt", map_location="cpu", weights_only=True)
        assert state["config"] == asdict(config)
        torch.manual_seed(6202)
        ids = torch.randint(config.vocab, (2, 53), device="cuda")
        row = {}
        for dtype in (torch.float32, torch.bfloat16):
            model = NativeLM(config).to(device="cuda", dtype=dtype).eval()
            model.load_state_dict(state["model"])
            for backend in ("default", "math"):
                with (sdpa_kernel(SDPBackend.MATH) if backend == "math" else nullcontext()):
                    ref = model(ids)
                    settings = {}
                    for chunk in (1, 7, 33, 53):
                        outputs = {}
                        for mode in ("materialized", "compact"):
                            cache = NativeCache(config.layers, mode)
                            outputs[mode] = torch.cat([model(block, cache) for block in ids.split(chunk, dim=1)], dim=1)
                        metrics = logit_metrics(outputs["compact"], ref)
                        metrics["original_gate_pass"] = metrics["max_abs"] <= (0.02 if dtype == torch.bfloat16 else 5e-5) and metrics["relative_l2"] <= (0.012 if dtype == torch.bfloat16 else 1e-5)
                        settings[str(chunk)] = {"compact_vs_full_sequence": metrics,
                                              "compact_vs_materialized_same_chunks": logit_metrics(outputs["compact"], outputs["materialized"])}
                    row[f"{dtype}/{backend}"] = settings
            del model
        report["models"][method] = row
        save_json(args.out, report)
        print(method, row, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", default="checkpoints")
    parser.add_argument("--out", required=True)
    audit(parser.parse_args())
