"""Count supported forward and backward operator FLOPs on one native training batch."""
import argparse
from dataclasses import asdict, replace

import torch
from torch.nn import functional as F
from torch.utils.flop_counter import FlopCounterMode

from scripts.native import param_count
from src.evaluation.data import save_json
from src.models.native import NativeConfig, NativeLM


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--context", type=int, default=128)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    torch.manual_seed(6202)
    torch.set_num_threads(4)
    base = NativeConfig(method="gqa")
    target = param_count(NativeLM(base))
    models = {}
    for method in ("gqa", "cla", "res"):
        cfg = replace(base, method=method)
        delta = target - param_count(NativeLM(cfg))
        cfg = replace(cfg, ff=cfg.ff + round(delta / (3 * cfg.width * cfg.layers)))
        model = NativeLM(cfg).to(a.device).train()
        ids = torch.randint(cfg.vocab, (a.batch, a.context), device=a.device)
        with FlopCounterMode(display=False) as counter:
            loss = F.cross_entropy(model(ids).flatten(end_dim=-2), ids.roll(-1, dims=-1).flatten())
            loss.backward()
        models[method] = {"config": asdict(cfg), "registered_forward_backward_flops": counter.get_total_flops(),
                          "registered_ops": {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}}
    save_json(a.out, {"evidence": "One actual training-shaped forward and backward counted by PyTorch; "
                                  "omits unsupported operators and optimizer", "batch": a.batch,
                      "context": a.context, "device": a.device, "flop_models": models})


if __name__ == "__main__":
    main()
