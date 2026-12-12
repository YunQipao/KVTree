import math

import torch
from torch.nn import functional as F


def nll(logits, targets):
    return F.cross_entropy(logits.float().flatten(end_dim=-2), targets.flatten(), reduction="sum").item()


def logit_metrics(candidate, reference):
    candidate, reference = candidate.float(), reference.float()
    diff = candidate - reference
    logp, logq = reference.log_softmax(dim=-1), candidate.log_softmax(dim=-1)
    return {
        "max_abs": diff.abs().max().item(),
        "relative_l2": (diff.norm() / reference.norm().clamp_min(1e-12)).item(),
        "logits_kl": max(0., ((logp.exp() * (logp - logq)).sum(-1)).to(device="cpu", dtype=torch.float64).mean().item()),
        "top1_agreement": (candidate.argmax(-1) == reference.argmax(-1)).float().mean().item(),
    }


def lm_summary(items):
    tokens = sum(item["tokens"] for item in items)
    if not tokens:
        raise ValueError("No scored tokens")
    mean = sum(item["nll_sum"] for item in items) / tokens
    return {"nll": mean, "ppl": math.exp(mean), "scored_tokens": tokens, "documents": len(items)}


def paired_delta(items, reference):
    if [(x["id"], x["tokens"]) for x in items] != [(x["id"], x["tokens"]) for x in reference]:
        raise ValueError("Paired documents and token counts differ")
    return sum(x["nll_sum"] - y["nll_sum"] for x, y in zip(items, reference)) / sum(x["tokens"] for x in items)
