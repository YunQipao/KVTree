"""Native cache audit, independent FP64 attention and per-operation diagnostics."""

import json, math, time
from pathlib import Path
from contextlib import nullcontext
from unittest.mock import patch
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from src.models import native as N
from src.evaluation.data import save_json

root = Path("results/phase2_5")


def model_for(m, trained=True):
    state = torch.load(
        Path("checkpoints") / f"{m}-{437 if m == 'res' else 448}-6202.pt", map_location="cpu", weights_only=True
    )
    torch.manual_seed(6202)
    model = N.NativeLM(N.NativeConfig(**state["config"]))
    if trained:
        model.load_state_dict(state["model"])
    return model.cuda().eval()


def dist(x, y, targets):
    def ordered(a):
        t = a.contiguous().view(torch.int16 if a.element_size() == 2 else torch.int32).long()
        return torch.where(t < 0, -(1 << (8 * a.element_size() - 1)) - t, t)

    ulp = (ordered(x) - ordered(y)).abs()
    x, y = x.double(), y.double()
    p = y.log_softmax(-1)
    q = x.log_softmax(-1)
    n = lambda a: F.cross_entropy(a.flatten(0, 1), targets.flatten()).item()
    a, b = n(x), n(y)
    return dict(
        max_abs=(x - y).abs().max().item(),
        relative=((x - y).norm() / y.norm().clamp_min(1e-20)).item(),
        ulp_max=ulp.max().item(),
        ulp_p99=ulp.float().quantile(0.99).item(),
        kl=((p.exp() * (p - q)).sum(-1).mean()).item(),
        top1=(x.argmax(-1) == y.argmax(-1)).double().mean().item(),
        nll=a,
        delta_nll=a - b,
        ppl=math.exp(a),
        delta_ppl=math.exp(a) - math.exp(b),
    )


def cached(model, ids, chunk, mode):
    cache = N.NativeCache(model.config.layers, mode)
    return torch.cat([model(t, cache) for t in ids.split(chunk, 1)], 1)


def generate(model, ids, mode):
    cache = N.NativeCache(model.config.layers, mode) if mode else None
    result = []
    for i in range(8):
        t = model(ids, cache)[:, -1:].argmax(-1)
        result.append(t)
        ids = t if mode else torch.cat((ids, t), 1)
    return torch.cat(result, 1).tolist()


def trace(model, ids, chunk, precise=False):
    # Record the actual rotary inputs and SDPA outputs. Merge masked columns
    # into their original token positions for comparisons across chunk sizes.
    records = [{} for _ in model.layers]
    original = N.rope
    sdpa = F.scaled_dot_product_attention
    cache = N.NativeCache(len(records), "compact") if chunk else None

    def rope(x, pos, theta):
        before.append(x)
        if not precise:
            return original(x, pos, theta)
        h = x.shape[-1] // 2
        ang = pos.double()[:, None] * theta ** (
            -torch.arange(h, device=x.device, dtype=torch.float64) / h
        )
        a, b = x.chunk(2, -1)
        return torch.cat((a * ang.cos() - b * ang.sin(), a * ang.sin() + b * ang.cos()), -1)

    def attention(q, k, v, attn_mask):
        t = k.shape[-2]
        l = past + block.shape[1]
        assert torch.equal(attn_mask.sum(-1), torch.arange(past + 1, l + 1, device=q.device))
        dots = q.double() @ k.double().transpose(-1, -2) / math.sqrt(q.shape[-1])
        scores = dots.masked_fill(~attn_mask, -torch.inf)
        out = scores.softmax(-1) @ v.double() if precise else sdpa(q, k, v, attn_mask=attn_mask)
        visible = dots.masked_fill(~attn_mask, 0)
        if t > l:
            assert not (attn_mask[:, 2 * l - t : l] & attn_mask[:, l:]).any()
            visible = visible[..., :l] + F.pad(visible[..., l:], (2 * l - t, 0))
        for key, val in [
            ("q", before[0]),
            ("q_rope", q),
            ("k_global", before[1][..., -block.shape[1] :, :]),
            ("k_rope", k[..., past:l, :]),
            ("v_global", v[..., past:l, :]),
            ("attention_logits", F.pad(visible, (0, ids.shape[1] - l))),
            ("attention_out", out),
        ]:
            records[i].setdefault(key, []).append(val)
        if t > l:
            records[i].setdefault("k_local", []).append(before[2][..., -block.shape[1] :, :])
            records[i].setdefault("v_local", []).append(v[..., -block.shape[1] :, :])
        return out

    logits = []
    with patch.object(N, "rope", rope), patch.object(F, "scaled_dot_product_attention", attention):
        for block in ids.split(chunk or ids.shape[1], 1):
            past = cache.length if cache else 0
            x = model.embed(block)
            parent = None
            for i, layer in enumerate(model.layers):
                before = []
                x, parent = layer(x, parent, cache)
                records[i].setdefault("hidden", []).append(x)
            if cache:
                cache.length += block.shape[1]
            logits.append(F.linear(model.norm(x), model.embed.weight))
    return {
        **{
            f"{i}/{k}": torch.cat(v, -2).double()
            for i, row in enumerate(records)
            for k, v in row.items()
        },
        "logits": torch.cat(logits, 1).double(),
    }


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    start = time.time()
    info = {
        "start": start,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "tf32": torch.backends.cuda.matmul.allow_tf32,
        "reduced_reduction": {
            s: getattr(torch.backends.cuda.matmul, "allow_" + s + "_reduced_precision_reduction")
            for s in ["fp16", "bf16"]
        },
        "traces": {},
        "generation": {},
        "unsupported": [],
    }
    path = root / "numeric.jsonl"
    with path.open("x") as out:
        for trained in [True, False]:
            for m in ["gqa", "cla", "res"]:
                source = model_for(m, trained)
                torch.manual_seed(6202)
                small = torch.randint(256, (2, 53), device="cuda")
                ref64 = trace(source.double(), small, 0, True)
                for dtype in [torch.float32, torch.bfloat16, torch.float16]:
                    model = model_for(m, trained).to(dtype)
                    key = f"{trained}/{m}/{dtype}"
                    full = trace(model, small, 0)
                    ch = trace(model, small, 7)
                    info["traces"][key] = {
                        k: dict(
                            full_vs_fp64=(v - ref64[k]).abs().max().item(),
                            chunk7_vs_full=(ch[k] - v).abs().max().item(),
                        )
                        for k, v in full.items()
                    }
                    info["generation"][key] = {
                        str(mode): generate(model, small, mode)
                        for mode in [None, "materialized", "compact"]
                    }
                    for backend, kind in [
                        ("flash", SDPBackend.FLASH_ATTENTION),
                        ("default", None),
                        ("math", SDPBackend.MATH),
                    ]:
                        with sdpa_kernel(kind) if kind else nullcontext():
                            for b, t in [(2, 137), (1, 53), (4, 65)]:
                                torch.manual_seed(6202)
                                seq = torch.randint(256, (b, t + 1), device="cuda")
                                ids, y = seq[:, :-1], seq[:, 1:]
                                try:
                                    ref = model(ids)
                                except RuntimeError as e:
                                    if not kind == SDPBackend.FLASH_ATTENTION:
                                        raise
                                    info["unsupported"].append([key, backend, b, t, str(e)])
                                    continue
                                for size in sorted(set([1, 7, 32, 33, 128, t])):
                                    if size > t:
                                        continue
                                    mat, cmp = [
                                        cached(model, ids, size, mode)
                                        for mode in ("materialized", "compact")
                                    ]
                                    row = dict(
                                        trained=trained,
                                        method=m,
                                        dtype=str(dtype),
                                        backend=backend,
                                        b=b,
                                        t=t,
                                        chunk=size,
                                        A1=dist(cmp, mat, y),
                                        A2=dist(mat, ref, y),
                                        A3=dist(cmp, ref, y),
                                    )
                                    print(json.dumps(row), file=out, flush=True)
                    info["elapsed"] = time.time() - start
                    save_json(root / "numeric_meta.json", info)
                    print(key, info["elapsed"], flush=True)


if __name__ == "__main__":
    main()
