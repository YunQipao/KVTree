"""Compatibility wrapper for upstream xKV_SR B1 reference only, NOT the efficiency kernels."""

import sys, types, os, json, time, traceback, math, gc
import torch, torch.nn.functional as F
from transformers import Qwen2ForCausalLM
from src.evaluation.data import splits, fixed_samples
from src.cache.storage import storage_bytes
from unittest.mock import patch


def unused(*a, **kw):
    raise RuntimeError("disabled optional backend")


def rms(x, w, eps):
    return (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)).to(
        x.dtype
    ) * w


path = os.path.abspath("third_party/checkouts/xKV")
sys.path.insert(0, path)
sys.modules["flashinfer.norm"] = types.SimpleNamespace(rmsnorm=rms)
sys.modules["minference"] = types.SimpleNamespace(
    vertical_slash_sparse_attention=unused, block_sparse_attention=unused, streaming_forward=unused
)
sys.modules["xKV_SR.kernels"] = types.SimpleNamespace(shadowkv=None)
mods = types.ModuleType("xKV_SR.models")
mods.__path__ = [path + "/xKV_SR/models"]
sys.modules["xKV_SR.models"] = mods
from xKV_SR.models.qwen import Qwen2
import xKV_SR.models.kv_cache_xkv as kv

original = Qwen2ForCausalLM.from_pretrained


def loader(*a, **kw):
    m = original(*a, **kw)
    m.model.layers[0].self_attn.rotary_emb = m.model.rotary_emb
    return m


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def run(size, mode, out):
    torch.manual_seed(6202)
    d = 64 if size == "0.5" else 128
    kv.math = types.SimpleNamespace(sqrt=lambda scale: math.sqrt(d if scale == 128 else scale))
    model = "assets/Qwen2.5-" + size + "B"
    with patch.object(Qwen2ForCausalLM, "from_pretrained", loader):
        m = Qwen2(
            model_name=model,
            max_length=4096,
            attn_mode=mode,
            end_layer_idx=23 if d == 64 else 27,
            group_size=4,
            rank_k=d,
            rank_v=2 * d,
            sparse_budget=1024,
        )
    samples = fixed_samples(
        splits("assets/wikitext2", 6202)["test"],
        lambda s: m.tokenizer.encode(s, add_special_tokens=False),
        2113,
        4,
    )
    # serialize value retrieval to avoid unguarded cross-stream consumption
    if mode != "full":
        m.kv_cache.copy_stream = torch.cuda.current_stream()
    for meta, x in samples:
        t = torch.tensor(x, device="cuda")[None]
        torch.cuda.reset_peak_memory_stats()
        start = sync()
        m.prefill(t[:, :2048])
        pre = sync() - start
        by = storage_bytes(vars(m.kv_cache))
        st = sync()
        logits = torch.cat([m.prefill_cont(u) for u in t[:, 2048:-1].split(1, 1)], 1)
        ts = sync() - st
        loss = F.cross_entropy(logits[0], t[0, 2049:]).item()
        assert math.isfinite(loss)
        r = dict(
            size=size,
            mode=mode,
            **meta,
            nll=loss,
            cache=by,
            prefill=pre,
            continuation=ts,
            peak=torch.cuda.max_memory_allocated(),
        )
        print(json.dumps(r), file=out, flush=True)
        print(size, mode, loss, flush=True)


if __name__ == "__main__":
    with open("results/phase2_5/sr_quality.jsonl", "x") as out:
        for size in ["0.5", "1.5"]:
            for mode in ["full", "xkv_sr", "xk_sr"]:
                try:
                    run(size, mode, out)
                except Exception:
                    traceback.print_exc()
                    print(
                        json.dumps(dict(size=size, mode=mode, error=traceback.format_exc())),
                        file=out,
                        flush=True,
                    )
                gc.collect()
                torch.cuda.empty_cache()
