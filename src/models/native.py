from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from src.cache.storage import append, storage_bytes


@dataclass(frozen=True)
class NativeConfig:
    method: str = "res"
    vocab: int = 256
    width: int = 128
    layers: int = 6
    heads: int = 4
    kv_heads: int = 2
    delta: int = 8
    window: int = 32
    ff: int = 448
    rope_theta: float = 1e6


class NativeCache:
    def __init__(self, layers, mode: Literal["materialized", "compact"]):
        if mode not in {"materialized", "compact"}:
            raise ValueError(f"Unknown cache mode {mode}")
        self.mode = mode
        self.length = 0
        self.global_kv = [(None, None) for _ in range(layers)]
        self.local_kv = [(None, None) for _ in range(layers)]

    def bytes(self, method):
        if self.mode == "compact" and method == "res":
            return storage_bytes({"base": self.global_kv[0], "delta": self.global_kv[1:],
                                  "local": self.local_kv})
        return storage_bytes({"global": self.global_kv, "local": self.local_kv})


def rope(x, pos, theta):
    half = x.shape[-1] // 2
    frequency = theta ** (-torch.arange(half, device=x.device, dtype=torch.float32) / half)
    angles = pos.to(torch.float32)[..., None] * frequency
    left, right = x.chunk(2, dim=-1)
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    return torch.cat((left * cos - right * sin, left * sin + right * cos), dim=-1)


class NativeLayer(nn.Module):
    def __init__(self, config, layer):
        super().__init__()
        self.cfg, self.layer = config, layer
        self.dim = config.width // config.heads
        self.norm = nn.RMSNorm(config.width, eps=1e-5)
        self.ff_norm = nn.RMSNorm(config.width, eps=1e-5)
        self.query = nn.Linear(config.width, config.width, bias=False)
        if config.method != "cla" or layer % 2 == 0 or config.window:
            self.key = nn.Linear(config.width, config.kv_heads * self.dim, bias=False)
            self.value = nn.Linear(config.width, config.kv_heads * self.dim, bias=False)
        if config.method == "res" and layer:
            self.delta_kv = nn.Linear(config.width, 2 * config.kv_heads * config.delta, bias=False)
            self.up = nn.Parameter(torch.empty(2, config.kv_heads, config.delta, self.dim))
            nn.init.normal_(self.up, std=config.delta ** -0.5)
        self.output = nn.Linear(config.width, config.width, bias=False)
        self.gate = nn.Linear(config.width, config.ff, bias=False)
        self.expand = nn.Linear(config.width, config.ff, bias=False)
        self.down = nn.Linear(config.ff, config.width, bias=False)

    @staticmethod
    def heads(x, count):
        return x.unflatten(-1, (count, -1)).transpose(1, 2)

    def reconstruct(self, code, parent):
        return tuple(base + update @ up for base, update, up in zip(parent, code, self.up))

    def forward(self, x, parent, cache):
        c, layer = self.cfg, self.layer
        length = x.shape[1]
        past = cache.length if cache is not None else 0
        pos = torch.arange(past, past + length, device=x.device)
        all_pos = torch.arange(past + length, device=x.device)
        new = self.norm(x)
        q = rope(self.heads(self.query(new), c.heads), pos, c.rope_theta)
        path = (self.heads(self.key(new), c.kv_heads), self.heads(self.value(new), c.kv_heads)) if hasattr(self, "key") else None
        local = path
        if c.method == "res" and layer:
            code = tuple(self.heads(v, c.kv_heads) for v in self.delta_kv(new).chunk(2, dim=-1))
            if cache is not None and cache.mode == "compact":
                stored = tuple(append(old, update) for old, update in zip(cache.global_kv[layer], code))
                cache.global_kv[layer] = stored
                path = self.reconstruct(stored, parent)
            else:
                path = self.reconstruct(code, tuple(t[..., -length:, :] for t in parent))
                if cache is not None:
                    path = tuple(append(old, v) for old, v in zip(cache.global_kv[layer], path))
                    cache.global_kv[layer] = path
        elif c.method == "cla" and layer % 2:
            path = parent
            if cache is not None and cache.mode == "materialized":
                cache.global_kv[layer] = tuple(t.clone() for t in path)
        elif cache is not None:
            path = tuple(append(old, v) for old, v in zip(cache.global_kv[layer], path))
            cache.global_kv[layer] = path

        distance = pos[:, None] - all_pos
        allow = distance >= 0
        k, v = path
        # At the root, the local and global versions are identical.
        if c.method != "gqa" and c.window and (layer if c.method == "res" else layer % 2):
            if cache is not None:
                local = tuple(append(old, curr) for old, curr in zip(cache.local_kv[layer], local))
                keep = c.window - 1
                cache.local_kv[layer] = tuple(t[..., -keep:, :].clone() for t in local) if keep else (None, None)
            local_pos = all_pos[-local[0].shape[-2]:]
            local_dist = pos[:, None] - local_pos
            k = torch.cat((rope(k, all_pos, c.rope_theta), rope(local[0], local_pos, c.rope_theta)), dim=-2)
            v = torch.cat((v, local[1]), dim=-2)
            allow = torch.cat((distance >= c.window, (local_dist >= 0) & (local_dist < c.window)), dim=-1)
        else:
            k = rope(k, all_pos, c.rope_theta)
        repeat = c.heads // c.kv_heads
        attention = F.scaled_dot_product_attention(q, k.repeat_interleave(repeat, dim=1),
                                                    v.repeat_interleave(repeat, dim=1), attn_mask=allow)
        x = x + self.output(attention.transpose(1, 2).flatten(-2))
        h = self.ff_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.expand(h)), path


class NativeLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.method not in {"gqa", "cla", "res"}:
            raise ValueError(f"Unknown architecture {config.method}")
        if config.width % (2 * config.heads) or config.heads % config.kv_heads:
            raise ValueError("Incompatible rotary or GQA head dimensions")
        if config.window < 0 or not 1 <= config.delta <= config.width // config.heads:
            raise ValueError("Invalid local window or delta dimension")
        self.config = config
        self.embed = nn.Embedding(config.vocab, config.width)
        self.layers = nn.ModuleList(NativeLayer(config, i) for i in range(config.layers))
        self.norm = nn.RMSNorm(config.width, eps=1e-5)
        nn.init.normal_(self.embed.weight, std=0.02)

    def forward(self, ids, cache=None):
        x, parent = self.embed(ids), None
        for layer in self.layers:
            x, parent = layer(x, parent, cache)
        if cache is not None:
            cache.length += ids.shape[1]
        return F.linear(self.norm(x), self.embed.weight)
