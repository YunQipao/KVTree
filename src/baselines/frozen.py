from dataclasses import dataclass

import torch

from src.cache.storage import storage_bytes


def projection(block, basis):
    return (block.float() @ basis.float()).to(block.dtype)


def expand(code, basis):
    return (code.float() @ basis.transpose(-1, -2).float()).to(code.dtype)


def fit_bases(calibration, rank, method, seed):
    """Fit independent or causal fixed-adjacent bases on calibration only."""
    first = calibration[0][0][0]
    if not 0 < rank <= first.shape[-1]:
        raise ValueError("Rank outside head dimension")
    generator = torch.Generator().manual_seed(seed)
    parents = [(None, None) for _ in calibration]
    result = []
    for layer in range(len(calibration[0])):
        values = []
        for kind in range(2):
            samples = [doc[layer][kind] for doc in calibration]
            if method == "adjacent" and layer == 0:
                continue
            if method == "adjacent":
                samples = [sample - parent[kind] if parent[kind] is not None else sample
                           for sample, parent in zip(samples, parents)]
            matrix = torch.cat([s.float().transpose(0, 1).flatten(1, 2) for s in samples], dim=1)
            if method == "random":
                base = torch.linalg.qr(torch.randn(matrix.shape[0], matrix.shape[-1], rank,
                                                   generator=generator).to(matrix.device)).Q
            else:
                _, base = torch.linalg.eigh(matrix.transpose(-1, -2) @ matrix)
                base = base[..., -rank:]
            values.append(base.to(first.dtype).contiguous())
            if method == "adjacent":
                for index, sample in enumerate(samples):
                    parent = parents[index][kind]
                    approx = expand(projection(sample, values[-1]), values[-1])
                    prev = list(parents[index])
                    prev[kind] = approx + parent if parent is not None else approx
                    parents[index] = tuple(prev)
        if method == "adjacent" and layer == 0:
            parents = [doc[0] for doc in calibration]
        result.append(tuple(values))
    return result


@dataclass
class Packed:
    data: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    width: int
    bits: int


def pack_quant(x, bits, group):
    if not 1 <= bits <= 8 or x.shape[-1] % group or (group * bits) % 8:
        raise ValueError("Packing requires complete, byte-aligned groups")
    g = x.float().unflatten(-1, (-1, group))
    zero = g.amin(dim=-1, keepdim=True).to(torch.float16)
    limit = (1 << bits) - 1
    scale = ((g.amax(dim=-1, keepdim=True) - zero.float()) / limit).clamp_min(2 ** -24).to(torch.float16)
    q = ((g - zero.float()) / scale.float()).round().clamp(0, limit).to(torch.int32)
    if bits == 8:
        payload = q.to(torch.uint8)
    else:
        shifts = torch.arange(bits, device=x.device)
        unpacked = ((q.unsqueeze(-1) >> shifts) & 1).flatten(-2).unflatten(-1, (-1, 8))
        payload = (unpacked * (1 << torch.arange(8, device=x.device))).sum(-1).to(torch.uint8)
    return Packed(payload, scale, zero, x.shape[-1], bits)


def unpack_quant(encoded, dtype):
    if encoded.bits == 8:
        q = encoded.data
    else:
        values = ((encoded.data.unsqueeze(-1).to(torch.int32) >>
                   torch.arange(8, device=encoded.data.device)) & 1).flatten(-2)
        q = (values.unflatten(-1, (-1, encoded.bits)) *
             (1 << torch.arange(encoded.bits, device=values.device))).sum(-1)
    return (q.float() * encoded.scale.float() + encoded.zero.float()).flatten(-2).to(dtype)


class PrefixCodec:
    """Compress an exact prefill prefix; decode appends an exact continuation."""
    def __init__(self, pairs, method, strength=0, basis=None, group=32):
        self.method, self.basis = method, basis
        self.dtype = pairs[0][0].dtype
        self.payload, self.right = [], []
        self.recent = []
        if method == "kivi_ref":
            length = pairs[0][0].shape[-2]
            k_packed = (max(0, length - 128) // group) * group
            v_packed = max(0, length - 128)
            for k, v in pairs:
                k_prefix, k_recent = k.split((k_packed, length - k_packed), dim=-2)
                v_prefix, v_recent = v.split((v_packed, length - v_packed), dim=-2)
                self.payload.append((pack_quant(k_prefix.transpose(-1, -2), 2, group) if k_packed else None,
                                     pack_quant(v_prefix, 2, group) if v_packed else None))
                self.recent.append((k_recent.contiguous().clone(), v_recent.contiguous().clone()))
        elif method == "xkv_prefix":
            # Joint temporal SVD across adjacent pairs, with per-layer right factors.
            for start in range(0, len(pairs), 2):
                members = pairs[start:start + 2]
                shared, per_layer = [], [[] for _ in members]
                for k in range(2):
                    flat = [m[k].transpose(1, 2).flatten(-2).float() for m in members]
                    joint = torch.cat(flat, dim=-1)
                    if strength > min(joint.shape[-2:]):
                        raise ValueError("xKV temporal rank exceeds matrix extent")
                    u, s, right = torch.linalg.svd(joint, full_matrices=False)
                    shared.append((u[..., :strength] * s[..., None, :strength]).to(self.dtype).contiguous())
                    for i, v in enumerate(right[..., :strength, :].split(flat[0].shape[-1], dim=-1)):
                        per_layer[i].append(v.to(self.dtype).contiguous().clone())
                self.payload.extend([tuple(shared)] * len(members))
                self.right.extend(tuple(v) for v in per_layer)
            self.heads = pairs[0][0].shape[1]
        else:
            parent = None
            for i, pair in enumerate(pairs):
                if method == "full" or (method == "adjacent" and i == 0):
                    encoded = tuple(x.contiguous() for x in pair)
                elif method == "quant":
                    encoded = tuple(pack_quant(x, strength, group) for x in pair)
                else:
                    source = tuple(x - p for x, p in zip(pair, parent)) if method == "adjacent" else pair
                    encoded = tuple(projection(x, b) for x, b in zip(source, basis[i]))
                self.payload.append(encoded)
                if method == "adjacent":
                    parent = self.decode(i, parent)
        self.length = pairs[0][0].shape[-2]

    def decode(self, layer, parent=None):
        payload = self.payload[layer]
        if self.method == "full" or (self.method == "adjacent" and layer == 0):
            return payload
        if self.method == "quant":
            return tuple(unpack_quant(x, self.dtype) for x in payload)
        if self.method == "kivi_ref":
            k, v = payload
            k_tail, v_tail = self.recent[layer]
            keys = torch.cat((unpack_quant(k, self.dtype).transpose(-1, -2), k_tail), dim=-2) if k is not None else k_tail
            values = torch.cat((unpack_quant(v, self.dtype), v_tail), dim=-2) if v is not None else v_tail
            return keys, values
        if self.method == "xkv_prefix":
            return tuple((u.float() @ v.float()).to(self.dtype).unflatten(-1, (self.heads, -1)).transpose(1, 2)
                         for u, v in zip(payload, self.right[layer]))
        values = tuple(expand(x, b) for x, b in zip(payload, self.basis[layer]))
        if self.method == "adjacent":
            if parent is None:
                raise ValueError("Adjacent residual requires a reconstructed parent")
            return tuple(x + p for x, p in zip(values, parent))
        return values

    def bytes(self, tail=()):
        if self.method in {"quant", "kivi_ref"}:
            fields = {"packed": "data", "scale": "scale", "zero": "zero"}
            objects = {name: [getattr(item, attribute) for pair in self.payload for item in pair if item is not None]
                       for name, attribute in fields.items()}
            if self.method == "kivi_ref":
                objects["recent_full"] = self.recent
        elif self.method == "xkv_prefix":
            objects = {"shared_temporal": self.payload, "right_factors": self.right}
        elif self.method == "adjacent":
            objects = {"base": self.payload[0], "deltas": self.payload[1:], "basis": self.basis}
        else:
            objects = {"prefix": self.payload, "basis": self.basis}
        return storage_bytes({**objects, "exact_tail": tail})
