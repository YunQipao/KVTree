"""Incremental decoder after identical V0 prefill. V2 is a tiled PyTorch reference."""

import json, sys, subprocess
from contextlib import contextmanager, nullcontext
from scripts.p25_numeric import *


def mem():
    return {
        k: getattr(torch.cuda, k)()
        for k in [
            "memory_allocated",
            "memory_reserved",
            "max_memory_allocated",
            "max_memory_reserved",
        ]
    }


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def gpu():
    return subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], text=True
    ).strip()


class Fast:
    def __init__(self, m, old, extra, version, tile=256, probe=False):
        self.m = m
        self.c = c = m.config
        self.compact = old.mode == "compact" and c.method == "res"
        self.t = old.length
        self.version = version
        self.tile = tile
        self.probe = probe
        self.events = []
        self.pos = torch.arange(self.t + extra, device=m.embed.weight.device)
        self.hist = []
        self.ring = []
        for j, pair in enumerate(old.global_kv):
            x, y = pair
            t = self.t
            if x is None:
                self.hist.append(None)
            else:
                buf = [a.new_empty(*a.shape[:2], t + extra, a.size(-1)) for a in pair]
                buf[0][:, :, :t] = x if self.compact else N.rope(x, self.pos[:t], c.rope_theta)
                buf[1][:, :, :t] = y
                self.hist.append(buf)
            a, b = old.local_kv[j]
            if a is None:
                self.ring.append(None)
            else:
                n = a.shape[2]
                start = t - n
                ring = [a.new_empty(*a.shape[:2], c.window, a.size(-1)) for _ in range(2)]
                idx = self.pos[start:t] % c.window
                ring[0][:, :, idx] = N.rope(a, self.pos[start:t], c.rope_theta)
                ring[1][:, :, idx] = b
                self.ring.append(ring)

    def bytes(self):
        return N.storage_bytes(dict(history=self.hist, window=self.ring, position=self.pos))

    @contextmanager
    def timed(self, label):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.cuda.nvtx.range(label):
            a.record()
            yield
            b.record()
        self.events.append((label, a, b))

    def mark(self, label):
        return self.timed(label) if self.probe else nullcontext()

    def part(self, j, a, b):
        x, y = [z[:, :, a:b] for z in self.hist[0 if self.compact else j]]
        if self.compact:
            with self.mark("reconstruct"):
                for i in range(1, j + 1):
                    x, y = self.m.layers[i].reconstruct(
                        [z[:, :, a:b] for z in self.hist[i]], (x, y)
                    )
            with self.mark("rope"):
                x = N.rope(x, self.pos[a:b], self.c.rope_theta)
        return x, y

    def blocks(self, q, j, n, ring):
        # Reconstruct a tile at a time, combine block log-normalizers exactly.
        h = self.c.kv_heads
        q = q.unflatten(1, (h, -1)).squeeze(-2).float()
        z = acc = None
        for a in range(0, n + (1 if ring else 0), self.tile):
            if a >= n:
                break
            k, v = self.part(j, a, min(a + self.tile, n))
            with self.mark("attention"):
                z, acc = merge(q, k, v, z, acc)
        if ring:
            with self.mark("attention"):
                z, acc = merge(q, *ring, z, acc)
        return acc.flatten(1, 2).unsqueeze(2).to(self.m.embed.weight.dtype)

    def step(self, ids):
        x = self.m.embed(ids)
        c = self.c
        t = self.t
        pos = self.pos[t : t + 1]
        parent = None
        for j, l in enumerate(self.m.layers):
            h = l.norm(x)
            q = l.heads(l.query(h), c.heads)
            with self.mark("rope"):
                q = N.rope(q, pos, c.rope_theta)
            new = tuple(l.heads(p(h), c.kv_heads) for p in [l.key, l.value])
            write = new
            idx = j
            if c.method == "res" and j:
                code = [l.heads(v, c.kv_heads) for v in l.delta_kv(h).chunk(2, -1)]
                if self.compact:
                    write = code
                else:
                    with self.mark("reconstruct"):
                        write = l.reconstruct(code, parent)
            if c.method == "cla" and j % 2:
                idx = j - 1
                write = parent
            parent = write
            if self.hist[j] is not None:
                k, v = write
                if not self.compact:
                    with self.mark("rope"):
                        k = N.rope(k, pos, c.rope_theta)
                with self.mark("append"):
                    self.hist[j][0][:, :, t : t + 1] = k
                    self.hist[j][1][:, :, t : t + 1] = v
            ring = self.ring[j]
            n = t + 1
            if ring:
                w = t % c.window
                with self.mark("rope"):
                    k = N.rope(new[0], pos, c.rope_theta)
                with self.mark("append"):
                    ring[0][:, :, w : w + 1] = k
                    ring[1][:, :, w : w + 1] = new[1]
                ring = [a[:, :, : min(n, c.window)] for a in ring]
                n = max(0, n - c.window)
            if self.version == 2:
                out = self.blocks(q, idx, n, ring)
            else:
                if self.compact:
                    path = tuple(a[:, :, : t + 1] for a in self.hist[j])
                    if j:
                        with self.mark("reconstruct"):
                            path = l.reconstruct(path, history)
                    history = path
                    with self.mark("rope"):
                        k = N.rope(path[0][:, :, :n], self.pos[:n], c.rope_theta)
                    v = path[1][:, :, :n]
                else:
                    k, v = self.part(idx, 0, n)
                if ring:
                    with self.mark("join"):
                        k, v = (torch.cat((a, b), 2) for a, b in zip((k, v), ring))
                with self.mark("attention"):
                    out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            x = x + l.output(out.transpose(1, 2).flatten(-2))
            h = l.ff_norm(x)
            x = x + l.down(F.silu(l.gate(h)) * l.expand(h))
        self.t += 1
        return F.linear(self.m.norm(x), self.m.embed.weight)


def merge(q, k, v, z, acc):
    s = q @ k.float().mT / math.sqrt(q.size(-1))
    b = s.logsumexp(-1, keepdim=True)
    value = s.softmax(-1) @ v.float()
    if z is None:
        return b, value
    total = torch.logaddexp(z, b)
    return total, (z - total).exp() * acc + (b - total).exp() * value


@torch.inference_mode()
def check():
    torch.manual_seed(6202)
    rows = []
    for method in ["gqa", "cla", "res"]:
        for dtype in [torch.float32, torch.bfloat16, torch.float16]:
            m = model_for(method).to(dtype)
            for t in (29, 257, 512):
                seq = torch.randint(256, (2, t + 7), device="cuda")
                x = seq[:, :-1]
                for mode in ["materialized", "compact"]:
                    old = N.NativeCache(m.config.layers, mode)
                    m(x[:, :t], old)
                    fast = [Fast(m, old, 6, v) for v in (1, 2)]
                    stock = []
                    other = [[], []]
                    for col in x[:, t:].split(1, 1):
                        stock.append(m(col, old))
                        for i, a in enumerate(fast):
                            with (
                                sdpa_kernel(SDPBackend.FLASH_ATTENTION)
                                if i == 0 and dtype != torch.float32
                                else nullcontext()
                            ):
                                other[i].append(a.step(col))
                    for i, z in enumerate(other):
                        row = dict(
                            method=method,
                            t=t,
                            dtype=str(dtype),
                            mode=mode,
                            version=i + 1,
                            **dist(torch.cat(z, 1), torch.cat(stock, 1), seq[:, t + 1:]),
                        )
                        rows.append(row)
    save_json(root / "fast_check.json", rows)
    assert all(
        a["max_abs"] <= 5e-5 and a["relative"] <= 1e-5
        for a in rows
        if a["dtype"] == "torch.float32"
    )


def perf(m, x, mode, version, n, probe=False):
    torch.cuda.reset_peak_memory_stats()
    st = sync()
    old = N.NativeCache(m.config.layers, mode)
    y = m(x, old)[:, -1:].argmax(-1)
    ttft = sync() - st
    if version:
        cache = Fast(m, old, n, version, probe=probe)
        del old
    else:
        cache = old
    a = sync()
    for i in range(n - 1):
        y = (cache.step(y) if version else m(y, cache)).argmax(-1)
    b = sync()
    r = dict(
        ttft=ttft,
        convert=a - st - ttft,
        tpot=(b - a) / (n - 1),
        e2e=b - st,
        tps=x.size(0) * n / (b - st),
        cache=cache.bytes() if version else cache.bytes(m.config.method),
        **mem(),
    )
    if probe:
        spans = {}
        for name, s, e in cache.events:
            spans[name] = spans.get(name, 0) + s.elapsed_time(e) / (n - 1)
        r["ms_per_step"] = spans
    return r


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    check()
    with (root / "native.jsonl").open("x") as f:
        for method in ("res", "gqa", "cla"):
            m = model_for(method)
            for t, b in [(512, 1), (2048, 2)]:
                x = torch.randint(256, (b, t), device="cuda")
                for mode in ["materialized", "compact"] if method != "gqa" else ["materialized"]:
                    for v in [0, 1, 2]:
                        cfg = dict(
                            method=method, mode=mode, version=v, t=t, b=b, n=32, processes=gpu()
                        )
                        perf(m, x, mode, v, 8)
                        for i in range(4):
                            print(
                                json.dumps(dict(**cfg, rep=i, **perf(m, x, mode, v, 32))),
                                file=f,
                                flush=True,
                            )
                        if v:
                            print(
                                json.dumps(
                                    dict(**cfg, rep="profile", **perf(m, x, mode, v, 8, True))
                                ),
                                file=f,
                                flush=True,
                            )
                        if method == "res" and t == 512:
                            old = N.NativeCache(m.config.layers, mode)
                            m(x, old)
                            c = Fast(m, old, 5, v) if v else old
                            with torch.profiler.profile(
                                activities=[
                                    torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA,
                                ],
                                profile_memory=True,
                            ) as prof:
                                for _ in range(4):
                                    c.step(x[:, :1]) if v else m(x[:, :1], c)
                                torch.cuda.synchronize()
                            events = [
                                dict(
                                    name=e.key,
                                    count=e.count,
                                    self_us=e.self_device_time_total,
                                    host_us=e.self_cpu_time_total,
                                    bytes=e.self_device_memory_usage,
                                )
                                for e in prof.key_averages()
                            ]
                            save_json(root / f"profile_{mode}{v}.json", events)
                            del c, old
                        print(cfg, flush=True)


if __name__ == "__main__":
    run()
