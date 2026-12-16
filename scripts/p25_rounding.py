from scripts.p25_numeric import *


@torch.inference_mode()
def run():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    rows = []
    for dtype, flag in [
        (torch.bfloat16, "allow_bf16_reduced_precision_reduction"),
        (torch.float16, "allow_fp16_reduced_precision_reduction"),
    ]:
        for reduced in [True, False]:
            setattr(torch.backends.cuda.matmul, flag, reduced)
            for method in ["res", "gqa", "cla"]:
                m = model_for(method).to(dtype)
                torch.manual_seed(6202)
                x = torch.randint(256, (2, 138), device="cuda")
                ids = x[:, :-1]
                full = m(ids)
                layer = m.layers[0]
                h = layer.norm(m.embed(ids))

                def compare(op, x):
                    z = op(x)
                    return (z - torch.cat([op(u) for u in x.split(7, 1)], 1)).abs().max().item()

                metrics = {
                    "input_norm": compare(layer.norm, m.embed(ids)),
                    "q": compare(layer.query, h),
                    "ffn_gate": compare(layer.gate, h),
                    "output": compare(layer.output, h),
                }
                if method == "res":
                    l = m.layers[1]
                    z = l.heads(l.delta_kv(h).chunk(2, -1)[0], 2)
                    p = l.heads(l.key(h), 2)
                    delta = z @ l.up[0]
                    metrics["add_vs_fp32"] = (
                        ((p + delta).float() - (p.float() + delta.float())).abs().max().item()
                    )
                    metrics["delta_matmul"] = (
                        (delta - torch.cat([a @ l.up[0] for a in z.split(7, 2)], 2))
                        .abs()
                        .max()
                        .item()
                    )
                for size in [1, 7, 32]:
                    mat = cached(m, ids, size, "materialized")
                    compact = cached(m, ids, size, "compact")
                    rows.append(
                        dict(
                            dtype=str(dtype),
                            method=method,
                            reduced=reduced,
                            chunk=size,
                            ops=metrics,
                            A1=dist(compact, mat, x[:, 1:]),
                            A2=dist(mat, full, x[:, 1:]),
                        )
                    )
    save_json(root / "rounding.json", rows)


if __name__ == "__main__":
    run()
