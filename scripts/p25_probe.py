from scripts.p25_native import *


@torch.inference_mode()
def probe():
    m = model_for("res")
    x = torch.randint(256, (1, 513), device="cuda")
    old = N.NativeCache(m.config.layers, "compact")
    m(x[:, :512], old)
    decoder = Fast(m, old, 8, 1, probe=True)
    decoder.step(x[:, -1:])
    torch.cuda.synchronize()
    for _ in range(3):
        with torch.cuda.nvtx.range("kv_decode"):
            decoder.step(x[:, -1:])
    torch.cuda.synchronize()


if __name__ == "__main__":
    probe()
