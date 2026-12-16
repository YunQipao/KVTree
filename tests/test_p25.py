import torch, unittest
from src.models.native import NativeConfig, NativeCache, NativeLM
from scripts.p25_native import Fast, merge


class Audit(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(6202)

    def test_lse(self):
        q = torch.randn(3, 2, 4, 8)
        k, v = torch.randn(2, 3, 2, 35, 8)
        a, b = merge(q, k[:, :, :3], v[:, :, :3], None, None)
        merged = merge(q, k[:, :, 3:], v[:, :, 3:], a, b)[1]
        torch.testing.assert_close(merged, (q @ k.mT / 8**0.5).softmax(-1) @ v)

    @torch.inference_mode()
    def test_native_boundary(self):
        for name in ("res", "cla", "gqa"):
            m = NativeLM(NativeConfig(method=name, layers=4, window=4))
            x = torch.randint(256, (2, 14))
            for mode in ["materialized", "compact"]:
                old = NativeCache(4, mode)
                m(x[:, :2], old)
                versions = [Fast(m, old, 12, v, tile=3) for v in (1, 2)]
                for tok in x[:, 2:].split(1, 1):
                    ref = m(tok, old)
                    for fast in versions:
                        torch.testing.assert_close(fast.step(tok), ref, atol=5e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
