import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from transformers.cache_utils import DynamicCache

from src.baselines.frozen import PrefixCodec, fit_bases, pack_quant, unpack_quant
from src.cache.storage import storage_bytes
from src.evaluation.metrics import logit_metrics
from src.models.frozen import PrefixReplayCache, cache_pairs


class CacheTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(6202)

    def test_storage_aliases_and_packed_payload(self):
        x = torch.randn(2, 2, 37, 64)
        self.assertEqual(storage_bytes({"all": x, "alias": x[..., :1]}),
                         {"all": x.nbytes, "alias": 0})
        for bits in (2, 3, 4, 5, 6, 7, 8):
            q = pack_quant(x, bits=bits, group=32)
            self.assertEqual(q.data.nbytes, x.numel() * bits // 8)
            actual = unpack_quant(q, x.dtype)
            groups = x.reshape(2, 2, 37, 2, 32)
            index = ((groups - q.zero.float()) / q.scale.float()).round().clamp(0, (1 << bits) - 1)
            expected = (q.zero.float() + index * q.scale.float()).reshape_as(x)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            error = (actual - x).abs().reshape_as(groups)
            self.assertTrue(torch.all(error <= q.scale * 0.501 + 0.001))

    def test_kivi_reference_axes_and_recent_storage(self):
        pair = tuple(torch.randn(1, 2, 179, 64) for _ in range(2))
        codec = PrefixCodec([pair], "kivi_ref", group=32)
        result = codec.decode(0)
        self.assertEqual(result[0].shape, pair[0].shape)
        self.assertEqual(result[1].shape, pair[1].shape)
        torch.testing.assert_close(result[0][..., 32:, :], pair[0][..., 32:, :])
        torch.testing.assert_close(result[1][..., 51:, :], pair[1][..., 51:, :])
        self.assertLess(sum(codec.bytes().values()), sum(x.nbytes for x in pair))
        self.assertEqual(codec.payload[0][0].scale.shape, (1, 2, 64, 1, 1))
        self.assertEqual(codec.payload[0][1].scale.shape, (1, 2, 51, 2, 1))

    def test_projection_limit_and_adjacent_parent(self):
        pairs = [tuple(torch.randn(1, 2, 23, 16) for _ in range(2)) for _ in range(4)]
        for kind in ("independent", "adjacent", "random", "xkv_prefix"):
            basis = None if kind == "xkv_prefix" else fit_bases([pairs], 16, kind, 6202)
            codec = PrefixCodec(pairs, kind, 23 if kind == "xkv_prefix" else 16, basis)
            parent = None
            for idx in range(len(pairs)):
                parent = codec.decode(idx, parent)
                torch.testing.assert_close(parent, pairs[idx], atol=2e-5, rtol=1e-5)

        basis = fit_bases([pairs], 4, "adjacent", 6202)
        codec = PrefixCodec(pairs, "adjacent", 4, basis)
        previous = pairs[0]
        for layer in range(1, len(pairs)):
            delta = tuple((x - p) @ b for x, p, b in zip(pairs[layer], previous, basis[layer]))
            torch.testing.assert_close(codec.payload[layer], delta)
            previous = tuple(p + d @ b.transpose(-1, -2) for p, d, b in zip(previous, delta, basis[layer]))
            torch.testing.assert_close(codec.decode(layer, codec.decode(layer - 1))
                                       if layer == 1 else codec.decode(layer, actual), previous)
            actual = previous


class QwenTests(unittest.TestCase):
    @torch.inference_mode()
    def test_full_forward_cache_padding_rope_and_windows(self):
        comparisons = {}
        for use_sliding in (False, True):
            for dtype, max_abs, relative in [(torch.float32, 2e-5, 2e-5), (torch.bfloat16, 0.02, 0.012)]:
                config = Qwen2Config(vocab_size=128, hidden_size=48, num_hidden_layers=3, intermediate_size=96,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                                     use_sliding_window=use_sliding, sliding_window=5 if use_sliding else None,
                                     max_window_layers=1)
                config._attn_implementation = "eager"
                model = Qwen2ForCausalLM(config).eval().to(dtype=dtype)
                if use_sliding:
                    self.assertIn("sliding_attention", config.layer_types)
                ids = torch.randint(0, 128, (2, 23))
                mask = torch.ones_like(ids)
                mask[0, :4] = 0
                positions = (mask.cumsum(1) - 1).clamp_min(0) + 3
                ref = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
                for chunk in (1, 4, 6, 17):
                    cache, outputs = DynamicCache(), []
                    for start in range(0, ids.shape[-1], chunk):
                        end = min(start + chunk, ids.shape[-1])
                        output = model(ids[:, start:end], position_ids=positions[:, start:end],
                                       attention_mask=mask[:, :end], past_key_values=cache, use_cache=True)
                        outputs.append(output.logits)
                    metrics = logit_metrics(torch.cat(outputs, dim=1)[mask.bool()], ref[mask.bool()])
                    self.assertLessEqual(metrics["max_abs"], max_abs)
                    self.assertLessEqual(metrics["relative_l2"], relative)
                    comparisons[f"sliding={use_sliding},dtype={dtype},chunk={chunk}"] = metrics
        self.assertEqual(len(comparisons), 16)

    @torch.inference_mode()
    def test_full_prefix_replay_equivalence(self):
        config = Qwen2Config(vocab_size=127, hidden_size=48, intermediate_size=96, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2)
        config._attn_implementation = "sdpa"
        model = Qwen2ForCausalLM(config).eval()
        ids = torch.randint(0, 127, (2, 36))
        batch = model(ids[:, :21], use_cache=True)
        codec = PrefixCodec(cache_pairs(batch.past_key_values), "full")
        replay = PrefixReplayCache(codec)
        for chunk in [ids[:, 21:27], ids[:, 27:]]:
            full = model(chunk, past_key_values=batch.past_key_values, use_cache=True)
            candidate = model(chunk, past_key_values=replay, use_cache=True)
            torch.testing.assert_close(candidate.logits, full.logits, atol=2e-5, rtol=2e-5)
        self.assertIsNone(replay.parent)
        self.assertEqual(replay.get_seq_length(), 36)


    @torch.inference_mode()
    def test_greedy_continuation(self):
        config = Qwen2Config(vocab_size=127, hidden_size=48, intermediate_size=96, num_hidden_layers=3,
                             num_attention_heads=4, num_key_value_heads=2)
        config._attn_implementation = "sdpa"
        torch.manual_seed(6202)
        model = Qwen2ForCausalLM(config).eval()
        start = torch.randint(0, config.vocab_size, (2, 23))
        pre = model(start, use_cache=True)
        cache = PrefixReplayCache(PrefixCodec(cache_pairs(pre.past_key_values), "full"))
        actual = pre.logits[:, -1:].argmax(-1)
        reference = start
        for _ in range(8):
            expected = model(reference, use_cache=False).logits[:, -1:].argmax(-1)
            self.assertTrue(torch.equal(actual, expected))
            reference = torch.cat((reference, expected), dim=1)
            actual = model(actual, past_key_values=cache, use_cache=True).logits[:, -1:].argmax(-1)


if __name__ == "__main__":
    unittest.main()
