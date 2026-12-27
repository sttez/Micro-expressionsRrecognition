"""仅使用合成输入，不读取数据集或模型权重。"""

import unittest
from collections import deque

import torch

from models.maf_bilstm import MAFBiLSTM


class TestMAFBiLSTM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        self.images = torch.rand(2, 5, 1, 32, 32)
        self.points = torch.rand(2, 5, 136)
        self.flows = torch.randn(2, 4, 2, 32, 32)
        self.inputs = self.images, self.points, self.flows

    def test_attention_and_gradients(self):
        model = MAFBiLSTM(roi=True)
        self.assertLess(sum(p.numel() for p in model.parameters()), 5_000_000)
        logits, attn = model(*self.inputs, return_attention=True)
        self.assertEqual(logits.shape, (2, 5))
        self.assertEqual(attn["modalities"].shape, (2, 5, 3))
        self.assertEqual(attn["spatial"].shape, (2, 5, 4, 4))
        self.assertTrue(((attn["spatial"] >= 0) & (attn["spatial"] <= 1)).all())
        torch.testing.assert_close(attn["temporal"].sum(1), torch.ones(2))
        torch.testing.assert_close(attn["modalities"].sum(2), torch.ones(2, 5))
        logits.square().mean().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    @torch.no_grad()
    def test_ablation(self):
        model = MAFBiLSTM(num_classes=3, motion=False, temporal_attention=False,
                          spatial_attention=False, gated_fusion=False,
                          modalities=("flow", "image")).eval()
        logits, attn = model(*self.inputs, return_attention=True)
        self.assertEqual(logits.shape, (2, 3))
        torch.testing.assert_close(logits, model(self.images, None, self.flows))
        torch.testing.assert_close(attn["temporal"], torch.full((2, 5), 0.2))
        torch.testing.assert_close(attn["spatial"], torch.ones(2, 5, 4, 4))
        expected = torch.tensor([0.5, 0.0, 0.5]).expand(2, 5, 3)
        torch.testing.assert_close(attn["modalities"], expected)

    @torch.no_grad()
    def test_sliding_cache_matches_full_window(self):
        for modalities in (MAFBiLSTM.MODALITIES, ("flow",), ("image",), ("landmark",)):
            with self.subTest(modalities=modalities):
                model = MAFBiLSTM(sequence_length=4, modalities=modalities, roi=True).eval()
                cache = deque(maxlen=4)
                for t in range(5):
                    flow = self.flows[:, t - 1] if t else None
                    cache.append(model.encode_frame(self.images[:, t], self.points[:, t], flow))
                    start = t + 1 - len(cache)
                    inputs = [x[:, start:t + 1] for x in self.inputs[:2]]
                    inputs.append(self.flows[:, start:t])
                    expected = model(*inputs, return_attention=True)
                    actual = model.forward_cached(cache, return_attention=True)
                    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

    def test_invalid_inputs(self):
        for modalities in ((), ("invalid",)):
            with self.assertRaises(ValueError):
                MAFBiLSTM(modalities=modalities)
        with self.assertRaisesRegex(ValueError, "flows"):
            MAFBiLSTM()(self.images, self.points, self.flows[:, :-1])


if __name__ == "__main__":
    unittest.main()
