import importlib.util
import unittest


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Requires optional PyTorch")
class CompareTests(unittest.TestCase):
    def test_low_precision_uses_relative_l2(self):
        import torch

        from efficientfuse.measurement.correctness import compare

        expected = torch.randn(256, 256).bfloat16()
        rounded = (expected.float() * (1 + 0.004 * torch.randn(256, 256))).bfloat16()
        observed = compare(rounded, expected, rtol=2e-2, atol=2e-2)  # rounding noise passes
        self.assertEqual(observed["criterion"], "relative_l2")
        self.assertLess(observed["relative_l2_error"], 2e-2)
        with self.assertRaisesRegex(AssertionError, "Relative L2"):
            compare(torch.randn(256, 256).bfloat16(), expected, rtol=2e-2, atol=2e-2)

    def test_float32_stays_elementwise(self):
        import torch

        from efficientfuse.measurement.correctness import compare

        expected = torch.randn(64)
        self.assertEqual(
            compare(expected.clone(), expected, rtol=1e-5, atol=1e-6)["criterion"], "elementwise"
        )
        with self.assertRaises(AssertionError):
            compare(expected + 1e-3, expected, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
