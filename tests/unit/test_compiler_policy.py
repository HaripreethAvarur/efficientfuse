"""Inspect compiler options using synthetic graph nodes, with no PyTorch import."""

from types import SimpleNamespace
import unittest

from efficientfuse.compiler.inductor import CompilerConfig


class CompilerPolicyTest(unittest.TestCase):
    def test_fuse_epilogue_backend_choices(self):
        base = {"triton.cudagraphs": False}
        autotune = {**base, "max_autotune_gemm": True, "max_autotune_gemm_backends": "ATEN,TRITON"}
        cases = (
            ("GEMM + activation", ("mm", "relu"), autotune),
            ("Convolution + activation", ("conv2d", "relu"),
             {**autotune, "max_autotune_conv_backends": "ATEN,TRITON"}),
            ("Standalone GEMM", ("mm", "view"), base),
            ("Standalone convolution", ("conv2d",), base),
            ("Activation only", ("relu",), base),
        )
        available = autotune.keys() | {"max_autotune_conv_backends"}
        default = CompilerConfig()
        self.assertEqual(default.options(available), base)
        for relax_triton in (False, True):
            config = CompilerConfig(gemm_backend="fuse_epilogue", relax_triton=relax_triton)
            group_base = config.options(available)
            for name, kinds, expected in cases:
                with self.subTest(group=name, relax_triton=relax_triton):
                    nodes = [SimpleNamespace(op="call_function", target=kind) for kind in kinds]
                    module = SimpleNamespace(graph=SimpleNamespace(nodes=nodes))
                    actual = config.group_options(group_base, module)
                    self.assertEqual(actual, expected)
                    self.assertEqual(default.group_options(base, module), base)
                    if not relax_triton:
                        print(f"{name}: {actual}")
