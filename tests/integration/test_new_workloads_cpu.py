"""CPU checks for the workload catalog: capture, every grouping, fan-out exports, compilation."""

import importlib.util
import os
import unittest

from efficientfuse.graph.capture import capture_graph
from efficientfuse.partition.build import build_partition
from efficientfuse.partition.enumerate import enumerate_partitions, select_partitions
from efficientfuse.workloads.inputs import make_inputs
from efficientfuse.workloads.registry import (
    get_workload,
    get_workload_spec,
    group_of,
    workload_names,
)


def captured(name, case="8x16"):
    inputs = make_inputs(get_workload_spec(name, case))
    workload = get_workload(name, case)
    return capture_graph(workload, inputs), workload, inputs


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Requires optional PyTorch")
class CatalogTests(unittest.TestCase):
    KINDS = {
        "w2": ["matmul", "add", "gelu"],
        "w3": ["add", "layer_norm", "gelu"],
        "w4": ["add", "mean", "sub"],
        "w5": ["add", "gelu", "softmax"],
        "w6": ["add", "layer_norm", "matmul", "add", "gelu"],
    }

    def test_baseline_operations(self):
        for name, kinds in self.KINDS.items():
            with self.subTest(workload=name):
                graph = captured(name)[0].description
                compute = [op.kind for op in graph.operations if op.kind != "getitem"]
                self.assertEqual(compute, kinds)
                self.assertEqual(len(graph.stages), len(kinds))

    def test_catalog_passes_the_cpu_check(self):
        """Baselines always; real-world models only with EFFICIENTFUSE_CHECK_ALL=1 (downloads)."""
        from efficientfuse.pipeline import check

        names = workload_names()
        if os.environ.get("EFFICIENTFUSE_CHECK_ALL") != "1":
            names = [n for n in names if group_of(n) == "baselines"]
        for name in names:
            with self.subTest(workload=name):
                self.assertGreaterEqual(check(name, log=lambda _: None), 1)

    def test_fan_out_group_exports_reused_value(self):
        graph = captured("w4")[0]
        partitions = enumerate_partitions(graph.description)
        (first_pair,) = select_partitions(partitions, ["first_pair"])
        first, second = build_partition(graph, first_pair).groups
        self.assertEqual(first.bindings.output_ids, ("op_0", "op_1"))
        self.assertEqual(second.bindings.input_ids, ("op_0", "op_1"))
        (separate,) = select_partitions(partitions, ["separate"])
        self.assertEqual(
            [g.bindings.output_ids for g in build_partition(graph, separate).groups],
            [("op_0",), ("op_1",), ("op_2",)],
        )

    def test_fuse_epilogue_uses_triton_only_for_gemm_plus_epilogue_groups(self):
        from efficientfuse.compiler.inductor import CompilerConfig
        from efficientfuse.naming import grouping_name

        graph = captured("w6")[0]
        names = [stage.name for stage in graph.description.stages]
        config = CompilerConfig(gemm_backend="fuse_epilogue")
        base = {"triton.cudagraphs": False}
        by_name = {grouping_name(p.cuts, names): p for p in enumerate_partitions(graph.description)}

        def backends(grouping):
            groups = build_partition(graph, by_name[grouping]).groups
            return [
                config.group_options(base, g.module).get("max_autotune_gemm_backends")
                for g in groups
            ]

        # A GEMM alone keeps cuBLAS; a GEMM fused with its epilogue needs a Triton GEMM.
        self.assertEqual(backends("[add+layer_norm][matmul][add#2+gelu]"), [None, None, None])
        self.assertEqual(backends("[add+layer_norm][matmul+add#2+gelu]"), [None, "TRITON"])

    def test_fuse_epilogue_uses_triton_conv_only_for_conv_plus_epilogue_groups(self):
        import torch
        import torch.nn.functional as F

        from efficientfuse.compiler.inductor import CompilerConfig

        config = CompilerConfig(gemm_backend="fuse_epilogue")
        base = {"triton.cudagraphs": False}
        alone = torch.fx.symbolic_trace(lambda x, w: F.conv2d(x, w))
        fused = torch.fx.symbolic_trace(lambda x, w: F.relu(F.conv2d(x, w)))
        # A convolution alone keeps cuDNN; fused with its epilogue it needs the Triton template.
        self.assertEqual(config.group_options(base, alone), base)
        options = config.group_options(base, fused)
        self.assertEqual(options["max_autotune_conv_backends"], "TRITON")
        self.assertEqual(options["max_autotune_gemm_backends"], "TRITON")

    def test_compiled_fan_out_partitions_on_cpu(self):
        import torch

        from efficientfuse.compiler.inductor import compile_partition

        graph, workload, inputs = captured("w4")
        expected = workload(**inputs)
        for partition in enumerate_partitions(graph.description):
            with self.subTest(partition=partition.id):
                compiled = compile_partition(
                    build_partition(graph, partition), inputs, allow_cpu=True
                )
                with torch.inference_mode():
                    output, _ = compiled.evaluate(tuple(inputs[k] for k in ("x", "bias")))
                torch.testing.assert_close(output, expected, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
