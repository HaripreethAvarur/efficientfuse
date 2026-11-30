"""What capture still refuses, and the structural checks every graph must pass."""

import importlib.util
import unittest

from efficientfuse.graph.ir import InputBinding, NormalizedGraph, Operation, Stage, ValueRef
from efficientfuse.graph.validate import UnsupportedGraphError, validate_graph

HAS_TORCH = importlib.util.find_spec("torch") is not None


def chain():
    inputs = (InputBinding("input_0", "x"),)
    ops = (
        Operation("op_0", "relu", "aten.relu.default", (ValueRef("input_0"),)),
        Operation("op_1", "neg", "aten.neg.default", (ValueRef("op_0"),)),
    )
    return inputs, ops


class GraphStructureTests(unittest.TestCase):
    def test_valid_graph_and_default_stages(self):
        inputs, ops = chain()
        graph = NormalizedGraph(inputs, ops, ValueRef("op_1"))
        validate_graph(graph)
        self.assertEqual([s.op_ids for s in graph.stages], [("op_0",), ("op_1",)])

    def test_reject_forward_dependencies_and_bad_stages(self):
        inputs, ops = chain()
        bad = [
            NormalizedGraph(inputs, ops[::-1], ValueRef("op_1")),
            NormalizedGraph(inputs, ops, ValueRef("op_1"), (Stage("s0", "a", ("op_1", "op_0")),)),
            NormalizedGraph(inputs, ops, ValueRef("op_1"), (Stage("s0", "a", ("op_0",)),)),
            NormalizedGraph(inputs, ops, ValueRef("input_0")),
        ]
        for graph in bad:
            with self.subTest(graph=graph.stages), self.assertRaises(UnsupportedGraphError):
                validate_graph(graph)


@unittest.skipUnless(HAS_TORCH, "CPU graph tests require optional PyTorch")
class CaptureRejectionTests(unittest.TestCase):
    def capture(self, fn, inputs, stages=None):
        from efficientfuse.graph.capture import capture_graph

        return capture_graph(fn, inputs, stages=stages)

    def test_reject_data_dependent_control_flow(self):
        import torch

        def branch(x):
            if x.sum() > 0:
                return x + 1
            return x + 2

        with self.assertRaisesRegex(UnsupportedGraphError, "torch.export failed"):
            self.capture(branch, {"x": torch.randn(3)})

    def test_reject_buffer_updates(self):
        import torch

        model = torch.nn.BatchNorm1d(4).train()
        with self.assertRaisesRegex(UnsupportedGraphError, "eval"):
            self.capture(model, {"input": torch.randn(8, 4)})

    def test_reject_unmatched_stage_start(self):
        import torch

        block = torch.nn.Sequential(torch.nn.Linear(4, 4)).eval()
        with self.assertRaisesRegex(UnsupportedGraphError, "matched no operation"):
            self.capture(block, {"input": torch.randn(2, 4)}, stages=[("a", "0"), ("b", "9")])

    def test_inplace_operations_are_functionalized(self):
        import torch

        captured = self.capture(lambda x: torch.relu_(x * 2), {"x": torch.randn(3)})
        self.assertNotIn("relu_", [op.kind for op in captured.description.operations])


if __name__ == "__main__":
    unittest.main()
