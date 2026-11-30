import importlib.util
import json
import unittest

from efficientfuse.graph.capture import capture_graph
from efficientfuse.partition.build import build_partition
from efficientfuse.partition.enumerate import enumerate_partitions
from efficientfuse.workloads.inputs import make_inputs
from tests.helpers import capture_w1, w1_spec, workload_w1


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None, "CPU graph tests require optional PyTorch"
)
class PartitionBuildTests(unittest.TestCase):
    def test_residual_binding_and_changed_input_values(self):
        import torch

        captured = capture_w1(3, 4)
        plans = {plan.id: plan for plan in enumerate_partitions(captured.description)}
        built = build_partition(captured, plans["p01"])
        self.assertEqual(built.groups[0].bindings.input_ids, ("input_0", "input_1"))
        self.assertEqual(built.groups[1].bindings.input_ids, ("op_1", "input_2"))
        inputs = make_inputs(w1_spec(3, 4))
        first = built.run(inputs)
        changed = {**inputs, "residual": inputs["residual"] + 7}
        second = built.run(changed)
        torch.testing.assert_close(second, first + 7)
        torch.testing.assert_close(second, workload_w1(**changed))
        self.assertEqual(json.loads(json.dumps(built.descriptor())), built.descriptor())

    def test_external_values_reused_in_later_groups(self):
        import torch

        def reuse(x, bias):
            return torch.relu(x + bias) + bias

        inputs = {"x": torch.randn(2, 4), "bias": torch.randn(4)}
        captured = capture_graph(reuse, inputs)
        for plan in enumerate_partitions(captured.description):
            built = build_partition(captured, plan)
            torch.testing.assert_close(built.run(inputs), reuse(**inputs))

    def test_builder_preserves_positional_and_keyword_arguments(self):
        import torch
        import torch.nn.functional as functional

        def kwargs(x, bias):
            a = torch.add(input=x, other=bias, alpha=2.5)
            return functional.relu(a, inplace=False) + 0.75

        inputs = {"x": torch.randn(2, 4), "bias": torch.randn(4)}
        captured = capture_graph(kwargs, inputs)
        for plan in enumerate_partitions(captured.description):
            torch.testing.assert_close(
                build_partition(captured, plan).run(inputs), kwargs(**inputs)
            )

    def test_reject_foreign_partition(self):
        import torch

        captured = capture_w1()
        other = capture_graph(lambda x: x + 1, {"x": torch.randn(3)})
        with self.assertRaisesRegex(ValueError, "different graph"):
            build_partition(captured, enumerate_partitions(other.description)[0])

    def test_branches_export_every_value_later_groups_need(self):
        import torch

        def branches(x):
            a, b = torch.relu(x), torch.sigmoid(x)
            return a * b

        inputs = {"x": torch.randn(2, 4)}
        captured = capture_graph(branches, inputs)
        plans = {plan.id: plan for plan in enumerate_partitions(captured.description)}
        first = build_partition(captured, plans["p01"]).groups[0]
        self.assertEqual(first.bindings.output_ids, ("op_0", "op_1"))
        for plan in plans.values():
            torch.testing.assert_close(
                build_partition(captured, plan).run(inputs), branches(**inputs)
            )

    def test_run_rejects_missing_or_extra_input(self):
        captured = capture_w1()
        built = build_partition(captured, enumerate_partitions(captured.description)[0])
        inputs = make_inputs(w1_spec())
        with self.assertRaisesRegex(ValueError, "Expected inputs"):
            built.run({"x": inputs["x"]})
        with self.assertRaisesRegex(ValueError, "Expected inputs"):
            built.run({**inputs, "extra": inputs["x"]})

    def test_building_leaves_original_graph_intact(self):
        captured = capture_w1()
        before = str(captured.module.graph)
        for plan in enumerate_partitions(captured.description):
            build_partition(captured, plan)
        self.assertEqual(str(captured.module.graph), before)


if __name__ == "__main__":
    unittest.main()
