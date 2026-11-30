import importlib.util
import json
import unittest

from efficientfuse.graph.ir import ConstantRef, ValueRef
from efficientfuse.workloads.inputs import make_inputs, validate_inputs
from tests.helpers import capture_w1, w1_spec, workload_w1

HAS_TORCH = importlib.util.find_spec("torch") is not None


def capture(fn, inputs, stages=None):
    from efficientfuse.graph.capture import capture_graph

    return capture_graph(fn, inputs, stages=stages)


@unittest.skipUnless(HAS_TORCH, "CPU graph tests require optional PyTorch")
class GraphCaptureTests(unittest.TestCase):
    def test_w1_capture_metadata_and_execution(self):
        import torch

        captured = capture_w1()
        graph = captured.description
        self.assertEqual([op.kind for op in graph.operations], ["add", "relu", "add"])
        self.assertEqual([stage.name for stage in graph.stages], ["add", "relu", "add#2"])
        self.assertEqual([item.name for item in graph.inputs], ["x", "bias", "residual"])
        self.assertEqual(graph.operations[-1].dependencies, ("op_1", "input_2"))
        self.assertEqual(graph.output, ValueRef("op_2"))
        self.assertEqual(json.loads(json.dumps(graph.to_dict())), graph.to_dict())
        inputs = make_inputs(w1_spec())
        torch.testing.assert_close(captured.module(**inputs), workload_w1(**inputs))
        self.assertEqual(graph.fingerprint, capture_w1().description.fingerprint)

    def test_scalar_constants_affect_identity(self):
        import torch

        inputs = {"x": torch.randn(2, 3), "bias": torch.randn(3)}
        a = capture(lambda x, bias: torch.add(x, bias, alpha=2.0).relu(), inputs)
        b = capture(lambda x, bias: torch.add(x, bias, alpha=3.0).relu(), inputs)
        self.assertNotEqual(a.description.fingerprint, b.description.fingerprint)

    def test_weights_become_constants_and_branches_are_allowed(self):
        import torch

        class SwiGLU(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate, self.up, self.down = (torch.nn.Linear(4, 4) for _ in range(3))

            def forward(self, x):
                return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))

        model = SwiGLU().eval()
        inputs = {"x": torch.randn(2, 4)}
        captured = capture(model, inputs, stages=1)
        graph = captured.description
        self.assertEqual(len(graph.constants), 6)
        self.assertTrue(any(isinstance(a, ConstantRef) for op in graph.operations for a in op.args))
        self.assertEqual([s.name for s in graph.stages], ["gate", "silu", "up", "mul", "down"])
        torch.testing.assert_close(captured.module(**inputs), model(**inputs))

    def test_explicit_stages_start_at_modules_and_absorb_what_follows(self):
        import torch

        block = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU(), torch.nn.Linear(4, 4))
        inputs = {"input": torch.randn(2, 4)}
        captured = capture(block.eval(), inputs, stages=[("first", "0"), ("second", "2")])
        names = [stage.name for stage in captured.description.stages]
        self.assertEqual(names, ["first", "second"])
        self.assertEqual(len(captured.description.stages[0].op_ids), 2)  # linear + relu

    def test_seeded_inputs_do_not_change_global_rng(self):
        import torch

        state = torch.random.get_rng_state().clone()
        a, b, c = make_inputs(w1_spec()), make_inputs(w1_spec()), make_inputs(w1_spec(seed=1))
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        for key in a:
            self.assertTrue(torch.equal(a[key], b[key]))
            self.assertFalse(torch.equal(a[key], c[key]))
            self.assertTrue(a[key].is_contiguous())

    def test_input_contract_validation(self):
        import torch

        spec = w1_spec(3, 4)
        original = make_inputs(spec)
        bad_inputs = [
            {"x": original["x"]},
            {**original, "x": torch.zeros(4, 3)},
            {**original, "x": original["x"].double()},
            {**original, "x": torch.zeros(4, 3).t()},
            {**original, "x": original["x"].clone().requires_grad_(True)},
            {**original, "x": torch.full((3, 4), float("nan"))},
        ]
        for inputs in bad_inputs:
            with self.subTest(keys=list(inputs)), self.assertRaises(ValueError):
                validate_inputs(spec, inputs)


if __name__ == "__main__":
    unittest.main()
