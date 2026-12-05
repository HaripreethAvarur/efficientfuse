from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from efficientfuse import PreparationError, prepare
from efficientfuse.api import _canonical_config, _partitions, _state_fingerprint
from efficientfuse.graph.capture import bind, capture_graph
from efficientfuse.graph.validate import UnsupportedGraphError
from efficientfuse.partition.build import build_partition


class Branch(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = torch.nn.Linear(8, 8)

    def forward(self, x):
        projected = self.projection(x)
        return x + projected.relu() * projected.sigmoid()


class PrepareApiTests(unittest.TestCase):
    def test_bounded_partitions_preserve_fanout_and_residual(self):
        module = Branch().eval()
        inputs = {"x": torch.randn(2, 8)}
        captured = capture_graph(module, inputs)
        partitions = _partitions(captured.description, 3, catalog=False)
        self.assertEqual([len(p.groups) for p in partitions], [1, 2, 2])
        self.assertEqual(len({p.id for p in partitions}), 3)
        for partition in partitions:
            built = build_partition(captured, partition)
            torch.testing.assert_close(built.run(inputs), module(**inputs))

    def test_state_fingerprint_ignores_input_values_and_tracks_weights(self):
        module = Branch().eval()
        inputs = {"x": torch.randn(2, 8)}
        first = capture_graph(module, inputs)
        same_state = capture_graph(module, {"x": -inputs["x"]})
        self.assertEqual(first.description.fingerprint, same_state.description.fingerprint)
        original = _state_fingerprint(first)
        self.assertEqual(original, _state_fingerprint(same_state))
        with torch.no_grad():
            module.projection.weight.add_(1)
        changed = capture_graph(module, inputs)
        self.assertEqual(first.description.fingerprint, changed.description.fingerprint)
        self.assertNotEqual(original, _state_fingerprint(changed))

    def test_compiler_option_normalization_is_order_independent(self):
        first = {"x": {"a", "b", "c"}, "y": {"second": 2, "first": 1}}
        second = {"y": {"first": 1, "second": 2}, "x": {"c", "a", "b"}}
        self.assertEqual(_canonical_config(first), _canonical_config(second))
        self.assertNotEqual(_canonical_config(first), _canonical_config({**first, "y": {"first": 2}}))

    def test_custom_multioutput_is_rejected(self):
        class MultiOutput(torch.nn.Module):
            def forward(self, x):
                return x.relu(), x.sin()

        with self.assertRaisesRegex(UnsupportedGraphError, "single tensor output"):
            capture_graph(bind(MultiOutput().eval(), strict_output=True), {"x": torch.randn(2, 8)})

    def test_cache_hit_skips_calibration_and_runs_reconstructed_executor(self):
        captured = capture_graph(Branch().eval(), {"x": torch.randn(2, 8)})
        partition = _partitions(captured.description, 1, catalog=False)[0]
        context = SimpleNamespace(identity={}, captured=captured,
                                  candidates=[SimpleNamespace(id="winner", partition=partition, mode="graph")])
        acquired = Mock(selected_id="winner", decision_key="key")
        dispatcher = Mock()
        dispatcher.acquire.return_value = acquired
        dispatcher.registry.entries = {"entry": acquired}
        dispatcher.registry.closed = False
        with TemporaryDirectory() as directory, patch("efficientfuse.api._context", return_value=context), \
                patch("efficientfuse.api.CachedDispatcher", return_value=dispatcher), \
                patch("efficientfuse.api.DecisionCache") as cache, \
                patch("efficientfuse.api.calibrate_context") as calibrate:
            cache.return_value.lookup.return_value = SimpleNamespace(status="hit")
            with prepare(None, None, cache_dir=Path(directory)) as executor:
                self.assertEqual((executor.cache_status, executor.execution_mode, executor.candidates_prepared),
                                 ("hit", "graph", 1))
                executor.run({"x": 1})
                executor.run({"x": 2})
            calibrate.assert_not_called()
            dispatcher.acquire.assert_called_once_with(context)
            self.assertEqual(acquired.run.call_count, 2)
            dispatcher.close.assert_called_once()

    def test_cache_only_miss_and_inconclusive_do_not_dispatch(self):
        context = SimpleNamespace(identity={})
        with TemporaryDirectory() as directory, patch("efficientfuse.api._context", return_value=context), \
                patch("efficientfuse.api.CachedDispatcher") as dispatcher, \
                patch("efficientfuse.api.DecisionCache") as cache, \
                patch("efficientfuse.api.calibrate_context") as calibrate:
            cache.return_value.lookup.return_value = SimpleNamespace(status="miss", key="key", reason="new shape")
            with self.assertRaises(PreparationError) as miss:
                prepare(None, None, cache_dir=directory, calibrate_on_miss=False)
            self.assertEqual(miss.exception.status, "miss")
            calibrate.assert_not_called()
            calibrate.return_value = {"status": "inconclusive", "reason": "winner changed"}
            with self.assertRaises(PreparationError) as failure:
                prepare(None, None, cache_dir=directory)
            self.assertEqual(failure.exception.status, "inconclusive")
            self.assertEqual(failure.exception.evidence, calibrate.return_value)
            dispatcher.return_value.acquire.assert_not_called()
