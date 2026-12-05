"""CPU tests for unified selection and reconstruction from raw synthetic evidence."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from efficientfuse import prepare
from efficientfuse.execution.prepare import ExecutionRecord, PreparedExecution
from efficientfuse.planner.cache import DecisionCache
from efficientfuse.planner.unified import UnifiedContext
from efficientfuse.planner.unified_selection import deploy, freeze, validate_unified
from efficientfuse.records import fingerprint
from tests.unit.planner_fixtures import make_failed_candidate, synthetic_report


def route(family, seconds, joules):
    series = [joules] * 10 if isinstance(joules, (int, float)) else joules
    return {"family": family, "seconds": seconds, "joules": series[0], "round_joules": series}


def evidence(*, stock_joules):
    initial, fresh = synthetic_report(), synthetic_report(fresh=True)
    base = deepcopy(initial["metadata"]["planner_identity"])
    base["experiment"]["eager_baseline"] = False
    plan = SimpleNamespace(
        identity=base, config=SimpleNamespace(rounds=3), candidates=(),
        environment=initial["environment"], ensure_inputs=lambda: {"x": SimpleNamespace(device="cuda:0")},
        captured=SimpleNamespace(description=SimpleNamespace(stages=())),
        prepare_candidate=Mock(),
    )
    ctx = UnifiedContext(plan)
    for report, rounds in ((initial, 3), (fresh, 10)):
        report["config"]["rounds"] = rounds
        metadata = report["metadata"]
        metadata.update(planner_identity=ctx.identity, planner_key=ctx.key)
        entries = report["candidates"]
        del entries["eager_launch"]
        for entry in entries.values():
            for label in ("trials", "preparations"):
                first = entry[label][:3]
                last = entry[label][3:]
                entry[label] = [
                    {**deepcopy(source[index % 3]), "round_index": index}
                    for source in (first, last) for index in range(rounds)
                ]
        for stock in ctx.stock.values():
            src = entries["p00_launch"]
            entry = entries[stock.id] = deepcopy(src)
            entry["id"] = stock.id
            for trial in entry["trials"]:
                trial["candidate_id"] = stock.id
                if trial["kind"] == "energy":
                    energy = stock_joules if stock.stock_mode == "default" else stock_joules + 5
                    trial["energy_end_mj"] = 1000 + 100 * energy
                    trial["energy_joules_per_execution"] = energy / 1e6
            for prep in entry["preparations"]:
                prep.update(id=stock.id, requested_groups=1)
                prep["compilation"].update(mode=stock.stock_mode, options=stock.options,
                                           explicit_replay=False)
        report["requested_ids"] = list(entries)
        report["comparison_fingerprint"] = fingerprint(
            {k: report[k] for k in ("metadata", "config", "environment", "energy_identity")}
        )
    candidates = base["candidates"]
    plan.candidates = tuple(SimpleNamespace(id=c["id"], mode=c["mode"],
                                           partition=SimpleNamespace(groups=c["partition"]["groups"]))
                            for c in candidates)
    return plan, ctx.identity, initial, fresh


class UnifiedSelectionTest(unittest.TestCase):
    def setUp(self):
        self.rows = {"p": route("planner", 1.05, 3), "s": route("stock", 1, 4)}
        self.frozen = freeze(self.rows)

    def test_exact_boundary_and_clear_win(self):
        self.assertEqual(self.frozen["picks"], {"planner": "p", "stock": "s"})
        result = deploy(self.frozen, self.rows)
        self.assertEqual(result["selected_id"], "p")
        self.assertEqual(result["paired"]["interval_pct"], [25, 25])
        self.assertEqual(result["paired"]["lower_energy_rounds"], 10)

    def test_inconclusive_prefers_stock_and_clear_loss_uses_stock(self):
        for energy, verdict in (([3, 5] * 5, "inconclusive"), (5, "stock_energy_win")):
            result = deploy(self.frozen, {**self.rows, "p": route("planner", 1.05, energy)})
            self.assertEqual((result["selected_id"], result["verdict"]), ("s", verdict))

    def test_latency_only_and_frozen_choices_that_lose_eligibility(self):
        slow_stock = {**self.rows, "s": route("stock", 1.2, 1)}
        result = deploy(self.frozen, slow_stock)
        self.assertEqual((result["selected_id"], result["verdict"]), ("p", "planner_latency"))
        self.assertIsNone(result["paired"])
        slow_planner = {**self.rows, "p": route("planner", 1.2, 1)}
        self.assertEqual(deploy(self.frozen, slow_planner)["verdict"], "stock_latency")
        with_replacement = {**slow_stock, "new_stock": route("stock", 1.04, 4)}
        self.assertIsNone(deploy(self.frozen, with_replacement)["selected_id"])
        self.assertIsNone(deploy(self.frozen, {**self.rows, "new": route("planner", .5, 1)})["selected_id"])

    def test_no_screen_eligible_route_on_one_side(self):
        rows = {"p": route("planner", 1, 3), "s": route("stock", 1.1, 1)}
        frozen = freeze(rows)
        self.assertIsNone(frozen["picks"]["stock"])
        self.assertEqual(deploy(frozen, rows)["verdict"], "planner_latency")

    def test_missing_windows_or_reused_windows_cannot_validate(self):
        _, _, initial, fresh = evidence(stock_joules=80)
        self.assertEqual(validate_unified(initial, initial)["status"], "incomplete")
        make_failed_candidate(fresh, "stock_default")
        result = validate_unified(initial, fresh)
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("stock_default", result["reason"])


class UnifiedCacheTest(unittest.TestCase):
    def test_both_routes_use_real_cache_and_dispatch_with_one_rebuild(self):
        for expected, stock_joules in (("p01_launch", 80), ("stock_default", 40)):
            with self.subTest(route=expected), TemporaryDirectory() as directory:
                plan, identity, initial, fresh = evidence(stock_joules=stock_joules)
                cache = DecisionCache(directory)
                self.assertEqual(cache.lookup(plan.identity).status, "miss")
                self.assertEqual(cache.store(identity, initial, fresh)["selected_id"], expected)
                self.assertEqual(cache.lookup(identity).status, "hit")
                self.assertEqual(cache.lookup(plan.identity).status, "miss")
                record = ExecutionRecord("winner", "graph", "launch", 1,
                                         correctness={"status": "passed"}, ready_for_gpu_measurement=True)
                executor = Mock(device=SimpleNamespace(type="cuda"))
                prepared = PreparedExecution(record, executor)
                plan.prepare_candidate.return_value = prepared
                with (patch("efficientfuse.api._context", return_value=plan),
                      patch("efficientfuse.planner.dispatch.current_stream_id", return_value=0),
                      patch("efficientfuse.planner.unified.prepare_stock", return_value=prepared) as stock,
                      patch("efficientfuse.api.calibrate_unified") as calibrate):
                    with prepare(None, None, cache_dir=Path(directory), selection="unified",
                                 calibrate_on_miss=False) as model:
                        self.assertEqual(model.selected_id, expected)
                        self.assertEqual(model.cache_status, "hit")
                        self.assertEqual(model.candidates_prepared, 1)
                        model.run({"x": 1})
                        model.run({"x": 2})
                    self.assertEqual(executor.run.call_count, 2)
                    calibrate.assert_not_called()
                    if expected.startswith("stock_"):
                        stock.assert_called_once()
                        plan.prepare_candidate.assert_not_called()
                    else:
                        plan.prepare_candidate.assert_called_once()
                        stock.assert_not_called()
