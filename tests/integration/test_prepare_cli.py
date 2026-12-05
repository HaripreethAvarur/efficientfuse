"""Catalog selection and CLI wiring without starting GPU calibration."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import torch

from efficientfuse import PreparationError
from efficientfuse.api import _context
from efficientfuse.cli import main
from efficientfuse.graph.capture import capture_graph
from efficientfuse.workloads.inputs import make_inputs
from efficientfuse.workloads.registry import get_definition, get_workload_spec


def cli_args(workload, case):
    return ["prepare", "--workload", workload, "--case", case, "--exclusive-gpu"]


class PrepareCliTests(unittest.TestCase):
    def test_listing_and_invalid_case(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()) as out:
            self.assertEqual(main(["list"], root=root), 0)
        table = out.getvalue()
        for workload, case in (("qwen25_layer", "t256"), ("bert_layer", "b8_s128")):
            with self.subTest(workload=workload):
                self.assertIn(case, table.split(workload, 1)[1].split("cases:")[1].splitlines()[0])
        with redirect_stderr(StringIO()) as err, patch("efficientfuse.prepare") as prepare:
            self.assertEqual(main(cli_args("bert_layer", "unknown")), 2)
        self.assertIn("b8_s128", err.getvalue())
        prepare.assert_not_called()

    def test_prepare_serves_named_catalog_inputs_through_public_api(self):
        workload, case = "qwen25_layer", "t256"
        model = MagicMock()
        model.eval.return_value = model
        executor = MagicMock(selected_id="p0011_graph", route="planner", execution_mode="graph",
                             cache_status="miss", candidates_prepared=1)
        executor.__enter__.return_value = executor
        executor.run.return_value = torch.zeros(1, 256, 896)
        inputs = make_inputs(get_workload_spec(workload, case))
        with (TemporaryDirectory() as root, redirect_stdout(StringIO()) as out,
              patch("torch.cuda.is_available", return_value=True),
              patch("torch.cuda.synchronize") as sync,
              patch("efficientfuse.workloads.registry.get_workload", return_value=model) as build,
              patch("efficientfuse.workloads.inputs.make_inputs", return_value=inputs),
              patch("efficientfuse.prepare", return_value=executor) as prepare):
            cache = Path(root) / "cache"
            self.assertEqual(main(cli_args(workload, case) + ["--cache-dir", str(cache)]), 0)
        build.assert_called_once_with(workload, case, device="cuda:0")
        self.assertEqual(prepare.call_args.args, (model, inputs))
        self.assertEqual(prepare.call_args.kwargs["workload"], workload)
        self.assertEqual(prepare.call_args.kwargs["case"], case)
        self.assertEqual(prepare.call_args.kwargs["selection"], "unified")
        self.assertEqual(prepare.call_args.kwargs["cache_dir"], cache.resolve())
        self.assertTrue(prepare.call_args.kwargs["calibrate_on_miss"])
        executor.run.assert_called_once_with(inputs)
        sync.assert_called_once()
        for text in ("qwen25_layer/t256", str(cache), "p0011_graph", "Cache status: miss",
                     "Routes prepared: 1", "Output shape: [1, 256, 896]"):
            self.assertIn(text, out.getvalue())

    def test_cache_only_propagates_miss_and_does_not_enable_calibration(self):
        with (redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err,
              patch("torch.cuda.is_available", return_value=True),
              patch("efficientfuse.workloads.registry.get_workload"),
              patch("efficientfuse.workloads.inputs.make_inputs"),
              patch("efficientfuse.prepare", side_effect=PreparationError(
                  "miss", "No decision for this graph", decision_key="test-key")) as prepare):
            self.assertEqual(main(cli_args("bert_layer", "b8_s128") + ["--cache-only"]), 2)
        self.assertFalse(prepare.call_args.kwargs["calibrate_on_miss"])
        self.assertIn("Decision key: test-key", out.getvalue())
        self.assertIn("miss", err.getvalue())

    def test_catalog_case_stages_and_compiler_policy_reach_api(self):
        class OnTensor(torch.nn.Module):
            def forward(self, hidden_states):
                return hidden_states.relu()

        model = OnTensor().eval()
        for workload, case, shape, stages, policy, relaxed in (
            ("qwen25_layer", "t256", (1, 256, 896),
             ("attention", "norm", "gate_up", "down", "residual"), "fuse_epilogue", True),
            ("bert_layer", "b8_s128", (8, 128, 768),
             ("attention", "attn_out+norm", "ffn_up+gelu", "ffn_down+norm"), "default", False),
        ):
            with self.subTest(workload=workload):
                inputs = make_inputs(get_workload_spec(workload, case))
                self.assertEqual(tuple(inputs["hidden_states"].shape), shape)
                self.assertEqual(inputs["hidden_states"].dtype, torch.bfloat16)
                captured = capture_graph(model, inputs)
                contract = MagicMock(device="cuda:0")
                contract.to_dict.return_value = {}
                meter = MagicMock(available=True)
                meter.qualification_reason.return_value = None
                with (patch("efficientfuse.api.InputContract.from_inputs", return_value=contract),
                      patch("efficientfuse.api.NvmlEnergyMeter.open", return_value=meter),
                      patch("efficientfuse.api.environment_report", return_value={"status": "cuda_available"}),
                      patch("efficientfuse.api.capture_graph", return_value=captured) as capture):
                    context = _context(
                        model, inputs, workload=workload, case=case, search_budget=32,
                        rounds=3, seed=0, rtol=None, atol=None, gemm_backend=None,
                        exclusive_gpu=True, relax_triton=None, replay_input_refresh=None,
                    )
                self.assertEqual(tuple(name for name, _ in capture.call_args.kwargs["stages"]), stages)
                self.assertEqual(context.config.cases, (case,))
                self.assertEqual(context.config.gemm_backend, policy)
                self.assertEqual(context.config.relax_triton, relaxed)
                self.assertEqual(context.config.replay_input_refresh, "on_change")
                self.assertEqual((context.config.rtol, context.config.atol), (0.02, 0.02))
        # Cases without an override keep the workload-wide policy (fuse_epilogue since v12).
        self.assertEqual(
            get_definition("qwen25_layer", case="prefill_b4_s512").gemm_backend, "fuse_epilogue"
        )
        self.assertFalse(get_definition("qwen25_layer", case="prefill_b4_s512").relax_triton)
