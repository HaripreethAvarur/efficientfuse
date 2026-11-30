"""Real CPU executor reuse and the command-line interface; no GPU-energy selection claims."""

from contextlib import redirect_stderr, redirect_stdout
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from efficientfuse.cli import main
from efficientfuse.config import ExperimentConfig
from efficientfuse.planner.calibrate import create_context
from efficientfuse.planner.dispatch import ExecutorRegistry


@unittest.skipUnless(importlib.util.find_spec("torch"), "Requires optional PyTorch")
class PlannerCpuTests(unittest.TestCase):
    def test_real_compilation_reused_in_process_with_new_values(self):
        import torch

        config = ExperimentConfig(
            cases=("3x4",), device="cpu", modes=("launch",), window_seconds=0.01
        )
        context = create_context(config, "3x4")
        with tempfile.TemporaryDirectory() as root, ExecutorRegistry() as registry:
            calls = []

            def factory():
                calls.append(True)
                return context.prepare_candidate("p01_launch", root)

            first, reused, _ = registry.acquire(
                context.key, factory, context_token="cpu", require_gpu=False
            )
            self.assertFalse(reused)
            second, reused, _ = registry.acquire(
                context.key, factory, context_token="cpu", require_gpu=False
            )
            self.assertTrue(reused)
            self.assertIs(first.executor, second.executor)
            self.assertEqual(len(calls), 1)
            changed = {name: tensor + 1 for name, tensor in context.inputs.items()}
            torch.testing.assert_close(second.executor.run(changed), context.workload(**changed))

    def test_check_command_and_typo_handling(self):
        with io.StringIO() as output, redirect_stdout(output):
            self.assertEqual(main(["check", "w1"]), 0)
            self.assertIn("w1: OK", output.getvalue())
        with io.StringIO() as errors, redirect_stderr(errors):
            self.assertEqual(main(["run", "w9"]), 2)
            self.assertIn("Unknown workload 'w9'", errors.getvalue())
            self.assertNotIn("Traceback", errors.getvalue())
        with io.StringIO() as errors, redirect_stderr(errors):
            self.assertEqual(main(["run", "vision"]), 2)  # run takes specific workloads only
            self.assertIn("specific workloads", errors.getvalue())


class OfflineCliTests(unittest.TestCase):
    def test_summarize_without_measurements_writes_an_empty_index(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "results").mkdir()
            result = subprocess.run(
                [sys.executable, "-m", "efficientfuse", "summarize"],
                cwd=root,
                env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("not run yet", (Path(root) / "results" / "README.md").read_text())
