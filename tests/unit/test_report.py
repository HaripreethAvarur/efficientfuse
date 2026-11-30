"""Results tables from saved evidence. SYNTHETIC numbers only; these are not measurements."""

import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


def read_csv(path):
    with open(path, newline="") as handle:
        return list(csv.DictReader(handle))


@unittest.skipUnless(
    importlib.util.find_spec("torch") is not None,
    "Selection and catalog imports need optional PyTorch",
)
class ReportTests(unittest.TestCase):
    def test_wider_allowance_admits_slower_cheaper_candidate(self):
        from efficientfuse.report import apply_rule

        candidates = {
            "fast": {"seconds": 100.0, "joules": 10.0},
            "slow": {"seconds": 110.0, "joules": 8.0},
        }
        self.assertEqual(apply_rule(candidates, 0.05), ("fast", "fast"))
        self.assertEqual(apply_rule(candidates, 0.15), ("fast", "slow"))

    def test_energy_ties_break_by_runtime_then_id(self):
        from efficientfuse.report import apply_rule

        candidates = {
            "b": {"seconds": 100.0, "joules": 5.0},
            "a": {"seconds": 100.0, "joules": 5.0},
            "c": {"seconds": 101.0, "joules": 5.0},
        }
        self.assertEqual(apply_rule(candidates, 0.05), ("a", "a"))

    def test_summarize_builds_tables_for_every_allowance(self):
        from efficientfuse.pipeline import summarize
        from tests.unit.planner_fixtures import synthetic_report

        with tempfile.TemporaryDirectory() as root:
            raw = Path(root) / "results" / "w1" / "32x256" / "raw"
            raw.mkdir(parents=True)
            (raw / "initial.json").write_text(json.dumps(synthetic_report()))
            (raw / "validation.json").write_text(json.dumps(synthetic_report(fresh=True)))
            (raw / "decision.json").write_text(
                json.dumps({"status": "validated", "selected_id": "p01_launch"})
            )
            summarize(root)
            results = Path(root) / "results"
            selection = read_csv(results / "selections.csv")
            # Fastest is full fusion at 100 us. Within 5%: first_pair (104 us, 40 uJ). Within 10% and 15%:
            # last_pair (107 us, 10 uJ). Best full fusion uses 80 uJ.
            self.assertEqual(
                [r["best"] for r in selection],
                [
                    "[add+relu][add#2]_ordinary",
                    "[add][relu+add#2]_ordinary",
                    "[add][relu+add#2]_ordinary",
                ],
            )
            self.assertEqual([r["allowance"] for r in selection], ["5%", "10%", "15%"])
            self.assertEqual(
                [r["energy_vs_best_full_pct"] for r in selection], ["-50.0", "-87.5", "-87.5"]
            )
            self.assertEqual({r["same_in_both_passes"] for r in selection}, {"yes"})
            self.assertEqual(selection[0]["planner_status"], "validated")
            rows = {r["candidate"]: r for r in read_csv(results / "summary.csv")}
            self.assertEqual(len(rows), 9)  # 4 groupings x 2 modes + eager
            self.assertEqual(
                rows["[add][relu+add#2]_replay"]["energy_vs_full"], "0.111"
            )  # 10 uJ vs full replay 90 uJ
            self.assertEqual(rows["[add+relu][add#2]_ordinary"]["best_at_5pct"], "yes")
            self.assertEqual(rows["full_ordinary"]["category"], "full")
            readme = (results / "README.md").read_text()
            self.assertIn("`[add+relu][add#2]_ordinary` (-50.0%)", readme)
            self.assertIn("| w1 | [32x256](w1/32x256/) | validated |", readme)
            shape = results / "w1" / "32x256"
            self.assertTrue((shape / "summary.csv").exists() and (shape / "selection.csv").exists())
            if importlib.util.find_spec("matplotlib"):
                self.assertTrue(
                    (shape / "runtime_vs_energy.png").exists()
                    and (results / "energy_vs_full.png").exists()
                )


if __name__ == "__main__":
    unittest.main()
