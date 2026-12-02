"""Planner verdict statistics. SYNTHETIC numbers only; these are not measurements."""

import unittest

from efficientfuse.planner.verdict import decide, paired_ratio, significant


def trials(seconds, joules):
    out = []
    for r, (s, j) in enumerate(zip(seconds, joules)):
        out.append({"status": "ok", "kind": "timing", "round_index": r, "seconds_per_execution": s})
        out.append(
            {"status": "ok", "kind": "energy", "round_index": r, "energy_joules_per_execution": j}
        )
    return {"trials": out}


INFO = {
    "p00_graph": {"category": "full", "mode": "replay", "candidate": "full_replay"},
    "p01_graph": {"category": "partial", "mode": "replay", "candidate": "partial_replay"},
    "p01_launch": {"category": "partial", "mode": "ordinary", "candidate": "partial_ordinary"},
    "p00_launch": {"category": "full", "mode": "ordinary", "candidate": "full_ordinary"},
}


def report(costs):
    return {"candidates": {cid: trials(*costs[cid]) for cid in costs}}


class VerdictTests(unittest.TestCase):
    def test_clear_split_saving_wins(self):
        costs = {
            "p00_graph": ([1.0] * 5, [10.0, 10.1, 9.9, 10.0, 10.2]),
            "p01_graph": ([1.01] * 5, [9.0, 9.1, 8.9, 9.0, 9.2]),
            "p00_launch": ([2.0] * 5, [20.0] * 5),
            "p01_launch": ([2.0] * 5, [19.0] * 5),
        }
        rows = decide([report(costs), report(costs)], INFO, (0.05,))
        self.assertEqual(rows[0]["verdict"], "partial wins")
        self.assertEqual(rows[0]["chosen"], "p01_graph")
        self.assertTrue(rows[0]["replay_significant"])

    def test_noise_level_difference_is_a_tie(self):
        costs = {
            "p00_graph": ([1.0] * 5, [10.0, 10.3, 9.8, 10.1, 9.9]),
            "p01_graph": ([1.0] * 5, [9.95, 10.2, 9.9, 9.9, 10.0]),
            "p00_launch": ([1.0] * 5, [10.0] * 5),
            "p01_launch": ([1.0] * 5, [10.0] * 5),
        }
        rows = decide([report(costs), report(costs)], INFO, (0.05,))
        self.assertEqual(rows[0]["verdict"], "tie: full fusion is enough")
        self.assertEqual(rows[0]["chosen"], "p00_graph")

    def test_wider_allowance_admits_slower_cheaper_split(self):
        costs = {
            "p00_graph": ([1.0] * 5, [10.0] * 5),
            "p01_graph": ([1.12] * 5, [8.0] * 5),
            "p00_launch": ([2.0] * 5, [20.0] * 5),
            "p01_launch": ([2.0] * 5, [20.0] * 5),
        }
        rows = decide([report(costs), report(costs)], INFO, (0.05, 0.15))
        self.assertEqual([r["verdict"] for r in rows], ["full fusion wins", "partial wins"])

    def test_must_hold_in_each_pass(self):
        a = {"p00_graph": ([1.0] * 3, [10.0] * 3), "p01_graph": ([1.0] * 3, [8.0] * 3)}
        b = {"p00_graph": ([1.0] * 3, [10.0] * 3), "p01_graph": ([1.0] * 3, [10.5] * 3)}
        from efficientfuse.planner.verdict import samples

        ratio = paired_ratio([samples(report(a)), samples(report(b))], "p01_graph", "p00_graph")
        self.assertFalse(significant(ratio))


if __name__ == "__main__":
    unittest.main()
