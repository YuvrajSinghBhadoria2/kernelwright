import json
import tempfile
import unittest
from pathlib import Path

from kernelwright import figures


def row(task="demo", gen=0, cand=0, speedup=0.0, lo=0.0, hi=0.0,
        ok=False, kind="mismatch", passed=0, total=2, per_shape=None):
    return {
        "task_id": task,
        "generation": gen,
        "candidate": cand,
        "ok": ok,
        "error_kind": kind,
        "speedup": speedup,
        "speedup_lo": lo,
        "speedup_hi": hi,
        "shapes_passed": passed,
        "shapes_total": total,
        "meta": {"per_shape": per_shape or []},
    }


class TestFigureData(unittest.TestCase):
    """The numbers behind the plots, checked without matplotlib.

    These are the claims a reader takes from the figures, so they are tested as
    data rather than as pixels.
    """

    def write(self, rows, name="trials.jsonl"):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        (path / name).write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return path

    def test_wrong_candidates_are_not_plotted_as_speedups(self):
        rows = [row(speedup=0.0), row(speedup=1.2, lo=1.1, hi=1.3, passed=2)]
        self.assertEqual(len(figures.timed(rows)), 1)

    def test_best_so_far_only_counts_accepted(self):
        # A correct 1.30x that the CI rejected must not raise the curve.
        rows = [
            row(task="t", speedup=1.30, lo=1.01, hi=1.6, kind="slow", passed=2),
            row(task="t", cand=1, speedup=1.10, lo=1.06, hi=1.2, ok=True, kind="ok", passed=2),
        ]
        curve = figures.best_so_far(rows)
        self.assertEqual(curve[-1][1], 1.10)

    def test_best_so_far_never_goes_backwards(self):
        rows = [
            row(task="t", speedup=1.20, ok=True, kind="ok", passed=2),
            row(task="t", cand=1, speedup=1.05, ok=True, kind="ok", passed=2),
        ]
        values = [v for _, v in figures.best_so_far(rows)]
        self.assertEqual(values, [1.20, 1.20])

    def test_outcomes_partition_every_candidate(self):
        rows = [
            row(kind="mismatch"),
            row(kind="compile"),
            row(kind="slow"),
            row(ok=True, kind="ok"),
        ]
        got = figures.outcomes(rows)["demo"]
        self.assertEqual(sum(got.values()), 4)
        self.assertEqual(got["accepted"], 1)

    def test_unknown_error_kind_does_not_crash_the_chart(self):
        rows = [row(ok=False, kind="weird-new-kind")]
        self.assertEqual(figures.verdict(rows[0]), "runtime")

    def test_tasks_come_out_in_a_stable_order(self):
        rows = [row(task="softmax_rows"), row(task="rmsnorm"), row(task="silu_mul")]
        self.assertEqual(list(figures.by_task(rows)), ["rmsnorm", "silu_mul", "softmax_rows"])

    def test_pass_rate_is_per_generation(self):
        rows = [
            row(gen=0, speedup=1.1, passed=2),
            row(gen=0, cand=1, passed=0),
            row(gen=1, cand=0, passed=2),
        ]
        rates = figures.pass_rate_by_generation(rows)
        self.assertEqual(rates[0][:2], (0, 0.5))
        self.assertEqual(rates[1][:2], (1, 1.0))

    def test_accepted_rows_keeps_the_fastest_per_task(self):
        rows = [
            row(task="a", speedup=1.10, ok=True, kind="ok", passed=2),
            row(task="a", cand=1, speedup=1.60, ok=True, kind="ok", passed=2),
            row(task="b", speedup=1.20, ok=True, kind="ok", passed=2),
        ]
        best = {r["task_id"]: r["speedup"] for r in figures.accepted_rows(rows)}
        self.assertEqual(best, {"a": 1.60, "b": 1.20})

    def test_per_shape_rows_without_rounds_are_dropped(self):
        shapes = [{"shape": [1, 2], "speedup": 1.4, "lo": 1.2, "hi": 1.5, "rounds": 9},
                  {"shape": [3, 4], "speedup": 1.0, "lo": 0.9, "hi": 1.1, "rounds": 0}]
        self.assertEqual(len(figures.per_shape(row(per_shape=shapes))), 1)

    def test_headline_reports_both_sides(self):
        rows = [row(ok=True, kind="ok", passed=2), row(kind="mismatch")]
        head = figures.headline(rows, {"seconds": 600})
        self.assertEqual(head["trials"], 2)
        self.assertEqual(head["accepted"], 1)
        self.assertEqual(head["rejected"], {"mismatch": 1})

    def test_an_invalidated_shape_is_not_plotted(self):
        # r4 recorded 3.05x on [1048576] for a kernel that wrote a quarter of
        # the tensor. The number must not survive into any panel.
        shapes = [{"shape": [1048576], "speedup": 3.05, "lo": 3.02, "hi": 3.09, "rounds": 5},
                  {"shape": [11008], "speedup": 1.04, "lo": 1.03, "hi": 1.05, "rounds": 5}]
        data = row(task="silu_mul", gen=4, cand=2, per_shape=shapes)
        key = ("silu_mul", 4, 2, (1048576,))
        kept = figures.per_shape(data, {key})
        self.assertEqual([s["shape"] for s in kept], [[11008]])

    def test_invalid_json_only_withholds_the_named_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "invalid.json").write_text(json.dumps({"shapes": [
                {"task_id": "t", "generation": 0, "candidate": 0,
                 "shape": [8], "reason": "never wrote it"},
            ]}))
            keys = figures.invalid_shapes(path)
        self.assertEqual(keys, {("t", 0, 0, (8,))})
        self.assertEqual(figures.invalid_shapes(Path(tmp) / "missing"), set())

    def test_the_footnote_names_what_was_withheld(self):
        row_ = row(task="t", ok=False, speedup=1.0, per_shape=[
            {"shape": [1], "speedup": 1.0, "lo": 1.0, "hi": 1.0, "rounds": 3}])
        text = " ".join(figures.notes([row_], {("t", 0, 0, (1,))}))
        self.assertIn("invalid", text)
        self.assertIn("invalid.json", text)

    def test_empty_run_is_not_an_error(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.assertEqual(figures.load(Path(tmp.name)), [])
        self.assertEqual(figures.headline([], {})["trials"], 0)


if __name__ == "__main__":
    unittest.main()
