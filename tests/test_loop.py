import tempfile
import unittest
from pathlib import Path

from kernelwright import report
from kernelwright.executor import FakeExecutor
from kernelwright.loop import run
from kernelwright.proposer import ScriptedProposer
from kernelwright.types import Budget, Case, Task

TASK = Task(
    id="demo",
    title="Demo",
    entry="demo",
    reference="demo",
    baseline_src="SPEED=1.0\n",
    cases=(Case(shape=(8,)), Case(shape=(3,))),
)

SCRIPT = {
    "demo": [
        "SYNTAX_ERROR\n",
        "# WRONG SPEED=1.4\n",
        "SPEED=1.02\n",
        "SPEED=1.31\n",
    ]
}


def make_run(out: Path, resume: bool = False, generations: int = 2, candidates: int = 2):
    budget = Budget(
        max_generations=generations,
        candidates_per_generation=candidates,
        bench_rounds=4,
        warmup_ms=1,
        rep_ms=1,
    )
    return run(
        [TASK],
        FakeExecutor(),
        ScriptedProposer(SCRIPT),
        budget,
        out,
        resume=resume,
        verbose=False,
    )


class TestLoop(unittest.TestCase):
    def test_full_loop_classifies_every_outcome(self):
        with tempfile.TemporaryDirectory() as d:
            summary = make_run(Path(d))
            kinds = sorted(t.error_kind for t in summary.trials)
            self.assertEqual(kinds, ["compile", "mismatch", "ok", "slow"])
            self.assertEqual(sum(1 for t in summary.trials if t.ok), 1)

            accepted = [t for t in summary.trials if t.ok][0]
            self.assertAlmostEqual(accepted.speedup, 1.31, places=2)
            self.assertEqual(accepted.shapes_passed, 2)

    def test_report_is_written_with_the_negative_results(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            summary = make_run(out)
            report.write(summary, out)

            text = (out / "REPORT.md").read_text()
            self.assertIn("| demo |", text)
            self.assertIn("accepted", text)
            self.assertIn("`compile`: 1", text)
            self.assertIn("`slow`: 1", text)
            self.assertTrue((out / "results.json").exists())
            # One line per trial, so a dead session loses at most one trial.
            self.assertEqual(len((out / "trials.jsonl").read_text().strip().splitlines()), 4)

    def test_resume_does_not_duplicate_trials(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            first = make_run(out)
            second = make_run(out, resume=True)
            self.assertEqual(len(first.trials), len(second.trials))
            self.assertEqual(
                len((out / "trials.jsonl").read_text().strip().splitlines()),
                len(first.trials),
            )

    def test_resume_restores_the_archive(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            make_run(out)
            resumed = make_run(out, resume=True)
            self.assertIsNotNone(resumed.archive.best("demo"))

    def test_on_trial_hook_fires_and_cannot_kill_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            seen = []

            def hook(trial):
                seen.append(trial)
                raise RuntimeError("push failed")

            summary = run(
                [TASK],
                FakeExecutor(),
                ScriptedProposer(SCRIPT),
                Budget(max_generations=2, candidates_per_generation=2, bench_rounds=2),
                Path(d),
                verbose=False,
                on_trial=hook,
            )
            self.assertEqual(len(seen), 4)
            self.assertEqual(len(summary.trials), 4)

    def test_report_never_calls_a_rejected_candidate_accepted(self):
        # silu_mul was reported as "accepted" at 1.046x with CI 1.026-1.098,
        # whose lower bound does not clear 1.05. It was rejected.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            summary = run(
                [TASK],
                FakeExecutor(),
                ScriptedProposer({"demo": ["SPEED=1.02\n"]}),
                Budget(max_generations=1, candidates_per_generation=1, bench_rounds=2),
                out,
                verbose=False,
            )
            report.write(summary, out)
            text = (out / "REPORT.md").read_text()
            self.assertIn("| demo | 1.020x", text)
            self.assertIn("rejected: CI lower bound", text)
            self.assertNotIn("| accepted |", text)

    def test_resume_restores_real_sources(self):
        # A resumed trial must carry its source back, or the archive keys every
        # entry on the empty string and the report prints an empty code block.
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            make_run(out)
            resumed = make_run(out, resume=True)
            best = resumed.archive.best("demo")
            self.assertIsNotNone(best)
            self.assertIn("SPEED=1.31", best.src)

    def test_identical_proposals_never_reach_the_gate(self):
        # The model's favourite output is a copy of the input kernel; measuring
        # it costs a full trial and can only ever return 1.00x.
        with tempfile.TemporaryDirectory() as d:
            script = {"demo": ["SPEED=1.0\n", "SPEED=1.4\n", "SPEED=1.4\n"]}
            summary = run(
                [TASK],
                FakeExecutor(),
                ScriptedProposer(script),
                Budget(max_generations=1, candidates_per_generation=3, bench_rounds=2),
                Path(d),
                verbose=False,
            )
            self.assertEqual(len(summary.trials), 1)
            self.assertTrue(summary.trials[0].ok)

    def test_wall_clock_box_stops_cleanly(self):
        # A box so small the deadline has already passed: no trials, no crash,
        # and the summary says so instead of pretending the run finished.
        with tempfile.TemporaryDirectory() as d:
            budget = Budget(
                max_generations=2,
                candidates_per_generation=2,
                bench_rounds=2,
                max_minutes=1e-9,
            )
            summary = run(
                [TASK],
                FakeExecutor(),
                ScriptedProposer(SCRIPT),
                budget,
                Path(d),
                verbose=False,
            )
            self.assertTrue(summary.stopped_early)
            self.assertEqual(summary.trials, [])


if __name__ == "__main__":
    unittest.main()
