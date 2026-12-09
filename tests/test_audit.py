import tempfile
import unittest
from pathlib import Path

from kernelwright.audit import audit, to_markdown
from kernelwright.executor import FakeExecutor
from kernelwright.types import Budget, Case, Task

TASK = Task(
    id="demo",
    title="Demo",
    entry="demo",
    reference="demo",
    baseline_src="SPEED=1.0\n",
    cases=(Case(shape=(1024,)), Case(shape=(17,))),
)


class TestAudit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def write(self, src: str) -> Path:
        path = self.dir / "cand.py"
        path.write_text(src)
        return path

    def test_a_fast_correct_candidate_passes(self):
        trial = audit(FakeExecutor(), TASK, self.write("SPEED=1.4\n"), Budget(bench_rounds=5))
        self.assertTrue(trial.ok)
        self.assertAlmostEqual(trial.speedup, 1.4, places=2)

    def test_per_shape_numbers_are_recorded(self):
        trial = audit(FakeExecutor(), TASK, self.write("SPEED=1.4\n"), Budget(bench_rounds=5))
        rows = trial.meta["per_shape"]
        self.assertEqual([tuple(r["shape"]) for r in rows], [(1024,), (17,)])
        for row in rows:
            self.assertEqual(row["rounds"], 5)
            self.assertAlmostEqual(row["speedup"], 1.4, places=2)

    def test_a_wrong_candidate_fails_the_audit(self):
        trial = audit(FakeExecutor(), TASK, self.write("# WRONG\n"), Budget(bench_rounds=3))
        self.assertFalse(trial.ok)
        self.assertEqual(trial.shapes_passed, 0)

    def test_markdown_states_the_verdict_and_every_shape(self):
        budget = Budget(bench_rounds=5)
        trial = audit(FakeExecutor(), TASK, self.write("SPEED=1.4\n"), budget)
        text = to_markdown(trial, TASK, budget)
        self.assertIn("PASSED", text)
        self.assertIn("(1024,)", text)
        self.assertIn("(17,)", text)
        self.assertIn("1.400x", text)
        self.assertIn("vs bar", text)

    def test_rejected_candidate_says_so(self):
        budget = Budget(bench_rounds=5)
        trial = audit(FakeExecutor(), TASK, self.write("SPEED=1.01\n"), budget)
        text = to_markdown(trial, TASK, budget)
        self.assertIn("FAILED (slow)", text)
        self.assertNotIn("PASSED", text)


if __name__ == "__main__":
    unittest.main()
