import unittest

from kernelwright import smoke
from kernelwright.executor import FakeExecutor
from kernelwright.types import Budget, Case, Task


def task(baseline_src, cases=(Case(shape=(8,)), Case(shape=(3,)))):
    return Task(
        id="demo",
        title="Demo",
        entry="demo",
        reference="demo",
        baseline_src=baseline_src,
        cases=tuple(cases),
    )


class ScaleExecutor(FakeExecutor):
    """Constant per shape, but two shapes two orders of magnitude apart."""

    def bench(self, compiled, task, case, warmup_ms, rep_ms):
        return 0.001 if case.shape == (8,) else 1.0


class TestSmoke(unittest.TestCase):
    def test_good_baseline_passes(self):
        row = smoke.check(FakeExecutor(), task("SPEED=1.0\n"), Budget(bench_rounds=4))
        self.assertTrue(row.compiles)
        self.assertEqual(row.shapes_passed, 2)
        self.assertTrue(row.stable)
        self.assertTrue(row.ok)

    def test_broken_baseline_does_not_compile(self):
        row = smoke.check(FakeExecutor(), task("SYNTAX_ERROR\n"), Budget())
        self.assertFalse(row.compiles)
        self.assertFalse(row.ok)
        self.assertIn("compile", row.errors[0])

    def test_wrong_baseline_is_reported_per_shape(self):
        row = smoke.check(FakeExecutor(), task("# WRONG SPEED=1.0\n"), Budget(bench_rounds=4))
        self.assertTrue(row.compiles)
        self.assertEqual(row.shapes_passed, 0)
        self.assertFalse(row.ok)
        self.assertIn("correctness", row.errors[0])

    def test_task_with_no_shapes_is_not_ok(self):
        row = smoke.check(FakeExecutor(), task("SPEED=1.0\n", cases=()), Budget())
        self.assertFalse(row.ok)

    def test_mixed_shape_magnitudes_are_not_noise(self):
        # The old check took the IQR across shapes, so a 0.001 ms row next to a
        # 1.0 ms row was always "NOISY" and every real task got condemned.
        row = smoke.check(ScaleExecutor(), task("SPEED=1.0\n"), Budget(bench_rounds=3))
        self.assertTrue(row.stable)
        self.assertTrue(row.ok)
        self.assertAlmostEqual(row.ms, 1.0)

    def test_markdown_marks_failures_loudly(self):
        rows = [
            smoke.check(FakeExecutor(), task("SPEED=1.0\n"), Budget(bench_rounds=4)),
            smoke.check(FakeExecutor(), task("SYNTAX_ERROR\n"), Budget()),
        ]
        text = smoke.to_markdown(rows)
        self.assertIn("| demo | yes |", text)
        self.assertIn("| NO |", text)

    def test_run_checks_every_task(self):
        rows = smoke.run(FakeExecutor(), [task("SPEED=1.0\n"), task("SYNTAX_ERROR\n")], Budget())
        self.assertEqual(len(rows), 2)


if __name__ == "__main__":
    unittest.main()
