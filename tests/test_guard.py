import unittest

from kernelwright.guard import EMPTY_WRITE, to_markdown, unguarded


class TestEmptyWrite(unittest.TestCase):
    """The source the guard is proven with must be the bug, not a lookalike."""

    def test_it_allocates_the_output_it_never_writes(self):
        src = EMPTY_WRITE.format(entry="silu_mul")
        self.assertIn("def silu_mul(", src)
        self.assertIn("torch.empty_like(args[0])", src)
        self.assertNotIn("tl.store", src)

    def test_unguarded_restores_the_poison_hook(self):
        from kernelwright import executor as executor_mod

        before = executor_mod.poisoned_allocation
        with unguarded():
            self.assertIsNot(executor_mod.poisoned_allocation, before)
            with executor_mod.poisoned_allocation(object()):
                pass
        self.assertIs(executor_mod.poisoned_allocation, before)

    def test_unguarded_restores_on_exception(self):
        from kernelwright import executor as executor_mod

        before = executor_mod.poisoned_allocation
        with self.assertRaises(RuntimeError):
            with unguarded():
                raise RuntimeError("trial blew up")
        self.assertIs(executor_mod.poisoned_allocation, before)


class TestReport(unittest.TestCase):
    def test_markdown_carries_both_arms_and_the_reason(self):
        report = {
            "task_id": "silu_mul",
            "holds": True,
            "arms": [
                {"name": "guarded", "accepted": False, "shapes_passed": 0,
                 "shapes_total": 3, "reason": "non-finite output"},
                {"name": "unguarded", "accepted": True, "shapes_passed": 3,
                 "shapes_total": 3, "reason": ""},
            ],
        }
        text = to_markdown(report)
        self.assertIn("guarded", text)
        self.assertIn("non-finite output", text)
        self.assertIn("ACCEPTED", text)
        self.assertIn("3/3 shapes", text)

    def test_pipes_in_a_mismatch_message_do_not_break_the_table(self):
        report = {
            "task_id": "rmsnorm",
            "holds": True,
            "arms": [
                {"name": "guarded", "accepted": False, "shapes_passed": 0,
                 "shapes_total": 4, "reason": "80/100 | a | b"},
                {"name": "unguarded", "accepted": False, "shapes_passed": 0,
                 "shapes_total": 4, "reason": ""},
            ],
        }
        row = [ln for ln in to_markdown(report).splitlines() if "rejected" in ln][0]
        self.assertEqual(row.count(" | "), 2)


if __name__ == "__main__":
    unittest.main()


class TestArmOrder(unittest.TestCase):
    """The control has to see the pool before the guard fills it with NaN."""

    def test_unguarded_runs_first_guarded_runs_last(self):
        import pathlib
        from unittest.mock import patch

        import kernelwright.verify as verify
        from kernelwright import executor as executor_mod
        from kernelwright.executor import FakeExecutor
        from kernelwright.guard import check
        from kernelwright.tasks import load_tasks
        from kernelwright.types import Budget

        class _Trial:
            ok = False
            shapes_passed = 0
            shapes_total = 1
            error = "non-finite output"

        real = executor_mod.poisoned_allocation
        seen = []

        def spy(*args, **kwargs):
            seen.append(executor_mod.poisoned_allocation is real)
            return _Trial()

        task = load_tasks(pathlib.Path("tasks"))[0]
        with patch.object(verify, "run_trial", spy):
            report = check(FakeExecutor(), task, Budget())

        self.assertEqual(seen, [False, True])
        self.assertEqual([a["name"] for a in report["arms"]], ["guarded", "unguarded"])
        self.assertTrue(report["holds"])
