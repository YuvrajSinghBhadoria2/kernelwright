import unittest

from kernelwright.archive import Archive
from kernelwright.types import Trial


def trial(src, speedup, passed, total=4, ok=None, candidate=0):
    return Trial(
        task_id="t",
        generation=0,
        candidate=candidate,
        src=src,
        ok=(passed == total) if ok is None else ok,
        error_kind="ok" if (passed == total) else "mismatch",
        speedup=speedup,
        shapes_passed=passed,
        shapes_total=total,
    )


class TestArchive(unittest.TestCase):
    def test_faster_and_complete_dominates(self):
        a = Archive()
        self.assertTrue(a.add(trial("fast-correct", 1.5, 4)))
        self.assertFalse(a.add(trial("slow-partial", 1.1, 2)))
        self.assertEqual(len(a.frontier("t")), 1)

    def test_tradeoff_keeps_both(self):
        a = Archive()
        self.assertTrue(a.add(trial("fast-partial", 1.9, 2)))
        self.assertTrue(a.add(trial("slower-complete", 1.3, 4)))
        self.assertEqual(len(a.frontier("t")), 2)
        # The result reported to the user must be the correct one.
        self.assertEqual(a.best("t").src, "slower-complete")

    def test_duplicate_source_is_dropped(self):
        a = Archive()
        self.assertTrue(a.add(trial("same", 1.2, 4)))
        self.assertFalse(a.add(trial("same", 1.2, 4)))
        self.assertEqual(len(a.frontier("t")), 1)

    def test_accepted_is_not_evicted_by_a_faster_rejected_trial(self):
        # A 1.20x candidate that fails the CI dominates a 1.06x one that passed;
        # the archive must still remember that 1.06x cleared the gate.
        a = Archive()
        good = trial("good", 1.06, 4)
        fast = trial("fast-but-unproven", 1.20, 4, ok=False)
        a.add(good)
        a.add(fast)
        self.assertEqual([t.src for t in a.frontier("t")], ["fast-but-unproven"])
        self.assertEqual(a.accepted("t").src, "good")

    def test_accepted_is_none_when_only_rejected(self):
        a = Archive()
        a.add(trial("slow", 1.04, 4, ok=False))
        self.assertIsNotNone(a.best("t"))
        self.assertIsNone(a.accepted("t"))

    def test_sourceless_trials_are_kept_apart(self):
        # Resumed trials can have no source; keying them on the empty string
        # would collapse two different rejections into one archive entry.
        a = Archive()
        self.assertTrue(a.add(trial("", 1.6, 2, candidate=1)))
        self.assertFalse(a.add(trial("", 1.6, 2, candidate=1)))  # same identity twice
        self.assertTrue(a.add(trial("", 1.4, 3, candidate=2)))
        self.assertEqual(len(a.frontier("t")), 2)

    def test_uncorrected_candidate_never_enters(self):
        a = Archive()
        self.assertFalse(a.add(trial("wrong-everywhere", 3.0, 0)))
        self.assertIsNone(a.best("t"))

    def test_runtime_failure_with_no_timing_is_ignored(self):
        a = Archive()
        self.assertFalse(a.add(trial("crashed", 0.0, 0)))

    def test_frontier_is_sorted_by_speedup(self):
        # Trade-offs on both axes, so nothing dominates: speed order is b, c, a.
        a = Archive()
        a.add(trial("a", 1.2, 4))
        a.add(trial("b", 1.6, 2))
        a.add(trial("c", 1.4, 3))
        self.assertEqual([t.src for t in a.frontier("t")], ["b", "c", "a"])


if __name__ == "__main__":
    unittest.main()
