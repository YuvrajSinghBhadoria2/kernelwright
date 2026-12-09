import unittest

from kernelwright.stats import bootstrap_ci, decide, stable


class TestDecide(unittest.TestCase):
    def test_consistent_win_passes(self):
        passes, med, lo, hi = decide([1.30] * 5, 1.05)
        self.assertTrue(passes)
        self.assertAlmostEqual(med, 1.30)
        self.assertGreaterEqual(lo, 1.05)

    def test_noisy_pair_is_rejected(self):
        # One fast round and one slow round is not a win, however good the median.
        passes, med, lo, hi = decide([1.02, 1.30, 1.01, 1.28, 1.03], 1.05)
        self.assertFalse(passes)
        self.assertLess(lo, 1.05)

    def test_below_threshold_is_rejected(self):
        passes, *_ = decide([1.03] * 5, 1.05)
        self.assertFalse(passes)

    def test_median_mode_accepts_what_ci_rejects(self):
        # Median is 1.15 but the lower bound is ~0.90: loud bimodal noise.
        rounds = [1.4, 1.4, 1.4, 1.4, 0.9, 0.9, 0.9, 0.9]
        self.assertFalse(decide(rounds, 1.05, require_ci=True)[0])
        passes_med = decide(rounds, 1.05, require_ci=False)[0]
        self.assertTrue(passes_med)


class TestBootstrap(unittest.TestCase):
    def test_interval_brackets_the_sample(self):
        xs = [1.1, 1.2, 1.3, 1.4, 1.5]
        lo, hi = bootstrap_ci(xs)
        self.assertLessEqual(lo, 1.3)
        self.assertGreaterEqual(hi, 1.3)

    def test_constant_sample_is_degenerate(self):
        self.assertEqual(bootstrap_ci([2.0] * 6), (2.0, 2.0))

    def test_empty(self):
        self.assertEqual(bootstrap_ci([]), (0.0, 0.0))


class TestStable(unittest.TestCase):
    def test_tight_timings_are_stable(self):
        self.assertTrue(stable([1.00, 1.01, 1.00, 1.02, 0.99]))

    def test_drifting_timings_are_not(self):
        self.assertFalse(stable([1.0, 1.4, 0.8, 1.5]))

    def test_tiny_kernel_jitter_is_not_drift(self):
        # 18 us kernel: 2 us of event/launch jitter is the instrument, not noise.
        self.assertTrue(stable([0.0179, 0.0181, 0.0184, 0.0186, 0.0205]))

    def test_a_real_degradation_still_fails_on_a_tiny_kernel(self):
        self.assertFalse(stable([0.018, 0.018, 0.030, 0.031, 0.032]))


if __name__ == "__main__":
    unittest.main()
