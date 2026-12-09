import unittest

from kernelwright.executor import poison


class _StubTorch:
    """Records full_like calls; enough to pin the contract without torch."""

    def __init__(self):
        self.calls = []

    def full_like(self, like, value):
        self.calls.append((like, value))
        return ("buffer", len(self.calls))


class TestPoison(unittest.TestCase):
    """The bug this pins, found in run r4.

    A candidate autotuned BLOCK but kept `cdiv(n, 1024)` for the grid. When the
    tuner picked BLOCK=256 the grid covered a quarter of the tensor, yet the
    candidate passed correctness at 3.04x: torch.empty_like returned a block the
    baseline had just filled with the right answer, so the unwritten span held
    correct values. Filling that block with NaN first makes the hole visible.
    """

    def test_fills_the_same_shape_three_times(self):
        torch = _StubTorch()
        like = object()
        poison(torch, like)
        self.assertEqual(len(torch.calls), 3)
        self.assertTrue(all(c[0] is like for c in torch.calls))

    def test_the_sentinel_is_nan(self):
        torch = _StubTorch()
        poison(torch, object())
        for _, value in torch.calls:
            self.assertNotEqual(value, value)  # NaN is never equal to itself

    def test_count_is_adjustable(self):
        torch = _StubTorch()
        poison(torch, object(), count=1)
        self.assertEqual(len(torch.calls), 1)


if __name__ == "__main__":
    unittest.main()
