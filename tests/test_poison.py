import unittest

from kernelwright.executor import poisoned_allocation


class _StubTensor:
    def __init__(self, floating=True):
        self.floating = floating
        self.filled = None

    def is_floating_point(self):
        return self.floating

    def fill_(self, value):
        self.filled = value


class _StubTorch:
    """Enough of torch to pin the contract, without importing it.

    empty_like stands in for the candidate's ``out = torch.empty_like(g)``.
    """

    def __init__(self, floating=True):
        self.floating = floating
        self.allocated = []

    def empty_like(self, like, **kwargs):
        out = _StubTensor(self.floating)
        self.allocated.append(out)
        return out

    def empty(self, *size, **kwargs):
        out = _StubTensor(self.floating)
        self.allocated.append(out)
        return out

    def empty_strided(self, size, stride, **kwargs):
        out = _StubTensor(self.floating)
        self.allocated.append(out)
        return out


class TestPoisonedAllocation(unittest.TestCase):
    """The second version of the false-pass guard, after the first one failed.

    r4's first guard pre-filled free blocks and trusted the caching allocator to
    reuse them. The v10 audit re-scored the quarter-coverage kernel at 3.01x
    with a passing check, so the reuse assumption was wrong. This pins the
    behaviour that works: whatever the candidate allocates is already NaN.
    """

    def test_allocations_inside_the_context_are_nan_filled(self):
        torch = _StubTorch()
        with poisoned_allocation(torch):
            out = torch.empty_like(object())
        self.assertNotEqual(out.filled, out.filled)  # NaN is never equal to itself

    def test_integer_buffers_get_zero_not_nan(self):
        torch = _StubTorch(floating=False)
        with poisoned_allocation(torch):
            out = torch.empty_like(object())
        self.assertEqual(out.filled, 0)

    def test_every_allocation_entry_point_is_covered(self):
        torch = _StubTorch()
        with poisoned_allocation(torch):
            torch.empty(4)
            torch.empty_like(object())
            torch.empty_strided((2, 2), (2, 1))
        self.assertEqual(len(torch.allocated), 3)
        for out in torch.allocated:
            self.assertNotEqual(out.filled, out.filled)

    def test_the_originals_are_restored_afterwards(self):
        torch = _StubTorch()
        before = torch.empty_like
        with poisoned_allocation(torch):
            self.assertIsNot(torch.empty_like, before)
        self.assertEqual(torch.empty_like.__name__, before.__name__)

    def test_a_raising_candidate_still_restores_torch(self):
        torch = _StubTorch()
        before = torch.empty_like
        with self.assertRaises(RuntimeError):
            with poisoned_allocation(torch):
                raise RuntimeError("kernel blew up")
        self.assertEqual(torch.empty_like.__name__, before.__name__)


if __name__ == "__main__":
    unittest.main()
