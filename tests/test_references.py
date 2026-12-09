import unittest

from kernelwright import references
from kernelwright.types import Case


class _StubSpec:
    def __init__(self):
        self.calls = 0

    def make_inputs(self, shape, dtype, device):
        self.calls += 1
        return (f"tensor{shape}",)

    def ref(self, args):
        return args

    def call(self, fn, args):
        return args


class TestInputCache(unittest.TestCase):
    """The bug: outputs() and reference_outputs() each made fresh random inputs.

    Every candidate was then compared against a reference computed on different
    data, so nothing could ever pass — which looks exactly like a bad proposer
    rather than a broken harness.
    """

    def setUp(self):
        self.spec = _StubSpec()
        self._old = references._SPECS.get("demo")
        references._SPECS["demo"] = self.spec

    def tearDown(self):
        if self._old is None:
            references._SPECS.pop("demo", None)
        else:
            references._SPECS["demo"] = self._old

    def test_same_case_returns_the_same_tensors(self):
        cache: dict = {}
        case = Case(shape=(4,))
        first = references.get_inputs("demo", case, "cpu", cache)
        second = references.get_inputs("demo", case, "cpu", cache)
        self.assertIs(first, second)
        self.assertEqual(self.spec.calls, 1)

    def test_different_shapes_get_their_own_tensors(self):
        cache: dict = {}
        references.get_inputs("demo", Case(shape=(4,)), "cpu", cache)
        references.get_inputs("demo", Case(shape=(8,)), "cpu", cache)
        self.assertEqual(self.spec.calls, 2)

    def test_dtype_and_device_are_part_of_the_key(self):
        cache: dict = {}
        references.get_inputs("demo", Case(shape=(4,)), "cpu", cache)
        references.get_inputs("demo", Case(shape=(4,), dtype="float32"), "cpu", cache)
        references.get_inputs("demo", Case(shape=(4,)), "cuda", cache)
        self.assertEqual(self.spec.calls, 3)


if __name__ == "__main__":
    unittest.main()
