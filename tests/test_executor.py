import tempfile
import unittest
from pathlib import Path

from kernelwright.executor import CompileError, import_source


class TestImportSource(unittest.TestCase):
    """The bug this pins: Triton refuses @jit defined in a string.

    A candidate exec'd with `exec(compile(src, "<candidate>", "exec"))` raises
    `ValueError: @jit functions should be defined in a Python file`, so every
    candidate on the first real T4 run failed to compile. Importing from a real
    path is the fix, and it is testable without torch.
    """

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def test_imports_the_entry_point_from_a_file(self):
        fn = import_source("def f(x):\n    return x + 1\n", "f", self.dir)
        self.assertEqual(fn(41), 42)
        self.assertEqual(len(list(self.dir.glob("cand_*.py"))), 1)

    def test_the_file_exists_on_disk(self):
        src = "def f():\n    return 1\n"
        import_source(src, "f", self.dir)
        written = next(self.dir.glob("cand_*.py"))
        self.assertEqual(written.read_text(), src)

    def test_same_source_is_not_rewritten(self):
        src = "def f():\n    return 1\n"
        import_source(src, "f", self.dir)
        path = next(self.dir.glob("cand_*.py"))
        before = path.stat().st_mtime_ns
        import_source(src, "f", self.dir)
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_missing_entry_point(self):
        with self.assertRaises(CompileError) as ctx:
            import_source("def g():\n    return 1\n", "f", self.dir)
        self.assertIn("entry point 'f' not defined", str(ctx.exception))

    def test_syntax_error_is_a_compile_error(self):
        with self.assertRaises(CompileError) as ctx:
            import_source("def f(:\n", "f", self.dir)
        self.assertIn("SyntaxError", str(ctx.exception))

    def test_failed_import_is_not_left_in_sys_modules(self):
        import sys

        src = "raise RuntimeError('boom')\n"
        with self.assertRaises(CompileError):
            import_source(src, "f", self.dir)
        self.assertFalse([m for m in sys.modules if m.startswith("kernelwright_cand_")])


if __name__ == "__main__":
    unittest.main()
