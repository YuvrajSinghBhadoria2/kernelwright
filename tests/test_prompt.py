import unittest

from kernelwright.proposer import build_prompt, extract_code
from kernelwright.types import Budget, Case, Task, Trial

TASK = Task(
    id="demo",
    title="Demo kernel",
    entry="demo",
    reference="demo",
    baseline_src="import triton\nimport triton.language as tl\n\n\ndef demo(x):\n    return x\n",
    cases=(Case(shape=(16, 4096), dtype="float16"), Case(shape=(17, 1000), dtype="float16")),
)


class TestBuildPrompt(unittest.TestCase):
    def test_carries_baseline_shapes_and_hardware(self):
        prompt = build_prompt(TASK, [], Budget())
        self.assertIn("sm_75", prompt)
        self.assertIn("No bfloat16", prompt)
        self.assertIn("def demo(x)", prompt)
        self.assertIn("(17, 1000)", prompt)
        self.assertIn("`demo`", prompt)

    def test_asks_for_a_mechanism_not_a_rename(self):
        prompt = build_prompt(TASK, [], Budget())
        self.assertIn("# WHY:", prompt)
        self.assertIn("autotune", prompt)
        self.assertIn("1.00x", prompt)

    def test_autotune_instruction_is_copyable_and_complete(self):
        # The first two runs died on this instruction: the model kept BLOCK= at
        # the call site (Conflicting meta-parameters) and stacked the decorators
        # the wrong way ('function' object has no attribute 'arg_names').
        prompt = build_prompt(TASK, [], Budget())
        self.assertIn("@triton.autotune(", prompt)
        self.assertIn("goes ABOVE `@triton.jit`", prompt)
        self.assertIn('meta["BLOCK"]', prompt)
        self.assertIn("Conflicting meta-parameters", prompt)
        self.assertIn("must NOT pass", prompt)

    def test_prompt_forbids_a_stale_grid_with_autotune(self):
        prompt = build_prompt(TASK, [], Budget())
        self.assertIn("grid MUST read it back from meta", prompt)
        self.assertIn("silently leaves part of", prompt)

    def test_named_shapes_the_candidate_got_wrong(self):
        bad = Trial(
            task_id="demo",
            generation=0,
            candidate=1,
            src="x",
            ok=False,
            error_kind="mismatch",
            error="Mismatched elements: 3 / 3072",
            shapes_passed=1,
            shapes_total=2,
            meta={"shape_ok": [True, False], "shapes": [[16, 4096], [17, 1000]]},
        )
        prompt = build_prompt(TASK, [bad], Budget())
        self.assertIn("wrong on: (17, 1000)", prompt)
        self.assertNotIn("wrong on: (16, 4096)", prompt)

    def test_variants_are_told_to_differ(self):
        prompt = build_prompt(TASK, [], Budget(), variant=1, variants=3)
        self.assertIn("attempt 2 of 3", prompt)
        self.assertNotIn("attempt 2 of 3", build_prompt(TASK, [], Budget()))

    def test_carries_the_verbatim_error(self):
        bad = Trial(
            task_id="demo",
            generation=0,
            candidate=0,
            src="x",
            ok=False,
            error_kind="compile",
            error="CompilationError: shape mismatch at line 12",
            shapes_passed=0,
            shapes_total=2,
        )
        prompt = build_prompt(TASK, [bad], Budget())
        self.assertIn("COMPILE", prompt)
        self.assertIn("shape mismatch at line 12", prompt)

    def test_carries_the_best_accepted_source(self):
        good = Trial(
            task_id="demo",
            generation=1,
            candidate=0,
            src="import triton\n# BEST_MARKER\n",
            ok=True,
            error_kind="ok",
            speedup=1.4,
            shapes_passed=2,
            shapes_total=2,
        )
        prompt = build_prompt(TASK, [good], Budget())
        self.assertIn("Best accepted kernel", prompt)
        self.assertIn("BEST_MARKER", prompt)
        self.assertIn("1.400x", prompt)


class TestExtractCode(unittest.TestCase):
    def test_fenced_block(self):
        text = "here you go\n```python\nimport triton\nx = 1\n```\nthanks"
        self.assertEqual(extract_code(text), "import triton\nx = 1\n")

    def test_unfenced_code(self):
        text = "import triton\nimport triton.language as tl\n"
        self.assertEqual(extract_code(text), text)

    def test_prose_is_rejected(self):
        self.assertIsNone(extract_code("I cannot help with that."))

    def test_longest_block_wins(self):
        text = "```python\nimport triton\n```\n```python\nimport triton\nlonger = True\n```"
        self.assertIn("longer", extract_code(text))


if __name__ == "__main__":
    unittest.main()
