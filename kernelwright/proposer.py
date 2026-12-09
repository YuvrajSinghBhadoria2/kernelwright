"""Proposers: the thing that writes the next kernel.

Three backends, one interface:

* ``ScriptedProposer``  - deterministic, used by the tests
* ``LLMProposer``       - any OpenAI-compatible endpoint (vLLM, llama.cpp, API)
* ``TransformersProposer`` - a local model, for Kaggle with no API key

The prompt is the product. It carries the baseline source, the exact shapes,
the hardware ceiling (a T4 is SM 7.5: fp16 only, no bf16/FP8/TMA/cp.async) and
the *verbatim* error from the last attempt, because a compile traceback is the
highest-signal feedback the loop gets.
"""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Protocol, Sequence

from .types import Budget, Task, Trial

MAX_BASELINE_CHARS = 6000
MAX_FEEDBACK_TRIALS = 3

HARDWARE = """\
Target GPU: NVIDIA Tesla T4 (sm_75, Turing). Hard constraints:
- fp16 tensor cores only. No bfloat16, no FP8, no FP4.
- No TMA, no cp.async, no warp specialization, no cluster launch.
- 16 GB VRAM per card, 40 KB shared memory per SM block is the practical ceiling.
- Keep the kernel memory-bound where possible; avoid extra global round-trips."""

RULES = """\
Rules:
- The file starts with these lines, verbatim:
  `import torch`
  `import triton`
  `import triton.language as tl`
- Emit one fenced ```python block and nothing else.
- Keep the entry-point function name and signature exactly as in the baseline.
- The kernel must be correct for every shape listed, including the odd ones.
- Do not special-case a shape with a Python branch unless the branch is exact.
- Start the file with a comment `# WHY: <one sentence>` naming the mechanism you
  changed and the shape you expect it to help.
- Returning the current kernel with renames, reordered expressions or extra
  comments is a failed attempt: the harness measures it at 1.00x and rejects it.
- The launch grid must cover the whole tensor. If BLOCK is a meta-parameter the
  grid MUST read it back from meta (see the autotune template below). A constant
  `cdiv(n, 1024)` next to an autotuned BLOCK is a bug: it silently leaves part of
  the output unwritten when the tuner picks a smaller block, and the run is
  recorded as wrong.

Mechanisms that actually move these kernels on a T4 - pick ONE and commit to it:
- launch geometry: size BLOCK so each thread handles 4-16 elements, and set
  num_warps to 4 or 8. One program per row is often wrong when rows are short.
- autotune. This is the highest-value change and it has exactly one correct
  shape, so copy it exactly:
  ```
  @triton.autotune(
      configs=[triton.Config({"BLOCK": b}, num_warps=w)
               for b in (256, 512, 1024, 2048) for w in (4, 8)],
      key=["n"],
  )
  @triton.jit
  def _kernel_fast(G, U, O, n, BLOCK: tl.constexpr):
      ...
  ```
  `@triton.autotune` goes ABOVE `@triton.jit`, never below it and never as
  `triton.jit(...).autotune(...)`. Because BLOCK is now a meta-parameter, the
  call site must NOT pass `BLOCK=` or `num_warps=`:
  `_kernel_fast[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n)`
  Passing BLOCK as well raises `Conflicting meta-parameters: BLOCK`.
- grid shape: when the row count is small the grid under-fills the 40 SMs; make
  the grid 1-D over the whole tensor instead of one program per row.
- memory traffic: remove a second pass over the data, or drop an fp32 upcast
  that forces an extra temporary.
- vectorisation: load several contiguous elements per thread (BLOCK = 4 *
  threads) so loads coalesce into 128-bit transactions."""


def build_prompt(
    task: Task,
    history: Sequence[Trial],
    budget: Budget,
    variant: int = 0,
    variants: int = 1,
) -> str:
    shapes = "\n".join(
        f"  - shape={tuple(c.shape)} dtype={c.dtype} atol={c.atol} rtol={c.rtol}"
        for c in task.cases
    )
    parts = [
        f"You are optimising a Triton kernel: {task.title}.",
        HARDWARE,
        f"Entry point: `{task.entry}`",
        "Shapes that must all be correct:",
        shapes,
        "Current kernel:",
        f"```python\n{task.baseline_src[:MAX_BASELINE_CHARS]}\n```",
    ]

    if history:
        parts.append("Attempts so far (most recent last):")
        for t in list(history)[-MAX_FEEDBACK_TRIALS:]:
            verdict = "ACCEPTED" if t.ok else t.error_kind.upper()
            detail = t.error.strip().splitlines()[0][:300] if t.error else ""
            parts.append(
                f"  - candidate {t.candidate}, gen {t.generation}: {verdict}"
                f" speedup={t.speedup:.3f} correct={t.shapes_passed}/{t.shapes_total}"
                + (f" :: {detail}" if detail else "")
            )
            shape_ok = t.meta.get("shape_ok") or []
            shapes = t.meta.get("shapes") or []
            failed = [str(tuple(s)) for s, ok in zip(shapes, shape_ok) if not ok]
            if shape_ok and failed and not all(shape_ok):
                parts.append(f"    wrong on: {', '.join(failed)}")
                parts.append(
                    "    the shapes that passed are not the problem: fix the mask, "
                    "the last partial block, or the non-power-of-two width "
                    "for the shapes listed above"
                )
        best = max((t for t in history if t.ok), key=lambda t: t.speedup, default=None)
        if best is not None:
            parts.append(
                f"Best accepted kernel so far ({best.speedup:.3f}x). Build on it:"
            )
            parts.append(f"```python\n{best.src[:MAX_BASELINE_CHARS]}\n```")

    parts.append(
        f"Produce a kernel that is correct on every shape and at least "
        f"{budget.min_speedup:.2f}x faster than the current one."
    )
    if variants > 1:
        parts.append(
            f"This is attempt {variant + 1} of {variants}. Use a mechanism the "
            f"previous attempts in this generation did not use."
        )
    parts.append(RULES)
    return "\n\n".join(parts)


_CODE_BLOCK = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.S)


def extract_code(text: str) -> str | None:
    blocks = _CODE_BLOCK.findall(text)
    if blocks:
        code = max(blocks, key=len)
    else:
        code = text
    if "import triton" not in code and "triton.jit" not in code:
        return None
    return code.strip() + "\n"


class Proposer(Protocol):
    name: str

    def propose(self, task: Task, history: Sequence[Trial], k: int, budget: Budget) -> list[str]: ...


class ScriptedProposer:
    """Returns pre-written sources in order. Used by tests and `--dry-run`."""

    name = "scripted"

    def __init__(self, script: dict[str, list[str]]) -> None:
        self._script = {k: list(v) for k, v in script.items()}

    def propose(self, task: Task, history: Sequence[Trial], k: int, budget: Budget) -> list[str]:
        queue = self._script.get(task.id, [])
        out = []
        while queue and len(out) < k:
            out.append(queue.pop(0))
        return out


class LLMProposer:
    """Any OpenAI-compatible /chat/completions endpoint."""

    name = "llm"

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        api_key: str = "none",
        temperature: float = 0.8,
        max_tokens: int = 1800,
        timeout: int = 180,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def _one(self, prompt: str, seed: int) -> str | None:
        body = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "top_p": 0.95,
                "max_tokens": self.max_tokens,
                "seed": seed,
            }
        ).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                payload = json.loads(resp.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return None
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError):
            return None
        return extract_code(text)

    def propose(self, task: Task, history: Sequence[Trial], k: int, budget: Budget) -> list[str]:
        out = []
        for i in range(k):
            prompt = build_prompt(task, history, budget, variant=i, variants=k)
            code = self._one(prompt, seed=budget.seed + i)
            if code:
                out.append(code)
        return out


class TransformersProposer:
    """A local model through transformers. No API key, no server.

    Sized for one Kaggle T4: 4-bit if bitsandbytes is importable, else fp16.
    """

    name = "transformers"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        temperature: float = 0.8,
        max_new_tokens: int = 2200,
        device: str | None = None,
    ) -> None:
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        # A single 7B sequence gains nothing from two T4s: sharding only adds
        # cross-device copies per token. Pin to one card when told to.
        kwargs: dict = {"device_map": {"": device} if device else "auto"}
        try:
            try:
                from transformers import BitsAndBytesConfig
            except ImportError:  # moved in some 5.x builds
                from transformers.utils.quantization_config import BitsAndBytesConfig

            # A T4 is SM 7.5: fp16 only, so the compute dtype is explicit. bf16
            # here either fails the kernel or is silently emulated and slow.
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
        except Exception:  # noqa: BLE001
            # Fall back to a plain fp16 load. `dtype` replaced `torch_dtype` in
            # transformers 5; leaving both out would load the config's bf16.
            major = int(transformers.__version__.split(".")[0])
            kwargs["dtype" if major >= 5 else "torch_dtype"] = torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)

    def propose(self, task: Task, history: Sequence[Trial], k: int, budget: Budget) -> list[str]:
        import torch

        messages = [{"role": "user", "content": ""}]
        out: list[str] = []
        for i in range(k):
            prompt = build_prompt(task, history, budget, variant=i, variants=k)
            messages[0]["content"] = prompt
            text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            ids = self.tok(text, return_tensors="pt").to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **ids,
                    do_sample=True,
                    temperature=self.temperature,
                    top_p=0.95,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tok.eos_token_id,
                )
            reply = self.tok.decode(gen[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
            code = extract_code(reply)
            if code:
                out.append(code)
        return out
