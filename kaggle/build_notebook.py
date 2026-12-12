"""Generate kaggle/kernelwright_t4.ipynb.

The notebook is a build artifact: edit this file, not the JSON. That keeps the
notebook reviewable in a diff and stops it from drifting away from the CLI it
drives.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent

MD = "markdown"
CODE = "code"


def cell(kind: str, src: str) -> dict:
    return {
        "cell_type": kind,
        "metadata": {},
        "source": src.strip("\n").splitlines(keepends=True),
        **({"outputs": [], "execution_count": None} if kind == CODE else {}),
    }


CELLS = [
    cell(
        CODE,
        """
# Kaggle keeps the run log in a tab that disappears with the session, and the
# CLI cannot read cell outputs back. Tee everything to a file in /kaggle/working
# so a failure can still be downloaded afterwards with `kaggle kernels output`.
import pathlib, sys, traceback

_LOG = pathlib.Path("/kaggle/working/run.log")
_LOG.parent.mkdir(parents=True, exist_ok=True)
_fh = _LOG.open("a", buffering=1)


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


sys.stdout = _Tee(sys.stdout, _fh)
sys.stderr = _Tee(sys.stderr, _fh)
print(f"log -> {_LOG}")
""",
    ),
    cell(
        MD,
        """
# kernelwright on a free T4

Evolutionary Triton kernel search, gated by a bootstrap CI on interleaved A/B
timings.

**Settings before you run (in the right-hand panel):**

| setting | value |
|---|---|
| Accelerator | `GPU T4 x2` |
| Internet | `On` |
| Persistence | `Files` (needs no input dataset) |
| Secrets | optional `GH_TOKEN` (a GitHub token with `repo` scope) |

Then use **Save & Run All (Commit)**, not a live session: a commit keeps
running with the browser closed, and the free tier only bills while it does.

Everything durable is written to `checkpoints/kaggle-t4/` inside the clone and
pushed to GitHub every 15 minutes, so a session that is killed at hour 12 loses
at most 15 minutes of work. The next session re-clones, finds the checkpoint and
`--resume` picks up where it stopped.
""",
    ),
    cell(
        CODE,
        """
import os, subprocess, sys, time, pathlib

REPO = "https://github.com/YuvrajSinghBhadoria2/kernelwright.git"
ROOT = pathlib.Path("/kaggle/working/kernelwright")

# Measured on a T4: ~24 s per trial (7B in 4-bit, ~600 output tokens), so
# 8 x 3 x 3 tasks is ~70 trials, roughly 30-45 min of a 30 h weekly quota.
# Use 1 for a plumbing check.
TASK_IDS: list[str] = []          # [] = every task
GENERATIONS = 8
CANDIDATES = 3
ROUNDS = 5
MIN_SPEEDUP = 1.05
MAX_MINUTES = 300                 # stop starting trials well inside the 12 h cap
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
SUBTITLE = "Qwen2.5-Coder-7B-Instruct 4-bit · 1× Tesla T4 · free Kaggle tier"
# A run directory per proposer revision: r1 was the first prompt (4 trials, 0
# accepted). Bump this whenever the prompt changes, or `--resume` will skip the
# indices the old prompt already used.
RUN = "r4"

# Candidates to re-measure instead of searching. Each entry's verdict is
# written next to its run as AUDIT.md + audit.json, and that run's figures are
# redrawn from the fresh measurement. Empty means run the search loop.
#
# One queue wait, two questions: does the r3 softmax win survive the harness
# change, and does the r4 stale-grid kernel still pass after allocations are
# poisoned? (Spoiler from v12: yes, because its autotuner picked a block that
# covered the whole tensor. GUARD below is the clean test.)
AUDITS = [
    "checkpoints/kaggle-t4/r4/candidates/silu_mul/g004c002.py",
    "checkpoints/kaggle-t4/r3/candidates/softmax_rows/g007c000.py",
]
AUDIT_ROUNDS = 9

# Run the guard proof: an empty kernel through the same trial code, guarded and
# unguarded. Cheap (it fails correctness immediately) and independent of any
# artifact's luck with the autotuner.
GUARD = True


def sh(*cmd, **kw):
    print("$", " ".join(map(str, cmd)), flush=True)
    return subprocess.run(cmd, check=True, text=True, **kw)


if (ROOT / ".git").exists():
    # A previous session may have committed a checkpoint it could not push;
    # a refused fast-forward must not kill the run, resume handles it.
    r = subprocess.run(["git", "-C", str(ROOT), "pull", "--ff-only"],
                       text=True, capture_output=True)
    print("pull rc:", r.returncode, r.stdout.strip()[-200:], r.stderr.strip()[-200:])
else:
    sh("git", "clone", "--depth", "80", REPO, str(ROOT))
print("head:", subprocess.run(["git", "-C", str(ROOT), "log", "-1", "--oneline"],
                              capture_output=True, text=True).stdout.strip())
""",
    ),
    cell(
        CODE,
        """
# torch and triton ship with the Kaggle image, and so do transformers and
# accelerate. Only bitsandbytes is upgraded: pulling transformers 5.x into an
# image built around 4.4x is an untested cliff, and nothing here needs it.
sh(sys.executable, "-m", "pip", "install", "-q", "-U", "bitsandbytes")

import torch
import triton

try:
    import accelerate, transformers

    print("transformers", transformers.__version__, "· accelerate", accelerate.__version__)
except Exception as exc:  # noqa: BLE001
    print("transformers/accelerate missing:", exc)
try:
    import bitsandbytes as bnb

    print("bitsandbytes", bnb.__version__)
except Exception as exc:  # noqa: BLE001
    print("bitsandbytes missing -> proposer falls back to fp16 (slow but valid):", exc)

print("torch", torch.__version__, "· triton", triton.__version__)
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"cuda:{i}", p.name, f"{p.total_memory / 2**30:.1f} GiB",
          f"sm_{p.major}{p.minor}", "cores", p.multi_processor_count)
assert torch.cuda.is_available(), "no GPU: set Accelerator = GPU T4 x2"
""",
    ),
    cell(
        MD,
        """
## 1. Smoke the baselines first

A candidate can only be judged against a baseline that compiles, is numerically
correct on every shape, and times stably. This is 30 seconds of checks that
decide whether the next four hours mean anything.
""",
    ),
    cell(
        CODE,
        """
sys.path.insert(0, str(ROOT))

from kernelwright import smoke
from kernelwright.executor import TritonExecutor
from kernelwright.tasks import load_tasks
from kernelwright.types import Budget

tasks = load_tasks(ROOT / "tasks", TASK_IDS or None)
rows = smoke.run(TritonExecutor(), tasks, Budget())
print(smoke.to_markdown(rows))

usable = [t for t in tasks if any(r.task_id == t.id and r.ok for r in rows)]
print(f"\\n{len(usable)}/{len(tasks)} usable: {[t.id for t in usable]}")
if not usable:
    raise SystemExit("no usable baseline; fix tasks/ before spending GPU hours")
""",
    ),
    cell(
        MD,
        """
## 2. Optionally re-measure a claimed win

Leave `AUDITS = []` to search. Each entry is a committed candidate to check
against the same baseline and the same gate, 9 interleaved rounds, then the
per-shape table. This is the cheap run — no model load — and it writes
`AUDIT.md` + `audit.json` next to each run.
""",
    ),
    cell(
        CODE,
        """
audited = False
audit_verdicts = {}

if AUDITS:
    import json

    from kernelwright import audit as audit_mod
    from kernelwright import figures as figures_mod

    executor = TritonExecutor()
    abudget = Budget(bench_rounds=AUDIT_ROUNDS, min_speedup=MIN_SPEEDUP)
    for path in AUDITS:
        src = ROOT / path
        task_id = src.parent.name
        task = next(t for t in tasks if t.id == task_id)
        trial = audit_mod.audit(executor, task, src, abudget)
        text = audit_mod.to_markdown(trial, task, abudget)
        print(text)

        run_dir = src.parents[2]
        (run_dir / "AUDIT.md").write_text(text)
        data = audit_mod.to_json(trial, task, src, abudget)
        (run_dir / "audit.json").write_text(json.dumps(data, indent=1) + "\\n")
        audit_verdicts[src.name] = data["verdict"]
        print("wrote", run_dir / "AUDIT.md", "and", run_dir / "audit.json")

        # Re-draw the run's figures so the audit plate uses this re-measurement.
        try:
            for png in figures_mod.write_run(run_dir, subtitle=SUBTITLE):
                print("figure:", png)
            outdir = pathlib.Path("/kaggle/working/figures")
            outdir.mkdir(parents=True, exist_ok=True)
            for png in (run_dir / "figures").glob("*.png"):
                (outdir / png.name).write_bytes(png.read_bytes())
        except Exception as exc:  # noqa: BLE001
            print("figures skipped:", type(exc).__name__, exc)
        audited = True

    print("audit verdicts:", audit_verdicts)
""",
    ),
    cell(
        MD,
        """
## 3. Prove the guard, not the artifact

The r4 kernel is not a clean test of the false-pass guard: whether it writes the
whole tensor depends on which autotune config wins, and on the T4 the tuner
picked one that covered it. An artifact that happened to behave proves nothing.

This instead runs a kernel that allocates its output and writes nothing, twice:
once with allocations poisoned (what ships) and once with the old allocator
behaviour. The guarded arm must reject it on every shape. The unguarded arm is
the control, recorded exactly as the machine measured it.
""",
    ),
    cell(
        CODE,
        """
guarded = False
guard_report = {}

if GUARD:
    import json

    from kernelwright import guard as guard_mod

    executor = TritonExecutor()
    gbudget = Budget(bench_rounds=1, min_speedup=MIN_SPEEDUP)
    reports = []
    for task in tasks:
        report = guard_mod.check(executor, task, gbudget)
        reports.append(report)
        print(guard_mod.to_markdown(report))

    guard_report = {
        "tasks": reports,
        "holds": all(r["holds"] for r in reports),
    }
    out = pathlib.Path("checkpoints/kaggle-t4/guard.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(guard_report, indent=1) + "\\n")

    md = "# The guard, proven on a kernel that writes nothing\\n\\n"
    md += "\\n\\n".join(guard_mod.to_markdown(r).replace("# guard:", "## guard:", 1)
                            for r in reports)
    (out.parent / "GUARD.md").write_text(md)
    print("guard holds on every task:", guard_report["holds"])
    print("wrote", out, "and", out.parent / "GUARD.md")
    guarded = True
""",
    ),
    cell(
        MD,
        """
## 4. Run the loop

The model is pinned to one card: a single 7B sequence gains nothing from two T4s.
The autopush hook commits the checkpoint every 15 minutes and never lets a failed
push kill the run.
""",
    ),
    cell(
        CODE,
        """
import base64, json

from kernelwright import loop, report
from kernelwright.proposer import TransformersProposer

OUT = ROOT / "checkpoints" / "kaggle-t4" / RUN
OUT.mkdir(parents=True, exist_ok=True)

token = None
try:
    from kaggle_secrets import UserSecretClient
    token = UserSecretClient().get_secret("GH_TOKEN") or None
except Exception as exc:  # noqa: BLE001
    print("no GH_TOKEN secret; checkpoints stay in /kaggle/working only:", type(exc).__name__)
print("autopush:", "on" if token else "off")


def git(*args, capture=True):
    return subprocess.run(["git", "-C", str(ROOT), *args],
                          capture_output=capture, text=True)


if token:
    git("config", "user.name", "kernelwright notebook")
    git("config", "user.email", "yuvrajsinghbhado2030@gmail.com")


def push(message: str):
    \"\"\"Commit + push without ever writing the token to disk.\"\"\"
    if not token:
        return
    git("add", "checkpoints")
    if git("diff", "--cached", "--quiet").returncode == 0:
        return
    git("commit", "-q", "-m", message)
    header = "http.extraheader=AUTHORIZATION: basic " + base64.b64encode(
        f"x-access-token:{token}".encode()
    ).decode()
    r = git("-c", header, "push", "-q", "origin", "HEAD:main")
    print(f"[push] {message!r} -> rc={r.returncode}", flush=True)


last_push = [0.0]
summary_holder: list = []   # every trial, so the push message can say how many


def autopush(trial):
    summary_holder.append(trial)
    if not token or time.time() - last_push[0] < 900:
        return
    last_push[0] = time.time()
    push(
        f"checkpoint: {len(summary_holder)} trials, "
        f"last {trial.task_id} g{trial.generation}c{trial.candidate}"
    )


# filled above by the hook
if audited or guarded:
    if audited:
        print("AUDIT was set: baseline was checked and the listed candidates re-measured.")
    if guarded:
        print("GUARD was set: the empty-kernel proof ran on every task.")
    print("Clear AUDITS and GUARD to run the search loop.")
else:
    device = "cuda:0" if torch.cuda.device_count() > 1 else None
    proposer = TransformersProposer(model_id=MODEL, device=device)

    budget = Budget(
        max_generations=GENERATIONS,
        candidates_per_generation=CANDIDATES,
        bench_rounds=ROUNDS,
        min_speedup=MIN_SPEEDUP,
        max_minutes=MAX_MINUTES,
    )

    summary = loop.run(
        usable,
        TritonExecutor(),
        proposer,
        budget,
        OUT,
        resume=True,
        on_trial=autopush,
    )
    path = report.write(summary, OUT)
    push("checkpoint: end of session")
    print(path.read_text()[:4000])

    # Figures are part of the result, drawn in the same session that produced
    # the numbers. A plotting failure must never cost a finished run, so it is
    # reported and skipped; copy them out for `kaggle kernels output` too.
    try:
        from kernelwright import figures

        for png in figures.write_run(OUT, subtitle=SUBTITLE):
            print("figure:", png)
        shutil_copy = pathlib.Path("/kaggle/working/figures")
        shutil_copy.mkdir(parents=True, exist_ok=True)
        for png in (OUT / "figures").glob("*.png"):
            (shutil_copy / png.name).write_bytes(png.read_bytes())
    except Exception as exc:  # noqa: BLE001
        print("figures skipped:", type(exc).__name__, exc)
""",
    ),
    cell(
        MD,
        """
## 5. Read the result

`checkpoints/kaggle-t4/REPORT.md` is the artifact: per-task best speedup with
its 95% CI, how many candidates were rejected and why, and the full source of
every accepted kernel. `trials.jsonl` has one line per trial and is what
`--resume` reads.

If a task produced nothing, that is the result. The rejection reason is in the
table — `mismatch: 4/4` means the model never got the shapes right;
`slow` means it was correct but not faster than the baseline once the CI is
accounted for.
""",
    ),
]

NOTEBOOK = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "kaggle": {
            "accelerator": "gpu",
            "isInternetEnabled": True,
            "isGpuEnabled": True,
            "language": "python",
            "sourceType": "notebook",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

if __name__ == "__main__":
    out = HERE / "kernelwright_t4.ipynb"
    out.write_text(json.dumps(NOTEBOOK, indent=1, ensure_ascii=False) + "\n")
    print(f"wrote {out} ({len(CELLS)} cells)")
