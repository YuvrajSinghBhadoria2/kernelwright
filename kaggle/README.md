# Running kernelwright on free Kaggle

Zero spend, no GPU rental, no API key. The proposer is Qwen2.5-Coder-7B in
4-bit on one T4; the other card is left alone because a single sequence gains
nothing from tensor parallelism.

## What the image actually gives you

Measured on the first run (version 3), not guessed:

```
torch 2.11.0+cu130 · triton 3.6.0
transformers 5.20.2 · accelerate 1.15.0 · bitsandbytes 0.50.2
cuda:0 Tesla T4 14.6 GiB sm_75 cores 40
cuda:1 Tesla T4 14.6 GiB sm_75 cores 40
```

Note `transformers` is 5.x on the image, not 4.4x: the proposer keys off the
major version for `dtype` vs `torch_dtype`. Note also that a "16 GB" T4 reports
14.6 GiB, which is what `torch.cuda` will let you allocate.

## What the free tier actually gives you

| limit | value |
|---|---|
| GPU | 2 × Tesla T4 (16 GiB each, sm_75) |
| Quota | ~30 GPU hours / week, resets Saturday 00:00 UTC |
| Session | 12 h hard cap |
| Disk | 20 GiB `/kaggle/working` |
| CPU / RAM | 4 cores / 29 GiB |
| Gate | phone-verified account required for any accelerator |

Quota is billed on wall-clock time of the session, including idle minutes in an
interactive session (which is killed after ~20 min of inactivity). Never leave
an interactive GPU notebook open while you think.

## One-time setup

1. Verify your phone number on Kaggle (Settings → Phone Verification). Without
   it the accelerator menu is empty.
2. Optional but recommended: add a GitHub token as a Kaggle secret named
   `GH_TOKEN` (Settings → Secrets, scope `repo`). With it, checkpoints are
   committed and pushed every 15 minutes, so a session that dies at hour 12
   loses at most 15 minutes.

## Path A — the UI (three clicks)

1. kaggle.com → **Create → Notebook** → **File → Import Notebook → GitHub** →
   `YuvrajSinghBhadoria2/kernelwright` → `kaggle/kernelwright_t4.ipynb`.
2. Right panel → **Accelerator: GPU T4 x2**, **Internet: On**,
   **Persistence: Files**.
3. **Save Version → Save & Run All (Commit)**, then close the tab. The commit
   keeps running server-side; that is what you are paying quota for.

Do **not** use "Quick Save" / interactive: closing the browser does not stop the
meter, and it stops the run.

## Path B — the CLI

```bash
# edit the id to <your-kaggle-username>/kernelwright-t4 first
kaggle kernels push -p kaggle/
kaggle kernels status yuvrajsinghbhadoria/kernelwright-t4
kaggle kernels output yuvrajsinghbhadoria/kernelwright-t4 -p runs/kaggle
```

`kaggle/kernel-metadata.json` sets `enable_gpu: true` and
`enable_internet: true`, so no clicking.

## Sizing a run

Measured, not estimated: one trial is about **24 seconds** on a single T4 —
roughly 15-20 s of generation (7B in 4-bit, ~600 output tokens) plus 4-6 s of
gating (5 interleaved rounds x 2 arms x 125 ms per shape, plus compile). The
defaults — `GENERATIONS = 8`, `CANDIDATES = 3`, 3 tasks — are 72 trials, which
took **46 minutes** of a 30 h weekly quota (r3). That is cheap enough to iterate
on the prompt several times in one evening.

`MAX_MINUTES = 300` stops *starting* new trials at hour 5 and still writes the
report, so the 12 h cap can never truncate the artifact. A real run has never
approached it; 46 min is the observed figure.

The first ever run should be `GENERATIONS = 1` (~3 min): clone, model load,
Triton path and report, before you trust a longer one.

Model load is the fixed cost: ~2 min per session for 7B in 4-bit, whether you
run 3 trials or 72. Batch your experiments into one session.

## Re-measuring a claim (`AUDIT`)

Set `AUDIT` to a committed candidate's path and the notebook does one thing:
checks the baselines, re-runs the gate on that candidate for 9 interleaved
rounds, writes `AUDIT.md` next to the run, and skips the search.

```python
AUDIT = "checkpoints/kaggle-t4/r3/candidates/softmax_rows/g007c000.py"
AUDIT_ROUNDS = 9
```

That costs about a minute of quota — no proposer is loaded — and it is the
honest way to answer "1.5x on which shape?". r3's answer is
[`checkpoints/kaggle-t4/r3/AUDIT.md`](../checkpoints/kaggle-t4/r3/AUDIT.md):
1.10x at 128x1024, 2.08x at 16x32768, 1.48x at 1024x127. Leave `AUDIT = ""` to
search again.

## Resuming

The durable state is `checkpoints/kaggle-t4/trials.jsonl` (one line per trial)
plus `checkpoints/kaggle-t4/candidates/` (every candidate's source). They are
inside the clone, so a session that can push keeps them on `main`, and the next
session clones, finds the checkpoint and

```python
loop.run(..., out_dir=OUT, resume=True)
```

replays the log, rebuilds the Pareto archive with real sources, and skips every
`(task, generation, candidate)` that already has a verdict. No work is repeated.

**A CLI-pushed kernel cannot push back.** `kaggle_secrets` is not installed in
those images, so the notebook prints `no GH_TOKEN secret; autopush: off` and the
checkpoint stays in `/kaggle/working`. That is not a failure — fetch it and
commit it yourself:

```bash
kaggle kernels output yuvrajsinghbhadoria/kernelwright-t4 -p /tmp/kw
cp -r /tmp/kw/kernelwright/checkpoints/kaggle-t4 checkpoints/
git add checkpoints && git commit -m "checkpoint: t4 session" && git push
```

The next push of the notebook then resumes from that state. In the UI path
(where `kaggle_secrets` does exist) the autopush hook handles it every 15
minutes instead.

## Reading the output

`checkpoints/kaggle-t4/REPORT.md` is the artifact:

- per-task best speedup **with its 95% CI** — the interval is the claim, not the
  point estimate
- rejected candidates by reason (`compile`, `mismatch`, `slow`)
- full source of everything that passed

A task with no accepted candidate is a real result, not a failure of the run.
`mismatch: 4/4` means the model never got the shapes right; `slow` means it was
correct and the CI could not separate it from the baseline.

## Free-tier failure modes to expect

| symptom | cause | fix |
|---|---|---|
| `torch.cuda.is_available() == False` | accelerator not set | Settings → GPU T4 x2 |
| `@jit functions should be defined in a Python file` | a candidate was exec'd from a string | fixed: `import_source()` writes it to `cand_<sha>.py` |
| `pip install bitsandbytes` fails | image drift | it is optional; the proposer falls back to fp16 |
| CUDA OOM while generating | 7B fp16 instead of 4-bit | restart the session; bnb must import first |
| every candidate `mismatch` | model cannot write Triton from scratch | `GENERATIONS` up, `temperature` down, or move to a larger coder model |
| every candidate `slow` | task is already optimal | normal; the gate is doing its job |
| push `rc=128` | token missing or expired | everything still works, checkpoints stay local |
| status `ERROR` within a minute, no log | worker never started | check the quota; `kaggle kernels output` will have no `run.log` |

Two notebooks on one account share the 30 h quota. Run one at a time.
