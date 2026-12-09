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

The notebook defaults to `GENERATIONS = 6`, `CANDIDATES = 2`, i.e. 36 trials
over 3 tasks. Generation is the expensive half: ~90 s per candidate on a T4 in
4-bit, plus ~15 s to gate each candidate. Expect roughly 3.5–4 h.

Start with `GENERATIONS = 1` on the first ever run (~15 min). It proves the
clone, the model load, the Triton path and the push before you spend a third of
the weekly quota on an infrastructure bug.

`MAX_MINUTES = 480` stops *starting* new trials at hour 8 and still writes the
report, so the 12 h cap can never truncate the artifact.

## Resuming

The durable state is `checkpoints/kaggle-t4/trials.jsonl`, one line per trial.
It is inside the clone, so it is committed and pushed like any other file. A new
session clones the repo, finds the checkpoint, and

```python
loop.run(..., out_dir=OUT, resume=True)
```

replays the log, rebuilds the Pareto archive, and skips every
`(task, generation, candidate)` that already has a verdict. No work is repeated.

If a session dies before the 15-minute push, the file is still on the Kaggle
filesystem and is part of the saved notebook output; download it from the
notebook's Output tab and drop it back into `checkpoints/kaggle-t4/`.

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
