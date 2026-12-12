# kernelwright

An evolutionary loop that rewrites Triton kernels from the inference stack and
keeps only the ones that are **correct on every shape and measurably faster** —
with the statistics to prove it.

Not a prompt-engineering demo. The hard part is the gate: a candidate ships only
when the *lower* bound of a bootstrap 95% CI on its interleaved A/B speedup
clears the bar, so thermal drift on a shared GPU cannot manufacture a win.

## Status

It runs end-to-end on a free Kaggle T4: 72 candidates, 8 generations, 3 kernels,
46 minutes, $0. Results below are from
[`checkpoints/kaggle-t4/r3`](checkpoints/kaggle-t4/r3/REPORT.md), which holds the
log, every candidate's source and the verdict for each.

## Results

Proposer: Qwen2.5-Coder-7B-Instruct, 4-bit, one Tesla T4 (sm_75). Bar: 1.05x.

| task | best | 95% CI | verdict |
|---|---|---|---|
| `softmax_rows` — 128x1024, 16x32768, 1024x127 | **1.54x** | 1.07 – 2.07 | accepted |
| `silu_mul` — 1M, 11008, 14336 elements | 1.046x | 1.03 – 1.10 | rejected: lower bound 1.03 < 1.05 |
| `rmsnorm` — 16x4096, 1x3072, 17x1000, 128x8192 | – | – | no candidate was correct on all four shapes |

The pooled 1.54× is not uniform, and the report says so. Re-measuring the
accepted source on its own (`kernelwright audit`, 9 rounds, committed as
[`r3/AUDIT.md`](checkpoints/kaggle-t4/r3/AUDIT.md)) gives 1.50× pooled
(CI 1.10–2.07) with this split:

| shape | baseline | speedup | 95% CI |
|---|---|---|---|
| 16 × 32768 | 51.2 µs | **2.08x** | 2.08 – 2.08 |
| 1024 × 127 | 15.3 µs | 1.50x | 1.48 – 1.51 |
| 128 × 1024 | 7.1 µs | 1.08x | 1.06 – 1.10 |

The win is the wide row, where a bigger block really does cut the number of
chunked passes. On a 1024×127 row it is 1.5×; on the small 128×1024 row it is a
real 1.08× but on its own that row would not clear the bar. Any claim of "1.5×
faster softmax" without that table would be the sort of thing this project
exists to avoid — and the lower CI bound, not the median, is what the gate
reads: 1.10 > 1.05, and it was 1.12 on the first audit.

![r3 per-shape audit](checkpoints/kaggle-t4/figures/01_per_shape_audit.png)

Figures are written by the run that produced the numbers
(`kernelwright/figures.py`): the audit plate above (pooled median, then every
shape's interval and latency), the search trajectory, the three tasks against
the same gate, and every run's outcome —
[`01`](checkpoints/kaggle-t4/figures/01_per_shape_audit.png),
[`02`](checkpoints/kaggle-t4/figures/02_evolution_trajectory.png),
[`03`](checkpoints/kaggle-t4/figures/03_task_gate_comparison.png),
[`04`](checkpoints/kaggle-t4/figures/04_run_ablation_funnel.png). Runs with no
winner are drawn too; the miss is the result.

One run had to withhold a number: `r4/invalid.json` lists two per-shape timings
that were real measurements of memory a kernel never wrote (the stale-grid bug
below). Those rows never enter the pooled median the figures draw, and the
audit plate is a separate re-measurement rather than a replot of the search.
A pipeline that could quietly keep a bad number would undo the point of the gate.

What that run actually showed, which is more interesting than the number:

- **The model's stated reason was wrong; its diff was right.** All four accepted
  kernels are the baseline plus `@triton.autotune` over `(BLOCK, num_warps)`.
  Their `# WHY:` comments claim 1-D grids and vectorisation, which is not what
  the code does. The gate never reads the comment: it measured the autotuned
  kernel at 1.54x, and that claim survives while the prose does not.
- **The gate rejected a real 4.6% win.** `silu_mul`'s best correct kernel is
  genuinely faster at the median and still loses: its CI dips to 1.026. A
  threshold check would have shipped it. This is the difference the project is
  about.
- **A 7B is not a kernel author.** 50 of 72 candidates were wrong on some shape,
  15 were correct but not faster, 3 did not compile. A fourth run targeted the
  two tasks that had never won (`r4`, 48 candidates, 24 min): 0 accepted, and
  `rmsnorm` was wrong on *every* shape in all 24 attempts. `silu_mul` clustered at
  1.00× on 11008 elements and 1.02–1.10× on 1M — the memory-bandwidth roof, not
  a search problem. All four runs are kept: [`r1`](checkpoints/kaggle-t4/r1),
  [`r2`](checkpoints/kaggle-t4/r2), [`r3`](checkpoints/kaggle-t4/r3),
  [`r4`](checkpoints/kaggle-t4/r4).
- **The harness accepted a kernel that never wrote its output.** In `r4` two
  candidates scored 3.06× on the 1M shape. They autotune `BLOCK` but keep
  `cdiv(n, 1024)` for the grid, so when the tuner picks 256 only a quarter of the
  tensor is written — and `torch.empty_like` returned a block the baseline had
  just filled with the right answer.

  The first fix pre-filled free blocks with NaN and trusted the caching
  allocator to hand one to the candidate. An audit on the T4 returned **3.01×
  again with a passing correctness check**
  ([`r4/AUDIT-poison-reuse.md`](checkpoints/kaggle-t4/r4/AUDIT-poison-reuse.md)),
  so the reuse assumption was wrong.

  The second fix poisons the allocation itself (`poisoned_allocation` in
  `executor.py`): `torch.empty` / `empty_like` / `empty_strided` are NaN-filled
  for the duration of the candidate call. Re-running the same r4 kernel under it
  (`r4/AUDIT.md`) returns **PASSED correctness, 2.93× on 1M, pooled 1.074×
  (CI 1.039–2.894)** — rejected by the gate, but not because the guard caught a
  hole. On that run the autotuner chose a block that covered the whole tensor,
  so the kernel genuinely was ~2.9× faster on one shape and 1.01–1.07× on the
  other two. Its real defect is that coverage depends on a timing race inside
  autotune: the same source can be correct or write a quarter of the tensor
  depending on which config wins. That is a reproducibility bug the gate cannot
  fix, only expose as a row that fails the pooled bar.

  So the guard is not proved by an artifact that happened to behave. It is
  proved by a kernel that allocates its output and writes nothing, run through
  the same trial code twice (`kernelwright/guard.py`, executed on the T4 in the
  same session as the audits). Under poisoning the empty kernel is rejected on
  **every** shape — 0/4, 0/3, 0/3 — with `non-finite output`. The unguarded
  control is the interesting half: the same empty kernel passed **1 of 3**
  `softmax_rows` shapes before failing the next one, because one shape's
  recycled block happened to still hold the baseline's answer. That is the
  false pass, reproduced, and it is a coin flip rather than a rule — which is
  exactly why a guard has to be tested with a kernel that is known-wrong.
  Results:
  [`guard.json`](checkpoints/kaggle-t4/guard.json) and
  [`GUARD.md`](checkpoints/kaggle-t4/GUARD.md). The gate is only as good as what
  feeds it, and the audit is how a claim earns the word "measured".

## Design

```
tasks/*.json ──> proposer ──> candidate source
                    ^                │
                    │                v
                 feedback      compile ──> correctness (torch reference, all shapes)
                    ^                │
                    │                v
                 archive <──── interleaved A/B timing ──> bootstrap CI ──> ship/reject
```

- **Correctness first.** Every candidate is compared against a torch reference on
  several shapes, including odd ones. A fast kernel that is wrong on `rows=17` is
  not a win. Outputs and reference are computed on the *same* input tensors.
- **Paired timing.** Rounds alternate candidate/baseline so a clock change hits
  both arms equally, and the verdict is taken over *all* shapes and rounds
  pooled, so a win on one shape cannot carry a loss on another.
- **Pooled verdict, per-shape evidence.** The gate pools every shape and round,
  so a win on the easy shape cannot carry the rest, and the report carries the
  per-shape series so a reader can see what carries the pooled number. `audit`
  re-measures a shipped candidate from its committed source.
- **Pareto archive.** Keeps fast-but-partial candidates as parents without ever
  returning them as results. Passing the gate is tracked separately, because a
  faster rejected candidate can dominate an accepted one off the frontier.
- **Reproducible.** Every trial logs its source hash, per-shape results, timings
  and the reason it was rejected; every candidate's source is kept on disk.
  `--resume` replays the log and skips what already has a verdict.
- **Host-agnostic.** The loop never imports torch. It talks to an `Executor`
  protocol, so the whole search is exercised on CPU against a fake executor and
  runs unchanged on GPU against Triton.

## Run

```bash
# CPU end-to-end, no GPU, exercises every gate (compile / mismatch / slow / accept)
python -m kernelwright.cli run --tasks tasks --out runs/dev --dry-run

# are the baselines worth optimising at all? 30 seconds, run this first
python -m kernelwright.cli smoke --tasks tasks
```

On a GPU:

```bash
python -m kernelwright.cli run --tasks tasks --out checkpoints/kaggle-t4/r4 \
  --proposer transformers --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --device cuda:0 --generations 8 --candidates 3 --max-minutes 300 --resume
```

`--max-minutes` stops starting new trials well before a host kills the session,
so the report is always written. `--resume` replays `trials.jsonl` and skips
everything that already has a verdict.

To check a claim rather than make one:

```bash
python -m kernelwright.cli audit --tasks tasks --task softmax_rows \
  --src checkpoints/kaggle-t4/r3/candidates/softmax_rows/g007c000.py --rounds 9 --save
```

It re-compiles the committed source, runs the same gate against the same
baseline, prints the per-shape table, writes `AUDIT.md` + `audit.json` into the
run, and exits non-zero if the win no longer clears the bar.

Figures are written by `run` automatically. For a finished run:

```bash
python -m kernelwright.cli figures --run checkpoints/kaggle-t4/r3
python -m kernelwright.cli figures --base checkpoints/kaggle-t4   # all runs, one chart
```

## Free GPU

[`kaggle/`](kaggle/) holds a notebook and a runbook for running the whole loop on
Kaggle's free `GPU T4 x2` tier — no rental, no API key, ~24 s per trial
measured. See [`kaggle/README.md`](kaggle/README.md).

## Tests

```bash
python -m unittest discover -s tests -t .
```

56 tests, pure Python: no torch, no GPU. The GPU path is exercised by `smoke` on
the host.

## License

MIT
