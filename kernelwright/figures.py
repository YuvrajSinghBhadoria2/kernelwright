"""Figures for a finished run, in the shape a paper would use.

Three rules, learned from the runs themselves:

1. Never plot only the winner. A dot for every candidate, with the rejects
   visible, is the honest picture of a search that mostly fails.
2. The interval is the claim. Wherever a speedup appears, its CI appears too.
3. Every figure must survive the question "on which shape?". The per-shape
   forest is the one that answers it, and it is why the pooled 1.5x is not the
   headline number.

Data preparation is plain Python and imports no plotting library, so the CPU
test suite checks the numbers and only the GPU host needs matplotlib.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

VERDICTS = ("accepted", "slow", "mismatch", "compile", "runtime")

# Okabe-Ito, which stays readable in greyscale and for colour-vision deficiency.
COLORS = {
    "accepted": "#0173B2",
    "slow": "#DE8F05",
    "mismatch": "#CC78BC",
    "compile": "#949494",
    "runtime": "#D55E00",
    "ink": "#202020",
    "muted": "#8A8A8A",
    "rule": "#B0B0B0",
}

TASK_ORDER = ("rmsnorm", "silu_mul", "softmax_rows")


def MaxNLocator(integer: bool = False):  # noqa: N802 - mirrors the matplotlib name
    """Integer ticks for count axes; importing matplotlib here keeps data prep clean."""
    from matplotlib.ticker import MaxNLocator as _MaxNLocator

    return _MaxNLocator(integer=integer)


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------


def load(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "trials.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def meta(run_dir: Path) -> dict:
    path = Path(run_dir) / "results.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def verdict(row: dict) -> str:
    if row.get("ok"):
        return "accepted"
    kind = row.get("error_kind") or "mismatch"
    return kind if kind in VERDICTS else "runtime"


def by_task(rows: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        out[row["task_id"]].append(row)
    for task_rows in out.values():
        task_rows.sort(key=lambda r: (r["generation"], r["candidate"]))
    return dict(sorted(out.items(), key=lambda kv: _task_rank(kv[0])))


def _task_rank(task_id: str) -> tuple[int, str]:
    return (TASK_ORDER.index(task_id) if task_id in TASK_ORDER else 99, task_id)


def outcomes(rows: list[dict]) -> dict[str, Counter]:
    out: dict[str, Counter] = {}
    for task_id, task_rows in by_task(rows).items():
        out[task_id] = Counter(verdict(r) for r in task_rows)
    return out


def timed(rows: list[dict]) -> list[dict]:
    """Correct or near-correct candidates: the only ones with a measurement."""
    return [r for r in rows if r.get("speedup", 0.0) > 0]


def best_so_far(task_rows: list[dict]) -> list[tuple[int, float]]:
    """Step curve of the best *accepted* speedup as trials accumulate."""
    curve: list[tuple[int, float]] = []
    best = 1.0
    for index, row in enumerate(task_rows):
        if row.get("ok") and row.get("speedup", 0.0) > best:
            best = row["speedup"]
        curve.append((index, best))
    return curve


def pass_rate_by_generation(task_rows: list[dict]) -> list[tuple[int, float, int]]:
    """(generation, fraction correct on every shape, candidate count)."""
    gens: dict[int, list[dict]] = defaultdict(list)
    for row in task_rows:
        gens[row["generation"]].append(row)
    out = []
    for gen in sorted(gens):
        group = gens[gen]
        correct = sum(1 for r in group if r["shapes_passed"] == r["shapes_total"] and r["shapes_total"])
        out.append((gen, correct / len(group), len(group)))
    return out


def accepted_rows(rows: list[dict]) -> list[dict]:
    """The fastest accepted candidate per task."""
    best: dict[str, dict] = {}
    for row in rows:
        if not row.get("ok"):
            continue
        if row["task_id"] not in best or row["speedup"] > best[row["task_id"]]["speedup"]:
            best[row["task_id"]] = row
    return [best[t] for t in sorted(best, key=_task_rank)]


def per_shape(row: dict, invalid: set | None = None) -> list[dict]:
    """Per-shape measurements, minus the ones a post-hoc review threw out.

    `invalid` holds (task, generation, candidate, shape) keys from
    `invalid.json`: timings the harness recorded for memory the kernel never
    wrote. Dropping them here keeps a 3.05x artefact out of every panel.
    """
    shapes = (row.get("meta") or {}).get("per_shape") or []
    out = []
    for shape in shapes:
        if not shape.get("rounds"):
            continue
        key = _shape_key(row, shape)
        if invalid and key in invalid:
            continue
        out.append(shape)
    return out


def _shape_key(row: dict, shape: dict) -> tuple:
    return (row["task_id"], row["generation"], row["candidate"], tuple(shape["shape"]))


def invalid_shapes(run_dir: Path) -> set:
    """`invalid.json` in a run directory, as a set of shape keys.

    Exists because r4's harness accepted a kernel that wrote a quarter of the
    tensor: the fix stops it recurring, and this stops the stale number from
    being plotted as if it were a measurement.
    """
    path = Path(run_dir) / "invalid.json"
    if not path.exists():
        return set()
    data = json.loads(path.read_text())
    return {
        (e["task_id"], e["generation"], e["candidate"], tuple(e["shape"]))
        for e in data.get("shapes", [])
    }


def invalid_reasons(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "invalid.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("shapes", [])


def headline(rows: list[dict], md: dict) -> dict:
    counts = Counter(verdict(r) for r in rows)
    return {
        "trials": len(rows),
        "accepted": counts["accepted"],
        "seconds": md.get("seconds", 0.0),
        "tasks": len(by_task(rows)),
        "rejected": {k: v for k, v in counts.items() if k != "accepted"},
    }


# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "axes.linewidth": 0.7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "figure.constrained_layout.use": True,
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )
    return plt


def _label_tasks(tasks: list[str]) -> dict[str, str]:
    # Plain text: matplotlib does not need underscores escaped outside mathtext,
    # and escaping them prints a literal backslash in the tick label.
    return {t: t for t in tasks}


def audit_result(run_dir: Path) -> dict | None:
    """A machine-readable audit (`audit.json`), when the run has one.

    The audit re-measures a shipped kernel from its committed source, so its
    per-shape numbers are the ones to plot when they exist; the trial's own
    metadata is the fallback for runs that predate per-shape logging.
    """
    path = Path(run_dir) / "audit.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def notes(rows: list[dict], invalid: set | None = None) -> list[str]:
    """Footnotes that no panel has room for.

    Kept out of the axes: every in-frame corner is either the legend, a data
    point, or the gate line.
    """
    unmeasured = [t for t, rs in by_task(rows).items() if not timed(rs)]
    off = [r["speedup"] for r in timed(rows) if r["speedup"] < 0.85]
    out = []
    if off:
        out.append(
            f"{len(off)} candidate{'s' if len(off) > 1 else ''} below 0.85× "
            f"{'are' if len(off) > 1 else 'is'} not drawn in (a) or (b) "
            f"(lowest {min(off):.2f}×)"
        )
    if unmeasured:
        out.append(
            f"{', '.join(unmeasured)}: no candidate was numerically correct, so "
            f"nothing could be timed"
        )
    if invalid:
        n = len(invalid)
        out.append(
            f"{n} per-shape timing{'s' if n > 1 else ''} withheld as invalid: the "
            f"kernel never wrote that memory (see invalid.json)"
        )
    return out


def draw_search_curve(ax, rows: list[dict], bar: float, invalid: set | None = None) -> None:
    tasks = list(by_task(rows))
    labels = _label_tasks(tasks)
    for i, (task_id, task_rows) in enumerate(by_task(rows).items()):
        colour = list(COLORS.values())[i]
        measured = timed(task_rows)
        if not measured:
            continue
        xs = list(range(len(measured)))
        ys = [r["speedup"] for r in measured]
        ax.scatter(xs, ys, s=8, color=colour, alpha=0.35, linewidth=0, zorder=2)
        # Where a run recorded per-shape numbers, show the spread too: a pooled
        # median of 1.06 hiding a 3.06 on one shape is exactly what a reader
        # must not miss.
        for x, row in zip(xs, measured):
            shapes = per_shape(row, invalid)
            if len(shapes) >= 2:
                lo = min(s["speedup"] for s in shapes)
                hi = max(s["speedup"] for s in shapes)
                if hi - lo > 0.02:
                    ax.vlines(x, lo, hi, color=colour, alpha=0.3, linewidth=0.8, zorder=2)
        curve = best_so_far(task_rows)
        ax.step(
            [c[0] for c in curve],
            [c[1] for c in curve],
            where="post",
            color=colour,
            linewidth=1.6,
            label=f"{labels[task_id]}",
            zorder=3,
        )
    ax.axhline(bar, color=COLORS["ink"], linestyle="--", linewidth=0.8, zorder=1)
    ax.text(
        0.99,
        bar,
        f" gate {bar:.2f}$\\times$",
        transform=ax.get_yaxis_transform(),
        ha="right",
        va="bottom",
        fontsize=6.5,
        color=COLORS["ink"],
    )
    ax.set_xlabel("trial (within task, in proposal order)")
    ax.set_ylabel("speedup vs baseline ($\\times$)")
    ax.set_title("(a) every measured candidate; step line is the best accepted")
    top = max([1.12] + [r["speedup"] for r in timed(rows)]
              + [s["speedup"] for r in timed(rows) for s in per_shape(r, invalid)]) * 1.06
    ax.set_ylim(0.85, top)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", frameon=False, ncols=1)
    ax.grid(axis="y", alpha=0.25, linestyle=":")


def draw_gate(ax, rows: list[dict], bar: float) -> None:
    """Median vs CI lower bound: the two numbers the gate actually compares.

    Everything below 0.85x is a reject for reasons that need no plot, and
    letting one 0.48x candidate set the axis range would squash every point
    near the gate into a single smear. Those are counted in the footnote, not
    drawn.
    """
    floor = 0.85
    points = timed(rows)
    for task_id, task_rows in by_task(rows).items():
        for row in task_rows:
            if row.get("speedup", 0.0) <= 0:
                continue
            if row["speedup"] < floor:
                continue
            colour = COLORS["accepted"] if row.get("ok") else COLORS["slow"]
            marker = "o" if row.get("ok") else "x"
            ax.scatter(
                row["speedup"],
                max(row["speedup_lo"], 0.0),
                s=22 if row.get("ok") else 16,
                marker=marker,
                color=colour,
                linewidth=0.9 if marker == "x" else 0,
                zorder=3,
                alpha=0.9,
            )
    if points:
        lo = floor
        hi = max(max(r["speedup"] for r in points), bar) + 0.05
        ax.axvspan(lo, bar, ymin=0, ymax=1, color=COLORS["rule"], alpha=0.12, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
    ax.axhline(bar, color=COLORS["ink"], linestyle="--", linewidth=0.8, zorder=1)
    ax.axvline(bar, color=COLORS["ink"], linestyle="--", linewidth=0.8, zorder=1)
    ax.text(0.03, 0.95, "rejected\n(CI below bar)", transform=ax.transAxes, fontsize=6.5,
            color=COLORS["muted"], va="top")
    ax.set_xlabel("median speedup ($\\times$)")
    ax.set_ylabel("95% CI lower bound ($\\times$)")
    ax.set_title("(b) the gate: both must clear the bar")
    ax.grid(alpha=0.25, linestyle=":")
    ax.scatter([], [], marker="o", color=COLORS["accepted"], label="accepted", s=20)
    ax.scatter([], [], marker="x", color=COLORS["slow"], label="correct, rejected", s=16)
    # Below the axes: a legend inside the frame sits on top of the dots, which
    # are the whole point of the panel.
    ax.legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.24), ncols=2, frameon=False,
        handletextpad=0.2,
    )


def draw_outcomes(ax, rows: list[dict]) -> None:
    counts = outcomes(rows)
    tasks = list(counts)
    bottom = [0] * len(tasks)
    for kind in VERDICTS:
        values = [counts[t].get(kind, 0) for t in tasks]
        if not any(values):
            continue
        ax.bar(
            tasks,
            values,
            bottom=bottom,
            color=COLORS[kind],
            edgecolor="white",
            linewidth=0.6,
            label=kind,
            width=0.62,
        )
        bottom = [b + v for b, v in zip(bottom, values)]
    for i, total in enumerate(bottom):
        ax.text(i, total + 0.6, str(total), ha="center", va="bottom", fontsize=7)
    ax.set_ylabel("candidates")
    ax.set_title("(c) where the budget went")
    ax.legend(frameon=False, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.20))
    ax.grid(axis="y", alpha=0.25, linestyle=":")
    ax.set_ylim(0, max(bottom + [1]) * 1.12 + 0.9)
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))


def draw_forest(ax, rows: list[dict], bar: float, audit: dict | None = None,
                invalid: set | None = None) -> None:
    """Accepted kernels per shape, pooled row included.

    Prefers `audit.json` — a re-measurement of the committed source — because it
    is both the strongest evidence and the only source of per-shape numbers for
    runs that predate per-shape logging (r1-r3).
    """
    entries: list[tuple[str, float, float, float, bool]] = []
    note = ""
    if audit:
        task = audit["task_id"]
        p = audit["pooled"]
        entries.append((f"{task}\npooled (audit)", p["speedup"], p["lo"], p["hi"], True))
        for shape in audit.get("shapes", []):
            entries.append(
                (f"{task}\n{tuple(shape['shape'])}", shape["speedup"], shape["lo"],
                 shape["hi"], False)
            )
    else:
        accepted = accepted_rows(rows)
        if not accepted:
            rejected = [r for r in timed(rows) if not r.get("ok")]
            lines = ["no candidate cleared the gate"]
            if rejected:
                near = max(rejected, key=lambda r: (r["speedup_lo"], r["speedup"]))
                lines.append(
                    f"closest miss: {near['task_id']} {near['speedup']:.3f}$\\times$, "
                    f"CI lower bound {near['speedup_lo']:.3f} vs {bar:.2f}"
                )
            lines.append("(see panel c for why the rest never got that far)")
            ax.text(0.5, 0.5, "\n".join(lines), ha="center", va="center",
                    transform=ax.transAxes, color=COLORS["muted"], fontsize=8,
                    linespacing=1.6)
            ax.set_axis_off()
            return
        for row in accepted:
            task = row["task_id"]
            entries.append((f"{task}\npooled", row["speedup"], row["speedup_lo"],
                            row["speedup_hi"], True))
            shapes = per_shape(row, invalid)
            for shape in shapes:
                entries.append(
                    (f"{task}\n{tuple(shape['shape'])}", shape["speedup"], shape["lo"],
                     shape["hi"], False)
                )
            if not shapes:
                note = "per-shape not recorded in this run"

    if not entries:
        ax.text(0.5, 0.5, "no candidate cleared the gate", ha="center", va="center",
                transform=ax.transAxes, color=COLORS["muted"], fontsize=8)
        ax.set_axis_off()
        return

    entries.reverse()  # best at top

    for y, (label, value, lo, hi, pooled) in enumerate(entries):
        colour = COLORS["accepted"] if pooled else COLORS["muted"]
        ax.plot([lo, hi], [y, y], color=colour, linewidth=1.4, solid_capstyle="butt")
        ax.scatter([value], [y], color=colour, s=26 if pooled else 14, zorder=3,
                   marker="D" if pooled else "o")
        ax.text(hi + 0.02, y, f"{value:.2f}$\\times$", va="center", fontsize=6.5, color=colour)
    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([e[0] for e in entries], fontsize=6)
    ax.axvline(1.0, color=COLORS["muted"], linewidth=0.7)
    ax.axvline(bar, color=COLORS["ink"], linestyle="--", linewidth=0.8)
    ax.set_xlabel("speedup vs baseline ($\\times$), 95% CI")
    ax.set_title("(d) accepted kernels, per shape" + (" — re-measured" if audit else ""))
    ax.set_xlim(0.95, max(e[3] for e in entries) * 1.14)
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    if note:
        ax.text(0.01, 0.02, note, transform=ax.transAxes, fontsize=6.5,
                color=COLORS["muted"], va="bottom")


def _caption(rows: list[dict], md: dict) -> str:
    h = headline(rows, md)
    minutes = h["seconds"] / 60
    bits = [
        f"{h['trials']} candidates",
        f"{h['tasks']} tasks",
        f"{minutes:.0f} min" if minutes >= 1 else f"{h['seconds']:.0f} s",
        f"{h['accepted']} accepted",
    ]
    return ", ".join(bits)


def write_run(run_dir: Path, out_dir: Path | None = None, subtitle: str | None = None) -> list[Path]:
    """Write the four figures plus a 2x2 summary for one run.

    Raises ImportError when matplotlib is missing; callers that must not die
    (the notebook at the end of a paid session) catch it.
    """
    plt = _style()
    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load(run_dir)
    md = meta(run_dir)
    if not rows:
        return []
    bar = float((md.get("budget") or {}).get("min_speedup", 1.05))
    audit = audit_result(run_dir)
    invalid = invalid_shapes(run_dir)
    title = f"kernelwright {run_dir.name}: {_caption(rows, md)}"
    if subtitle:
        title = f"{title}\n{subtitle}"

    written: list[Path] = []
    singles = [
        ("01_search_curve.png", draw_search_curve),
        ("02_gate.png", draw_gate),
        ("03_outcomes.png", draw_outcomes),
        ("04_shapes.png", draw_forest),
    ]
    for name, fn in singles:
        fig, ax = plt.subplots(figsize=(6.4, 3.3))
        if fn is draw_outcomes:
            fn(ax, rows)
        elif fn is draw_forest:
            fn(ax, rows, bar, audit, invalid)
        else:
            if fn is draw_search_curve:
                fn(ax, rows, bar, invalid)
            else:
                fn(ax, rows, bar)
        fig.suptitle(title, fontsize=8.5, y=1.03)
        if name == "01_search_curve.png" and notes(rows, invalid):
            fig.text(0.5, -0.06, "\n".join(notes(rows, invalid)), ha="center", va="top",
                     fontsize=6.3, color=COLORS["muted"], linespacing=1.5)
        path = out_dir / name
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.4))
    draw_search_curve(axes[0, 0], rows, bar, invalid)
    draw_gate(axes[0, 1], rows, bar)
    draw_outcomes(axes[1, 0], rows)
    draw_forest(axes[1, 1], rows, bar, audit, invalid)
    fig.suptitle(title, fontsize=10, fontweight="bold")
    if notes(rows, invalid):
        fig.text(0.5, -0.045, "\n".join(notes(rows, invalid)), ha="center", va="top",
                 fontsize=6.5, color=COLORS["muted"], linespacing=1.5)
    path = out_dir / "00_summary.png"
    fig.savefig(path)
    plt.close(fig)
    written.insert(0, path)

    (out_dir / "FIGURES.md").write_text(_figures_md(rows, md, bar, written))
    return written


def write_suite(base: Path, out_dir: Path | None = None) -> list[Path]:
    """One figure across all runs: the results table, as a chart."""
    plt = _style()
    base = Path(base)
    runs = [d for d in sorted(base.iterdir()) if (d / "trials.jsonl").exists()]
    if not runs:
        return []
    out_dir = Path(out_dir) if out_dir else base / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    names, trials, correct_share, accepted = [], [], [], []
    for run in runs:
        rows = load(run)
        names.append(run.name)
        trials.append(len(rows))
        complete = [r for r in rows if r["shapes_total"]]
        correct_share.append(
            sum(1 for r in complete if r["shapes_passed"] == r["shapes_total"]) / max(len(complete), 1)
        )
        accepted.append(sum(1 for r in rows if r.get("ok")))

    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.8))
    for ax, values, title, fmt in (
        (axes[0], trials, "(a) candidates run", "{:.0f}"),
        (axes[1], [100 * v for v in correct_share], "(b) correct on every shape", "{:.0f}%"),
        (axes[2], accepted, "(c) accepted", "{:.0f}"),
    ):
        bars = ax.bar(names, values, color=COLORS["accepted"], width=0.55, edgecolor="white")
        for rect, value in zip(bars, values):
            ax.text(rect.get_x() + rect.get_width() / 2, value, fmt.format(value),
                    ha="center", va="bottom", fontsize=7)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25, linestyle=":")
        ax.margins(y=0.18)
        if "%" not in fmt:
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("kernelwright: four prompt revisions, same corpus, same gate", fontsize=9)
    fig.text(
        0.5,
        -0.02,
        "r1 initial prompt · r2 verbatim copies (0 accepted, 47 of 72 failures were prompt defects) · "
        "r3 mechanism rules + autotune template (1.54×) · r4 rmsnorm+silu_mul only",
        ha="center",
        fontsize=6.5,
        color=COLORS["muted"],
    )
    path = out_dir / "00_runs.png"
    fig.savefig(path)
    plt.close(fig)
    return [path]


def _figures_md(rows: list[dict], md: dict, bar: float, paths: list[Path]) -> str:
    h = headline(rows, md)
    lines = [
        f"# Figures — {_caption(rows, md)}",
        "",
        "![summary](00_summary.png)",
        "",
        f"Gate: a candidate ships only when the lower bound of its 95% bootstrap CI "
        f"clears {bar:.2f}$\\times$, pooled over every shape and round.",
        "",
        "| figure | what it shows |",
        "|---|---|",
        "| `01_search_curve.png` | every measured candidate, plus the best accepted speedup as trials accumulate |",
        "| `02_gate.png` | median vs CI lower bound — points below the horizontal line were real wins the gate refused |",
        "| `03_outcomes.png` | the budget split across accepted / slow / mismatch / compile |",
        "| `04_shapes.png` | accepted kernels per shape: which shape carries the pooled number |",
        "",
        f"- trials: {h['trials']}  ·  accepted: {h['accepted']}  ·  "
        f"wall clock: {h['seconds'] / 60:.0f} min",
        "- rejections: " + ", ".join(f"{k} {v}" for k, v in sorted(h["rejected"].items())),
        "",
        "Regenerate with `python -m kernelwright.cli figures --run "
        f"{'checkpoints/kaggle-t4/' + paths[0].parent.parent.name} --force`.",
    ]
    return "\n".join(lines) + "\n"
