"""Figures for a finished run, drawn the way a lab would publish them.

Four rules, learned from the runs themselves:

1. Never plot only the winner. Every candidate is visible, because the honest
   picture of a search is mostly failure.
2. The interval is the claim. Wherever a speedup appears, its CI appears too,
   and the pooled number never travels without its per-shape breakdown.
3. Direct labels over legends, one accent colour, and no chart junk. If a
   number matters it is written on the figure, not implied by a shade.
4. Figures are written by the run that produced the numbers, not afterwards.

Data preparation is plain Python and imports no plotting library, so the CPU
test suite checks the numbers and only the renderer needs matplotlib.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

VERDICTS = ("accepted", "slow", "mismatch", "compile", "runtime")

# One accent, one warm signal, and a grey ramp. Colour carries meaning:
# blue = shipped, warm = correct but rejected, grey = never got that far.
COLORS = {
    "accepted": "#2F5BFF",
    "slow": "#E08A3C",
    "mismatch": "#D3D8E0",
    "compile": "#AEB6C2",
    "runtime": "#8891A0",
    "ink": "#0F1115",
    "muted": "#5B6470",
    "faint": "#9AA3AF",
    "rule": "#E3E6EB",
    "wash": "#F5F7FA",
}

TASK_ORDER = ("rmsnorm", "silu_mul", "softmax_rows")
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
    """Candidates that produced a measurement: correct on every shape."""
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
    """`invalid.json` in a run directory, as a set of shape keys."""
    path = Path(run_dir) / "invalid.json"
    if not path.exists():
        return set()
    data = json.loads(path.read_text())
    return {
        (e["task_id"], e["generation"], e["candidate"], tuple(e["shape"]))
        for e in data.get("shapes", [])
    }


def invalid_row_ids(invalid: set | None) -> set:
    """(task, generation, candidate) for every row with a withheld shape."""
    return {(k[0], k[1], k[2]) for k in (invalid or set())}


def _row_id(row: dict) -> tuple:
    return (row["task_id"], row["generation"], row["candidate"])


def invalid_reasons(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "invalid.json"
    if not path.exists():
        return []
    return json.loads(path.read_text()).get("shapes", [])


def audit_result(run_dir: Path) -> dict | None:
    """A machine-readable audit (`audit.json`), when the run has one."""
    path = Path(run_dir) / "audit.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def headline(rows: list[dict], md: dict) -> dict:
    counts = Counter(verdict(r) for r in rows)
    return {
        "trials": len(rows),
        "accepted": counts["accepted"],
        "seconds": md.get("seconds", 0.0),
        "tasks": len(by_task(rows)),
        "rejected": {k: v for k, v in counts.items() if k != "accepted"},
    }


def correct_on_every_shape(rows: list[dict]) -> int:
    return sum(
        1 for r in rows
        if r.get("shapes_total") and r.get("shapes_passed") == r.get("shapes_total")
    )


def notes(rows: list[dict], invalid: set | None = None) -> list[str]:
    """Footnotes that no panel has room for.

    Kept out of the axes: every in-frame corner is either a data point or the
    gate line.
    """
    unmeasured = [t for t, rs in by_task(rows).items() if not timed(rs)]
    off = [r["speedup"] for r in timed(rows) if r["speedup"] < 0.85]
    out = []
    if off:
        out.append(
            f"{len(off)} candidate{'s' if len(off) > 1 else ''} below 0.85× "
            f"{'are' if len(off) > 1 else 'is'} outside the plotted range "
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
            f"{n} per-shape timing{'s' if n > 1 else ''} withheld from the original "
            f"search run: the kernel left that memory unwritten (see invalid.json)"
        )
    return out

# --------------------------------------------------------------------------
# rendering
# --------------------------------------------------------------------------
#
# Editorial theme: warm paper, white plotting sheet, terracotta for the result
# that shipped, slate for the ones that did not, stone for what never produced
# a number. Numerals are monospace so values line up visually; prose is sans.

SANS = ["Inter", "Helvetica Neue", "Helvetica", "DejaVu Sans"]
MONO = ["DejaVu Sans Mono"]

PAPER = "#FAF9F6"
WHITE = "#FFFFFF"
INK = "#1F2937"
MUTED = "#78716C"
STONE = "#A8A29E"
LIGHT = "#D6D3CD"
RULE = "#E6E3DC"
TERRA = "#D97757"
SLATE = "#3D5A80"

PILL = {
    "accepted": ("#F6E3DB", "#A64B2A"),
    "rejected": ("#E2E8F1", "#2F4A6D"),
    "failed": ("#EFEDE8", "#78716C"),
    "none": ("#F1EFEA", "#A8A29E"),
}


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "font.monospace": MONO,
            "font.size": 9,
            "axes.labelsize": 8.5,
            "axes.labelcolor": MUTED,
            "axes.edgecolor": LIGHT,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": PAPER,
            "axes.facecolor": WHITE,
            "savefig.dpi": 300,
            "savefig.facecolor": PAPER,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.25,
        }
    )
    return plt


def _frame(ax) -> None:
    """White sheet, hairline left and bottom rules, no ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(length=0)


def _titles(fig, title: str, subtitle: str, tag: str | None = None) -> None:
    fig.text(0.045, 0.955, title, fontsize=15, color=INK,
             fontweight="bold", va="top")
    fig.text(0.045, 0.845, subtitle, fontsize=9.2, color=MUTED, va="top")
    if tag:
        fig.text(0.955, 0.955, tag, fontsize=8.5, color=STONE,
                 ha="right", va="top", fontfamily="monospace")


def _gate(ax, bar: float, top: float, label: str | None = None) -> None:
    ax.axvline(bar, color=INK, linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
    if label:
        ax.text(bar + 0.012, top, label, fontsize=8, color=INK,
                ha="left", va="top", zorder=6, fontfamily="monospace",
                bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 1.0})


def _pill(ax, y: float, text: str, kind: str) -> None:
    face, ink = PILL[kind]
    ax.text(-0.02, y, text, transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=7.2, color=ink,
            fontfamily="monospace", zorder=6,
            bbox={"boxstyle": "round,pad=0.5,rounding_size=0.5",
                  "facecolor": face, "edgecolor": "none"})


def _num(value: float) -> str:
    return f"{value:.3f}" if value < 1.1 else f"{value:.2f}"


def best_per_task(rows: list[dict]) -> list[dict]:
    """Best candidate per task: an accepted row if there is one, else the
    fastest row that was correct on every shape."""
    out = []
    for task_id in reversed(TASK_ORDER):
        task_rows = [r for r in rows if r["task_id"] == task_id]
        ok = [r for r in task_rows if r.get("ok")]
        valid = [r for r in task_rows
                 if r.get("shapes_total")
                 and r.get("shapes_passed") == r["shapes_total"]
                 and r.get("speedup", 0.0) > 0]
        pool = ok or valid
        best = max(pool, key=lambda r: r["speedup"]) if pool else None
        out.append({"task": task_id, "row": best, "total": len(task_rows),
                    "valid": len(valid)})
    return out


# --- 01 · task verdicts -----------------------------------------------------


def figure_task_verdicts(fig, ax, tasks: list[dict], bar: float,
                         tag: str | None = None) -> None:
    """One lollipop per task: the median, the interval, and the gate."""
    _frame(ax)
    low, high = 0.95, 2.20
    ax.set_xlim(low, high)
    ax.set_facecolor(WHITE)

    for tick in (1.0, 1.25, 1.5, 1.75, 2.0):
        ax.axvline(tick, color=RULE, linewidth=0.7, zorder=0)

    ys = [len(tasks) - 1 - i for i in range(len(tasks))]
    top = len(tasks) - 1 + 0.72
    _gate(ax, bar, top, f"{bar:.2f}× Gate")

    cleared = 0
    for task, y in zip(tasks, ys):
        row = task["row"]
        name = task["task"]
        ax.text(-0.025, y + 0.17, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10, color=INK,
                fontfamily="monospace")

        if row is None:
            ax.barh(y, 0.12, left=low, height=0.30, color="#EDEAE4",
                    edgecolor="none", zorder=2)
            ax.text(low + 0.06, y, "×", fontsize=11, color=STONE,
                    ha="center", va="center", zorder=3)
            if task["total"]:
                text = f"{task['valid']} / {task['total']} valid"
                badge, kind = "FAILED SHAPE CHECK", "failed"
            else:
                text = "not run"
                badge, kind = "NOT RUN", "none"
            ax.text(low + 0.20, y, text, fontsize=8.5, color=MUTED,
                    va="center", fontfamily="monospace")
            _pill(ax, y - 0.26, badge, kind)
            continue

        passed = bool(row.get("ok"))
        colour = TERRA if passed else SLATE
        if passed:
            cleared += 1
        speed, lo, hi = row["speedup"], row["speedup_lo"], row["speedup_hi"]

        ax.hlines(y, min(bar, speed), max(bar, speed), color=colour,
                  linewidth=1.5, alpha=0.55, zorder=2)
        ax.hlines(y, lo, hi, color=colour, linewidth=2.2, zorder=3)
        ax.vlines([lo, hi], y - 0.10, y + 0.10, color=colour,
                  linewidth=0.9, zorder=3)
        ax.scatter([speed], [y], s=90, color=colour, edgecolor=WHITE,
                   linewidth=1.4, zorder=4)
        label_x = max(lo, low + 0.02)
        ax.text(label_x, y + 0.25,
                f"{_num(speed)}×   95% CI {lo:.2f}–{hi:.2f}",
                fontsize=8.6, color=INK, va="bottom", ha="left",
                fontfamily="monospace", zorder=5)

        if passed:
            _pill(ax, y - 0.26, "ACCEPTED", "accepted")
        else:
            _pill(ax, y - 0.26, f"REJECTED (LB {lo:.2f} < {bar:.2f})",
                  "rejected")

    ax.set_ylim(-0.68, top + 0.10)
    ax.set_yticks([])
    ax.set_xticks([1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xticklabels(["1.00", "1.25", "1.50", "1.75", "2.00"],
                       fontfamily="monospace", fontsize=8)
    ax.set_xlabel("Speed-up over baseline  ·  95% bootstrap CI (×)",
                  labelpad=8)

    total = len(tasks)
    if cleared:
        verb = "clears" if cleared == 1 else "clear"
        sub = (f"{cleared} of {total} tasks {verb} the {bar:.2f}× gate — and it "
               "reads the interval's floor, not the median.")
    else:
        sub = (f"No task clears the {bar:.2f}× gate — it reads the interval's "
               "floor, not the median.")
    _titles(fig, f"Task Verdicts — {tag or 'run'}", sub)


# --- 02 · per-shape audit ---------------------------------------------------


def figure_shape_audit(fig, ax, audit: dict, bar: float,
                       tag: str | None = None) -> None:
    """The audited kernel, one bar per shape, latency at the end of each bar."""
    _frame(ax)
    p = audit["pooled"]
    passed = str(audit.get("verdict", "")).startswith("PASSED")
    task = audit["task_id"]

    shapes = sorted(audit.get("shapes", []),
                    key=lambda s: s["speedup"], reverse=True)
    low = 0.95

    pooled_label = (f"{p['speedup']:.2f}×   95% CI "
                    f"{p['lo']:.2f}–{p['hi']:.2f}")
    entries = [{
        "value": p["speedup"], "lo": p["lo"], "hi": p["hi"],
        "colour": TERRA if passed else SLATE, "label": pooled_label,
        "name": "Pooled (all shapes)", "font": 10.2, "family": "sans-serif",
    }]

    for shape in shapes:
        base_us = (shape.get("ms_baseline") or 0) * 1000
        cand_us = base_us / shape["speedup"] if base_us else 0.0
        dp = 1 if base_us >= 5 else 2
        label = (f"{shape['speedup']:.2f}×   {base_us:.{dp}f} → "
                 f"{cand_us:.{dp}f} µs" if base_us
                 else f"{shape['speedup']:.2f}×")
        entries.append({
            "value": shape["speedup"], "lo": shape["lo"], "hi": shape["hi"],
            "colour": SLATE, "label": label,
            "name": " × ".join(f"{d:,}" for d in shape["shape"]),
            "font": 9.6, "family": "monospace",
        })

    # Size the axis so the longest monospace label ends inside the sheet,
    # instead of reserving a fixed margin that leaves a void on other runs.
    axes_in = fig.get_size_inches()[0] * ax.get_position().width
    char_in = 0.602 * 8.6 / 72
    high = 2.60
    for entry in entries:
        m = char_in * len(entry["label"]) / axes_in
        high = max(high, (entry["hi"] + 0.035 - m * low) / (1 - m) + 0.02)
    ax.set_xlim(low, high)

    rule_y = 2.75
    pooled_y = 3.30
    ys = [2.00 - 0.95 * i for i in range(len(shapes))]

    ax.axvspan(low, bar, color="#F3F1EC", zorder=0)
    _gate(ax, bar, pooled_y + 0.48, f"{bar:.2f}× Gate")

    def row(y, entry):
        ax.barh(y, max(entry["value"] - 1.0, 0.004), left=1.0, height=0.36,
                color=entry["colour"], alpha=0.18, edgecolor="none", zorder=2)
        ax.hlines(y, entry["lo"], entry["hi"], color=entry["colour"],
                  linewidth=1.9, zorder=3)
        ax.vlines([entry["lo"], entry["hi"]], y - 0.10, y + 0.10,
                  color=entry["colour"], linewidth=0.9, zorder=3)
        ax.scatter([entry["value"]], [y], s=70, color=entry["colour"],
                   edgecolor=WHITE, linewidth=1.2, zorder=4)
        ax.text(-0.025, y, entry["name"], transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=entry["font"], color=INK,
                fontfamily=entry["family"])
        ax.text(entry["hi"] + 0.035, y, entry["label"], fontsize=8.6,
                color=INK, va="center", ha="left", fontfamily="monospace",
                zorder=5)

    row(pooled_y, entries[0])
    ax.axhline(rule_y, color=RULE, linewidth=0.9, zorder=1)
    for entry, y in zip(entries[1:], ys):
        row(y, entry)

    ax.set_ylim(-0.60, pooled_y + 0.72)
    ax.set_yticks([])
    ticks = [t for t in (1.0, 1.5, 2.0, 2.5, 3.0) if t < high - 0.02]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:.1f}" for t in ticks],
                       fontfamily="monospace", fontsize=8)
    ax.set_xlabel("Speed-up over baseline  ·  95% bootstrap CI (×)",
                  labelpad=8)

    _titles(
        fig,
        f"Audited Speedup by Tensor Shape — {task}",
        f"Pooled {p['speedup']:.2f}× (95% CI {p['lo']:.2f}–{p['hi']:.2f}) "
        f"{'clears' if passed else 'does not clear'} the {bar:.2f}× gate  ·  "
        "latency in µs",
        tag,
    )


# --- 03 · candidate funnel --------------------------------------------------


def figure_funnel(fig, ax, runs: list[tuple[str, list[dict]]]) -> None:
    """100% stacked bars: every candidate in exactly one outcome bucket."""
    _frame(ax)
    ax.spines["left"].set_visible(False)
    ax.set_facecolor(WHITE)

    cats = [
        ("accepted", "accepted", TERRA, WHITE,
         lambda r: bool(r.get("ok"))),
        ("slow", "slow", SLATE, WHITE,
         lambda r: not r.get("ok") and verdict(r) == "slow"),
        ("wrong", "wrong", LIGHT, INK,
         lambda r: not r.get("ok") and verdict(r) == "mismatch"),
        ("compile", "compile", "#78716C", WHITE,
         lambda r: not r.get("ok") and verdict(r) == "compile"),
    ]

    labelled = []  # small segments get a callout above the bar
    totals = [len(rows) for _, rows in runs]
    ys = list(range(len(runs) - 1, -1, -1))

    for (name, rows), y, total in zip(runs, ys, totals):
        left = 0.0
        for key, word, colour, ink, match in cats:
            n = sum(1 for r in rows if match(r))
            share = 100.0 * n / total if total else 0.0
            if not n:
                continue
            ax.barh(y, share, left=left, height=0.54, color=colour,
                    edgecolor=WHITE, linewidth=1.2, zorder=2)
            centre = left + share / 2
            if share >= 14:
                ax.text(centre, y, f"{n} {word} · {share:.0f}%",
                        ha="center", va="center", fontsize=7.5, color=ink,
                        fontfamily="monospace", zorder=3)
            elif share >= 6:
                ax.text(centre, y, f"{n}", ha="center", va="center",
                        fontsize=7.5, color=ink, fontfamily="monospace",
                        zorder=3)
            else:
                labelled.append((centre, y, n, word, colour))
            left += share

        ax.text(-1.0, y, f"{name}  ·  n={total}", ha="right", va="center",
                fontsize=8.4, color=INK, fontfamily="monospace")

    for centre, y, n, word, colour in labelled:
        x, ha = centre, "center"
        if centre < 13:
            x, ha = max(centre, 1.0), "left"
        elif centre > 87:
            x, ha = min(centre, 99.0), "right"
        ink = "#B4573A" if colour == TERRA else "#57534E"
        ax.text(x, y + 0.33, f"{n} {word}", ha=ha, va="bottom", fontsize=7.2,
                color=ink, fontfamily="monospace", zorder=4)

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.60, len(runs) - 0.32)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"],
                       fontfamily="monospace", fontsize=8)
    ax.set_xlabel("Share of candidates", labelpad=8)

    from matplotlib.patches import Patch

    handles = [Patch(facecolor=colour, edgecolor="none", label=label)
               for label, colour in (
                   ("Accepted", TERRA),
                   ("Valid but slow (CI < 1.05×)", SLATE),
                   ("Shape mismatch", LIGHT),
                   ("Compile error", "#78716C"),
               )]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.043, 0.762),
               ncol=4, frameon=False, fontsize=8, handlelength=0.9,
               handletextpad=0.5, columnspacing=1.6)

    counts = {key: sum(1 for _, rows in runs for r in rows if match(r))
              for key, _, _, _, match in cats}
    total = sum(totals)
    _titles(
        fig,
        "Candidate Funnel — every prompt revision",
        f"{total} candidates  ·  {counts['accepted']} accepted  ·  "
        f"{counts['wrong']} failed a shape check  ·  "
        f"{counts['compile']} did not compile  ·  "
        f"{counts['slow']} were correct but below the gate",
    )


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------


def write_run(run_dir: Path, out_dir: Path | None = None,
              subtitle: str | None = None) -> list[Path]:
    """Write one run's verdict plate, plus its audit plate when one exists.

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
    md["run_name"] = run_dir.name
    bar = float((md.get("budget") or {}).get("min_speedup", 1.05))
    audit = audit_result(run_dir)

    written: list[Path] = []

    fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="none")
    fig.subplots_adjust(left=0.20, right=0.965, top=0.72, bottom=0.17)
    figure_task_verdicts(fig, ax, best_per_task(rows), bar, tag=run_dir.name)
    path = out_dir / "01_task_verdicts.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    if audit:
        fig, ax = plt.subplots(figsize=(8.2, 3.4), layout="none")
        fig.subplots_adjust(left=0.255, right=0.975, top=0.72, bottom=0.17)
        figure_shape_audit(fig, ax, audit, bar, tag=run_dir.name)
        path = out_dir / "02_per_shape_audit.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    (out_dir / "FIGURES.md").write_text(_figures_md(rows, md, bar, written))
    return written


def write_suite(base: Path, out_dir: Path | None = None) -> list[Path]:
    """The three report figures, drawn across every run under `base`."""
    plt = _style()
    base = Path(base)
    runs = [d for d in sorted(base.iterdir()) if (d / "trials.jsonl").exists()]
    if not runs:
        return []
    out_dir = Path(out_dir) if out_dir else base / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    audits = [(run, audit_result(run)) for run in runs]
    passed = [(run, a) for run, a in audits
              if a and str(a.get("verdict", "")).startswith("PASSED")]
    primary = (passed or [(run, a) for run, a in audits if a] or
               [(runs[-1], None)])[-1]
    primary_dir, primary_audit = primary

    written: list[Path] = []
    rows = load(primary_dir)
    md = meta(primary_dir)
    bar = float((md.get("budget") or {}).get("min_speedup", 1.05))

    fig, ax = plt.subplots(figsize=(8.2, 3.6), layout="none")
    fig.subplots_adjust(left=0.20, right=0.965, top=0.72, bottom=0.17)
    figure_task_verdicts(fig, ax, best_per_task(rows), bar,
                         tag=primary_dir.name)
    path = out_dir / "01_task_verdicts.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    if primary_audit:
        fig, ax = plt.subplots(figsize=(8.2, 3.4), layout="none")
        fig.subplots_adjust(left=0.255, right=0.975, top=0.72, bottom=0.17)
        figure_shape_audit(fig, ax, primary_audit, bar,
                           tag=primary_dir.name)
        path = out_dir / "02_per_shape_audit.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    fig, ax = plt.subplots(figsize=(8.2, 3.2), layout="none")
    fig.subplots_adjust(left=0.125, right=0.955, top=0.62, bottom=0.16)
    figure_funnel(fig, ax, [(run.name, load(run)) for run in runs])
    path = out_dir / "03_candidate_funnel.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    return written


def _figures_md(rows: list[dict], md: dict, bar: float, paths: list[Path]) -> str:
    h = headline(rows, md)
    what = {
        "01_task_verdicts.png":
            "best candidate per task, with the CI the gate reads",
        "02_per_shape_audit.png":
            "the audited kernel per shape, latency at the end of each bar",
    }
    lines = [
        f"# Figures — {md.get('run_name', 'run')}",
        "",
        f"{h['trials']} candidates · {h['accepted']} shipped · "
        f"{h['seconds'] / 60:.0f} min. The gate: a candidate ships only when the "
        f"lower bound of its 95% bootstrap CI clears {bar:.2f}×, pooled over every "
        f"shape and round.",
        "",
        "| figure | what it shows |",
        "|---|---|",
    ]
    lines += [f"| `{p.name}` | {what.get(p.name, '')} |" for p in paths]
    lines += [
        "",
        "Regenerate with `python -m kernelwright.cli figures --run "
        f"{md.get('run_name', 'r3')}`.",
    ]
    return "\n".join(lines) + "\n"
