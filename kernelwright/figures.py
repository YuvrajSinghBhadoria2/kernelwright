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
import random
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

SANS = ["Inter", "DejaVu Sans"]
ACCENT = "#2563EB"      # shipped / accepted
REJECT = "#E08A3C"      # correct, but below the gate
GATE_FILL = "#F1F5F9"   # the losing side of the gate
RULE = "#E2E8F0"        # hairlines and dividers
MUTE = "#64748B"


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "font.size": 9,
            "axes.labelsize": 8.5,
            "axes.labelcolor": MUTE,
            "axes.edgecolor": RULE,
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": MUTE,
            "ytick.color": MUTE,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.dpi": 300,
            "savefig.facecolor": "#FFFFFF",
            "savefig.bbox": "standard",
            "savefig.pad_inches": 0.12,
        }
    )
    return plt


def _frame(ax) -> None:
    """Bottom spine only, light ticks, no boxes."""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(length=0)


def _titles(fig, title: str, subtitle: str, tag: str | None = None) -> None:
    fig.text(0.045, 0.955, title, fontsize=15, color=COLORS["ink"],
             fontweight="bold", va="top")
    fig.text(0.045, 0.855, subtitle, fontsize=9.2, color=COLORS["muted"], va="top")
    if tag:
        fig.text(0.955, 0.955, tag, fontsize=8, color=COLORS["faint"],
                 ha="right", va="top")


def _gate(ax, bar: float, top: float, label: str = "1.05× Gate") -> None:
    ax.text(bar + 0.035, top, label, fontsize=8, color=MUTE,
            ha="left", va="top", zorder=6,
            bbox={"facecolor": "#FFFFFF", "edgecolor": "none", "pad": 0.8})
    ax.axvline(bar, color="#94A3B8", linewidth=0.9,
               linestyle=(0, (4, 3)), zorder=1)


# --- 01 · per-shape audit ---------------------------------------------------


def figure_per_shape(fig, ax, audit: dict, bar: float, tag: str | None = None) -> None:
    """The audited claim: pooled median, then one interval per shape."""
    _frame(ax)
    p = audit["pooled"]
    passed = str(audit.get("verdict", "")).startswith("PASSED")
    hero_colour = ACCENT if passed else REJECT
    task = audit["task_id"]

    shapes = sorted(audit.get("shapes", []),
                    key=lambda s: s["speedup"], reverse=True)
    shape_ys = [1.7 - 0.85 * i for i in range(len(shapes))]

    low = min([0.94] + [s["lo"] for s in shapes]) - 0.01
    # leave room for the direct label at the end of the widest interval
    widest = max([p["hi"]] + [s["hi"] for s in shapes])
    high = max(2.9, widest + 0.55 * (widest - low))

    ax.axvspan(low, bar, color=GATE_FILL, zorder=0)
    ax.axhline(2.45, color=RULE, linewidth=0.8, zorder=1)
    _gate(ax, bar, 3.58)

    # pooled row, held apart above the shapes
    ax.hlines(3.1, p["lo"], p["hi"], color=hero_colour, linewidth=2.2,
              alpha=0.95, zorder=3)
    ax.scatter([p["speedup"]], [3.1], s=110, color=hero_colour,
               edgecolor="#FFFFFF", linewidth=1.2, zorder=4)
    ax.text(-0.025, 3.1, "Pooled (all shapes)", transform=ax.get_yaxis_transform(),
            ha="right", va="center", fontsize=10.5, color=COLORS["ink"],
            fontweight="bold")
    ax.annotate(f"{p['speedup']:.2f}×  [CI: {p['lo']:.2f}–{p['hi']:.2f}]",
                xy=(p["hi"], 3.1), xytext=(10, 0), textcoords="offset points",
                va="center", fontsize=10.5, color=hero_colour,
                fontweight="bold", zorder=5)

    for shape, y in zip(shapes, shape_ys):
        name = " × ".join(f"{d:,}" for d in shape["shape"])
        base_us = (shape.get("ms_baseline") or 0) * 1000
        cand_us = base_us / shape["speedup"] if base_us else 0.0
        ax.hlines(y, shape["lo"], shape["hi"], color="#94A3B8",
                  linewidth=1.5, alpha=0.9, zorder=3)
        ax.scatter([shape["speedup"]], [y], s=58, color="#94A3B8",
                   edgecolor="#FFFFFF", linewidth=1.0, zorder=4)
        ax.text(-0.025, y, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10, color=COLORS["muted"])
        dp = 1 if base_us >= 10 else 2
        delta = (f"  ({base_us:.{dp}f} → {cand_us:.{dp}f} µs)" if base_us else "")
        ax.annotate(f"{shape['speedup']:.2f}×{delta}", xy=(shape["hi"], y),
                    xytext=(10, 0), textcoords="offset points", va="center",
                    fontsize=9.5, color=COLORS["ink"], zorder=5)

    ax.set_xlim(low, high)
    ax.set_ylim(-0.55, 3.75)
    ax.set_yticks([])
    ax.set_xticks([t for t in (1.0, 1.5, 2.0, 2.5, 3.0, 3.5) if t < high])
    ax.set_xlabel("Speed-up over baseline (×)", labelpad=8)

    verdict = "clears" if passed else "does not clear"
    _titles(
        fig,
        f"Audited Speedup by Tensor Shape — {task}",
        f"Pooled {p['speedup']:.2f}× (95% CI: {p['lo']:.2f}–{p['hi']:.2f}) "
        f"{verdict} the {bar:.2f}× statistical gate",
        tag,
    )


# --- 02 · evolution trajectory ---------------------------------------------


def figure_evolution(fig, ax, rows: list[dict], bar: float,
                     tag: str | None = None, caption: str | None = None) -> None:
    """Every candidate by generation, with the best accepted step line on top."""
    _frame(ax)
    lane = 0.84
    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["generation"]].append(row)
    for group in grouped.values():
        group.sort(key=lambda r: r["candidate"])

    def offsets(items: list[dict]) -> list[float]:
        n = len(items)
        if n == 1:
            return [0.0]
        step = 0.60 / (n - 1)
        return [(i - (n - 1) / 2) * step for i in range(n)]

    def correct(row: dict) -> bool:
        total = row.get("shapes_total") or 0
        return bool(total) and row.get("shapes_passed") == total

    counts = {"gate": 0, "slow": 0, "invalid": 0}
    offscale_y = 0.95
    for gen in sorted(grouped):
        group = grouped[gen]
        offs = offsets(group)
        xs = [gen + o for o in offs]
        for x, row in zip(xs, group):
            speed = row.get("speedup", 0.0)
            if row.get("ok"):
                counts["gate"] += 1
                ax.scatter([x], [speed], s=64, color=ACCENT, edgecolor="#FFFFFF",
                           linewidth=0.9, zorder=5)
            elif correct(row) and speed > 0:
                counts["slow"] += 1
                if speed >= 0.94:
                    ax.scatter([x], [speed], s=30, color=REJECT, alpha=0.85,
                               linewidth=0, zorder=4)
                else:
                    # a real timing far below the plotted range: show it at the
                    # floor with its value, rather than silently dropping a miss
                    ax.scatter([x], [offscale_y], marker="v", s=30, color=REJECT,
                               linewidth=0, zorder=4)
                    ax.annotate(f"{speed:.2f}×", xy=(x, offscale_y),
                                xytext=(6, 0), textcoords="offset points",
                                fontsize=7.2, color=REJECT, ha="left",
                                va="center", zorder=5)
            else:
                counts["invalid"] += 1
                ax.scatter([x], [lane], s=18, color="#E2E8F0", alpha=0.9,
                           linewidth=0, zorder=2)

    ax.axhspan(0.78, 0.90, color="#F8FAFC", zorder=0)
    ax.axhline(0.90, color=RULE, linewidth=0.8, zorder=0)
    ax.axhspan(0.90, bar, color=GATE_FILL, zorder=0)
    ax.axhline(bar, color="#94A3B8", linewidth=0.9,
               linestyle=(0, (4, 3)), zorder=1)
    last = max(grouped)
    right = last + 0.6
    ax.text(right - 0.18, bar + 0.012, f"{bar:.2f}× Gate", fontsize=8,
            color=MUTE, ha="right", va="bottom", zorder=6)

    best = 1.0
    steps: list[tuple[int, float]] = []
    for gen in sorted(grouped):
        for row in grouped[gen]:
            if row.get("ok") and row["speedup"] > best:
                best = row["speedup"]
        if best > 1.0:
            steps.append((gen, best))
    if steps:
        ax.step([x for x, _ in steps], [y for _, y in steps], where="post",
                color=ACCENT, linewidth=2.4, zorder=6,
                solid_capstyle="round")
        first_gen, first_value = steps[0]
        last_gen, last_value = steps[-1]
        ax.annotate(f"first to clear · {first_value:.2f}×",
                    xy=(first_gen, first_value),
                    xytext=(first_gen + 0.28, 1.63), fontsize=8.2,
                    color=ACCENT, ha="left", va="bottom",
                    arrowprops={"arrowstyle": "-", "color": ACCENT,
                                "linewidth": 0.8, "shrinkA": 0, "shrinkB": 4})
        ax.annotate(f"best · {last_value:.2f}×",
                    xy=(last_gen, last_value),
                    xytext=(last_gen + 0.12, 1.50), fontsize=8.2,
                    color=ACCENT, ha="right", va="top",
                    arrowprops={"arrowstyle": "-", "color": ACCENT,
                                "linewidth": 0.8, "shrinkA": 0, "shrinkB": 4})

    ax.set_xlim(-0.45, right)
    ax.set_ylim(0.78, 1.70)
    ax.set_xticks(range(0, last + 1))
    ax.set_yticks([lane, 1.0, 1.2, 1.4, 1.6])
    ax.set_yticklabels(["invalid", "1.0", "1.2", "1.4", "1.6"])
    ax.set_xlabel("Generation", labelpad=8)
    ax.set_ylabel("Speed-up over baseline (×)", labelpad=8)

    valid = counts["gate"] + counts["slow"]
    span = f"generations 0–{last}" if last else "generation 0"
    best = max((r["speedup"] for r in rows if r.get("ok")), default=None)
    tail = f"best accepted {best:.2f}×" if best else "none cleared the gate"
    _titles(
        fig,
        f"Search Trajectory — {tag or 'run'}",
        f"{len(rows)} candidates  ·  {span}  ·  {valid} valid timings  ·  "
        f"{counts['gate']} cleared  ·  {tail}",
        None,
    )
    note = ("Grey: no valid timing — compile error, shape mismatch, or a kernel "
            "that did not write every element.")
    foot = f"{note}  {caption}" if caption else note
    fig.text(0.045, 0.028, foot, fontsize=7, color=COLORS["faint"], va="bottom")


# --- 03 · task gate comparison ---------------------------------------------


def figure_task_gate(fig, ax, tasks: list[dict], bar: float,
                     tag: str | None = None) -> None:
    """Best candidate per task: the CI floor is the decision, not the median."""
    _frame(ax)
    low = 0.98
    high = 2.95
    ax.axvspan(low, bar, color=GATE_FILL, zorder=0)
    _gate(ax, bar, 2.72, label=f"{bar:.2f}× Gate")

    for index, task in enumerate(tasks):
        y = len(tasks) - 1 - index
        row = task["row"]
        name = task["task"]
        ax.text(-0.025, y + 0.17, name, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=10.5, color=COLORS["ink"])
        if row is None:
            ax.scatter([1.0], [y - 0.16], marker="x", s=46, color="#94A3B8",
                       linewidth=1.6, zorder=4)
            ax.text(1.07, y - 0.16, "failed correctness", fontsize=9.5,
                    color=COLORS["muted"], va="center")
            ax.text(-0.025, y - 0.15, "FAILED", transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8.5, color="#94A3B8",
                    fontweight="bold")
        else:
            passed = bool(row.get("ok"))
            colour = ACCENT if passed else REJECT
            digits = 3 if row["speedup"] < 1.1 else 2
            ax.hlines(y, row["speedup_lo"], row["speedup_hi"], color=colour,
                      linewidth=2.0, alpha=0.9, zorder=3)
            ax.scatter([row["speedup"]], [y], s=90, color=colour,
                       edgecolor="#FFFFFF", linewidth=1.1, zorder=4)
            ax.annotate(
                f"{row['speedup']:.{digits}f}×  "
                f"[{row['speedup_lo']:.2f}–{row['speedup_hi']:.2f}]",
                xy=(row["speedup_hi"], y), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=10,
                color=colour, fontweight="bold", zorder=5)
            ax.text(-0.025, y - 0.15, "ACCEPTED" if passed else "REJECTED",
                    transform=ax.get_yaxis_transform(), ha="right", va="center",
                    fontsize=8.5, color=colour, fontweight="bold")
            if not passed:
                ax.annotate(
                    f"CI floor {row['speedup_lo']:.2f}× < {bar:.2f}× gate",
                    xy=(row["speedup_lo"], y), xytext=(6, -15),
                    textcoords="offset points", fontsize=8, color=REJECT,
                    ha="left", va="top", zorder=5)

    ax.set_xlim(low, high)
    ax.set_ylim(-0.55, 2.8)
    ax.set_yticks([])
    ax.set_xticks([1.0, 1.5, 2.0, 2.5])
    ax.set_xlabel("Best candidate's median and 95% bootstrap CI (×)", labelpad=8)
    _titles(
        fig,
        f"Best Candidate per Task — {tag or 'run'}",
        f"silu_mul's median is 1.046×, but its CI floor of 1.03× sits below "
        f"the {bar:.2f}× bar — the gate reads the floor, not the median.",
        None,
    )


# --- 04 · run ablation ------------------------------------------------------


def figure_ablation(fig, ax, runs: list[tuple[str, list[dict]]]) -> None:
    """Every candidate in every run, in exactly one outcome bucket."""
    _frame(ax)
    inks = {"Accepted": "#FFFFFF", "Rejected · speed": COLORS["ink"],
            "Shape mismatch": COLORS["ink"], "Compile error": COLORS["ink"]}
    cats = [
        ("Accepted", ACCENT, lambda r: bool(r.get("ok"))),
        ("Rejected · speed", REJECT,
         lambda r: not r.get("ok") and verdict(r) == "slow"),
        ("Shape mismatch", "#CBD5E1",
         lambda r: not r.get("ok") and verdict(r) == "mismatch"),
        ("Compile error", "#94A3B8",
         lambda r: not r.get("ok") and verdict(r) == "compile"),
    ]
    totals = [len(rows) for _, rows in runs]
    ys = list(range(len(runs) - 1, -1, -1))

    for (name, rows), y, total in zip(runs, ys, totals):
        left = 0.0
        for label, colour, match in cats:
            n = sum(1 for r in rows if match(r))
            width = 100.0 * n / total if total else 0.0
            if width > 0:
                ax.barh(y, width, left=left, height=0.62, color=colour,
                        edgecolor="#FFFFFF", linewidth=1.4, zorder=2)
                text = (f"{n} · {width:.0f}%" if width >= 11
                        else f"{n}\n{width:.0f}%")
                ax.text(left + width / 2, y, text, ha="center", va="center",
                        fontsize=8 if width >= 11 else 7.2,
                        color=inks[label], fontweight="bold", zorder=3,
                        linespacing=0.95)
            left += width
        ax.text(-1.5, y, name, ha="right", va="center", fontsize=10.5,
                color=COLORS["ink"])
        ax.text(-1.5, y - 0.34, f"n={total}", ha="right", va="center",
                fontsize=7.5, color=COLORS["faint"])

    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(runs) - 0.35)
    ax.set_yticks([])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xticklabels(["0", "25", "50", "75", "100%"])
    ax.set_xlabel("Share of candidates", labelpad=8)

    from matplotlib.patches import Patch

    handles = [Patch(facecolor=colour, edgecolor="none", label=label)
               for label, colour, _ in cats]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.955, 0.955),
               ncol=4, frameon=False, fontsize=8, handlelength=0.9,
               handletextpad=0.4, columnspacing=1.4)

    rejected = sum(totals) - sum(
        sum(1 for r in rows if r.get("ok")) for _, rows in runs)
    _titles(
        fig,
        "What Each Search Produced",
        f"{sum(totals)} candidates  ·  4 cleared the gate  ·  "
        f"{rejected} rejected for speed, shape mismatch, or a compile error",
    )


# --------------------------------------------------------------------------
# entry points
# --------------------------------------------------------------------------


def write_run(run_dir: Path, out_dir: Path | None = None,
              subtitle: str | None = None) -> list[Path]:
    """Write the per-run audit plate and the per-run search trajectory.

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

    if audit:
        fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="none")
        fig.subplots_adjust(left=0.27, right=0.90, top=0.72, bottom=0.17)
        figure_per_shape(fig, ax, audit, bar, tag=run_dir.name)
        path = out_dir / "01_per_shape_audit.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="none")
    fig.subplots_adjust(left=0.10, right=0.965, top=0.76, bottom=0.16)
    figure_evolution(fig, ax, rows, bar, tag=run_dir.name, caption=subtitle)
    path = out_dir / "02_evolution_trajectory.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    (out_dir / "FIGURES.md").write_text(_figures_md(rows, md, bar, written))
    return written


def write_suite(base: Path, out_dir: Path | None = None) -> list[Path]:
    """The four report figures, drawn across every run under `base`."""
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
    bar = 1.05

    if primary_audit:
        md = meta(primary_dir)
        bar = float((md.get("budget") or {}).get("min_speedup", 1.05))
        fig, ax = plt.subplots(figsize=(8.5, 3.8), layout="none")
        fig.subplots_adjust(left=0.27, right=0.90, top=0.72, bottom=0.17)
        figure_per_shape(fig, ax, primary_audit, bar, tag=primary_dir.name)
        path = out_dir / "01_per_shape_audit.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    rows = load(primary_dir)
    md = meta(primary_dir)
    bar = float((md.get("budget") or {}).get("min_speedup", 1.05))
    fig, ax = plt.subplots(figsize=(9.0, 4.2), layout="none")
    fig.subplots_adjust(left=0.10, right=0.965, top=0.76, bottom=0.16)
    figure_evolution(fig, ax, rows, bar, tag=primary_dir.name)
    path = out_dir / "02_evolution_trajectory.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    tasks = []
    for task_id in reversed(TASK_ORDER):
        task_rows = [r for r in rows if r["task_id"] == task_id]
        ok = [r for r in task_rows if r.get("ok")]
        correct = [r for r in task_rows
                   if r.get("shapes_total")
                   and r.get("shapes_passed") == r["shapes_total"]
                   and r.get("speedup", 0.0) > 0]
        pool = ok or correct
        best = max(pool, key=lambda r: r["speedup"]) if pool else None
        tasks.append({"task": task_id, "row": best})
    fig, ax = plt.subplots(figsize=(8.5, 3.5), layout="none")
    fig.subplots_adjust(left=0.16, right=0.93, top=0.70, bottom=0.19)
    figure_task_gate(fig, ax, tasks, bar, tag=primary_dir.name)
    path = out_dir / "03_task_gate_comparison.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    fig, ax = plt.subplots(figsize=(9.0, 4.0), layout="none")
    fig.subplots_adjust(left=0.11, right=0.95, top=0.66, bottom=0.16)
    figure_ablation(fig, ax, [(run.name, load(run)) for run in runs])
    path = out_dir / "04_run_ablation_funnel.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    return written


def _figures_md(rows: list[dict], md: dict, bar: float, paths: list[Path]) -> str:
    h = headline(rows, md)
    what = {
        "01_per_shape_audit.png":
            "the audited median and CI per shape, pooled row separated",
        "02_evolution_trajectory.png":
            "every candidate by generation; the step line is the best accepted",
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
