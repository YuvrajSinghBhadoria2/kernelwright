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
TASK_COLORS = {"rmsnorm": "#7C5CFF", "silu_mul": "#E08A3C", "softmax_rows": "#2F5BFF"}


def _spaced(text: str) -> str:
    """Letterspaced uppercase, the way a kicker is set above a headline."""
    return " ".join(text.upper())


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

SANS = ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": SANS,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 8.5,
            "axes.titleweight": "medium",
            "axes.labelcolor": COLORS["muted"],
            "axes.edgecolor": COLORS["rule"],
            "axes.linewidth": 0.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.color": COLORS["muted"],
            "ytick.color": COLORS["muted"],
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )
    return plt


def _clean(ax, left: bool = False) -> None:
    """Borderless plot area: a baseline and faint horizontal rules only."""
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(left or side == "bottom")
    if left:
        ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(COLORS["rule"])
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def _kicker(ax, text: str) -> None:
    ax.set_title(
        _spaced(text),
        loc="left",
        fontsize=7.5,
        color=COLORS["faint"],
        pad=10,
    )


def _gate_line(ax, bar: float, vertical: bool = False) -> None:
    if vertical:
        ax.axvline(bar, color=COLORS["ink"], linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.text(bar, 1.0, f" gate {bar:.2f}×", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=7.5, color=COLORS["ink"])
    else:
        ax.axhline(bar, color=COLORS["ink"], linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.text(1.0, bar, f"gate {bar:.2f}× ", transform=ax.get_yaxis_transform(),
                ha="right", va="bottom", fontsize=7.5, color=COLORS["ink"])


# --- panels -----------------------------------------------------------------


def draw_search_curve(ax, rows, bar: float, invalid: set | None = None) -> None:
    """Best accepted speedup as trials accumulate, over every candidate."""
    _clean(ax)
    tasks = by_task(rows)
    ends: list[tuple[int, float, str, str]] = []
    top = 1.10
    for task_id, task_rows in tasks.items():
        colour = TASK_COLORS.get(task_id, COLORS["accepted"])
        measured = timed(task_rows)
        if not measured:
            continue
        # Index by position in the task's full trial list, not in the measured
        # subset: the scatter and the step have to share an x axis.
        position = {id(r): i for i, r in enumerate(task_rows)}
        xs = [position[id(r)] for r in measured]
        ys = [r["speedup"] for r in measured]
        ax.scatter(xs, ys, s=11, color=colour, alpha=0.30, linewidth=0, zorder=2)
        for x, row in zip(xs, measured):
            shapes = per_shape(row, invalid)
            if len(shapes) >= 2:
                lo = min(s["speedup"] for s in shapes)
                hi = max(s["speedup"] for s in shapes)
                top = max(top, hi)
                if hi - lo > 0.03:
                    ax.vlines(x, lo, hi, color=colour, alpha=0.22, linewidth=0.9, zorder=2)
        top = max(top, *ys)
        curve = best_so_far(task_rows)
        ax.step([c[0] for c in curve], [c[1] for c in curve], where="post",
                color=colour, linewidth=1.7, zorder=3)
        ends.append((curve[-1][0], curve[-1][1], task_id.replace("_", " "), colour))

    # End-of-line labels, nudged apart so two tasks sitting at 1.00x do not
    # print on top of each other.
    ends.sort(key=lambda e: e[1])
    span = max(top * 1.06 - 0.90, 0.01)
    placed: list[float] = []
    for x, y, label, colour in ends:
        y = max(y, [p + span * 0.075 for p in placed][-1] if placed else 0.90)
        placed.append(y)
        ax.annotate(label, xy=(x, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7.5, color=colour, fontweight="medium",
                    annotation_clip=False)

    _gate_line(ax, bar)
    ax.set_xlabel("candidate, in proposal order (per task)")
    ax.set_ylabel("speed-up vs baseline  (×)")
    ax.set_ylim(0.90, top * 1.06)
    ax.set_xlim(-0.6, max((len(v) for v in tasks.values()), default=1) + 3.4)
    ax.yaxis.grid(True, color=COLORS["rule"], linewidth=0.6)
    _kicker(ax, "search  ·  every timed candidate")


def draw_gate(ax, rows, bar: float, invalid: set | None = None) -> None:
    """Each measured candidate as a 95% CI bar, sorted; the gate is the line.

    Rows with a withheld per-shape timing are dropped: their pooled interval was
    computed over rounds that include a measurement of memory the kernel never
    wrote, so plotting it would launder the bad number back in.
    """
    _clean(ax)
    spoiled = invalid_row_ids(invalid)
    points = [
        r for r in timed(rows)
        if r["speedup"] >= 0.85 and r["speedup_lo"] > 0 and _row_id(r) not in spoiled
    ]
    if not points:
        ax.text(0.5, 0.5, "no candidate was correct on every shape",
                ha="center", va="center", transform=ax.transAxes,
                color=COLORS["faint"], fontsize=9)
        ax.set_axis_off()
        return

    points.sort(key=lambda r: r["speedup_lo"])
    for i, row in enumerate(points):
        colour = COLORS["accepted"] if row.get("ok") else COLORS["slow"]
        ax.plot([row["speedup_lo"], row["speedup_hi"]], [i, i],
                color=colour, linewidth=1.6, alpha=0.55, solid_capstyle="round", zorder=2)
        ax.scatter([row["speedup"]], [i], s=26 if row.get("ok") else 14,
                   color=colour, edgecolor="white", linewidth=0.8,
                   zorder=3, marker="o")

    ax.axvspan(0.85, bar, color=COLORS["wash"], zorder=0)
    _gate_line(ax, bar, vertical=True)
    ax.set_xlim(0.85, max(p["speedup_hi"] for p in points) * 1.06)
    ax.set_ylim(-0.8, len(points) - 0.2)
    ax.set_yticks([])
    ax.set_xlabel("median speed-up, 95% bootstrap CI  (×)")

    rejected = sum(1 for p in points if not p.get("ok"))
    ax.text(0.02, 0.02, f"{rejected} correct but below the bar", transform=ax.transAxes,
            fontsize=7.5, color=COLORS["slow"], va="bottom")
    if spoiled:
        ax.text(0.02, 0.09, f"{len(spoiled)} withheld (see invalid.json)",
                transform=ax.transAxes, fontsize=7.5, color=COLORS["faint"], va="bottom")
    if any(p.get("ok") for p in points):
        ax.text(0.99, 0.98, "shipped", transform=ax.transAxes, fontsize=7.5,
                color=COLORS["accepted"], ha="right", va="top")
    _kicker(ax, "the gate  ·  median and its interval")


def draw_funnel(ax, rows) -> None:
    """Proposed -> numerically correct -> shipped. A funnel, not a bar chart."""
    total = len(rows)
    correct = correct_on_every_shape(rows)
    accepted = sum(1 for r in rows if r.get("ok"))
    stages = [
        ("proposed", total, COLORS["mismatch"]),
        ("correct on every shape", correct, COLORS["slow"]),
        ("cleared the gate", accepted, COLORS["accepted"]),
    ]
    for i, (label, value, colour) in enumerate(stages):
        y = len(stages) - 1 - i
        width = value / max(total, 1)
        ax.barh(y, width, height=0.46, color=colour, edgecolor="none", zorder=2)
        ax.text(0.0, y + 0.34, label, fontsize=8, color=COLORS["muted"], va="bottom")
        ax.text(max(width, 0.004) + 0.025, y, f"{value}", fontsize=15,
                color=COLORS["ink"], va="center", fontweight="medium")
        if total:
            ax.text(max(width, 0.004) + 0.025, y - 0.30, f"{100 * value / total:.0f}%",
                    fontsize=7.5, color=COLORS["faint"], va="center")
    ax.set_xlim(0, 1.22)
    ax.set_ylim(-0.7, len(stages) - 0.15)
    ax.set_yticks([])
    ax.set_xticks([])
    _clean(ax)
    ax.spines["bottom"].set_visible(False)
    _kicker(ax, "where the budget went")


def draw_forest(ax, rows, bar: float, audit: dict | None = None,
                invalid: set | None = None) -> None:
    """Accepted kernels per shape, pooled row included, with 95% CIs."""
    _clean(ax)
    entries: list[tuple[str, float, float, float, bool]] = []

    if audit:
        task = audit["task_id"]
        p = audit["pooled"]
        shapes = sorted(audit.get("shapes", []), key=lambda s: s["speedup"], reverse=True)
        entries.append((f"{task.replace('_', ' ')}\npooled · re-measured",
                        p["speedup"], p["lo"], p["hi"], True))
        for shape in shapes:
            ms = shape.get("ms_baseline")
            label = "×".join(str(d) for d in shape["shape"])
            if ms:
                label += f"\n{ms * 1000:.0f} µs baseline"
            entries.append((label, shape["speedup"], shape["lo"], shape["hi"], False))
    else:
        for row in accepted_rows(rows):
            task = row["task_id"].replace("_", " ")
            entries.append((f"{task}\npooled", row["speedup"], row["speedup_lo"],
                            row["speedup_hi"], True))
            for shape in per_shape(row, invalid):
                entries.append((f"{'×'.join(str(d) for d in shape['shape'])}",
                                shape["speedup"], shape["lo"], shape["hi"], False))

    entries.reverse()
    if not entries:
        ax.set_axis_off()
        ax.text(0.5, 0.45, "no candidate cleared the gate", ha="center", va="center",
                transform=ax.transAxes, fontsize=11, color=COLORS["ink"])
        spoiled = invalid_row_ids(invalid)
        rejected = [r for r in timed(rows)
                    if not r.get("ok") and _row_id(r) not in spoiled]
        if rejected:
            near = max(rejected, key=lambda r: (r["speedup_lo"], r["speedup"]))
            ax.text(0.5, 0.34,
                    f"closest miss: {near['task_id'].replace('_', ' ')} "
                    f"{near['speedup']:.2f}× (CI {near['speedup_lo']:.2f}–{near['speedup_hi']:.2f})",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=8, color=COLORS["muted"])
            ax.text(0.5, 0.26, f"the bar was {bar:.2f}×", ha="center", va="center",
                    transform=ax.transAxes, fontsize=8, color=COLORS["faint"])
        return

    pooled_ok = not audit or str(audit.get("verdict", "")).startswith("PASSED")
    for y, (label, value, lo, hi, pooled) in enumerate(entries):
        if pooled and not pooled_ok:
            colour = COLORS["slow"]
        elif pooled:
            colour = COLORS["accepted"]
        else:
            colour = COLORS["muted"]
        ax.plot([lo, hi], [y, y], color=colour, linewidth=2.0 if pooled else 1.4,
                alpha=0.35 if pooled else 0.45, solid_capstyle="round", zorder=2)
        ax.scatter([value], [y], s=52 if pooled else 22, color=colour, zorder=3,
                   marker="D" if pooled else "o", edgecolor="white", linewidth=0.9)
        # Right of the interval, with a background patch so a label that sits
        # near the gate line stays legible instead of being struck through.
        ax.annotate(f"{value:.2f}×", xy=(hi, y), xytext=(5, 0),
                    textcoords="offset points", va="center",
                    fontsize=8.5 if pooled else 8, color=colour,
                    fontweight="medium" if pooled else "normal", zorder=5,
                    bbox={"boxstyle": "round,pad=0.15", "facecolor": "white",
                          "edgecolor": "none"})

    ax.set_yticks(range(len(entries)))
    ax.set_yticklabels([e[0] for e in entries], fontsize=7.6)
    for tick, entry in zip(ax.get_yticklabels(), entries):
        tick.set_color(COLORS["ink"] if entry[4] else COLORS["faint"])
    ax.axvline(1.0, color=COLORS["faint"], linewidth=0.8, zorder=1)
    _gate_line(ax, bar, vertical=True)
    ax.set_xlim(min(0.95, min(e[2] for e in entries)), max(e[3] for e in entries) * 1.16)
    ax.set_ylim(-0.6, len(entries) - 0.4)
    ax.set_xlabel("speed-up vs baseline, 95% CI  (×)")
    _kicker(ax, "re-measured claim  ·  per shape" if audit
            else "accepted kernels  ·  per shape")


# --- figures ----------------------------------------------------------------


def _hero(ax, rows, md, audit, bar) -> None:
    """Headline block: kicker, one claim, then the numbers behind it.

    Drawn into an axis of its own so it can never collide with a panel title.
    """
    ax.set_axis_off()
    h = headline(rows, md)
    minutes = h["seconds"] / 60
    stamp = f"{minutes:.0f} min" if minutes >= 1 else f"{h['seconds']:.0f} s"

    if audit:
        p = audit["pooled"]
        passed = str(audit.get("verdict", "")).startswith("PASSED")
        if passed:
            claim = f"{p['speedup']:.2f}× faster {audit['task_id'].replace('_', ' ')}"
        else:
            # A re-measured claim that lost the gate must not wear the winner's
            # headline. The interval is still the result; the verdict is the news.
            claim = f"{audit['task_id'].replace('_', ' ')} did not clear the gate"
        sub = (
            f"pooled {p['speedup']:.2f}× · 95% CI {p['lo']:.2f}–{p['hi']:.2f} · "
            f"re-measured from the committed kernel, {len(audit.get('shapes', []))} shapes"
        )
    elif h["accepted"]:
        best = accepted_rows(rows)[0]
        claim = f"{best['speedup']:.2f}× faster {best['task_id'].replace('_', ' ')}"
        sub = (f"95% CI {best['speedup_lo']:.2f}–{best['speedup_hi']:.2f} · "
               f"pooled over every shape")
    else:
        claim = "no candidate cleared the gate"
        sub = f"the bar was {bar:.2f}× on the lower bound of a 95% CI"

    ax.text(
        0.0, 1.0,
        _spaced("kernelwright") + "   ·   " + _spaced(md.get("run_name", "")) +
        "   ·   " + _spaced("1× Tesla T4, free tier"),
        fontsize=7.5, color=COLORS["faint"], va="top",
    )
    ax.text(0.0, 0.70, claim, fontsize=21, color=COLORS["ink"], va="top",
            fontweight="medium")
    ax.text(0.0, 0.45, sub, fontsize=9, color=COLORS["muted"], va="top")

    kpis = [
        ("candidates", str(h["trials"])),
        ("shipped", str(h["accepted"])),
        ("wall clock", stamp),
        ("spend", "$0"),
    ]
    x = 0.0
    for label, value in kpis:
        ax.text(x, 0.235, value, fontsize=12.5, color=COLORS["ink"], va="top",
                fontweight="medium")
        ax.text(x, 0.075, _spaced(label), fontsize=6.8, color=COLORS["faint"], va="top")
        x += 0.13


def write_run(run_dir: Path, out_dir: Path | None = None,
              subtitle: str | None = None) -> list[Path]:
    """Write the hero figure plus four panels for one run.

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
    invalid = invalid_shapes(run_dir)
    foot = notes(rows, invalid)
    if subtitle:
        foot = foot + [subtitle] if foot else [subtitle]

    written: list[Path] = []

    # Hero: the claim, the interval, and the search that found it.
    fig = plt.figure(figsize=(10.0, 5.8), layout="none")
    gs = fig.add_gridspec(2, 2, height_ratios=[0.46, 1.0], width_ratios=[1.05, 1.0],
                          hspace=0.24, wspace=0.30,
                          left=0.055, right=0.975, top=0.985, bottom=0.20)
    band = fig.add_subplot(gs[0, :])
    left = fig.add_subplot(gs[1, 0])
    right = fig.add_subplot(gs[1, 1])
    _hero(band, rows, md, audit, bar)
    if audit or any(r.get("ok") for r in rows):
        draw_forest(left, rows, bar, audit, invalid)
    else:
        draw_gate(left, rows, bar, invalid)
    draw_search_curve(right, rows, bar, invalid)
    if foot:
        fig.text(0.055, 0.005, "\n".join(foot), fontsize=7, color=COLORS["muted"],
                 va="bottom", linespacing=1.6)
    path = out_dir / "00_summary.png"
    fig.savefig(path)
    plt.close(fig)
    written.append(path)

    singles = [
        ("01_search_curve.png", lambda ax: draw_search_curve(ax, rows, bar, invalid), (7.6, 3.6)),
        ("02_gate.png", lambda ax: draw_gate(ax, rows, bar, invalid), (7.6, 3.9)),
        ("03_outcomes.png", lambda ax: draw_funnel(ax, rows), (6.4, 3.0)),
        ("04_shapes.png", lambda ax: draw_forest(ax, rows, bar, audit, invalid), (7.6, 3.6)),
    ]
    for name, fn, size in singles:
        fig, ax = plt.subplots(figsize=size, layout="none")
        fig.subplots_adjust(top=0.84, bottom=0.26, left=0.13, right=0.95)
        fn(ax)
        if foot:
            fig.text(0.015, 0.01, "\n".join(foot), fontsize=7, color=COLORS["muted"],
                     va="bottom", linespacing=1.6)
        path = out_dir / name
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    (out_dir / "FIGURES.md").write_text(_figures_md(rows, md, bar, written))
    return written


def write_suite(base: Path, out_dir: Path | None = None) -> list[Path]:
    """One figure across every run: four prompt revisions, one gate."""
    plt = _style()
    base = Path(base)
    runs = [d for d in sorted(base.iterdir()) if (d / "trials.jsonl").exists()]
    if not runs:
        return []
    out_dir = Path(out_dir) if out_dir else base / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    names, trials, share, accepted = [], [], [], []
    for run in runs:
        rows = load(run)
        names.append(run.name)
        trials.append(len(rows))
        complete = [r for r in rows if r["shapes_total"]]
        share.append(100 * sum(1 for r in complete if r["shapes_passed"] == r["shapes_total"])
                     / max(len(complete), 1))
        accepted.append(sum(1 for r in rows if r.get("ok")))

    fig = plt.figure(figsize=(9.6, 3.4), layout="none")
    gs = fig.add_gridspec(1, 3, top=0.60, bottom=0.22, left=0.05, right=0.99, wspace=0.35)
    panels = [
        (trials, "candidates run", "{:.0f}", False),
        (share, "correct on every shape", "{:.0f}%", True),
        (accepted, "cleared the gate", "{:.0f}", False),
    ]
    for col, (values, title, fmt, is_pct) in enumerate(panels):
        ax = fig.add_subplot(gs[0, col])
        _clean(ax)
        alpha = [0.35 + 0.65 * (v / max(values)) if max(values) else 0 for v in values]
        for i, (name, value) in enumerate(zip(names, values)):
            ax.bar(i, value, width=0.58, color=COLORS["accepted"], alpha=alpha[i],
                   edgecolor="none", zorder=2)
            ax.text(i, value, " " + fmt.format(value), ha="center", va="bottom",
                    fontsize=7.5, color=COLORS["ink"])
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels([_spaced(n) for n in names], fontsize=7)
        ax.set_yticks([])
        ax.set_ylim(0, max(values + [1]) * 1.25)
        _kicker(ax, title)

    fig.text(0.01, 0.94, "Four prompt revisions. Same corpus, same gate.",
             fontsize=16, color=COLORS["ink"], va="top", fontweight="medium")
    fig.text(0.01, 0.855,
             "r1 initial prompt · r2 verbatim copies · r3 mechanism rules + autotune "
             "template · r4 rmsnorm and silu_mul only",
             fontsize=8, color=COLORS["muted"], va="top")

    path = out_dir / "00_runs.png"
    fig.savefig(path)
    plt.close(fig)
    return [path]


def _figures_md(rows: list[dict], md: dict, bar: float, paths: list[Path]) -> str:
    h = headline(rows, md)
    lines = [
        f"# Figures — {md.get('run_name', 'run')}",
        "",
        "![summary](00_summary.png)",
        "",
        f"{h['trials']} candidates · {h['accepted']} shipped · "
        f"{h['seconds'] / 60:.0f} min. The gate: a candidate ships only when the "
        f"lower bound of its 95% bootstrap CI clears {bar:.2f}×, pooled over every "
        f"shape and round.",
        "",
        "| figure | what it shows |",
        "|---|---|",
        "| `00_summary.png` | the claim, its interval, and the search that produced it |",
        "| `01_search_curve.png` | every timed candidate; the step line is the best accepted |",
        "| `02_gate.png` | each candidate's median and CI, sorted — the decision, one row each |",
        "| `03_outcomes.png` | proposed → correct → shipped |",
        "| `04_shapes.png` | accepted kernels per shape, which is where a pooled number can hide |",
        "",
        "Regenerate with `python -m kernelwright.cli figures --run "
        f"checkpoints/kaggle-t4/{md.get('run_name', 'r3')}`.",
    ]
    return "\n".join(lines) + "\n"
