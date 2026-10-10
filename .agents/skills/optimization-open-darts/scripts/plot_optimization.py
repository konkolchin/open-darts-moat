"""Figures of an optimization from its candidates: an ``optimize`` study folder (well placement, or
a grid study: the scenario mean of each candidate, ``--x`` and ``--y`` naming two decisions; a
pair such as ``well_ij`` fills both axes), an ensemble study swept over the decision variables
(``--objective WELL:QUANTITY`` at ``--time``), or a CSV table with one row per candidate
(``--objective``, ``--x`` and ``--y`` name its columns; optional columns ``name`` and ``feasible``).

    PYTHONPATH=<repo> <env>/bin/python plot_optimization.py FIGURE SOURCE [options]

map      the objective over two decision variables (the well position, or ``--x`` and ``--y``):
         best and top candidates, failed or infeasible ones, the baseline, the other wells
ranking  every feasible candidate sorted by objective against the baseline: how flat the optimum
         is and how many candidates beat the baseline
compare  a quantity over time for the baseline, the best and the next candidates (study sources;
         default for placement: cumulative oil of the producers, the objective itself; a grid
         study: their members of the first scenario)
animate  the search in the order the candidates finished: the map filling in and the best value
         so far (MP4, or GIF without ffmpeg; the last frame is also written as PNG)

The objective is maximized unless ``--minimize``. Its name, unit and scaling come from
``--label``, ``--unit`` and ``--scale`` under the key ``objective`` (placement), the quantity key
(ensemble) or the column name (table); the decision variables likewise under their names.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

from workflows import plotting as pl
from workflows.members import DEFAULT_TARGETS

FIGURES = ("map", "ranking", "compare", "animate")


def canonical(decisions: dict) -> str:
    return json.dumps(decisions, sort_keys=True)


def from_optimize(study: Path, args, labels) -> dict:
    candidates = pl.read_json(study / "candidates.json")
    summary = pl.read_json(study / "optimize_summary.json", {})
    geometry = pl.read_json(study / "geometry.json") or pl.read_json(
        study / "inputs" / "geometry.json", {}
    )
    wells = {name: w["xyz"][:2] for name, w in geometry.get("wells", {}).items()}
    well, rows, baseline = summary.get("well"), [], None
    for c in candidates:
        value = (
            None
            if c.get("objective") is None
            else float(labels.values("objective", c["objective"]))
        )
        if c["member"] == "baseline":
            x, y = wells.get(well, (np.nan, np.nan))
            baseline = {"name": "baseline", "x": x, "y": y, "objective": value}
        else:
            rows.append(
                {
                    "name": c["member"],
                    "x": c["xyz"][0],
                    "y": c["xyz"][1],
                    "objective": value,
                    "feasible": bool(c.get("feasible")) and value is not None,
                    "text": f"cell {c['cell']}",
                }
            )
    return {
        "rows": rows,
        "baseline": baseline,
        "keys": ("x", "y"),
        "objective": "objective",
        "default_names": {"objective": summary.get("objective", "objective")},
        "default_units": {"x": "m", "y": "m"},
        "study": study,
        "placement": True,
        "wells": {n: xy for n, xy in wells.items() if n != well},
        "summary": summary,
    }


def from_grid(study: Path, args, labels) -> dict:
    from workflows.executor import realization_hash

    candidates = pl.read_json(study / "candidates.json")
    summary = pl.read_json(study / "optimize_summary.json", {})
    scenarios = pl.read_json(study / "manifest.json", {}).get("scenarios") or [{}]
    decisions = candidates[0]["decisions"]
    pair = next(
        (k for k, v in decisions.items() if isinstance(v, list) and len(v) == 2), None
    )
    scalars = [k for k, v in decisions.items() if isinstance(v, int | float)]
    if args.x or args.y or (not pair and len(scalars) > 1):
        keys = (args.x or scalars[0], args.y or scalars[-1])
        if any(k not in scalars for k in keys) or len(scalars) < 2:
            sys.exit(f"--x and --y: two of the scalar decisions {scalars}")

        def xy(d):
            return float(d[keys[0]]), float(d[keys[1]])
    elif pair:
        keys = (f"{pair}[0]", f"{pair}[1]")

        def xy(d):
            return float(d[pair][0]), float(d[pair][1])
    else:  # fewer than two decisions to draw: candidates in a row (ranking and compare work)
        keys = ("candidate", "candidate")
        order = {canonical(c["decisions"]): i for i, c in enumerate(candidates)}

        def xy(d):
            return float(order.get(canonical(d), np.nan)), 0.0

    rows = []
    for c in candidates:
        value = c.get("mean")
        value = None if value is None else float(labels.values("objective", value))
        x, y = xy(c["decisions"])
        members = c.get("members") or [{"member": f"candidate {c['candidate']}"}]
        rows.append(
            {
                "name": members[0]["member"],  # its member of the first scenario
                "x": x,
                "y": y,
                "objective": value,
                "feasible": bool(c.get("feasible")) and value is not None,
                "text": ", ".join(f"{k} {v}" for k, v in c["decisions"].items()),
            }
        )
    base = summary.get("baseline", {})
    position = base.get("decisions", {})
    known = set(position) >= set(decisions)
    member = "m" + realization_hash({**scenarios[0], **position})[:12]
    baseline = {
        "name": member,
        "x": xy(position)[0] if known else np.nan,
        "y": xy(position)[1] if known else np.nan,
        "objective": None
        if base.get("mean") is None
        else float(labels.values("objective", base["mean"])),
    }
    name = summary.get("objective", {}).get("name", "objective")
    return {
        "rows": rows,
        "baseline": baseline,
        "baseline_member": member,
        "keys": keys,
        "objective": "objective",
        "default_names": {"objective": f"{name} (mean over scenarios)"},
        "default_units": {},
        "study": study,
        "placement": False,
        "wells": {},
        "summary": summary,
    }


def from_ensemble(study: Path, args, labels) -> dict:
    spec = pl.read_json(study / "study.json")
    if not args.objective:
        sys.exit("an ensemble source needs --objective WELL:QUANTITY")
    scalars = {
        p["name"]: p["args"].get("target", DEFAULT_TARGETS.get(p["family"], p["name"]))
        for p in spec["parameters"]
        if p["family"] in ("ScalarParam", "LogScalarParam", "IndexParam")
    }
    keys = (args.x or list(scalars)[0], args.y or list(scalars)[-1])
    if any(key not in scalars for key in keys) or len(scalars) < 2:
        sys.exit(f"--x and --y: two of the scalar inputs {list(scalars)}")
    k = pl.time_index(spec["observations"]["report_times"], args.time)
    rows = []
    for name, result in sorted(pl.members(study).items()):
        series = result["observation"]["values"].get(args.objective)
        value = (
            None if series is None else float(labels.values(args.objective, series[k]))
        )
        x, y = (float(result["realization"][scalars[key]]) for key in keys)
        rows.append(
            {
                "name": name,
                "x": x,
                "y": y,
                "objective": value,
                "feasible": value is not None and np.isfinite(value),
                "text": f"{x:.4g}, {y:.4g}",
            }
        )
    baseline = (
        None
        if args.baseline is None
        else {"name": "baseline", "x": np.nan, "y": np.nan, "objective": args.baseline}
    )
    when = pl.time_text(args, spec["observations"]["report_times"][k])
    return {
        "rows": rows,
        "baseline": baseline,
        "keys": keys,
        "objective": args.objective,
        "default_names": {},
        "default_units": {},
        "study": study,
        "placement": False,
        "wells": {},
        "when": when,
    }


def from_table(path: Path, args, labels) -> dict:
    if not (args.objective and args.x and args.y):
        sys.exit("a table needs --objective, --x and --y column names")
    rows = []
    with open(path, newline="", encoding="utf-8") as handle:
        for i, row in enumerate(csv.DictReader(handle)):
            text = row.get(args.objective, "")
            value = (
                float(labels.values(args.objective, float(text)))
                if text.strip()
                else None
            )
            feasible = row.get("feasible", "true").strip().lower() in (
                "1",
                "true",
                "yes",
            )
            x, y = float(row[args.x]), float(row[args.y])
            rows.append(
                {
                    "name": row.get("name") or f"row {i + 1}",
                    "x": x,
                    "y": y,
                    "objective": value,
                    "feasible": feasible and value is not None,
                    "text": row.get("name") or f"{x:.4g}, {y:.4g}",
                }
            )
    baseline = (
        None
        if args.baseline is None
        else {"name": "baseline", "x": np.nan, "y": np.nan, "objective": args.baseline}
    )
    return {
        "rows": rows,
        "baseline": baseline,
        "keys": (args.x, args.y),
        "objective": args.objective,
        "default_names": {},
        "default_units": {},
        "study": None,
        "placement": False,
        "wells": {},
    }


def load(args, labels) -> dict:
    source = Path(args.study)
    if source.suffix == ".csv":
        o = from_table(source, args, labels)
    elif (source / "candidates.json").exists():
        grid = "decisions" in (pl.read_json(source / "candidates.json") or [{}])[0]
        o = (from_grid if grid else from_optimize)(source, args, labels)
    elif (source / "manifest.json").exists():
        o = from_ensemble(source, args, labels)
    else:
        sys.exit(
            f"{source}: not an optimize or ensemble study folder, nor a .csv table"
        )
    for key, text in o["default_names"].items():
        labels.names.setdefault(key, text)
    for key, text in o["default_units"].items():
        labels.units.setdefault(key, text)
    feasible = [r for r in o["rows"] if r["feasible"]]
    if not feasible:
        sys.exit("no feasible candidate with an objective value")
    o["ranked"] = sorted(
        feasible, key=lambda r: r["objective"], reverse=not args.minimize
    )
    return o


def better(o: dict, args, value: float) -> bool:
    base = o["baseline"]["objective"] if o["baseline"] else None
    return base is not None and (value < base if args.minimize else value > base)


def summary_text(o: dict, args, labels) -> str:
    best, base = o["ranked"][0], o["baseline"]
    n_feasible, n_all = len(o["ranked"]), len(o["rows"])
    unit = f" {labels.unit(o['objective'])}" if labels.unit(o["objective"]) else ""
    text = (
        f"{n_feasible} of {n_all} candidates feasible; best {pl.number(best['objective'])}"
        f"{unit} ({best['text']})"
    )
    if base and base["objective"] is not None:
        wins = sum(better(o, args, r["objective"]) for r in o["ranked"])
        text += f"; baseline {pl.number(base['objective'])}{unit}, beaten by {wins}"
    return text


def draw_map(ax, o, args, labels, rows, best_so_far=None, norm=None):
    """Candidates colored by objective, the top ones ringed, the best starred, failed ones
    crossed, the baseline position and the other wells; returns the scatter for a colorbar."""
    size = 70 if len(o["rows"]) <= 150 else 32
    feasible = sorted(
        (r for r in rows if r["feasible"]),
        key=lambda r: r["objective"],
        reverse=args.minimize,
    )  # the best drawn last, on top
    failed = [r for r in rows if not r["feasible"]]
    points = None
    if feasible:
        points = ax.scatter(
            [r["x"] for r in feasible],
            [r["y"] for r in feasible],
            c=[r["objective"] for r in feasible],
            cmap=pl.blues(),
            norm=norm,
            s=size,
            edgecolors=pl.SURFACE,
            linewidths=0.8,
            zorder=2,
        )
    if failed:
        ax.scatter(
            [r["x"] for r in failed],
            [r["y"] for r in failed],
            marker="x",
            color=pl.CRITICAL,
            s=0.8 * size,
            linewidths=1.5,
            zorder=2,
            label=f"failed or infeasible ({len(failed)})",
        )
    if o["wells"]:
        xy = np.array(list(o["wells"].values()))
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            marker="^",
            s=26,
            color=pl.MUTED,
            zorder=3,
            label="other wells",
        )
    base = o["baseline"]
    if base and np.isfinite(base["x"]):
        ax.scatter(
            base["x"],
            base["y"],
            s=3 * size,
            facecolors="none",
            edgecolors=pl.INK,
            linewidths=2,
            zorder=4,
            label="baseline position",
        )
    if best_so_far is None:
        top = o["ranked"][: args.top]
        ax.scatter(
            [r["x"] for r in top],
            [r["y"] for r in top],
            s=3.2 * size,
            facecolors="none",
            edgecolors=pl.INK,
            linewidths=1.2,
            zorder=4,
            label=f"top {len(top)}",
        )
        best_so_far = o["ranked"][0]
    ax.scatter(
        best_so_far["x"],
        best_so_far["y"],
        marker="*",
        s=5 * size,
        color=pl.INK,
        edgecolors=pl.SURFACE,
        linewidths=1.5,
        zorder=5,
        label="best",
    )
    ax.annotate(
        pl.number(best_so_far["objective"]),
        (best_so_far["x"], best_so_far["y"]),
        xytext=(9, 7),
        textcoords="offset points",
        fontsize=9,
        color=pl.INK,
    )
    xk, yk = o["keys"]
    ax.set(xlabel=labels.axis(xk), ylabel=labels.axis(yk))
    if o["placement"]:
        ax.set_aspect("equal")
    return points


def figure_map(o, args, labels, plt):
    xs, ys = [r["x"] for r in o["rows"]], [r["y"] for r in o["rows"]]
    aspect = (
        (max(ys) - min(ys)) / ((max(xs) - min(xs)) or 1.0) if o["placement"] else 0.75
    )
    wide = aspect < 0.6
    width = 11.0 if wide else 9.0
    fig, ax = plt.subplots(
        figsize=(width, min(9.0, max(3.8, 0.8 * width * aspect + 2.4))),
        layout="constrained",
    )
    points = draw_map(ax, o, args, labels, o["rows"])
    fig.colorbar(
        points,
        ax=ax,
        label=labels.axis(o["objective"]),
        shrink=0.9 if wide else 0.8,
        location="bottom" if wide else "right",
        aspect=40 if wide else 25,
    )
    fig.legend(loc="outside right upper")
    xk, yk = o["keys"]
    when = f" at {o['when']}" if o.get("when") else ""
    ax.set_title(
        args.title
        or f"{labels.name(o['objective'])}{when} by "
        f"{labels.name(xk)} and {labels.name(yk)}",
        loc="left",
    )
    pl.note(fig, summary_text(o, args, labels))
    return fig


def ranking(o, args, labels, plt):
    fig, ax = plt.subplots(figsize=(9.0, 4.8), layout="constrained")
    values = np.array([r["objective"] for r in o["ranked"]])
    rank = np.arange(1, values.size + 1)
    top = min(args.top, values.size)
    ax.plot(
        rank[top:],
        values[top:],
        "o",
        ms=5,
        color=pl.AXIS,
        mec=pl.SURFACE,
        mew=0.8,
        label="candidates",
    )
    ax.plot(
        rank[:top],
        values[:top],
        "o",
        ms=7,
        color=pl.ACCENT,
        mec=pl.SURFACE,
        mew=1.5,
        label=f"top {top}",
    )
    base = o["baseline"]
    if base and base["objective"] is not None:
        ax.axhline(base["objective"], color=pl.INK2, lw=1.2)
        ax.annotate(
            f"baseline {pl.number(base['objective'])}",
            (values.size, base["objective"]),
            xytext=(0, 4),
            textcoords="offset points",
            ha="right",
            fontsize=9,
            color=pl.INK2,
        )
    xk, yk = o["keys"]
    decision = (
        "candidate" if o["placement"] else f"{labels.name(xk)}, {labels.name(yk)}"
    )
    lines = [f"{decision}: {labels.name(o['objective'])}"] + [
        f"{i + 1}. {r['text']}: {pl.number(r['objective'])}"
        for i, r in enumerate(o["ranked"][:top])
    ]
    ax.text(
        0.98,
        0.97,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9,
        color=pl.INK2,
        linespacing=1.5,
    )
    ax.set(xlabel="Rank", ylabel=labels.axis(o["objective"]), xlim=(0, values.size + 1))
    ax.legend(loc="lower left")
    ax.set_title(
        args.title or f"Candidates ranked by {labels.name(o['objective'])}", loc="left"
    )
    pl.note(fig, summary_text(o, args, labels))
    return fig


def cumulative(times, rates) -> np.ndarray:
    """Cumulative of a rate from time zero, the first rate held from zero (as the objective)."""
    t = np.concatenate([[0.0], times])
    r = np.concatenate([rates[:1], rates])
    return np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])[1:]


def compare(o, args, labels, plt):
    if o["study"] is None:
        sys.exit("compare needs a study folder with member results, not a table")
    results = pl.members(o["study"])
    keys, total, run_sum = args.quantity, args.cumulative, bool(args.sum)
    if (
        not keys and o["placement"]
    ):  # the placement objective: cumulative oil of the producers
        keys = [f"{p}:oil_rate" for p in o["summary"].get("producers", [])]
        total, run_sum = True, True
        for key in keys:
            labels.scales.setdefault(key, [-1.0])  # producer rates are negative
        labels.names.setdefault("sum", "Cumulative oil of the producers")
    if not keys:
        sys.exit("--quantity: one or more WELL:QUANTITY keys of the member results")
    text = {r["name"]: r["text"] for r in o["ranked"]}
    top = [r["name"] for r in o["ranked"][: min(args.top, 3)]]
    base = o.get("baseline_member", "baseline")
    lines = [(base, "baseline", pl.INK2, 2.0)] if base in results else []
    lines.append((top[0], f"best: {text[top[0]]}", pl.ACCENT, 2.4))
    lines += [
        (
            name,
            f"next: {', '.join(text[n] for n in top[1:])}" if i == 0 else "_",
            pl.ACCENT_LIGHT,
            1.4,
        )
        for i, name in enumerate(top[1:])
    ]
    panels = ["sum"] if run_sum else keys
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(6.4 * len(panels) + 2.4, 4.6),
        layout="constrained",
        squeeze=False,
    )
    for ax, panel in zip(axes[0], panels, strict=False):
        for name, label, color, width in lines:
            observation = results[name]["observation"]
            times = np.asarray(observation["time"], dtype=float)
            values = np.sum(
                [
                    labels.values(key, observation["values"][key])
                    for key in (keys if panel == "sum" else [panel])
                ],
                axis=0,
            )
            if total:
                times, values = np.r_[0.0, times], np.r_[0.0, cumulative(times, values)]
            ax.plot(times * args.time_scale, values, color=color, lw=width, label=label)
            if color != pl.ACCENT_LIGHT:  # end values of the baseline and the best
                ax.annotate(
                    pl.number(values[-1]),
                    (times[-1] * args.time_scale, values[-1]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=pl.INK2,
                )
        ax.set(xlabel=args.time_label, ylabel=labels.axis(args.sum or panel))
        ax.set_title(labels.name(args.sum or panel), loc="left")
    fig.legend(*axes[0][0].get_legend_handles_labels(), loc="outside right upper")
    if args.title:
        fig.suptitle(args.title)
    pl.note(
        fig,
        ("Cumulative from time zero. " if total else "")
        + summary_text(o, args, labels),
    )
    return fig


def animate(o, args, labels, plt):
    from matplotlib.colors import Normalize

    order = [n for n in (pl.finish_order(o["study"])[0] if o["study"] else [])]
    by_name = {r["name"]: r for r in o["rows"]}
    rows = [by_name[n] for n in order if n in by_name] or o["rows"]
    values = [r["objective"] for r in o["ranked"]]
    norm = Normalize(min(values), max(values))
    sign = -1.0 if args.minimize else 1.0
    best, trace = [], []
    for r in rows:
        if r["feasible"] and (
            not best or sign * r["objective"] > sign * best[-1]["objective"]
        ):
            best.append(r)
        elif best:
            best.append(best[-1])
        else:
            best.append(None)
        trace.append(best[-1]["objective"] if best[-1] else np.nan)
    frames = sorted(
        {int(n) for n in np.linspace(1, len(rows), min(args.frames, len(rows)))}
    )
    xs, ys = [r["x"] for r in o["rows"]], [r["y"] for r in o["rows"]]
    wide = o["placement"] and (max(ys) - min(ys)) < 0.6 * (max(xs) - min(xs))
    ratios = {
        "height_ratios" if wide else "width_ratios": [1.1, 1] if wide else [1.25, 1]
    }
    fig, (ax1, ax2) = plt.subplots(
        2 if wide else 1,
        1 if wide else 2,
        figsize=pl.VIDEO_SIZE,
        layout="constrained",
        gridspec_kw=ratios,
    )
    if args.title:
        fig.suptitle(args.title)
    pad_x, pad_y = 0.05 * (max(xs) - min(xs) or 1), 0.05 * (max(ys) - min(ys) or 1)
    base = o["baseline"]

    def draw(n):
        for ax in (ax1, ax2):
            ax.clear()
        ax1.scatter(xs, ys, s=10, color=pl.GRID, zorder=1)
        if best[n - 1]:
            draw_map(ax1, o, args, labels, rows[:n], best_so_far=best[n - 1], norm=norm)
        ax1.set(
            xlim=(min(xs) - pad_x, max(xs) + pad_x),
            ylim=(min(ys) - pad_y, max(ys) + pad_y),
        )
        ax1.set_title(f"{n} of {len(rows)} candidates evaluated", loc="left")
        done = [r for r in rows[:n] if r["feasible"]]
        ax2.plot(
            [rows.index(r) + 1 for r in done],
            [r["objective"] for r in done],
            "o",
            ms=4,
            color=pl.AXIS,
        )
        ax2.step(np.arange(1, n + 1), trace[:n], where="post", color=pl.ACCENT, lw=2)
        if base and base["objective"] is not None:
            ax2.axhline(base["objective"], color=pl.INK2, lw=1.2)
            ax2.annotate(
                "baseline",
                (len(rows), base["objective"]),
                xytext=(0, 4),
                textcoords="offset points",
                ha="right",
                fontsize=9,
                color=pl.INK2,
            )
        if np.isfinite(trace[n - 1]):
            ax2.annotate(
                f"best {pl.number(trace[n - 1])}",
                (n, trace[n - 1]),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=9,
                color=pl.INK,
            )
        ax2.set(
            xlim=(0, len(rows) + 1),
            ylim=(
                norm.vmin - 0.05 * (norm.vmax - norm.vmin),
                norm.vmax + 0.08 * (norm.vmax - norm.vmin),
            ),
            xlabel="Candidates evaluated",
            ylabel=labels.axis(o["objective"]),
        )
        ax2.set_title("Best so far (line) and every candidate (dots)", loc="left")

    return pl.save_animation(fig, draw, frames, pl.output(args, video=True), args.fps)


def main(argv=None):
    parser = pl.arguments(__doc__, FIGURES)
    parser.add_argument(
        "--objective", help="WELL:QUANTITY (ensemble) or column (table)"
    )
    parser.add_argument(
        "--x", help="decision variable on the x axis (input name or column)"
    )
    parser.add_argument(
        "--y", help="decision variable on the y axis (input name or column)"
    )
    parser.add_argument(
        "--time", type=float, help="report time in days (ensemble source)"
    )
    parser.add_argument(
        "--minimize", action="store_true", help="lower objective is better"
    )
    parser.add_argument(
        "--baseline", type=float, help="baseline objective (ensemble, table)"
    )
    parser.add_argument("--top", type=int, default=5, help="candidates to highlight")
    parser.add_argument(
        "--quantity",
        action="append",
        metavar="WELL:QUANTITY",
        help="compare: quantity to plot",
    )
    parser.add_argument(
        "--sum", metavar="NAME", help="compare: plot the sum of the quantities"
    )
    parser.add_argument(
        "--cumulative", action="store_true", help="compare: cumulative from 0"
    )
    args = parser.parse_args(argv)
    plt, labels = pl.pyplot(), pl.Labels(args)
    o = load(args, labels)
    if args.figure == "animate":
        return animate(o, args, labels, plt)
    figure = {"map": figure_map, "ranking": ranking, "compare": compare}
    fig = figure[args.figure](o, args, labels, plt)
    return pl.save(fig, pl.output(args), args.dpi)


if __name__ == "__main__":
    main()
