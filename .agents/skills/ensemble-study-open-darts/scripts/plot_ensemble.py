"""Figures of an ensemble study (``workflow: "ensemble"``) from its study folder.

    PYTHONPATH=<repo> <env>/bin/python plot_ensemble.py FIGURE STUDY --quantity WELL:QUANTITY [options]

fan          the quantity over the report times: members, P10 to P90 band, P50, and the 90 %
             bootstrap intervals of ``analysis.json`` at the final time
dist         the quantity at one report time (``--time``, default the last): cumulative
             distribution of the members with P10, P50, P90 and their 90 % bootstrap intervals
sensitivity  the indices of ``analysis.json``: Morris (ranking by mu* and the mu*-sigma plane) or
             Sobol (first and total order)
scatter      the quantity at one report time against each scalar input, with the Spearman rank
             correlation: the sensitivity view of Latin hypercube and Sobol designs
animate      the members in the order they finished: the fan filling in and the running P10,
             P50 and P90 of the final value settling (MP4, or GIF without ffmpeg; the last frame
             is also written as PNG)

``--quantity`` repeats for fan and dist (one panel each). Names, units and unit conversions of
quantities and inputs come from ``--label``, ``--unit`` and ``--scale``; percentiles are
statistical (P10 is the 10th percentile).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import spearmanr

from workflows import plotting as pl
from workflows.ensemble import bootstrap_percentiles
from workflows.members import DEFAULT_TARGETS

FIGURES = ("fan", "dist", "sensitivity", "scatter", "animate")
NAMES = ("P10", "P50", "P90")
DESIGNS = {
    "lhs": "Latin hypercube",
    "sobol_sequence": "Sobol sequence",
    "morris": "Morris",
    "saltelli": "Saltelli",
}
MEMBER_LINE = dict(color=pl.AXIS, lw=0.7, alpha=0.55)  # context: thin and light


def load(study: Path) -> dict:
    spec, manifest = (
        pl.read_json(study / "study.json"),
        pl.read_json(study / "manifest.json"),
    )
    if spec is None or manifest is None:
        sys.exit(
            f"{study}: no study.json and manifest.json; is this an ensemble study folder?"
        )
    return {
        "root": study,
        "spec": spec,
        "manifest": manifest,
        "analysis": pl.read_json(study / "analysis.json", {}),
        "results": pl.members(study),
        "names": [f"m{i:05d}" for i in range(manifest["n_members"])],
        "times": np.asarray(spec["observations"]["report_times"], dtype=float),
    }


def quantities(s: dict, args, single: bool = False) -> list:
    keys = sorted(
        {k for r in s["results"].values() for k in r["observation"]["values"]}
    )
    chosen = args.quantity or (keys if len(keys) <= (1 if single else 4) else [])
    if not chosen or any(key not in keys for key in chosen):
        sys.exit(f"--quantity: one{'' if single else ' or more'} of {keys}")
    if single and len(chosen) > 1:
        sys.exit(f"{args.figure} takes one --quantity")
    return chosen


def series(s: dict, key: str) -> np.ndarray:
    """Values of ``key``, members x report times; NaN for members without a result."""
    empty = [np.nan] * len(s["times"])
    rows = []
    for name in s["names"]:
        result = s["results"].get(name)
        rows.append(
            result["observation"]["values"].get(key, empty) if result else empty
        )
    return np.asarray(rows, dtype=float)


def intervals(s: dict, labels, key: str, k: int, values: np.ndarray) -> tuple:
    """P10, P50 and P90 of the shown ``values`` with their 90 % bootstrap intervals: those of
    ``analysis.json`` at report time ``k``, else recomputed the same way."""
    quantity = s["analysis"].get("quantities", {}).get(key, {})
    by_time = quantity.get("percentiles_by_time") or []
    if len(by_time) == len(s["times"]):
        entry = by_time[k]
    else:
        entry = quantity.get("percentiles") if k == len(s["times"]) - 1 else None
    if entry:
        factor, offset = labels.scale(key)
        out = {
            n: (
                factor * entry[n]["value"] + offset,
                sorted(factor * c + offset for c in entry[n]["ci90"]),
            )
            for n in NAMES
        }
        if factor < 0:  # the scaled 10th percentile is the original 90th
            out["P10"], out["P90"] = out["P90"], out["P10"]
        return out, "analysis.json"
    boot = bootstrap_percentiles(values, np.random.default_rng(0))
    return {n: (boot[n]["value"], boot[n]["ci90"]) for n in NAMES}, "recomputed"


def subtitle(ax, text: str) -> None:
    ax.annotate(
        text,
        (0, 1),
        xycoords="axes fraction",
        xytext=(0, 5),
        textcoords="offset points",
        fontsize=9,
        color=pl.INK2,
    )


def describe(s: dict, ok: int) -> str:
    design = s["manifest"]["design"]
    size = s["spec"]["design"].get("n") or s["manifest"]["n_members"]
    method = DESIGNS.get(design["method"], design["method"])
    return (
        f"{method} design, {ok} of {s['manifest']['n_members']} members ok (n = {size})"
    )


def fan(s, args, labels, plt):
    keys, t = quantities(s, args), s["times"] * args.time_scale
    if len(t) < 2:
        sys.exit("one report time only: use dist")
    fig, axes = plt.subplots(
        1,
        len(keys),
        figsize=(5.6 * len(keys) + 2.6, 4.6),
        layout="constrained",
        squeeze=False,
    )
    for ax, key in zip(axes[0], keys, strict=False):
        y = labels.values(key, series(s, key))
        y = y[~np.isnan(y).any(axis=1)]
        ax.plot(t, y.T, **MEMBER_LINE, zorder=1)
        p10, p50, p90 = np.percentile(y, [10, 50, 90], axis=0)
        ax.fill_between(t, p10, p90, color=pl.ACCENT, alpha=0.16, lw=0, zorder=2)
        for line, width in ((p10, 1.0), (p90, 1.0), (p50, 2.0)):
            ax.plot(t, line, color=pl.ACCENT, lw=width, zorder=3)
        ci, _ = intervals(s, labels, key, len(t) - 1, y[:, -1])
        for value, (low, high) in ci.values():
            ax.errorbar(
                t[-1],
                value,
                yerr=[[value - low], [high - value]],
                fmt="o",
                ms=7,
                color=pl.ACCENT,
                mec=pl.SURFACE,
                mew=1.5,
                ecolor=pl.INK,
                elinewidth=1.5,
                capsize=4,
                zorder=4,
            )
        ax.set(xlabel=args.time_label, ylabel=labels.axis(key))
        ax.set_xlim(t[0], t[-1] + 0.04 * (t[-1] - t[0]))
        ax.set_title(labels.name(key), loc="left", pad=20)
        unit = f" {labels.unit(key)}" if labels.unit(key) else ""
        finals = " · ".join(f"{n} {v:.4g}" for n, (v, _) in ci.items())
        subtitle(ax, f"at {pl.time_text(args, s['times'][-1])}: {finals}{unit}")
    handles = [
        Line2D([], [], color=pl.AXIS, lw=1, label=f"members ({len(y)})"),
        Patch(color=pl.ACCENT, alpha=0.2, label="P10 to P90"),
        Line2D([], [], color=pl.ACCENT, lw=2, label="P50"),
        Line2D(
            [],
            [],
            color=pl.INK,
            lw=1.5,
            marker="o",
            mfc=pl.ACCENT,
            mec=pl.SURFACE,
            label="90 % bootstrap interval at the final time",
        ),
    ]
    fig.legend(handles=handles, loc="outside right upper")
    if args.title:
        fig.suptitle(args.title)
    pl.note(fig, f"{describe(s, len(y))}. P10 is the 10th percentile.")
    return fig


def dist(s, args, labels, plt):
    keys, k = quantities(s, args), pl.time_index(s["times"], args.time)
    fig, axes = plt.subplots(
        1,
        len(keys),
        figsize=(6.0 * len(keys), 4.4),
        layout="constrained",
        squeeze=False,
    )
    for ax, key in zip(axes[0], keys, strict=False):
        v = labels.values(key, series(s, key)[:, k])
        v = np.sort(v[~np.isnan(v)])
        ax.step(
            np.r_[v[0], v],
            np.r_[0, np.arange(1, v.size + 1) / v.size],
            where="post",
            color=pl.ACCENT,
            lw=2,
        )
        ax.plot(v, np.full(v.size, -0.045), "|", color=pl.MUTED, ms=8, mew=1)
        ci, source = intervals(s, labels, key, k, v)
        span = (v[-1] - v[0]) or 1.0
        for q, (name, (value, (low, high))) in zip(
            (0.1, 0.5, 0.9), ci.items(), strict=False
        ):
            ax.plot(
                [low, high], [q, q], color=pl.INK, lw=3, solid_capstyle="butt", zorder=3
            )
            ax.plot(
                value, q, "o", ms=9, color=pl.ACCENT, mec=pl.SURFACE, mew=2, zorder=4
            )
            right = high < v[0] + 0.6 * span
            ax.annotate(
                f"{name} {value:.4g} [{low:.4g}, {high:.4g}]",
                (high if right else low, q),
                xytext=(8 if right else -8, 0),
                textcoords="offset points",
                ha="left" if right else "right",
                va="center",
                fontsize=9,
                color=pl.INK2,
            )
        ax.set(
            xlabel=labels.axis(key), ylabel="Cumulative probability", ylim=(-0.09, 1.04)
        )
        ax.set_title(
            f"{labels.name(key)} at {pl.time_text(args, s['times'][k])}", loc="left"
        )
    if args.title:
        fig.suptitle(args.title)
    pl.note(
        fig,
        f"{describe(s, v.size)}. Black bars: 90 % bootstrap intervals ({source}); "
        "ticks at the bottom: the members. P10 is the 10th percentile.",
    )
    return fig


def morris(ax_rank, ax_plane, entry, labels, key):
    factor = abs(labels.scale(key)[0])
    names = sorted(entry, key=lambda n: entry[n]["mu_star"], reverse=True)
    mu = factor * np.array([entry[n]["mu_star"] for n in names])
    sigma = factor * np.array([entry[n]["sigma"] for n in names])
    unit = f" [{labels.unit(key)}]" if labels.unit(key) else ""
    rows = np.arange(len(names))
    ax_rank.barh(rows, mu, height=0.32, color=pl.ACCENT)
    for row, value in zip(rows, mu, strict=False):
        ax_rank.annotate(
            f"{value:.3g}",
            (value, row),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color=pl.INK2,
        )
    ax_rank.set_yticks(rows, [labels.name(n) for n in names])
    ax_rank.invert_yaxis()
    ax_rank.grid(axis="y", visible=False)
    ax_rank.set(xlim=(0, 1.2 * mu.max()), xlabel=f"μ*, mean absolute effect{unit}")
    ax_rank.set_title("Ranking", loc="left")
    top = 1.15 * max(mu.max(), sigma.max())
    for ratio in (0.1, 0.5, 1.0):
        ax_plane.plot([0, top], [0, ratio * top], color=pl.AXIS, lw=1, zorder=1)
        ax_plane.annotate(
            f"σ/μ* = {ratio:g}",
            (top, ratio * top),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=pl.MUTED,
            annotation_clip=False,
        )
    ax_plane.scatter(
        mu, sigma, s=70, color=pl.ACCENT, edgecolors=pl.SURFACE, linewidths=2, zorder=3
    )
    for name, x, y in zip(names, mu, sigma, strict=False):
        ax_plane.annotate(
            labels.name(name),
            (x, y),
            xytext=(6, 5),
            textcoords="offset points",
            fontsize=9,
            color=pl.INK2,
        )
    ax_plane.set(
        xlim=(0, top),
        ylim=(0, top),
        xlabel=f"μ*{unit}",
        ylabel=f"σ, spread of the effects{unit}",
    )
    ax_plane.set_title("Linearity and interaction", loc="left")
    return (
        "Morris elementary effects per normalized input range at the final report time. "
        "σ/μ* below 0.1: nearly linear; above 1: non-linear or interacting."
    )


def sobol(ax, entry, labels, n_base):
    names = sorted(entry, key=lambda n: entry[n]["ST"], reverse=True)
    largest = max(max(v["S1"], v["ST"]) for v in entry.values())
    rows, height = np.arange(len(names)), 0.28
    for shift, index, color, label in (
        (-height / 2, "S1", pl.ACCENT, "first order S1 (alone)"),
        (height / 2, "ST", pl.SECOND, "total order ST (with interactions)"),
    ):
        values = np.array([entry[n][index] for n in names])
        ax.barh(rows + shift, values, height=height, color=color, label=label)
        for row, value in zip(rows + shift, values, strict=False):
            ax.annotate(
                f"{value:.2f}",
                (max(value, 0), row),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=pl.INK2,
            )
    ax.axvline(0, color=pl.AXIS, lw=1)
    ax.set_yticks(rows, [labels.name(n) for n in names])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    upper = max(1.0, largest) * 1.12
    ax.set(xlabel="Share of the variance", xlim=(min(0, ax.get_xlim()[0]), upper))
    ax.legend(loc="lower right")
    return (
        f"Sobol indices (Saltelli and Jansen estimators, {n_base} base samples) at the final "
        "report time, without intervals: estimates above 1 or ST below S1 are sampling noise. "
        "ST minus S1: the share through interactions."
    )


def sensitivity(s, args, labels, plt):
    (key,) = quantities(s, args, single=True)
    entry = s["analysis"].get("quantities", {}).get(key, {})
    if "error" not in entry.get("morris", {"error": 1}):
        size = len(entry["morris"])
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.5, max(3.8, 0.45 * size + 2.4)), layout="constrained"
        )
        text = morris(ax1, ax2, entry["morris"], labels, key)
    elif "error" not in entry.get("sobol", {"error": 1}):
        size = len(entry["sobol"])
        fig, ax = plt.subplots(
            figsize=(7.5, max(3.4, 0.7 * size + 1.8)), layout="constrained"
        )
        text = sobol(ax, entry["sobol"], labels, s["spec"]["design"].get("n_base"))
    else:
        reason = entry.get("morris", entry.get("sobol", {})).get("error", "")
        sys.exit(
            f"analysis.json has no sensitivity indices for {key} {reason}; "
            "Morris or Saltelli designs give them, use scatter for the others"
        )
    fig.suptitle(args.title or f"Sensitivity of {labels.name(key)}")
    pl.note(fig, text)
    return fig


def scalar_inputs(s: dict, args) -> list:
    """(name, realization key, log axis) of the scalar inputs, in the order of the spec."""
    inputs = []
    for p in s["spec"]["parameters"]:
        if p["family"] in ("ScalarParam", "LogScalarParam", "IndexParam") and (
            not args.input or p["name"] in args.input
        ):
            target = p["args"].get(
                "target", DEFAULT_TARGETS.get(p["family"], p["name"])
            )
            inputs.append((p["name"], target, p["family"] == "LogScalarParam"))
    if not inputs:
        sys.exit("--input: no scalar input of this study matches")
    return inputs


def scatter(s, args, labels, plt):
    (key,) = quantities(s, args, single=True)
    k, inputs = pl.time_index(s["times"], args.time), scalar_inputs(s, args)
    y = labels.values(key, series(s, key)[:, k])
    cols = min(3, len(inputs))
    rows = -(-len(inputs) // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.5 * cols, 3.9 * rows),
        layout="constrained",
        squeeze=False,
        sharey=True,
    )
    for ax, (name, target, log) in zip(axes.flat, inputs, strict=False):
        x = np.array(
            [
                s["results"][n]["realization"].get(target, np.nan)
                if n in s["results"]
                else np.nan
                for n in s["names"]
            ],
            dtype=float,
        )
        x = labels.values(name, x)
        ok = ~np.isnan(x) & ~np.isnan(y)
        rho = spearmanr(x[ok], y[ok]).statistic
        ax.scatter(
            x[ok], y[ok], s=36, color=pl.ACCENT, edgecolors=pl.SURFACE, linewidths=1
        )
        if log:
            pl.log_axis(ax, x[ok])
        ax.set_xlabel(labels.axis(name))
        ax.set_title(f"Spearman ρ = {rho:+.2f}", loc="left", fontsize=10)
    for ax in axes.flat[len(inputs) :]:
        ax.set_visible(False)
    for row in axes:
        row[0].set_ylabel(labels.axis(key))
    fig.suptitle(
        args.title
        or f"{labels.name(key)} at {pl.time_text(args, s['times'][k])} against the inputs"
    )
    pl.note(fig, f"{describe(s, int(ok.sum()))}. ρ: rank correlation, from -1 to 1.")
    return fig


def animate(s, args, labels, plt):
    (key,) = quantities(s, args, single=True)
    y, t = labels.values(key, series(s, key)), s["times"] * args.time_scale
    order, ends = pl.finish_order(s["root"])
    finished = [n for n in order if n in s["names"]] or s["names"]
    finished = [n for n in finished if not np.isnan(y[s["names"].index(n)]).any()]
    rows = [s["names"].index(n) for n in finished]
    y, final = y[rows], y[rows, -1]
    n_all = len(rows)
    running = np.array(
        [np.percentile(final[:n], [10, 50, 90]) for n in range(1, n_all + 1)]
    )
    ci, _ = intervals(s, labels, key, len(t) - 1, final)
    frames = sorted(
        {int(n) for n in np.linspace(2, n_all, min(args.frames, n_all - 1))}
    )
    low, high = np.nanmin(y), np.nanmax(y)
    pad = 0.05 * ((high - low) or 1.0)
    edges = [final.min(), final.max()] + [c for _, pair in ci.values() for c in pair]
    final_low, final_high = min(edges), max(edges)
    final_pad = 0.08 * ((final_high - final_low) or 1.0)
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=pl.VIDEO_SIZE,
        layout="constrained",
        gridspec_kw={"width_ratios": [1.35, 1]},
    )
    if args.title:
        fig.suptitle(args.title)

    def draw(n):
        for ax in (ax1, ax2):
            ax.clear()
        ax1.plot(t, y[:n].T, **MEMBER_LINE)
        if n >= 3 and len(t) > 1:
            p10, p50, p90 = np.percentile(y[:n], [10, 50, 90], axis=0)
            ax1.fill_between(t, p10, p90, color=pl.ACCENT, alpha=0.16, lw=0)
            for line, width in ((p10, 1.0), (p90, 1.0), (p50, 2.0)):
                ax1.plot(t, line, color=pl.ACCENT, lw=width)
        elapsed = f", {ends[finished[n - 1]]:.0f} s" if finished[n - 1] in ends else ""
        ax1.set(
            xlim=(t[0], t[-1] + 0.02 * (t[-1] - t[0])),
            ylim=(low - pad, high + pad),
            xlabel=args.time_label,
            ylabel=labels.axis(key),
        )
        ax1.set_title(
            f"{labels.name(key)}: {n} of {n_all} members finished{elapsed}", loc="left"
        )
        for low_ci, high_ci in (c for _, c in ci.values()):
            ax2.axhspan(low_ci, high_ci, color=pl.AXIS, alpha=0.45, lw=0)
        count = np.arange(1, n + 1)
        for j, name in enumerate(NAMES):
            ax2.plot(
                count,
                running[:n, j],
                color=pl.ACCENT if j == 1 else pl.ACCENT_LIGHT,
                lw=2 if j == 1 else 1.4,
            )
            ax2.annotate(
                f"{name} {running[n - 1, j]:.4g}",
                (n, running[n - 1, j]),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color=pl.INK2,
            )
        ax2.set(
            xlim=(1, n_all * 1.12),
            ylim=(final_low - final_pad, final_high + final_pad),
            xlabel="Members finished",
            ylabel=f"{labels.axis(key)} at {pl.time_text(args, s['times'][-1])}",
        )
        ax2.set_title("Running percentiles; gray: final 90 % intervals", loc="left")

    return pl.save_animation(fig, draw, frames, pl.output(args, video=True), args.fps)


def main(argv=None):
    parser = pl.arguments(__doc__, FIGURES)
    parser.add_argument("--quantity", action="append", metavar="WELL:QUANTITY")
    parser.add_argument(
        "--time", type=float, help="report time in days (dist, scatter)"
    )
    parser.add_argument(
        "--input", action="append", help="scalar input to show (scatter)"
    )
    args = parser.parse_args(argv)
    plt, labels = pl.pyplot(), pl.Labels(args)
    s = load(Path(args.study))
    if args.figure == "animate":
        return animate(s, args, labels, plt)
    figure = {"fan": fan, "dist": dist, "sensitivity": sensitivity, "scatter": scatter}
    fig = figure[args.figure](s, args, labels, plt)
    return pl.save(fig, pl.output(args), args.dpi)


if __name__ == "__main__":
    main()
