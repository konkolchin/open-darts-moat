"""Figures of an ES-MDA history match (``workflow: "hm-esmda"``) from its study folder.

    PYTHONPATH=<repo> <env>/bin/python plot_history_match.py FIGURE STUDY [options]

match    observed data with their noise (filled: assimilated, open: held out) against the prior
         and the posterior ensemble predictions, and the noise-free truth of a twin
steps    per assimilation step: data mismatch of every member, held-out error and coverage,
         parameter spread against the prior, distance of the mean parameters to the truth
params   the parameter update: maps of truth, prior mean, posterior mean and posterior spread for
         a cell field (``geometry.json``), else the prior and posterior values of each parameter
animate  the ensemble predictions and the mean parameter field from the prior to the posterior,
         one assimilation step at a time (MP4, or GIF without ffmpeg; the last frame also as PNG)

Series are ``WELL:QUANTITY`` keys (``--series``, default all, at most six). Names, units and unit
conversions come from ``--label``, ``--unit`` and ``--scale``; the parameters as a whole use the
key ``parameters``, a single parameter ``p<index>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from workflows import plotting as pl

FIGURES = ("match", "steps", "params", "animate")


def load(study: Path) -> dict:
    spec, truth = (
        pl.read_json(study / "study.json"),
        pl.read_json(study / "truth" / "truth.json"),
    )
    if spec is None or truth is None:
        sys.exit(f"{study}: needs study.json and truth/truth.json of an hm-esmda study")
    steps = sorted(
        int(p.stem[len("data_step") :]) for p in study.glob("data_step*.npy")
    )
    if not steps:
        sys.exit(f"{study}: no data_step*.npy; has the assimilation run?")
    series = {}
    for column, entry in enumerate(truth["entries"]):
        # (key, report time, map element or -1); studies before the maps: (well, quantity, k)
        key, k, j = (
            (f"{entry[0]}:{entry[1]}", entry[2], -1)
            if isinstance(entry[1], str)
            else entry
        )
        if j < 0:
            series.setdefault(key, []).append((column, int(k)))
    x_true = truth.get("x_true", truth.get("x_true_log10"))
    return {
        "spec": spec,
        "data": [np.load(study / f"data_step{k}.npy") for k in steps],
        "params": [
            np.load(study / f"params_step{k}.npy")
            for k in steps
            if (study / f"params_step{k}.npy").exists()
        ],
        "times": np.asarray(spec["observations"]["report_times"], dtype=float),
        "series": series,
        "summary": pl.read_json(study / "esmda_summary.json", {}),
        "geometry": pl.read_json(study / "geometry.json")
        or pl.read_json(study / "inputs" / "geometry.json"),
        "observed": np.asarray(truth["d_obs"], dtype=float),
        "sigma": np.asarray(truth["sigma"], dtype=float),
        "train": np.asarray(truth["train_mask"], dtype=bool),
        "clean": np.asarray(truth["d_clean"], dtype=float)
        if "d_clean" in truth
        else None,
        "x_true": None if x_true is None else np.asarray(x_true, dtype=float),
    }


def chosen(s: dict, args, most: int = 6) -> list:
    keys = list(s["series"])
    picked = args.series or keys
    if any(key not in keys for key in picked) or len(picked) > most:
        sys.exit(f"--series: at most {most} of {keys}")
    return picked


def series_title(labels, key: str) -> str:
    well, quantity = key.split(":", 1)
    return labels.names.get(key) or f"{well}: {labels.name(quantity)}"


def step_name(k: int, last: int) -> str:
    return "prior" if k == 0 else "posterior" if k == last else f"step {k}"


def draw_series(ax, s, args, labels, key, k, prior=True):
    """Prior (gray) and step ``k`` (blue) predictions of one series, the truth and the data."""
    columns = [c for c, _ in s["series"][key]]
    t = s["times"][[k_time for _, k_time in s["series"][key]]] * args.time_scale
    factor = abs(labels.scale(key)[0])
    if prior and k > 0:
        ax.plot(
            t,
            labels.values(key, s["data"][0][:, columns]).T,
            color=pl.AXIS,
            lw=0.9,
            zorder=1,
        )
    ax.plot(
        t,
        labels.values(key, s["data"][k][:, columns]).T,
        color=pl.ACCENT,
        lw=1.1,
        alpha=0.75,
        zorder=2,
    )
    if s["clean"] is not None:
        ax.plot(
            t, labels.values(key, s["clean"][columns]), color=pl.INK, lw=1.2, zorder=3
        )
    observed = labels.values(key, s["observed"][columns])
    error, train = factor * s["sigma"][columns], s["train"][columns]
    style = dict(fmt="o", ms=6, ecolor=pl.INK2, elinewidth=1, capsize=3, zorder=4)
    ax.errorbar(
        t[train],
        observed[train],
        yerr=error[train],
        color=pl.INK,
        mec=pl.SURFACE,
        mew=1,
        **style,
    )
    if (~train).any():
        ax.errorbar(
            t[~train],
            observed[~train],
            yerr=error[~train],
            mfc=pl.SURFACE,
            mec=pl.INK,
            mew=1.5,
            color=pl.INK,
            **style,
        )
        edge = (
            0.5 * (t[train].max() + t[~train].min()) if train.any() else t[~train].min()
        )
        ax.axvline(edge, color=pl.AXIS, lw=1, zorder=0)
        ax.annotate(
            "held out",
            (edge, 1),
            xycoords=("data", "axes fraction"),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=8.5,
            color=pl.MUTED,
        )
    # the view frames the data, the truth and the shown step: the prior is context
    framed = [
        observed - error,
        observed + error,
        labels.values(key, s["data"][k][:, columns]),
    ]
    if s["clean"] is not None:
        framed.append(labels.values(key, s["clean"][columns]))
    low, high = min(np.min(v) for v in framed), max(np.max(v) for v in framed)
    pad = 0.08 * ((high - low) or abs(high) or 1.0)
    ax.set(
        xlabel=args.time_label, ylabel=labels.axis(key), ylim=(low - pad, high + pad)
    )
    ax.set_title(series_title(labels, key), loc="left")
    prior_values = labels.values(key, s["data"][0][:, columns])
    return int(
        np.sum(
            (prior_values.max(axis=1) > high + pad)
            | (prior_values.min(axis=1) < low - pad)
        )
    )


def legend_handles(s, k_name: str) -> list:
    handles = [
        Line2D([], [], color=pl.AXIS, lw=1.2, label="prior members"),
        Line2D([], [], color=pl.ACCENT, lw=1.2, label=f"{k_name} members"),
    ]
    if s["clean"] is not None:
        handles.append(Line2D([], [], color=pl.INK, lw=1.2, label="truth, noise-free"))
    handles.append(
        Line2D(
            [],
            [],
            ls="",
            marker="o",
            color=pl.INK,
            mec=pl.SURFACE,
            label="observed, assimilated",
        )
    )
    if (~s["train"]).any():
        handles.append(
            Line2D(
                [],
                [],
                ls="",
                marker="o",
                mfc=pl.SURFACE,
                mec=pl.INK,
                label="observed, held out",
            )
        )
    return handles


def describe(s: dict) -> str:
    ne, n_steps = s["data"][0].shape[0], len(s["data"]) - 1
    return (
        f"ES-MDA, {ne} members, {n_steps} assimilation steps; {int(s['train'].sum())} data "
        f"assimilated, {int((~s['train']).sum())} held out; error bars: ±1σ of the "
        "observation noise."
    )


def match(s, args, labels, plt):
    keys = chosen(s, args)
    last = len(s["data"]) - 1
    k = last if args.step is None else args.step
    if not 0 <= k <= last:
        sys.exit(f"--step: 0 (prior) to {last} (posterior)")
    cols = min(3, len(keys))
    rows = -(-len(keys) // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(5.0 * cols + 2.6, 3.9 * rows),
        layout="constrained",
        squeeze=False,
    )
    clipped = 0
    for ax, key in zip(axes.flat, keys, strict=False):
        clipped = max(clipped, draw_series(ax, s, args, labels, key, k))
    for ax in axes.flat[len(keys) :]:
        ax.set_visible(False)
    fig.legend(handles=legend_handles(s, step_name(k, last)), loc="outside right upper")
    if args.title:
        fig.suptitle(args.title)
    outside = (
        f" Up to {clipped} prior members run outside the view, which frames the data "
        f"and the {step_name(k, last)}."
        if clipped
        else ""
    )
    pl.note(fig, describe(s) + outside)
    return fig


def steps(s, args, labels, plt):
    train, observed, sigma = s["train"], s["observed"], s["sigma"]
    mismatch = [
        np.mean(((d[:, train] - observed[train]) / sigma[train]) ** 2, axis=1)
        for d in s["data"]
    ]
    k, last = np.arange(len(mismatch)), len(mismatch) - 1
    summary = {row["step"]: row for row in s["summary"].get("steps", [])}

    def metric(name):
        return np.array(
            [
                np.nan if summary.get(i, {}).get(name) is None else summary[i][name]
                for i in k
            ],
            dtype=float,
        )

    panels = [
        (
            "mismatch",
            "Data mismatch, assimilated data",
            "mean squared normalized residual",
        )
    ]
    if (~train).any():
        panels += [
            ("held_out_rmse", "Held-out error of the mean", "normalized RMSE"),
            ("coverage80_held_out", "Held-out data in the 80 % band", "fraction"),
        ]
    panels.append(("spread_ratio", "Parameter spread", "posterior std / prior std"))
    if s["x_true"] is not None:
        unit = f" [{labels.unit('parameters')}]" if labels.unit("parameters") else ""
        panels.append(
            ("rmse_log10_vs_truth", "Mean parameters against the truth", f"RMSE{unit}")
        )
    cols = 3 if len(panels) > 3 else len(panels)
    rows = -(-len(panels) // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(4.3 * cols, 3.6 * rows),
        layout="constrained",
        squeeze=False,
    )
    jitter = np.random.default_rng(0).uniform(-0.12, 0.12, mismatch[0].size)
    references = {
        "mismatch": (1.0, "noise level", 0),
        "held_out_rmse": (1.0, "noise level", 0),
        "coverage80_held_out": (0.8, "nominal", -1),
        "spread_ratio": (1.0, "prior", -1),
    }
    for ax, (name, title, ylabel) in zip(axes.flat, panels, strict=False):
        if name == "mismatch":
            for i, values in zip(k, mismatch, strict=False):
                ax.scatter(i + jitter, values, s=14, color=pl.ACCENT_LIGHT, zorder=2)
            ax.plot(
                k,
                [v.mean() for v in mismatch],
                "-o",
                color=pl.ACCENT,
                ms=6,
                mec=pl.SURFACE,
                mew=1.5,
                zorder=3,
            )
            ax.set_yscale("log")
        else:
            ax.plot(
                k, metric(name), "-o", color=pl.ACCENT, ms=6, mec=pl.SURFACE, mew=1.5
            )
        if name in references:
            value, text, at = references[name]
            ax.axhline(value, color=pl.AXIS, lw=1, zorder=1)
            ax.annotate(
                text,
                (k[at], value),
                xytext=(0, -11 if at == 0 else 4),
                textcoords="offset points",
                ha="left" if at == 0 else "right",
                fontsize=8.5,
                color=pl.MUTED,
            )
        if name == "coverage80_held_out":
            ax.set_ylim(0, 1.05)
        if name == "spread_ratio":
            ax.set_ylim(0, max(1.1, np.nanmax(metric(name)) * 1.1))
        ax.set_xticks(k, ["prior" if i == 0 else str(i) for i in k])
        ax.set(xlabel="Assimilation step", ylabel=ylabel)
        ax.set_title(title, loc="left")
    for ax in axes.flat[len(panels) :]:
        ax.set_visible(False)
    fig.suptitle(args.title or "History match per assimilation step")
    pl.note(
        fig,
        describe(s).split("; error bars")[0] + f"; step {last} is the posterior. "
        "Dots: members; line: their mean.",
    )
    return fig


def triangulation(x, y):
    """Delaunay triangles between cell centers, without the long ones that bridge gaps."""
    from matplotlib.tri import Triangulation

    tri = Triangulation(x, y)
    corners = tri.triangles
    longest = np.max(
        np.hypot(
            x[corners] - np.roll(x[corners], 1, axis=1),
            y[corners] - np.roll(y[corners], 1, axis=1),
        ),
        axis=1,
    )
    tri.set_mask(longest > 2.5 * np.median(longest))
    return tri


def field_layer(s, args):
    """Centers and selection of the cells of one layer (``--layer``, from the top): the grid layer
    ``k`` of ``geometry["ijk"]`` when given (dipping grids), else one depth level."""
    centers = np.asarray(s["geometry"]["centroids"], dtype=float)
    ijk = s["geometry"].get("ijk")
    layer = np.asarray(ijk)[:, 2] if ijk is not None else np.round(centers[:, 2], 3)
    levels = np.unique(layer)
    level = levels[min(args.layer, len(levels) - 1)]
    keep = layer == level
    text = f" (layer {args.layer + 1} of {len(levels)})" if len(levels) > 1 else ""
    return centers[keep], keep, text


def draw_wells(ax, s):
    wells = (s["geometry"] or {}).get("wells", {})
    observed = {key.split(":")[0] for key in s["series"]}
    for name, well in wells.items():
        x, y = well["xyz"][:2]
        ax.plot(
            x, y, "^", ms=5, color=pl.INK if name in observed else pl.MUTED, zorder=4
        )
        if name in observed:
            ax.annotate(
                name,
                (x, y),
                xytext=(4, 3),
                textcoords="offset points",
                fontsize=8,
                color=pl.INK,
            )


def maps(s, args, labels, plt):
    prior, post = s["params"][0], s["params"][-1]
    centers, keep, layer = field_layer(s, args)
    tri = triangulation(centers[:, 0], centers[:, 1])
    values = [("Truth", s["x_true"])] if s["x_true"] is not None else []
    values += [
        ("Prior mean", prior.mean(axis=0)),
        ("Posterior mean", post.mean(axis=0)),
    ]
    values = [(title, labels.values("parameters", v[keep])) for title, v in values]
    spread = abs(labels.scale("parameters")[0]) * post.std(axis=0, ddof=1)[keep]
    low, high = np.percentile(np.concatenate([v for _, v in values]), [1, 99])
    span = np.ptp(centers[:, 1]) / max(np.ptp(centers[:, 0]), 1e-9)
    panels, wide = len(values) + 1, span < 0.6
    rows, cols = (panels, 1) if wide else (1, panels)
    size = (10.5, (10.5 * span + 0.9) * panels) if wide else (4.6 * panels, 5.0)
    fig, axes = plt.subplots(
        rows, cols, figsize=size, layout="constrained", squeeze=False
    )
    axes, where = list(axes.flat), "right" if wide else "bottom"
    for ax, (title, v) in zip(axes, values, strict=False):
        image = ax.tripcolor(
            tri, v, shading="gouraud", cmap=pl.blues(), vmin=low, vmax=high
        )
        ax.set_title(title, loc="left")
    fig.colorbar(
        image,
        ax=axes[: len(values)],
        label=labels.axis("parameters"),
        location=where,
        shrink=0.9,
    )
    ax = axes[len(values)]
    image = ax.tripcolor(tri, spread, shading="gouraud", cmap=pl.blues(), vmin=0)
    ax.set_title("Posterior spread", loc="left")
    unit = f" [{labels.unit('parameters')}]" if labels.unit("parameters") else ""
    fig.colorbar(
        image, ax=ax, label=f"standard deviation{unit}", location=where, shrink=0.9
    )
    for ax in axes[:panels]:
        draw_wells(ax, s)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set(xlabel="x [m]", ylabel="y [m]")
    fig.suptitle(
        args.title or f"{labels.name('parameters')}{layer}: prior and posterior"
    )
    pl.note(
        fig,
        f"{prior.shape[0]} members; colors interpolate between cell centers. "
        "Black triangles: observed wells; gray: other wells.",
    )
    return fig


def marginals(s, args, labels, plt):
    prior, post = s["params"][0], s["params"][-1]
    n = prior.shape[1]
    cols = min(4, n)
    rows = -(-n // cols)
    fig, axes = plt.subplots(
        rows,
        cols,
        figsize=(3.8 * cols, 2.6 * rows),
        layout="constrained",
        squeeze=False,
    )
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, prior.shape[0])
    for i, ax in enumerate(axes.flat[:n]):
        key = f"p{i}"
        ax.scatter(labels.values(key, prior[:, i]), 1 + jitter, s=16, color=pl.AXIS)
        ax.scatter(labels.values(key, post[:, i]), jitter, s=16, color=pl.ACCENT)
        if s["x_true"] is not None:
            ax.axvline(labels.values(key, s["x_true"][i]), color=pl.INK, lw=1.5)
        ax.set_yticks([0, 1], ["posterior", "prior"])
        ax.set(ylim=(-0.5, 1.5), xlabel=labels.axis(key))
        ax.grid(axis="y", visible=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    fig.suptitle(args.title or "Parameters: prior and posterior members")
    pl.note(
        fig,
        "Gray: prior members; blue: posterior members"
        + ("; black line: the truth." if s["x_true"] is not None else "."),
    )
    return fig


def spreads(s, args, labels, plt):
    prior, post = s["params"][0], s["params"][-1]
    ratio = post.std(axis=0, ddof=1) / np.maximum(prior.std(axis=0, ddof=1), 1e-300)
    twin = s["x_true"] is not None
    fig, axes = plt.subplots(
        1,
        2 if twin else 1,
        figsize=(11.0 if twin else 6.0, 4.4),
        layout="constrained",
        squeeze=False,
    )
    ax = axes[0][0]
    ax.hist(ratio, bins=30, color=pl.ACCENT, rwidth=0.85)
    ax.axvline(1.0, color=pl.AXIS, lw=1)
    ax.set(xlabel="posterior std / prior std", ylabel="parameters")
    ax.set_title("Spread reduction per parameter", loc="left")
    if twin:
        ax = axes[0][1]
        truth = labels.values("parameters", s["x_true"])
        for values, color, label in (
            (prior, pl.AXIS, "prior mean"),
            (post, pl.ACCENT, "posterior mean"),
        ):
            ax.scatter(
                truth,
                labels.values("parameters", values.mean(axis=0)),
                s=8,
                color=color,
                label=label,
            )
        ax.plot(
            [truth.min(), truth.max()], [truth.min(), truth.max()], color=pl.INK2, lw=1
        )
        ax.set(xlabel=f"truth, {labels.axis('parameters')}", ylabel="ensemble mean")
        ax.legend(loc="upper left")
        ax.set_title("Mean against the truth", loc="left")
    fig.suptitle(args.title or f"Parameter update ({prior.shape[1]} parameters)")
    return fig


def params(s, args, labels, plt):
    if not s["params"]:
        sys.exit("no params_step*.npy in this study")
    geometry, n = s["geometry"], s["params"][0].shape[1]
    if geometry and len(geometry.get("centroids", [])) == n:
        return maps(s, args, labels, plt)
    return marginals(s, args, labels, plt) if n <= 16 else spreads(s, args, labels, plt)


def animate(s, args, labels, plt):
    keys = chosen(s, args, most=3)
    field = (
        s["geometry"]
        and s["params"]
        and len(s["geometry"].get("centroids", [])) == s["params"][0].shape[1]
    )
    fig = plt.figure(figsize=pl.VIDEO_SIZE, layout="constrained")
    grid = fig.add_gridspec(len(keys), 2, width_ratios=[1, 1.1] if field else [1, 0.9])
    series_axes = [fig.add_subplot(grid[i, 0]) for i in range(len(keys))]
    side = grid[:, 1].subgridspec(2 if field and s["x_true"] is not None else 1, 1)
    side_axes = [fig.add_subplot(side[i, 0]) for i in range(side.nrows)]
    last = len(s["data"]) - 1
    summary = {row["step"]: row for row in s["summary"].get("steps", [])}
    if field:
        centers, keep, layer = field_layer(s, args)
        tri = triangulation(centers[:, 0], centers[:, 1])
        means = [labels.values("parameters", p.mean(axis=0)[keep]) for p in s["params"]]
        truth = (
            labels.values("parameters", s["x_true"][keep])
            if s["x_true"] is not None
            else None
        )
        low, high = np.percentile(
            np.concatenate(means + ([truth] if truth is not None else [])), [1, 99]
        )
    train, observed, sigma = s["train"], s["observed"], s["sigma"]
    mismatch = [
        np.mean(((d[:, train] - observed[train]) / sigma[train]) ** 2, axis=1)
        for d in s["data"]
    ]
    shown = {"k": None}

    def draw(k):
        if shown["k"] == k:
            return
        shown["k"] = k
        for ax in series_axes + side_axes:
            ax.clear()
        for ax, key in zip(series_axes, keys, strict=False):
            draw_series(ax, s, args, labels, key, k)
        if field:
            side_axes[0].tripcolor(
                tri, means[k], shading="gouraud", cmap=pl.blues(), vmin=low, vmax=high
            )
            side_axes[0].set_title(
                f"Mean {labels.name('parameters')}{layer}, {step_name(k, last)}",
                loc="left",
            )
            if truth is not None:
                side_axes[1].tripcolor(
                    tri, truth, shading="gouraud", cmap=pl.blues(), vmin=low, vmax=high
                )
                side_axes[1].set_title("Truth", loc="left")
            for ax in side_axes:
                draw_wells(ax, s)
                ax.set_aspect("equal")
                ax.set_axis_off()
        else:
            ax = side_axes[0]
            for i in range(k + 1):
                ax.scatter(
                    np.full(mismatch[i].size, i),
                    mismatch[i],
                    s=14,
                    color=pl.ACCENT_LIGHT,
                )
            ax.set(
                yscale="log",
                xlim=(-0.5, last + 0.5),
                xlabel="Assimilation step",
                ylabel="mean squared normalized residual",
            )
            ax.set_title("Data mismatch of the members", loc="left")
        row = summary.get(k, {})
        detail = (
            f": mismatch {row['chi2_train']:.3g}, spread ratio {row['spread_ratio']:.2f}"
            if row
            else ""
        )
        fig.suptitle(
            (f"{args.title}: " if args.title else "")
            + f"ES-MDA, {step_name(k, last)} ({k} of {last}){detail}"
        )

    handles = legend_handles(s, "current step")
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    hold = max(1, round(args.fps * 1.5))  # each step stays 1.5 s on screen
    frames = [k for k in range(last + 1) for _ in range(hold)]
    return pl.save_animation(fig, draw, frames, pl.output(args, video=True), args.fps)


def main(argv=None):
    parser = pl.arguments(__doc__, FIGURES)
    parser.add_argument("--series", action="append", metavar="WELL:QUANTITY")
    parser.add_argument(
        "--step", type=int, help="match: compare this step with the prior"
    )
    parser.add_argument(
        "--layer", type=int, default=0, help="params, animate: layer of a field"
    )
    args = parser.parse_args(argv)
    plt, labels = pl.pyplot(), pl.Labels(args)
    s = load(Path(args.study))
    if args.figure == "animate":
        return animate(s, args, labels, plt)
    figure = {"match": match, "steps": steps, "params": params}
    fig = figure[args.figure](s, args, labels, plt)
    return pl.save(fig, pl.output(args), args.dpi)


if __name__ == "__main__":
    main()
