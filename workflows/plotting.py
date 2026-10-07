"""Shared pieces of the plotting scripts of the study skills (``.agents/skills/*/scripts``).

The figures name nothing of a particular model: names, units and unit conversions of quantities,
inputs and objectives come from the command line (``--label``, ``--unit``, ``--scale``), and report
times are in days unless ``--time-scale`` and ``--time-label`` say otherwise. Colors follow the
reference palette of the data-visualization guidance: the accent blue carries the result, gray the
context (members, prior), a single-hue blue ramp magnitude, and the reserved critical red, always
with a cross marker and a legend entry, failed or infeasible runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
ACCENT, SECOND = "#2a78d6", "#eb6834"  # categorical slots 1 and 2
ACCENT_LIGHT = "#86b6ef"  # step 250 of the blue ramp
CRITICAL = "#d03b3b"
BLUE_RAMP = (
    "#cde2fb",
    "#b7d3f6",
    "#9ec5f4",
    "#86b6ef",
    "#6da7ec",
    "#5598e7",
    "#3987e5",
    "#2a78d6",
    "#256abf",
    "#1c5cab",
    "#184f95",
    "#104281",
    "#0d366b",
)
VIDEO_SIZE, VIDEO_DPI = (12.8, 7.2), 100  # 1280 x 720 pixels


def pyplot():
    """``matplotlib.pyplot`` with a non-interactive backend and the house style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": AXIS,
            "ytick.color": AXIS,
            "xtick.labelcolor": INK2,
            "ytick.labelcolor": INK2,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": False,
            "legend.fontsize": 9.5,
            "text.color": INK,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "figure.titlesize": 13,
        }
    )
    return plt


def blues():
    """The sequential blue ramp as a colormap (magnitude: light is low)."""
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("blue_ramp", BLUE_RAMP)


def log_axis(ax, values, which: str = "x") -> None:
    """Logarithmic ``which`` axis with plain tick labels (0.5, 1, 2 rather than powers of ten);
    ticks at 1, 2 and 5 per decade when the values span less than two decades."""
    from matplotlib import ticker

    getattr(ax, f"set_{which}scale")("log")
    axis = getattr(ax, f"{which}axis")
    values = np.asarray(values, dtype=float)
    decades = np.log10(values.max() / values.min()) if values.min() > 0 else 9.0
    axis.set_major_locator(ticker.LogLocator(subs=(1, 2, 5) if decades < 2 else (1,)))
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(ticker.NullFormatter())


def pairs(items: list) -> dict:
    """``["KEY=TEXT", ...]`` as a dict (the key ends at the first ``=``)."""
    return dict(item.partition("=")[::2] for item in items or [])


class Labels:
    """Display name, unit and linear rescaling ``A * value + B`` of a key from the command line.

    A key is a quantity ``WELL:QUANTITY`` (a setting for ``QUANTITY`` applies to every well), an
    input or parameter name, or a role such as ``objective``.
    """

    def __init__(self, args: argparse.Namespace):
        self.names, self.units = pairs(args.label), pairs(args.unit)
        self.scales = {
            key: [float(v) for v in text.split(",")]
            for key, text in pairs(args.scale).items()
        }

    @staticmethod
    def lookup(table: dict, key: str):
        return table.get(key, table.get(key.split(":")[-1]))

    def name(self, key: str) -> str:
        return self.lookup(self.names, key) or key

    def unit(self, key: str) -> str:
        return self.lookup(self.units, key) or ""

    def axis(self, key: str) -> str:
        unit = self.unit(key)
        return f"{self.name(key)} [{unit}]" if unit else self.name(key)

    def scale(self, key: str) -> tuple:
        factor, *offset = self.lookup(self.scales, key) or [1.0]
        return factor, (offset[0] if offset else 0.0)

    def values(self, key: str, values) -> np.ndarray:
        factor, offset = self.scale(key)
        return factor * np.asarray(values, dtype=float) + offset


def arguments(description: str, figures: tuple) -> argparse.ArgumentParser:
    """Command line shared by the plotting scripts; a script adds its own options."""
    parser = argparse.ArgumentParser(
        description=description, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("figure", choices=figures)
    parser.add_argument("study", help="study folder")
    parser.add_argument(
        "--out",
        help="output file, .png/.svg/.pdf, or .mp4/.gif for animate "
        "(default: <study>/figures/<figure>.png or .mp4)",
    )
    parser.add_argument("--title", help="figure title")
    for option, help_text in (
        ("--label", "display name of a quantity, input or role"),
        ("--unit", "unit of a quantity, input or role"),
        ("--scale", "show A*value+B, e.g. 1,-273.15 for K to C or 1e-9 for kg to Mt"),
    ):
        parser.add_argument(
            option, action="append", default=[], metavar="KEY=TEXT", help=help_text
        )
    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0,
        help="factor on the report times (days), e.g. 0.0027379 for years",
    )
    parser.add_argument("--time-label", default="Time [days]")
    parser.add_argument(
        "--fps", type=float, default=8.0, help="animate: frames per second"
    )
    parser.add_argument(
        "--frames", type=int, default=60, help="animate: at most this many frames"
    )
    parser.add_argument("--dpi", type=int, default=150)
    return parser


def time_text(args: argparse.Namespace, time: float) -> str:
    """A report time in the units of ``--time-label``, e.g. ``30 years``."""
    unit = args.time_label.split("[")[-1].rstrip("]") if "[" in args.time_label else ""
    return f"{time * args.time_scale:.4g} {unit}".strip()


def time_index(times, time: float | None) -> int:
    """Index of the report time ``time`` (days); the last one when ``time`` is None."""
    times = np.asarray(times, dtype=float)
    if time is None:
        return len(times) - 1
    k = int(np.argmin(np.abs(times - time)))
    if abs(times[k] - time) > 1e-6 * max(1.0, abs(time)):
        raise SystemExit(f"--time {time}: the report times are {times.tolist()}")
    return k


def read_json(path: Path, default=None):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def members(study: Path) -> dict:
    """Member results of a study folder by member name (``realization``, ``observation``)."""
    return {
        path.parent.name: read_json(path)
        for path in sorted(Path(study).glob("members/*/result.json"))
    }


def finish_order(study: Path) -> tuple:
    """Member names in the order their last attempt ended (from ``journal.jsonl``), and the end
    time of each in seconds from the start of the earliest of these attempts (attempts of earlier
    runs of the study do not count)."""
    last = {}
    path = Path(study) / "journal.jsonl"
    for line in path.open(encoding="utf-8") if path.exists() else []:
        record = json.loads(line)
        if "attempt" in record and "ts" in record:
            last[record["member"]] = record
    if not last:
        return [], {}
    start = min(r["ts"] - r.get("wall_s", 0.0) for r in last.values())
    names = sorted(last, key=lambda name: last[name]["ts"])
    return names, {name: last[name]["ts"] - start for name in names}


def output(args: argparse.Namespace, video: bool = False) -> Path:
    if args.out:
        return Path(args.out)
    return Path(args.study) / "figures" / f"{args.figure}{'.mp4' if video else '.png'}"


def number(value) -> str:
    """A value for a label: thousands separated from 10,000, four significant digits below."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value:,.0f}" if abs(value) >= 1e4 else f"{value:.4g}"


def tidy(fig) -> None:
    """Plain tick labels with thousands separators on every linear axis of ``fig``."""
    from matplotlib import ticker

    plain = ticker.FuncFormatter(
        lambda v, _: f"{v:,.0f}" if abs(v) >= 1e4 else f"{v:g}"
    )
    for ax in fig.axes:
        for which in ("x", "y"):
            axis = getattr(ax, f"{which}axis")
            numeric = isinstance(axis.get_major_formatter(), ticker.ScalarFormatter)
            if numeric and getattr(ax, f"get_{which}scale")() == "linear":
                axis.set_major_formatter(plain)


def save(fig, path: Path, dpi: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tidy(fig)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(path)
    return path


def save_animation(fig, draw, frames: list, path: Path, fps: float) -> Path:
    """Render ``draw(frame)`` for every frame into an MP4 (ffmpeg) or else a GIF, and write the
    last frame as ``<name>_last.png``."""
    from matplotlib import animation

    if path.suffix != ".gif" and not animation.writers.is_available("ffmpeg"):
        path = path.with_suffix(".gif")
    writer = (
        animation.FFMpegWriter(fps=fps, bitrate=5000)
        if path.suffix == ".mp4"
        else animation.PillowWriter(fps=fps)
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    def frame(n):
        draw(n)
        tidy(fig)

    movie = animation.FuncAnimation(fig, frame, frames=frames, repeat=False)
    movie.save(path, writer=writer, dpi=VIDEO_DPI)
    frame(frames[-1])
    fig.savefig(path.with_name(f"{path.stem}_last.png"), dpi=VIDEO_DPI)
    print(path)
    return path


def note(fig, text: str) -> None:
    """A muted line under the axes: what the figure shows and how it was computed."""
    fig.text(0.0, -0.02, text, ha="left", va="top", fontsize=9, color=MUTED, wrap=True)
