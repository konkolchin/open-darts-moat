import argparse
import fnmatch
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def quantity(column):
    if column.startswith("RF_"):
        return "Recovery factor", "fraction"
    if column.startswith("cumulative_"):
        return (
            ("Cumulative mass", "kg")
            if "mass_" in column
            else ("Cumulative volume", "m³")
        )
    if "mass_rate" in column:
        return "Mass rate", "kg/day"
    if "molar_rate" in column:
        return "Molar rate", "kmol/day"
    if "_rate_" in column:
        return "Volume rate", "m³/day"
    if column.endswith("GOR_m3_m3"):
        return "Gas/oil ratio", "m³/m³"
    if column.endswith("GOR_scf_bbl"):
        return "Gas/oil ratio", "scf/bbl"
    raise ValueError(
        f"Cannot assign units to {column}; choose an accounting result column"
    )


def series_style(column, component_colors):
    phase = re.search(
        r"(?:^cumulative_|^field_|volumetric_rate_)(oil|gas|aqueous|water|wat)(?:_|$)",
        column,
    )
    if phase:
        color = {"oil": "red", "gas": "green"}.get(phase[1], "blue")
    elif column.startswith("RF_volume_"):
        color = "red"
    else:
        component = re.sub(r"^RF_mass_(?:gross|net)_", "", column)
        component = re.sub(
            r"^field_(.*?)_(?:production|injection)_mass_rate$", r"\1", component
        )
        component = re.sub(
            r"^cumulative_(?:net_produced|produced|injected)_mass_", "", component
        )
        color = component_colors.setdefault(component, f"C{len(component_colors) % 10}")
    dashed = (
        column.endswith("_rc")
        or ("_at_wh" in column and not column.endswith("_sc"))
        or column.startswith(("RF_mass_net_", "RF_volume_net_"))
    )
    return color, "--" if dashed else "-"


def label(column):
    return (
        column.replace("RF_mass_", "")
        .replace("RF_volume_", "oil ")
        .replace("field_", "")
        .replace("well_", "")
        .replace("volumetric_rate_", "")
        .replace("at_wh_sc", "SC")
        .replace("at_wh", "RC")
        .replace("_sc", " SC")
        .replace("_rc", " RC")
        .replace("_", " ")
    )


def main():
    parser = argparse.ArgumentParser(
        description="Plot saved accounting columns; no simulation required."
    )
    parser.add_argument("csv", nargs="+", type=Path)
    parser.add_argument(
        "--columns", nargs="+", help="Exact columns or quoted wildcard patterns"
    )
    parser.add_argument("--list-columns", action="store_true")
    parser.add_argument("--labels", nargs="+", help="Run labels, one per CSV")
    parser.add_argument("--x", choices=["injected_pv", "time"])
    parser.add_argument("--output-dir", type=Path, default=Path.cwd())
    parser.add_argument("--name", help="Output filename stem")
    parser.add_argument(
        "--formats", nargs="+", choices=["png", "pdf", "svg"], default=["png"]
    )
    parser.add_argument("--title")
    parser.add_argument(
        "--production-positive",
        action="store_true",
        help="Negate raw producer rates using saved well roles",
    )
    args = parser.parse_args()
    headers = [list(pd.read_csv(path, nrows=0)) for path in args.csv]
    if args.list_columns:
        for path, header in zip(args.csv, headers, strict=True):
            print(f"{path.resolve()}:\n" + "\n".join(header))
        return
    if not args.columns:
        parser.error("Provide --columns or --list-columns")
    if args.labels and len(args.labels) != len(args.csv):
        parser.error("Provide one --labels value per CSV")
    names = args.labels or [f"{path.parent.name}/{path.stem}" for path in args.csv]
    x = args.x or (
        "injected_pv" if all("injected_pv" in h for h in headers) else "time"
    )
    selected = []
    for header, path in zip(headers, args.csv, strict=True):
        columns = []
        for pattern in args.columns:
            matches = [c for c in header if fnmatch.fnmatchcase(c, pattern)]
            if not matches:
                raise ValueError(f"{path}: no columns match {pattern!r}")
            columns.extend(matches)
        columns = list(dict.fromkeys(columns))
        if x not in header:
            raise ValueError(f"{path}: missing {x}")
        selected.append(columns)
    if any(set(c) != set(selected[0]) for c in selected[1:]):
        raise ValueError(
            "Runs must have the same selected quantities; select a common subset"
        )
    columns = selected[0]
    units = {quantity(c) for c in columns}
    if len(units) != 1:
        raise ValueError(
            "Choose quantities with the same units and basis for one figure"
        )
    ylabel, unit = units.pop()
    fig, axes = plt.subplots(
        len(args.csv),
        1,
        figsize=(10, 4.8 * len(args.csv)),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )
    summaries, overlaps = [], []
    component_colors = {}
    for path, header, run, ax in zip(args.csv, headers, names, axes[:, 0], strict=True):
        role_columns = (
            [c for c in header if c.startswith("well_") and c.endswith("_role")]
            if args.production_positive
            else []
        )
        data = pd.read_csv(
            path, usecols=list(dict.fromkeys([x, *columns, *role_columns]))
        )
        if data.empty or not np.isfinite(data[x]).all():
            raise ValueError(f"{path}: empty data or non-finite x values")
        if (np.diff(data[x]) < 0).any():
            raise ValueError(f"{path}: {x} decreases; inspect restarts before plotting")
        for column in columns:
            values = data[column].to_numpy(dtype=float)
            if np.isinf(values).any() or (
                "GOR_" not in column and np.isnan(values).any()
            ):
                raise ValueError(f"{path}: non-finite {column}")
            if (
                args.production_positive
                and column.startswith("well_")
                and "_rate_" in column
            ):
                roles = [
                    r
                    for r in role_columns
                    if column.startswith(r.removesuffix("_role") + "_")
                ]
                if len(roles) != 1 or data[roles[0]].nunique(dropna=False) != 1:
                    raise ValueError(
                        f"{path}: need one constant saved well role for {column}"
                    )
                role = data[roles[0]].iloc[0]
                if role not in ("producer", "injector"):
                    raise ValueError(f"Invalid well role: {role}")
                if role == "producer":
                    values = -values
            data[column] = values
            color, style = series_style(column, component_colors)
            ax.plot(
                data[x],
                values,
                color=color,
                linestyle=style,
                label=label(column),
                linewidth=2,
            )
            finite = np.flatnonzero(np.isfinite(values))
            peak = finite[np.argmax(values[finite])] if len(finite) else None
            summaries.append(
                {
                    "run": run,
                    "column": column,
                    "unit": unit,
                    "x_column": x,
                    "final_x": data[x].iloc[-1],
                    "final_value": values[-1],
                    "maximum": values[peak] if peak is not None else np.nan,
                    "x_at_maximum": data[x].iloc[peak] if peak is not None else np.nan,
                }
            )
        for column in columns:
            if not column.startswith(("RF_mass_gross_", "RF_volume_gross_")):
                continue
            net = column.replace("_gross_", "_net_", 1)
            if net in columns and np.allclose(
                data[column], data[net], rtol=1e-6, atol=1e-10
            ):
                overlaps.append(
                    f"{run}: {label(column)} and {label(net)} visually overlap; max difference={np.max(np.abs(data[column] - data[net])):.6g} (rtol=1e-6, atol=1e-10)"
                )
                ax.text(
                    0.02,
                    0.03 + 0.05 * len(ax.texts),
                    f"{label(column)} / {label(net)} visually overlap",
                    transform=ax.transAxes,
                    fontsize=9,
                )
        ax.set(
            xlabel="Injected PV [-]" if x == "injected_pv" else "Time [day]",
            ylabel=f"{ylabel} [{unit}]",
            title=run if len(args.csv) > 1 else (args.title or ylabel),
        )
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    if args.title and len(args.csv) > 1:
        fig.suptitle(args.title)
    stem = (
        args.name
        or re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{'_'.join(columns)}_vs_{x}")[:150]
    )
    if Path(stem).name != stem or stem in ("", ".", ".."):
        raise ValueError("--name must be a filename stem without directories")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    outputs = [
        (args.output_dir / f"{stem}.{fmt}").resolve()
        for fmt in dict.fromkeys(args.formats)
    ]
    summary_path = (args.output_dir / f"{stem}_summary.csv").resolve()
    if set([*outputs, summary_path]) & {p.resolve() for p in args.csv}:
        raise ValueError("Output paths must not overwrite source CSVs")
    for output in outputs:
        fig.savefig(output, dpi=180)
        print(f"Saved: {output}")
    plt.close(fig)
    summary = pd.DataFrame(summaries)
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Summary: {summary_path}")
    for message in overlaps:
        print(message)


if __name__ == "__main__":
    main()
