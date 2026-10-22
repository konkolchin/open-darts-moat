"""The plotting scripts of the study skills on small synthetic study folders (fast; no simulator).

Animations are written as GIF so that the tests do not need ffmpeg.
"""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows.ensemble import bootstrap_percentiles, morris_design, morris_indices

SKILLS = Path(__file__).resolve().parents[2] / ".agents" / "skills"


def script(skill: str, name: str):
    spec = importlib.util.spec_from_file_location(
        name, SKILLS / skill / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))


def journal(root: Path, names: list) -> None:
    lines = [
        {"attempt": 1, "member": n, "status": "ok", "ts": 100.0 + i, "wall_s": 2.0}
        for i, n in enumerate(names)
    ]
    (root / "journal.jsonl").write_text(
        "\n".join(json.dumps(line) for line in lines) + "\n"
    )


def ensemble_study(root: Path) -> None:
    design = morris_design(3, 2, np.random.default_rng(1))
    points, times = design["points"], [10.0, 20.0, 30.0]
    values = np.outer(1.0 + 3.0 * points[:, 0] + points[:, 1] ** 2, [1.0, 1.5, 2.0])
    names = [f"m{i:05d}" for i in range(len(points))]
    for name, point, row in zip(names, points, values, strict=False):
        write(
            root / "members" / name / "result.json",
            {
                "realization": {"ta": float(10 ** point[0]), "tb": float(point[1])},
                "observation": {"time": times, "values": {"W:q": row.tolist()}},
            },
        )
    labels = ["a", "b"]
    write(
        root / "study.json",
        {
            "parameters": [
                {
                    "name": "a",
                    "family": "LogScalarParam",
                    "args": {"low": 1, "high": 10, "target": "ta"},
                },
                {
                    "name": "b",
                    "family": "ScalarParam",
                    "args": {"low": 0, "high": 1, "target": "tb"},
                },
            ],
            "observations": {
                "report_times": times,
                "wells": ["W"],
                "quantities": ["q"],
            },
            "design": {"method": "morris", "n_trajectories": 3},
        },
    )
    write(
        root / "manifest.json",
        {
            "n_members": len(points),
            "labels": labels,
            "design": {
                "method": "morris",
                "steps": design["steps"],
                "delta": design["delta"],
            },
        },
    )
    final = values[:, -1]
    write(
        root / "analysis.json",
        {
            "quantities": {
                "W:q": {
                    "percentiles": bootstrap_percentiles(
                        final, np.random.default_rng(2)
                    ),
                    "morris": morris_indices(final, design, labels),
                }
            }
        },
    )
    journal(root, names)


def history_match_study(root: Path) -> None:
    rng = np.random.default_rng(3)
    entries = [[f"{w}:q", k, -1] for w in ("W1", "W2") for k in range(4)]
    clean = np.linspace(1.0, 2.0, len(entries))
    x, y = np.meshgrid(np.arange(4) * 100.0, np.arange(3) * 100.0)
    centroids = np.c_[x.ravel(), y.ravel(), np.zeros(x.size)]
    write(root / "study.json", {"observations": {"report_times": [10, 20, 30, 40]}})
    write(
        root / "truth" / "truth.json",
        {
            "entries": entries,
            "d_clean": clean.tolist(),
            "d_obs": (clean + 0.05).tolist(),
            "sigma": [0.1] * len(entries),
            "train_mask": [k < 3 for _, k, _ in entries],
            "x_true": rng.normal(2.0, 0.3, x.size).tolist(),
        },
    )
    for k, spread in enumerate((1.0, 0.5, 0.2)):
        np.save(
            root / f"data_step{k}.npy",
            clean + spread * rng.normal(size=(5, len(entries))),
        )
        np.save(
            root / f"params_step{k}.npy", rng.normal(2.0, 0.3 * spread, (5, x.size))
        )
    write(
        root / "esmda_summary.json",
        {
            "steps": [
                {
                    "step": k,
                    "chi2_train": 9.0 / (k + 1),
                    "held_out_rmse": 3.0 / (k + 1),
                    "coverage80_held_out": 0.4 * k,
                    "spread_ratio": 1.0 - 0.3 * k,
                    "rmse_log10_vs_truth": 0.3 - 0.05 * k,
                }
                for k in range(3)
            ]
        },
    )
    write(
        root / "geometry.json",
        {
            "centroids": centroids.tolist(),
            "wells": {
                "W1": {"xyz": [0.0, 0.0, 0.0]},
                "W2": {"xyz": [300.0, 200.0, 0.0]},
            },
        },
    )


def optimize_study(root: Path) -> None:
    rows = [{"member": "baseline", "objective": 10.0, "feasible": True, "status": "ok"}]
    names = []
    for i, (x, y) in enumerate(
        [(0, 0), (100, 0), (200, 0), (0, 100), (100, 100), (200, 100)]
    ):
        name, value = f"c{i:05d}", None if i == 5 else 8.0 + 2 * i
        rows.append(
            {
                "member": name,
                "cell": i,
                "xyz": [x, y, 0.0],
                "objective": value,
                "feasible": value is not None,
                "status": "ok" if value else "failed",
            }
        )
        names.append(name)
    write(root / "candidates.json", rows)
    write(
        root / "optimize_summary.json",
        {"well": "I1", "objective": "cumulative_oil", "producers": ["P1"]},
    )
    write(
        root / "geometry.json",
        {
            "wells": {
                "I1": {"xyz": [50.0, 50.0, 0.0]},
                "P1": {"xyz": [150.0, 50.0, 0.0]},
            }
        },
    )
    for i, name in enumerate(["baseline"] + names[:5]):
        write(
            root / "members" / name / "result.json",
            {
                "observation": {
                    "time": [10.0, 20.0],
                    "values": {"P1:oil_rate": [-1.0 - i, -1.0 - i]},
                }
            },
        )
    journal(root, names)


class PlottingScriptTests(unittest.TestCase):
    def run_figures(self, module, root: Path, figures: list, extra: list) -> None:
        for figure in figures:
            out = root / "figures" / f"{figure}.png"
            module.main([figure, str(root), "--out", str(out), *extra])
            self.assertTrue(out.exists(), figure)
        movie = root / "figures" / "animate.gif"
        module.main(
            [
                "animate",
                str(root),
                "--out",
                str(movie),
                "--frames",
                "3",
                "--fps",
                "2",
                *extra,
            ]
        )
        self.assertTrue(movie.exists())
        self.assertTrue((root / "figures" / "animate_last.png").exists())

    def test_ensemble_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            ensemble_study(Path(tmp))
            module = script("ensemble-study-open-darts", "plot_ensemble")
            self.run_figures(
                module,
                Path(tmp),
                ["fan", "dist", "sensitivity", "scatter"],
                [
                    "--quantity",
                    "W:q",
                    "--label",
                    "W:q=Rate",
                    "--unit",
                    "q=m3/day",
                    "--scale",
                    "q=1,-1",
                ],
            )

    def test_history_match_figures(self):
        with tempfile.TemporaryDirectory() as tmp:
            history_match_study(Path(tmp))
            module = script("history-matching-open-darts", "plot_history_match")
            self.run_figures(module, Path(tmp), ["match", "steps", "params"], [])
            # a dipping grid: the layers come from geometry["ijk"], not from the depths
            geometry = json.loads((Path(tmp) / "geometry.json").read_text())
            n = len(geometry["centroids"])
            for i, c in enumerate(geometry["centroids"]):
                c[2] = 10.0 * c[0] / 100.0 + 0.1 * i
            geometry["ijk"] = [[i % 4, i // 4, 0] for i in range(n)]
            write(Path(tmp) / "geometry.json", geometry)
            module.main(["params", tmp, "--out", f"{tmp}/dipping.png"])
            self.assertTrue((Path(tmp) / "dipping.png").exists())
            (Path(tmp) / "geometry.json").unlink()  # no maps: per-parameter values
            module.main(["params", tmp, "--out", f"{tmp}/marginals.png"])
            self.assertTrue((Path(tmp) / "marginals.png").exists())

    def test_optimization_figures(self):
        module = script("optimization-open-darts", "plot_optimization")
        with tempfile.TemporaryDirectory() as tmp:
            optimize_study(Path(tmp))
            self.run_figures(
                module,
                Path(tmp),
                ["map", "ranking", "compare"],
                ["--label", "objective=Oil", "--unit", "objective=m3"],
            )
            table = Path(tmp) / "table.csv"
            table.write_text(
                "name,u,v,npv,feasible\na,1,2,5.0,true\nb,2,1,7.0,true\nc,3,3,,false\n"
            )
            module.main(
                [
                    "ranking",
                    str(table),
                    "--x",
                    "u",
                    "--y",
                    "v",
                    "--objective",
                    "npv",
                    "--minimize",
                    "--out",
                    f"{tmp}/table.png",
                ]
            )
            self.assertTrue((Path(tmp) / "table.png").exists())


if __name__ == "__main__":
    unittest.main()
