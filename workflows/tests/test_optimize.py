import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

from workflows import cli
from workflows.adapters.georising import heat_npv
from workflows.executor import SerialExecutor
from workflows.objectives import cumulative, final
from workflows.optimize import (
    cumulative_production,
    feasible_candidates,
    grid_plan,
    run_grid,
)
from workflows.spec import (
    ModelRef,
    ObservationSpec,
    ParameterSpec,
    SpecError,
    StudySpec,
    validate,
)
from workflows.tests import toy_adapter

TOY = "workflows.tests.toy_adapter"


def toy_spec(**design) -> StudySpec:
    """A grid study of the analytic toy adapter: x in 0..4, y in 0..1, four noise scenarios."""
    return StudySpec(
        name="grid",
        workflow="optimize",
        model=ModelRef(model_dir=str(Path(__file__).parent), adapter=TOY),
        parameters=[
            ParameterSpec(
                "noise", "ScalarParam", {"target": "noise", "low": -0.1, "high": 0.1}
            )
        ],
        seed_root=5,
        observations=ObservationSpec(
            wells=["W"], quantities=["q", "p"], report_times=[1.0, 2.0]
        ),
        design={
            "driver": "grid",
            "decisions": {"x": [0, 1, 2, 3, 4], "y": [0, 1]},
            "n_scenarios": 4,
            "objective": {"name": "final", "terms": {"W:q": 1.0}},
            "constraints": [{"quantity": "W:p", "max": 25.0}],
            **design,
        },
    )


class OptimizeTests(unittest.TestCase):
    def test_feasible_candidates_respect_occupancy_and_spacing(self):
        centroids = [[x * 100.0, y * 100.0, 36.0] for x in range(5) for y in range(5)]
        geometry = {
            "centroids": centroids,
            "wells": {
                "I1": {"xyz": [0.0, 0.0, 36.0], "cell": 0},
                "P1": {"xyz": [400.0, 400.0, 36.0], "cell": 24},
                "P2": {"xyz": [200.0, 200.0, 36.0], "cell": 12},
            },
        }
        candidates = feasible_candidates(geometry, "I1", min_spacing_m=150.0)
        cells = {c["cell"] for c in candidates}
        self.assertNotIn(24, cells)
        self.assertNotIn(12, cells)
        self.assertNotIn(13, cells, "within 100 m of P2")
        self.assertIn(0, cells, "the well's own current cell stays a candidate")
        self.assertTrue(
            all(
                np.linalg.norm(np.array(c["xyz"][:2]) - [200.0, 200.0]) >= 150.0
                for c in candidates
            )
        )
        self.assertEqual(
            len(feasible_candidates(geometry, "I1", min_spacing_m=0.0)), 23
        )

    def test_cumulative_production_from_negative_producer_rates(self):
        observed = {
            "time": [10.0, 20.0, 30.0],
            "values": {
                "P1:oil_rate": [-100.0, -100.0, -100.0],
                "P2:oil_rate": [-50.0, -50.0, -50.0],
            },
        }
        total = cumulative_production(observed, ["P1", "P2"], "oil_rate")
        self.assertAlmostEqual(total, 150.0 * 30.0)
        single = cumulative_production(
            {"time": [10.0], "values": {"P1:oil_rate": [-100.0]}}, ["P1"], "oil_rate"
        )
        self.assertAlmostEqual(single, 1000.0)


class GridDriverTests(unittest.TestCase):
    def test_grid_ranks_feasible_candidates_on_common_scenarios(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(), Path(tmp) / "study", executor=SerialExecutor()
            )
            table = json.loads((Path(tmp) / "study" / "candidates.json").read_text())
        # x = 4 refused before simulation, x = 3 breaks the bound on W:p = 10 x + y
        self.assertEqual((summary["n_candidates"], summary["n_refused"]), (10, 2))
        self.assertEqual(summary["n_members"], (8 + 1) * 4)
        self.assertEqual(summary["n_ok"], 36)
        self.assertEqual(summary["n_feasible"], 6)
        self.assertEqual(summary["best"]["decisions"], {"x": 2, "y": 1})
        self.assertEqual(summary["best"]["n_ok"], 4)
        # observed quantities at the last report time and the range of the constrained ones
        self.assertAlmostEqual(summary["best"]["final"]["W:p"], 21.0)
        self.assertEqual(summary["best"]["range"]["W:p"], [21.0, 21.0])
        self.assertLess(
            summary["best"]["range"]["W:q"][0], summary["best"]["range"]["W:q"][1]
        )
        self.assertNotIn("final", summary["top"][0])
        # the scenario noise is common to all candidates: it cancels in every difference
        self.assertAlmostEqual(summary["gain_over_baseline"]["mean"], 5.0)
        self.assertAlmostEqual(summary["gain_over_baseline"]["se"], 0.0)
        self.assertAlmostEqual(summary["best_minus_second"]["mean"], 1.0)
        self.assertAlmostEqual(summary["best_minus_second"]["se"], 0.0)
        self.assertEqual(len(summary["top"]), 5)
        self.assertTrue(summary["baseline"]["feasible"])
        violating = [e for e in table if e["decisions"].get("x") == 3]
        self.assertTrue(
            all(e["n_violating"] == 4 and not e["feasible"] for e in violating)
        )
        refused = [e for e in table if e["decisions"].get("x") == 4]
        self.assertTrue(all(e["refused"] == "x above 3" for e in refused))

    def test_a_study_run_again_with_other_decisions_reuses_its_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / "study"
            run_grid(
                toy_spec(decisions={"x": [0, 1], "y": [1]}),
                study,
                executor=SerialExecutor(),
            )
            # the refinement keeps x = 1 and adds two values: only those and nothing of the baseline run
            summary = run_grid(
                toy_spec(decisions={"x": [1, 1.5, 2], "y": [1]}),
                study,
                executor=SerialExecutor(),
            )
        self.assertEqual(summary["n_attempts"], 2 * 4)
        self.assertEqual(summary["best"]["decisions"], {"x": 2, "y": 1})
        self.assertEqual(summary["n_candidates"], 3)

    def test_failed_members_make_a_candidate_infeasible_and_shares_relax_it(self):
        design = {"decisions": {"x": [2], "fail": [False, True]}, "constraints": []}
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(**design), Path(tmp) / "a", executor=SerialExecutor()
            )
        self.assertEqual(summary["n_failed"], 4)
        self.assertEqual(summary["n_feasible"], 1)
        self.assertEqual(summary["best"]["decisions"], {"x": 2, "fail": False})
        # half of the scenarios may break the bound W:q >= 0 (noise below zero) at share 0.5
        design = {
            "constraints": [{"quantity": "W:q", "min": 0.0}],
            "feasible_share": 0.5,
        }
        design["decisions"] = {"x": [2], "y": [1]}
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(**design), Path(tmp) / "b", executor=SerialExecutor()
            )
        self.assertEqual(summary["best"]["n_violating"], 2)
        self.assertEqual(summary["n_feasible"], 1)

    def test_adapter_objective_with_parameters(self):
        design = {
            "objective": {"name": "scaled_final", "scale": 3.0},
            "constraints": [],
        }
        design["decisions"] = {"x": [1, 2]}
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(**design), Path(tmp) / "s", executor=SerialExecutor()
            )
        self.assertEqual(summary["best"]["decisions"], {"x": 2})
        self.assertAlmostEqual(summary["best"]["details"]["x"], 2.0)
        self.assertAlmostEqual(summary["best_minus_second"]["mean"], 3.0)

    def test_a_minimized_objective_ranks_lowest_first(self):
        design = {"decisions": {"x": [1, 2]}, "objective": {"name": "cost"}}
        design["constraints"] = []
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(**design), Path(tmp) / "s", executor=SerialExecutor()
            )
        self.assertEqual(summary["sense"], "min")
        self.assertEqual(summary["best"]["decisions"], {"x": 2})
        # margins and gains are reductions: positive when the best costs less
        self.assertAlmostEqual(summary["best_minus_second"]["mean"], 1.0)
        self.assertAlmostEqual(summary["gain_over_baseline"]["mean"], 4.0)

    def test_an_objective_error_is_recorded_not_raised(self):
        design = {"decisions": {"x": [0, 1, 2]}, "objective": {"name": "fragile"}}
        design["constraints"] = []
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_grid(
                toy_spec(**design), Path(tmp) / "s", executor=SerialExecutor()
            )
        self.assertEqual(summary["best"]["decisions"], {"x": 2})
        self.assertEqual(summary["n_feasible"], 2)
        self.assertIn("AttributeError: no value for x = 1", summary["objective_errors"])

    def test_figures_of_a_grid_study(self):
        import importlib.util

        path = (
            Path(__file__).resolve().parents[2]
            / ".agents/skills/optimization-open-darts"
        )
        spec = importlib.util.spec_from_file_location(
            "plot", path / "scripts/plot_optimization.py"
        )
        plot = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(plot)
        with tempfile.TemporaryDirectory() as tmp:
            study = Path(tmp) / "study"
            run_grid(toy_spec(constraints=[]), study, executor=SerialExecutor())
            for figure in ("map", "ranking", "compare"):
                argv = [figure, str(study), "--out", str(Path(tmp) / f"{figure}.png")]
                plot.main(argv + (["--quantity", "W:q"] if figure == "compare" else []))
                self.assertTrue((Path(tmp) / f"{figure}.png").exists(), figure)
            # one decision: candidates in a row, the ranking still works
            single = Path(tmp) / "single"
            design = {"decisions": {"x": [0, 1, 2]}, "constraints": []}
            run_grid(toy_spec(**design), single, executor=SerialExecutor())
            plot.main(["ranking", str(single), "--out", str(Path(tmp) / "single.png")])
            self.assertTrue((Path(tmp) / "single.png").exists())

    def test_plan_reports_every_problem_before_running(self):
        design = {
            "decisions": {"x": [1], "z": [1]},
            "objective": {"name": "scaled_final", "bogus": 1},
            "constraints": [{"quantity": "W:r", "max": 1.0}],
        }
        with self.assertRaises(SpecError) as caught:
            grid_plan(toy_spec(**design), toy_adapter.Adapter(Path(__file__).parent))
        problems = caught.exception.problems
        self.assertEqual(len(problems), 3, problems)
        self.assertTrue(any("'z'" in p for p in problems))
        self.assertTrue(any("bogus" in p for p in problems))
        self.assertTrue(any("'W:r' is not observed" in p for p in problems))
        # the quantities an adapter objective reads, and the type of terms
        spec = toy_spec(objective={"name": "scaled_final"}, constraints=[])
        spec.observations.quantities = ["p"]
        with self.assertRaises(SpecError) as caught:
            grid_plan(spec, toy_adapter.Adapter(Path(__file__).parent))
        self.assertEqual(
            caught.exception.problems,
            ["$.design: 'W:q' is not observed (observations: wells x quantities)"],
        )
        spec = toy_spec(objective={"name": "final", "terms": ["W:q"]}, constraints=[])
        with self.assertRaises(SpecError) as caught:
            grid_plan(spec, toy_adapter.Adapter(Path(__file__).parent))
        self.assertIn("non-empty", caught.exception.problems[0])
        # an adapter that declares what it observes refuses other names
        adapter = toy_adapter.Adapter(Path(__file__).parent)
        adapter.observables = {"W:q"}
        with self.assertRaises(SpecError) as caught:
            grid_plan(toy_spec(constraints=[]), adapter)
        self.assertIn("does not observe ['W:p']", caught.exception.problems[0])

    def test_spec_rules_of_a_grid_design(self):
        data = toy_spec().to_dict()
        data["design"].update(
            n_scenarios=3,
            feasible_share=2,
            ne=4,
            constraints=[{"quantity": "W:p"}],
            decisions={"x": [1, 1]},
        )
        data["parameters"] = []
        with self.assertRaises(SpecError) as caught:
            validate(data)
        problems = caught.exception.problems
        # unknown key, repeated values, scenarios without parameters, bound missing, share
        self.assertEqual(len(problems), 5, problems)
        self.assertTrue(any("unknown key 'ne'" in p for p in problems))
        data = toy_spec().to_dict()
        data["design"] = {"driver": "grid"}
        with self.assertRaises(SpecError) as caught:
            validate(data)
        self.assertEqual(len(caught.exception.problems), 2, caught.exception.problems)

    def test_estimate_counts_the_candidates_the_adapter_accepts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            toy_spec().dump(path)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(["estimate", "--spec", str(path)])
        out = json.loads(buffer.getvalue())
        self.assertEqual(code, 0)
        self.assertEqual(out["planned_range"], [36, 36])
        self.assertEqual(
            (out["n_candidates"], out["n_refused"], out["n_scenarios"]), (10, 2, 4)
        )
        self.assertEqual(out["refused"][0]["reason"], "x above 3")


class ObjectiveTests(unittest.TestCase):
    def test_final_and_cumulative_terms(self):
        observed = {
            "time": [10.0, 20.0],
            "values": {"P:rate": [-2.0, -4.0], "I:mass": [5.0, 9.0]},
        }
        self.assertEqual(
            final(observed, {}, {"I:mass": 1.0, "P:rate": 2.0})["value"], 1.0
        )
        # the first rate is held from time zero: 2 * 10 + 3 * 10
        self.assertAlmostEqual(
            cumulative(observed, {}, {"P:rate": -1.0})["value"], 50.0
        )
        with self.assertRaises(KeyError):
            final(observed, {}, {"P:bhp": 1.0})

    def test_heat_npv_against_a_hand_calculation(self):
        years = np.arange(1, 31)
        observed = {
            "time": (years * 365.25).tolist(),
            "values": {
                "PRD:BHT": [350.0] * 30,
                "INJ:BHP": [240.0] * 30,
                "PRD:BHP": [200.0] * 30,
            },
        }
        out = heat_npv(observed, {"spacing_m": 1000.0}, discount_rate=0.0, workover=0.0)
        q = 8000.0 / 86400.0
        heat = 1050.0 * 4200.0 * q * 50.0 * 30 * 365.25 * 86400.0 / 1e15 * 6.0
        pump = q * 40e5 / 0.6 * 30 * 365.25 * 86400.0 / 1e15 * 22.22
        # 1,000 m on 30 m cells: the wells sit in cells 34 apart, 1,020 m
        well_m = 1500.0 + np.hypot(2075.0 - 1500.0, 0.5 * 34 * 30.0)
        capex = (2 * well_m / 1e3 * 1.5 + 0.7) * 1.1 + 0.69
        self.assertAlmostEqual(out["heat"], heat, places=6)
        self.assertAlmostEqual(out["pump"], pump, places=6)
        self.assertAlmostEqual(out["capex"], capex, places=9)
        self.assertAlmostEqual(
            out["value"], heat - pump - capex - 0.05 * capex * 30, places=6
        )
        self.assertEqual(out["lifetime_years"], 30.0)
        observed["values"]["PRD:BHT"] = (350.0 - 0.5 * years).tolist()
        self.assertEqual(heat_npv(observed, {})["lifetime_years"], 16.0)
        # a longer spacing costs more well
        far = heat_npv(observed, {"spacing_m": 1200.0})["capex"]
        self.assertGreater(far, heat_npv(observed, {"spacing_m": 600.0})["capex"])


if __name__ == "__main__":
    unittest.main()
