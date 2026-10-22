import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows import cli
from workflows.ensemble import (
    analyze,
    check_targets,
    lhs_design,
    make_design,
    morris_design,
    morris_indices,
    saltelli_design,
    sobol_indices,
)
from workflows.journal import StudyStore
from workflows.members import (
    LogPermField,
    LogScalarParam,
    Parameterization,
)
from workflows.spec import (
    ComputeSpec,
    ModelRef,
    ObservationSpec,
    ParameterSpec,
    SpecError,
    StudySpec,
)


def ishigami(x, a=7.0, b=0.1):
    x = -np.pi + 2 * np.pi * np.asarray(x)
    return (
        np.sin(x[:, 0]) + a * np.sin(x[:, 1]) ** 2 + b * x[:, 2] ** 4 * np.sin(x[:, 0])
    )


class MembersTests(unittest.TestCase):
    def test_families_map_from_unit_cube(self):
        param = Parameterization.from_specs(
            [
                ParameterSpec(
                    name="tm", family="LogScalarParam", args={"low": 0.1, "high": 10.0}
                ),
                ParameterSpec(
                    name="wi",
                    family="MultiplierField",
                    args={"n": 3, "sigma_log10": 0.2, "target": "wi_multiplier"},
                ),
            ]
        )
        self.assertEqual(param.dim, 4)
        self.assertEqual(param.labels(), ["tm", "wi[0]", "wi[1]", "wi[2]"])
        realization = param.to_realization([0.5, 0.5, 0.5, 0.5])
        self.assertAlmostEqual(realization["tran_multiplier"], 1.0)
        np.testing.assert_allclose(realization["wi_multiplier"], 1.0)
        with self.assertRaises(ValueError):
            param.to_realization([0.5, 0.5])
        with self.assertRaises(SpecError):
            Parameterization.from_specs([ParameterSpec(name="x", family="Unknown")])

    def test_index_param_draws_every_supplied_realization_once(self):
        specs = [ParameterSpec("field", "IndexParam", {"low": 1, "high": 100})]
        param = Parameterization.from_specs(specs)
        drawn = [param.to_realization([(k + 0.5) / 100]) for k in range(100)]
        self.assertEqual([r["realization"] for r in drawn], list(range(1, 101)))
        self.assertEqual(param.to_realization([1.0])["realization"], 100)

    def test_logperm_field_keeps_energy(self):
        grid = np.array([[i * 100.0, j * 100.0] for i in range(10) for j in range(10)])
        field = LogPermField(
            name="k",
            target="permx",
            mean_log10=np.log10(500),
            sigma_log10=0.3,
            range_m=300.0,
            n_components=8,
        )
        field.set_centroids(grid)
        self.assertGreater(field.energy_fraction, 0.5)
        k = field.from_unit(np.full(8, 0.5))
        np.testing.assert_allclose(k, 500.0)
        k2 = field.from_unit(np.full(8, 0.9))
        self.assertEqual(k2.shape, (100,))
        self.assertTrue((k2 > 0).all())
        self.assertIsInstance(
            LogScalarParam(name="a", target="t", low=1, high=2), LogScalarParam
        )
        with self.assertRaises(ValueError):
            LogScalarParam(name="a", target="t", low=0, high=1)


class DesignTests(unittest.TestCase):
    def test_design_shapes_and_seeds(self):
        rng = np.random.default_rng(0)
        self.assertEqual(lhs_design(20, 3, rng).shape, (20, 3))
        morris = morris_design(5, 4, np.random.default_rng(1))
        self.assertEqual(morris["points"].shape, (25, 4))
        self.assertEqual(len(morris["steps"]), 20)
        self.assertTrue(((morris["points"] >= 0) & (morris["points"] <= 1)).all())
        saltelli = saltelli_design(64, 3, np.random.default_rng(2))
        self.assertEqual(saltelli["points"].shape, (64 * 5, 3))
        with self.assertRaises(ValueError):
            saltelli_design(60, 3, np.random.default_rng(2))
        spec = StudySpec(
            name="d",
            workflow="ensemble",
            model=ModelRef(model_dir="m", adapter="a"),
            parameters=[ParameterSpec(name="p", family="ScalarParam")],
            seed_root=3,
            design={"method": "lhs", "n": 4},
        )
        first = make_design(spec, 2)["points"]
        np.testing.assert_array_equal(first, make_design(spec, 2)["points"])

    def test_sobol_and_morris_estimators_on_ishigami(self):
        design = saltelli_design(2048, 3, np.random.default_rng(5))
        indices = sobol_indices(ishigami(design["points"]), design, ["x1", "x2", "x3"])
        self.assertAlmostEqual(indices["x1"]["S1"], 0.3139, delta=0.05)
        self.assertAlmostEqual(indices["x2"]["S1"], 0.4424, delta=0.05)
        self.assertAlmostEqual(indices["x3"]["S1"], 0.0, delta=0.05)
        self.assertAlmostEqual(indices["x3"]["ST"], 0.2437, delta=0.06)
        small = saltelli_design(16, 3, np.random.default_rng(5))
        outputs = ishigami(small["points"])
        shifted = sobol_indices(outputs + 1000.0, small, ["x1", "x2", "x3"])
        for name, values in sobol_indices(outputs, small, ["x1", "x2", "x3"]).items():
            # a constant offset (a temperature in K) leaves the indices unchanged
            self.assertAlmostEqual(shifted[name]["S1"], values["S1"], places=6)
        morris = morris_design(50, 3, np.random.default_rng(6))
        effects = morris_indices(ishigami(morris["points"]), morris, ["x1", "x2", "x3"])
        self.assertGreater(effects["x2"]["mu_star"], effects["x3"]["mu_star"])
        self.assertGreater(effects["x3"]["sigma"], 0.0)


class CliTests(unittest.TestCase):
    def test_estimate_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = StudySpec(
                name="e",
                workflow="ensemble",
                model=ModelRef(
                    model_dir=str(
                        Path(__file__).resolve().parents[2]
                        / "models"
                        / "Uniform_Brugge"
                    ),
                    adapter="workflows.adapters.brugge_proxy",
                ),
                parameters=[
                    ParameterSpec(
                        name="tm",
                        family="LogScalarParam",
                        args={"low": 0.5, "high": 2.0},
                    )
                ],
                seed_root=1,
                observations=ObservationSpec(
                    wells=["P1"], quantities=["oil_rate"], report_times=[10.0]
                ),
                design={"method": "lhs", "n": 12},
                compute=ComputeSpec(max_workers=4),
            )
            path = Path(tmp) / "study.json"
            spec.dump(path)
            import io
            from contextlib import redirect_stdout

            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(["estimate", "--spec", str(path)])
            self.assertEqual(code, 0)
            out = json.loads(buffer.getvalue())
            self.assertEqual(out["planned_range"], [12, 12])
            self.assertEqual(out["simulations"], 12)
            self.assertEqual(out["workers"], 4)
            self.assertGreater(out["wall_s"][1], out["wall_s"][0])
            self.assertGreaterEqual(out["elapsed_s"], 0.0)

    def test_invalid_spec_exits_2_with_every_problem(self):
        import io
        from contextlib import redirect_stdout

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            spec = {"name": "x", "workflow": "ensemble", "design": {"seed_root": 1}}
            path.write_text(json.dumps(spec))
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(["estimate", "--spec", str(path)])
        out = json.loads(buffer.getvalue())
        self.assertEqual(code, 2)
        self.assertEqual(out["error"], "invalid study spec")
        # model, parameters and seed_root missing; design needs n; seed_root misplaced
        self.assertEqual(len(out["problems"]), 5)

    def test_a_second_command_on_a_study_waits_for_the_first(self):
        import io
        import threading
        import time
        from contextlib import redirect_stderr

        order, message = [], io.StringIO()

        def second():
            with cli.study_lock(tmp, "analyze"):
                order.append("second")

        with tempfile.TemporaryDirectory() as tmp, redirect_stderr(message):
            with cli.study_lock(tmp, "run"):
                thread = threading.Thread(target=second)
                thread.start()
                time.sleep(0.5)
                order.append("first done")
            thread.join(10)
        self.assertEqual(order, ["first done", "second"])
        self.assertIn("waiting for the study", message.getvalue())
        self.assertIn("run pid", message.getvalue())


class AnalysisTests(unittest.TestCase):
    def test_targets_are_checked_against_the_adapter(self):
        class Adapter:
            def realization_keys(self):
                return {"rate", "inj_temp"}

        def scalar(name, **args):
            return ParameterSpec(name, "ScalarParam", args)

        check_targets(
            Parameterization.from_specs([scalar("rate", target="rate")]), Adapter()
        )
        specs = [scalar("rate"), scalar("t", target="inj_temp")]
        specs.append(scalar("t2", target="inj_temp"))
        with self.assertRaises(SpecError) as caught:
            check_targets(Parameterization.from_specs(specs), Adapter())
        # 'value' (default target) unknown, inj_temp set twice
        self.assertEqual(len(caught.exception.problems), 2)
        field = ParameterSpec(
            "poro",
            "GeostatField",
            {"target": "rate", "derive": {"permx": {"base": 2.0, "slope": 6.5}}},
        )
        with self.assertRaises(SpecError) as caught:  # a derived key is a target too
            check_targets(Parameterization.from_specs([field]), Adapter())
        self.assertIn("'permx'", caught.exception.problems[0])

    def test_percentiles_at_every_report_time_and_members_not_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = StudyStore(root)
            store.write_spec(
                StudySpec(
                    name="a",
                    workflow="ensemble",
                    model=ModelRef(model_dir=".", adapter="x"),
                    parameters=[ParameterSpec("x", "ScalarParam", {"target": "x"})],
                    seed_root=3,
                    observations=ObservationSpec(
                        wells=["W"], quantities=["q"], report_times=[1.0, 2.0]
                    ),
                    design={"method": "lhs", "n": 12},
                )
            )
            manifest = {"n_members": 12, "design": {"method": "lhs"}, "labels": ["x"]}
            store.write_manifest(manifest)
            np.save(root / "design_points.npy", np.zeros((12, 1)))
            for i in range(10):  # m00010 failed, m00011 was never run
                values = {"W:q": [float(i), 2.0 * i]}
                result = {"observation": {"time": [1.0, 2.0], "values": values}}
                (root / "members" / f"m{i:05d}").mkdir()
                (root / "members" / f"m{i:05d}" / "result.json").write_text(
                    json.dumps(result)
                )
            store.append_event({"stage": "member", "member": "m00010"})
            analysis = analyze(root)
        self.assertEqual((analysis["n_failed"], analysis["n_not_run"]), (1, 1))
        entry = analysis["quantities"]["W:q"]
        rows = entry["percentiles_by_time"]
        self.assertEqual([r["time"] for r in rows], [1.0, 2.0])
        self.assertAlmostEqual(rows[0]["P50"]["value"], 4.5)
        self.assertEqual(rows[-1]["P50"], entry["percentiles"]["P50"])
        printed = cli._analysis_summary(analysis)["quantities"]["W:q"]
        p50 = printed["percentiles_by_time"][-1]["P50"]
        self.assertEqual(p50[0], 9.0)  # [value, 90 % interval low, high]
        self.assertEqual(len(p50), 3)


if __name__ == "__main__":
    unittest.main()
