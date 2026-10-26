import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows.spec import (
    SCORE_VERSION,
    SEED_STREAMS,
    ModelRef,
    ObservationSpec,
    ParameterSpec,
    RunResult,
    SeedLedger,
    SpecError,
    StudySpec,
    validate,
)

PROVENANCE = {
    "input_hashes": {"a": "1"},
    "engine_fingerprint": "e",
    "source_fingerprint": "src0",
    "code_revision": "c",
    "dependency_lock": {},
}


def make_spec(**overrides) -> StudySpec:
    base = dict(
        name="ens-proxy",
        workflow="ensemble",
        model=ModelRef(
            model_dir="models/Uniform_Brugge", adapter="workflows.adapters.brugge_proxy"
        ),
        parameters=[
            ParameterSpec(
                name="logperm", family="LogPermField", args={"n_components": 10}
            )
        ],
        seed_root=20260903,
        observations=ObservationSpec(
            wells=["P1"], quantities=["oil_rate"], report_times=[120.0, 240.0]
        ),
        design={"method": "lhs", "n": 100},
        reference={"n_reference": 2000},
    )
    base.update(overrides)
    return StudySpec(**base)


class SeedLedgerTests(unittest.TestCase):
    def test_streams_are_idempotent_and_independent(self):
        ledger = SeedLedger(42)
        a = ledger.generator("design").random(3)
        b = SeedLedger(42).generator("design").random(3)
        c = ledger.generator("geology").random(3)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))
        self.assertFalse(np.allclose(a, ledger.generator("design", index=1).random(3)))

    def test_rejects_unknown_stream_bad_root_and_non_integer_index(self):
        with self.assertRaises(KeyError):
            SeedLedger(1).generator("nope")
        with self.assertRaises(ValueError):
            SeedLedger(-1)
        with self.assertRaises(ValueError):
            SeedLedger(1).generator("agent", 2.9)
        with self.assertRaises(ValueError):
            SeedLedger(1).generator("agent", -1)
        self.assertEqual(SeedLedger(7).to_dict()["streams"], list(SEED_STREAMS))


class StudySpecTests(unittest.TestCase):
    def test_round_trip_and_validation(self):
        spec = make_spec()
        data = spec.to_dict()
        validate(data)
        self.assertEqual(StudySpec.from_dict(data), spec)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            spec.dump(path)
            self.assertEqual(StudySpec.load(path), spec)
            self.assertEqual(json.loads(path.read_text())["workflow"], "ensemble")

    def test_schema_rejects_unknown_workflow_extra_keys_and_empty_parameters(self):
        bad = make_spec().to_dict()
        bad["workflow"] = "magic"
        with self.assertRaises(SpecError):
            validate(bad)
        extra = make_spec().to_dict()
        extra["surprise"] = 1
        with self.assertRaises(SpecError):
            validate(extra)
        empty = make_spec().to_dict()
        empty["parameters"] = []
        with self.assertRaises(SpecError):
            validate(empty)

    def test_validation_lists_every_problem_briefly(self):
        bad = make_spec().to_dict()
        bad["observation"] = bad.pop("observations")
        bad["design"]["compute"] = {"max_workers": 2}
        del bad["seed_root"]
        with self.assertRaises(SpecError) as caught:
            validate(bad)
        self.assertEqual(len(caught.exception.problems), 3)
        self.assertIn("belongs at the top level", str(caught.exception))
        self.assertLess(len(str(caught.exception)), 500)
        times = make_spec().to_dict()
        times["observations"]["report_times"] = [240.0, 240.0]
        morris = make_spec(design={"method": "morris", "n": 8}).to_dict()
        listed = make_spec().to_dict()
        listed["observations"] = [listed["observations"]]
        cases = [(times, 1), (morris, 2), (listed, 1)]
        for design in ({"method": "sobol_sequence", "n": 100}, {"n_trajectories": 1}):
            cases.append(
                (make_spec(design={"method": "morris", **design}).to_dict(), 1)
            )
        for data, n_problems in cases:
            with self.assertRaises(SpecError) as caught:
                validate(data)
            self.assertEqual(len(caught.exception.problems), n_problems)

    def test_a_study_that_already_ran_is_read_with_the_schema_only(self):
        data = make_spec().to_dict()
        data["design"]["seed_root"] = data["seed_root"]  # ignored when the study ran
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "study.json"
            path.write_text(json.dumps(data))
            with self.assertRaises(SpecError):
                StudySpec.load(path)
            self.assertEqual(StudySpec.load(path, rules=False).design["n"], 100)

    def test_integral_json_numbers_are_coerced_at_load(self):
        data = json.loads(json.dumps(make_spec().to_dict()))
        data["seed_root"] = 1.0
        data["compute"]["max_workers"] = 4.0
        loaded = StudySpec.from_dict(data)
        self.assertIsInstance(loaded.seed_root, int)
        self.assertIsInstance(loaded.compute.max_workers, int)
        loaded.seeds().generator("design")

    def test_identities_separate_working_and_truth_settings(self):
        spec = make_spec()
        truth = spec.truth_generation_hash(PROVENANCE)
        run = spec.workflow_run_hash()
        other_working = make_spec(design={"method": "lhs", "n": 200})
        self.assertEqual(other_working.truth_generation_hash(PROVENANCE), truth)
        self.assertNotEqual(other_working.workflow_run_hash(), run)
        other_reference = make_spec(reference={"n_reference": 4000})
        self.assertNotEqual(other_reference.truth_generation_hash(PROVENANCE), truth)
        other_inputs = dict(PROVENANCE, input_hashes={"a": "2"})
        self.assertNotEqual(spec.truth_generation_hash(other_inputs), truth)
        edited = dict(
            PROVENANCE, source_fingerprint="src1"
        )  # a source edit is another truth
        self.assertNotEqual(spec.truth_generation_hash(edited), truth)
        with self.assertRaises(KeyError):
            spec.truth_generation_hash({"input_hashes": {}})
        with self.assertRaises(ValueError):
            spec.truth_generation_hash(dict(PROVENANCE, engine_fingerprint=None))
        identities = spec.identities(PROVENANCE)
        self.assertEqual(
            set(identities),
            {"workflow_run_hash", "truth_generation_hash", "score_version"},
        )
        self.assertEqual(identities["score_version"], SCORE_VERSION)

    def test_run_result_defaults(self):
        result = RunResult(
            member="m0",
            attempt=1,
            status="ok",
            spec_hash="s",
            input_hash="i",
            binary_fingerprint="b",
        )
        self.assertTrue(result.equivalent)
        self.assertEqual(result.engine_stats, {})


class ObservationContractTests(unittest.TestCase):
    def joint(self, **obs) -> dict:
        data = make_spec(workflow="hm-esmda", design={"ne": 4, "n_steps": 2}).to_dict()
        data["observations"] = {
            "wells": ["INJ", "OBS1"],
            "quantities": ["bhp", "sg"],
            "report_times": [365.25, 730.5, 1095.75],
            "sigma_abs": {"bhp": 1.0, "sg": 0.05},
            "maps": {"SEIS:dip": {"sigma_abs": 0.005}},
            "map_times": [730.5, 1095.75],
            **obs,
        }
        return data

    def test_map_times_and_series_noise_validate(self):
        spec = StudySpec.from_dict(self.joint())
        self.assertEqual(spec.observations.vintages(), [1, 2])
        self.assertEqual(spec.to_dict()["observations"]["map_times"], [730.5, 1095.75])
        problems = [
            ({"map_times": [500.0]}, "not one of the report times"),
            ({"map_times": [1095.75, 730.5]}, "strictly increasing"),
            ({"sigma_abs": {"bhp": 1.0}}, "no noise for the series"),
            ({"sigma_abs": {"INJ:bhp": 1.0, "sg": 0.05}}, "['OBS1:bhp']"),
            ({"sigma_abs": {"bhp": 1.0, "sg": 0.05, "rate": 1.0}}, "neither observed"),
            (
                {"sigma_abs": {"bhp": 1.0, "sg": 0.05, "P9:bhp": 1.0}},
                "neither observed",
            ),
            # a malformed quantity is a schema problem, not a crash of the noise rules
            (
                {"quantities": [{"name": "bhp"}], "sigma_abs": {"bhp": 1.0}},
                "quantities",
            ),
        ]
        series = StudySpec.from_dict(
            self.joint(sigma_abs={"bhp": 0.25, "INJ:bhp": 1.0, "sg": 0.05})
        )
        self.assertEqual(series.observations.sigma_abs["INJ:bhp"], 1.0)
        for change, text in problems:
            with self.assertRaises(SpecError) as caught:
                StudySpec.from_dict(self.joint(**change))
            self.assertIn(text, str(caught.exception))

    def test_map_time_is_the_nearest_report_time(self):
        spec = StudySpec.from_dict(
            self.joint(
                report_times=[1.0, 1.0000000005, 2.0], map_times=[1.0000000005, 2.0]
            )
        )
        self.assertEqual(spec.observations.vintages(), [1, 2])
        # a contract built in code is not validated: repeated map times still raise
        spec.observations.map_times = [2.0, 2.0]
        with self.assertRaises(ValueError):
            spec.observations.vintages()

    def test_specs_without_map_times_keep_their_identity(self):
        spec = make_spec()
        document = spec.to_dict()
        self.assertNotIn("map_times", document["observations"])
        self.assertEqual(spec.observations.vintages(), [0, 1])
        again = StudySpec.from_dict(json.loads(json.dumps(document)))
        # the identities this spec had before map_times and per-series noise existed
        self.assertEqual(
            again.workflow_run_hash(),
            "3b63a5c87e257bfcab8ce1f049f5c8a8bb9eadaf1cbdd2bd18b845a1c0e4f930",
        )
        self.assertEqual(
            again.truth_generation_hash(PROVENANCE),
            "2691fb71f673f491880588a9f95712b4ad52cb599c2594a9bf4ae540f0d5a354",
        )

    def test_esmda_design_keys_are_checked(self):
        def design(**d):
            return make_spec(workflow="hm-esmda", design=d).to_dict()

        StudySpec.from_dict(design(ne=60, n_steps=4, localization_length_m=4000.0))
        StudySpec.from_dict(design(ne=60.0, n_steps=4.0))  # integral numbers, as before
        StudySpec.from_dict(design(ne=60, n_steps=4, alphas=[28 / 3, 7, 4, 2]))
        StudySpec.from_dict(
            design(ne=60, n_steps=4, alphas=4)
        )  # the default, as before
        StudySpec.from_dict(design(ne=10**400, n_steps=4))  # no float overflow
        inf = float("inf")
        for d, text in (
            ({"ne": 60, "n_steps": 4, "localisation_length_m": 4000.0}, "unknown keys"),
            ({"ne": 60}, "$.design.n_steps"),
            ({"ne": 0, "n_steps": 4}, "$.design.ne"),
            ({"ne": 60.5, "n_steps": 4}, "$.design.ne"),
            ({"ne": True, "n_steps": 4}, "$.design.ne"),
            ({"ne": 60, "n_steps": 4, "alphas": 2}, "nor the integer n_steps"),
            ({"ne": 60, "n_steps": 2, "alphas": [1.0, inf]}, "$.design.alphas"),
            (
                {"ne": 60, "n_steps": 4, "alphas": [4, 4, 4]},
                "one positive inflation factor",
            ),
            (
                {"ne": 60, "n_steps": 4, "alphas": [2, 2, 2, 2]},
                "inverses must sum to 1",
            ),
            (
                {"ne": 60, "n_steps": 4, "localization_length_m": -600.0},
                "$.design.localization_length_m",
            ),
            ({"ne": 60, "n_steps": 4, "bounds_sigma": 0}, "$.design.bounds_sigma"),
            ({"ne": 60, "n_steps": 4, "bounds_sigma": None}, "$.design.bounds_sigma"),
            ({"ne": 60, "n_steps": 4, "bounds_sigma": inf}, "$.design.bounds_sigma"),
            (
                {"ne": 60, "n_steps": 4, "localization_length_m": inf},
                "$.design.localization_length_m",
            ),
        ):
            with self.assertRaises(SpecError) as caught:
                StudySpec.from_dict(design(**d))
            self.assertIn(text, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
