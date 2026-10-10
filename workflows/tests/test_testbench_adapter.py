"""Simulator-backed tests of the testbench adapter.

They need WORKFLOWS_RUN_DARTS=1, WORKFLOWS_TESTBENCH=<testbench checkout> and the testbench data
store (TESTBENCH_STORE).
"""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

TESTBENCH = Path(os.environ.get("WORKFLOWS_TESTBENCH", "missing"))
RUN = os.environ.get("WORKFLOWS_RUN_DARTS") == "1" and (TESTBENCH / "models").is_dir()


@unittest.skipUnless(RUN, "needs WORKFLOWS_RUN_DARTS=1 and WORKFLOWS_TESTBENCH")
class TestbenchAdapterTests(unittest.TestCase):
    def member(self, model, realization, wells, quantities, times):
        from workflows.adapters.testbench import Adapter
        from workflows.spec import ObservationSpec

        adapter = Adapter(TESTBENCH / "models" / model)
        with tempfile.TemporaryDirectory() as tmp:
            snapshot = adapter.snapshot(Path(tmp) / "inputs")
            self.assertNotIn(os.sep, "".join(snapshot.files))  # no store paths
            paths = adapter.stage(snapshot, tmp)
            built = adapter.build(paths, realization)
            adapter.run(built, times)
            spec = ObservationSpec(
                wells=wells, quantities=quantities, report_times=times
            )
            return adapter.observe(built, spec)["values"]

    def test_egg_supplied_field_reproduces_the_testbench_baseline(self):
        import pandas as pd

        times = [30.0, 60.0, 90.0]
        values = self.member("egg", {"realization": 1}, ["PROD1"], ["WOPR"], times)
        ref = pd.read_csv(TESTBENCH / "models/egg/refs/ensemble_r001_wells.csv")
        ref = ref[(ref["well"] == "PROD1") & ref["time_days"].isin(times)]
        np.testing.assert_allclose(values["PROD1:WOPR"], ref["WOPR"], rtol=1e-3)

    def test_johansen_realization_changes_the_injection_pressure(self):
        times, wells = [182.625, 365.25], ["INJ"]
        quantities = ["bhp", "injected_fraction"]
        base = self.member("johansen", {}, wells, quantities, times)
        for realization in ({"perm_mult": 0.5}, {"well_ij": [50, 46]}):
            moved = self.member("johansen", realization, wells, ["bhp"], times)
            self.assertGreater(moved["INJ:bhp"][-1], base["INJ:bhp"][-1])
        with self.assertRaises(KeyError):  # a parameter without a known target
            self.member("johansen", {"tran_multiplier": 2.0}, wells, ["bhp"], times)
        self.assertAlmostEqual(base["INJ:injected_fraction"][-1], 1.0, places=4)
        # the fracture cap (463.8 bar at the top perforation) limits the BHP
        tight = self.member("johansen", {"perm_mult": 0.1}, wells, quantities, times)
        self.assertAlmostEqual(tight["INJ:bhp"][-1], 463.8, delta=0.1)
        self.assertLess(tight["INJ:injected_fraction"][-1], 0.5)
        with self.assertRaises(ValueError):  # a limit above the cap
            self.member("johansen", {"bhp_max": 465.0}, wells, ["bhp"], times)

    def test_johansen_fault_columns_and_candidate_rules(self):
        from workflows.adapters.testbench import Adapter

        times, wells = [182.625, 365.25], ["INJ"]
        quantities = ["co2_injected_kg", "co2_mass_fault_columns_kg"]
        values = self.member("johansen", {}, wells, quantities, times)
        # after one year CO2 has not reached the faults: only the added mass counts, so about zero
        self.assertLess(
            abs(values["INJ:co2_mass_fault_columns_kg"][-1]),
            1e-6 * values["INJ:co2_injected_kg"][-1],
        )
        adapter = Adapter(TESTBENCH / "models" / "johansen")
        self.assertIsNone(adapter.infeasible({"well_ij": [48, 48]}))
        self.assertIn("fault column", adapter.infeasible({"well_ij": [42, 40]}))
        self.assertIn("edge", adapter.infeasible({"well_ij": [30, 50]}))

    def test_unisim_co2wag_stores_what_it_injects(self):
        from workflows.adapters.testbench import Adapter

        times, wells = [45.65625, 91.3125], ["FIELD"]
        quantities = [
            "co2_injected_t",
            "co2_stored_t",
            "co2_in_place_change_t",
            "sweep_efficiency",
        ]
        values = self.member(
            "unisim", {"wag_ratio": 0.0, "prod_bhp": 240.0}, wells, quantities, times
        )
        stored = values["FIELD:co2_stored_t"][-1]
        self.assertGreater(values["FIELD:co2_injected_t"][-1], 1e5)
        self.assertAlmostEqual(
            values["FIELD:co2_in_place_change_t"][-1] / stored, 1.0, places=3
        )
        self.assertGreater(values["FIELD:sweep_efficiency"][-1], 0.0)
        adapter = Adapter(TESTBENCH / "models" / "unisim")
        self.assertIn("cap", adapter.infeasible({"inj_bhp": 350.0}))
        self.assertIn("would inject", adapter.infeasible({"prod_bhp": 343.2}))
        self.assertIsNone(adapter.infeasible({"prod_bhp": 240.0, "wag_ratio": 0.5}))


if __name__ == "__main__":
    unittest.main()
