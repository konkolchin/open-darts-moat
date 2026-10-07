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


if __name__ == "__main__":
    unittest.main()
