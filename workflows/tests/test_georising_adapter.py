"""Simulator-backed test of the geothermal doublet adapter (needs WORKFLOWS_RUN_DARTS=1)."""

import inspect
import os
import tempfile
import unittest
from pathlib import Path

MODEL = Path(__file__).resolve().parents[2] / "models" / "GeoRising"


class DoubletGeometryTests(unittest.TestCase):
    def test_spacing_and_azimuth_place_the_wells(self):
        from workflows.adapters.georising import well_cells

        def cells(r):
            return {name: list(ij) for name, ij in well_cells(r).items()}

        self.assertEqual(cells({}), {"INJ": [30, 14], "PRD": [30, 46]})  # the model's
        across = {"INJ": [10, 30], "PRD": [50, 30]}
        self.assertEqual(cells({"spacing_m": 1200.0, "azimuth_deg": 90.0}), across)
        moved = {"INJ": [30, 14], "PRD": [30, 50]}
        self.assertEqual(cells({"wells": {"PRD": [30, 50]}}), moved)
        with self.assertRaises(ValueError):  # outside the spacing bounds
            well_cells({"spacing_m": 1500.0})
        with self.assertRaises(KeyError):  # wells and a geometry key together
            well_cells({"wells": {"PRD": [30, 50]}, "azimuth_deg": 45.0})


@unittest.skipUnless(os.environ.get("WORKFLOWS_RUN_DARTS") == "1", "needs open-DARTS")
class GeoRisingAdapterTests(unittest.TestCase):
    def member(self, realization):
        from workflows.adapters.georising import Adapter
        from workflows.spec import ObservationSpec

        adapter, times = Adapter(MODEL), [3652.5, 7305.0]
        spec = ObservationSpec(
            wells=["INJ", "PRD"], quantities=["BHP", "BHT"], report_times=times
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = adapter.stage(adapter.snapshot(Path(tmp) / "inputs"), tmp + "/m")
            model = adapter.build(paths, realization)
            self.assertNotEqual(Path.cwd(), paths["inputs"])  # build() left the folder
            adapter.run(model, times)
            return adapter.observe(model, spec)["values"]

    def test_producer_cools_and_each_key_changes_the_result(self):
        base = self.member({})
        self.assertLess(base["PRD:BHT"][1], base["PRD:BHT"][0])  # thermal breakthrough
        self.assertGreater(base["INJ:BHP"][0], base["PRD:BHP"][0])
        controls = [{"rate": 4000.0}, {"spacing_m": 1200.0}, {"inj_temp": 320.0}]
        for realization in controls:
            moved = self.member(realization)
            self.assertGreater(moved["PRD:BHT"][1], base["PRD:BHT"][1])  # less cooling
        turned = self.member({"azimuth_deg": 90.0})
        self.assertNotAlmostEqual(turned["PRD:BHT"][1], base["PRD:BHT"][1], places=2)
        with self.assertRaises(KeyError):  # a parameter without a known target
            self.member({"tran_multiplier": 2.0})
        if "TESTBENCH_STORE" in os.environ:  # Egg field 1 in the first three layers
            field = self.member({"realization": 1})
            self.assertAlmostEqual(field["INJ:BHP"][1], 229.91, delta=0.5)
        from workflows.adapters.brugge_proxy import _import_model

        brugge = _import_model(MODEL.parent / "Uniform_Brugge")  # after another model
        self.assertIn("Uniform_Brugge", inspect.getfile(brugge))


if __name__ == "__main__":
    unittest.main()
