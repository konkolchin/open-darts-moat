import unittest

import numpy as np

from workflows.members import GeostatField, Parameterization
from workflows.spec import SpecError


def lattice(nx=40, ny=40, dx=100.0):
    x, y = np.meshgrid(np.arange(nx) * dx, np.arange(ny) * dx)
    return {"centroids": np.column_stack([x.ravel(), y.ravel(), np.zeros(nx * ny)])}


class GeostatFieldTests(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            GeostatField(name="f", target="poro", model="cubic")
        with self.assertRaises(ValueError):
            GeostatField(name="f", target="poro", range_m=[100.0, 100.0])
        with self.assertRaises(ValueError):
            GeostatField(name="f", target="poro", bounds=[0.3, 0.1])
        with self.assertRaises(ValueError):
            GeostatField(
                name="f", target="poro", derive={"poro": {"base": 1, "slope": 2}}
            )
        with self.assertRaises(ValueError):
            GeostatField(name="f", target="poro", derive={"permx": [1.0, 2.0]})
        with self.assertRaises(SpecError):
            Parameterization.from_specs(
                [{"name": "f", "family": "GeostatField", "args": {"trend": "none"}}],
                lattice(),
            )

    def test_seed_reproducible_and_unit_point(self):
        f = GeostatField(name="f", target="poro", mean=0.2, std=0.03)
        f.set_geometry(lattice(10, 10))
        a, b = f.scores(123), f.scores(123)
        np.testing.assert_array_equal(a, b)
        self.assertEqual(a.shape, (100,))
        self.assertFalse(np.allclose(a, f.scores(124)))
        self.assertEqual(f.dim, 1)
        r = {}
        f.contribute(r, f.from_unit(np.array([0.37])))
        self.assertEqual(r["poro"].shape, (100,))

    def test_variogram_of_lattice_fields(self):
        import gstools as gs

        geometry = lattice(60, 60, 50.0)
        f = GeostatField(
            name="f", target="poro", range_m=[900.0, 900.0, 10.0], model="exponential"
        )
        f.set_geometry(geometry)
        fields = f.sample_scores(np.random.default_rng(1), 8)
        self.assertEqual(fields.shape, (8, 3600))
        self.assertAlmostEqual(float(fields.std()), 1.0, delta=0.15)
        xy = geometry["centroids"][:, :2]
        bins = np.arange(0.0, 1801.0, 100.0)
        centers, gamma = gs.vario_estimate((xy[:, 0], xy[:, 1]), list(fields), bins)
        # practical range 900 m: the exponential model gives 1 - exp(-3 h / 900)
        for h in (300.0, 450.0, 900.0):
            model = 1.0 - np.exp(-3.0 * h / 900.0)
            self.assertAlmostEqual(
                float(np.interp(h, centers, gamma)), model, delta=0.15
            )

    def test_physical_transform_bounds_trend_and_derived_keys(self):
        geometry = lattice(5, 4)
        geometry["trends"] = {"poro": np.full(20, 0.1), "log10_permx": np.full(20, 1.5)}
        f = GeostatField(
            name="f",
            target="poro",
            mean=0.1,
            std=0.05,
            trend="poro",
            bounds=[0.05, 0.3],
            derive={"permx": {"base": "log10_permx", "slope": 10.0}},
        )
        f.set_geometry(geometry)
        out = f.physical(np.array([0.0] * 18 + [1.0, 50.0]))
        self.assertAlmostEqual(out["poro"][0], 0.2)  # mean + trend, no perturbation
        self.assertAlmostEqual(out["poro"][-1], 0.3)  # clipped
        self.assertAlmostEqual(out["permx"][0], 10.0**1.5)  # the data's value is kept
        self.assertAlmostEqual(out["permx"][18], 10.0 ** (1.5 + 10.0 * 0.05))
        self.assertAlmostEqual(out["permx"][19], 10.0 ** (1.5 + 10.0 * 0.1))
        g = GeostatField(name="g", target="permx", mean=2.0, std=0.3, transform="log10")
        g.set_geometry(lattice(5, 4))
        self.assertAlmostEqual(g.physical(np.zeros(20))["permx"][3], 100.0)

    def test_parameterization_sets_geometry_and_realization(self):
        specs = [
            {
                "name": "poro",
                "family": "GeostatField",
                "args": {"mean": 0.2, "std": 0.02, "range_m": [500.0, 500.0, 5.0]},
            }
        ]
        p = Parameterization.from_specs(specs, lattice(6, 6))
        self.assertEqual(p.dim, 1)
        r = p.to_realization(np.array([0.5]))
        self.assertEqual(r["poro"].shape, (36,))
        self.assertTrue(np.all((r["poro"] > 0.1) & (r["poro"] < 0.3)))
        with self.assertRaises(RuntimeError):  # no geometry: cannot be sampled
            Parameterization.from_specs(specs).to_realization(np.array([0.5]))


if __name__ == "__main__":
    unittest.main()
