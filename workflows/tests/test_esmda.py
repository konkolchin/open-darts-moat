import unittest

import numpy as np

from workflows import gates
from workflows.esmda import MAP_NUGGET, ObservationLayout, gaspari_cohn
from workflows.spec import ObservationSpec


class GateTests(unittest.TestCase):
    def test_gates_on_synthetic_data(self):
        rng = np.random.default_rng(0)
        obs = np.zeros(50)
        sigma = np.ones(50)
        ens = rng.standard_normal((200, 50))
        self.assertAlmostEqual(gates.chi2(ens, obs, sigma), 1.0, delta=0.15)
        self.assertTrue(gates.chi2_band(1.0))
        self.assertFalse(gates.chi2_band(5.0))
        self.assertLess(gates.held_out_rmse(ens, obs, sigma), 0.3)
        self.assertAlmostEqual(gates.coverage(ens, obs, sigma), 1.0)
        # joint information: 50 data share one signal of 0.3 sigma each; none alone exceeds the noise
        shared = 0.3 * rng.standard_normal((200, 1)) * np.ones((1, 50))
        info = gates.information(shared, np.ones(50))
        self.assertEqual(info["directions_above_noise"], 1)
        self.assertGreater(info["largest_s2"], 3.0)
        self.assertAlmostEqual(
            info["dof_signal"],
            info["largest_s2"] / (1 + info["largest_s2"]),
            delta=0.01,
        )
        self.assertLess(float(shared.std(axis=0).max()), 1.0)
        self.assertEqual(
            gates.information(0.3 * rng.standard_normal((200, 5)), np.ones(5))[
                "directions_above_noise"
            ],
            0,
        )
        noisy = rng.standard_normal(4000)
        self.assertAlmostEqual(
            gates.coverage(np.zeros((8, 4000)), noisy, np.ones(4000)), 0.8, delta=0.03
        )
        self.assertLess(gates.spread_ratio(0.5 * ens, ens), 0.6)
        self.assertAlmostEqual(gates.gradient_angle([1, 0], [0, 1]), 90.0)
        self.assertAlmostEqual(gates.regret(95.0, 100.0, 50.0), 0.1)
        self.assertIsNone(gates.regret(95.0, 100.0, 100.0))
        self.assertAlmostEqual(gates.regret(-95.0, -100.0, -50.0, maximize=False), 0.1)
        self.assertTrue(gates.budget_exceeded(11, 10))

    def test_gaspari_cohn_taper(self):
        r = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
        t = gaspari_cohn(r, 1.0)
        self.assertAlmostEqual(t[0], 1.0)
        self.assertTrue(np.all(np.diff(t) <= 1e-12))
        self.assertAlmostEqual(t[4], 0.0, places=9)
        self.assertEqual(t[5], 0.0)
        self.assertTrue(np.all((t >= 0) & (t <= 1)))


class LayoutTests(unittest.TestCase):
    def test_layout_order_train_mask_and_sigma(self):
        obs = ObservationSpec(
            wells=["P1", "P2"],
            quantities=["oil_rate"],
            report_times=[10, 20, 30, 40, 50],
            held_out_fraction=0.4,
            sigma_rel=0.1,
            sigma_floor=1e-3,
        )
        layout = ObservationLayout(obs)
        self.assertEqual(len(layout.entries), 10)
        self.assertEqual(layout.train.sum(), 6)
        self.assertTrue(layout.train[:3].all() and not layout.train[3:5].any())
        observed = {
            "values": {
                "P1:oil_rate": [1, 2, 3, 4, 5],
                "P2:oil_rate": [10, 20, 30, 40, 50],
            }
        }
        vec = layout.vector(observed)
        np.testing.assert_array_equal(vec, [1, 2, 3, 4, 5, 10, 20, 30, 40, 50])
        sigma = layout.sigma(vec)
        self.assertAlmostEqual(sigma[0], 0.1 * 1.0)  # sigma_rel * |d|
        self.assertAlmostEqual(sigma[9], 0.1 * 50.0)
        self.assertTrue((sigma >= 1e-3).all())
        geometry = {
            "wells": {
                "P1": {"xyz": [0.0, 0.0, 36.0]},
                "P2": {"xyz": [100.0, 0.0, 36.0]},
            }
        }
        self.assertEqual(layout.positions(geometry).shape, (10, 2))

    def test_layout_with_map_quantities(self):
        obs = ObservationSpec(
            wells=["INJ"],
            quantities=["bhp"],
            report_times=[1, 2, 3, 4],
            held_out_fraction=0.25,
            sigma_abs=1.0,
            maps={"SEIS:dip": {"sigma_abs": 0.01, "noise_range_m": 150.0}},
        )
        observed = {
            "values": {
                "INJ:bhp": [10.0, 20.0, 30.0, 40.0],
                "SEIS:dip": [
                    [0.0, 0.0, 0.0],
                    [1.0, 2.0, 3.0],
                    [4.0, 5.0, 6.0],
                    [7, 8, 9],
                ],
            }
        }
        layout = ObservationLayout.from_observed(obs, observed)
        self.assertEqual(layout.map_sizes, {"SEIS:dip": 3})
        self.assertEqual(len(layout.entries), 4 + 12)
        self.assertEqual(layout.entries[4], ("SEIS:dip", 0, 0))
        self.assertEqual(int(layout.train.sum()), 3 + 9)
        self.assertEqual(int(layout.is_map.sum()), 12)
        vec = layout.vector(observed)
        np.testing.assert_array_equal(vec[:4], [10, 20, 30, 40])
        np.testing.assert_array_equal(vec[4:10], [0, 0, 0, 1, 2, 3])
        sigma = layout.sigma(vec)
        self.assertAlmostEqual(sigma[0], 1.0)
        self.assertTrue(np.allclose(sigma[4:], 0.01))
        geometry = {
            "wells": {"INJ": {"xyz": [5.0, 5.0, 0.0]}},
            "maps": {"SEIS:dip": [[0.0, 0.0], [100.0, 0.0], [1000.0, 0.0]]},
        }
        pos = layout.positions(geometry)
        np.testing.assert_array_equal(pos[0], [5.0, 5.0])
        np.testing.assert_array_equal(pos[6], [1000.0, 0.0])
        # the same layout from the stored sizes, and the correlated noise of a vintage
        again = ObservationLayout(obs, layout.map_sizes)
        self.assertEqual(again.entries, layout.entries)
        noise = np.array(
            [layout.noise(np.random.default_rng(s), geometry) for s in range(400)]
        )
        self.assertEqual(noise.shape, (400, 16))
        corr = np.corrcoef(noise[:, 4], noise[:, 5])[0, 1]  # 100 m apart, range 150 m
        far = np.corrcoef(noise[:, 4], noise[:, 6])[0, 1]  # 1,000 m apart
        self.assertAlmostEqual(
            corr, (1 - MAP_NUGGET) * np.exp(-3.0 * (100.0 / 150.0) ** 2), delta=0.12
        )
        self.assertLess(abs(far), 0.2)
        self.assertAlmostEqual(float(noise[:, 4].std()), 1.0, delta=0.15)
        # practical range: 0.05 of the correlated share at the declared distance; the nugget
        # keeps the matrix well conditioned however long the range
        at_range = {"maps": {"SEIS:dip": [[0.0, 0.0], [150.0, 0.0], [1000.0, 0.0]]}}
        self.assertAlmostEqual(
            layout.map_correlation("SEIS:dip", at_range)[0, 1],
            (1 - MAP_NUGGET) * np.exp(-3.0),
            places=6,
        )
        dense = {"maps": {"SEIS:dip": [[100.0 * i, 0.0] for i in range(3)]}}
        long_range = ObservationLayout(
            ObservationSpec(
                **{
                    **obs.__dict__,
                    "maps": {"SEIS:dip": {"sigma_abs": 0.01, "noise_range_m": 1e5}},
                }
            ),
            layout.map_sizes,
        )
        self.assertLess(
            np.linalg.cond(long_range.map_correlation("SEIS:dip", dense)), 100.0
        )
        self.assertEqual(layout.error_model()["SEIS:dip"]["noise_range_m"], 150.0)
        # whitening: the update sees independent errors of unit variance, wells untouched
        white = layout.whitening(geometry)
        corr_full = np.eye(16)
        for k in range(4):
            rows = np.arange(4 + 3 * k, 7 + 3 * k)
            corr_full[np.ix_(rows, rows)] = layout.map_correlation("SEIS:dip", geometry)
        np.testing.assert_allclose(white @ corr_full @ white.T, np.eye(16), atol=1e-6)
        np.testing.assert_array_equal(white[:4, :4], np.eye(4))
        independent = ObservationSpec(
            **{**obs.__dict__, "maps": {"SEIS:dip": {"sigma_abs": 0.01}}}
        )
        self.assertIsNone(
            ObservationLayout(independent, layout.map_sizes).whitening(geometry)
        )
        with self.assertRaises(ValueError):  # a map that was never observed
            ObservationLayout(obs)

    def test_linear_gaussian_twin_reduces_misfit(self):
        try:
            import dageo
        except ImportError:
            self.skipTest("dageo not installed")
        rng = np.random.default_rng(1)
        g = rng.standard_normal((20, 8))
        truth = rng.standard_normal(8)
        d_obs = g @ truth + 0.05 * rng.standard_normal(20)
        prior = truth + rng.standard_normal((40, 8))

        def forward(models):
            return models @ g.T

        post, _ = dageo.esmda(
            model_prior=prior,
            forward=forward,
            data_obs=d_obs,
            sigma=0.05,
            alphas=4,
            random=rng,
        )
        self.assertLess(
            gates.chi2(forward(post), d_obs, np.full(20, 0.05)),
            gates.chi2(forward(prior), d_obs, np.full(20, 0.05)),
        )
        self.assertLess(
            np.sqrt(np.mean((post.mean(axis=0) - truth) ** 2)),
            np.sqrt(np.mean((prior.mean(axis=0) - truth) ** 2)),
        )


if __name__ == "__main__":
    unittest.main()
