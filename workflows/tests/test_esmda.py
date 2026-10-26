import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from workflows import gates
from workflows.esmda import MAP_NUGGET, ObservationLayout, gaspari_cohn, taper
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

    def test_layout_with_map_times_and_quantity_noise(self):
        obs = ObservationSpec(
            wells=["INJ", "OBS1"],
            quantities=["bhp", "sg"],
            report_times=[1, 2, 3, 4, 5, 6],
            held_out_fraction=1 / 3,
            sigma_abs={"bhp": 1.0, "sg": 0.05},
            maps={"SEIS:dip": {"sigma_abs": 0.01, "noise_range_m": 150.0}},
            map_times=[2, 4, 6],
        )
        self.assertEqual(obs.vintages(), [1, 3, 5])
        series = {
            f"{w}:{q}": [float(t) for t in range(6)]
            for w in obs.wells
            for q in obs.quantities
        }
        maps = [
            [10.0 * m + j for j in range(3)] for m in range(3)
        ]  # one vector per map time
        observed = {"values": {**series, "SEIS:dip": maps}}
        layout = ObservationLayout.from_observed(obs, observed)
        self.assertEqual(len(layout.entries), 2 * 2 * 6 + 3 * 3)
        map_entries = [e for e in layout.entries if e[2] >= 0]
        self.assertEqual(sorted({k for _, k, _ in map_entries}), [1, 3, 5])
        vec = layout.vector(observed)
        np.testing.assert_array_equal(vec[24:], [0, 1, 2, 10, 11, 12, 20, 21, 22])
        # report times 1-4 assimilated: the vintages at report times 2 and 4, not 6
        self.assertEqual(int((layout.train & layout.is_map).sum()), 6)
        self.assertEqual(int((layout.train & ~layout.is_map).sum()), 2 * 2 * 4)
        sigma = layout.sigma(vec)
        self.assertTrue(np.allclose(sigma[0:6], 1.0) and np.allclose(sigma[6:12], 0.05))
        self.assertTrue(np.allclose(sigma[24:], 0.01))
        geometry = {
            "wells": {
                "INJ": {"xyz": [0.0, 0.0, 0.0]},
                "OBS1": {"xyz": [2000.0, 0.0, 0.0]},
            },
            "maps": {"SEIS:dip": [[0.0, 0.0], [100.0, 0.0], [1000.0, 0.0]]},
        }
        noise = layout.noise(np.random.default_rng(3), geometry)
        self.assertEqual(noise.shape, (33,))
        white = layout.whitening(geometry)
        rows = np.arange(24, 27)  # the first vintage
        np.testing.assert_allclose(
            white[np.ix_(rows, rows)]
            @ layout.map_correlation("SEIS:dip", geometry)
            @ white[np.ix_(rows, rows)].T,
            np.eye(3),
            atol=1e-6,
        )
        np.testing.assert_array_equal(white[:24, :24], np.eye(24))
        # an adapter that ignores map_times returns a map per report time: refused
        every = {"values": {**series, "SEIS:dip": maps + maps}}
        with self.assertRaises(ValueError):
            layout.vector(every)

    def test_taper_leaves_well_series_untapered(self):
        obs = ObservationSpec(
            wells=["INJ", "OBS1"],
            quantities=["bhp", "sg"],
            report_times=[1, 2],
            sigma_abs={"bhp": 0.25, "INJ:bhp": 1.0, "sg": 0.05},
            maps={"SEIS:dip": {"sigma_abs": 0.01}},
        )
        layout = ObservationLayout(obs, {"SEIS:dip": 1})
        geometry = {
            "wells": {
                "INJ": {"xyz": [0.0, 0.0, 0.0]},
                "OBS1": {"xyz": [5000.0, 0.0, 0.0]},
            },
            "maps": {"SEIS:dip": [[5000.0, 0.0]]},
        }
        cells = np.array([[0.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])
        keys = [e[0] for e in layout.entries]
        wells = [n for n, (_, _, j) in enumerate(layout.entries) if j < 0]
        t = taper(layout, geometry, cells, 1000.0)
        self.assertTrue(np.all(t[:, wells] == 1.0))  # no distance scale for well series
        self.assertEqual(
            t[0, keys.index("SEIS:dip")], 0.0
        )  # 5 km away, beyond 2 lengths
        self.assertEqual(t[1, keys.index("SEIS:dip")], 1.0)
        # a subset of the columns (the assimilated data in run_esmda): the same values
        some = np.arange(len(keys)) % 2 == 1
        np.testing.assert_array_equal(
            taper(layout, geometry, cells, 1000.0, some), t[:, some]
        )
        # a series' own noise before its quantity's
        sigma = layout.sigma(np.zeros(len(keys)))
        self.assertEqual(sigma[keys.index("INJ:bhp")], 1.0)
        self.assertEqual(sigma[keys.index("OBS1:bhp")], 0.25)
        self.assertEqual(sigma[keys.index("OBS1:sg")], 0.05)
        # a series without noise (a spec built in code, not validated) is an error, not NaN
        obs.sigma_abs = {"bhp": 0.25}
        with self.assertRaises(ValueError):
            layout.sigma(np.zeros(len(keys)))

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


def toy_twin(maps: bool = True) -> dict:
    """An ES-MDA twin on the analytic adapter: dense well series, maps at three of ten report times
    and a noise per quantity and series."""
    doc = {
        "name": "toy-twin",
        "workflow": "hm-esmda",
        "seed_root": 7,
        "model": {
            "model_dir": str(Path(__file__).parent),
            "adapter": "workflows.tests.toy_hm_adapter",
        },
        "parameters": [
            {
                "name": "k",
                "family": "LogPermField",
                "args": {
                    "target": "permx",
                    "mean_log10": 2.0,
                    "sigma_log10": 0.3,
                    "range_m": 400.0,
                },
            }
        ],
        "observations": {
            "wells": ["INJ", "OBS1"],
            "quantities": ["bhp", "sg"],
            "report_times": [float(t) for t in range(1, 11)],
            "held_out_fraction": 0.2,
            "sigma_abs": {"bhp": 0.05, "INJ:bhp": 0.1, "sg": 0.02},
            "maps": {"SEIS:a": {"sigma_abs": 0.02, "noise_range_m": 300.0}},
            "map_times": [3.0, 6.0, 10.0],
        },
        "design": {
            "ne": 60,
            "n_steps": 4,
            "localization_length_m": 600.0,
            "bounds_sigma": 3.0,
        },
    }
    if not maps:
        del doc["observations"]["maps"]
    return doc


class ToyTwinTests(unittest.TestCase):
    def test_maps_at_vintages_dense_series_and_the_same_well_data_in_both_arms(self):
        try:
            import dageo  # noqa: F401
        except ImportError:
            self.skipTest("dageo not installed")
        from workflows.esmda import make_truth, run_esmda
        from workflows.executor import SerialExecutor
        from workflows.spec import StudySpec

        with tempfile.TemporaryDirectory() as tmp:
            joint = StudySpec.from_dict(toy_twin())
            truth = make_truth(joint, Path(tmp) / "joint", executor=SerialExecutor())
            entries = [tuple(e) for e in truth["entries"]]
            self.assertEqual(len(entries), 2 * 2 * 10 + 3 * 9)
            self.assertEqual(sorted({k for _, k, j in entries if j >= 0}), [2, 5, 9])
            train = np.array(truth["train_mask"])
            held_maps = [
                k
                for (_, k, j), t in zip(entries, train, strict=True)
                if j >= 0 and not t
            ]
            self.assertEqual(
                set(held_maps), {9}
            )  # the last vintage is held out, the others not
            self.assertEqual(int(train.sum()), 2 * 2 * 8 + 2 * 9)
            run_esmda(joint, Path(tmp) / "joint", executor=SerialExecutor())
            d_obs = np.array(truth["d_obs"])
            sigma = np.array(truth["sigma"])
            keys = np.array([e[0] for e in entries])
            first = np.load(Path(tmp) / "joint" / "data_step0.npy")
            last = np.load(Path(tmp) / "joint" / "data_step4.npy")
            for key in (
                "INJ:bhp",
                "OBS1:sg",
                "SEIS:a",
            ):  # the ensemble mean moves toward the data
                rows = (keys == key) & train
                before = np.sqrt(np.mean(((first.mean(0) - d_obs) / sigma)[rows] ** 2))
                after = np.sqrt(np.mean(((last.mean(0) - d_obs) / sigma)[rows] ** 2))
                self.assertLess(after, before, key)
            summary = json.loads(
                (Path(tmp) / "joint" / "esmda_summary.json").read_text()
            )
            self.assertEqual(summary["nd_maps"], 27)
            # the wells-only arm of the same truth draws the same well data
            wells = StudySpec.from_dict(toy_twin(maps=False))
            alone = make_truth(wells, Path(tmp) / "wells", executor=SerialExecutor())
            n = len(alone["d_obs"])
            np.testing.assert_array_equal(np.array(alone["d_obs"]), d_obs[:n])
            self.assertEqual([tuple(e) for e in alone["entries"]], entries[:n])
            # a survey only after the assimilated times: held out, no map training gate
            doc = toy_twin()
            doc["observations"]["map_times"] = [10.0]
            doc["design"].update(ne=20, n_steps=1)
            late = StudySpec.from_dict(doc)
            make_truth(late, Path(tmp) / "late", executor=SerialExecutor())
            run_esmda(late, Path(tmp) / "late", executor=SerialExecutor())
            summary = json.loads(
                (Path(tmp) / "late" / "esmda_summary.json").read_text()
            )
            self.assertTrue(all("chi2_train_maps" not in s for s in summary["steps"]))
            self.assertTrue(all(np.isfinite(s["chi2_train"]) for s in summary["steps"]))
            self.assertEqual(summary["map_errors"], "independent")  # nothing whitened


if __name__ == "__main__":
    unittest.main()
