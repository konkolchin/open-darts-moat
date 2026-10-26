"""ES-MDA history matching of a per-cell field over ``dageo`` (design 6.3).

The parameter vector of the smoother is the field's score vector (``GeostatField``) or its log10
values (``LogPermField``); the realization of a member follows from the family (``physical``, or
``10 ** x``). Data are the well series of the observation contract and, when declared, its map
quantities (one vector per map time, a reduced attribute map of a vintage). The errors of a
map vintage are correlated: a Gaussian covariance with the practical range ``noise_range_m``
(0.05 at that distance) plus an independent share ``MAP_NUGGET`` per element. The update whitens
the map data with the symmetric inverse square root of that covariance, so it assumes the errors
the truth's noise has; without localization it equals the full-covariance update, and
localization tapers the gain of each whitened datum at its element. Gaspari-Cohn localization on
the distance between cell centroids and the position of each map element; a well series is not
tapered, since a pressure reads the whole connected volume and has no useful distance scale.
Bounds enforced after every update, per-step persistence and gates, on all data and on the plume
region of the maps. The identical twin draws the truth from the declared prior with a
seed index disjoint from the members; a mis-specified twin draws it from the family with
``reference.truth_overrides`` applied (a range, a model, a mean outside the prior). The truth
records its map-error model and its sources; ``run`` refuses a truth that differs from its own.
"""

from __future__ import annotations

import contextlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

from workflows import gates
from workflows.adapter import load_adapter
from workflows.ensemble import check_targets
from workflows.executor import IsolatedExecutor, MemberTask, run_members
from workflows.journal import (
    StudyStore,
    atomic_write_json,
    member_fingerprint,
    provenance,
    study_source_fingerprint,
)
from workflows.members import GeostatField, LogPermField, Parameterization, jsonable
from workflows.spec import ObservationSpec, SpecError, StudySpec

TRUTH_SEED_INDEX = 999  # geology substream index reserved for the hidden truth
MAP_NUGGET = 0.05  # share of a map element's error variance that is independent of its neighbours


def gaspari_cohn(distance: np.ndarray, length: float) -> np.ndarray:
    """Fifth-order compact taper (Gaspari and Cohn 1999); zero beyond ``2 * length``."""
    r = np.asarray(distance, dtype=float) / float(length)
    taper = np.zeros_like(r)
    near = r <= 1.0
    far = (r > 1.0) & (r <= 2.0)
    x = r[near]
    taper[near] = -0.25 * x**5 + 0.5 * x**4 + 0.625 * x**3 - 5.0 / 3.0 * x**2 + 1.0
    x = r[far]
    taper[far] = (
        x**5 / 12.0
        - 0.5 * x**4
        + 0.625 * x**3
        + 5.0 / 3.0 * x**2
        - 5.0 * x
        + 4.0
        - 2.0 / (3.0 * x)
    )
    return np.clip(taper, 0.0, 1.0)


class ObservationLayout:
    """Fixed order of the observation vector: well series by (well, quantity, report time), then
    map quantities by (quantity, map time, element). An entry is ``(key, k, j)`` with ``k`` the
    index of the report time and the element ``j`` -1 for a well series; ``map_sizes`` gives the
    elements of each map quantity. An adapter returns a map quantity as one vector per map time
    (``ObservationSpec.map_times``, every report time without it)."""

    def __init__(self, observation: ObservationSpec, map_sizes: dict | None = None):
        self.observation = observation
        times = list(observation.report_times)
        n_train = max(1, int(round(len(times) * (1.0 - observation.held_out_fraction))))
        self.map_sizes = {k: int(v) for k, v in (map_sizes or {}).items()}
        self.vintages = observation.vintages()  # report-time index of each map time
        self.map_position = {k: m for m, k in enumerate(self.vintages)}
        self.entries = [
            (f"{w}:{q}", k, -1)
            for w in observation.wells
            for q in observation.quantities
            for k in range(len(times))
        ]
        for key in observation.maps:
            if key not in self.map_sizes:
                raise ValueError(f"map quantity {key!r} has no size (not observed yet)")
            self.entries += [
                (key, k, j) for k in self.vintages for j in range(self.map_sizes[key])
            ]
        self.train = np.array([k < n_train for (_, k, _) in self.entries])
        self.is_map = np.array([j >= 0 for (_, _, j) in self.entries])
        self.times = times

    @classmethod
    def from_observed(cls, observation: ObservationSpec, observed: dict):
        """Layout whose map sizes come from one member's observation (``values[key][0]``)."""
        sizes = {}
        for key in observation.maps:
            if key not in observed["values"]:
                raise ValueError(
                    f"the adapter did not observe the map quantity {key!r}"
                )
            sizes[key] = len(observed["values"][key][0])
        return cls(observation, sizes)

    def vector(self, observed: dict) -> np.ndarray:
        values = observed["values"]
        for key in self.observation.maps:
            if len(values[key]) != len(self.vintages):
                raise ValueError(
                    f"{key}: {len(values[key])} map vectors for {len(self.vintages)} map times"
                )
        return np.array(
            [
                values[key][k] if j < 0 else values[key][self.map_position[k]][j]
                for (key, k, j) in self.entries
            ],
            dtype=float,
        )

    def positions(self, geometry: dict) -> np.ndarray:
        """Horizontal position of every datum: the well, or the map element (``geometry["maps"]``)."""
        out = []
        for key, _, j in self.entries:
            if j < 0:
                out.append(geometry["wells"][key.split(":")[0]]["xyz"][:2])
            else:
                out.append(geometry["maps"][key][j])
        return np.array(out, dtype=float)

    def sigma(self, clean: np.ndarray) -> np.ndarray:
        """Per entry: ``max(sigma_abs, sigma_rel * |d|, sigma_floor)`` for well series (from a
        mapping: the series' own value, else its quantity's), the declared ``sigma_abs`` of a map
        quantity for its elements."""
        obs = self.observation
        if isinstance(obs.sigma_abs, dict):
            m = obs.sigma_abs
            sigma = np.zeros(len(self.entries))
            for n, (key, _, j) in enumerate(self.entries):
                if j < 0:
                    value = m.get(key, m.get(key.split(":", 1)[1]))
                    if value is None:
                        raise ValueError(f"sigma_abs has no noise for {key}")
                    sigma[n] = value
        else:
            sigma = np.full(clean.shape, obs.sigma_abs or 0.0, dtype=float)
        if obs.sigma_rel:
            sigma = np.maximum(sigma, obs.sigma_rel * np.abs(clean))
        sigma = np.maximum(sigma, obs.sigma_floor)
        for n, (key, _, j) in enumerate(self.entries):
            if j >= 0:
                sigma[n] = obs.maps[key]["sigma_abs"]
        return sigma

    def map_correlation(self, key: str, geometry: dict | None) -> np.ndarray | None:
        """Error correlation of the elements of one vintage of a map quantity: Gaussian with the
        practical range ``noise_range_m`` (0.05 at that distance) on ``1 - MAP_NUGGET`` of the
        variance, independent on the rest (the nugget keeps the covariance well conditioned);
        None without a range."""
        length = self.observation.maps[key].get("noise_range_m")
        if not length:
            return None
        if geometry is None or key not in geometry.get("maps", {}):
            raise ValueError(f"correlated noise of {key!r} needs its map positions")
        xy = np.asarray(geometry["maps"][key], dtype=float)
        d2 = ((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
        return (1.0 - MAP_NUGGET) * np.exp(
            -3.0 * d2 / float(length) ** 2
        ) + MAP_NUGGET * np.eye(xy.shape[0])

    def error_model(self) -> dict:
        """The declared map errors with the correlation model of this code, recorded by the truth
        and compared by ``run``."""
        return {
            key: {
                "sigma_abs": spec.get("sigma_abs"),
                "noise_range_m": spec.get("noise_range_m"),
                "correlation": "gaussian, practical range",
                "nugget": MAP_NUGGET,
            }
            for key, spec in self.observation.maps.items()
        }

    def _vintage_rows(self, key: str, k: int) -> np.ndarray:
        return np.flatnonzero([e[0] == key and e[1] == k for e in self.entries])

    def noise(self, rng: np.random.Generator, geometry: dict | None) -> np.ndarray:
        """Standard-normal noise per entry; the elements of a map vintage are correlated as
        ``map_correlation`` says."""
        noise = rng.standard_normal(len(self.entries))
        for key in self.observation.maps:
            corr = self.map_correlation(key, geometry)
            if corr is None:
                continue
            factor = np.linalg.cholesky(corr)
            for k in self.vintages:
                rows = self._vintage_rows(key, k)
                noise[rows] = factor @ rng.standard_normal(len(rows))
        return noise

    def whitening(self, geometry: dict | None) -> np.ndarray | None:
        """``W`` with ``W C W^T = I`` for the error correlation ``C`` of all entries: the symmetric
        inverse square root of ``map_correlation`` per map vintage, the identity elsewhere; None
        when every error is independent."""
        white = None
        for key in self.observation.maps:
            corr = self.map_correlation(key, geometry)
            if corr is None:
                continue
            values, vectors = np.linalg.eigh(corr)
            root = (vectors / np.sqrt(values)) @ vectors.T
            white = np.eye(len(self.entries)) if white is None else white
            for k in self.vintages:
                rows = self._vintage_rows(key, k)
                white[np.ix_(rows, rows)] = root
        return white


def taper(layout, geometry, centroids, length: float, entries=None) -> np.ndarray:
    """Gaspari-Cohn localization matrix (cells x entries) on the horizontal distance between the
    cell centroids and each map element; the well series are not tapered (1). ``entries`` (a
    boolean mask over the layout) keeps only those columns, e.g. the assimilated data."""
    keep = np.ones(len(layout.entries), dtype=bool) if entries is None else entries
    xy = np.asarray(centroids, dtype=float)[:, :2]
    positions = layout.positions(geometry)[keep]
    dist = np.sqrt(((xy[:, None, :] - positions[None, :, :]) ** 2).sum(axis=2))
    out = gaspari_cohn(dist, float(length))
    out[:, ~layout.is_map[keep]] = 1.0
    return out


class FieldModel:
    """The one field family of a history-matching study, as the smoother sees it: a parameter
    vector per member (scores or log10 values) and the realization it stands for."""

    def __init__(self, family):
        self.family = family

    @classmethod
    def from_spec(cls, spec: StudySpec, geometry: dict, overrides: dict | None = None):
        parameterization = Parameterization.from_specs(spec.parameters, geometry)
        families = parameterization.families
        fields = [f for f in families if isinstance(f, GeostatField | LogPermField)]
        if len(fields) != 1 or len(families) != 1:
            raise ValueError(
                "hm-esmda expects exactly one GeostatField or LogPermField parameter"
            )
        family = fields[0]
        if overrides:
            family = replace(family, **overrides)
            if isinstance(family, GeostatField):
                family.set_geometry(geometry)
            else:
                family.set_centroids(geometry["centroids"])
        return cls(family)

    @property
    def centroids(self) -> np.ndarray:
        return np.asarray(self.family.centroids, dtype=float)

    def prior(self, rng: np.random.Generator, n: int) -> np.ndarray:
        if isinstance(self.family, GeostatField):
            return self.family.sample_scores(rng, n)
        return self.family.sample_log10(rng, n)

    def realization(self, row: np.ndarray) -> dict:
        if isinstance(self.family, GeostatField):
            return jsonable(self.family.physical(np.asarray(row, dtype=float)))
        return {self.family.target: (10.0 ** np.asarray(row, dtype=float)).tolist()}

    def bounds(self, k: float) -> tuple:
        """Clip limits of the parameter vector: ``k`` standard deviations."""
        if isinstance(self.family, GeostatField):
            return -k, k
        f = self.family
        return f.mean_log10 - k * f.sigma_log10, f.mean_log10 + k * f.sigma_log10


def _prepare(spec: StudySpec, study_root, command: str):
    store = StudyStore(study_root)
    store.write_spec(spec)
    adapter = load_adapter(spec.model.adapter, spec.model.model_dir)
    snapshot = adapter.snapshot(store.root / "inputs")
    geometry = adapter.geometry(snapshot)
    if geometry is None:
        raise ValueError(
            f"{spec.model.adapter} gives no geometry for {spec.model.model_dir}"
        )
    store.write_geometry(geometry)
    check_targets(Parameterization.from_specs(spec.parameters, geometry), adapter)
    prov = provenance(
        sources=(spec.model.adapter, spec.model.model_dir),
        patch_dir=store.root / "provenance" / command,
    )
    prov["input_hashes"] = snapshot.files
    identities = (
        spec.identities(prov)
        if prov["engine_fingerprint"]
        else {"workflow_run_hash": spec.workflow_run_hash()}
    )
    return store, adapter, snapshot, geometry, prov, identities


def _started(store, spec, identities, prov, stage: str) -> None:
    """The manifest of a command from its start, so that it always describes the patches."""
    store.write_manifest(
        {
            "identities": identities,
            "provenance": prov,
            "seeds": spec.seeds().to_dict(),
            "stage": f"{stage} (running)",
        }
    )


def _forward_factory(
    spec, store, snapshot, identities, prov, field, executor, prefix="w", resume=True
):
    """``forward(params) -> [observation dict per member]`` through the executor."""
    counter = {"wave": 0}

    def forward(params: np.ndarray) -> list:
        wave = counter["wave"]
        counter["wave"] += 1
        tasks = [
            MemberTask(
                member=f"{prefix}{wave:02d}m{i:04d}",
                study_root=str(store.root),
                adapter=spec.model.adapter,
                model_dir=spec.model.model_dir,
                snapshot={"root": snapshot.root, "files": snapshot.files},
                realization=field.realization(row),
                report_times=list(spec.observations.report_times),
                observation=spec.observations.__dict__,
                spec_hash=identities["workflow_run_hash"],
                input_hash=snapshot.hash,
                binary_fingerprint=member_fingerprint(prov),
            )
            for i, row in enumerate(params)
        ]
        results = run_members(store, tasks, executor, resume=resume)
        failed = [
            t.member for t, r in zip(tasks, results, strict=False) if r.status != "ok"
        ]
        if failed:
            raise RuntimeError(
                f"ES-MDA wave {wave}: members failed permanently: {failed}"
            )
        return [r.payload["observation"] for r in results]

    return forward


def make_truth(spec: StudySpec, study_root, executor=None) -> dict:
    """Twin truth: a draw of the field (seed index disjoint from members; ``reference.truth_overrides``
    change the family for a mis-specified truth), its noisy data and the data layout."""
    store, adapter, snapshot, geometry, prov, identities = _prepare(
        spec, study_root, "truth"
    )
    _started(store, spec, identities, prov, "truth")
    overrides = dict(spec.reference.get("truth_overrides", {}))
    field = FieldModel.from_spec(spec, geometry, overrides)
    truth_index = int(spec.reference.get("truth_seed_index", TRUTH_SEED_INDEX))
    x_true = field.prior(spec.seeds().generator("geology", truth_index), 1)[0]
    executor = executor or _executor(spec)
    forward = _forward_factory(
        spec, store, snapshot, identities, prov, field, executor, prefix="t"
    )
    observed = forward(x_true[None, :])[0]
    layout = ObservationLayout.from_observed(spec.observations, observed)
    clean = layout.vector(observed)
    sigma = layout.sigma(clean)
    noise = layout.noise(
        spec.seeds().generator("observation_noise", truth_index), geometry
    )
    truth = {
        "truth_seed_index": truth_index,
        "truth_overrides": overrides,
        "x_true": x_true.tolist(),
        "d_clean": clean.tolist(),
        "d_obs": (clean + sigma * noise).tolist(),
        "sigma": sigma.tolist(),
        "train_mask": layout.train.tolist(),
        "entries": [list(e) for e in layout.entries],
        "map_sizes": layout.map_sizes,
        "map_errors": layout.error_model(),
        "sources": {
            "source_fingerprint": prov["source_fingerprint"],
            "member_fingerprint": member_fingerprint(prov),
            "truth_generation_hash": identities.get("truth_generation_hash"),
        },
    }
    truth_dir = store.root / "truth"
    truth_dir.mkdir(exist_ok=True)
    atomic_write_json(truth_dir / "truth.json", truth)
    store.write_manifest(
        {
            "identities": identities,
            "provenance": prov,
            "seeds": spec.seeds().to_dict(),
            "stage": "truth",
        }
    )
    store.append_event(
        {
            "stage": "truth",
            "nd": int(clean.size),
            "n_train": int(layout.train.sum()),
            "nd_maps": int(layout.is_map.sum()),
        }
    )
    return truth


def _executor(spec: StudySpec):
    return IsolatedExecutor(
        n_workers=spec.compute.max_workers,
        threads_per_member=spec.compute.threads_per_member,
        gpu_workers=spec.compute.gpu_workers,
        timeout_s=spec.compute.walltime_s,
        retries=spec.compute.retries,
        memory_per_member_gb=spec.compute.memory_per_member_gb,
    )


def run_esmda(spec: StudySpec, study_root, executor=None, resume: bool = True) -> dict:
    """Assimilate the training data with ES-MDA; gates and persistence after every step."""
    import dageo

    truth_path = Path(study_root) / "truth" / "truth.json"
    if not truth_path.exists():
        raise FileNotFoundError(
            "run `truth` first (twins only: observed data are not supported yet)"
        )
    with open(truth_path, encoding="utf-8") as handle:
        truth = json.load(handle)
    layout = ObservationLayout(spec.observations, truth.get("map_sizes"))
    current = study_source_fingerprint(spec.model.adapter, spec.model.model_dir)
    d = spec.design
    problems = []
    if isinstance(d.get("alphas"), list) and len(d["alphas"]) != int(d["n_steps"]):
        problems.append("$.design.alphas: one inflation factor per step of n_steps")
    if [list(e) for e in layout.entries] != truth["entries"]:
        problems.append(
            "truth/truth.json: the observation contract differs from the one of the truth"
        )
    if truth.get("map_errors", {}) != layout.error_model():
        problems.append(
            "truth/truth.json: the map errors of the truth differ from the ones of the spec "
            "and this code: draw the truth again (`truth`)"
        )
    drawn = truth.get("sources", {}).get("source_fingerprint")
    if drawn != current:
        problems.append(
            "truth/truth.json: the truth was drawn with other Python sources than this run "
            f"({drawn and drawn[:12]} -> {current[:12]}): draw it again (`truth`) or restore "
            "the sources"
        )
    if problems:
        raise SpecError(problems)
    store, adapter, snapshot, geometry, prov, identities = _prepare(
        spec, study_root, "run"
    )
    _started(store, spec, identities, prov, "esmda")
    field = FieldModel.from_spec(spec, geometry)
    ne, n_steps = int(d["ne"]), int(d["n_steps"])
    alphas = d.get("alphas") or n_steps
    lo, hi = field.bounds(float(d.get("bounds_sigma", 4.0)))
    train = np.array(truth["train_mask"], dtype=bool)
    d_obs, sigma = np.array(truth["d_obs"]), np.array(truth["sigma"])
    prior = field.prior(spec.seeds().generator("geology"), ne)
    executor = executor or _executor(spec)
    forward_raw = _forward_factory(
        spec, store, snapshot, identities, prov, field, executor, resume=resume
    )

    history = {"data": [], "params": []}

    white = layout.whitening(geometry)
    if white is not None and (train & layout.is_map).any():
        white = white[np.ix_(train, train)]
    else:  # no map datum assimilated: none declared, or every vintage held out
        white = None

    def forward_all(params):
        return np.array([layout.vector(o) for o in forward_raw(params)])

    def forward(params):
        full = forward_all(params)
        history["data"].append(full)
        return full[:, train] if white is None else full[:, train] @ white.T

    length = d.get("localization_length_m")
    localization = (
        taper(layout, geometry, field.centroids, float(length), train)
        if length
        else None
    )

    def clip(models):
        np.clip(models, lo, hi, out=models)
        history["params"].append(models.copy())

    prior_data_full = forward(prior)
    keys = np.array([e[0] for e in layout.entries])[train]
    information = {
        key: gates.information(
            prior_data_full[:, keys == key], sigma[train][keys == key]
        )
        for key in dict.fromkeys(keys)
    }
    information["all"] = gates.information(prior_data_full, sigma[train])
    # dageo evaluates the prior data once (supplied here) and the forward after every step but the
    # last; the posterior prediction is one explicit wave below, giving (n_steps + 1) x ne runs.
    with contextlib.redirect_stdout(sys.stderr):
        posterior = dageo.esmda(
            model_prior=prior,
            forward=forward,
            data_obs=d_obs[train] if white is None else white @ d_obs[train],
            sigma=sigma[train],
            alphas=alphas,
            data_prior=prior_data_full,
            localization_matrix=localization,
            callback_post=clip,
            return_post_data=False,
            return_steps=False,
            random=spec.seeds().generator("assimilation"),
        )
    posterior_data = forward_all(posterior)
    history["data"].append(posterior_data)
    steps = []
    params_by_step = [prior] + history["params"]
    x_true = np.array(truth["x_true"])
    held = ~train
    # plume region of the maps: the elements where a tenth of the prior members predict an
    # anomaly beyond 1 sigma; chosen without the data, so their noise does not pick the elements
    # it is scored on
    prior_spread = np.percentile(np.abs(history["data"][0]), 90, axis=0)
    plume = layout.is_map & (prior_spread > sigma)
    for k, data in enumerate(history["data"]):
        params = params_by_step[min(k, len(params_by_step) - 1)]
        step = {
            "step": k,
            "chi2_train": gates.chi2(data[:, train], d_obs[train], sigma[train]),
            "held_out_rmse": gates.held_out_rmse(
                data[:, held], d_obs[held], sigma[held]
            )
            if held.any()
            else None,
            "coverage80_held_out": gates.coverage(
                data[:, held], d_obs[held], sigma[held]
            )
            if held.any()
            else None,
            "spread_ratio": gates.spread_ratio(params, prior),
            # in the parameter space of the smoother (scores, or log10 permeability)
            "rmse_log10_vs_truth": float(
                np.sqrt(np.mean((params.mean(axis=0) - x_true) ** 2))
            )
            if params.shape[1] == x_true.size
            else None,
        }
        if layout.is_map.any():
            maps = train & layout.is_map
            if maps.any():  # none when every vintage is held out
                step["chi2_train_maps"] = gates.chi2(
                    data[:, maps], d_obs[maps], sigma[maps]
                )
            for name, mask in (("train", train & plume), ("held_out", held & plume)):
                if not mask.any():
                    continue
                if name == "train":
                    step["chi2_train_plume"] = gates.chi2(
                        data[:, mask], d_obs[mask], sigma[mask]
                    )
                else:
                    step["held_out_rmse_plume"] = gates.held_out_rmse(
                        data[:, mask], d_obs[mask], sigma[mask]
                    )
                    step["coverage80_held_out_plume"] = gates.coverage(
                        data[:, mask], d_obs[mask], sigma[mask]
                    )
        steps.append(step)
        np.save(store.root / f"params_step{k}.npy", params)
        np.save(store.root / f"data_step{k}.npy", data)
        store.append_event({"stage": "esmda-step", **steps[-1]})
    summary = {
        "ne": ne,
        "n_steps": n_steps,
        "nd_train": int(train.sum()),
        "nd_held_out": int(held.sum()),
        "nd_maps": int(layout.is_map.sum()),
        "nd_plume_train": int((train & plume).sum()),
        "nd_plume_held_out": int((held & plume).sum()),
        "map_errors": "correlated (whitened in the update)"
        if white is not None
        else "independent",
        "prior_information": information,
        "localization_length_m": length,
        "truth_overrides": truth.get("truth_overrides", {}),
        "gates_version": gates.GATES_VERSION,
        "steps": steps,
        "final_chi2_in_band": gates.chi2_band(steps[-1]["chi2_train"]),
    }
    atomic_write_json(store.root / "esmda_summary.json", summary)
    store.write_manifest(
        {
            "identities": identities,
            "provenance": prov,
            "seeds": spec.seeds().to_dict(),
            "stage": "esmda",
            "summary": summary,
        }
    )
    return summary
