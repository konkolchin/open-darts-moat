"""Parameter families and the unit-hypercube mapping to adapter realizations (design section 6.2).

Every family maps a slice of a point ``u`` in ``[0, 1]^D`` to physical values through its inverse
CDF, so that Latin-hypercube, Sobol, Morris and Saltelli designs all live in the same unit cube.
``Parameterization.to_realization(u)`` returns the dict an adapter's ``apply``/``build`` consume.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np
from scipy import stats

from workflows.spec import ParameterSpec, SpecError

DENSE_FIELD_LIMIT = 4000  # cells; larger fields need gstools (not yet wired)


@dataclass
class Family:
    """Base class: ``dim`` unit coordinates -> a contribution to the realization dict."""

    name: str
    target: str

    @property
    def dim(self) -> int:
        return 1

    def from_unit(self, u: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def contribute(self, realization: dict, values: np.ndarray) -> None:
        realization[self.target] = float(values[0]) if values.size == 1 else values

    def labels(self) -> list:
        return (
            [self.name]
            if self.dim == 1
            else [f"{self.name}[{i}]" for i in range(self.dim)]
        )


@dataclass
class ScalarParam(Family):
    low: float = 0.0
    high: float = 1.0

    def __post_init__(self):
        if self.high <= self.low:
            raise ValueError(
                "ScalarParam needs low < high (a constant is not a parameter)"
            )

    def from_unit(self, u):
        return self.low + (self.high - self.low) * np.asarray(u, dtype=float)


@dataclass
class IndexParam(Family):
    """Equally likely integer from ``low`` to ``high``, for example a supplied realization.

    A Latin hypercube with ``n = high - low + 1`` draws every index once.
    """

    low: int
    high: int

    def __post_init__(self):
        if self.high <= self.low:
            raise ValueError(
                "IndexParam needs low < high (a constant is not a parameter)"
            )

    def from_unit(self, u):
        steps = np.floor(np.asarray(u, dtype=float) * (self.high - self.low + 1))
        return np.minimum(self.low + steps, self.high)


@dataclass
class LogScalarParam(Family):
    """Log-uniform between ``low`` and ``high`` (both positive)."""

    low: float = 0.1
    high: float = 10.0

    def __post_init__(self):
        if self.low <= 0 or self.high <= self.low:
            raise ValueError("LogScalarParam needs 0 < low < high")

    def from_unit(self, u):
        return np.exp(
            math.log(self.low)
            + (math.log(self.high) - math.log(self.low)) * np.asarray(u, dtype=float)
        )


@dataclass
class MultiplierField(Family):
    """Independent log-normal multipliers on ``n`` connections or regions (``sigma_log10``)."""

    n: int = 1
    sigma_log10: float = 0.3
    groups: list | None = None  # optional mapping connection -> group index (len n)

    @property
    def dim(self) -> int:
        return (max(self.groups) + 1) if self.groups is not None else self.n

    def from_unit(self, u):
        z = stats.norm.ppf(np.clip(np.asarray(u, dtype=float), 1e-12, 1 - 1e-12))
        group_values = 10.0 ** (self.sigma_log10 * z)
        if self.groups is not None:
            return group_values[np.asarray(self.groups, dtype=int)]
        return group_values


@dataclass
class LogPermField(Family):
    """Correlated log10-permeability on cell centroids, truncated Karhunen-Loeve expansion.

    Exponential covariance with correlation length ``range_m`` on Euclidean centroid distances;
    ``n_components`` leading modes are kept. Realization target is a per-cell permeability array
    (rebuild scope in the adapter). Positions are set with ``set_centroids`` before sampling.
    """

    mean_log10: float = math.log10(500.0)
    sigma_log10: float = 0.3
    range_m: float = 1000.0
    n_components: int = 10
    centroids: np.ndarray | None = field(default=None, repr=False)
    _basis: np.ndarray | None = field(default=None, repr=False)
    _scales: np.ndarray | None = field(default=None, repr=False)
    _basis_full: np.ndarray | None = field(default=None, repr=False)
    _scales_full: np.ndarray | None = field(default=None, repr=False)

    @property
    def dim(self) -> int:
        return self.n_components

    def set_centroids(self, centroids) -> None:
        xy = np.asarray(centroids, dtype=float)
        if xy.shape[0] > DENSE_FIELD_LIMIT:
            raise ValueError(
                f"{xy.shape[0]} cells exceed the dense KL limit {DENSE_FIELD_LIMIT}; gstools needed"
            )
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2))
        cov = (self.sigma_log10**2) * np.exp(-d / self.range_m)
        w, v = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        self.centroids = xy
        self._scales_full = np.sqrt(np.clip(w[order], 0.0, None))
        self._basis_full = v[:, order]
        self._scales = self._scales_full[: self.n_components]
        self._basis = self._basis_full[:, : self.n_components]

    @property
    def energy_fraction(self) -> float:
        if self._scales is None:
            raise RuntimeError("call set_centroids first")
        total = self.sigma_log10**2 * self.centroids.shape[0]
        return float((self._scales**2).sum() / total)

    def from_unit(self, u):
        if self._basis is None:
            raise RuntimeError("LogPermField needs adapter geometry (cell centroids)")
        z = stats.norm.ppf(np.clip(np.asarray(u, dtype=float), 1e-12, 1 - 1e-12))
        log10k = self.mean_log10 + self._basis @ (self._scales * z)
        return 10.0**log10k

    def sample_log10(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` full-rank prior draws of the per-cell log10 permeability (all modes)."""
        if self._basis_full is None:
            raise RuntimeError("call set_centroids first")
        z = rng.standard_normal((n, self._scales_full.size))
        return self.mean_log10 + (z * self._scales_full) @ self._basis_full.T

    def contribute(self, realization, values):
        realization[self.target] = np.asarray(values, dtype=float)


GEOSTAT_MODELS = ("exponential", "gaussian", "spherical")
# len_scale of the GSTools model per practical range (correlation 0.05): exp(-3) for the
# exponential model, exp(-pi/4 * 1.95^2) for the Gaussian, the sill itself for the spherical
PRACTICAL_RANGE = {"exponential": 1.0 / 3.0, "gaussian": 1.0 / 1.95, "spherical": 1.0}


@dataclass
class GeostatField(Family):
    """Correlated Gaussian field on the cell centroids of the adapter's geometry (GSTools).

    One coordinate of the unit cube selects the seed. ``range_m`` are practical ranges (correlation
    0.05) along the horizontal major axis, the horizontal minor axis and the vertical;
    ``azimuth_deg`` turns the major axis from the x axis. A cell's value is ``mean + trend +
    std * score``; with ``transform`` ``"log10"`` the property is 10 to that power. ``trend`` names
    a per-cell mean in the geometry (``geometry["trends"]``), ``bounds`` clip the property, and
    ``derive`` adds realization keys that follow the property's deviation from its mean (and
    trend): ``{"permx": {"base": "log10_permx", "slope": 6.5}}`` gives ``log10(permx) = base +
    slope * (property - mean - trend)``, with ``base`` a number or the name of a trend, so the
    data set's values are kept where the property is not perturbed. The realization carries the
    property per active cell in the adapter's cell order; ``sample_scores`` and ``physical``
    serve the ensemble smoother.
    """

    mean: float = 0.0
    std: float = 1.0
    range_m: list = field(default_factory=lambda: [1000.0, 1000.0, 10.0])
    azimuth_deg: float = 0.0
    model: str = "exponential"
    transform: str = "linear"
    bounds: list | None = None
    trend: str | None = None
    derive: dict = field(default_factory=dict)
    centroids: np.ndarray | None = field(default=None, repr=False)
    _trend: np.ndarray | None = field(default=None, repr=False)
    _bases: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        if self.model not in GEOSTAT_MODELS:
            raise ValueError(f"GeostatField model must be one of {GEOSTAT_MODELS}")
        if self.transform not in ("linear", "log10"):
            raise ValueError("GeostatField transform must be 'linear' or 'log10'")
        ranges = list(self.range_m)
        if len(ranges) != 3 or any(r <= 0 for r in ranges):
            raise ValueError("GeostatField range_m needs three positive ranges [m]")
        if self.std <= 0:
            raise ValueError("GeostatField std must be positive")
        if self.bounds is not None and (
            len(self.bounds) != 2 or self.bounds[0] >= self.bounds[1]
        ):
            raise ValueError("GeostatField bounds must be [low, high] with low < high")
        for key, rule in self.derive.items():
            ok = (
                isinstance(rule, dict)
                and set(rule) == {"base", "slope"}
                and isinstance(rule["base"], str | int | float)
                and isinstance(rule["slope"], int | float)
            )
            if not ok or key == self.target:
                raise ValueError(
                    f'GeostatField derive.{key} needs {{"base": <number or trend>, '
                    '"slope": <number>}} for another key'
                )

    def set_geometry(self, geometry: dict) -> None:
        self.centroids = np.asarray(geometry["centroids"], dtype=float)
        trends = geometry.get("trends", {})

        def trend_of(name: str, what: str) -> np.ndarray:
            if name not in trends:
                raise ValueError(
                    f"GeostatField {what} {name!r} is not in the adapter geometry "
                    f"(available: {sorted(trends)})"
                )
            values = np.asarray(trends[name], dtype=float)
            if values.shape != (self.centroids.shape[0],):
                raise ValueError(
                    f"GeostatField {what} {name!r} has not one value per cell"
                )
            return values

        self._trend = trend_of(self.trend, "trend") if self.trend is not None else None
        self._bases = {
            key: trend_of(rule["base"], f"derive.{key}.base")
            if isinstance(rule["base"], str)
            else float(rule["base"])
            for key, rule in self.derive.items()
        }

    def _covariance(self):
        import gstools as gs

        cls = {
            "exponential": gs.Exponential,
            "gaussian": gs.Gaussian,
            "spherical": gs.Spherical,
        }[self.model]
        scale = PRACTICAL_RANGE[self.model]
        return cls(
            dim=3,
            var=1.0,
            len_scale=[scale * float(r) for r in self.range_m],
            angles=[math.radians(self.azimuth_deg)],
        )

    def scores(self, seed: int) -> np.ndarray:
        """Standard-normal correlated field for ``seed`` on the centroids."""
        import gstools as gs

        if self.centroids is None:
            raise RuntimeError("GeostatField needs adapter geometry (cell centroids)")
        srf = gs.SRF(self._covariance(), mean=0.0, seed=int(seed))
        return np.asarray(srf(tuple(self.centroids.T)), dtype=float)

    def sample_scores(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` prior draws of the per-cell scores (seeds from ``rng``)."""
        seeds = rng.integers(0, 2**31 - 1, size=n)
        return np.array([self.scores(int(s)) for s in seeds])

    def physical(self, scores: np.ndarray) -> dict:
        """Realization keys of one score vector: the property and its derived keys."""
        centre = self.mean + (self._trend if self._trend is not None else 0.0)
        value = centre + self.std * np.asarray(scores, dtype=float)
        if self.transform == "log10":
            value, centre = 10.0**value, 10.0**centre
        if self.bounds is not None:
            value = np.clip(value, self.bounds[0], self.bounds[1])
        out = {self.target: value}
        for key, rule in self.derive.items():
            base = self._bases[key] if hasattr(self, "_bases") else float(rule["base"])
            out[key] = 10.0 ** (base + float(rule["slope"]) * (value - centre))
        return out

    def from_unit(self, u):
        seed = int(math.floor(float(np.asarray(u, dtype=float)[0]) * (2**31 - 2)))
        return self.scores(seed)

    def contribute(self, realization, values):
        realization.update(self.physical(values))


FAMILIES = {
    "ScalarParam": ScalarParam,
    "IndexParam": IndexParam,
    "LogScalarParam": LogScalarParam,
    "MultiplierField": MultiplierField,
    "LogPermField": LogPermField,
    "GeostatField": GeostatField,
}


@dataclass
class Parameterization:
    families: list

    @classmethod
    def from_specs(cls, specs: list, geometry: dict | None = None) -> Parameterization:
        """Families of the parameter specs; every bad spec is reported in one ``SpecError``."""
        families, problems = [], []
        for i, spec in enumerate(specs):
            spec = spec if isinstance(spec, ParameterSpec) else ParameterSpec(**spec)
            where = f"$.parameters[{i}] ({spec.name})"
            if spec.family not in FAMILIES:
                problems.append(
                    f"{where}: unknown family {spec.family!r}; known: {sorted(FAMILIES)}"
                )
                continue
            args = dict(spec.args)
            target = args.pop("target", DEFAULT_TARGETS.get(spec.family, spec.name))
            if not isinstance(target, str):
                problems.append(f"{where}: args.target {target!r} is not a key name")
                continue
            try:
                family = FAMILIES[spec.family](name=spec.name, target=target, **args)
            except TypeError:
                takes = [
                    f.name
                    for f in fields(FAMILIES[spec.family])
                    if f.name not in ("name", "target", "centroids")
                    and not f.name.startswith("_")
                ]
                unknown = sorted(set(args) - set(takes))
                problems.append(
                    f"{where}: {spec.family} takes args {', '.join(takes)}"
                    + (f", not {', '.join(unknown)}" if unknown else "")
                )
                continue
            except ValueError as exc:
                problems.append(f"{where}: {exc}")
                continue
            # without geometry a field has its dimension (cost estimates) but cannot be sampled
            if isinstance(family, LogPermField) and geometry is not None:
                family.set_centroids(geometry["centroids"])
            if isinstance(family, GeostatField) and geometry is not None:
                try:
                    family.set_geometry(geometry)
                except ValueError as exc:
                    problems.append(f"{where}: {exc}")
                    continue
            families.append(family)
        if problems:
            raise SpecError(problems)
        return cls(families)

    @property
    def dim(self) -> int:
        return sum(f.dim for f in self.families)

    def labels(self) -> list:
        return [label for f in self.families for label in f.labels()]

    def to_realization(self, u: np.ndarray) -> dict:
        u = np.asarray(u, dtype=float)
        if u.shape != (self.dim,):
            raise ValueError(
                f"expected a unit point of dimension {self.dim}, got shape {u.shape}"
            )
        realization, offset = {}, 0
        for family in self.families:
            values = np.atleast_1d(family.from_unit(u[offset : offset + family.dim]))
            family.contribute(realization, values)
            offset += family.dim
        return realization


# realization key of a family when ``args.target`` is not given
DEFAULT_TARGETS = {
    "ScalarParam": "value",
    "IndexParam": "realization",
    "LogScalarParam": "tran_multiplier",
    "MultiplierField": "tran_multiplier",
    "LogPermField": "permx",
    "GeostatField": "poro",
}


def jsonable(realization: dict) -> dict:
    """Realization with numpy arrays converted to lists (for tasks and result files)."""
    return {
        k: (v.tolist() if isinstance(v, np.ndarray) else v)
        for k, v in realization.items()
    }
