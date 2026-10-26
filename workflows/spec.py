"""Study specifications, identities and the seed ledger (design section 6.2).

A ``StudySpec`` is a plain JSON document validated against ``STUDY_SCHEMA``. Three identities are
derived from it (design section 3, P3): ``workflow_run_hash`` over the whole document,
``truth_generation_hash`` over the truth-relevant subset plus provenance (immutable inputs, engine
fingerprint, source fingerprint, code revision, dependency lock), and the scorer's
``SCORE_VERSION``. ``SeedLedger``
derives named, independent random streams from one root seed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

SPEC_VERSION = 1
SCORE_VERSION = "0.2.0"
WORKFLOWS = ("ensemble", "hm-esmda", "hm-adjoint", "optimize")
PLATFORMS = ("cpu", "gpu")
SEED_STREAMS = (
    "design",
    "geology",
    "observation_noise",
    "assimilation",
    "optimizer",
    "surrogate",
    "agent",
)
RNG_IMPLEMENTATION = (
    "numpy.random.Generator(PCG64) via SeedSequence(root, spawn_key=(stream, index))"
)
TRUTH_PROVENANCE_KEYS = (
    "input_hashes",
    "engine_fingerprint",
    "source_fingerprint",
    "code_revision",
    "dependency_lock",
)


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text: sorted keys, no whitespace. Int and float literals differ (1 vs 1.0)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SeedLedger:
    """Hierarchical, idempotent seed derivation.

    ``generator(stream, index)`` always returns the same stream for the same root, stream name
    and integer index, so common-random-number comparisons can share exactly the intended
    substreams.
    """

    def __init__(self, root: int):
        if isinstance(root, bool) or not isinstance(root, int) or root < 0:
            raise ValueError("seed root must be a non-negative integer")
        self.root = root

    def seed_sequence(self, stream: str, index: int = 0) -> np.random.SeedSequence:
        if stream not in SEED_STREAMS:
            raise KeyError(f"unknown seed stream {stream!r}; known: {SEED_STREAMS}")
        if isinstance(index, bool) or index != int(index) or index < 0:
            raise ValueError(
                f"seed index must be a non-negative integer, got {index!r}"
            )
        return np.random.SeedSequence(
            self.root, spawn_key=(SEED_STREAMS.index(stream), int(index))
        )

    def generator(self, stream: str, index: int = 0) -> np.random.Generator:
        return np.random.default_rng(self.seed_sequence(stream, index))

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "streams": list(SEED_STREAMS),
            "rng": RNG_IMPLEMENTATION,
        }


@dataclass
class ModelRef:
    """Where the model lives and which adapter drives it."""

    model_dir: str
    adapter: str
    module: str = "model"
    cls: str = "Model"
    kwargs: dict = field(default_factory=dict)


@dataclass
class ParameterSpec:
    """One parameter family; ``args`` are interpreted by ``workflows.members``."""

    name: str
    family: str
    args: dict = field(default_factory=dict)


@dataclass
class ObservationSpec:
    """Observation contract: which well quantities, at which report times, with which noise.

    ``sigma_abs`` is one absolute noise for every well quantity, or a mapping from a quantity or a
    well series to its noise, a series' own value before its quantity's
    (``{"bhp": 0.25, "INJ:bhp": 1.0, "sg": 0.05}``). ``maps`` names the map
    quantities an adapter returns as one vector per map time (a reduced attribute map of a
    vintage), each with its own absolute noise and the practical range of its lateral correlation
    within a vintage (Gaussian, 0.05 at that distance, on all but the independent share
    ``esmda.MAP_NUGGET``), which a twin truth draws and the update assumes:
    ``{"SEIS:dip_rel": {"sigma_abs": 0.005, "noise_range_m": 2600}}``. ``map_times`` are the
    report times that are vintages (a subset of ``report_times``; None: every report time), so
    well series can be dense while the maps are taken at the surveys. Ensemble analysis skips
    the maps; history matching assimilates them.
    """

    wells: list
    quantities: list
    report_times: list
    held_out_fraction: float = 0.2
    sigma_abs: float | dict | None = None
    sigma_rel: float | None = None
    sigma_floor: float = 1e-12
    maps: dict = field(default_factory=dict)
    map_times: list | None = None

    def vintages(self) -> list:
        """Indices into ``report_times`` of the map times (every report time without
        ``map_times``); ValueError unless they are increasing report times."""
        if self.map_times is None:
            return list(range(len(self.report_times)))
        index = [_time_index(self.report_times, t) for t in self.map_times]
        if any(b <= a for a, b in zip(index, index[1:], strict=False)):
            raise ValueError(f"map_times {self.map_times} are not increasing")
        return index

    def to_dict(self) -> dict:
        """The contract as a document; ``map_times`` only when set, so that the identities of
        specs written before it existed do not change."""
        out = asdict(self)
        if out["map_times"] is None:
            del out["map_times"]
        return out


def _time_index(times: list, t: float) -> int:
    """Index of the report time nearest to ``t``, which must equal it to 1e-9 relative;
    ValueError if none does."""
    if times:
        k = min(range(len(times)), key=lambda i: abs(float(times[i]) - float(t)))
        r = float(times[k])
        if abs(r - float(t)) <= 1e-9 * max(1.0, abs(r)):
            return k
    raise ValueError(f"map time {t} is not a report time")


@dataclass
class ComputeSpec:
    """How the members of a study are run.

    ``max_workers`` members run at a time, ``gpu_workers`` of them on the GPU and the others on CPU
    cores, each with ``threads_per_member`` threads. Without ``max_workers`` the count follows from
    the usable cores and, given ``memory_per_member_gb`` (expected memory of one member), from the
    available memory. A member that fails or runs past ``walltime_s`` (it is killed) is tried again
    up to ``retries`` times. ``platform`` is not read; the platform is chosen by ``gpu_workers``.
    """

    platform: str = "cpu"
    walltime_s: float = 1800.0
    max_workers: int | None = None
    threads_per_member: int = 1
    retries: int = 2
    memory_per_member_gb: float | None = None
    gpu_workers: int = 0  # of max_workers, how many run on the GPU at a time


@dataclass
class RunResult:
    """Result of one simulation attempt as recorded by the executor (populated in a later step).

    ``status`` is ``"ok"`` or a failure class; ``attempt`` distinguishes retries, and a retry with a
    different thread count is a distinct, non-equivalent attempt (``equivalent=False``).
    """

    member: str
    attempt: int
    status: str
    spec_hash: str
    input_hash: str
    binary_fingerprint: str
    wall_s: float | None = None
    cpu_s: float | None = None
    peak_rss_mb: float | None = None
    threads: int | None = None
    equivalent: bool = True
    engine_stats: dict = field(default_factory=dict)
    output_hashes: dict = field(default_factory=dict)
    realization_hash: str | None = (
        None  # sha256 of the canonical realization (spec-level inputs)
    )
    platform: str | None = None  # "gpu" or "cpu": where the attempt ran


@dataclass
class StudySpec:
    """The study document.

    ``design`` holds working settings (working ensemble size, optimizer and assimilation settings);
    ``reference`` holds truth-relevant settings (reference design and size).
    """

    name: str
    workflow: str
    model: ModelRef
    parameters: list
    seed_root: int
    observations: ObservationSpec | None = None
    design: dict = field(default_factory=dict)
    reference: dict = field(default_factory=dict)
    compute: ComputeSpec = field(default_factory=ComputeSpec)
    spec_version: int = SPEC_VERSION

    def to_dict(self) -> dict:
        out = asdict(self)
        if self.observations is not None:
            out["observations"] = self.observations.to_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict, rules: bool = True) -> StudySpec:
        validate(data, rules)
        obs = data.get("observations")
        compute = dict(data.get("compute", {}))
        if compute.get("max_workers") is not None:
            compute["max_workers"] = int(compute["max_workers"])
        # a case file names the model directory through an environment variable
        model = {
            **data["model"],
            "model_dir": os.path.expandvars(data["model"]["model_dir"]),
        }
        return cls(
            name=data["name"],
            workflow=data["workflow"],
            model=ModelRef(**model),
            parameters=[ParameterSpec(**p) for p in data["parameters"]],
            seed_root=int(data["seed_root"]),
            observations=ObservationSpec(**obs) if obs else None,
            design=dict(data.get("design", {})),
            reference=dict(data.get("reference", {})),
            compute=ComputeSpec(**compute),
            spec_version=int(data.get("spec_version", SPEC_VERSION)),
        )

    @classmethod
    def load(cls, path: str | Path, rules: bool = True) -> StudySpec:
        try:
            with open(path, encoding="utf-8") as handle:
                data = json.load(handle)
        except OSError as exc:
            raise SpecError([f"$: cannot read {path} ({exc.strerror})"]) from exc
        except json.JSONDecodeError as exc:
            raise SpecError([f"$: {path} is not valid JSON ({exc})"]) from exc
        return cls.from_dict(data, rules)

    def dump(self, path: str | Path) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(self.to_dict(), handle, indent=1, sort_keys=True)

    def seeds(self) -> SeedLedger:
        return SeedLedger(self.seed_root)

    def workflow_run_hash(self) -> str:
        return sha256_text(canonical_json(self.to_dict()))

    def truth_generation_hash(self, provenance: dict) -> str:
        """Identity of the truth: truth-relevant spec subset plus provenance.

        ``provenance`` must carry ``input_hashes`` (immutable inputs), ``engine_fingerprint``,
        ``source_fingerprint``, ``code_revision`` and ``dependency_lock``; missing keys or an empty
        engine or source fingerprint raise, so a truth is never identified without them (a copied
        checkout without git may have no ``code_revision``).
        """
        missing = [k for k in TRUTH_PROVENANCE_KEYS if k not in provenance]
        if missing:
            raise KeyError(f"truth provenance is missing {missing}")
        empty = [
            k for k in ("engine_fingerprint", "source_fingerprint") if not provenance[k]
        ]
        if empty:
            raise ValueError(f"truth provenance has no value for {empty}")
        subset = {
            "spec_version": self.spec_version,
            "model": asdict(self.model),
            "parameters": [asdict(p) for p in self.parameters],
            "observations": self.observations.to_dict() if self.observations else None,
            "reference": self.reference,
            "seed_root": self.seed_root,
            "provenance": {k: provenance[k] for k in TRUTH_PROVENANCE_KEYS},
        }
        return sha256_text(canonical_json(subset))

    def identities(self, provenance: dict) -> dict:
        """The three identities of design section 3 (P3)."""
        return {
            "workflow_run_hash": self.workflow_run_hash(),
            "truth_generation_hash": self.truth_generation_hash(provenance),
            "score_version": SCORE_VERSION,
        }


STUDY_SCHEMA: dict = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "type": "object",
    "required": ["name", "workflow", "model", "parameters", "seed_root"],
    "additionalProperties": False,
    "properties": {
        "spec_version": {"type": "integer", "minimum": 1},
        "name": {"type": "string", "minLength": 1},
        "workflow": {"type": "string", "enum": list(WORKFLOWS)},
        "model": {
            "type": "object",
            "required": ["model_dir", "adapter"],
            "additionalProperties": False,
            "properties": {
                "model_dir": {"type": "string", "minLength": 1},
                "adapter": {"type": "string", "minLength": 1},
                "module": {"type": "string"},
                "cls": {"type": "string"},
                "kwargs": {"type": "object"},
            },
        },
        "parameters": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["name", "family"],
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "family": {"type": "string", "minLength": 1},
                    "args": {"type": "object"},
                },
            },
        },
        "observations": {
            "type": ["object", "null"],
            "required": ["wells", "quantities", "report_times"],
            "additionalProperties": False,
            "properties": {
                "wells": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "quantities": {
                    "type": "array",
                    "items": {"type": "string"},
                    "minItems": 1,
                },
                "report_times": {
                    "type": "array",
                    "items": {"type": "number"},
                    "minItems": 1,
                },
                "held_out_fraction": {
                    "type": "number",
                    "minimum": 0,
                    "exclusiveMaximum": 1,
                },
                "sigma_abs": {
                    "type": ["number", "null", "object"],
                    "minimum": 0,
                    "additionalProperties": {"type": "number", "minimum": 0},
                },
                "sigma_rel": {"type": ["number", "null"], "minimum": 0},
                "sigma_floor": {"type": "number", "minimum": 0},
                "maps": {
                    "type": "object",
                    "additionalProperties": {
                        "type": "object",
                        "required": ["sigma_abs"],
                        "additionalProperties": False,
                        "properties": {
                            "sigma_abs": {"type": "number", "exclusiveMinimum": 0},
                            "noise_range_m": {"type": ["number", "null"], "minimum": 0},
                        },
                    },
                },
                "map_times": {
                    "type": ["array", "null"],
                    "items": {"type": "number"},
                    "minItems": 1,
                },
            },
        },
        "design": {"type": "object"},
        "reference": {"type": "object"},
        "compute": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "platform": {"type": "string", "enum": list(PLATFORMS)},
                "walltime_s": {"type": "number", "exclusiveMinimum": 0},
                "max_workers": {"type": ["integer", "null"], "minimum": 1},
                "gpu_workers": {"type": "integer", "minimum": 0},
                "threads_per_member": {"type": "integer", "minimum": 1},
                "retries": {"type": "integer", "minimum": 0},
                "memory_per_member_gb": {
                    "type": ["number", "null"],
                    "exclusiveMinimum": 0,
                },
            },
        },
        "seed_root": {"type": "integer", "minimum": 0},
    },
}


# keys of an ensemble design per method: (required, optional); ``method`` defaults to lhs
ENSEMBLE_DESIGN_KEYS = {
    "lhs": ({"n"}, set()),
    "sobol_sequence": ({"n"}, set()),
    "morris": ({"n_trajectories"}, set()),
    "saltelli": ({"n_base"}, {"second_order"}),
}


# keys of an optimize design per driver: (required, optional); ``driver`` defaults to exhaustive
OPTIMIZE_DESIGN_KEYS = {
    "exhaustive": (
        {"well"},
        {"objective", "min_spacing_m", "max_candidates", "n_candidates", "producers"},
    ),
    "grid": (
        {"decisions", "objective"},
        {"n_scenarios", "constraints", "feasible_share", "baseline"},
    ),
}


class SpecError(ValueError):
    """An invalid study document; ``problems`` lists every problem as ``"<path>: <message>"``."""

    def __init__(self, problems: list):
        self.problems = list(problems)
        super().__init__("invalid study spec: " + "; ".join(self.problems))


def _design_problems(design: dict) -> list:
    problems = _keys_problems(design, ENSEMBLE_DESIGN_KEYS, "method", "lhs")
    if problems and problems[0].startswith("$.design.method"):
        return problems
    method = design.get("method", "lhs")
    required, _ = ENSEMBLE_DESIGN_KEYS[method]
    for key in sorted(required & set(design)):
        size = design[key]
        whole = isinstance(size, int | float) and not isinstance(size, bool)
        if not whole or size != int(size) or size < 1:
            problems.append(f"$.design.{key}: {size!r} is not a positive integer")
        elif key == "n_trajectories" and size < 2:
            problems.append("$.design.n_trajectories: Morris needs at least 2 (sigma)")
        elif method in ("sobol_sequence", "saltelli") and int(size) & (int(size) - 1):
            problems.append(f"$.design.{key}: {size!r} is not a power of two")
    return problems


def _keys_problems(design: dict, table: dict, kind: str, default: str) -> list:
    """Unknown, missing or misplaced keys of a design whose ``kind`` (method, driver) selects
    the keys of ``table``."""
    choice = design.get(kind, default)
    if not isinstance(choice, str) or choice not in table:
        return [f"$.design.{kind}: {choice!r} is not one of {sorted(table)}"]
    required, optional = table[choice]
    allowed = ", ".join(sorted({kind} | required | optional))
    problems = [
        f"$.design: {choice} needs {key!r}" for key in sorted(required - set(design))
    ]
    for key in sorted(set(design) - required - optional - {kind}):
        where = (
            "it belongs at the top level of study.json"
            if key in STUDY_SCHEMA["properties"]
            else f"{choice} takes {allowed}"
        )
        problems.append(f"$.design: unknown key {key!r} ({where})")
    return problems


def _grid_problems(design: dict, n_parameters: int) -> list:
    """Values of a grid design that the schema cannot check."""
    problems = []
    decisions = design.get("decisions", {"": [0]})
    if not isinstance(decisions, dict) or not decisions:
        problems.append(
            "$.design.decisions: a non-empty {realization key: [values]} object"
        )
    elif "decisions" in design:
        for key, values in decisions.items():
            if not isinstance(values, list) or not values:
                problems.append(f"$.design.decisions.{key}: a non-empty list of values")
            elif len({canonical_json(v) for v in values}) < len(values):
                problems.append(f"$.design.decisions.{key}: repeated values")
    objective = design.get("objective", {"name": ""})
    if not isinstance(objective, dict) or not isinstance(objective.get("name"), str):
        problems.append('$.design.objective: {"name": <objective>, ...its parameters}')
    n = design.get("n_scenarios", 1)
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        problems.append(f"$.design.n_scenarios: {n!r} is not a positive integer")
    elif n > 1 and not n_parameters:
        problems.append("$.design.n_scenarios: scenarios need uncertain parameters")
    constraints = design.get("constraints", [])
    for i, c in enumerate(constraints if isinstance(constraints, list) else [None]):
        bounds = isinstance(c, dict) and set(c) - {"quantity"} <= {"max", "min"}
        if not (
            bounds
            and isinstance(c.get("quantity"), str)
            and set(c) & {"max", "min"}
            and all(
                isinstance(c[k], int | float) and not isinstance(c[k], bool)
                for k in set(c) & {"max", "min"}
            )
        ):
            problems.append(
                f'$.design.constraints[{i}]: {{"quantity": "<well>:<quantity>", '
                '"max" and/or "min": <number>}'
            )
    share = design.get("feasible_share", 1.0)
    if (
        isinstance(share, bool)
        or not isinstance(share, int | float)
        or not 0 < share <= 1
    ):
        problems.append(f"$.design.feasible_share: {share!r} is not in (0, 1]")
    if not isinstance(design.get("baseline", {}), dict):
        problems.append("$.design.baseline: a {realization key: value} object")
    return problems


def _short_message(message: str) -> str:
    """A schema message cut to its head and tail: the reason follows the offending value."""
    return message if len(message) <= 200 else f"{message[:80]} ... {message[-110:]}"


HM_ESMDA_DESIGN_KEYS = {
    "ne",
    "n_steps",
    "alphas",
    "localization_length_m",
    "bounds_sigma",
}


def _esmda_design_problems(design: dict) -> list:
    """Keys of an hm-esmda design: the known ones only, ``ne`` and ``n_steps`` positive integers,
    ``alphas`` one positive inflation factor per step with inverses summing to 1 (or the integer
    ``n_steps``, the default), a localization length of at least 0 and a positive
    ``bounds_sigma``, all finite."""

    def real(value) -> bool:  # a finite number, not a bool
        if isinstance(value, bool):
            return False
        return isinstance(value, int) or (
            isinstance(value, float) and math.isfinite(value)
        )

    problems = []
    if unknown := sorted(set(design) - HM_ESMDA_DESIGN_KEYS):
        problems.append(
            f"$.design: unknown keys {unknown} for hm-esmda "
            f"(known: {sorted(HM_ESMDA_DESIGN_KEYS)})"
        )
    for key in ("ne", "n_steps"):
        value = design.get(key)
        if key not in design:
            problems.append(f"$.design.{key}: required (a positive integer)")
        elif not (real(value) and value == int(value) and value >= 1):
            problems.append(f"$.design.{key}: {value!r} is not a positive integer")
    alphas, n_steps = design.get("alphas"), design.get("n_steps")
    if isinstance(alphas, list):
        if not (all(real(a) and a > 0 for a in alphas) and len(alphas) == n_steps):
            problems.append(
                "$.design.alphas: one positive inflation factor per step of n_steps"
            )
        elif abs(sum(1.0 / a for a in alphas) - 1.0) > 0.01:
            problems.append("$.design.alphas: the inverses must sum to 1")
    elif alphas is not None and not (
        isinstance(alphas, int) and not isinstance(alphas, bool) and alphas == n_steps
    ):
        problems.append(
            f"$.design.alphas: {alphas!r} is neither a list of factors nor the integer n_steps"
        )
    length = design.get("localization_length_m")
    if length is not None and not (real(length) and length >= 0):
        problems.append(
            f"$.design.localization_length_m: {length!r} is not a length >= 0"
        )
    bound = design.get("bounds_sigma")
    if "bounds_sigma" in design and not (real(bound) and bound > 0):
        problems.append(f"$.design.bounds_sigma: {bound!r} is not a positive number")
    return problems


def _observation_problems(obs: dict, times: list) -> list:
    """Rules of the observation contract the schema cannot express: map times among the report
    times, increasing; a noise for every well series and no other keys when ``sigma_abs`` is a
    mapping."""
    problems = []
    map_times = obs.get("map_times")
    if isinstance(map_times, list) and all(
        isinstance(t, int | float) for t in map_times
    ):
        index = []
        for t in map_times:
            try:
                index.append(_time_index(times, t))
            except ValueError:
                problems.append(
                    f"$.observations.map_times: {t} is not one of the report times"
                )
        steps = zip(index, index[1:], strict=False)
        if len(index) == len(map_times) and any(b <= a for a, b in steps):
            problems.append("$.observations.map_times: must be strictly increasing")
    sigma = obs.get("sigma_abs")
    quantities, wells = obs.get("quantities"), obs.get("wells")
    if (
        isinstance(sigma, dict)
        and isinstance(quantities, list)
        and isinstance(wells, list)
        and all(isinstance(name, str) for name in quantities + wells)
    ):
        series = {f"{w}:{q}" for w in wells for q in quantities}
        missing = sorted(
            name
            for name in series
            if name not in sigma and name.split(":", 1)[1] not in sigma
        )
        extra = sorted(set(sigma) - set(quantities) - series)
        if missing:
            problems.append(
                f"$.observations.sigma_abs: no noise for the series {missing}"
            )
        if extra:
            problems.append(
                f"$.observations.sigma_abs: {extra} are neither observed quantities nor series"
            )
    return problems


def validate(data: dict, rules: bool = True) -> None:
    """Validate a study document against ``STUDY_SCHEMA`` and, with ``rules``, the rules the
    schema cannot express (report times, map times and the noise mapping, design keys and sizes of
    ensembles, optimizations and hm-esmda); a study that already ran is read with the schema only.

    Raises ``SpecError`` with the problems found (the schema itself is never printed).
    """
    import jsonschema

    errors = jsonschema.Draft202012Validator(STUDY_SCHEMA).iter_errors(data)
    errors = sorted(errors, key=lambda e: e.json_path)
    problems = [f"{e.json_path}: {_short_message(e.message)}" for e in errors]
    if rules and isinstance(data, dict):
        obs = data.get("observations")
        times = obs.get("report_times") if isinstance(obs, dict) else None
        if isinstance(times, list) and all(isinstance(t, int | float) for t in times):
            if any(b <= a for a, b in zip([0.0, *times], times, strict=False)):
                problems.append(
                    "$.observations.report_times: must be positive and strictly increasing (days)"
                )
            problems += _observation_problems(obs, times)
        design = data.get("design", {})
        parameters = data.get("parameters")
        n_parameters = len(parameters) if isinstance(parameters, list) else 0
        if data.get("workflow") != "optimize" and parameters == []:
            problems.append(
                "$.parameters: at least one parameter (only optimize may have none)"
            )
        if data.get("workflow") == "optimize" and not data.get("observations"):
            problems.append(
                "$.observations: the objective is computed from observations"
            )
        if data.get("workflow") == "ensemble" and isinstance(design, dict):
            problems += _design_problems(design)
        if data.get("workflow") == "hm-esmda" and isinstance(design, dict):
            problems += _esmda_design_problems(design)
        if data.get("workflow") == "optimize" and isinstance(design, dict):
            problems += _keys_problems(
                design, OPTIMIZE_DESIGN_KEYS, "driver", "exhaustive"
            )
            if design.get("driver") == "grid":
                problems += _grid_problems(design, n_parameters)
    if problems:
        raise SpecError(problems)
