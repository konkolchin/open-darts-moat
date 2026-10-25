"""Optimization drivers (design section 6.4): exhaustive well placement and a grid over decisions.

``exhaustive``: candidates are feasible cells (not occupied by another well, at least
``min_spacing_m`` from every other well); every candidate and the baseline (current position) is
simulated through the isolated executor; failed simulations are infeasible outcomes. The exhaustive
best is the reference optimum of the design's evaluation cases; ``regret`` is reported against it.

``grid``: candidates are all combinations of the values in ``design.decisions`` (realization keys);
the adapter refuses candidates that break a rule of the model before they are simulated. Every
candidate and the baseline run on the same ``n_scenarios`` draws of the study's parameters (common
random numbers, a Latin hypercube); the objective (``workflows.objectives``) is computed per member
and averaged over the scenarios, which ranks the candidates (highest first; lowest first for an objective
with ``sense = "min"``, such as a cost, whose margins and gains are then reductions). A candidate is feasible when at least
``feasible_share`` of its scenarios ran and kept every constraint (bounds on observed quantities at
all report times). A member is named after its realization, so a study run again with other
decision values reuses every member it already simulated (the baseline among them).
"""

from __future__ import annotations

import inspect
import itertools

import numpy as np

from workflows import gates
from workflows.adapter import load_adapter
from workflows.ensemble import check_targets, lhs_design
from workflows.executor import (
    IsolatedExecutor,
    MemberTask,
    realization_hash,
    run_members,
)
from workflows.journal import (
    StudyStore,
    atomic_write_json,
    member_fingerprint,
    provenance,
)
from workflows.members import Parameterization, jsonable
from workflows.objectives import GENERIC
from workflows.spec import SpecError, StudySpec


def cumulative_production(
    observed: dict, wells: list, quantity: str, sign: float = -1.0
) -> float:
    """Cumulative volume from time zero; producer rates are negative here.

    The first rate is held from time zero to the first report time.
    """
    times = np.concatenate([[0.0], observed["time"]])
    total = 0.0
    for well in wells:
        rate = sign * np.asarray(observed["values"][f"{well}:{quantity}"], dtype=float)
        total += float(np.trapezoid(np.concatenate([rate[:1], rate]), times))
    return total


def feasible_candidates(geometry: dict, well: str, min_spacing_m: float) -> list:
    """Cells where ``well`` may be placed: unoccupied and at least ``min_spacing_m`` from other wells."""
    centroids = np.asarray(geometry["centroids"], dtype=float)
    others = {name: info for name, info in geometry["wells"].items() if name != well}
    occupied = {info["cell"] for info in others.values()}
    positions = np.array([info["xyz"][:2] for info in others.values()], dtype=float)
    candidates = []
    for cell, xyz in enumerate(centroids):
        if cell in occupied:
            continue
        if (
            positions.size
            and np.min(np.linalg.norm(positions - xyz[:2], axis=1)) < min_spacing_m
        ):
            continue
        candidates.append({"cell": int(cell), "xyz": [float(v) for v in xyz]})
    return candidates


def _executor(spec: StudySpec):
    return IsolatedExecutor(
        n_workers=spec.compute.max_workers,
        threads_per_member=spec.compute.threads_per_member,
        gpu_workers=spec.compute.gpu_workers,
        timeout_s=spec.compute.walltime_s,
        retries=spec.compute.retries,
        memory_per_member_gb=spec.compute.memory_per_member_gb,
    )


def run_exhaustive(
    spec: StudySpec, study_root, executor=None, resume: bool = True
) -> dict:
    d = spec.design
    well, objective = d["well"], d.get("objective", "cumulative_oil")
    quantity, producers = (
        "oil_rate",
        list(d.get("producers") or spec.observations.wells),
    )
    store = StudyStore(study_root)
    store.write_spec(spec)
    adapter = load_adapter(spec.model.adapter, spec.model.model_dir)
    snapshot = adapter.snapshot(store.root / "inputs")
    geometry = adapter.geometry(snapshot)
    store.write_geometry(geometry)
    prov = provenance(
        sources=(spec.model.adapter, spec.model.model_dir),
        patch_dir=store.root / "provenance" / "run",
    )
    prov["input_hashes"] = snapshot.files
    identities = (
        spec.identities(prov)
        if prov["engine_fingerprint"]
        else {"workflow_run_hash": spec.workflow_run_hash()}
    )
    candidates = feasible_candidates(geometry, well, float(d.get("min_spacing_m", 0.0)))
    if d.get("max_candidates") and len(candidates) > int(d["max_candidates"]):
        rng = spec.seeds().generator("optimizer")
        keep = np.sort(
            rng.choice(len(candidates), size=int(d["max_candidates"]), replace=False)
        )
        candidates = [candidates[i] for i in keep]
    members = [{"member": "baseline", "realization": {}}] + [
        {
            "member": f"c{c['cell']:05d}",
            "realization": {"well_xyz": {well: c["xyz"]}},
            **c,
        }
        for c in candidates
    ]
    tasks = [
        MemberTask(
            member=m["member"],
            study_root=str(store.root),
            adapter=spec.model.adapter,
            model_dir=spec.model.model_dir,
            snapshot={"root": snapshot.root, "files": snapshot.files},
            realization=m["realization"],
            report_times=list(spec.observations.report_times),
            observation=spec.observations.__dict__,
            spec_hash=identities["workflow_run_hash"],
            input_hash=snapshot.hash,
            binary_fingerprint=member_fingerprint(prov),
        )
        for m in members
    ]
    store.write_manifest(
        {
            "identities": identities,
            "provenance": prov,
            "seeds": spec.seeds().to_dict(),
            "n_candidates": len(candidates),
            "well": well,
        }
    )
    results = run_members(store, tasks, executor or _executor(spec), resume=resume)
    rows = []
    for m, r in zip(members, results, strict=False):
        value = (
            cumulative_production(r.payload["observation"], producers, quantity)
            if r.status == "ok"
            else None
        )
        rows.append(
            {
                **{k: v for k, v in m.items() if k != "realization"},
                "status": r.status,
                "feasible": r.status == "ok",
                "objective": value,
            }
        )
    baseline = rows[0]["objective"]
    feasible = [row for row in rows[1:] if row["feasible"]]
    best = max(feasible, key=lambda row: row["objective"]) if feasible else None
    summary = {
        "well": well,
        "objective": objective,
        "producers": producers,
        "n_candidates": len(candidates),
        "n_infeasible": sum(
            1 for row in rows[1:] if row["status"] not in ("ok", "not_run")
        ),
        "n_not_run": sum(1 for row in rows if row["status"] == "not_run"),
        "n_ok": sum(1 for row in rows if row["feasible"]),
        "baseline_objective": baseline,
        "best": best,
        "regret_of_baseline": gates.regret(baseline, best["objective"], baseline)
        if best and baseline is not None
        else None,
        "gates_version": gates.GATES_VERSION,
    }
    atomic_write_json(store.root / "candidates.json", rows)
    atomic_write_json(store.root / "optimize_summary.json", summary)
    store.append_event(
        {"stage": "optimize-done", "n_candidates": len(candidates), "best": best}
    )
    return summary


def candidate_grid(decisions: dict) -> list:
    """Every combination of the values of ``decisions`` ({key: [values]}), the first key slowest."""
    keys = list(decisions)
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*decisions.values())
    ]


def violations(observed: dict, constraints: list) -> list:
    """Constraints of ``design.constraints`` that one member breaks at some report time."""
    out = []
    for c in constraints:
        series = np.asarray(observed["values"][c["quantity"]], dtype=float)
        if "max" in c and series.max() > c["max"]:
            out.append(
                {
                    "quantity": c["quantity"],
                    "max": c["max"],
                    "worst": float(series.max()),
                }
            )
        if "min" in c and series.min() < c["min"]:
            out.append(
                {
                    "quantity": c["quantity"],
                    "min": c["min"],
                    "worst": float(series.min()),
                }
            )
    return out


def _terms_problems(params: dict) -> list:
    """The ``terms`` of an objective: a non-empty {"<well>:<quantity>": weight} object."""
    terms = params.get("terms")
    if "terms" not in params:
        return []
    if not isinstance(terms, dict) or not terms:
        return [
            '$.design.objective.terms: a non-empty {"<well>:<quantity>": weight} object'
        ]
    return [
        f"$.design.objective.terms.{key}: {w!r} is not a number"
        for key, w in terms.items()
        if isinstance(w, bool) or not isinstance(w, int | float)
    ]


def grid_plan(spec: StudySpec, adapter, geometry: dict | None = None) -> dict:
    """Candidates (with the adapter's reason when it refuses one), scenarios and objective of a
    grid study; every problem of the design is reported in one ``SpecError``. Without the
    adapter's ``geometry`` the scenarios of a field parameter are counted, not drawn."""
    d = spec.design
    parameterization = Parameterization.from_specs(spec.parameters, geometry)
    check_targets(parameterization, adapter)
    keys, targets = (
        adapter.realization_keys(),
        {f.target for f in parameterization.families},
    )
    problems = []
    for where, values in (
        ("decisions", d["decisions"]),
        ("baseline", d.get("baseline", {})),
    ):
        for key in values:
            if keys is not None and key not in keys:
                problems.append(
                    f"$.design.{where}: {type(adapter).__module__} has no realization key "
                    f"{key!r}; keys: {sorted(keys)}"
                )
            elif key in targets:
                problems.append(
                    f"$.design.{where}.{key}: also the target of a parameter"
                )
    functions = {**GENERIC, **adapter.objectives}
    params = {k: v for k, v in d["objective"].items() if k != "name"}
    name = d["objective"]["name"]
    required = []  # observed quantities the objective reads
    if name not in functions:
        problems.append(
            f"$.design.objective.name: {name!r} is not one of {sorted(functions)}"
        )
    else:
        try:
            inspect.signature(functions[name]).bind(None, None, **params)
        except TypeError as exc:
            problems.append(f"$.design.objective: {name} {exc}")
        problems += _terms_problems(params)
        required = list(getattr(functions[name], "requires", ()))
    obs = spec.observations
    observed = {f"{w}:{q}" for w in obs.wells for q in obs.quantities} if obs else set()
    quantities = [c["quantity"] for c in d.get("constraints", [])] + required
    quantities += (
        list(params.get("terms", {})) if isinstance(params.get("terms"), dict) else []
    )
    problems += [
        f"$.design: {q!r} is not observed (observations: wells x quantities)"
        for q in dict.fromkeys(quantities)
        if q not in observed
    ]
    # an adapter that declares what it observes refuses other names before a member runs
    known = getattr(adapter, "observables", None)
    if known and (unknown := sorted(observed - set(known))):
        module = type(adapter).__module__
        problems.append(
            f"$.observations: {module} does not observe {unknown}; it observes {sorted(known)}"
        )
    if reason := adapter.infeasible(d.get("baseline", {})):
        problems.append(f"$.design.baseline: {reason}")
    if problems:
        raise SpecError(problems)
    n = int(d.get("n_scenarios", 1))
    scenarios = [{}]
    if parameterization.dim:
        points = lhs_design(n, parameterization.dim, spec.seeds().generator("design"))
        try:
            scenarios = [jsonable(parameterization.to_realization(u)) for u in points]
        except RuntimeError:  # a field parameter needs the geometry: run draws them
            scenarios = [None] * n
    candidates = [
        {"decisions": c, "refused": adapter.infeasible(c)}
        for c in candidate_grid(d["decisions"])
    ]
    return {
        "candidates": candidates,
        "scenarios": scenarios,
        "objective": (functions[name], params),
    }


def _stats(rows: list, n_scenarios: int, share: float) -> dict:
    """Objective statistics of one candidate over its scenarios and whether it is feasible."""
    ok = [r for r in rows if "value" in r]
    kept = [r for r in ok if not r["violations"]]
    values = np.array([r["value"] for r in ok])
    out = {
        "n_ok": len(ok),
        "n_violating": len(ok) - len(kept),
        "feasible": len(kept) >= share * n_scenarios - 1e-9,
    }
    if len(ok):
        out.update(
            mean=float(values.mean()),
            se=float(values.std(ddof=1) / np.sqrt(len(values)))
            if len(values) > 1
            else None,
            p10=float(np.percentile(values, 10)),
            p90=float(np.percentile(values, 90)),
            details={
                k: float(np.mean([r["details"][k] for r in ok]))
                for k in ok[0]["details"]
                if all(isinstance(r["details"].get(k), int | float) for r in ok)
            },
            final={
                k: float(np.mean([r["final"][k] for r in ok])) for k in ok[0]["final"]
            },
            range={
                q: [
                    min(r["range"][q][0] for r in ok),
                    max(r["range"][q][1] for r in ok),
                ]
                for q in ok[0]["range"]
            },
        )
    return out


def _paired(rows: list, other: list, sign: float = 1.0) -> dict | None:
    """Mean and standard error of the objective difference over the scenarios both ran, times
    ``sign`` (-1 for a minimized objective: a better first candidate gives a positive margin)."""
    a = {r["scenario"]: r["value"] for r in rows if "value" in r}
    b = {r["scenario"]: r["value"] for r in other if "value" in r}
    diff = sign * np.array([a[k] - b[k] for k in a if k in b])
    if not diff.size:
        return None
    se = float(diff.std(ddof=1) / np.sqrt(diff.size)) if diff.size > 1 else None
    return {"mean": float(diff.mean()), "se": se}


def run_grid(spec: StudySpec, study_root, executor=None, resume: bool = True) -> dict:
    d = spec.design
    adapter = load_adapter(spec.model.adapter, spec.model.model_dir)
    grid_plan(spec, adapter)  # every problem before anything is written
    store = StudyStore(study_root)
    store.write_spec(spec)
    snapshot = adapter.snapshot(store.root / "inputs")
    geometry = adapter.geometry(snapshot) if hasattr(adapter, "geometry") else None
    plan = grid_plan(spec, adapter, geometry)
    if None in plan["scenarios"]:
        raise SpecError(
            ["$.parameters: a field parameter needs an adapter with a geometry"]
        )
    prov = provenance(
        sources=(spec.model.adapter, spec.model.model_dir),
        patch_dir=store.root / "provenance" / "run",
    )
    prov["input_hashes"] = snapshot.files
    identities = (
        spec.identities(prov)
        if prov["engine_fingerprint"]
        else {"workflow_run_hash": spec.workflow_run_hash()}
    )
    scenarios, (objective, params) = plan["scenarios"], plan["objective"]
    sign = -1.0 if getattr(objective, "sense", "max") == "min" else 1.0
    groups = [("base", dict(d.get("baseline", {})))] + [
        (f"c{i:04d}", c["decisions"])
        for i, c in enumerate(plan["candidates"])
        if not c["refused"]
    ]
    members = [
        (label, k, {**scenario, **decisions})
        for label, decisions in groups
        for k, scenario in enumerate(scenarios)
    ]
    names = [f"m{realization_hash(realization)[:12]}" for _, _, realization in members]
    unique = dict(
        zip(names, (realization for _, _, realization in members), strict=True)
    )
    tasks = [
        MemberTask(
            member=name,
            study_root=str(store.root),
            adapter=spec.model.adapter,
            model_dir=spec.model.model_dir,
            snapshot={"root": snapshot.root, "files": snapshot.files},
            realization=realization,
            report_times=list(spec.observations.report_times),
            observation=spec.observations.__dict__,
            spec_hash=identities["workflow_run_hash"],
            input_hash=snapshot.hash,
            binary_fingerprint=member_fingerprint(prov),
        )
        for name, realization in unique.items()
    ]
    store.write_manifest(
        {
            "identities": identities,
            "provenance": prov,
            "seeds": spec.seeds().to_dict(),
            "n_candidates": len(plan["candidates"]),
            "n_scenarios": len(scenarios),
            "scenarios": scenarios,
        }
    )
    results = run_members(store, tasks, executor or _executor(spec), resume=resume)
    by_name = dict(zip(unique, results, strict=True))
    constraints = d.get("constraints", [])
    rows = {}
    for (label, k, realization), name in zip(members, names, strict=True):
        r = by_name[name]
        row = {"member": name, "scenario": k, "status": r.status}
        if r.status == "ok":
            observed = r.payload["observation"]
            try:
                out = objective(observed, realization, **params)
            except Exception as exc:  # noqa: BLE001 - an objective error is recorded per member
                row.update(
                    status="objective_error", error=f"{type(exc).__name__}: {exc}"
                )
            else:
                details = {key: v for key, v in out.items() if key != "value"}
                row.update(value=float(out["value"]), details=details)
                row["violations"] = violations(observed, constraints)
                values = observed["values"]
                row["final"] = {
                    key: float(series[-1]) for key, series in values.items()
                }
                row["range"] = {
                    key: [float(min(v)), float(max(v))] for key, v in values.items()
                }
        rows.setdefault(label, []).append(row)
    share = float(d.get("feasible_share", 1.0))
    table = []
    for i, c in enumerate(plan["candidates"]):
        entry = {"candidate": i, "decisions": c["decisions"]}
        if c["refused"]:
            table.append({**entry, "refused": c["refused"], "feasible": False})
            continue
        label = f"c{i:04d}"
        table.append(
            {
                **entry,
                **_stats(rows[label], len(scenarios), share),
                "members": rows[label],
            }
        )
    baseline = {
        "decisions": d.get("baseline", {}),
        **_stats(rows["base"], len(scenarios), share),
    }
    ranked = sorted(
        (e for e in table if e["feasible"] and "mean" in e),
        key=lambda e: -sign * e["mean"],
    )
    best = ranked[0] if ranked else None
    second = (
        _paired(ranked[0]["members"], ranked[1]["members"], sign)
        if len(ranked) > 1
        else None
    )
    brief = (
        "candidate",
        "decisions",
        "mean",
        "se",
        "p10",
        "p90",
        "n_ok",
        "n_violating",
    )
    full = (*brief, "details", "final", "range")
    attempts = [e for e in store.events() if e.get("stage") == "member"]
    summary = {
        "objective": d["objective"],
        "sense": "min" if sign < 0 else "max",
        "constraints": constraints,
        "feasible_share": share,
        "n_candidates": len(plan["candidates"]),
        "n_refused": sum(1 for c in plan["candidates"] if c["refused"]),
        "n_scenarios": len(scenarios),
        "n_members": len(
            tasks
        ),  # distinct realizations: a baseline equal to a candidate shares members
        "n_ok": sum(1 for r in results if r.status == "ok"),
        "n_failed": sum(1 for r in results if r.status not in ("ok", "not_run")),
        "n_not_run": sum(1 for r in results if r.status == "not_run"),
        "n_feasible": len(ranked),
        "objective_errors": sorted(
            {r["error"] for group in rows.values() for r in group if "error" in r}
        )[:3],
        "n_attempts": sum(r.attempt for r in results),
        "n_attempts_total": len(attempts),
        "member_s_total": round(sum(e.get("wall_s") or 0.0 for e in attempts), 1),
        "best": {k: best[k] for k in full if k in best} if best else None,
        "top": [{k: e[k] for k in brief if k in e} for e in ranked[:5]],
        "best_minus_second": second,
        "baseline": {
            k: baseline[k] for k in ("decisions", "feasible", *full) if k in baseline
        },
        "gain_over_baseline": _paired(best["members"], rows["base"], sign)
        if best
        else None,
        "refused": [
            {"decisions": c["decisions"], "reason": c["refused"]}
            for c in plan["candidates"]
            if c["refused"]
        ][:5],
        "gates_version": gates.GATES_VERSION,
    }
    if summary["n_not_run"]:
        summary["stopped"] = (
            "the first member failed and the others were not run; fix the cause "
            "(members/<id>/member.log) and run again"
        )
    atomic_write_json(store.root / "candidates.json", table)
    atomic_write_json(store.root / "optimize_summary.json", summary)
    store.append_event(
        {"stage": "optimize-done", "n_feasible": len(ranked), "best": summary["best"]}
    )
    return summary


def run_optimize(
    spec: StudySpec, study_root, executor=None, resume: bool = True
) -> dict:
    """The driver of ``design.driver`` (``exhaustive`` by default)."""
    if spec.design.get("driver", "exhaustive") == "grid":
        return run_grid(spec, study_root, executor, resume)
    return run_exhaustive(spec, study_root, executor, resume)
