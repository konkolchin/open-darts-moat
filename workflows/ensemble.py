"""Ensemble studies: designs in the unit cube, fan-out, and analysis (design sections 6.2, 6.3, 9).

Designs: Latin hypercube and Sobol sequences (``scipy.stats.qmc``), Morris trajectories and
Saltelli matrices (``N`` a power of two; second-order optional). Failure policy: a failed member is
retried by the executor and otherwise preserved as failed; Saltelli rows are never resampled, and
the conventional Sobol analysis refuses to run with failed members.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import qmc

from workflows import cost
from workflows.adapter import load_adapter
from workflows.executor import IsolatedExecutor, MemberTask, run_members
from workflows.journal import (
    StudyStore,
    atomic_write_json,
    member_fingerprint,
    provenance,
)
from workflows.members import Parameterization, jsonable
from workflows.spec import SpecError, StudySpec

MORRIS_LEVELS = 4


def lhs_design(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    return qmc.LatinHypercube(d=dim, seed=rng).random(n)


def sobol_design(n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
    if not cost.is_power_of_two(n):
        raise ValueError("Sobol sequence size must be a power of two")
    return qmc.Sobol(d=dim, scramble=True, seed=rng).random(n)


def morris_design(
    n_trajectories: int, dim: int, rng: np.random.Generator, levels: int = MORRIS_LEVELS
) -> dict:
    """Radial-free Morris trajectories on a ``levels`` grid; returns points and per-step metadata."""
    delta = levels / (2.0 * (levels - 1))
    grid = np.arange(levels) / (levels - 1)
    points, steps = [], []
    for t in range(n_trajectories):
        base = rng.choice(grid[grid + delta <= 1.0 + 1e-12], size=dim)
        current = base.copy()
        points.append(current.copy())
        for i in rng.permutation(dim):
            current = current.copy()
            current[i] = (
                current[i] + delta
                if current[i] + delta <= 1.0 + 1e-12
                else current[i] - delta
            )
            sign = 1.0 if current[i] > points[-1][i] else -1.0
            points.append(current.copy())
            steps.append(
                {
                    "trajectory": t,
                    "dim": int(i),
                    "before": len(points) - 2,
                    "after": len(points) - 1,
                    "sign": sign,
                }
            )
    return {"points": np.array(points), "steps": steps, "delta": delta}


def saltelli_design(
    n_base: int, dim: int, rng: np.random.Generator, second_order: bool = False
) -> dict:
    cost.saltelli_runs(n_base, dim, second_order)  # validates the power-of-two base
    ab = qmc.Sobol(d=2 * dim, scramble=True, seed=rng).random(n_base)
    a, b = ab[:, :dim], ab[:, dim:]
    blocks = [("A", a), ("B", b)]
    for i in range(dim):
        ab_i = a.copy()
        ab_i[:, i] = b[:, i]
        blocks.append((f"AB{i}", ab_i))
    if second_order:
        for i in range(dim):
            ba_i = b.copy()
            ba_i[:, i] = a[:, i]
            blocks.append((f"BA{i}", ba_i))
    return {
        "points": np.vstack([p for _, p in blocks]),
        "blocks": [name for name, _ in blocks],
        "n_base": n_base,
        "dim": dim,
    }


def make_design(spec: StudySpec, dim: int) -> dict:
    d = spec.design
    rng = spec.seeds().generator("design")
    method = d.get("method", "lhs")
    if method == "lhs":
        return {"method": method, "points": lhs_design(int(d["n"]), dim, rng)}
    if method == "sobol_sequence":
        return {"method": method, "points": sobol_design(int(d["n"]), dim, rng)}
    if method == "morris":
        return {"method": method, **morris_design(int(d["n_trajectories"]), dim, rng)}
    if method == "saltelli":
        return {
            "method": method,
            **saltelli_design(
                int(d["n_base"]), dim, rng, bool(d.get("second_order", False))
            ),
        }
    raise ValueError(f"unknown ensemble design method {method!r}")


def check_targets(parameterization: Parameterization, adapter) -> None:
    """Refuse, before any member runs, a realization key (a target, or a key a field derives) that
    the adapter does not accept or that several parameters set (a realization holds one value per
    key: the last would win)."""
    keys = adapter.realization_keys()
    targets = [
        key
        for f in parameterization.families
        for key in (f.target, *getattr(f, "derive", {}))
    ]
    problems = [
        f"$.parameters: several parameters set the realization key {t!r}"
        for t in sorted({t for t in targets if targets.count(t) > 1})
    ]
    problems += [
        f"$.parameters ({f.name}): {type(adapter).__module__} has no realization key "
        f"{key!r}; use one of {sorted(keys)}"
        for f in parameterization.families
        for key in (f.target, *getattr(f, "derive", {}))
        if keys is not None and key not in keys
    ]
    if problems:
        raise SpecError(problems)


def prepare(spec: StudySpec, study_root: str | Path) -> tuple:
    """Snapshot inputs, build the parameterization and design, write spec and manifest."""
    adapter = load_adapter(spec.model.adapter, spec.model.model_dir)
    check_targets(Parameterization.from_specs(spec.parameters), adapter)
    store = StudyStore(study_root)
    store.write_spec(spec)
    snapshot = adapter.snapshot(store.root / "inputs")
    geometry = adapter.geometry(snapshot) if hasattr(adapter, "geometry") else None
    parameterization = Parameterization.from_specs(spec.parameters, geometry)
    design = make_design(spec, parameterization.dim)
    prov = provenance(
        sources=(spec.model.adapter, spec.model.model_dir),
        patch_dir=store.root / "provenance" / "run",
    )
    prov["input_hashes"] = snapshot.files
    manifest = {
        "identities": spec.identities(prov)
        if prov["engine_fingerprint"]
        else {"workflow_run_hash": spec.workflow_run_hash()},
        "provenance": prov,
        "seeds": spec.seeds().to_dict(),
        "design": {k: v for k, v in design.items() if k != "points"},
        "labels": parameterization.labels(),
        "n_members": int(design["points"].shape[0]),
        "planned_simulations": cost.planned_simulations(spec),
    }
    store.write_manifest(manifest)
    np.save(store.root / "design_points.npy", design["points"])
    return store, adapter, snapshot, parameterization, design


def member_tasks(
    store: StudyStore, spec: StudySpec, snapshot, parameterization, design
) -> list:
    manifest = store.read_manifest()
    fingerprint = member_fingerprint(manifest["provenance"])
    tasks = []
    for index, point in enumerate(design["points"]):
        member = f"m{index:05d}"
        tasks.append(
            MemberTask(
                member=member,
                study_root=str(store.root),
                adapter=spec.model.adapter,
                model_dir=spec.model.model_dir,
                snapshot={"root": snapshot.root, "files": snapshot.files},
                realization=jsonable(parameterization.to_realization(point)),
                report_times=list(spec.observations.report_times),
                observation=spec.observations.__dict__ if spec.observations else None,
                spec_hash=manifest["identities"]["workflow_run_hash"],
                input_hash=snapshot.hash,
                binary_fingerprint=fingerprint,
            )
        )
    return tasks


def run_study(
    spec: StudySpec, study_root: str | Path, executor=None, resume: bool = True
) -> dict:
    """Run the members of an ensemble study and return its summary.

    ``n_run`` counts the members simulated in this call (the others were reused), ``n_ok`` the
    members with a result, ``n_not_run`` the members skipped because the first member failed,
    ``n_attempts`` the simulations started by this call (retries included),
    ``n_attempts_total`` and ``member_s_total`` (summed member wall seconds) those of the
    study's journal. ``failures`` maps up to ten failed members to ``"<status>: <error text>"``.
    """
    store, adapter, snapshot, parameterization, design = prepare(spec, study_root)
    tasks = member_tasks(store, spec, snapshot, parameterization, design)
    store.append_event({"stage": "run", "n_members": len(tasks)})
    if executor is None:
        executor = IsolatedExecutor(
            n_workers=spec.compute.max_workers,
            threads_per_member=spec.compute.threads_per_member,
            gpu_workers=spec.compute.gpu_workers,
            timeout_s=spec.compute.walltime_s,
            retries=spec.compute.retries,
            memory_per_member_gb=spec.compute.memory_per_member_gb,
        )
    results = run_members(store, tasks, executor, resume=resume)
    attempts = [e for e in store.events() if e.get("stage") == "member"]
    failed = [
        (t, r)
        for t, r in zip(tasks, results, strict=True)
        if r.status not in ("ok", "not_run")
    ]
    summary = {
        "study": str(store.root),
        "n_members": len(tasks),
        "n_run": sum(1 for r in results if r.attempt > 0),
        "n_ok": sum(1 for r in results if r.status == "ok"),
        "n_failed": len(failed),
        "n_not_run": sum(1 for r in results if r.status == "not_run"),
        "n_attempts": sum(r.attempt for r in results),
        "n_attempts_total": len(attempts),
        "member_s_total": round(sum(e.get("wall_s") or 0.0 for e in attempts), 1),
        "failures": {
            t.member: f"{r.status}: {(r.error or '')[:300]}" for t, r in failed[:10]
        },
    }
    if summary["n_not_run"]:
        summary["stopped"] = (
            "the first member failed and the others were not run; fix the cause (failures, "
            "members/<id>/member.log) and run again"
        )
    store.append_event({"stage": "run-done", **summary})
    return summary


def load_results(store: StudyStore) -> tuple:
    """Per-member observation values in design order; ``None`` for members without a result."""
    manifest = store.read_manifest()
    n = manifest["n_members"]
    rows, failed = [], []
    for index in range(n):
        path = store.members_dir / f"m{index:05d}" / "result.json"
        if not path.exists():
            rows.append(None)
            failed.append(index)
            continue
        with open(path, encoding="utf-8") as handle:
            rows.append(json.load(handle)["observation"])
    return rows, failed


def bootstrap_percentiles(
    values: np.ndarray, rng: np.random.Generator, n_boot: int = 500
) -> dict:
    """P10/P50/P90 as statistical percentiles with bootstrap 90 % intervals."""
    out = {}
    for name, q in (("P10", 10), ("P50", 50), ("P90", 90)):
        estimate = float(np.percentile(values, q))
        boots = [
            np.percentile(rng.choice(values, size=values.size, replace=True), q)
            for _ in range(n_boot)
        ]
        out[name] = {
            "value": estimate,
            "ci90": [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))],
        }
    out["convention"] = "statistical percentiles (P10 = 10th percentile of the value)"
    return out


def morris_indices(outputs: np.ndarray, design: dict, labels: list) -> dict:
    effects = {i: [] for i in range(len(labels))}
    for step in design["steps"]:
        ee = (
            (outputs[step["after"]] - outputs[step["before"]])
            * step["sign"]
            / design["delta"]
        )
        effects[step["dim"]].append(ee)
    return {
        labels[i]: {
            "mu_star": float(np.mean(np.abs(e))),
            "mu": float(np.mean(e)),
            "sigma": float(np.std(e, ddof=1)) if len(e) > 1 else 0.0,
        }
        for i, e in effects.items()
    }


def sobol_indices(outputs: np.ndarray, design: dict, labels: list) -> dict:
    """First- and total-order indices (Saltelli 2010 / Jansen estimators)."""
    n, dim = design["n_base"], design["dim"]
    blocks = {
        name: outputs[k * n : (k + 1) * n] for k, name in enumerate(design["blocks"])
    }
    fa, fb = blocks["A"], blocks["B"]
    var = np.var(np.concatenate([fa, fb]), ddof=1)
    # f(B) centered: the estimator stays unbiased, and an output with a large mean against its
    # spread (a temperature in K) no longer inflates its variance
    centered = fb - np.mean(np.concatenate([fa, fb]))
    result = {}
    for i in range(dim):
        fab = blocks[f"AB{i}"]
        first = np.mean(centered * (fab - fa)) / var
        total = 0.5 * np.mean((fa - fab) ** 2) / var
        result[labels[i]] = {"S1": float(first), "ST": float(total)}
    return result


def analyze(study_root: str | Path) -> dict:
    """Percentiles at every report time and, by design, Morris or Sobol indices at the last one.

    Members without a result are ``failed_members`` when their last attempt in the journal failed
    and ``not_run_members`` otherwise (an interrupted run, a study stopped by its first member).
    """
    store = StudyStore(study_root)
    spec = store.read_spec()
    manifest = store.read_manifest()
    rows, missing = load_results(store)
    # by its last attempt: one that was ok, under an earlier spec, leaves a member not run
    last = {
        e["member"]: e.get("status")
        for e in store.events()
        if e.get("stage") == "member"
    }
    failed = [i for i in missing if last.get(f"m{i:05d}", "ok") != "ok"]
    not_run = [i for i in missing if last.get(f"m{i:05d}", "ok") == "ok"]
    design = dict(manifest["design"])
    design["points"] = np.load(store.root / "design_points.npy")
    labels = manifest["labels"]
    rng = spec.seeds().generator("design", index=1)
    # a stream of its own for the earlier report times: the final-time intervals do not
    # depend on how many report times a study has
    rng_times = spec.seeds().generator("design", index=2)
    times = spec.observations.report_times
    analysis = {
        "n_members": manifest["n_members"],
        "n_failed": len(failed),
        "failed_members": failed,
        "n_not_run": len(not_run),
        "not_run_members": not_run,
        "quantities": {},
    }
    keys = (
        sorted(rows[[i for i, r in enumerate(rows) if r is not None][0]]["values"])
        if len(missing) < len(rows)
        else []
    )
    # map quantities (a vector per report time) have no percentiles
    keys = [k for k in keys if k not in spec.observations.maps]
    for key in keys:
        matrix = np.array(
            [r["values"][key] if r is not None else [np.nan] * len(times) for r in rows]
        )
        final = matrix[:, -1]
        valid = final[~np.isnan(final)]
        entry = {
            "final_time": times[-1],
            "percentiles": bootstrap_percentiles(valid, rng),
        }
        by_time = []
        for k, t in enumerate(times[:-1]):
            column = matrix[:, k][~np.isnan(matrix[:, k])]
            if column.size:
                boot = bootstrap_percentiles(column, rng_times)
                by_time.append(
                    {"time": t, **{p: boot[p] for p in ("P10", "P50", "P90")}}
                )
        final_entry = {p: entry["percentiles"][p] for p in ("P10", "P50", "P90")}
        entry["percentiles_by_time"] = [*by_time, {"time": times[-1], **final_entry}]
        if design["method"] == "morris":
            if missing:
                entry["morris"] = {
                    "error": "members without a result; Morris effects require complete trajectories"
                }
            else:
                entry["morris"] = morris_indices(final, design, labels)
        if design["method"] == "saltelli":
            if missing:
                entry["sobol"] = {
                    "error": "members without a result; Saltelli rows are never resampled"
                }
            else:
                entry["sobol"] = sobol_indices(final, design, labels)
        analysis["quantities"][key] = entry
    atomic_write_json(store.root / "analysis.json", analysis)
    store.append_event(
        {"stage": "analyze", "n_failed": len(failed), "quantities": keys}
    )
    return analysis
