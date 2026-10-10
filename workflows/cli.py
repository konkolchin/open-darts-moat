"""Command-line entry point: ``python -m workflows <command> --spec study.json`` (the JSON result is the last stdout line).

Exit status: 0 done, 2 invalid study spec (the problems are in the JSON result), 3 an ensemble or
optimize run that produced no member result. Progress and waiting messages go to stderr. ``analyze``
of an optimize study prints its summary again.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from workflows import cost
from workflows.spec import SpecError, StudySpec


@contextmanager
def study_lock(study: str, command: str):
    """Hold ``<study>/.lock`` for the whole command: a second ``run``, ``truth`` or ``analyze``
    of the same study waits for the first, so members are never simulated twice and a study is
    never analyzed while it runs. A study directory that cannot be written is not locked."""
    root = Path(study)
    try:
        root.mkdir(parents=True, exist_ok=True)
        handle = open(os.open(root / ".lock", os.O_RDWR | os.O_CREAT, 0o644), "r+")
    except OSError:
        handle = None
    if handle is None:
        yield
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            holder = handle.read().strip() or "another process"
            done = sum(1 for _ in (root / "members").glob("*/result.json"))
            print(
                f"waiting for the study {root} to be free ({holder}; members done: {done})",
                file=sys.stderr,
                flush=True,
            )
            fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        handle.truncate()
        handle.write(f"{command} pid {os.getpid()}")
        handle.flush()
        yield


def cmd_estimate(args) -> dict:
    spec = StudySpec.load(args.spec)
    from workflows.adapter import load_adapter

    adapter = load_adapter(spec.model.adapter, spec.model.model_dir)
    if spec.workflow == "ensemble":
        from workflows.ensemble import check_targets
        from workflows.members import Parameterization

        check_targets(Parameterization.from_specs(spec.parameters), adapter)
    low, high = cost.planned_simulation_range(spec)
    grid = {}
    if spec.workflow == "optimize" and spec.design.get("driver") == "grid":
        from workflows.optimize import grid_plan

        plan = grid_plan(spec, adapter)
        refused = [c for c in plan["candidates"] if c["refused"]]
        accepted = len(plan["candidates"]) - len(refused)
        low = high = (accepted + 1) * len(plan["scenarios"])
        grid = {
            "n_candidates": len(plan["candidates"]),
            "n_refused": len(refused),
            "refused": [
                {"decisions": c["decisions"], "reason": c["refused"]}
                for c in refused[:5]
            ],
            "n_scenarios": len(plan["scenarios"]),
        }
    workers = spec.compute.max_workers or cost.usable_workers(
        spec.compute.threads_per_member, spec.compute.memory_per_member_gb
    )
    estimate = cost.estimate(
        high,
        adapter.cost_hint(),
        workers,
        failure_rate=0.05 if spec.compute.retries else 0.0,
        extra_runs=int(args.extra_runs),
    )
    return {
        "command": "estimate",
        "planned_range": [low, high],
        **grid,
        **estimate.to_dict(),
    }


def _short(value, digits: int = 5):
    """``value`` with every float rounded to ``digits`` significant digits, except decision values
    (a spec written from the printed output must name the same candidates)."""
    if isinstance(value, float):
        return float(f"{value:.{digits}g}")
    if isinstance(value, dict):
        return {
            k: v if k == "decisions" else _short(v, digits) for k, v in value.items()
        }
    if isinstance(value, list):
        return [_short(v, digits) for v in value]
    return value


def _analysis_summary(analysis: dict) -> dict:
    """What a report needs, values rounded to five significant digits: per quantity P10, P50 and
    P90 at the last report time (``percentiles``) and as ``[value, 90 % interval low, high]`` at
    every report time, and the Morris or Sobol indices (last report time); member counts.
    analysis.json keeps the full precision."""
    names = ("P10", "P50", "P90")
    quantities = {}
    for key, entry in analysis.get("quantities", {}).items():
        rows = entry.get("percentiles_by_time") or [
            {"time": entry.get("final_time"), **entry.get("percentiles", {})}
        ]
        summary = {
            "final_time": entry.get("final_time"),
            "percentiles": _short(
                {p: entry.get("percentiles", {}).get(p) for p in names}
            ),
            "percentiles_by_time": [
                {
                    "time": r["time"],
                    **_short({p: [r[p]["value"], *r[p]["ci90"]] for p in names}),
                }
                for r in rows
            ],
        }
        for index in ("morris", "sobol"):
            if index in entry:
                summary[index] = _short(entry[index])
        quantities[key] = summary
    return {
        "n_members": analysis.get("n_members"),
        "n_failed": analysis.get("n_failed"),
        "n_not_run": analysis.get("n_not_run", 0),
        "quantities": quantities,
    }


def cmd_run(args) -> dict:
    spec = StudySpec.load(args.spec)
    if spec.workflow == "ensemble":
        from workflows.ensemble import analyze, run_study

        result = run_study(spec, args.study, resume=not args.no_resume)
        analysis = analyze(args.study) if result.get("n_ok") else None
        return {
            "command": "run",
            **result,
            "analysis": _analysis_summary(analysis) if analysis else None,
        }
    if spec.workflow == "hm-esmda":
        from workflows.esmda import run_esmda

        summary = run_esmda(spec, args.study, resume=not args.no_resume)
        return {
            "command": "run",
            "study": args.study,
            "steps": len(summary["steps"]),
            "final": summary["steps"][-1],
        }
    if spec.workflow == "optimize":
        from workflows.optimize import run_optimize

        summary = run_optimize(spec, args.study, resume=not args.no_resume)
        if (
            spec.design.get("driver") == "grid"
        ):  # seven digits: candidates of a flat top differ late
            return {"command": "run", "study": args.study, **_short(summary, 7)}
        return {
            "command": "run",
            "study": args.study,
            "n_candidates": summary["n_candidates"],
            "n_infeasible": summary.get("n_infeasible"),
            "n_not_run": summary.get("n_not_run"),
            "n_ok": summary.get("n_ok"),
            "baseline_objective": summary.get("baseline_objective"),
            "best": summary["best"],
            "regret_of_baseline": summary.get("regret_of_baseline"),
        }
    raise SystemExit(f"workflow {spec.workflow!r} is not implemented yet")


def cmd_truth(args) -> dict:
    spec = StudySpec.load(args.spec)
    if spec.workflow != "hm-esmda":
        raise SystemExit("truth generation is implemented for hm-esmda specs")
    from workflows.esmda import make_truth

    truth = make_truth(spec, args.study)
    return {
        "command": "truth",
        "study": args.study,
        "nd": len(truth["d_obs"]),
        "n_train": int(sum(truth["train_mask"])),
    }


def cmd_analyze(args) -> dict:
    from workflows.ensemble import analyze
    from workflows.journal import StudyStore

    if StudyStore(args.study).read_spec().workflow == "optimize":
        path = Path(args.study) / "optimize_summary.json"
        if not path.exists():
            raise SystemExit(f"{path} does not exist: run the study first")
        summary = json.loads(path.read_text())
        return {"command": "analyze", "study": args.study, **_short(summary, 7)}
    analysis = analyze(args.study)
    return {
        "command": "analyze",
        "analysis": _analysis_summary(analysis),
        "study": args.study,
        "n_failed": analysis["n_failed"],
        "quantities": sorted(analysis["quantities"]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m workflows", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("estimate", help="pre-flight cost estimate for a study spec")
    p.add_argument("--spec", required=True)
    p.add_argument(
        "--extra-runs",
        default=0,
        help="post-validation or reference runs beyond the design",
    )
    p.set_defaults(func=cmd_estimate)
    p = sub.add_parser("run", help="run a study (resumes completed members by default)")
    p.add_argument("--spec", required=True)
    p.add_argument("--study", required=True, help="study directory")
    p.add_argument("--no-resume", action="store_true")
    p.set_defaults(func=cmd_run)
    p = sub.add_parser(
        "truth", help="generate an identical-twin truth for a history-matching study"
    )
    p.add_argument("--spec", required=True)
    p.add_argument("--study", required=True)
    p.set_defaults(func=cmd_truth)
    p = sub.add_parser(
        "analyze", help="analyze an ensemble study (waits while it runs)"
    )
    p.add_argument(
        "--spec",
        required=False,
        help="accepted for symmetry; the study dir holds the spec",
    )
    p.add_argument("--study", required=True)
    p.set_defaults(func=cmd_analyze)
    args = parser.parse_args(argv)
    started = time.monotonic()
    try:
        if args.command == "estimate":
            result = args.func(args)
        else:
            with study_lock(args.study, args.command):
                result = args.func(args)
    except SpecError as exc:
        error = {"command": args.command, "error": "invalid study spec"}
        print(json.dumps({**error, "problems": exc.problems}, sort_keys=True))
        return 2
    # wall time of the command, part of every result
    result["elapsed_s"] = round(time.monotonic() - started, 1)
    print(json.dumps(result, sort_keys=True))
    return 3 if result.get("n_ok") == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
