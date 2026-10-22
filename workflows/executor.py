"""Isolated per-member execution with accounting (design sections 6.2 and 10, principle P4).

Every simulation runs in its own ``spawn`` process with a hard walltime. A task that hangs is
killed and retried; retries get a distinct attempt identity, and a retry with a different OpenMP
thread count is reported as non-equivalent (``equivalent=False``) instead of silently replacing
the originally specified run. Permanent failures are recorded, not raised, so that a study never
loses the members that did complete. The parent records every attempt in the study journal.

Platforms. Of the ``n_workers`` members that run at a time, ``gpu_workers`` run on the GPU and the
others on CPU cores. A worker learns its platform from the environment variable
``WORKFLOWS_PLATFORM`` (``"gpu"`` or ``"cpu"``), which the adapter passes to ``model.init``; a CPU
worker also gets an empty ``CUDA_VISIBLE_DEVICES``. Several GPU members share one device through the
NVIDIA MPS daemon, which has to run before the study starts.

Identity. ``member_key`` hashes what determines a member result. ``run_members`` reuses a stored
``result.json`` only when it carries the key of the task; otherwise the member is run again.
"""

from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from workflows.cost import usable_workers
from workflows.journal import (
    StudyStore,
    atomic_write_json,
    file_sha256,
    study_source_fingerprint,
)
from workflows.members import jsonable
from workflows.spec import ObservationSpec, RunResult, canonical_json, sha256_text

THREAD_BUMPS = (0, 0, 2, 1)  # per attempt: same, same, then different thread counts
ENGINE_STAT_FIELDS = (
    "n_timesteps_total",
    "n_timesteps_wasted",
    "n_newton_total",
    "n_newton_wasted",
    "n_linear_total",
    "n_linear_wasted",
)


class MemberFailure(RuntimeError):
    """Raised by adapters to classify a member failure (``failure_class`` from design 6.2)."""

    def __init__(self, failure_class: str, message: str = ""):
        super().__init__(message or failure_class)
        self.failure_class = failure_class


@contextmanager
def contained_output(log_path: str | Path):
    """Redirect process-level stdout/stderr (including C++ and gmsh prints) into a log file."""
    sys.stdout.flush()
    sys.stderr.flush()
    saved = (os.dup(1), os.dup(2))
    with open(log_path, "ab") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved[0], 1)
            os.dup2(saved[1], 2)
            os.close(saved[0])
            os.close(saved[1])


@dataclass
class MemberTask:
    """Everything a worker process needs to run one member (picklable)."""

    member: str
    study_root: str
    adapter: str
    model_dir: str
    snapshot: dict
    realization: dict
    report_times: list
    observation: dict | None
    spec_hash: str
    input_hash: str
    binary_fingerprint: str
    stage_mode: str = "symlink"


def realization_hash(realization: dict) -> str:
    """sha256 of the canonical JSON of a realization (arrays included) for per-member provenance."""
    return sha256_text(canonical_json(jsonable(realization)))


def member_key(task: MemberTask) -> str:
    """Identity of a member result: inputs, code, adapter, realization and observation contract.

    The code enters by ``binary_fingerprint`` (``journal.member_fingerprint``: the compiled
    libraries and the Python-source state of the repositories of ``workflows``, the adapter and
    the model, and of the installed ``darts`` sources), so an edit of any of them changes the key,
    as do the files of the input snapshot. Compute settings, seeds and the study name are not part
    of it: a rerun of the study folder with a changed spec reuses the members whose simulation is
    unchanged.
    """
    parts = [task.adapter, task.input_hash, task.binary_fingerprint]
    parts += [realization_hash(task.realization), task.report_times, task.observation]
    return sha256_text(canonical_json(parts))


def run_member(task: MemberTask) -> dict:
    """Worker entry point: stage, build, apply, run, observe; write ``result.json``.

    The result holds the realization, the observed series, the solver statistics of the engine,
    the platform the member ran on and its ``member_key``.
    """
    from workflows.adapter import InputSnapshot, load_adapter

    workdir = Path(task.study_root) / "members" / task.member
    workdir.mkdir(parents=True, exist_ok=True)
    with contained_output(workdir / "member.log"):
        adapter = load_adapter(task.adapter, task.model_dir)
        paths = adapter.stage(InputSnapshot(**task.snapshot), workdir, task.stage_mode)
        model = adapter.build(paths, task.realization)
        adapter.apply(model, task.realization)
        adapter.run(model, task.report_times)
        observation = ObservationSpec(**task.observation) if task.observation else None
        observed = adapter.observe(model, observation)
        stats = getattr(getattr(model, "nonlinear_solver", None), "stats", None)
        engine_stats = {
            k: int(getattr(stats, k)) for k in ENGINE_STAT_FIELDS if hasattr(stats, k)
        }
    output_dir = workdir / "output"
    output_hashes = (
        {p.name: file_sha256(p) for p in sorted(output_dir.glob("*.h5"))}
        if output_dir.is_dir()
        else {}
    )
    result = {
        "member": task.member,
        "realization": task.realization,
        "observation": observed,
        "engine_stats": engine_stats,
        "output_hashes": output_hashes,
        "realization_hash": realization_hash(task.realization),
        "platform": os.environ.get("WORKFLOWS_PLATFORM", "cpu"),
        "member_key": member_key(task),
        "spec_hash": task.spec_hash,
        "input_hash": task.input_hash,
        "binary_fingerprint": task.binary_fingerprint,
    }
    atomic_write_json(workdir / "result.json", result)
    return result


def _worker_init(threads: int, platform: str) -> None:
    """Environment of a worker process: thread counts and the platform of its member."""
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(threads)
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ["WORKFLOWS_PLATFORM"] = platform  # read by the adapter's build()
    if platform == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU members must not open the GPU


def _die_with_parent() -> None:
    """On Linux a member is killed when the study process ends, however it ends: a killed ``run``
    leaves no simulation running that a second ``run`` would start again."""
    if sys.platform.startswith("linux"):
        import ctypes
        import signal

        ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def _isolated_task(fn, item, queue, threads: int, platform: str) -> None:
    """Child entry point: set the thread and platform environment before the simulator is imported."""
    _die_with_parent()
    _worker_init(threads, platform)
    # only the parent writes to the study's stdout
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)
    started = time.monotonic()
    try:
        payload = fn(item)
        status, error = "ok", None
    except MemberFailure as exc:
        payload, status, error = None, exc.failure_class, repr(exc)
    except BaseException as exc:  # noqa: BLE001 - report to the parent, which decides
        payload, status, error = None, "exception", repr(exc)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    queue.put(
        {
            "status": status,
            "payload": payload,
            "error": error,
            "cpu_s": usage.ru_utime + usage.ru_stime,
            "peak_rss_mb": usage.ru_maxrss / 1024.0,
            "child_wall_s": time.monotonic() - started,
        }
    )


def _hang_diagnostics(pid: int) -> list:
    """Best-effort /proc snapshot of a hung process's threads before it is killed."""
    lines = []
    try:
        task_dir = f"/proc/{pid}/task"
        for tid in sorted(os.listdir(task_dir)):
            with open(f"{task_dir}/{tid}/stat", encoding="utf-8") as handle:
                parts = handle.read().split()
            try:
                with open(f"{task_dir}/{tid}/wchan", encoding="utf-8") as handle:
                    wchan = handle.read().strip() or "-"
            except OSError:
                wchan = "?"
            lines.append(
                f"tid {tid}: state {parts[2]} cpu {int(parts[13]) + int(parts[14])} wchan {wchan}"
            )
    except OSError as exc:
        lines.append(f"diagnostics unavailable: {exc}")
    return lines


@dataclass
class Attempt:
    """One attempt of one item, as reported to the caller and to the journal."""

    index: int
    attempt: int
    status: str
    threads: int
    equivalent: bool
    wall_s: float
    cpu_s: float | None = None
    peak_rss_mb: float | None = None
    error: str | None = None
    payload: object = None
    diagnostics: list = field(default_factory=list)
    platform: str = "cpu"  # where the attempt ran: "gpu" or "cpu"


class SerialExecutor:
    """In-process execution for tests and debugging (no isolation, no walltime)."""

    def __init__(self, threads_per_member: int = 1):
        self.threads_per_member = threads_per_member

    def map(self, fn, items, on_attempt=None) -> list:
        results = []
        for index, item in enumerate(items):
            started = time.monotonic()
            try:
                payload, status, error = fn(item), "ok", None
            except MemberFailure as exc:
                payload, status, error = None, exc.failure_class, repr(exc)
            except Exception as exc:  # noqa: BLE001
                payload, status, error = None, "exception", repr(exc)
            attempt = Attempt(
                index,
                1,
                status,
                self.threads_per_member,
                True,
                time.monotonic() - started,
                error=error,
                payload=payload,
            )
            if on_attempt:
                on_attempt(attempt)
            results.append(attempt)
        return results


class IsolatedExecutor:
    """One fresh ``spawn`` process per item with a hard walltime, retries and accounting.

    ``map`` returns the final :class:`Attempt` per item (status ``"ok"`` or a failure class) and
    calls ``on_attempt`` for every attempt, including the ones that were retried.

    ``gpu_workers`` of the ``n_workers`` slots are GPU slots: a first attempt takes a free GPU slot,
    any other attempt runs on a CPU core. More than one GPU slot needs a running NVIDIA MPS daemon.
    """

    def __init__(
        self,
        n_workers: int | None = None,
        threads_per_member: int = 1,
        timeout_s: float = 1800.0,
        retries: int = 2,
        thread_bumps: tuple = THREAD_BUMPS,
        memory_per_member_gb: float | None = None,
        poll_s: float = 0.2,
        gpu_workers: int = 0,
    ):
        self.n_workers = n_workers or usable_workers(
            threads_per_member, memory_per_member_gb
        )
        self.threads_per_member = int(threads_per_member)
        self.timeout_s = float(timeout_s)
        self.retries = int(retries)
        self.thread_bumps = tuple(thread_bumps)
        self.poll_s = poll_s
        self.gpu_workers = gpu_workers

    def _threads_for(self, attempt: int) -> int:
        bump = self.thread_bumps[min(attempt - 1, len(self.thread_bumps) - 1)]
        return max(1, self.threads_per_member + bump)

    def map(self, fn, items, on_attempt=None) -> list:
        self._running: dict = {}
        try:
            return self._map(fn, items, on_attempt)
        finally:  # an interrupted study leaves no member running
            for process, *_ in self._running.values():
                process.kill()
                process.join(10)

    def _map(self, fn, items, on_attempt) -> list:
        import multiprocessing as mp

        if self.gpu_workers > 1:
            # several members share one GPU only through the MPS daemon
            ask = dict(input=b"get_server_list", capture_output=True)
            if subprocess.run(["nvidia-cuda-mps-control"], **ask).returncode:
                raise RuntimeError("gpu_workers > 1 needs a running NVIDIA MPS daemon")
        items = list(items)
        ctx = mp.get_context("spawn")
        final: list = [None] * len(items)
        attempts = [0] * len(items)
        platforms = ["cpu"] * len(items)
        pending = list(range(len(items)))
        running = self._running

        def launch(index: int) -> None:
            attempts[index] += 1
            threads = self._threads_for(attempts[index])
            # a retry goes to the CPU: one failed client can take the shared GPU server down
            on_gpu = sum(platforms[i] == "gpu" for i in running)
            gpu = attempts[index] == 1 and on_gpu < self.gpu_workers
            platform = platforms[index] = "gpu" if gpu else "cpu"
            queue = ctx.Queue(1)
            process = ctx.Process(
                target=_isolated_task, args=(fn, items[index], queue, threads, platform)
            )
            process.start()
            running[index] = (process, queue, threads, time.monotonic())

        def finish(index: int, status: str, wall: float, threads: int, **extra) -> None:
            record = Attempt(
                index=index,
                attempt=attempts[index],
                status=status,
                threads=threads,
                equivalent=(threads == self.threads_per_member),
                wall_s=wall,
                platform=platforms[index],
                **extra,
            )
            if on_attempt:
                on_attempt(record)
            if status == "ok" or attempts[index] > self.retries:
                final[index] = record
            else:
                launch(index)

        while pending or running:
            while pending and len(running) < self.n_workers:
                launch(pending.pop(0))
            time.sleep(self.poll_s)
            for index in list(running):
                process, queue, threads, started = running[index]
                wall = time.monotonic() - started
                if not queue.empty():
                    report = queue.get()
                    process.join(5)
                    del running[index]
                    finish(
                        index,
                        report["status"],
                        wall,
                        threads,
                        cpu_s=report["cpu_s"],
                        peak_rss_mb=report["peak_rss_mb"],
                        error=report["error"],
                        payload=report["payload"],
                    )
                elif not process.is_alive():
                    del running[index]
                    finish(
                        index,
                        "native_crash",
                        wall,
                        threads,
                        error=f"exit code {process.exitcode}",
                    )
                elif wall > self.timeout_s:
                    diagnostics = _hang_diagnostics(process.pid)
                    process.terminate()
                    process.join(10)
                    if process.is_alive():
                        process.kill()
                        process.join(10)
                    del running[index]
                    finish(
                        index,
                        "walltime",
                        wall,
                        threads,
                        error=f"killed after {wall:.0f}s",
                        diagnostics=diagnostics,
                    )
        return final


class Progress:
    """Progress lines on stderr (the command's JSON result is the last stdout line): one per tenth
    of the members, one after a minute without a line, and the first failure of each status."""

    def __init__(self, total: int):
        self.total, self.ok, self.failed, self.tenth = total, 0, 0, 1
        self.started = self.last = time.monotonic()
        self.statuses = set()

    def final(self, member: str, attempt: Attempt) -> None:
        if attempt.status == "ok":
            self.ok += 1
        else:
            self.failed += 1
        done, now, lines = self.ok + self.failed, time.monotonic(), []
        if attempt.status not in ("ok", *self.statuses):
            self.statuses.add(attempt.status)
            error = (attempt.error or "")[:300]
            lines.append(f"[run] {member} failed ({attempt.status}): {error}")
        if done * 10 >= self.tenth * self.total or now - self.last >= 60:
            while self.tenth * self.total <= done * 10:
                self.tenth += 1
            lines.append(
                f"[run] {done}/{self.total} members done "
                f"(ok {self.ok}, failed {self.failed}), {now - self.started:.0f} s"
            )
        for line in lines:
            print(line, file=sys.stderr, flush=True)
            self.last = now


def run_members(store: StudyStore, tasks: list, executor, resume: bool = True) -> list:
    """Run member tasks through ``executor`` and journal every attempt as a ``RunResult``.

    With ``resume`` (default), a task whose ``result.json`` carries the same ``member_key`` is not
    rerun: its payload is returned as a zero-cost attempt. A result with another key is removed.
    In a study without any result yet one member never tried before runs alone; if it fails, the
    other tasks are not run (status ``"not_run"``): a wrong spec or a broken model costs one
    member, not all. The Python sources are checked before and after the members run: when they
    differ from the ones in the tasks' ``binary_fingerprint`` (``journal.member_fingerprint``), no
    member runs, or the results of this call are removed, and ``RuntimeError`` is raised.
    """
    _check_sources(tasks)
    results = [None] * len(tasks)
    todo = []
    for index, task in enumerate(tasks):
        path = store.member_dir(task.member) / "result.json"
        payload = json.loads(path.read_text()) if resume and path.exists() else {}
        if payload.get("member_key") == member_key(task):
            results[index] = Attempt(
                index=index,
                attempt=0,
                status="ok",
                threads=0,
                equivalent=True,
                wall_s=0.0,
                payload=payload,
            )
        else:
            path.unlink(missing_ok=True)
            todo.append(index)
    if not todo:
        return results
    subset = [tasks[i] for i in todo]
    progress = Progress(len(subset))
    retries = getattr(executor, "retries", 0)

    def journal(attempt: Attempt) -> None:
        task = subset[attempt.index]
        payload = attempt.payload if isinstance(attempt.payload, dict) else {}
        store.append_member_event(
            RunResult(
                member=task.member,
                attempt=attempt.attempt,
                status=attempt.status,
                spec_hash=task.spec_hash,
                input_hash=task.input_hash,
                binary_fingerprint=task.binary_fingerprint,
                wall_s=attempt.wall_s,
                cpu_s=attempt.cpu_s,
                peak_rss_mb=attempt.peak_rss_mb,
                threads=attempt.threads,
                platform=attempt.platform,
                equivalent=attempt.equivalent,
                engine_stats=payload.get("engine_stats", {}),
                output_hashes=payload.get("output_hashes", {}),
                realization_hash=payload.get("realization_hash"),
            )
        )
        if attempt.status == "ok" or attempt.attempt > retries:
            progress.final(task.member, attempt)

    # the member that runs alone is one never tried: a failure of its own sample cannot block
    # the study, and every rerun after a systematic failure costs one new member
    tried = {e.get("member") for e in store.events() if e.get("stage") == "member"}
    probe = next((j for j, t in enumerate(subset) if t.member not in tried), None)
    first = (
        probe is not None
        and len(subset) > 1
        and not any(store.members_dir.glob("*/result.json"))
    )
    rest = [j for j in range(len(subset)) if j != probe]
    for batch in [[probe], rest] if first else [list(range(len(subset)))]:

        def shifted(attempt: Attempt, batch: list = batch) -> None:
            journal(replace(attempt, index=batch[attempt.index]))

        attempts = executor.map(
            run_member, [subset[j] for j in batch], on_attempt=shifted
        )
        for j, attempt in zip(batch, attempts, strict=True):
            results[todo[j]] = attempt
        if first and results[todo[probe]].status != "ok":
            for j in rest:
                results[todo[j]] = Attempt(
                    index=todo[j],
                    attempt=0,
                    status="not_run",
                    threads=0,
                    equivalent=True,
                    wall_s=0.0,
                    error="not run: the first member of the study failed",
                )
            break
    try:
        _check_sources(tasks)
    except RuntimeError:
        for j in todo:
            (store.member_dir(tasks[j].member) / "result.json").unlink(missing_ok=True)
        raise
    return results


def _check_sources(tasks: list) -> None:
    expected = tasks[0].binary_fingerprint.partition(";sources:")[2] if tasks else ""
    if expected and expected != "unknown":
        current = study_source_fingerprint(tasks[0].adapter, tasks[0].model_dir)
        if current != expected:
            raise RuntimeError(
                "the Python sources changed after the command started (source fingerprint "
                f"{expected[:12]} -> {current[:12]}); the members just run are discarded: run "
                "the command again on unchanged sources"
            )


def task_dict(task: MemberTask) -> dict:
    return asdict(task)
