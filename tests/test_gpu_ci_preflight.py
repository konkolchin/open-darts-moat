"""
GPU CI preflight (helper_scripts/gpu_ci_preflight.py): a job with --claim keeps its
GPU to itself, other jobs honour the claim without writing anything. No GPU needed.

Run:  python -m pytest tests/test_gpu_ci_preflight.py -q
"""

import importlib.util
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="CI GPU runners are Linux"
)

_SCRIPT = Path(__file__).resolve().parents[1] / "helper_scripts" / "gpu_ci_preflight.py"
_spec = importlib.util.spec_from_file_location("gpu_ci_preflight", _SCRIPT)
preflight = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = preflight  # dataclasses resolve annotations through it
_spec.loader.exec_module(preflight)

UUIDS = [f"GPU-{index}0000000-0000-0000-0000-000000000000" for index in range(4)]


def _summaries():
    """Four idle 32 GiB GPUs."""
    summaries = []
    for index, uuid in enumerate(UUIDS):
        summary = preflight.GpuSummary(index=index, uuid=uuid)
        summary.add(preflight.GpuSample(index, uuid, 0.0, 0, 32768))
        summaries.append(summary)
    return summaries


def _job():
    """A process group standing in for a running CI job step."""
    return subprocess.Popen(["sleep", "60"], start_new_session=True)


def _end(job):
    os.killpg(job.pid, signal.SIGKILL)
    job.wait()


def test_claimed_gpus_are_avoided_however_idle():
    assert preflight.select_gpu(_summaries(), "", 4096).index == 0
    assert preflight.select_gpu(_summaries(), "", 4096, {0, 1}).index == 2
    assert preflight.select_gpu(_summaries(), "", 4096, {0, 1, 2, 3}).index == 0


def test_claim_lives_with_the_job_and_readers_never_write(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "CLAIM_DIR", tmp_path)
    assert preflight.claimed_gpus() == set()  # no claim directory: nothing to honour
    job = _job()
    claim = tmp_path / f"{UUIDS[1]}.{job.pid}"
    claim.touch()
    assert preflight.claimed_gpus() == {UUIDS[1]}
    _end(job)
    assert preflight.claimed_gpus() == set() and claim.exists()  # a reader keeps it
    assert preflight.claimed_gpus(prune=True) == set() and not claim.exists()


def test_claimant_moves_once_another_job_starts_on_its_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(preflight, "CLAIM_DIR", tmp_path)
    monkeypatch.setattr(preflight, "compute_apps", lambda: [(UUIDS[0], 4242)])
    summaries = _summaries()
    kept = preflight.claim_gpu(summaries, summaries[0], set(), 4096, {4242}, 0.01)
    assert kept.index == 0  # the process was there before the decision
    moved = preflight.claim_gpu(summaries, summaries[0], {1}, 4096, set(), 0.01)
    assert moved.index == 2
    assert [p.name for p in tmp_path.iterdir()] == [f"{UUIDS[2]}.{os.getpgrp()}"]


def _preflight(tmp_path, name, claim):
    """Run the script in a new process group that outlives it, like a CI job step."""
    bin_dir = tmp_path / "bin"
    if not bin_dir.exists():  # an nvidia-smi reporting four idle GPUs, no processes
        bin_dir.mkdir()
        rows = "\\n".join(f"{i}, {uuid}, 0, 0, 32768" for i, uuid in enumerate(UUIDS))
        (bin_dir / "nvidia-smi").write_text(
            f'#!/bin/sh\ncase "$1" in --query-gpu=*) printf "{rows}\\n" ;; esac\n'
        )
        (bin_dir / "nvidia-smi").chmod(0o755)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("CUDA_VISIBLE_DEVICES", "GPU_DEVICE")
    }
    env.update(
        PATH=f"{bin_dir}:{env['PATH']}",
        DARTS_GPU_CLAIM="1" if claim else "0",
        DARTS_GPU_CLAIM_DIR=str(tmp_path / "claims"),
    )
    env_file = tmp_path / f"{name}.env"
    command = (
        f'"{sys.executable}" "{_SCRIPT}" --env-file "{env_file}" --samples 1 '
        "--interval 0 --claim-settle 0 && touch done && exec sleep 60"
    )
    job = subprocess.Popen(
        ["/bin/sh", "-c", command],
        env=env,
        cwd=tmp_path,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
    )
    for _ in range(300):
        if (tmp_path / "done").exists() or job.poll() is not None:
            break
        subprocess.run(["sleep", "0.05"])
    (tmp_path / "done").unlink()
    return job, env_file.read_text()


def test_end_to_end_benchmark_and_ordinary_jobs(tmp_path):
    bench, env_bench = _preflight(tmp_path, "bench", claim=True)
    try:
        ordinary, env_ordinary = _preflight(tmp_path, "ordinary", claim=False)
        _end(ordinary)
        assert "CUDA_VISIBLE_DEVICES=0" in env_bench
        assert "CUDA_VISIBLE_DEVICES=1" in env_ordinary  # honours the claim
        assert len(list((tmp_path / "claims").iterdir())) == 1  # and writes none
    finally:
        _end(bench)
    later, env_later = _preflight(tmp_path, "later", claim=False)
    _end(later)
    assert "CUDA_VISIBLE_DEVICES=0" in env_later  # the benchmark job has ended
