import os
import tempfile
import time
import unittest
from pathlib import Path

from workflows.executor import Attempt, IsolatedExecutor, MemberFailure, SerialExecutor
from workflows.journal import StudyStore


def ok_task(item):
    return {"value": item * 2, "threads": os.environ.get("OMP_NUM_THREADS")}


def slot_task(item):
    started = time.time()
    time.sleep(0.3)
    names = ("WORKFLOWS_PLATFORM", "CUDA_VISIBLE_DEVICES")
    return {"t": (started, time.time()), **{k: os.environ.get(k) for k in names}}


def flaky_task(item):
    # fails on the first two attempts (marker file counts attempts), succeeds afterwards
    marker = Path(item)
    count = int(marker.read_text()) + 1 if marker.exists() else 1
    marker.write_text(str(count))
    if count < 3:
        raise MemberFailure("timestep_failure", f"attempt {count}")
    return {"attempts": count}


def hang_task(item):
    while True:
        time.sleep(0.1)


def crash_task(item):
    os._exit(3)


def ok_or_hang_task(item):
    return ok_task(item) if item else hang_task(item)


class SerialExecutorTests(unittest.TestCase):
    def test_serial_reports_status_and_payload(self):
        seen = []
        results = SerialExecutor().map(ok_task, [1, 2], on_attempt=seen.append)
        self.assertEqual([r.status for r in results], ["ok", "ok"])
        self.assertEqual(results[1].payload["value"], 4)
        self.assertEqual(len(seen), 2)
        failed = SerialExecutor().map(flaky_task, [str(Path(tempfile.mkdtemp()) / "m")])
        self.assertEqual(failed[0].status, "timestep_failure")


class IsolatedExecutorTests(unittest.TestCase):
    def test_ok_sets_thread_environment_and_accounting(self):
        executor = IsolatedExecutor(
            n_workers=2, threads_per_member=1, timeout_s=30, retries=0
        )
        results = executor.map(ok_task, [1, 2, 3])
        self.assertEqual([r.status for r in results], ["ok"] * 3)
        self.assertEqual([r.payload["value"] for r in results], [2, 4, 6])
        self.assertEqual(results[0].payload["threads"], "1")
        self.assertTrue(
            all(
                r.cpu_s is not None and r.peak_rss_mb > 0 and r.equivalent
                for r in results
            )
        )

    def test_gpu_slots_and_hidden_gpu_on_cpu_members(self):
        import unittest.mock as mock

        executor = IsolatedExecutor(n_workers=4, gpu_workers=2, retries=0)
        with (
            mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "keep"}),
            mock.patch("workflows.executor.subprocess.run") as mps,
        ):
            mps.return_value.returncode = 1  # no MPS daemon answers
            self.assertRaises(RuntimeError, executor.map, slot_task, range(8))
            mps.return_value.returncode = 0
            results = executor.map(slot_task, range(8))
        gpu = [r.payload for r in results if r.platform == "gpu"]
        cpu = [r.payload for r in results if r.platform == "cpu"]
        self.assertTrue(len(gpu) > 2 and cpu)  # a finished member frees its GPU slot
        self.assertTrue(all(p["WORKFLOWS_PLATFORM"] == "gpu" for p in gpu))
        self.assertTrue(all(p["CUDA_VISIBLE_DEVICES"] == "keep" for p in gpu))
        self.assertTrue(all(p["CUDA_VISIBLE_DEVICES"] == "" for p in cpu))
        active = [sum(q["t"][0] <= p["t"][0] < q["t"][1] for q in gpu) for p in gpu]
        self.assertEqual(max(active), 2)  # both GPU slots are used, never a third

    def test_retries_get_distinct_attempts_and_thread_bumps(self):
        with tempfile.TemporaryDirectory() as tmp:
            executor = IsolatedExecutor(
                gpu_workers=1, timeout_s=30, retries=2, thread_bumps=(0, 0, 2)
            )
            seen = []
            results = executor.map(
                flaky_task, [str(Path(tmp) / "marker")], on_attempt=seen.append
            )
            self.assertEqual([a.attempt for a in seen], [1, 2, 3])
            self.assertEqual(
                [a.status for a in seen], ["timestep_failure", "timestep_failure", "ok"]
            )
            self.assertEqual([a.threads for a in seen], [1, 1, 3])
            self.assertEqual([a.platform for a in seen], ["gpu", "cpu", "cpu"])
            self.assertEqual([a.equivalent for a in seen], [True, True, False])
            self.assertEqual(results[0].status, "ok")
            self.assertFalse(results[0].equivalent)

    def test_walltime_kill_and_crash_are_recorded_not_raised(self):
        executor = IsolatedExecutor(n_workers=2, timeout_s=1.0, retries=1, poll_s=0.1)
        started = time.monotonic()
        results = executor.map(hang_task, [0])
        self.assertLess(time.monotonic() - started, 20)
        self.assertEqual(results[0].status, "walltime")
        self.assertEqual(results[0].attempt, 2)
        self.assertTrue(results[0].error.startswith("killed"))
        crashed = IsolatedExecutor(n_workers=1, timeout_s=10, retries=0).map(
            crash_task, [0]
        )
        self.assertEqual(crashed[0].status, "native_crash")
        self.assertIn("3", crashed[0].error)

    def test_an_interrupted_map_leaves_no_member_running(self):
        import multiprocessing

        def interrupt(attempt):
            raise KeyboardInterrupt

        executor = IsolatedExecutor(n_workers=2, retries=0, timeout_s=60.0, poll_s=0.05)
        with self.assertRaises(KeyboardInterrupt):
            executor.map(ok_or_hang_task, [1, 0], on_attempt=interrupt)
        self.assertEqual(multiprocessing.active_children(), [])

    def test_attempt_record_is_journal_ready(self):
        record = Attempt(
            index=0, attempt=1, status="ok", threads=1, equivalent=True, wall_s=0.1
        )
        self.assertIsNone(record.cpu_s)
        with tempfile.TemporaryDirectory() as tmp:
            StudyStore(tmp)


class RealizationHashTests(unittest.TestCase):
    def test_hash_changes_with_realization(self):
        import numpy as np

        from workflows.executor import realization_hash

        a = realization_hash({"permx": np.array([1.0, 2.0]), "tm": 1.5})
        b = realization_hash({"permx": np.array([1.0, 2.0]), "tm": 1.5})
        c = realization_hash({"permx": np.array([1.0, 2.001]), "tm": 1.5})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class ResumeTests(unittest.TestCase):
    def test_members_are_reused_when_the_member_key_matches(self):
        import json as _json
        import tempfile
        import unittest.mock as mock
        from dataclasses import replace
        from pathlib import Path

        from workflows.executor import (
            MemberTask,
            SerialExecutor,
            member_key,
            run_members,
        )
        from workflows.journal import StudyStore

        def fake_run_member(task):
            payload = {
                "member": task.member,
                "member_key": member_key(task),
                "observation": {"values": {}},
                "engine_stats": {},
                "output_hashes": {},
            }
            path = Path(task.study_root) / "members" / task.member / "result.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_json.dumps(payload))
            return payload

        def task(name, realization=None):
            return MemberTask(
                member=name,
                study_root=str(root),
                adapter="a",
                model_dir=".",
                snapshot={"root": ".", "files": {}},
                realization=realization or {},
                report_times=[1.0],
                observation={},
                spec_hash="s",
                input_hash="i",
                binary_fingerprint="b",
            )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            store = StudyStore(root)
            with mock.patch("workflows.executor.run_member", fake_run_member):
                first = run_members(store, [task("m0"), task("m1")], SerialExecutor())
                self.assertEqual([r.status for r in first], ["ok", "ok"])
                self.assertEqual(store.events()[0]["platform"], "cpu")
                n_events = len(
                    [e for e in store.events() if e.get("stage") == "member"]
                )
                second = run_members(
                    store, [task("m0"), task("m1"), task("m2")], SerialExecutor()
                )
                self.assertEqual([r.attempt for r in second], [0, 0, 1])
                self.assertEqual(second[0].payload["member"], "m0")
                n_after = len([e for e in store.events() if e.get("stage") == "member"])
                self.assertEqual(n_after - n_events, 1)  # only m2 ran
                changed = run_members(
                    store, [task("m0", {"permx": [2.0]})], SerialExecutor()
                )
                self.assertEqual(changed[0].attempt, 1)  # other realization: rerun
                fresh = run_members(store, [task("m1")], SerialExecutor(), resume=False)
                self.assertEqual(fresh[0].attempt, 1)
            changes = dict(adapter="x", input_hash="x", binary_fingerprint="x")
            changes |= dict(report_times=[2.0], observation={"wells": ["P"]})
            for name, value in changes.items():
                other = replace(task("m0"), **{name: value})
                self.assertNotEqual(member_key(other), member_key(task("m0")))
            with mock.patch("workflows.executor.run_member", side_effect=OSError):
                run_members(store, [task("m1", {"a": 1})], SerialExecutor())
            self.assertFalse((root / "members/m1/result.json").exists())

    def test_a_source_edit_during_the_members_discards_them(self):
        import json as _json
        import tempfile
        import unittest.mock as mock
        from pathlib import Path

        from workflows.executor import (
            MemberTask,
            SerialExecutor,
            member_key,
            run_members,
        )
        from workflows.journal import StudyStore, study_source_fingerprint

        with tempfile.TemporaryDirectory() as tmp:
            model_dir = Path(tmp) / "model"
            model_dir.mkdir()
            (model_dir / "model.py").write_text("RATE = 1\n")
            adapter = "workflows.tests.toy_adapter"
            sources = study_source_fingerprint(adapter, str(model_dir))
            root = Path(tmp) / "study"
            store = StudyStore(root)

            def task(name, fingerprint):
                return MemberTask(
                    member=name,
                    study_root=str(root),
                    adapter=adapter,
                    model_dir=str(model_dir),
                    snapshot={"root": ".", "files": {}},
                    realization={},
                    report_times=[1.0],
                    observation={},
                    spec_hash="s",
                    input_hash="i",
                    binary_fingerprint=f"engine;sources:{fingerprint}",
                )

            def fake_run_member(task, edit=False):
                if edit:
                    (model_dir / "model.py").write_text("RATE = 2\n")
                path = Path(task.study_root) / "members" / task.member / "result.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(_json.dumps({"member_key": member_key(task)}))
                return {"member_key": member_key(task)}

            with mock.patch("workflows.executor.run_member", fake_run_member):
                ok = run_members(store, [task("m0", sources)], SerialExecutor())
                self.assertEqual(ok[0].status, "ok")
                with self.assertRaises(RuntimeError):  # sources differ before the start
                    run_members(store, [task("m1", "other")], SerialExecutor())
                self.assertFalse((root / "members/m1/result.json").exists())
            with mock.patch(
                "workflows.executor.run_member",
                lambda t: fake_run_member(t, edit=True),
            ):
                with self.assertRaises(RuntimeError):  # edited while m2 ran
                    run_members(store, [task("m2", sources)], SerialExecutor())
            self.assertFalse((root / "members/m2/result.json").exists())
            self.assertTrue((root / "members/m0/result.json").exists())

    def test_first_member_of_a_new_study_runs_alone(self):
        import io
        import tempfile
        import unittest.mock as mock
        from contextlib import redirect_stderr
        from pathlib import Path

        from workflows.executor import MemberTask, SerialExecutor, run_members
        from workflows.journal import StudyStore

        def task(name):
            return MemberTask(
                member=name,
                study_root=str(root),
                adapter="a",
                model_dir=".",
                snapshot={"root": ".", "files": {}},
                realization={},
                report_times=[1.0],
                observation={},
                spec_hash="s",
                input_hash="i",
                binary_fingerprint="b",
            )

        def broken(task):
            raise KeyError("unknown realization keys ['value']")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "study"
            store = StudyStore(root)
            err = io.StringIO()
            tasks = [task("m0"), task("m1"), task("m2")]
            with mock.patch("workflows.executor.run_member", broken):
                with redirect_stderr(err):
                    results = run_members(store, tasks, SerialExecutor())
                attempted = [e["member"] for e in store.events()]
                # a rerun tries a member never tried before: one bad sample blocks nothing
                with redirect_stderr(io.StringIO()):
                    again = run_members(store, tasks, SerialExecutor())
            retried = [e["member"] for e in store.events()]
        self.assertEqual(
            [r.status for r in results], ["exception", "not_run", "not_run"]
        )
        self.assertEqual(attempted, ["m0"])
        self.assertIn("[run] m0 failed (exception)", err.getvalue())
        self.assertEqual([r.status for r in again], ["not_run", "exception", "not_run"])
        self.assertEqual(retried, ["m0", "m1"])


if __name__ == "__main__":
    unittest.main()
