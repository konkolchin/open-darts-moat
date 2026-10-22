import importlib.util
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from workflows.journal import (
    StudyStore,
    atomic_write_json,
    dependency_lock,
    file_sha256,
    member_fingerprint,
    provenance,
    source_state,
)
from workflows.spec import ModelRef, ParameterSpec, RunResult, StudySpec


def make_result(member: str, status: str = "ok", **kwargs) -> RunResult:
    base = dict(
        member=member,
        attempt=1,
        status=status,
        spec_hash="s",
        input_hash="i",
        binary_fingerprint="b",
    )
    base.update(kwargs)
    return RunResult(**base)


class StudyStoreTests(unittest.TestCase):
    def test_layout_journal_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StudyStore(Path(tmp) / "study")
            spec = StudySpec(
                name="s",
                workflow="ensemble",
                model=ModelRef(model_dir="m", adapter="a"),
                parameters=[ParameterSpec(name="p", family="ScalarParam")],
                seed_root=1,
                design={"method": "lhs", "n": 2},
            )
            store.write_spec(spec)
            self.assertEqual(store.read_spec(), spec)
            store.write_manifest({"workflow_run_hash": spec.workflow_run_hash()})
            self.assertIn("workflow_run_hash", store.read_manifest())
            self.assertFalse(
                store.manifest_path.with_name("manifest.json.tmp").exists()
            )
            store.append_member_event(make_result("m0"))
            store.append_member_event(make_result("m1", status="timestep_failure"))
            store.append_member_event(
                make_result("m1", attempt=2, threads=2, equivalent=False)
            )
            events = store.events()
            self.assertEqual([e["seq"] for e in events], [0, 1, 2])
            self.assertTrue(all("ts" in e for e in events))
            self.assertFalse(events[-1]["equivalent"])
            self.assertTrue(store.member_dir("m0").is_dir())
            reopened = StudyStore(store.root)
            reopened.append_event({"stage": "done"})
            self.assertEqual(reopened.events()[-1]["seq"], 3)

    def test_member_events_require_identity_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = StudyStore(tmp)
            with self.assertRaises(ValueError):
                store.append_member_event(make_result("m1", spec_hash=""))
            self.assertEqual(store.events(), [])

    def test_atomic_write_and_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "x.json"
            atomic_write_json(path, {"b": 1, "a": 2})
            text = path.read_text()
            self.assertLess(text.index('"a"'), text.index('"b"'))
            self.assertEqual(len(file_sha256(path)), 64)

    def test_provenance_and_dependency_lock(self):
        record = provenance()
        for key in (
            "code_revision",
            "engine_fingerprint",
            "dependency_lock",
            "platform",
        ):
            self.assertIn(key, record)
        lock = dependency_lock()
        for name in (
            "python",
            "numpy",
            "scipy",
            "jsonschema",
            "h5py",
            "dageo",
            "gstools",
            "open-darts-flash",
        ):
            self.assertIn(name, lock)
        self.assertIsNotNone(lock["numpy"])
        self.assertIn("source_fingerprint", record)
        self.assertIn(record["source_fingerprint"], member_fingerprint(record))
        # the libraries of open-darts-flash are part of the engine
        if importlib.util.find_spec("dartsflash") is not None:
            self.assertIn("dartsflash/", record["engine_fingerprint"])

    @unittest.skipIf(shutil.which("git") is None, "git not installed")
    def test_source_state_follows_python_edits_and_keeps_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "app"
            repo.mkdir()

            def git(*args):
                subprocess.run(
                    ["git", "-C", str(repo), *args], check=True, capture_output=True
                )

            git("init", "-q")
            (repo / "model.py").write_text("RATE = 1\n")
            (repo / "README.md").write_text("notes\n")
            git("add", ".")
            git(
                "-c",
                "user.email=t@t",
                "-c",
                "user.name=t",
                "commit",
                "-q",
                "-m",
                "init",
            )
            clean = source_state([repo])["fingerprint"]
            (repo / "README.md").write_text("other notes\n")
            self.assertEqual(source_state([repo])["fingerprint"], clean)  # not a source
            os.utime(repo / "model.py", (1, 1))  # a new time stamp is no edit
            self.assertEqual(source_state([repo])["fingerprint"], clean)
            (repo / "model.py").write_text("RATE = 2\n")
            edited = source_state([repo])["fingerprint"]
            self.assertNotEqual(edited, clean)
            (repo / "extra.py").write_bytes(b"# \xb0C, not UTF-8\nX = 1\n")  # untracked
            state = source_state([repo])
            self.assertNotEqual(state["fingerprint"], edited)
            patch = next(iter(state["repos"].values()))["patch"]
            self.assertIn(b"RATE = 2", patch)
            self.assertIn(b"\xb0C", patch)
            # the same sources elsewhere: the same fingerprint
            moved = Path(tmp) / "moved"
            shutil.copytree(repo, moved)
            self.assertEqual(source_state([moved])["fingerprint"], state["fingerprint"])
            prov_dir = Path(tmp) / "prov"
            record = provenance(sources=[repo], patch_dir=prov_dir)
            self.assertTrue((prov_dir / "app.patch").exists())
            entry = record["source_states"][str(repo.resolve())]
            self.assertEqual(entry["patch_file"], "app.patch")
            self.assertEqual(set(entry["files"]), {"model.py", "extra.py"})
            before = source_state([repo])["fingerprint"]
            git("add", ".")
            git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "2")
            provenance(sources=[repo], patch_dir=prov_dir)
            self.assertFalse((prov_dir / "app.patch").exists())  # nothing uncommitted
            # a commit of the same sources, or of documentation only, keeps the fingerprint
            self.assertEqual(source_state([repo])["fingerprint"], before)
            (repo / "README.md").write_text("more notes\n")
            git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-am", "3")
            self.assertEqual(source_state([repo])["fingerprint"], before)

    def test_source_state_of_a_copy_without_git(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / "opt" / "app"
            (copy / "pkg").mkdir(parents=True)
            (copy / ".commit").write_text("abc123\n")
            (copy / "pkg" / "model.py").write_text("RATE = 1\n")
            (copy / "notes.md").write_text("notes\n")
            state = source_state([copy / "pkg"])
            self.assertEqual(list(state["repos"]), [str(copy.resolve())])
            self.assertEqual(state["repos"][str(copy.resolve())]["commit"], "abc123")
            (copy / "notes.md").write_text("other\n")
            self.assertEqual(
                source_state([copy / "pkg"])["fingerprint"], state["fingerprint"]
            )
            (copy / "pkg" / "model.py").write_text("RATE = 2\n")
            self.assertNotEqual(
                source_state([copy / "pkg"])["fingerprint"], state["fingerprint"]
            )


if __name__ == "__main__":
    unittest.main()
