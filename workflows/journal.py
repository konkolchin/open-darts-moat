"""Study directory layout, atomic manifests, the append-only journal and provenance capture."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

from workflows.spec import RunResult, StudySpec, canonical_json, sha256_text

JOURNAL_NAME = "journal.jsonl"
MANIFEST_NAME = "manifest.json"
SPEC_NAME = "study.json"
HARD_DEPENDENCIES = (
    "open-darts",
    "numpy",
    "scipy",
    "pandas",
    "h5py",
    "jsonschema",
    "dageo",
)
OPTIONAL_DEPENDENCIES = (
    "gstools",
    "CoolProp",
    "geomodpy",
    "open-darts-flash",
)  # recorded as None when absent


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: str | Path, payload: dict) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=1, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


class StudyStore:
    """One study directory: ``study.json``, ``manifest.json``, ``journal.jsonl``, ``members/<id>/``.

    The journal is append-only; every event gets a sequence number and a wall-clock stamp. The
    library process is the only writer during evaluation (design section 10); the sequence counter
    is kept in memory and seeded once from the file on open.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.members_dir = self.root / "members"
        self.members_dir.mkdir(parents=True, exist_ok=True)
        self._next_seq = self._count_events()

    @property
    def spec_path(self) -> Path:
        return self.root / SPEC_NAME

    @property
    def manifest_path(self) -> Path:
        return self.root / MANIFEST_NAME

    @property
    def journal_path(self) -> Path:
        return self.root / JOURNAL_NAME

    def member_dir(self, member_id: str) -> Path:
        path = self.members_dir / member_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def write_geometry(self, geometry: dict) -> None:
        """Cell centroids and well positions of the model (``geometry.json``), for maps."""
        payload = json.loads(json.dumps(geometry, default=lambda value: value.tolist()))
        atomic_write_json(self.root / "geometry.json", payload)

    def write_spec(self, spec: StudySpec) -> None:
        spec.dump(self.spec_path)

    def read_spec(self) -> StudySpec:
        return StudySpec.load(self.spec_path, rules=False)

    def write_manifest(self, manifest: dict) -> None:
        atomic_write_json(self.manifest_path, manifest)

    def read_manifest(self) -> dict:
        with open(self.manifest_path, encoding="utf-8") as handle:
            return json.load(handle)

    def append_event(self, event: dict) -> dict:
        """Append a stage-level event (single writer; see class docstring)."""
        record = dict(event)
        record["seq"] = self._next_seq
        record["ts"] = time.time()
        with open(self.journal_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        self._next_seq += 1
        return record

    def append_member_event(self, result: RunResult) -> dict:
        """Append one simulation attempt; the identity fields of ``RunResult`` are mandatory."""
        for name in ("member", "spec_hash", "input_hash", "binary_fingerprint"):
            if not getattr(result, name):
                raise ValueError(f"member event requires a non-empty {name}")
        return self.append_event({"stage": "member", **asdict(result)})

    def events(self) -> list:
        if not self.journal_path.exists():
            return []
        with open(self.journal_path, encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def _count_events(self) -> int:
        if not self.journal_path.exists():
            return 0
        with open(self.journal_path, encoding="utf-8") as handle:
            return sum(1 for line in handle if line.strip())


def git_output(repo: str | Path, *args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, FileNotFoundError, OSError):
        return None
    return result.stdout.strip()


def _git_bytes(repo: str | Path, *args: str, ok: tuple = (0,)) -> bytes | None:
    """Raw stdout of a git command, None without git, outside a repository or on another exit
    code."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, check=False
        )
    except OSError:
        return None
    return result.stdout if result.returncode in ok else None


def _source_path(item) -> Path | None:
    """A file or directory, or for a dotted module name its top-level package (or module file)."""
    path = Path(str(item))
    if path.exists():
        return path.resolve()
    try:
        found = importlib.util.find_spec(str(item).split(".")[0])
    except (ImportError, ValueError):
        return None
    if found is None:
        return None
    if found.submodule_search_locations:
        return Path(next(iter(found.submodule_search_locations))).resolve()
    return Path(found.origin).resolve() if found.origin else None


def _marked_root(path: Path) -> Path:
    """The nearest directory holding a ``.commit`` file (a checkout copied without ``.git``, as in
    the application image), else the path itself."""
    for parent in [path, *path.parents]:
        if (parent / ".commit").is_file():
            return parent
    return path


def _marked_commit(path: Path) -> str | None:
    marker = _marked_root(path) / ".commit"
    return (
        marker.read_text(encoding="utf-8").strip() or None if marker.is_file() else None
    )


def _repository_state(root: str) -> dict:
    """The commit of a git work tree, the blob ids of its ``*.py`` files whose content differs
    from it (tracked and untracked; ``deleted`` for removed ones) and the patch of those
    changes. Plumbing only: the index is not rewritten and git's diff configuration is ignored."""
    changed = _git_bytes(root, "diff-index", "--name-only", "-z", "HEAD", "--", "*.py")
    untracked = _git_bytes(
        root, "ls-files", "-z", "--others", "--exclude-standard", "--", "*.py"
    )
    names = sorted(
        {
            os.fsdecode(n)
            for n in ((changed or b"") + (untracked or b"")).split(b"\0")
            if n
        }
    )
    head, current = {}, {}
    if names:
        listing = _git_bytes(root, "ls-tree", "-z", "HEAD", "--", *names) or b""
        for line in filter(None, listing.split(b"\0")):
            meta, name = line.split(b"\t", 1)
            head[os.fsdecode(name)] = meta.split()[2].decode()
        present = [n for n in names if (Path(root) / n).is_file()]
        if present:
            blobs = _git_bytes(
                root, "--literal-pathspecs", "hash-object", "--", *present
            )
            current = dict(zip(present, (blobs or b"").decode().split(), strict=False))
    files = {}
    for name in names:
        blob = current.get(name, "deleted")
        if blob != head.get(name):
            files[name] = blob
    tracked = [n for n in files if n in head]
    patch = b""
    if tracked:
        patch = (
            _git_bytes(
                root,
                "--literal-pathspecs",
                "diff-index",
                "-p",
                "--binary",
                "--full-index",
                "HEAD",
                "--",
                *tracked,
            )
            or b""
        )
    for name in (n for n in files if n not in head):
        patch += (
            _git_bytes(
                root,
                "diff",
                "--no-index",
                "--binary",
                "--full-index",
                "--no-ext-diff",
                "--no-color",
                "--src-prefix=a/",
                "--dst-prefix=b/",
                "/dev/null",
                name,
                ok=(1,),
            )
            or b""
        )
    content = {}
    for line in filter(
        None, (_git_bytes(root, "ls-tree", "-r", "-z", "HEAD") or b"").split(b"\0")
    ):
        meta, name = line.split(b"\t", 1)
        if name.endswith(b".py"):
            content[os.fsdecode(name)] = meta.split()[2].decode()
    for name, blob in files.items():
        if blob == "deleted":
            content.pop(name, None)
        else:
            content[name] = blob
    return {
        "commit": git_output(root, "rev-parse", "HEAD"),
        "files": files,
        "patch": patch,
        "content": sha256_text(canonical_json(sorted(content.items()))),
    }


def _blob_id(path: Path) -> str:
    """git's object id of a file's content."""
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _copied_state(root: Path) -> dict:
    """A source outside git: the git object id of every ``*.py`` file under it, and the commit of
    its ``.commit`` file when it has one."""
    paths = sorted(root.rglob("*.py")) if root.is_dir() else [root]
    files = {
        str(f.relative_to(root)) if root.is_dir() else f.name: _blob_id(f)
        for f in paths
        if f.is_file()
    }
    return {
        "commit": _marked_commit(root),
        "files": files,
        "patch": b"",
        "content": sha256_text(canonical_json(sorted(files.items()))),
    }


def source_state(paths) -> dict:
    """Python-source state of what ``paths`` (files, directories or dotted module names) import
    from, and of the installed ``darts`` package. A path inside a git work tree with a commit
    stands for that repository: its commit, the content of its changed and untracked ``*.py``
    files and their patch. Any other path stands for its ``*.py`` files (from the nearest
    directory with a ``.commit`` file down). ``fingerprint`` hashes the content of every ``*.py``
    file of these sources (a repository's files at its commit with the working-tree changes), not
    commits or locations: an edit of a source changes it; a documentation edit or commit, a commit
    of unchanged sources or a move of the checkout does not."""
    roots, copies = set(), set()
    for item in paths:
        path = _source_path(item)
        if path is None:
            continue
        top = git_output(
            path if path.is_dir() else path.parent, "rev-parse", "--show-toplevel"
        )
        if top and git_output(top, "rev-parse", "--verify", "-q", "HEAD"):
            roots.add(top)
        else:
            copies.add(_marked_root(path))
    repos = {root: _repository_state(root) for root in sorted(roots)}
    repos.update({str(root): _copied_state(root) for root in sorted(copies)})
    darts_py = None
    if importlib.util.find_spec("darts") is not None:
        import darts

        base = Path(darts.__file__).parent
        darts_py = sha256_text(
            "".join(
                f"{f.relative_to(base)}:{file_sha256(f)};"
                for f in sorted(base.rglob("*.py"))
            )
        )
    fingerprint = sha256_text(
        canonical_json(
            {
                "sources": sorted(s["content"] for s in repos.values()),
                "darts_py": darts_py,
            }
        )
    )
    return {"repos": repos, "darts_py_sha256": darts_py, "fingerprint": fingerprint}


def study_source_fingerprint(adapter: str, model_dir: str) -> str:
    """The ``source_fingerprint`` that ``provenance(sources=(adapter, model_dir))`` records."""
    workflows_root = Path(__file__).resolve().parents[1]
    return source_state([workflows_root, adapter, model_dir])["fingerprint"]


def member_fingerprint(prov: dict) -> str:
    """What a member result depends on besides its inputs, realization and observation contract:
    the compiled libraries and the Python sources (``provenance``)."""
    engine = prov.get("engine_fingerprint") or "unknown"
    return f"{engine};sources:{prov.get('source_fingerprint') or 'unknown'}"


def _compiled(package_dir: Path, prefix: str = "") -> list:
    libs = sorted(package_dir.rglob("*.so")) + sorted(package_dir.rglob("*.pyd"))
    return [f"{prefix}{lib.name}:{file_sha256(lib)}" for lib in libs]


def engine_fingerprint() -> str | None:
    """SHA-256 of the compiled open-DARTS libraries, and of open-darts-flash's (``dartsflash/`` prefix) when it
    is importable, or ``None`` when darts is not importable."""
    try:
        import darts
    except ImportError:
        return None
    parts = _compiled(Path(darts.__file__).parent)
    if not parts:
        return None
    try:
        import dartsflash

        parts += _compiled(Path(dartsflash.__file__).parent, "dartsflash/")
    except ImportError:
        pass
    return ";".join(parts)


def dependency_lock() -> dict:
    """Installed versions of the hard dependencies and of every package in ``requirements.txt``.

    Absent packages are recorded as ``None`` so the lock still identifies the environment.
    """
    from importlib import metadata

    names = list(HARD_DEPENDENCIES) + list(OPTIONAL_DEPENDENCIES)
    requirements = Path(__file__).with_name("requirements.txt")
    if requirements.exists():
        for line in requirements.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                names.append(line.split(">=")[0].split("==")[0].strip())
    lock = {"python": sys.version.split()[0]}
    for name in names:
        try:
            lock[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            lock[name] = None
    return lock


def provenance(
    repo: str | Path | None = None, sources=(), patch_dir: str | Path | None = None
) -> dict:
    """Provenance record used by manifests and by ``StudySpec.truth_generation_hash``.

    ``sources`` (the adapter module and the model directory of a study) add their repositories to
    the source state of the ``workflows`` repository; with ``patch_dir`` (one per command) the
    uncommitted ``*.py`` changes of each repository are written there as ``<repository>.patch``
    and older patches there are removed, so the source of a study can be replayed from the
    commits and the patches.
    """
    repo = Path(repo) if repo else Path(__file__).resolve().parents[1]
    status = git_output(repo, "status", "--porcelain")
    state = source_state([repo, *sources])
    if patch_dir is not None:
        patch_dir = Path(patch_dir)
        for stale in patch_dir.glob("*.patch"):
            stale.unlink()
    records, names = {}, set()
    for root, item in state["repos"].items():
        record = {
            "commit": item["commit"],
            "files": item["files"],
            "patch_sha256": hashlib.sha256(item["patch"]).hexdigest(),
            "patch_bytes": len(item["patch"]),
        }
        if patch_dir is not None and item["patch"]:
            name = Path(root).name
            while name in names:
                name += "_"
            names.add(name)
            patch_dir.mkdir(parents=True, exist_ok=True)
            tmp = patch_dir / f".{name}.patch.tmp"
            tmp.write_bytes(item["patch"])
            os.replace(tmp, patch_dir / f"{name}.patch")
            record["patch_file"] = f"{name}.patch"
        records[root] = record
    return {
        "code_revision": git_output(repo, "rev-parse", "HEAD") or _marked_commit(repo),
        "code_dirty_paths": status.count("\n") + 1 if status else 0,
        "source_states": records,
        "darts_py_sha256": state["darts_py_sha256"],
        "source_fingerprint": state["fingerprint"],
        "engine_fingerprint": engine_fingerprint(),
        "dependency_lock": dependency_lock(),
        "platform": platform.platform(),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "affinity_cores": len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
    }
