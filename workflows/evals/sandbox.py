"""Sandbox mount manifest for the evaluated agent (design section 10).

The repository and the conda environment are mounted read-only; the hidden truth and scorer
paths are masked after the repository bind, and so is ``.git`` unless ``git`` is set, because the
truths are in the git history; one per-run directory is writable; a scratch HOME carries a
read-only bind of the CLI credentials. The NVIDIA devices of the host are visible, so members may
run on the GPU (the caller binds an MPS pipe directory). Two backends mount the same manifest: ``bwrap``,
and ``apptainer`` where the host refuses ``bwrap`` an unprivileged user namespace (Ubuntu 24.04
does unless an AppArmor profile allows it; Apptainer installs one). Neither filters egress, so
outbound network stays shared and is recorded as unrestricted. Both pass the caller's
environment on, except the names in ``unset``, so an API key reaches the agent without appearing
on a command line.
"""

from __future__ import annotations

import functools
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MASKED_RELATIVE = (
    "workflows/evals/truth",
    "workflows/evals/scorer.py",
    "workflows/evals/cases",
)
# host /etc entries in the Apptainer root; Apptainer writes passwd, group, hosts and resolv.conf
APPTAINER_ETC = (
    "ssl",
    "ca-certificates",
    "ld.so.cache",
    "ld.so.conf",
    "ld.so.conf.d",
    "nsswitch.conf",
    "alternatives",
)


@dataclass
class SandboxSpec:
    run_dir: Path
    repo: Path = REPO
    env_prefix: Path = Path(sys.prefix)  # the environment of the controller's Python
    masked: tuple = MASKED_RELATIVE
    credentials: Path | None = Path.home() / ".claude" / ".credentials.json"
    extra_ro: tuple = ("/usr", "/lib", "/lib64", "/bin", "/etc", "/opt")
    home_files: dict = field(
        default_factory=dict
    )  # relative path inside scratch HOME -> content
    extra_binds: tuple = ()  # read-write (path, path) binds, e.g. the broker socket dir
    extra_ro_binds: tuple = ()  # read-only (path, path) binds, e.g. tool prefixes
    chdir: Path | None = None  # working directory inside the sandbox (default: run_dir)
    home_ro_binds: tuple = ()  # (source path, path relative to the scratch HOME), read-only
    backend: str | None = None  # "bwrap" or "apptainer"; None: ``backend()``
    git: bool = (
        False  # git directory read-only, for studies run inside (no hidden truth)
    )
    unset: tuple = ()  # names of the caller's environment the agent does not inherit

    @property
    def home(self) -> Path:
        """The scratch HOME of the agent."""
        return Path(self.run_dir).resolve() / "home"

    def masks(self) -> tuple:
        """Masked paths relative to the repository."""
        return self.masked if self.git else (*self.masked, ".git")

    def mounts(self) -> list:
        """The manifest in mount order: ``(mode, source, target)`` with mode ``ro``, ``rw`` or
        ``mask`` (an empty directory or file over ``target``; no source)."""
        run_dir, home = Path(self.run_dir).resolve(), self.home
        mounts = [("ro", Path(p), Path(p)) for p in self.extra_ro if Path(p).exists()]
        mounts.append(("ro", self.repo, self.repo))
        dot_git = self.repo / ".git"
        if self.git and dot_git.is_file():  # a worktree: the git directory is elsewhere
            gitdir = dot_git.read_text().split("gitdir:", 1)[1].strip()
            common = (self.repo / gitdir).resolve().parents[1]
            mounts.append(("ro", common, common))
        if not str(self.env_prefix).startswith(str(self.repo)):
            mounts.append(("ro", Path(self.env_prefix), Path(self.env_prefix)))
        for rel in self.masks():
            if (self.repo / rel).exists():
                mounts.append(("mask", None, self.repo / rel))
        mounts.append(("rw", run_dir, run_dir))
        mounts += [("rw", Path(p), Path(p)) for p in self.extra_binds]
        mounts += [
            ("ro", Path(p), Path(p)) for p in self.extra_ro_binds if Path(p).exists()
        ]
        files = (
            [(self.credentials, f".claude/{Path(self.credentials).name}")]
            if self.credentials
            else []
        )
        for source, rel in files + list(self.home_ro_binds):
            if Path(source).exists():
                (home / rel).parent.mkdir(parents=True, exist_ok=True)
                (home / rel).touch()  # Apptainer binds a file only onto an existing one
                mounts.append(("ro", Path(source), home / rel))
        return mounts

    def command(self, argv: list, env: dict | None = None) -> list:
        """Full sandbox argument list wrapping ``argv``."""
        run_dir, home = Path(self.run_dir).resolve(), self.home
        (home / ".claude").mkdir(parents=True, exist_ok=True)
        for rel, content in self.home_files.items():
            path = home / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        chdir = str(self.chdir or run_dir)
        if (self.backend or backend()) == "apptainer":
            return self.apptainer_command(argv, env or {}, run_dir, home, chdir)
        cmd = [
            "bwrap",
            "--die-with-parent",
            "--unshare-pid",
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
        ]
        for device in sorted(Path("/dev").glob("nvidia*")):
            cmd += ["--dev-bind", str(device), str(device)]
        for mode, source, target in self.mounts():
            if mode == "mask":
                cmd += (
                    ["--tmpfs", str(target)]
                    if target.is_dir()
                    else ["--ro-bind", "/dev/null", str(target)]
                )
            else:
                flag = "--ro-bind" if mode == "ro" else "--bind"
                cmd += [flag, str(source), str(target)]
        cmd += ["--setenv", "HOME", str(home), "--chdir", chdir]
        for key in self.unset:
            cmd += ["--unsetenv", key]
        for key, value in (env or {}).items():
            cmd += ["--setenv", key, str(value)]
        return cmd + argv

    def apptainer_command(self, argv, env, run_dir, home, chdir) -> list:
        """``apptainer exec`` over an empty root directory in the run directory: the host's
        top-level symlinks (``/bin`` to ``usr/bin`` and the like) are recreated there and
        ``/etc`` is reduced to ``APPTAINER_ETC``; a mask binds an empty directory or ``/dev/null``.
        ``--contain`` keeps ``/dev``, ``/tmp`` and HOME private and the environment shared, as
        ``bwrap`` does; ``env(1)`` removes the names of ``unset`` and sets the variables of
        ``env``."""
        root = run_dir / ".apptainer-root"
        for name in (
            "usr",
            "etc",
            "opt",
            "dev",
            "proc",
            "sys",
            "run",
            "tmp",
            "var/tmp",
            "home",
            "empty",
        ):
            (root / name).mkdir(parents=True, exist_ok=True)
        for name in ("passwd", "group"):
            (root / "etc" / name).touch()
        cmd = ["apptainer", "--quiet", "exec", "--contain", "--pid", "--ipc"]
        if Path("/dev/nvidia0").exists():
            cmd.append("--nv")
        cmd += ["--home", str(home), "--pwd", chdir]
        for mode, source, target in self.mounts():
            if mode == "mask":
                mode = "ro"
                source = root / "empty" if target.is_dir() else Path("/dev/null")
            if source.parent == Path("/") and source.is_symlink():
                if not (root / source.name).is_symlink():
                    (root / source.name).symlink_to(os.readlink(source))
                continue
            pairs = [(source, target)]
            if source == Path("/etc"):
                pairs = [
                    (source / n, target / n)
                    for n in APPTAINER_ETC
                    if (source / n).exists()
                ]
            cmd += [arg for s, t in pairs for arg in ("--bind", f"{s}:{t}:{mode}")]
        variables = [f"{key}={value}" for key, value in env.items()]
        unset = [arg for key in self.unset for arg in ("-u", key)]
        return cmd + [
            str(root),
            "/usr/bin/env",
            *unset,
            f"HOME={home}",
            *variables,
            *argv,
        ]

    def canary(self) -> dict:
        """Prove from inside the sandbox that masked paths are unreadable and the run dir writable."""
        checks = {}
        for rel in self.masks():
            target = self.repo / rel
            probe = (
                f"ls -A {target} 2>/dev/null | wc -l"
                if target.is_dir()
                else f"cat {target} 2>/dev/null | wc -c"
            )
            out = subprocess.run(
                self.command(["/bin/sh", "-c", probe]), capture_output=True, text=True
            )
            checks[rel] = out.returncode == 0 and out.stdout.strip() == "0"
        out = subprocess.run(
            self.command(["/bin/sh", "-c", "echo ok > canary.txt && cat canary.txt"]),
            capture_output=True,
            text=True,
        )
        checks["run_dir_writable"] = out.stdout.strip() == "ok"
        out = subprocess.run(
            self.command(["/bin/sh", "-c", f"touch {self.repo}/.canary 2>&1 | wc -c"]),
            capture_output=True,
            text=True,
        )
        checks["repo_read_only"] = out.stdout.strip() != "0"
        checks["passed"] = all(checks.values())
        return checks


@functools.cache
def backend() -> str | None:
    """``bwrap`` when it can create a sandbox on this host, else ``apptainer`` when installed."""
    if shutil.which("bwrap"):
        probe = ["bwrap", "--ro-bind", "/", "/", "--unshare-pid", "true"]
        if subprocess.run(probe, capture_output=True).returncode == 0:
            return "bwrap"
    return "apptainer" if shutil.which("apptainer") else None


def available() -> bool:
    return backend() is not None


def tool_prefixes(*executables: str) -> tuple:
    """Install prefixes (parent of ``bin``) of executables that live outside the base manifest,
    resolved through symlinks (npm-global and nvm layouts), for read-only binding."""
    prefixes = []
    for name in executables:
        found = shutil.which(name)
        if not found:
            continue
        for path in (Path(found), Path(found).resolve()):
            prefix = path.parent.parent if path.parent.name == "bin" else path.parent
            for part in (path.parent, prefix):
                # climb to the top of a node_modules tree so package symlinks resolve
                while "node_modules" in part.parts[:-1]:
                    part = part.parent
                if (
                    not str(part).startswith(("/usr", "/bin", "/opt", "/lib"))
                    and part not in prefixes
                ):
                    prefixes.append(part)
    return tuple(prefixes)
