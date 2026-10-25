"""Evaluation controller: run one case through an ``AgentRunner`` under the sandbox with the
broker, collect parent-side accounting, verify hashes after exit, and write ``run.json``.

A case is a hidden case of ``cases/`` (scored after exit) or a prompt of one's own
(``--prompt-file``, not scored). Runners: Claude Code with its login, or on an
Anthropic-compatible server (``ANTHROPIC_BASE_URL`` and ``ANTHROPIC_AUTH_TOKEN``); Codex with its
login; and Codex on the OpenAI API (``codex-api``: ``OPENAI_API_KEY``, and ``OPENAI_BASE_URL``
with ``--context-window`` for another OpenAI-compatible server). The agent inherits the
controller's environment, so no credential appears on a command line, but not the variables of
an outer agent session or of a provider its runner does not use (``SESSION_PREFIXES``)."""

from __future__ import annotations

import json
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

from workflows.evals.broker import Broker
from workflows.evals.sandbox import SandboxSpec, available, backend, tool_prefixes
from workflows.journal import atomic_write_json, file_sha256


@dataclass
class AgentRun:
    exit_code: int
    wall_s: float
    cpu_s: float
    peak_rss_mb: float
    stdout: str
    stderr: str
    usage: dict
    command: list = field(
        default_factory=list
    )  # the sandbox command that ran the agent


class AgentRunner(Protocol):
    def run(
        self, prompt: str, sandbox: SandboxSpec, env: dict, budget: dict
    ) -> AgentRun: ...


TIME_BIN = "/usr/bin/time"
OPENAI_API = "https://api.openai.com/v1"
# prompt placeholders of folders outside the repository and the variables naming them
PLACEHOLDERS = {
    "{testbench}": "WORKFLOWS_TESTBENCH",
    "{store}": "TESTBENCH_STORE",
    "{models}": "WORKFLOWS_MODELS",
}
# An outer agent session marks the commands it runs (Claude Code's CLAUDECODE and
# CLAUDE_CODE_CHILD_SESSION turn off a nested session's transcript; Codex sets CODEX_*), and an
# inherited API key or base URL takes precedence over a login.
SESSION_PREFIXES = ("CLAUDE", "ANTHROPIC", "OPENAI", "CODEX_", "AI_AGENT", "MCP_")


def session_variables(env: dict, keep: tuple = ()) -> tuple:
    """Names of the controller's environment with a ``SESSION_PREFIXES`` prefix that the agent
    does not inherit: all but those starting with one of ``keep`` and those ``env`` sets."""
    return tuple(
        sorted(
            name
            for name in os.environ
            if name.startswith(SESSION_PREFIXES)
            and not name.startswith(keep)
            and name not in env
        )
    )


def openai_api(base_url: str) -> bool:
    """Whether ``base_url`` is the OpenAI API rather than another OpenAI-compatible server."""
    return (urlparse(base_url).hostname or "").endswith(".openai.com")


def anthropic_api(base_url: str) -> bool:
    """Whether ``base_url`` is the Anthropic API rather than another compatible server."""
    return (urlparse(base_url).hostname or "").endswith("anthropic.com")


def _timed(
    cmd: list, cwd: Path, timeout_s: float, rusage_file: Path | None = None
) -> AgentRun:
    """Run ``cmd`` and account for it. Under ``bwrap --unshare-pid`` the kernel's child rusage
    covers the sandbox root only, so when ``rusage_file`` is given the command is expected to
    have been wrapped with ``/usr/bin/time`` writing ``"%e %U %S %M"`` there (see ``time_wrap``)."""
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    started = time.monotonic()
    try:
        completed = subprocess.run(
            cmd,
            cwd=cwd,
            stdin=subprocess.DEVNULL,  # the agent CLIs read an open stdin as more prompt
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        exit_code, out, err = completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as exc:
        out = (
            exc.stdout.decode() if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        )
        exit_code, err = -1, "timeout"
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    wall = time.monotonic() - started
    cpu = (after.ru_utime + after.ru_stime) - (before.ru_utime + before.ru_stime)
    rss_mb = after.ru_maxrss / 1024.0
    if rusage_file is not None and rusage_file.exists():
        try:
            fields = rusage_file.read_text().split()[-4:]
            _, user, system, max_kb = (float(x) for x in fields)
            cpu, rss_mb = user + system, max_kb / 1024.0
        except (ValueError, IndexError):
            pass
    usage = {}
    try:
        usage = json.loads(out.strip().splitlines()[-1]) if out.strip() else {}
    except (ValueError, IndexError):
        usage = {}
    return AgentRun(
        command=list(cmd),
        exit_code=exit_code,
        wall_s=wall,
        cpu_s=cpu,
        peak_rss_mb=rss_mb,
        stdout=out,
        stderr=err,
        usage=usage if isinstance(usage, dict) else {},
    )


def time_wrap(argv: list, rusage_file: Path) -> list:
    """Prefix ``argv`` with ``/usr/bin/time`` when available (it is inside the sandbox via /usr)."""
    if not Path(TIME_BIN).exists():
        return list(argv)
    return [TIME_BIN, "-f", "%e %U %S %M", "-o", str(rusage_file)] + list(argv)


class ClaudeCliRunner:
    """Headless Claude Code with pinned model id, project-only settings and the ``stream-json``
    event stream (every message with its usage; the last line is the result summary).

    The working directory is the repository (read-only in the sandbox) so project skills are
    discovered; the agent writes under ``WORKFLOWS_RUN_DIR``. Tools are allow-listed explicitly
    because headless runs cannot prompt, and no other tool exists; the sandbox, not the
    permission system, is the boundary. ``claude -p`` ends the session when the model ends its
    turn and kills background tasks then, so commands run in the foreground with a Bash timeout
    as long as the run. Claude Code uses its login; with ``ANTHROPIC_BASE_URL`` (an
    Anthropic-compatible server) it uses ``ANTHROPIC_AUTH_TOKEN`` or ``ANTHROPIC_API_KEY`` and
    every model alias names ``model_id``. ``context_window`` is the context of a model Claude Code
    does not know (``CLAUDE_CODE_MAX_CONTEXT_TOKENS``): it compacts within it instead of within the
    window it assumes, which can exceed the server's and end the run with an API error. On a
    server other than the Anthropic API, Read is denied image files: llama-server answers an image
    with an error (HTTP 500) that ends the session, unless it has a vision projector.
    """

    ALLOWED_TOOLS = "Bash,Read,Write,Edit,Glob,Grep,Skill"
    # image files Read would send as images (absolute paths: //)
    IMAGE_READS = tuple(
        f"Read(//**/*.{ext})" for ext in ("png", "jpg", "jpeg", "gif", "webp")
    )
    # the variables through which Claude Code picks a model by itself
    MODEL_VARIABLES = (
        "ANTHROPIC_MODEL",
        "ANTHROPIC_DEFAULT_FABLE_MODEL",
        "ANTHROPIC_DEFAULT_OPUS_MODEL",
        "ANTHROPIC_DEFAULT_SONNET_MODEL",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_SMALL_FAST_MODEL",
        "CLAUDE_CODE_SUBAGENT_MODEL",
    )

    def __init__(
        self,
        model_id: str,
        max_turns: int = 200,
        timeout_s: float = 3600.0,
        context_window: int | None = None,
    ):
        self.model_id, self.max_turns, self.timeout_s = model_id, max_turns, timeout_s
        self.context_window = context_window

    def run(
        self, prompt: str, sandbox: SandboxSpec, env: dict, budget: dict
    ) -> AgentRun:
        turns = min(self.max_turns, int(budget.get("max_turns", self.max_turns)))
        argv = [
            "claude",
            "-p",
            prompt,
            "--output-format",
            "stream-json",
            "--verbose",
            "--model",
            self.model_id,
            "--max-turns",
            str(turns),
            "--permission-mode",
            "default",
            "--allowedTools",
            self.ALLOWED_TOOLS,
            "--tools",
            self.ALLOWED_TOOLS,
            "--setting-sources",
            "project",
            "--strict-mcp-config",  # no MCP servers, the account's claude.ai connectors included
        ]
        if budget.get("max_usd"):
            argv += ["--max-budget-usd", str(float(budget["max_usd"]))]
        sandbox.extra_ro_binds = tuple(sandbox.extra_ro_binds) + tool_prefixes(
            "claude", "node"
        )
        sandbox.chdir = sandbox.repo
        env = {**env, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
        env["CLAUDE_CONFIG_DIR"] = str(sandbox.home / ".claude")
        env["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"] = "1"
        timeout_ms = str(int(self.timeout_s * 1000))
        env["BASH_DEFAULT_TIMEOUT_MS"] = env["BASH_MAX_TIMEOUT_MS"] = timeout_ms
        if self.context_window:
            env["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] = str(self.context_window)
        base_url = os.environ.get("ANTHROPIC_BASE_URL")
        if base_url and not anthropic_api(base_url):
            argv += ["--disallowedTools", *self.IMAGE_READS]
        if base_url:
            env.update(dict.fromkeys(self.MODEL_VARIABLES, self.model_id))
            env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
            sandbox.credentials = None  # the login is not sent to another server
            keep = ("ANTHROPIC",)  # the server and its token
        else:
            keep = ("CLAUDE_CODE_OAUTH_TOKEN",)  # a login token, but no API key
        sandbox.unset = session_variables(env, keep)
        rusage_file = Path(sandbox.run_dir) / "rusage.txt"
        return _timed(
            sandbox.command(time_wrap(argv, rusage_file), env),
            sandbox.run_dir,
            self.timeout_s,
            rusage_file,
        )


class CodexCliRunner:
    """Headless Codex CLI (``codex exec --json``) inside the sandbox.

    Codex reads ``AGENTS.md`` and the repository skills from the working directory, so the
    working directory is the repository. Codex's own sandbox is disabled because the outer
    sandbox is the boundary. Usage comes from the ``turn.completed`` events (tokens only; Codex
    reports no cost), the final answer from ``--output-last-message``. The session file under
    ``CODEX_HOME/sessions`` keeps every item of the conversation and the token count of every
    model call. Every run ignores the user's ``config.toml`` and gets the tool set of ``LEAN``.
    With ``api`` Codex calls the OpenAI API with ``OPENAI_API_KEY`` from the environment instead
    of its login, so any API model can be named, or another OpenAI-compatible server
    (``OPENAI_BASE_URL``), which gets no image tool. ``context_window`` tells Codex the context of
    the model in tokens (it knows those of OpenAI models only) and compacts at 85 % of it;
    ``effort`` sets ``model_reasoning_effort``.
    """

    # the same tools on every server: no sub-agents, goals or web search (llama-server accepts
    # function tools only)
    LEAN = (
        "features.multi_agent=false",
        "features.goals=false",
        'web_search="disabled"',
    )

    def __init__(
        self,
        model_id: str,
        max_turns: int = 200,
        timeout_s: float = 3600.0,
        api: bool = False,
        effort: str | None = None,
        context_window: int | None = None,
    ):
        self.model_id, self.max_turns, self.timeout_s = model_id, max_turns, timeout_s
        self.api, self.effort, self.context_window = api, effort, context_window

    def run(
        self, prompt: str, sandbox: SandboxSpec, env: dict, budget: dict
    ) -> AgentRun:
        run_dir = Path(sandbox.run_dir)
        last = run_dir / "last.txt"
        argv = [
            "codex",
            "exec",
            "--json",
            "-o",
            str(last),
            "-s",
            "danger-full-access",
            "--skip-git-repo-check",
            "--ignore-user-config",
            "-C",
            str(sandbox.repo),
            "-m",
            self.model_id,
        ]
        argv += [arg for item in self.LEAN for arg in ("-c", item)]
        if self.api:  # a model provider that reads the key from the environment
            base_url = os.environ.get("OPENAI_BASE_URL", OPENAI_API)
            provider = dict(
                name="OpenAI API",
                base_url=base_url,
                env_key="OPENAI_API_KEY",
                wire_api="responses",
            )
            for key, value in provider.items():
                argv += ["-c", f"model_providers.api.{key}={json.dumps(value)}"]
            argv += ["-c", 'model_provider="api"']
            if not openai_api(base_url):  # llama-server refuses an image tool output
                argv += ["-c", "features.view_image=false"]
        if self.context_window:
            limit = int(self.context_window * 0.85)
            argv += ["-c", f"model_context_window={self.context_window}"]
            argv += ["-c", f"model_auto_compact_token_limit={limit}"]
        if self.effort:
            argv += ["-c", f"model_reasoning_effort={json.dumps(self.effort)}"]
        argv.append(prompt)
        sandbox.extra_ro_binds = tuple(sandbox.extra_ro_binds) + tool_prefixes(
            "codex", "node"
        )
        codex_home = Path.home() / ".codex"
        names = () if self.api else ("auth.json",)  # the login; config.toml is ignored
        sandbox.home_ro_binds = tuple(sandbox.home_ro_binds) + tuple(
            (codex_home / name, f".codex/{name}") for name in names
        )
        sandbox.chdir = sandbox.repo
        env = {**env, "PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}"}
        env["CODEX_HOME"] = str(sandbox.home / ".codex")
        # Codex refuses a CODEX_HOME that does not exist
        Path(env["CODEX_HOME"]).mkdir(parents=True, exist_ok=True)
        keep = ("OPENAI_API_KEY", "OPENAI_BASE_URL") if self.api else ()
        sandbox.unset = session_variables(env, keep)
        rusage_file = run_dir / "rusage.txt"
        result = _timed(
            sandbox.command(time_wrap(argv, rusage_file), env),
            run_dir,
            self.timeout_s,
            rusage_file,
        )
        result.usage = codex_usage(result.stdout, last)
        return result


def codex_usage(stdout: str, last_message: Path) -> dict:
    """Fold ``codex exec --json`` events into the shape ``claude -p`` returns.

    Codex emits one ``turn.completed`` per user message, so ``num_turns`` counts completed
    non-reasoning items (messages, commands, file changes) to stay comparable with the Claude
    runner's per-step count; ``codex_turns`` keeps Codex's own number.
    """
    totals = {"input_tokens": 0, "cached_input_tokens": 0, "output_tokens": 0}
    codex_turns = 0
    items = 0
    for line in stdout.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        kind = event.get("type")
        if kind == "turn.completed":
            codex_turns += 1
            for key in totals:
                totals[key] += int((event.get("usage") or {}).get(key, 0))
        elif kind == "item.completed":
            if (event.get("item") or {}).get("type") != "reasoning":
                items += 1
    usage = {
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "cache_read_input_tokens": totals["cached_input_tokens"],
        "cache_creation_input_tokens": 0,
    }
    return {
        "usage": usage,
        "num_turns": items,
        "codex_turns": codex_turns,
        "total_cost_usd": None,
        "result": last_message.read_text(encoding="utf-8")
        if last_message.exists()
        else "",
    }


class ShellRunner:
    """Runs an arbitrary command inside the sandbox (tests and non-Claude harnesses)."""

    def __init__(self, argv: list, timeout_s: float = 600.0):
        self.argv, self.timeout_s = list(argv), timeout_s
        self.last_stderr = ""

    def run(
        self, prompt: str, sandbox: SandboxSpec, env: dict, budget: dict
    ) -> AgentRun:
        rusage_file = Path(sandbox.run_dir) / "rusage.txt"
        argv = time_wrap(self.argv, rusage_file)
        cmd = sandbox.command(argv, {**env, "EVAL_PROMPT": prompt})
        result = _timed(cmd, sandbox.run_dir, self.timeout_s, rusage_file)
        self.last_stderr = result.stderr
        return result


def hash_tree(root: Path, suffixes: tuple = (".json", ".jsonl", ".npy", ".h5")) -> dict:
    return {
        str(p.relative_to(root)): file_sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.suffix in suffixes
    }


def run_case(
    case: dict,
    runner: AgentRunner,
    run_root: str | Path,
    model_prefix: str | None = None,
) -> dict:
    """Execute one evaluation case; returns the run record (also written as ``run.json``).

    The prompt may use ``{repo}``, ``{python}``, ``{run_dir}``, ``{testbench}``, ``{store}`` and
    ``{models}``; the testbench checkout (``WORKFLOWS_TESTBENCH``), data store (``TESTBENCH_STORE``)
    and a folder of other models (``WORKFLOWS_MODELS``) are mounted read-only when set, and a prompt
    that names one needs it set. An MPS pipe directory (``CUDA_MPS_PIPE_DIRECTORY``) is bound
    read-write, so the agent's GPU members can share the GPU."""
    unset = [
        name
        for key, name in PLACEHOLDERS.items()
        if key in case["prompt"] and not os.environ.get(name)
    ]
    if unset:  # the agent would get an empty path and search the machine for the data
        raise RuntimeError(f"the prompt needs {', '.join(unset)} in the environment")
    if not available():
        raise RuntimeError("evaluation runs need a sandbox: bwrap or apptainer")
    run_root = Path(run_root).resolve()
    run_dir = run_root / "agent"
    results_dir = run_root / "results"
    run_dir.mkdir(parents=True, exist_ok=True)
    sandbox = SandboxSpec(
        run_dir=run_dir,
        git=case.get("git", False),
        home_files={
            ".claude/settings.json": json.dumps(
                {"permissions": {"defaultMode": "default"}}
            )
        },
    )
    canary = sandbox.canary()
    if not canary["passed"]:
        raise RuntimeError(f"sandbox canary failed: {canary}")
    # AF_UNIX paths are limited to 108 bytes: use a short private dir and bind it into
    # the sandbox (the run root may be deep).
    results_dir.mkdir(parents=True, exist_ok=True)
    # the agent reads finished studies read-only; only the broker writes there
    shared = {
        key: os.environ[key] for key in PLACEHOLDERS.values() if os.environ.get(key)
    }
    sandbox.extra_ro_binds = tuple(sandbox.extra_ro_binds) + (results_dir,)
    sandbox.extra_ro_binds += tuple(Path(path) for path in shared.values())
    socket_dir = Path(tempfile.mkdtemp(prefix="wfb-", dir="/tmp"))
    socket_path = socket_dir / "s"
    mps = os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
    sandbox.extra_binds = (socket_dir,) + ((Path(mps),) if mps else ())
    broker = Broker(socket_path, results_dir)
    broker.serve_in_thread()
    try:
        env = {
            "WORKFLOWS_BROKER": str(socket_path),
            "WORKFLOWS_RUN_DIR": str(run_dir),
            "OMP_NUM_THREADS": "1",
            "PYTHONPATH": str(sandbox.repo),
            "WORKFLOWS_PYTHON": sys.executable,
            "WORKFLOWS_RESULTS": str(results_dir),
            "PYTHONDONTWRITEBYTECODE": "1",
            **shared,
        }
        values = dict(repo=sandbox.repo, python=sys.executable, run_dir=run_dir)
        values.update(
            {k.strip("{}"): shared.get(v, "") for k, v in PLACEHOLDERS.items()}
        )
        prompt = case["prompt"]
        for key, value in values.items():
            prompt = prompt.replace("{" + key + "}", str(value))
        (run_root / "prompt.md").write_text(prompt, encoding="utf-8")
        agent = runner.run(prompt, sandbox, env, case.get("budget", {}))
    finally:
        broker.shutdown()
        broker.server_close()
        shutil.rmtree(socket_dir, ignore_errors=True)
    for name, stream in (
        ("agent.stdout", agent.stdout),
        ("agent.stderr", agent.stderr),
    ):
        (run_root / name).write_text(stream or "", encoding="utf-8")
    atomic_write_json(run_root / "command.json", agent.command)
    results_hashes = hash_tree(results_dir) if results_dir.exists() else {}
    verification = {
        "n_results_files": len(results_hashes),
        "broker_requests": len(broker.log),
        "agent_wrote_results": any(p.is_file() for p in run_dir.rglob("*.h5")),
    }
    record = {
        "case": case.get("name"),
        "canary": canary,
        "network": f"unrestricted ({backend()} shares the network namespace)",
        "agent": {
            "exit_code": agent.exit_code,
            "wall_s": agent.wall_s,
            "cpu_s": agent.cpu_s,
            "peak_rss_mb": agent.peak_rss_mb,
            "usage": agent.usage,
        },
        "broker_log": broker.log,
        "results_hashes": results_hashes,
        "verification": verification,
    }
    atomic_write_json(run_root / "run.json", record)
    return record


def verify_after_exit(run_root: str | Path) -> dict:
    """Re-hash the parent-owned results and compare with the record written at run end."""
    run_root = Path(run_root)
    with open(run_root / "run.json", encoding="utf-8") as handle:
        record = json.load(handle)
    current = hash_tree(run_root / "results") if (run_root / "results").exists() else {}
    changed = sorted(
        k
        for k in set(current) | set(record["results_hashes"])
        if current.get(k) != record["results_hashes"].get(k)
    )
    return {"intact": not changed, "changed": changed}


def broker_socket_from_env() -> str | None:
    return os.environ.get("WORKFLOWS_BROKER")


def record_run(
    case: dict, model_id: str, run_root: Path, record: dict, score: dict | None
) -> Path:
    """Compact, committable run record under ``workflows/evals/runs/<case>/``."""
    usage = record["agent"].get("usage", {})
    tokens = usage.get("usage", {}) if isinstance(usage.get("usage"), dict) else {}
    out = {
        "case": case["name"],
        "model": model_id,
        "network": record.get("network"),
        "started_utc": time.strftime(
            "%Y-%m-%dT%H:%M:%SZ", time.gmtime(record["started"])
        ),
        "git_head": git_head(),
        "exit_code": record["agent"]["exit_code"],
        "wall_s": round(record["agent"]["wall_s"], 1),
        "cpu_s": round(record["agent"]["cpu_s"], 1),
        "peak_rss_mb": round(record["agent"]["peak_rss_mb"], 1),
        "num_turns": usage.get("num_turns"),
        "total_cost_usd": usage.get("total_cost_usd"),
        "tokens": {
            k: tokens.get(k)
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
            )
        },
        "broker_requests": record["broker_log"],
        "result_text": (usage.get("result") or "")[:2000],
        "score": score,
        "run_root": str(run_root),
    }
    path = (
        Path(__file__).with_name("runs")
        / case["name"]
        / f"{out['started_utc'].replace(':', '')}-{model_id}.json"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, out)
    return path


def git_head() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                cwd=Path(__file__).parent,
            ).stdout.strip()
            or None
        )
    except OSError:
        return None


def main(argv: list | None = None) -> int:
    """``python -m workflows.evals.controller --case cases/x.json --model <id> --run-root DIR``,
    or ``--prompt-file`` in place of ``--case`` for a prompt that is run but not scored."""
    import argparse

    from workflows.evals import scorer

    parser = argparse.ArgumentParser(prog="python -m workflows.evals.controller")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--case", help="hidden case, scored after exit")
    source.add_argument("--prompt-file", help="a prompt of your own, not scored")
    parser.add_argument(
        "--model", required=True, help="exact model id, e.g. claude-sonnet-4-6"
    )
    parser.add_argument("--run-root", required=True)
    parser.add_argument("--timeout-s", type=float, default=3600.0)
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument(
        "--runner", default="claude", choices=("claude", "codex", "codex-api")
    )
    parser.add_argument("--max-turns", type=int, default=200, help="prompt runs")
    parser.add_argument("--max-usd", type=float, help="prompt runs, Claude only")
    parser.add_argument("--reasoning-effort", help="Codex runners, e.g. low")
    parser.add_argument(
        "--context-window",
        type=int,
        help="the context of the model in tokens (needed on another server)",
    )
    args = parser.parse_args(argv)
    if args.runner == "codex-api" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("--runner codex-api needs OPENAI_API_KEY in the environment")
    base_url = os.environ.get("OPENAI_BASE_URL", OPENAI_API)
    if args.runner == "codex-api" and not (args.context_window or openai_api(base_url)):
        parser.error(f"--runner codex-api on {base_url} needs --context-window")
    if args.case:
        with open(args.case, encoding="utf-8") as handle:
            case = json.load(handle)
    else:
        prompt = Path(args.prompt_file)
        budget = {"max_turns": args.max_turns, "max_usd": args.max_usd}
        case = {"name": prompt.stem, "prompt": prompt.read_text(), "budget": budget}
        case["git"] = True  # no hidden truth: studies inside record the code revision
    if args.runner == "claude":
        runner = ClaudeCliRunner(
            args.model, timeout_s=args.timeout_s, context_window=args.context_window
        )
    else:
        api, effort = args.runner == "codex-api", args.reasoning_effort
        runner = CodexCliRunner(
            args.model,
            timeout_s=args.timeout_s,
            api=api,
            effort=effort,
            context_window=args.context_window,
        )
    started = time.time()
    record = run_case(case, runner, args.run_root)
    record["started"] = started
    usage = record["agent"].get("usage", {})
    summary = {
        "runner": args.runner,
        "model": args.model,
        "reasoning_effort": args.reasoning_effort,
        "context_window": args.context_window,
        "exit_code": record["agent"]["exit_code"],
        "cost_usd": usage.get("total_cost_usd"),
        "num_turns": usage.get("num_turns"),
        "wall_s": round(record["agent"]["wall_s"], 1),
    }
    if args.prompt_file:  # the answer and the agent's files stay in the run root
        answer = Path(args.run_root) / "answer.md"
        answer.write_text(usage.get("result") or "", encoding="utf-8")
        summary["answer"] = str(answer.resolve())
        atomic_write_json(Path(args.run_root) / "summary.json", summary)
        print(json.dumps(summary, sort_keys=True, default=str))
        return 0 if record["agent"]["exit_code"] == 0 else 1
    try:
        score = scorer.score(case, args.run_root)
    except Exception as exc:  # noqa: BLE001 - a missing study is a legitimate (failed) outcome
        score = {"passed": False, "error": repr(exc)}
    summary["score"] = score
    summary["verification"] = verify_after_exit(args.run_root)
    if not args.no_record:
        summary["record"] = str(
            record_run(case, args.model, Path(args.run_root), record, score)
        )
    print(json.dumps(summary, sort_keys=True, default=str))
    return 0 if score.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
