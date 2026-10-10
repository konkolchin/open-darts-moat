import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import unittest.mock
from pathlib import Path

from workflows.evals import sandbox as sb
from workflows.evals.broker import Broker, submit
from workflows.evals.controller import (
    ShellRunner,
    hash_tree,
    run_case,
    verify_after_exit,
)
from workflows.spec import ModelRef, ObservationSpec, ParameterSpec, StudySpec

REPO = Path(__file__).resolve().parents[2]


def built_command(runner, spec, environ: dict) -> list:
    """The sandbox command ``runner`` builds when the controller's environment is ``environ``
    (plus PATH and HOME), without running it."""
    from workflows.evals import controller

    calls, done = [], controller.AgentRun(0, 0.0, 0.0, 0.0, "", "", {})
    environ = {"PATH": os.environ["PATH"], "HOME": str(Path.home()), **environ}
    with (
        unittest.mock.patch.dict(os.environ, environ, clear=True),
        unittest.mock.patch.object(
            controller, "_timed", lambda cmd, *a: calls.append(cmd) or done
        ),
    ):
        runner.run("hello", spec, {}, {})
    return calls[0]


def bwrap_env(cmd: list) -> tuple:
    """The variables a ``bwrap`` command sets (dict) and unsets (set)."""
    setenv = {cmd[i + 1]: cmd[i + 2] for i, arg in enumerate(cmd) if arg == "--setenv"}
    return setenv, {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--unsetenv"}


def make_spec_dict(name="b") -> dict:
    return StudySpec(
        name=name,
        workflow="ensemble",
        model=ModelRef(
            model_dir=str(REPO / "models" / "Uniform_Brugge"),
            adapter="workflows.adapters.brugge_proxy",
        ),
        parameters=[
            ParameterSpec(
                name="tm", family="LogScalarParam", args={"low": 0.5, "high": 2.0}
            )
        ],
        seed_root=1,
        design={"method": "lhs", "n": 2},
    ).to_dict()


class BrokerTests(unittest.TestCase):
    def test_round_trip_with_fake_runner(self):
        with tempfile.TemporaryDirectory() as tmp:
            calls = []

            def runner(command, spec_path, study_dir):
                calls.append((command, spec_path.name, study_dir.name))
                return {"result": {"ok": True}}

            broker = Broker(Path(tmp) / "b.sock", Path(tmp) / "results", runner=runner)
            thread = broker.serve_in_thread()
            try:
                reply = submit(
                    Path(tmp) / "b.sock",
                    make_spec_dict(),
                    "study-a",
                    command="estimate",
                )
                self.assertEqual(reply["status"], "ok")
                self.assertEqual(reply["result"], {"ok": True})
                self.assertEqual(calls, [("estimate", "study-a.spec.json", "study-a")])
                bad = submit(Path(tmp) / "b.sock", {"name": "x"}, "study-b")
                self.assertEqual(bad["status"], "error")
                evil = submit(Path(tmp) / "b.sock", make_spec_dict(), "../escape")
                self.assertEqual(evil["status"], "ok")
                self.assertTrue(
                    Path(evil["study_dir"]).parent == (Path(tmp) / "results").resolve()
                )
            finally:
                broker.shutdown()
                broker.server_close()
            self.assertIsInstance(thread, threading.Thread)
            self.assertEqual(len(broker.log), 2)


class ManifestTests(unittest.TestCase):
    def test_both_backends_mount_the_same_manifest(self):
        truth = str(REPO / "workflows" / "evals" / "truth")
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = (Path(tmp) / "run").resolve()
            for backend in ("bwrap", "apptainer"):
                spec = sb.SandboxSpec(
                    run_dir=run_dir, credentials=None, backend=backend
                )
                cmd = spec.command(["/bin/true"], {"A": "x, y"})
                self.assertEqual(cmd[0], backend)
                self.assertTrue(any(truth in part for part in cmd))
            self.assertIn(f"{REPO}:{REPO}:ro", cmd)
            self.assertIn(f"{run_dir}:{run_dir}:rw", cmd)
            self.assertIn(f"{run_dir / '.apptainer-root' / 'empty'}:{truth}:ro", cmd)
            self.assertNotIn("/etc:/etc:ro", cmd)  # only the entries of APPTAINER_ETC
            self.assertEqual(cmd[-2:], ["A=x, y", "/bin/true"])
            dot_git = f":{REPO / '.git'}:ro"  # the truths are in the git history
            self.assertTrue(any(part.endswith(dot_git) for part in cmd))
            spec = sb.SandboxSpec(run_dir=run_dir, credentials=None, git=True)
            spec.backend = "apptainer"
            self.assertFalse(any(part.endswith(dot_git) for part in spec.command([])))

    def test_unset_names_are_removed_before_the_variables_are_set(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(
                run_dir=Path(tmp), credentials=None, backend="bwrap", unset=("X", "Y")
            )
            cmd = spec.command(["/bin/true"], {"X": "1"})
            tail = "--unsetenv X --unsetenv Y --setenv X 1 /bin/true"
            self.assertEqual(" ".join(cmd[-8:]), tail)
            spec.backend = "apptainer"
            cmd = spec.command(["/bin/true"], {"X": "1"})
            tail = f"/usr/bin/env -u X -u Y HOME={spec.home} X=1 /bin/true"
            self.assertEqual(" ".join(cmd[-8:]), tail)


@unittest.skipUnless(sb.available(), "needs bwrap or apptainer")
class SandboxTests(unittest.TestCase):
    def test_manifest_and_canary(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(run_dir=Path(tmp) / "run", credentials=None)
            spec.run_dir.mkdir()
            cmd = spec.command(["/bin/true"])
            self.assertEqual(cmd[0], sb.backend())
            truth = str(REPO / "workflows" / "evals" / "truth")
            self.assertTrue(any(truth in part for part in cmd))
            checks = spec.canary()
            self.assertTrue(checks["passed"], checks)

    def test_unset_names_do_not_reach_the_agent(self):
        environ = {"CLAUDECODE": "1", "EVAL_INHERITED": "yes"}
        with (
            tempfile.TemporaryDirectory() as tmp,
            unittest.mock.patch.dict(os.environ, environ),
        ):
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=None)
            spec.unset = ("CLAUDECODE",)
            probe = 'echo "${CLAUDECODE:-unset} ${EVAL_INHERITED:-unset}"'
            out = subprocess.run(
                spec.command(["/bin/sh", "-c", probe]), capture_output=True, text=True
            )
        self.assertEqual(out.stdout.strip(), "unset yes", out.stderr)

    def test_run_case_with_shell_runner_and_post_exit_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            spec = make_spec_dict("shell-study")
            run_dir = Path(tmp) / "run" / "agent"
            run_dir.mkdir(parents=True)
            spec_path = (
                run_dir / "spec.json"
            )  # inside the writable bind; /tmp is tmpfs in the sandbox
            spec_path.write_text(json.dumps(spec))
            python = sys.executable
            script = (
                "import json, os, sys; sys.path.insert(0, os.environ['PYTHONPATH']);"
                "from workflows.evals.broker import submit;"
                f"spec = json.load(open('{spec_path}'));"
                "r = submit(os.environ['WORKFLOWS_BROKER'], spec, 'shell-study', command='estimate');"
                "print(json.dumps({'usage': {'input_tokens': 0}, 'reply': r['status']}))"
            )
            runner = ShellRunner([python, "-c", script], timeout_s=120)
            case = {"name": "shell-case", "prompt": "noop", "budget": {}}
            with unittest.mock.patch.object(
                Broker,
                "run_workflow",
                staticmethod(
                    lambda command, spec_path, study_dir: {
                        "result": {"command": command}
                    }
                ),
            ):
                record = run_case(case, runner, Path(tmp) / "run")
            self.assertTrue(record["canary"]["passed"], record["canary"])
            self.assertEqual(
                record["agent"]["exit_code"], 0, (record["agent"], runner.last_stderr)
            )
            self.assertEqual(record["agent"]["usage"].get("reply"), "ok")
            self.assertEqual(record["verification"]["broker_requests"], 1)
            self.assertTrue(verify_after_exit(Path(tmp) / "run")["intact"])
            (Path(tmp) / "run" / "results" / "shell-study.spec.json").write_text(
                "tampered"
            )
            self.assertFalse(verify_after_exit(Path(tmp) / "run")["intact"])
            self.assertIn(
                "shell-study.spec.json", hash_tree(Path(tmp) / "run" / "results")
            )


@unittest.skipUnless(
    sb.available() and os.environ.get("WORKFLOWS_RUN_DARTS") == "1",
    "needs bwrap or apptainer and WORKFLOWS_RUN_DARTS=1",
)
class SandboxDartsTests(unittest.TestCase):
    def test_placement_case_through_broker_and_scorer(self):
        from workflows.evals import scorer

        case = json.loads(
            (
                REPO / "workflows" / "evals" / "cases" / "opt-place-proxy-smoke.json"
            ).read_text()
        )
        spec = StudySpec(
            name=case["study"],
            workflow="optimize",
            model=ModelRef(
                model_dir=str(REPO / "models" / "Uniform_Brugge"),
                adapter="workflows.adapters.brugge_proxy",
            ),
            parameters=[
                ParameterSpec(
                    name="I1", family="ScalarParam", args={"target": "well_xyz"}
                )
            ],
            seed_root=case["seeds"][0],
            observations=ObservationSpec(
                wells=["P1", "P2", "P3"],
                quantities=["oil_rate"],
                report_times=[20.0, 40.0, 60.0],
            ),
            design={
                "driver": "exhaustive",
                "well": "I1",
                "objective": "cumulative_oil",
                "min_spacing_m": 300.0,
                "max_candidates": 2,
            },
        ).to_dict()
        with tempfile.TemporaryDirectory(dir=os.environ.get("SCRATCH")) as tmp:
            run_dir = Path(tmp) / "run" / "agent"
            run_dir.mkdir(parents=True)
            (run_dir / "spec.json").write_text(json.dumps(spec))
            script = (
                "import json, os, sys; sys.path.insert(0, os.environ['PYTHONPATH']);"
                "from workflows.evals.broker import submit;"
                "spec = json.load(open('spec.json'));"
                f"r = submit(os.environ['WORKFLOWS_BROKER'], spec, '{case['study']}');"
                "print(json.dumps({'reply': r['status'], 'result': r.get('result')}))"
            )
            record = run_case(
                case, ShellRunner([sys.executable, "-c", script]), Path(tmp) / "run"
            )
            self.assertEqual(record["agent"]["exit_code"], 0, record["agent"])
            self.assertEqual(record["agent"]["usage"]["reply"], "ok")
            study_dir = Path(tmp) / "run" / "results" / case["study"]
            self.assertTrue((study_dir / "optimize_summary.json").exists())
            with unittest.mock.patch.object(
                scorer.Path, "with_name", lambda self, name: Path(tmp)
            ):
                (Path(tmp) / case["name"]).mkdir()
                (Path(tmp) / case["name"] / "reference.json").write_text(
                    json.dumps(scorer.reference_from_study("optimize", study_dir))
                )
                result = scorer.score(case, Path(tmp) / "run")
            self.assertTrue(result["passed"], result)
            self.assertTrue(verify_after_exit(Path(tmp) / "run")["intact"])


class ToolPrefixTests(unittest.TestCase):
    def test_prefixes_follow_symlinks_and_skip_system_dirs(self):
        from workflows.evals.sandbox import tool_prefixes

        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "nvm" / "v1"
            (prefix / "bin").mkdir(parents=True)
            (prefix / "bin" / "fakenode").write_text("#!/bin/sh\n")
            (prefix / "bin" / "fakenode").chmod(0o755)
            npm = Path(tmp) / "npm"
            (npm / "lib" / "node_modules" / "pkg").mkdir(parents=True)
            (npm / "lib" / "node_modules" / "pkg" / "cli.js").write_text("")
            (npm / "bin").mkdir()
            (npm / "bin" / "fakecli").symlink_to(
                npm / "lib" / "node_modules" / "pkg" / "cli.js"
            )
            (npm / "bin" / "fakecli").chmod(0o755)
            with unittest.mock.patch.dict(
                os.environ, {"PATH": f"{npm / 'bin'}:{prefix / 'bin'}:/usr/bin"}
            ):
                found = tool_prefixes("fakecli", "fakenode", "true")
            self.assertIn(npm, found)
            self.assertIn(prefix, found)
            self.assertFalse(any(str(p).startswith("/usr") for p in found))


class BrokerCliTests(unittest.TestCase):
    def test_submit_command(self):
        from workflows.evals.broker import main

        with tempfile.TemporaryDirectory() as tmp:
            broker = Broker(
                Path(tmp) / "b.sock",
                Path(tmp) / "results",
                runner=lambda command, spec_path, study_dir: {
                    "result": {"cmd": command}
                },
            )
            broker.serve_in_thread()
            try:
                spec_path = Path(tmp) / "s.json"
                spec_path.write_text(json.dumps(make_spec_dict()))
                with unittest.mock.patch("sys.stdout") as out:
                    rc = main(
                        [
                            "--spec",
                            str(spec_path),
                            "--study",
                            "s1",
                            "--command",
                            "estimate",
                            "--socket",
                            str(Path(tmp) / "b.sock"),
                        ]
                    )
                self.assertEqual(rc, 0)
                printed = "".join(c.args[0] for c in out.write.call_args_list)
                self.assertIn('"status": "ok"', printed)
            finally:
                broker.shutdown()
                broker.server_close()


class RecordRunTests(unittest.TestCase):
    def test_record_creates_case_directory(self):
        from workflows.evals import controller

        with tempfile.TemporaryDirectory() as tmp:
            record = {
                "agent": {
                    "exit_code": 0,
                    "wall_s": 1.0,
                    "cpu_s": 0.5,
                    "peak_rss_mb": 10.0,
                    "usage": {
                        "num_turns": 2,
                        "total_cost_usd": 0.1,
                        "result": "done",
                        "usage": {"input_tokens": 1, "output_tokens": 2},
                    },
                },
                "broker_log": [],
                "started": 0.0,
            }
            with unittest.mock.patch.object(
                controller, "__file__", str(Path(tmp) / "controller.py")
            ):
                path = controller.record_run(
                    {"name": "new-case"}, "model-x", Path(tmp), record, {"passed": True}
                )
            self.assertTrue(path.exists())
            self.assertEqual(path.parent, Path(tmp) / "runs" / "new-case")
            self.assertEqual(json.loads(path.read_text())["tokens"]["input_tokens"], 1)


class ReportTests(unittest.TestCase):
    def test_rows_and_aggregates(self):
        from workflows.evals import report

        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            for i, passed in enumerate((True, False)):
                (runs / "c1").mkdir(parents=True, exist_ok=True)
                (runs / "c1" / f"r{i}.json").write_text(
                    json.dumps(
                        {
                            "case": "c1",
                            "model": "m",
                            "git_head": "abc",
                            "started_utc": f"2026-01-0{i + 1}T00:00:00Z",
                            "score": {
                                "passed": passed,
                                "regret": 0.0 if passed else 0.3,
                            },
                            "num_turns": 10 + i,
                            "total_cost_usd": 0.5,
                            "wall_s": 1.0,
                            "cpu_s": 0.1,
                            "broker_requests": [{}],
                        }
                    )
                )
            table = report.rows(report.load_records(runs))
            self.assertEqual([r["pass"] for r in table], [True, False])
            self.assertEqual(table[0]["gate"], "regret=0.0")
            agg = report.aggregates(table)
            self.assertEqual(agg[0]["passes"], 1)
            self.assertEqual(agg[0]["median_turns"], 10.5)
            self.assertIn("c1", report.format_table(table, ["case", "pass"]))


class CodexUsageTests(unittest.TestCase):
    def test_events_fold_into_claude_shape(self):
        from workflows.evals.controller import codex_usage

        with tempfile.TemporaryDirectory() as tmp:
            last = Path(tmp) / "last.txt"
            last.write_text("OK")
            stdout = "\n".join(
                [
                    '{"type":"thread.started","thread_id":"x"}',
                    '{"type":"item.completed","item":{"type":"reasoning"}}',
                    '{"type":"item.completed","item":{"type":"command_execution"}}',
                    '{"type":"item.completed","item":{"type":"agent_message","text":"OK"}}',
                    '{"type":"turn.completed","usage":{"input_tokens":10,"cached_input_tokens":4,"output_tokens":2}}',
                    "not json",
                    '{"type":"turn.completed","usage":{"input_tokens":5,"cached_input_tokens":0,"output_tokens":3}}',
                ]
            )
            usage = codex_usage(stdout, last)
            self.assertEqual(usage["num_turns"], 2)  # command + message, not reasoning
            self.assertEqual(usage["codex_turns"], 2)
            self.assertEqual(usage["usage"]["input_tokens"], 15)
            self.assertEqual(usage["usage"]["cache_read_input_tokens"], 4)
            self.assertEqual(usage["result"], "OK")
            self.assertIsNone(usage["total_cost_usd"])


class RunnerTests(unittest.TestCase):
    def test_codex_api_reads_the_key_from_the_environment(self):
        from workflows.evals import controller

        environ = {"OPENAI_API_KEY": "s3cr3t-openai", "CODEX_API_KEY": "s3cr3t-codex"}
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=None, backend="bwrap")
            runner = controller.CodexCliRunner("gpt-x", api=True, effort="low")
            cmd = built_command(runner, spec, environ)
            command = " ".join(cmd)
            self.assertIn('model_provider="api"', command)
            self.assertIn('model_providers.api.env_key="OPENAI_API_KEY"', command)
            self.assertIn('model_reasoning_effort="low"', command)
            self.assertNotIn("s3cr3t", command)
            self.assertNotIn(".codex/auth.json", command)  # not the Codex login
            self.assertNotIn("config.toml", command)
            self.assertNotIn("view_image", command)  # the OpenAI API takes images
            self.assertEqual(bwrap_env(cmd)[1], {"CODEX_API_KEY"})

    def test_codex_api_on_another_server_gets_its_context_window(self):
        from workflows.evals import controller

        environ = {
            "OPENAI_API_KEY": "s3cr3t-local",
            "OPENAI_BASE_URL": "http://127.0.0.1:8092/v1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=None, backend="bwrap")
            runner = controller.CodexCliRunner("qwen-x", api=True, context_window=65536)
            cmd = built_command(runner, spec, environ)
            command = " ".join(cmd)
            url = 'model_providers.api.base_url="http://127.0.0.1:8092/v1"'
            self.assertIn(url, command)
            self.assertIn("-c features.view_image=false", command)
            self.assertIn("-c model_context_window=65536", command)
            self.assertIn("-c model_auto_compact_token_limit=55705", command)
            self.assertEqual(bwrap_env(cmd)[1], set())  # the server's key and URL stay
            self.assertNotIn("s3cr3t", command)

    def test_codex_login_runs_get_the_same_lean_configuration(self):
        from workflows.evals import controller

        environ = {
            "OPENAI_API_KEY": "s3cr3t-openai",  # Codex would take it over its login
            "CODEX_API_KEY": "s3cr3t-codex",
            "OPENAI_BASE_URL": "http://127.0.0.1:8092/v1",
            "CODEX_HOME": "/outer/.codex",  # an outer Codex session
            "CLAUDECODE": "1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=None, backend="bwrap")
            cmd = built_command(controller.CodexCliRunner("gpt-x"), spec, environ)
            setenv, unset = bwrap_env(cmd)
            command = " ".join(cmd)
            self.assertIn("--ignore-user-config", cmd)
            for item in controller.CodexCliRunner.LEAN:
                self.assertIn(f"-c {item}", command)
            self.assertNotIn("view_image", command)
            self.assertNotIn("model_context_window", command)
            self.assertNotIn("config.toml", command)
            self.assertEqual(setenv["CODEX_HOME"], str(spec.home / ".codex"))
            self.assertTrue((spec.home / ".codex").is_dir())
            self.assertEqual(unset, set(environ) - {"CODEX_HOME"})

    def test_claude_runs_in_the_foreground_with_its_login(self):
        from workflows.evals import controller

        environ = {
            "CLAUDECODE": "1",  # an outer Claude Code session
            "CLAUDE_CODE_CHILD_SESSION": "1",
            "CLAUDE_CONFIG_DIR": "/outer/.claude",
            "AI_AGENT": "claude-code/x",
            "MCP_CONNECTION_NONBLOCKING": "1",
            "CODEX_HOME": "/outer/.codex",
            "ANTHROPIC_API_KEY": "s3cr3t-ant",  # Claude Code would bill it, not the login
            "OPENAI_API_KEY": "s3cr3t-openai",
            "CLAUDE_CODE_OAUTH_TOKEN": "s3cr3t-login",
        }
        with tempfile.TemporaryDirectory() as tmp:
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=None, backend="bwrap")
            runner = controller.ClaudeCliRunner("claude-x", timeout_s=600)
            cmd = built_command(runner, spec, environ)
            setenv, unset = bwrap_env(cmd)
            tools = controller.ClaudeCliRunner.ALLOWED_TOOLS
            self.assertEqual(cmd[cmd.index("--tools") + 1], tools)
            self.assertEqual(cmd[cmd.index("--allowedTools") + 1], tools)
            self.assertEqual(setenv["CLAUDE_CODE_DISABLE_BACKGROUND_TASKS"], "1")
            self.assertEqual(setenv["BASH_DEFAULT_TIMEOUT_MS"], "600000")
            self.assertEqual(setenv["BASH_MAX_TIMEOUT_MS"], "600000")
            self.assertEqual(setenv["CLAUDE_CONFIG_DIR"], str(spec.home / ".claude"))
            self.assertNotIn("ANTHROPIC_MODEL", setenv)
            keep = {"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"}
            self.assertEqual(unset, set(environ) - keep)
            self.assertNotIn("s3cr3t", " ".join(cmd))

    def test_claude_on_a_server_gets_the_served_model_for_every_alias(self):
        from workflows.evals import controller

        environ = {
            "ANTHROPIC_BASE_URL": "http://127.0.0.1:8092",
            "ANTHROPIC_AUTH_TOKEN": "s3cr3t-local",
            "ANTHROPIC_SMALL_FAST_MODEL": "claude-haiku-x",
            "CLAUDE_CODE_OAUTH_TOKEN": "s3cr3t-login",  # never sent to the server
            "CLAUDECODE": "1",
        }
        with tempfile.TemporaryDirectory() as tmp:
            login = Path(tmp) / ".credentials.json"
            login.write_text("{}")
            spec = sb.SandboxSpec(run_dir=Path(tmp), credentials=login, backend="bwrap")
            cmd = built_command(controller.ClaudeCliRunner("qwen-x"), spec, environ)
            setenv, unset = bwrap_env(cmd)
            self.assertEqual(cmd[cmd.index("--model") + 1], "qwen-x")
            for name in controller.ClaudeCliRunner.MODEL_VARIABLES:
                self.assertEqual(setenv[name], "qwen-x")
            self.assertEqual(setenv["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"], "1")
            self.assertEqual(unset, {"CLAUDECODE", "CLAUDE_CODE_OAUTH_TOKEN"})
            self.assertNotIn(str(login), cmd)  # the login is not mounted
            self.assertNotIn("s3cr3t", " ".join(cmd))
            self.assertNotIn("CLAUDE_CODE_MAX_CONTEXT_TOKENS", setenv)
            # a text-only server ends the session on an image: Read is denied image files
            denied = cmd[cmd.index("--disallowedTools") + 1 :]
            self.assertIn("Read(//**/*.png)", denied)
            # told the server's context, Claude Code compacts within it
            runner = controller.ClaudeCliRunner("qwen-x", context_window=131072)
            setenv, _ = bwrap_env(built_command(runner, spec, environ))
            self.assertEqual(setenv["CLAUDE_CODE_MAX_CONTEXT_TOKENS"], "131072")

    def test_a_prompt_naming_the_testbench_needs_it_set(self):
        from workflows.evals import controller

        case = {
            "name": "x",
            "prompt": "model_dir {testbench}/models/johansen, data {store}",
        }
        with unittest.mock.patch.dict(os.environ, {"TESTBENCH_STORE": "/data"}):
            os.environ.pop("WORKFLOWS_TESTBENCH", None)
            with self.assertRaises(RuntimeError) as caught:
                controller.run_case(case, runner=None, run_root=tempfile.mkdtemp())
        self.assertIn("WORKFLOWS_TESTBENCH", str(caught.exception))
        self.assertNotIn("TESTBENCH_STORE", str(caught.exception))

    def test_codex_api_on_another_server_needs_the_context_window(self):
        from workflows.evals import controller

        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "q.md"
            prompt.write_text("Work in {run_dir}.")
            seen = []

            def fake_run_case(case, runner, run_root):
                seen.append(runner)
                return {"agent": {"exit_code": 0, "wall_s": 1.0, "usage": {}}}

            argv = ["--prompt-file", str(prompt), "--model", "qwen-x"]
            argv += ["--run-root", tmp, "--runner", "codex-api"]
            environ = {
                "OPENAI_API_KEY": "sk-local",
                "OPENAI_BASE_URL": "http://127.0.0.1:8092/v1",
            }
            with (
                unittest.mock.patch.dict(os.environ, environ),
                unittest.mock.patch.object(controller, "run_case", fake_run_case),
                unittest.mock.patch("sys.stdout"),
                unittest.mock.patch("sys.stderr"),
            ):
                with self.assertRaises(SystemExit):
                    controller.main(argv)
                argv += ["--context-window", "65536"]
                self.assertEqual(controller.main(argv), 0)
            self.assertEqual(seen[0].context_window, 65536)
            summary = json.loads((Path(tmp) / "summary.json").read_text())
            self.assertEqual(summary["context_window"], 65536)

    def test_prompt_file_runs_without_scoring(self):
        from workflows.evals import controller

        with tempfile.TemporaryDirectory() as tmp:
            prompt = Path(tmp) / "my-question.md"
            prompt.write_text("Work in {run_dir}.")
            agent = {"exit_code": 0, "wall_s": 2.0, "usage": {"result": "answer"}}
            seen = []

            def fake_run_case(case, runner, run_root):
                seen.append((case, runner))
                return {"agent": agent}

            argv = ["--prompt-file", str(prompt), "--model", "gpt-x"]
            argv += ["--run-root", tmp, "--runner", "codex", "--max-turns", "30"]
            with unittest.mock.patch.object(controller, "run_case", fake_run_case):
                self.assertEqual(controller.main(argv), 0)
            case, runner = seen[0]
            self.assertEqual(case["name"], "my-question")
            self.assertEqual(case["budget"]["max_turns"], 30)
            self.assertFalse(runner.api)
            self.assertEqual((Path(tmp) / "answer.md").read_text(), "answer")


class TraceTests(unittest.TestCase):
    def test_codex_session_and_claude_transcript(self):
        from workflows.evals import trace

        def usage(i, c, o):
            info = {"last_token_usage": {"input_tokens": i, "cached_input_tokens": c}}
            info["last_token_usage"]["output_tokens"] = o
            info["total_token_usage"] = {"input_tokens": i}  # distinct per call here
            return {
                "type": "event_msg",
                "payload": {"type": "token_count", "info": info},
            }

        def item(command, code):
            item = {"type": "CommandExecution", "command": ["bash", "-lc", command]}
            item["exit_code"] = code
            return {
                "type": "event_msg",
                "payload": {"type": "item_completed", "item": item},
            }

        message = {
            "type": "message",
            "role": "developer",
            "content": [{"text": "skills"}],
        }

        def call(source):
            payload = {"type": "custom_tool_call", "input": source}
            return {"type": "response_item", "payload": payload}

        run = "x/python -m workflows run --spec s.json --study r"
        codex = [
            {"type": "session_meta", "payload": {"base_instructions": "You are Codex"}},
            {"type": "response_item", "payload": message},
            call('await tools.exec_command({cmd:"python -c 1"})'),
            item("python -c 1", 127),
            usage(100, 0, 5),
            usage(100, 0, 5),  # Codex repeats a report: not a second call
            call(f'await tools.exec_command({{cmd:"{run}",yield_time_ms:1000}})'),
            usage(120, 90, 7),
            call('await tools.write_stdin({session_id:1,chars:""})'),  # a poll
            item(run, 0),
            usage(130, 120, 2),
        ]
        bash = {"type": "tool_use", "id": "t1", "name": "Bash"}
        bash["input"] = {"command": "cat SKILL.md"}
        answer = {"id": "m1", "content": [bash], "stop_reason": "tool_use"}
        answer["usage"] = {"input_tokens": 3, "cache_read_input_tokens": 50}
        result = {"type": "tool_result", "tool_use_id": "t1", "is_error": True}
        claude = [
            {"type": "user", "message": {"content": "the prompt"}},
            {"type": "assistant", "message": answer},
            {"type": "user", "message": {"content": [result]}},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name, lines in (("codex.jsonl", codex), ("claude.jsonl", claude)):
                text = "\n".join(json.dumps(line) for line in lines)
                (Path(tmp) / name).write_text(text + "\n")
            _, meta, context, steps = trace.load(Path(tmp) / "codex.jsonl")
            self.assertEqual([role for role, _ in context], ["system", "developer"])
            self.assertEqual([s["task"] for s in steps], ["inspect", "run", "wait"])
            self.assertIn(
                "exit 127", [failure for _, _, failure in steps[0]["actions"]]
            )
            _, meta, context, steps = trace.load(Path(tmp) / "claude.jsonl")
            self.assertEqual(context, [("user", "the prompt")])
            self.assertEqual((steps[0]["task"], steps[0]["input"]), ("read", 53))
            self.assertEqual(steps[0]["actions"][0][2], "error")
            self.assertNotIn("note", meta)  # the message has its final usage
            self.assertIn(
                "| run | 1 | 120 |",
                trace.report(Path(tmp), *trace.load(Path(tmp) / "codex.jsonl")[1:]),
            )


if __name__ == "__main__":
    unittest.main()
