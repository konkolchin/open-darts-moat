"""Provenance of one agent run: its context, every model call with its tokens, the failures, and
the tokens per task.

    python -m workflows.evals.trace PATH

PATH is a run root of ``controller.py`` or an agent record itself: the Codex session file
(``agent/home/.codex/sessions``), the Claude Code transcript (``agent/home/.claude/projects``),
or, for runs without a session file, the Codex event stream ``agent.stdout`` (commands and
failures, tokens only in total). The report goes to stdout as Markdown, and ``context.md`` in the
run root (or next to the record) gets the full text sent before the first model call: for Codex
the system prompt and the developer and user messages; Claude Code records no system prompt. A
step is one model call; its task is read from what it did.
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

# a command writes a file when it redirects echo/cat/printf output, tees, or writes from Python
WRITES = re.compile(
    r"\b(?:cat|echo|printf)\b[^|;&\n]*>>?\s*\S|\btee\b|write_text|json\.dump\(|apply_patch"
    r"|open\([^)]*,\s*(?:mode\s*=\s*)?['\"][wa]"
)
# programs that only read files
READERS = {"cat", "sed", "rg", "grep", "ls", "head", "tail", "find", "nl", "wc", "less"}


def command_task(command: str) -> str:
    """estimate, run or analyze for the study CLI, else write, read or inspect."""
    for name in ("estimate", "run", "analyze"):
        if f"-m workflows {name}" in command:
            return name
    if WRITES.search(command):
        return "write"
    programs = []
    for segment in re.split(r"&&|\|\||[;|\n]", command):
        words = [w for w in segment.split() if "=" not in w.split("/")[0]]
        if words:
            programs.append(Path(words[0]).name)
    return "read" if programs and set(programs) <= READERS else "inspect"


TOOL_CALLS = ("custom_tool_call", "function_call")


def tool_calls(source: str) -> list:
    """Actions of one Codex tool call: the commands it starts, and ``wait`` for a poll of a
    running command (``write_stdin``)."""
    actions = []
    for name, args in re.findall(
        r"\b(exec_command|write_stdin|shell)\b(.{0,4000})", source
    ):
        if name == "write_stdin":
            actions.append(("wait", "write_stdin", None))
            continue
        found = re.search(r'\bcmd"?\s*:\s*"((?:[^"\\]|\\.)*)"', args)
        command = json.loads(f'"{found.group(1)}"') if found else args[:200]
        actions.append(("exec", command, None))
    return actions


def task(actions: list) -> str:
    """Task of a step from its actions ``(tool, text, failure)``: that of its first tool call."""
    for tool, text, _ in actions:
        if tool == "wait":
            return "wait"
        if tool in ("Write", "Edit"):
            return "write"
        if tool in ("Read", "Glob", "Grep", "Skill"):
            return "read"
        if tool != "message":
            return command_task(text)
    return "answer"


def step(usage: dict, actions: list) -> dict:
    return {**usage, "actions": actions, "task": task(actions)}


def codex_session(path: Path) -> tuple:
    meta, context, steps, actions, total = {}, [], [], [], None
    for line in path.open(encoding="utf-8"):
        entry = json.loads(line)
        kind, payload = entry.get("type"), entry.get("payload") or {}
        if kind == "session_meta":
            meta["agent"] = (
                f"codex {payload.get('cli_version')} ({payload.get('model_provider')})"
            )
            base = payload.get("base_instructions") or ""
            context.append(
                ("system", base.get("text", "") if isinstance(base, dict) else base)
            )
        elif kind == "turn_context":
            meta.update(model=payload.get("model"), effort=payload.get("effort"))
        elif kind == "response_item" and payload.get("type") == "message":
            text = "".join(c.get("text", "") for c in payload.get("content", []))
            if payload.get("role") == "assistant":
                actions.append(("message", text, None))
            elif not steps and not actions:
                context.append((payload.get("role"), text))
        elif kind == "response_item" and payload.get("type") in TOOL_CALLS:
            actions += tool_calls(str(payload.get("input") or payload.get("arguments")))
        elif kind == "event_msg" and payload.get("type") == "item_completed":
            item = payload.get("item") or {}
            code = item.get("exit_code")
            if item.get("type") == "CommandExecution" and code not in (0, None):
                actions.append(("exec", item["command"][-1], f"exit {code}"))
        elif kind == "event_msg" and payload.get("type") == "token_count":
            info = payload.get("info") or {}
            usage, running = info.get("last_token_usage"), info.get("total_token_usage")
            # Codex repeats the report of a call (same running total): count it once
            if usage and running != total:
                total = running
                tokens = dict(
                    input=usage.get("input_tokens", 0),
                    cached=usage.get("cached_input_tokens", 0),
                    output=usage.get("output_tokens", 0),
                    reasoning=usage.get("reasoning_output_tokens", 0),
                )
                steps.append(step(tokens, actions))
                actions = []
    return meta, context, steps


def codex_events(path: Path) -> tuple:
    """The ``codex exec --json`` stream: one step holds every action and the total tokens."""
    actions, usage = [], {}
    for line in path.open(encoding="utf-8"):
        try:
            event = json.loads(line)
        except ValueError:
            continue
        item = event.get("item") or {}
        if (
            event.get("type") == "item.completed"
            and item.get("type") == "agent_message"
        ):
            actions.append(("message", item.get("text", ""), None))
        elif (
            event.get("type") == "item.completed"
            and item.get("type") == "command_execution"
        ):
            code = item.get("exit_code")
            failure = f"exit {code}" if code not in (0, None) else None
            actions.append(("exec", item.get("command", ""), failure))
        elif event.get("type") == "turn.completed":
            usage = event.get("usage") or {}
    tokens = dict(
        input=usage.get("input_tokens", 0),
        cached=usage.get("cached_input_tokens", 0),
        output=usage.get("output_tokens", 0),
        reasoning=usage.get("reasoning_output_tokens", 0),
    )
    meta = {"agent": "codex (event stream only: no session file, tokens in total)"}
    return meta, [], [step(tokens, actions)]


def claude_transcript(path: Path) -> tuple:
    meta, context, calls, errors = {"agent": "claude code"}, [], {}, {}
    for line in path.open(encoding="utf-8"):
        entry = json.loads(line)
        message = entry.get("message") or {}
        if entry.get("type") == "user":
            content = message.get("content")
            blocks = (
                content
                if isinstance(content, list)
                else [{"type": "text", "text": content}]
            )
            for block in blocks:
                if block.get("type") == "tool_result":
                    errors[block.get("tool_use_id")] = (
                        "error" if block.get("is_error") else None
                    )
                elif block.get("type") == "text" and not calls:
                    context.append(("user", block.get("text") or ""))
        elif entry.get("type") == "assistant":
            meta["model"] = message.get("model")
            call = calls.setdefault(message.get("id"), {"actions": []})
            # the last entry of a message holds its usage; final once it has a stop reason
            usage = message.get("usage") or {}
            cached = usage.get("cache_read_input_tokens", 0)
            new = usage.get("input_tokens", 0)
            new += usage.get("cache_creation_input_tokens", 0)
            call.update(input=new + cached, cached=cached)
            call["output"] = usage.get("output_tokens", 0)
            call["final"] = call.get("final") or bool(message.get("stop_reason"))
            for block in message.get("content", []):
                if block.get("type") == "tool_use":
                    inputs = block.get("input") or {}
                    text = inputs.get("command") or json.dumps(inputs)
                    call["actions"].append((block.get("name"), text, block.get("id")))
                elif block.get("type") == "text":
                    call["actions"].append(("message", block.get("text", ""), None))
    steps = []
    for call in calls.values():
        actions = [
            (tool, text, errors.get(ref)) for tool, text, ref in call.pop("actions")
        ]
        steps.append(step({**call, "reasoning": 0}, actions))
    if partial := sum(not s.pop("final") for s in steps):
        meta["note"] = (
            f"{partial} calls keep only the usage of their first streamed chunk: their "
            "output tokens are too low (input and cache tokens are complete)"
        )
    return meta, context, steps


def load(path: Path) -> tuple:
    """Record of ``path`` (a run root or a record file): ``(file, meta, context, steps)``."""
    if path.is_dir():
        found = sorted(path.glob("agent/home/.codex/sessions/**/*.jsonl"))
        found = found or sorted(path.glob("agent/home/.claude/projects/*/*.jsonl"))
        path = found[-1] if found else path / "agent.stdout"
    first = json.loads(path.open(encoding="utf-8").readline() or "{}")
    if first.get("type") == "session_meta":
        return (path, *codex_session(path))
    if first.get("type") == "thread.started":
        return (path, *codex_events(path))
    return (path, *claude_transcript(path))


def one_line(text: str, width: int = 90) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= width else text[: width - 1] + "…"


def report(record: Path, meta: dict, context: list, steps: list) -> str:
    keys = ("input", "cached", "output", "reasoning")
    total = {key: sum(s.get(key, 0) for s in steps) for key in keys}
    lines = [
        f"# Agent trace: {record}",
        "",
        f"- {meta}",
        f"- model calls: {len(steps)}; tokens:",
    ]
    lines[-1] += " " + ", ".join(f"{key} {total[key]:,}" for key in keys)
    lines += ["", "## Context before the first model call", ""]
    lines += [
        f"- {role}: {len(text):,} characters: {one_line(text, 70)}"
        for role, text in context
    ]
    lines += [
        "",
        "## Steps",
        "",
        "| # | task | input | cached | output | action | failure |",
    ]
    lines += ["|---|---|---|---|---|---|---|"]
    for n, s in enumerate(steps, 1):
        tool, text, failure = s["actions"][0] if s["actions"] else ("", "", None)
        more = f" (+{len(s['actions']) - 1})" if len(s["actions"]) > 1 else ""
        failed = "; ".join(f for _, _, f in s["actions"] if f)
        lines.append(
            f"| {n} | {s['task']} | {s.get('input', 0):,} | {s.get('cached', 0):,} | "
            f"{s.get('output', 0):,} | {tool}: {one_line(text)}{more} | {failed} |"
        )
    failures = [(n, a) for n, s in enumerate(steps, 1) for a in s["actions"] if a[2]]
    lines += ["", f"## Failures ({len(failures)})", ""]
    lines += [
        f"- step {n}, {tool} ({failure}): {one_line(text, 160)}"
        for n, (tool, text, failure) in failures
    ]
    by_task = defaultdict(lambda: dict(calls=0, **{key: 0 for key in keys}))
    for s in steps:
        by_task[s["task"]]["calls"] += 1
        for key in keys:
            by_task[s["task"]][key] += s.get(key, 0)
    lines += [
        "",
        "## Tokens by task",
        "",
        "| task | calls | input | cached | output | reasoning |",
    ]
    lines += ["|---|---|---|---|---|---|"]
    for name, row in sorted(by_task.items(), key=lambda item: -item[1]["input"]):
        lines.append(
            f"| {name} | {row['calls']} | "
            + " | ".join(f"{row[k]:,}" for k in keys)
            + " |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list | None = None) -> int:
    path = Path((argv or sys.argv[1:])[0])
    record, meta, context, steps = load(path)
    if context:
        out = path if path.is_dir() else record.parent
        text = "".join(f"## {role}\n\n{body}\n\n" for role, body in context)
        (out / "context.md").write_text(text, encoding="utf-8")
    print(report(record, meta, context, steps), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
