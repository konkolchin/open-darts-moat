# workflows/evals — evaluation harness (developer tool)

Runs a skill-driven agent on hidden cases and scores it after exit (design section 10).

- `sandbox.py`: mount manifest (repository and env read-only; `truth/`, `cases/`, `scorer.py`
  and `.git` masked, since the truths are in the git history; one writable run directory;
  scratch HOME with read-only credentials) and a canary that proves the masking from inside.
  Backends: `bwrap`, or Apptainer over an empty root with the host `/usr` where `bwrap` gets no
  user namespace (Ubuntu 24.04 without an AppArmor profile for it).
- `broker.py`: parent-side simulation broker over a Unix socket; the agent submits study specs,
  the broker runs `python -m workflows` into a parent-owned results directory.
- `controller.py`: `AgentRunner` protocol (`ClaudeCliRunner`, `CodexCliRunner`, `ShellRunner`),
  accounting (wall;
  CPU and peak RSS from `/usr/bin/time` inside the sandbox because `bwrap --unshare-pid` hides
  descendants from the parent's rusage; CLI usage JSON with tokens and cost), `run.json`,
  post-exit re-hashing (hidden cases only: a prompt run returns before it and before the run
  record). The CLI runner binds the `claude`/`node` install prefixes read-only,
  works from the repository root so project skills are discovered, and allow-lists tools
  explicitly (headless runs cannot prompt; the sandbox is the boundary). Only those tools exist,
  and commands run in the foreground with a Bash timeout as long as the run: `claude -p` ends
  the session, and kills background tasks, when the model ends its turn. Codex runs ignore the
  user's `config.toml` and get one lean tool set (no sub-agents, goals or web search). The agent
  inherits the controller's environment without the variables of an outer agent session or of
  another provider (`CLAUDE*`, `ANTHROPIC*`, `OPENAI*`, `CODEX_*`, `AI_AGENT`, `MCP_*`) beyond
  those its runner uses: an `ANTHROPIC_API_KEY` would take precedence over the Claude login, and
  `CLAUDE_CODE_CHILD_SESSION` turns off the transcript. A Claude run billed to an API key sets
  `ANTHROPIC_BASE_URL=https://api.anthropic.com` and `ANTHROPIC_API_KEY`.
- The agent submits studies with `python -m workflows.evals.broker --spec ... --study ...`
  (socket from `WORKFLOWS_BROKER`); case prompts may use `{repo}`, `{python}`, `{run_dir}`.
- `scorer.py`: gates-based scoring against `truth/<case>/reference.json` (hidden); every score
  carries `score_version` (`workflows/spec.py:SCORE_VERSION`). Version 0.2.0 (15 October 2026)
  scores hm-esmda with the noise-aware coverage of `gates_version` 0.3.0; the
  `hm-proxy-twin-smoke` reference and its coverage threshold date from 0.1.0 and are to be
  regenerated before hm scores of the two versions are compared.
- `trace.py`: `python -m workflows.evals.trace <run root or transcript>`: context, model calls
  with tokens and actions, failed commands, tokens per task, from the Codex session file or
  the Claude Code transcript.
- `report.py`: `python -m workflows.evals.report` tabulates `runs/` (pass, gate, turns, cost, wall)
  with per case/model/head aggregates for the acceptance rule below.

Network: both backends share the network namespace; outbound traffic is unrestricted unless a
proxy is deployed, and every run record says so.

Prompt runs: `--prompt-file` in place of `--case` runs a prompt of one's own without scoring;
`.git` stays readable so that studies the agent runs itself record the code revision
(`workflows/README.md`). Runners: `claude`, `codex` (Codex login), `codex-api` (OpenAI API
with `OPENAI_API_KEY`, `OPENAI_BASE_URL` for another OpenAI-compatible server);
`--reasoning-effort` for the Codex runners.

Fast tests: `workflows/tests/test_evals.py` (sandbox tests skip when neither backend works).

Run one hidden case (parent side, writes `runs/<case>/<utc>-<model>.json`; add
`--runner codex --model <codex model>` to evaluate Codex CLI instead of Claude Code):

```bash
PYTHONPATH=<repo> <env>/bin/python -m workflows.evals.controller \
  --case workflows/evals/cases/opt-place-proxy-smoke.json --model claude-sonnet-4-6 --run-root <dir>
```

## Local servers

- Claude Code: `ANTHROPIC_BASE_URL` and `ANTHROPIC_AUTH_TOKEN` (any value for a server without
  auth) in the controller's environment, `--runner claude --model <served model> --context-window
  <tokens>`. Every Claude Code model alias then names that model, nonessential traffic is off and
  the Claude login is not mounted. Without `--context-window` Claude Code assumes 200K tokens for an
  unknown model and does not compact before the server refuses a longer request (HTTP 400). Read is
  denied image files: llama-server without a vision projector answers an image with HTTP 500, which
  ends a Claude Code session.
- Codex: `OPENAI_BASE_URL` (e.g. `http://127.0.0.1:8092/v1`) and `OPENAI_API_KEY`,
  `--runner codex-api --model <served model> --context-window <tokens>`. Codex has no metadata
  for a served model: the option gives it the context and auto-compaction at 85 % of it. There is
  no image tool, because llama-server refuses an image as a tool output.
- The server: one slot per agent and at least 64K tokens of context (Codex compacts at 85 % of
  `--context-window`, Claude Code within it).
  In the campaign of 8 October 2026 the successful local runs peaked at 40K-72K tokens on 128K
  single-slot llama-server entries; a 16K entry compacted five times in 23 calls, lost the skill
  descriptions and ran no simulation, and at 32K Codex shortened the skill descriptions.

## Pre-registered protocol (smoke tier)

- Cases: `opt-place-proxy-smoke`, `ens-proxy-smoke`, `hm-proxy-twin-smoke` (Brugge proxy, seeds
  31 / 11 / 21). Each has a hidden `truth/<case>/reference.json` produced by a controller-side
  study through the same CLI, and a `tolerance` fixed before any agent run.
- Runner: `ClaudeCliRunner` with an exact model id, `--max-turns` and `--max-budget-usd` from the
  case budget, tools allow-listed, network unrestricted (recorded).
- Recorded per run (`runs/<case>/<utc>-<model>.json`): pass/fail with the gate values, tokens by
  kind, cost, turns, wall, CPU, peak RSS, broker requests (spec hashes), git head, result text.
- A skill or harness edit is accepted only if, over the three smoke cases with the same seeds and
  model, it does not lower the pass count and does not raise median cost or turns; ties are
  broken by fewer broker requests (fewer wasted studies). Paired runs (before/after) use the same
  case prompts; prompts are never edited to fit a model.
- Full tier (design Section 9: precision-adaptive ensemble references, ten hidden truths,
  exhaustive placement over all feasible cells) is not yet generated.
