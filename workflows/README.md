# workflows/ — deterministic study layer

Repository-local Python package for the agentic workflows (design:
`docs/for_developers/agentic_workflows_design.md`, version 4). It is imported through the checkout
and is not packaged or installed separately.

```bash
export REPO=/home/avnovikov/open-darts-skills
PYTHONPATH=$REPO /home/avnovikov/miniconda3/envs/skills/bin/python -m pytest -q $REPO/workflows/tests
```

Status: implementation steps 2-8 of the design are in place. `spec.py` (study document, schema,
identities, seed ledger), `journal.py` (study directory, atomic manifests, journal, provenance),
`cost.py` (simulation counts, worker sizing, estimates), `adapter.py` + `adapters/`
(model lifecycle; Brugge proxy, testbench Egg, Johansen and the UNISIM CO2-WAG bed, GeoRising doublet, fevro EGS doublets), `members.py` (parameter families, log-perm field),
`executor.py` (one process per simulation, walltime, retries, rusage), `ensemble.py` (LHS, Sobol,
Morris, Saltelli; bootstrap percentiles, indices without intervals), `esmda.py` (ES-MDA over
dageo, map errors whitened with their correlation, spatial localization, twin truths, gates), `optimize.py` (exhaustive well placement; a grid over decisions on common scenarios with constraints),
`objectives.py` (objectives computed from the observations),
`gates.py`, `cli.py` (`python -m workflows estimate|run|truth|analyze`), `plotting.py` (style and
command line of the figure scripts in the study skills), `evals/` (sandboxed,
brokered agent evaluation with hidden references). Not implemented: adjoint and derivative-free
drivers, surrogates, CVaR objectives, full-field Brugge bed, packaging.

## Run an agent on a prompt

`workflows/evals/controller.py` runs a headless agent on a prompt of your own in the sandbox of
`workflows/evals/sandbox.py`. The repository and the Python environment are read-only, one run
folder is writable, and the agent's login is mounted into a scratch HOME. The sandbox uses
`bwrap`, or Apptainer where `bwrap` is blocked (Ubuntu 24.04). A prompt run is not scored.

```bash
export REPO=/home/avnovikov/open-darts-skills PY=/home/avnovikov/miniconda3/envs/skills/bin/python
export WORKFLOWS_TESTBENCH=/home/avnovikov/testbench-clrm TESTBENCH_STORE=/data/testbench-data  # a checkout of testbench main
cd $REPO
# Claude Code with your Claude login
PYTHONPATH=$REPO $PY -m workflows.evals.controller --runner claude --model claude-haiku-4-5-20251001 \
  --prompt-file $REPO/workflows/evals/prompts/doublet-uq.md --run-root /data/agent-runs/doublet-haiku
# Codex with your Codex login, e.g. --runner codex --model gpt-6-luna --reasoning-effort low
# GPT models through the OpenAI API: export OPENAI_API_KEY, then --runner codex-api --model gpt-5.4-mini
# (OPENAI_BASE_URL points it at another OpenAI-compatible server)
```

- A prompt may use `{repo}`, `{python}`, `{run_dir}`, `{testbench}`, `{store}` and `{models}` (a
  folder of models outside the repository, `WORKFLOWS_MODELS`). The questions of the agent tests are
  in `workflows/evals/prompts/`: uncertainty quantification on the doublet and Johansen (`*-uq.md`)
  and optimization of the doublet NPV, the Johansen injector, the CO2-WAG schedule and the EGS
  design for the lowest LCOE on fevro (`doublet-npv.md`, `johansen-opt.md`, `co2eor-wag.md`,
  `egs-lcoe.md`).
- Limits: `--max-turns` (default 200), `--max-usd` (Claude only), `--timeout-s` (wall time).
  `--reasoning-effort` sets the Codex `model_reasoning_effort` (`gpt-6-luna`: none, low, medium,
  high, xhigh, max).
- The run root holds:
  - `prompt.md`: the prompt as sent; `command.json`: the sandbox command;
  - `answer.md`: the final reply; `summary.json`: runner, model, effort, turns, wall time;
  - `run.json`: exit code, wall and CPU time, tokens, and cost (Claude);
  - `agent/`: the agent's study files and study folders;
  - `agent.stdout`: the event stream of the agent CLI;
  - the session record:
    - Codex: `agent/home/.codex/sessions/`, with the system prompt, every message, every
      command and the tokens of every model call;
    - Claude Code: `agent/home/.claude/projects/`, the transcript with the usage of every call.
    Claude Code keeps no system prompt.
- `PYTHONPATH=$REPO $PY -m workflows.evals.trace <run root>` reads the session record. It prints
  every model call with its tokens and actions, the failed commands, and the tokens per task
  (read, write, estimate, run, analyze, inspect, answer). It also writes the full context sent
  before the first call to `context.md`.
- The sandbox sees the GPU (Apptainer `--nv`; bwrap binds `/dev/nvidia*`), so members may run on it
  (`compute.gpu_workers`); with `CUDA_MPS_PIPE_DIRECTORY` exported, that pipe directory is bound
  read-write, so several GPU members can share the GPU under a running MPS daemon. The testbench
  checkout, the data store and the models folder are mounted read-only when their variables are set.

## Where things are

- Shared reference for the three study skills: `workflows/docs/study-substrate.md`.
- Skills: `.agents/skills/{ensemble-study,history-matching,optimization}-open-darts` (mirrored
  to `.claude/skills`; `helper_scripts/validate_skills.py` checks them).
- Evaluation harness (developer tool, hidden references): `workflows/evals/README.md`.
- Design and evidence: `docs/for_developers/agentic_workflows_design.md`.
- User guide (workflows, hosts, evaluation, improvement loop):
  `docs/for_developers/agentic_workflows_user_guide.md`.
