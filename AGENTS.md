### Agent quick commands and conventions

- **Use absolute paths**
- **Run non-interactively** and print the command before execution.
- **Project-level commands** should be executed from the repo root.
- **Environment rule:** for build, install, test, debug, docs, or lint commands, use a prompt-defined conda environment when one is provided. Otherwise, create and activate one session-level conda environment at the first such step and reuse it across all skills for the rest of the session.
- **Line endings:** preserve existing file line endings. Do not make line-ending-only changes, run tools with the intent of changing EOL style, or keep accidental EOL rewrites unless the user explicitly requests them.
- **Skills source of truth:** `.agents/skills`
- **Claude mirror:** `.claude/skills` (keep synchronized with `helper_scripts/sync_agent_skills.py`)

### Project overview

- Core Python package: `darts/`
- C++ extensions and bindings: `engines/`, `discretizer/`, `solvers/`
- Example and regression models: `models/`
- Tests: `tests/`, `discretizer/tests/`
- Documentation: `docs/`
- CI/CD and release flow: `.gitlab-ci.yml`, `.cicd/jobs/`

### Mandatory skill usage

- Use `$project-overview` before non-trivial code changes, when touching multiple subsystems, or when the execution path is not obvious.
- Use `$model-workflow-open-darts` when configuring, running, analyzing, troubleshooting, post-processing, or plotting model workflows under `models/`, `tutorials/`, or other model-script locations.
- Use `$build-open-darts` when compilation, editable installs, wheel builds, GPU builds, or packaging changes are required, or when work touches `engines/`, `discretizer/`, `solvers/`, `thirdparty/`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, or build helper scripts.
- Use `$verify-open-darts` when changes affect runtime code, numerical behavior, tests, packaging, or build/test behavior. Do not mark the task complete until the required checks for the touched area pass or a concrete blocker is recorded.
- Use `$test-open-darts` when reproducing or validating simulation behavior, regression failures, interpolator behavior, discretizer behavior, or model changes.
- Use `$lint-format-open-darts` for Python file edits before handoff.
- Use `$docs-open-darts` when editing `docs/`, Sphinx configuration, docstrings used by docs, or documentation with behavior impact.
- Use `$gitlab-cicd-open-darts` when touching `.gitlab-ci.yml`, `.cicd/jobs/`, release/deploy rules, or CI artifact flow.
- Use `$debug-profile-open-darts` when investigating crashes, leaks, memory issues, slowdowns, or profiling data.
- Use `$release-readiness-open-darts` when preparing a release, reviewing a version bump or tag, or assessing whether user-visible compatibility, packaging, or deployment changes are safe to ship.
- Use `$changelog-open-darts` after significant modifications (user-visible behavior, models, physics, solvers, build/CI, API changes) to add a brief `CHANGELOG.md` entry that links the MR and/or commit; record API changes in its Breaking changes section.
- Use `$code-comments-open-darts` when writing or editing code comments, docstrings, or commit messages: history and evidence go in the commit message, comments describe the code as it stands now.
- Use `$reservoir-simulation-knowledge` before designing, sizing or judging any simulation, ensemble, sensitivity or P10/P50/P90 study, then `$ensemble-study-open-darts` to run it through `workflows/`.
- Property-field priors (`geology-knowledge`, `geomodel-open-darts` for `GeostatField`) and time-lapse seismic (`seismic-monitoring-knowledge`, `seismic-monitoring-clrm`) are skills of the application repository agentic-clrm (`.agents/skills`); load them from there for such studies.
- Use `$data-assimilation-knowledge` before any history match or calibration, then `$history-matching-open-darts` to run ES-MDA (well and map data) or the adjoint spike.
- Use `$optimization-knowledge` before any placement or control optimization, then `$optimization-open-darts` to run the search.
- Use `$geothermal-knowledge` (with `$optimization-knowledge` or `$reservoir-simulation-knowledge`) before any EGS design, uncertainty or optimization study, then the tooling skill (`$optimization-open-darts` or `$ensemble-study-open-darts`).

### Knowledge and tooling skills

- A `<domain>-knowledge` skill holds what is true regardless of software (concepts, decision rules with their thresholds, pitfalls, what to report, references) and names no command, key or file of the tooling; the tooling skill paired with it (`ensemble-study-open-darts`, `history-matching-open-darts` and `optimization-open-darts` here, `geomodel-open-darts` and `seismic-monitoring-clrm` in agentic-clrm) holds the commands, keys, outputs, adapters and limits of the code and restates no rule, it names the knowledge skill to read first. The other skills (build, test, lint, docs, CI, release, model workflow and the like) are outside this pairing.
- Every skill of the two kinds keeps a `CHANGELOG.md` (version, date, what changed) so that the growth of knowledge and of tooling can be followed separately; a rule learned from a study goes into the knowledge skill, a new key or output into the tooling skill.
- Every rule and number of a knowledge skill carries a status label: `[identity]` (a physical or mathematical identity), `[published: author year]`, `[practice]` (a rule of thumb without a single source), `[local: case]` (measured on one case of this project) or `[provisional]` (a threshold chosen here, to be calibrated). A rule learned from a study enters as `[local]` or `[provisional]` and is promoted only with evidence: a published source or several cases.

### Compatibility rules

- Preserve user-visible Python API and CLI behavior when practical.
- If exported constructor signatures, dataclass-like parameter ordering, CLI flags, file formats, or packaging requirements must change, call out the compatibility impact explicitly and add focused validation coverage.
- Treat supported Python versions, wheel availability, and optional solver/backend requirements as release-critical compatibility surfaces.

### Validate skill trees

```bash
python helper_scripts/sync_agent_skills.py --check
```

### Sync skill trees

```bash
python helper_scripts/sync_agent_skills.py
```

### Lint Python files

```bash
pre-commit run -v --files <absolute-path-to-file> --show-diff-on-failure
```

### Run a model

```bash
darts <script_path_name>
```

### Debug a model

```bash
gdb --args darts <script_path_name>
cuda-gdb --args darts <script_path_name>
```

### Build/install Python package locally (from repo root)

```bash
./helper_scripts/install_darts.sh -e
```

### Git rules

- Baseline branch is `development`
- Keep commits focused and include a brief but descriptive message.
