---
name: test-open-darts
description: Execute open-DARTS regression and component tests, including model suite, interpolator tests, discretizer tests, and ctest. Use when validating behavioral changes or reproducing test failures.
---

# Test open-DARTS

Use this skill for regression-safe validation.
Use the session conda environment. If the prompt defines one, use it. Otherwise, create and activate one session-level conda environment once, then reuse it across the rest of the session.

## Steps

1. Confirm the session conda environment is active; create it once if needed.
2. Run the model regression suite.
3. Run interpolator and discretizer tests.
4. Collect logs and identify failing model categories.

## Primary commands

- Model suite: `cd models && darts run_test_suite2.py LOG`
- Interpolator tests: `cd tests/engines/src/interpolation && darts test_interpolation.py`
- Discretizer tests: `cd discretizer/tests/compare_discretizers && darts main.py`
- Windows Debug builds: put `helper_scripts\no_crash_dialogs` on `PYTHONPATH` for every non-interactive run (tests, models, pytest), so a failed CRT assertion or a crash prints to stderr and exits instead of opening a modal "Abort / Retry / Ignore" or "debug" dialog that blocks the run: `$env:PYTHONPATH = "<repo>\helper_scripts\no_crash_dialogs;$env:PYTHONPATH"` (PowerShell). Exit code 3 or `-1073740791` (0xC0000409) with an `Assertion failed` line on stderr is such a failure.

## Reference

Read `references/testing.md` for test matrix, artifacts, and troubleshooting.
