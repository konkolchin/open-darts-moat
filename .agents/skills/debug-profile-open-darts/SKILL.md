---
name: debug-profile-open-darts
description: Debug and profile open-DARTS with Debug builds, Valgrind, VTune, and built-in timers. Use when diagnosing crashes, leaks, regressions, or runtime hotspots.
---

# Debug and Profile

Use this skill for root-cause analysis and performance investigation.
Use the session conda environment. If the prompt defines one, use it. Otherwise, create and activate one session-level conda environment once, then reuse it across the rest of the session.

## Steps

1. Confirm the session conda environment is active; create it once if needed.
2. Build with appropriate instrumentation (Debug or Valgrind mode).
3. Reproduce the issue on a targeted model.
4. Capture and summarize diagnostics (logs, leak reports, hotspot reports).

## Primary commands

- Debug build: `./helper_scripts/build_darts_cmake.sh -c -d Debug -j 8`
- Valgrind build: `./helper_scripts/build_darts_cmake.sh -c -v -j 8`
- GDB launch: `gdb --args darts <script_path_name>`
- CUDA-GDB launch: `cuda-gdb --args darts <script_path_name>`
- Valgrind run set: `python helper_scripts/valgrind_check.py`
- VTune run set: `python helper_scripts/vtune_profiling.py`
- Windows Debug builds: put `helper_scripts\no_crash_dialogs` on `PYTHONPATH` for every non-interactive run (tests, models, pytest), so a failed CRT assertion or a crash prints to stderr and exits instead of opening a modal "Abort / Retry / Ignore" or "debug" dialog that blocks the run: `$env:PYTHONPATH = "<repo>\helper_scripts\no_crash_dialogs;$env:PYTHONPATH"` (PowerShell). Exit code 3 or `-1073740791` (0xC0000409) with an `Assertion failed` line on stderr is such a failure.

## Reference

Read `references/debugging-and-profiling.md` for workflows and troubleshooting.
