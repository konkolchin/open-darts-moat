# Skill: Build open-DARTS

## Overview

open-DARTS is a hybrid Python/C++ project. Building involves two phases:
1. **C++ extensions** — compiled via CMake (engines, discretizer, linear_solvers).
2. **Python package** — installed via pip/setuptools from `pyproject.toml`.

---

## Prerequisites

- Python >= 3.10 (tested on 3.10–3.13)
- CMake >= 3.26
- C++20-capable compiler: GCC, Clang, or MSVC
- Git (for submodule checkout)
- pip, setuptools >= 70, wheel

Optional:
- Conda (for Reaktoro chemistry library)
- CUDA toolkit (for GPU builds)
- `bos_solvers` library (for MT and GPU configurations)

---

## Conda Environment Policy

Use a prompt-defined conda environment when the task or user already names one.
Otherwise create and activate one session-level environment at the first build,
install, test, debug, docs, or lint step, then reuse it across all skills for
the rest of the session.

Default session environment:

```bash
conda create -y -n open-darts-session python=3.11
conda activate open-darts-session
```

Guidance:

- Prefer Python 3.11 unless the task explicitly targets a different supported
  version.
- Keep build, install, test, lint, docs, and follow-up smoke tests in the same
  session environment.
- When using `-p` for Reaktoro, stay on Python 3.10-3.12.

---

## Quick Start: Full Build + Install (Linux)

From the repo root:

```bash
# Full build: submodules, thirdparty libs, C++ extensions, Python wheel, install
./helper_scripts/build_darts_cmake.sh -c -w -p -m -j 8
```

Key flags for `build_darts_cmake.sh`:

| Flag | Description |
|---|---|
| `-c` | Clean build (removes `build/` directory first) |
| `-w` | Generate Python wheel in `dist/` |
| `-t` | Enable C++ testing (ctest) |
| `-m` | Multi-threaded build (requires bos_solvers via `-a` or `-b`) |
| `-G` | GPU build (requires CUDA + bos_solvers) |
| `-v` | Valgrind build: Debug type, optimized with debug info |
| `-T` | ThreadSanitizer build for `helper_scripts/tsan_check.py`; use with `-g clang++` and LLVM libomp, not with `-G` |
| `-r` | Skip rebuilding thirdparty libraries |
| `-a` | Fetch private bos_solvers from artifacts (CI use) |
| `-b PATH` | Path to pre-compiled bos_solvers |
| `-d MODE` | Build type: `Release` (default) or `Debug` |
| `-j N` | Parallel compilation threads (default: 8) |
| `-g VER` | Specify compiler, e.g. `-g g++-13` |
| `-p` | Build + install IPhreeqc and Reaktoro (conda required) |
| `-v` | Valgrind-compatible build (forces Debug) |

---

## GPU: Full Build + Install (Linux)

From the repo root:

```bash
# Full GPU build: submodules, thirdparty libs, C++ extensions, Python wheel, install
./helper_scripts/build_install_darts_gpu.sh -c -p -j 24
```

Key flags for `build_install_darts_gpu.sh`:

| Flag | Description |
|---|---|
| `-c` | Clean build (removes `build/` directory first) |
| `-r` | Skip rebuilding thirdparty libraries |
| `-d MODE` | Build type: `Release` (default) or `Debug` |
| `-j N` | Parallel compilation threads (default: 8) |
| `-p` | Build + install IPhreeqc and Reaktoro (conda required) |

---

## Quick Install (Editable Mode, No Full Rebuild)

If C++ extensions are already compiled (the `build/` directory exists):

```bash
./helper_scripts/install_darts.sh -e -j8
```

Flags:
- `-e` — editable pip install (changes to Python code take effect immediately)
- `--with-deps` — also install Python dependencies
- `-jN` — parallel make threads

This script runs `make -j8` in the existing `build/` directory, then installs
the Python package.

---

## Debug Build

```bash
# Debug full build: submodules, thirdparty libs, C++ extensions, Python wheel, install
./helper_scripts/build_darts_cmake.sh -c -w -p -d Debug -j 8
```

```bash
# Debug GPU full build: submodules, thirdparty libs, C++ extensions, Python wheel, install
./helper_scripts/build_install_darts_gpu.sh -c -p -d Debug -j 24
```

## Valgrind-Compatible Build

```bash
# Debug full build for valgrind checks: submodules, thirdparty libs, C++ extensions, Python wheel, install
./helper_scripts/build_darts_cmake.sh -c -w -p -v -j 8
```

---

## ThreadSanitizer Build

```bash
# Clang + LLVM libomp, as the CI job build-linux-valgrind-tsan (add -v for the one build that valgrind-check also uses)
./helper_scripts/build_darts_cmake.sh -c -w -m -p -T -g clang++ -j 8
```

The result is checked with `helper_scripts/tsan_check.py` (see the debug-profile skill).

---

## Windows Build

```cmd
helper_scripts\build_darts_cmake.bat [options]
helper_scripts\install_darts.bat
```

Windows uses MSVC compiler with `/MP` and `/std:c++20` flags.

A Windows Debug build (`-d Debug`) opens modal CRT assertion and crash dialogs that block non-interactive runs; put `helper_scripts\no_crash_dialogs` on `PYTHONPATH` when running tests or models with it (see the debug-profile-open-darts skill).

---

## Build Outputs

- Compiled `.so`/`.pyd` files are installed into `darts/` directory
- Python wheel goes to `dist/` (when `-w` flag is used)
- Build logs: `make_darts.log`, `make_hypre.log`, `make_superlu.log`
- Build info: `darts/build_info.txt` (generated by `darts/print_build_info.py`)

---

## Troubleshooting

| Problem | Solution |
|---|---|
| CMake can't find Python | Ensure correct Python is first in `PATH`; use conda env |
| Missing pybind11 | Run `git submodule update --init --recursive` |
| SuperLU build fails on macOS | Use the macOS-specific `conf.mk` and `make.inc` |
| "OPENDARTS_CONFIG MT requires bos_solvers" | Use `-a` flag or provide `-b /path/to/solvers` |
| Old build artifacts | Use `-c` flag for clean build |
| Reaktoro not found | Activate conda env, use `-p` flag, Python must be < 3.13 |

---

## Dependency Installation

```bash
# Install Python tooling and optional dependency groups
./helper_scripts/install_darts_dev.sh
# or
pip install -e .[dev,docs,linear_solvers]

# Install Reaktoro (requires conda, Python 3.10-3.12)
conda install -c conda-forge reaktoro
```
