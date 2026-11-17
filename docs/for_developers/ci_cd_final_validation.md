# Final validation in CI/CD: Valgrind and ThreadSanitizer

The `final_validation` stage checks the C++ code for memory errors (Valgrind) and for data races in the OpenMP code
(ThreadSanitizer, TSan). Both checks need an instrumented build, so it is built once and shared.

## Jobs

| Job | What it does |
|---|---|
| `build-linux-valgrind-tsan` | One build for both checks: Clang ThreadSanitizer for Archer (`-T`) in the Debug type of a valgrind build (`-v`). Also builds `libtsan_stub.so`, `libtsan_canary.so` and `libvalgrind_canary.so` next to the wheel in `dist/` |
| `valgrind-check` | Runs the models under Valgrind Memcheck with the wheel and `libtsan_stub.so`, after `libvalgrind_canary.so` as a positive control: invalid reads and writes, uninitialized values |
| `tsan-check` | Runs the models with the same wheel, the real TSan runtime and Archer, and `libtsan_canary.so` as a positive control: data races |

The job files are in `.cicd/jobs/` (`build-linux-valgrind-tsan.yml`, `valgrind-check.yml`, `tsan-check.yml`). The rules
shared by the build and its two checks are in `valgrind-check.yml`, so a check never runs where the build does not.

```
        ┌───────────────────────────────────────────┐
        │         build-linux-valgrind-tsan         │
        │  clang + -fsanitize=thread, Archer (-T),  │
        │  Debug type of a valgrind build (-v)      │
        └─────────────────────┬─────────────────────┘
                              │ artifacts in dist/: wheel (TSan-instrumented),
                              │ libtsan_stub.so, libvalgrind_canary.so,
                              │ libtsan_canary.so
              ┌───────────────┴───────────────┐
              ▼                               ▼
 ┌─────────────────────────────┐ ┌─────────────────────────────────┐
 │        valgrind-check       │ │            tsan-check           │
 │ under Memcheck, uses:       │ │ uses:                           │
 │  • wheel                    │ │  • wheel                        │
 │  • libtsan_stub.so          │ │  • libtsan_canary.so            │
 │    (no-op TSan runtime)     │ │    (deliberate data race)       │
 │  • libvalgrind_canary.so    │ │  • real TSan runtime            │
 │    (deliberate heap overrun)│ │    (compiler-rt) + Archer       │
 │                             │ │    (libarcher.so), from conda   │
 ├─────────────────────────────┤ ├─────────────────────────────────┤
 │ finds: invalid reads/writes,│ │ finds: data races in OpenMP code│
 │ uninitialized values        │ │                                 │
 └─────────────────────────────┘ └─────────────────────────────────┘
```

## Files

| File | Purpose | Used or called by |
|---|---|---|
| `.gitlab-ci.yml` | Stage `final_validation`, `TSAN_LLVM_VERSION`, the trigger variable `RUN_FINAL_VALIDATION` | includes the three job files below |
| `.cicd/jobs/build-linux-valgrind-tsan.yml` | The shared build: wheel, `libtsan_stub.so` and the two canaries into `dist/` | `.gitlab-ci.yml`; its artifacts go to both checks (`needs`) |
| `.cicd/jobs/valgrind-check.yml` | The `valgrind-check` job, the shared `before_script` (`.linux-profiler-base`) and the shared rules (`.final-validation-*`) | `.gitlab-ci.yml`; `tsan-check.yml` and the build job reuse its parts |
| `.cicd/jobs/tsan-check.yml` | The `tsan-check` job | `.gitlab-ci.yml`; includes `valgrind-check.yml` |
| `helper_scripts/build_darts_cmake.sh` | Build driver; `-T` is the TSan build, `-v` the Valgrind build | the build job script |
| `CMakeLists.txt` | Options `ENABLE_TSAN` (`-fsanitize=thread`) and `ENABLE_VALGRIND` (`-g -O2`, SIMD limited to what Valgrind runs) | `build_darts_cmake.sh` passes them |
| `helper_scripts/valgrind_check.py` | Runs the models under Memcheck, canary first | `valgrind-check` job |
| `helper_scripts/valgrind-python.supp` | Memcheck suppressions for known glibc, CPython and numpy false positives | `valgrind_check.py` (`--suppressions`) |
| `helper_scripts/valgrind_canary.c` | Deliberate heap overrun | built by the build job; loaded by `valgrind_check.py` (`VALGRIND_CANARY`) |
| `helper_scripts/tsan_stub.c` | No-op TSan runtime for Valgrind | built by the build job; preloaded by `valgrind_check.py` (`TSAN_STUB_LIB`) |
| `helper_scripts/tsan_check.py` | Runs the models under TSan with Archer, canary first | `tsan-check` job; `valgrind_check.py` imports its instrumentation scan |
| `helper_scripts/tsan_archer.supp` | TSan suppressions, exact function names only | `tsan_check.py` |
| `helper_scripts/tsan_canary.cpp` | Deliberate data race | built by the build job; loaded by `tsan_check.py` (`TSAN_CANARY`) |
| `helper_scripts/valgrind_suppressions.sh` | awk script that extracts suppression blocks from Valgrind output | by hand when writing `valgrind-python.supp`; not called by CI |

## Why one build, and why a stub

Every load, store and atomic of a wheel compiled with `-fsanitize=thread` calls into the TSan runtime
(`__tsan_read4`, `__tsan_write8`, ...). The real runtime cannot run under Valgrind: it reserves terabytes of shadow
memory at fixed addresses and replaces `malloc`, both of which Valgrind has to control itself. Without a way around
that, Valgrind would need a second, uninstrumented build.

`helper_scripts/tsan_stub.c` is that way around: a library that exports the same entry points as the TSan runtime and
does nothing in them.

```
 tsan-check (real runtime)             valgrind-check (stub)

  app ──► __tsan_write4(p)              app ──► __tsan_write4(p)
              │                                     │
              ▼                                     ▼
   libclang_rt.tsan                       libtsan_stub.so
   • shadow memory at fixed addresses     • the access hooks are empty
   • replaces malloc                      • memory and atomic entry points
   → compares thread clocks,                do the operation themselves
     reports a race                       → the code behaves as if it were
                                            uninstrumented, so Memcheck
   ✗ cannot run under Valgrind              still sees every heap block
                                            and every load and store
```

`valgrind_check.py` preloads the stub (`TSAN_STUB_LIB`) in place of the real runtime. An entry point that the compiler
emits but the stub lacks fails the import with `undefined symbol`, never silently. The stub does every atomic
sequentially consistent, which is never weaker than the order the code asked for. It is compiled without
`-fsanitize=thread`.

## The canaries

Each check first runs a small library with a deliberate error and fails unless the tool reports it. A green job
therefore means that the tool ran and was able to see errors; a setup that silently detects nothing would fail instead
of passing.

- `libtsan_canary.so` (`helper_scripts/tsan_canary.cpp`) contains a data race, built with the same compiler and TSan
  flags as the wheel. `tsan_check.py` requires TSan, with Archer attached, to report it.
- `libvalgrind_canary.so` (`helper_scripts/valgrind_canary.c`) writes one byte past a heap block, built with `-g -O0`.
  `valgrind_check.py` loads it through the same command, preloads and suppression file as the models and requires
  Memcheck to report `Invalid write of size 1` with a line of `valgrind_canary.c`. The line shows that Valgrind can read
  the debug info of the build. The runs are logged in `canary.log` and `canary.vg.log` next to the model logs.

Both libraries are passed by environment variable (`TSAN_CANARY`, `VALGRIND_CANARY`); a missing one stops the check.

## Version coupling

`TSAN_LLVM_VERSION` pins `clangxx`, `llvm-openmp` and `compiler-rt` to one LLVM version. The wheel is linked against
that libomp, and the TSan runtime and `libarcher.so` must match the clang that built the wheel. The check jobs run in
the `linux-builder` image with a conda environment built from `TSAN_LLVM_VERSION`, with each tool added through
`CHECK_PACKAGES` (`valgrind=3.24.0` or `compiler-rt`). The image's own Valgrind (3.13) cannot read the DWARF 5 debug
info that Clang writes.

## Assumptions and limits

The stub (`helper_scripts/tsan_stub.c`) assumes:

- **Its entry points are the ones the compiler emits.** A newer Clang or another flag (for example
  `-tsan-distinguish-volatile`) can need more. The import then fails with `undefined symbol`, so run `valgrind-check`
  after every `TSAN_LLVM_VERSION` bump. There are no 128-bit atomics, volatile hooks or dynamic annotations today.
- **Its signatures match compiler-rt's.** A changed signature still links but passes the wrong arguments.
- **LP64 Linux.** `uptr` is `unsigned long`, and the 8/16/32/64-bit atomics are `char/short/int/long`.
- **Only the operations TSan replaces need doing.** The access hooks are called in addition to the load or store, so
  they are empty; the atomics and `__tsan_memcpy/memmove/memset` replace the operation, so the stub performs it.
  Atomics are all sequentially consistent, which Memcheck does not distinguish.
- **Nothing in the process needs real TSan state.** Archer is turned off with `OMP_TOOL=disabled`.

Sharing one build means:

- `valgrind-check` tests a Clang build on LLVM libomp with TSan instrumentation, not the GCC and libgomp wheels that
  ship. A memory error specific to those is not covered.
- Valgrind serializes threads, so it finds memory errors, not races; `tsan-check` finds the races.
- `tsan-check` sees the optimized Debug codegen of the `-v` build. A race that appears only at release optimization
  may be missed.
- `tsan-check` sees races in the open-DARTS extensions only. HYPRE and SuperLU are built without
  `-fsanitize=thread`, so races inside them are not reported.
- `libvalgrind_canary.so` is built without TSan, so it shows that Memcheck runs and reads the debug info, but does not
  exercise the operations the stub replaces.

## Running locally

Linux only, from the repository root. Both checks need a Clang build against LLVM libomp: GCC's libgomp has no Archer.
The LLVM version is `TSAN_LLVM_VERSION` in `.gitlab-ci.yml`.

```bash
# the toolchain of CI in one conda env
conda create -n darts-tsan -c conda-forge python clangxx=23.1.3 llvm-openmp=23.1.3 compiler-rt=23.1.3     valgrind=3.24.0 sysroot_linux-64=2.17
conda activate darts-tsan
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib"
export CC="$CONDA_PREFIX/bin/clang" CXX="$CONDA_PREFIX/bin/clang++"

# one build for both checks; CI uses -j 1 because Clang with TSan needs a lot of memory at a higher -j
./helper_scripts/build_darts_cmake.sh -c -w -m -j 1 -T -v -g "$CXX" -p
pip install dist/*.whl

# the stand-in runtime and the canaries, as in build-linux-valgrind-tsan.yml
$CC -O2 -fPIC -shared -o dist/libtsan_stub.so helper_scripts/tsan_stub.c
$CXX -g -O1 -fopenmp -fPIC -shared -fsanitize=thread helper_scripts/tsan_canary.cpp -o dist/libtsan_canary.so
$CC -g -O0 -fPIC -shared -o dist/libvalgrind_canary.so helper_scripts/valgrind_canary.c

TSAN_CANARY=$PWD/dist/libtsan_canary.so python helper_scripts/tsan_check.py
TSAN_STUB_LIB=$PWD/dist/libtsan_stub.so VALGRIND_CANARY=$PWD/dist/libvalgrind_canary.so     python helper_scripts/valgrind_check.py
```

Logs are in `models/_tsan_logs/` and `models/_valgrind_logs/`. A GCC `-v` build, without `-T`, needs no stub for
`valgrind-check`, but the canary is always required.

Variables with defaults, for local use:

| Name | Default | Purpose | Used in |
|---|---|---|---|
| `TSAN_LIB` | `libclang_rt.tsan-x86_64.so` under `<prefix>/lib` | TSan runtime | `tsan_check.py` |
| `TSAN_ARCHER_LIB` | `libarcher.so[.bak]` under `<prefix>/lib` | Archer | `tsan_check.py` |
| `APPEND_TSAN_MODEL` | none | Extra models, comma-separated | `tsan_check.py` |
| `TSAN_OMP_NUM_THREADS` | `4` | Threads per model | `tsan_check.py` |
| `TSAN_RUN_DAYS` | `30` | Simulated days per model | `tsan_check.py` |
| `TSAN_TIMEOUT` | `1800` | Wall-clock limit per model, in seconds | `tsan_check.py` |
| `APPEND_VALGRIND_MODEL` | none | Extra models, comma-separated | `valgrind_check.py` |

## CI variables

Set in `.gitlab-ci.yml` and in the `variables:` of the job files. The scripts have further variables with defaults
(see the `Environment:` docstring of `tsan_check.py`).

| Name | Value | Purpose | Used in |
|---|---|---|---|
| `TSAN_LLVM_VERSION` | `23.1.3` | One LLVM version for the compiler that builds the wheel, the libomp the wheel is linked against, and the TSan runtime with Archer | `build-linux-valgrind-tsan.yml`, `valgrind-check.yml`, `tsan-check.yml` |
| `CHECK_PACKAGES` | `valgrind=3.24.0` (`valgrind-check`) | Tool the check adds to its conda env; the image's own Valgrind 3.13 cannot read Clang's DWARF 5 debug info | `valgrind-check.yml` |
| `CHECK_PACKAGES` | `compiler-rt=${TSAN_LLVM_VERSION}` (`tsan-check`) | Tool the check adds to its conda env: the TSan runtime, in the version of the clang that built the wheel | `valgrind-check.yml` |
| `TSAN_STUB_LIB` | `dist/libtsan_stub.so` | No-op TSan runtime that `valgrind-check` preloads in place of the real one | `valgrind_check.py` |
| `VALGRIND_CANARY` | `dist/libvalgrind_canary.so` | Deliberate heap overrun that `valgrind-check` must see reported before any model | `valgrind_check.py` |
| `TSAN_CANARY` | `dist/libtsan_canary.so` | Deliberate data race that `tsan-check` must see reported before any model | `tsan_check.py` |

The library paths are under `${CI_PROJECT_DIR}`. `CHECK_PACKAGES` is read by the shared `before_script` only; the
scripts do not use it.
