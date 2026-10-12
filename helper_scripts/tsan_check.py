"""ThreadSanitizer data-race check, run under CHECK_DATA_RACES=1 CI jobs.

Mirrors helper_scripts/valgrind_check.py's structure and conventions -- see
that file for the general pattern this follows (per-model subprocess, log
parsing rather than trusting the tool's own exit code, one summary file per
model). The two differ in what they check (leaks vs. races). The model list
mirrors valgrind_check.py's, except the geomechanics models: that engine has
no OpenMP support yet (with >1 thread it exits 0 without running the model,
a silent false "0 races"), and those models' Model() needs main.py's setup.

Requires a build with -T / ENABLE_TSAN=ON (helper_scripts/build_darts_cmake.sh).
CI uses -A (Clang + LLVM libomp, no compile-time ignorelist) with TSAN_ARCHER=1;
see the TSAN_ARCHER notes below. A GCC/libgomp build can only run without Archer.
"""

import glob
import importlib
import os
import re
import shutil
import subprocess
import sys
import time

tsan_models = [
    '2ph_comp',
    '2ph_comp_solid',
    '2ph_do',
    '2ph_geothermal',
    '2ph_geothermal_mass_flux',
    '2ph_do_thermal_mpfa',
    '3ph_comp_w',
    '3ph_do',
    '3ph_bo',
    'Uniform_Brugge',
    'Chem_benchmark_new',
    'CCS',
    'GeoRising',
    'CoaxWell',
    'chemistry/carbonated_water',
]

# if the user passed extra models, append them (comma-separated):
extra = os.environ.get('APPEND_TSAN_MODEL')
if extra:
    for m in extra.split(','):
        m = m.strip()
        if m and m not in tsan_models:
            tsan_models.append(m)

# folder with logs to be reported
log_folder = os.path.join('models', '_tsan_logs')

# ThreadSanitizer suppressions file: known runtime/library false positives,
# not application bugs -- see the file itself for the reasoning behind each
# entry.
suppression_file = 'helper_scripts/tsan.supp'

# Suppressions used instead when Archer is active (see below): only the two
# patterns that still report once OpenMP synchronization is visible to TSan.
archer_suppression_file = 'helper_scripts/tsan_archer.supp'

# Archer (LLVM's OpenMP-aware TSan tool, libarcher.so) makes TSan see OpenMP
# fork/join/barrier ordering, which removes the barrier-crossing false
# positives that tsan.supp otherwise has to hide. Needs a Clang build linked
# against LLVM libomp (GCC's libgomp has no OMPT/Archer support).
#   TSAN_ARCHER=auto (default): use Archer if libarcher.so is found
#   TSAN_ARCHER=1:              require Archer, fail if it is missing or inactive
#   TSAN_ARCHER=0:              never use Archer (GCC/libgomp mode, tsan.supp)
#   TSAN_ARCHER_LIB=<path>:     explicit libarcher.so path
#   TSAN_LIB=<path>:            explicit TSan runtime (libclang_rt.tsan-*.so / libtsan.so)
TSAN_ARCHER = os.environ.get('TSAN_ARCHER', 'auto').lower()

# Printed by libarcher when it attached to the process (needs verbose=1).
ARCHER_BANNER = 'Archer detected OpenMP application with TSan'

# how many threads to run each model with: >1 is required for the race to be
# reachable at all (darts.engines defaults to half the machine's cores unless
# OMP_NUM_THREADS is set, so this just pins it to something small and fixed
# for reproducible CI timing rather than relying on the runner's core count).
OMP_NUM_THREADS = os.environ.get('TSAN_OMP_NUM_THREADS', '4')

# How many simulated days to run each model for. Deliberately NOT
# m.data_ts.dt_first (valgrind_check.py's convention, via the shared
# run_model() below): a single tiny first step is enough to exercise most
# alloc/dealloc paths for leak detection, but empirically found to be far too
# short to reliably reach a second call into the same OpenMP-parallelized
# routines (GMRES's Krylov loop, HYPRE's AMG setup) that data races actually
# need -- a real local test run of dt_first alone found zero races and never
# even wrote a TSan log. 30 days (2ph_do's full configured runtime is 300)
# reliably exercises HYPRE/CPR + GMRES + engine init in ~15-45s under TSan.
RUN_DAYS = float(os.environ.get('TSAN_RUN_DAYS', '30'))

# Per-model wall-clock limit in seconds.
TSAN_TIMEOUT = int(os.environ.get('TSAN_TIMEOUT', '1800'))

RACE_PATTERN = re.compile(r'^WARNING: ThreadSanitizer: data race', re.MULTILINE)


def run_model(model):
    # add it also to system path to load modules
    sys.path.insert(0, os.path.abspath(r'.'))

    # clear any cached bytecode
    shutil.rmtree("__pycache__", ignore_errors=True)

    # import the model definition and run
    try:
        # assume model.py defines a class Model
        mod = importlib.import_module('model')
        m = mod.Model()
        m.init(platform='cpu')
        m.set_output()
        m.run(days=RUN_DAYS, save_well_data=False, save_reservoir_data=False)
        print(f"[OK] {model}")
        success = True
    except Exception as e:
        print(f"[FAIL] {model} -> {e}")
        success = False

    return success


def resolve_libtsan(prefer_clang=False):
    """Find the runtime TSan library to LD_PRELOAD, matching whichever
    compiler actually built it (the CI image's from-source GCC bundles its
    own; a plain system gcc/clang also each carry one). Not hardcoded: the
    exact .so version differs across toolchains and images. GCC ships
    libtsan.so, Clang libclang_rt.tsan-<arch>.so. With Archer the build is
    Clang's, so its runtime must be preferred over a system gcc's.
    TSAN_LIB=<path> overrides the search (used where no compiler is installed,
    e.g. a conda env that only has compiler-rt)."""
    explicit = os.environ.get('TSAN_LIB')
    if explicit:
        return explicit if os.path.exists(explicit) else None
    compilers = [os.environ.get('CC'), 'gcc', 'cc', 'clang']
    if prefer_clang:
        compilers = [os.environ.get('CC'), 'clang', 'gcc', 'cc']
    names = ['libtsan.so', 'libclang_rt.tsan-x86_64.so']
    for cc in compilers:
        if not cc or not shutil.which(cc):
            continue
        for name in names:
            try:
                path = (
                    subprocess.check_output([cc, f'-print-file-name={name}'])
                    .decode()
                    .strip()
                )
            except subprocess.CalledProcessError:
                continue
            if path and path != name and os.path.exists(path):
                return path
    return None


def resolve_archer():
    """Locate libarcher.so, or None. Search order: TSAN_ARCHER_LIB, the
    directory of the active Clang's libomp, then this Python's prefix (conda
    envs put libomp/libarcher in <prefix>/lib)."""
    explicit = os.environ.get('TSAN_ARCHER_LIB')
    if explicit:
        return explicit if os.path.exists(explicit) else None
    candidates = []
    clang = shutil.which(os.environ.get('CC', '')) or shutil.which('clang')
    if clang:
        try:
            omp = (
                subprocess.check_output([clang, '-print-file-name=libomp.so'])
                .decode()
                .strip()
            )
            if omp != 'libomp.so':
                candidates.append(os.path.join(os.path.dirname(omp), 'libarcher.so'))
                candidates.append(
                    os.path.join(os.path.dirname(omp), 'libarcher.so.bak')
                )
        except subprocess.CalledProcessError:
            pass
    candidates.append(os.path.join(sys.prefix, 'lib', 'libarcher.so'))
    candidates.append(os.path.join(sys.prefix, 'lib', 'libarcher.so.bak'))
    for c in candidates:
        if os.path.exists(c):
            return c
    return None


def analyze_log(log_path):
    """Count ThreadSanitizer data-race warnings surviving suppression."""
    try:
        content = open(log_path, errors='replace').read()
    except FileNotFoundError:
        return 0

    return len(RACE_PATTERN.findall(content))


def run_tsan_for_model(model, libtsan, archer_lib=None, timeout=TSAN_TIMEOUT):
    model_path = os.path.join('models', model)
    if not os.path.isdir(model_path):
        print(f"[SKIP] Model directory not found: {model_path}")
        return True  # failed

    abs_log_folder = os.path.abspath(log_folder)
    abs_suppression_file = os.path.abspath(
        archer_suppression_file if archer_lib else suppression_file
    )
    os.makedirs(abs_log_folder, exist_ok=True)

    log_path = os.path.join(abs_log_folder, f'{model}.tsan.log')
    prog_out = os.path.join(abs_log_folder, f'{model}.log')
    summary_file = os.path.join(abs_log_folder, f'{model}.summary.txt')
    # nested model names (e.g. chemistry/carbonated_water) need their log subfolder
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    py_snippet = (
        'import sys, os; '
        'from helper_scripts.tsan_check import run_model; '
        f'model_path = os.path.join("models", "{model}"); '
        'os.chdir(model_path); '
        f'sys.exit(0 if run_model(model="{model}") else 1)'
    )

    cmd = ['darts', '-c', py_snippet]

    print(f'Running ThreadSanitizer for model {model}...')
    starting_time = time.time()

    env = os.environ.copy()
    env['LD_PRELOAD'] = libtsan
    env['OMP_NUM_THREADS'] = OMP_NUM_THREADS
    if archer_lib:
        env['OMP_TOOL_LIBRARIES'] = archer_lib
        env['ARCHER_OPTIONS'] = 'verbose=1'
    # exitcode=0: don't let TSan's own exit-code-on-warning decide pass/fail --
    # this script derives that from the (suppression-aware) log content
    # instead, same reasoning as valgrind_check.py's --error-exitcode=0.
    env['TSAN_OPTIONS'] = (
        f'halt_on_error=0:exitcode=0:history_size=7:'
        f'suppressions={abs_suppression_file}:log_path={log_path}'
    )

    timed_out = False
    proc = None
    with open(prog_out, 'w') as out_f:
        try:
            proc = subprocess.run(
                cmd, stdout=out_f, stderr=subprocess.STDOUT, env=env, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            # A racy program can hang (e.g. a corrupted shared structure), so
            # keep going: the per-PID logs written before the kill still have
            # to be merged and counted, otherwise the races that caused the
            # hang are lost from the artifacts.
            print(f'ERROR: timeout running TSan for model {model}')
            timed_out = True

    # TSAN_OPTIONS log_path=<path> writes one file per process, suffixed with
    # its PID (<path>.<pid>); merge them the same way valgrind_check.py merges
    # its per-PID logs, so the artifact stays one file per model.
    parts = sorted(glob.glob(f'{log_path}.*'))
    if parts:
        with open(log_path, 'w') as merged:
            for part in parts:
                with open(part, errors='replace') as pf:
                    merged.write(pf.read())
                os.remove(part)

    # A model that failed before OpenMP started (missing dependency, exception)
    # never prints the Archer banner; report its exit code and output below
    # rather than blaming Archer.
    model_ok = proc is not None and proc.returncode == 0
    if archer_lib and not timed_out and model_ok:
        # A silent no-op Archer (e.g. build linked against libgomp, which
        # ignores OMP_TOOL_LIBRARIES) would leave every barrier false positive
        # unsuppressed, or worse, hide nothing and mislead: fail loudly.
        try:
            banner_seen = ARCHER_BANNER in open(prog_out, errors='replace').read()
        except FileNotFoundError:
            banner_seen = False
        if not banner_seen:
            print(
                f'[FAIL] Archer requested ({archer_lib}) but not active for model {model}: '
                'is the build a Clang build linked against LLVM libomp?'
            )
            return True

    n_races = analyze_log(log_path)
    with open(summary_file, 'w') as sf:
        sf.write(f'ThreadSanitizer summary for model: {model}\n')
        sf.write(f'Archer: {archer_lib or "off"}\n')
        sf.write(f'Data races (post-suppression): {n_races}\n')

    elapsed = time.time() - starting_time

    if timed_out:
        print(
            f'[FAIL] {model} timed out after {elapsed:.2f} s; '
            f'ThreadSanitizer reported {n_races} data race(s) before the timeout'
        )
        return True  # failed
    if proc.returncode != 0:
        print(
            f'[FAIL] {model} returned exit code {proc.returncode},\t\t{elapsed:.2f} s'
        )
        try:
            with open(prog_out, errors='replace') as pf:
                tail = pf.read().splitlines()[-20:]
            print(f'--- last lines of {prog_out} ---')
            print('\n'.join(tail))
        except OSError:
            pass
        return True  # failed: model itself errored/crashed
    elif n_races != 0:
        print(
            f'[FAIL] ThreadSanitizer found {n_races} data race(s) for model {model},\t\t{elapsed:.2f} s'
        )
        return True  # failed: found races
    else:
        print(f'[OK] TSan check finished for {model},\t\t{elapsed:.2f} s')
        return False  # success


def main():
    if TSAN_ARCHER not in ('auto', '0', '1'):
        print(f'Error: TSAN_ARCHER must be auto, 0 or 1, got {TSAN_ARCHER!r}')
        sys.exit(1)

    archer_lib = None if TSAN_ARCHER == '0' else resolve_archer()
    if TSAN_ARCHER == '1' and not archer_lib:
        print(
            'Error: TSAN_ARCHER=1 but libarcher.so was not found (set TSAN_ARCHER_LIB)'
        )
        sys.exit(1)
    print(f'Archer: {archer_lib or "off (using tsan.supp for OpenMP false positives)"}')

    libtsan = resolve_libtsan(prefer_clang=bool(archer_lib))
    if not libtsan:
        print(
            'Error: could not locate the TSan runtime via any of gcc/cc/clang -print-file-name'
        )
        sys.exit(1)
    print(f'Using TSan runtime: {libtsan}')

    supp = archer_suppression_file if archer_lib else suppression_file
    if not os.path.exists(supp):
        print(f'Error: suppression file not found: {supp}')
        sys.exit(1)

    os.makedirs(log_folder, exist_ok=True)

    all_ok = True
    for model in tsan_models:
        result = run_tsan_for_model(model, libtsan, archer_lib)
        if result:
            all_ok = False

    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
