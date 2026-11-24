"""ThreadSanitizer data-race check of open-DARTS models (the tsan-check CI job).

Each model runs in its own Python process with the TSan runtime preloaded and Archer (LLVM's
OpenMP-aware TSan tool, libarcher.so) attached, which lets TSan see the ordering OpenMP barriers,
forks and joins provide. A model fails on any ThreadSanitizer report left after the suppressions,
read from the TSan log rather than from the exit code. Before any model the check makes sure it can
see a race at all: every darts extension module must be instrumented, and a canary with a
deliberate race must be reported.

Needs a -T build (helper_scripts/build_darts_cmake.sh) made with Clang against LLVM libomp: GCC's
libgomp has no Archer, and without it the OpenMP synchronization shows up as races.

Environment:
    TSAN_CANARY           library built from helper_scripts/tsan_canary.cpp (required)
    TSAN_LIB              TSan runtime; default: libclang_rt.tsan-x86_64.so under <prefix>/lib
    TSAN_ARCHER_LIB       libarcher.so; default: <prefix>/lib/libarcher.so[.bak]
    APPEND_TSAN_MODEL     extra models, comma-separated
    TSAN_OMP_NUM_THREADS  threads per model (4)
    TSAN_RUN_DAYS         simulated days per model (30)
    TSAN_TIMEOUT          wall-clock limit per model in seconds (1800)
"""

import glob
import importlib
import importlib.util
import mmap
import os
import re
import shutil
import signal
import subprocess
import sys
import time

# The models of valgrind_check.py, except the geomechanics ones: that engine has no OpenMP support
# yet, and their Model() needs main.py's setup.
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
    '2ph_do_thermal',
    '2ph_hysteresis',
    'effect_of_potential_energy',
]
for m in os.environ.get('APPEND_TSAN_MODEL', '').split(','):
    if m.strip() and m.strip() not in tsan_models:
        tsan_models.append(m.strip())

log_folder = os.path.join('models', '_tsan_logs')
suppression_file = 'helper_scripts/tsan_archer.supp'

# Printed by libarcher when it attached to the process (needs ARCHER_OPTIONS=verbose=1).
ARCHER_BANNER = 'Archer detected OpenMP application with TSan'

# >1 thread is needed for a race to be reachable; a fixed count keeps CI timing reproducible.
OMP_NUM_THREADS = os.environ.get('TSAN_OMP_NUM_THREADS', '4')

# Simulated days per model. Not valgrind_check.py's single first timestep: a race needs a second
# call into the same parallel routines (GMRES iterations, HYPRE setup), which one tiny step rarely
# reaches.
RUN_DAYS = float(os.environ.get('TSAN_RUN_DAYS', '30'))

TSAN_TIMEOUT = int(os.environ.get('TSAN_TIMEOUT', '1800'))

# Every report kind counts, not only data races: also lock-order inversions, use of a destroyed
# mutex, signal-unsafe calls and so on.
REPORT_PATTERN = re.compile(r'^WARNING: ThreadSanitizer:', re.MULTILINE)
SUMMARY_PATTERN = re.compile(r'^SUMMARY: ThreadSanitizer:.*$', re.MULTILINE)


def run_model(model):
    """Run in the checked process, from the model folder: Model() for RUN_DAYS days."""
    sys.path.insert(0, os.path.abspath('.'))
    shutil.rmtree('__pycache__', ignore_errors=True)
    try:
        m = importlib.import_module('model').Model()
        m.init(platform='cpu')
        m.set_output()
        m.run(days=RUN_DAYS, save_well_data=False, save_reservoir_data=False)
        print(f'[OK] {model}')
        return True
    except Exception as e:
        print(f'[FAIL] {model} -> {e}')
        return False


def find_lib(env_var, names):
    """The path in `env_var`, else the first file named one of `names` under <prefix>/lib (the conda
    env with compiler-rt and llvm-openmp), else None."""
    if os.environ.get(env_var):
        return os.environ[env_var] if os.path.exists(os.environ[env_var]) else None
    for root, dirs, files in os.walk(os.path.join(sys.prefix, 'lib')):
        # site-packages has no runtimes
        dirs[:] = [d for d in dirs if not d.startswith('python')]
        for name in names:
            if name in files:
                return os.path.join(root, name)
    return None


def darts_dir():
    """Directory of the installed darts package, found without importing it (an import would load the
    extension modules into this process, which has no TSan runtime)."""
    spec = importlib.util.find_spec('darts')
    if spec is None or not spec.submodule_search_locations:
        return None
    return str(list(spec.submodule_search_locations)[0])


def extension_modules():
    """The extension modules of the installed darts; empty if darts is not installed."""
    root = darts_dir()
    if root is None:
        return []
    return glob.glob(os.path.join(root, '**', '*.cpython-*.so'), recursive=True)


def imports_tsan(path):
    """Whether the shared library at `path` calls the TSan hooks, i.e. was built with -fsanitize=thread."""
    with open(path, 'rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        return mm.find(b'__tsan_func_entry') >= 0


def uninstrumented_modules():
    """Extension modules of the installed darts that do not import the TSan hooks. A build without
    -fsanitize=thread still runs under the preloaded runtime, prints the Archer banner and reports nothing."""
    modules = extension_modules()
    if not modules:
        return ['darts extension modules (none found)']
    return [p for p in modules if not imports_tsan(p)]


def kill_process_group(proc, grace=10):
    """Stop the process and everything it started: SIGTERM to its process group, SIGKILL after `grace` s."""
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=grace)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        # members that outlived the leader, or a leader that ignored SIGTERM
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


def run_under_tsan(snippet, name, libtsan, archer, timeout):
    """Run `python -c snippet` with the TSan runtime preloaded and Archer attached.

    The interpreter is started directly, not through the `darts` launcher: the preload reaches the
    whole process tree, and a launcher (a /bin/sh script when pip's path is long, whose bash can crash
    under it) only adds a process that can fail or outlive a timeout. The process gets its own session,
    so a timeout stops everything it started before the logs are merged.

    Output goes to <log_folder>/<name>.log, TSan reports to <name>.tsan.log.
    Returns (exit code, or None on a timeout; TSan log text; output path).
    """
    out_path = os.path.abspath(os.path.join(log_folder, f'{name}.log'))
    log_path = os.path.abspath(os.path.join(log_folder, f'{name}.tsan.log'))
    os.makedirs(
        os.path.dirname(log_path), exist_ok=True
    )  # nested models (chemistry/...)
    for stale in glob.glob(f'{log_path}*'):
        os.remove(stale)

    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = os.pathsep.join(
        p for p in (env.get('LD_LIBRARY_PATH'), darts_dir()) if p
    )
    env['LD_PRELOAD'] = libtsan
    env['OMP_NUM_THREADS'] = OMP_NUM_THREADS
    env['OMP_TOOL_LIBRARIES'] = archer
    env['ARCHER_OPTIONS'] = 'verbose=1'
    # exitcode=0: pass/fail comes from the reports in the log, not from TSan's exit code
    env['TSAN_OPTIONS'] = (
        f'halt_on_error=0:exitcode=0:history_size=7:'
        f'suppressions={os.path.abspath(suppression_file)}:log_path={log_path}'
    )

    with open(out_path, 'w') as out:
        proc = subprocess.Popen(
            [sys.executable, '-c', snippet],
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # the reports written before the kill are still merged: they may explain the hang
            kill_process_group(proc)
            rc = None

    # log_path=<path> makes TSan write one file per process, <path>.<pid>: merge them into one
    text = ''
    for part in sorted(glob.glob(f'{log_path}.*')):
        with open(part, errors='replace') as f:
            text += f.read()
        os.remove(part)
    with open(log_path, 'w') as f:
        f.write(text)
    return rc, text, out_path


def check_canary(canary, libtsan, archer):
    """True if the setup sees the canary's deliberate race, with Archer attached."""
    snippet = (
        f'import ctypes; ctypes.CDLL({os.path.abspath(canary)!r}).tsan_canary_race()'
    )
    rc, text, out_path = run_under_tsan(snippet, 'canary', libtsan, archer, timeout=300)
    with open(out_path, errors='replace') as f:
        if ARCHER_BANNER not in f.read():
            print(
                f'Error: Archer ({archer}) did not attach: is darts linked against LLVM libomp?'
            )
            return False
    if not REPORT_PATTERN.search(text):
        print(
            f'Error: the canary {canary} (a deliberate data race) was not reported: '
            'the checks below would pass whatever the models do'
        )
        return False
    return True


def check_model(model, libtsan, archer):
    """Run `model` under TSan. Returns True if it failed."""
    if not os.path.isdir(os.path.join('models', model)):
        print(f'[SKIP] Model directory not found: models/{model}')
        return True
    print(f'Running ThreadSanitizer for model {model}...')
    snippet = (
        'import os, sys; '
        'from helper_scripts.tsan_check import run_model; '
        f'os.chdir(os.path.join("models", "{model}")); '
        f'sys.exit(0 if run_model(model="{model}") else 1)'
    )
    start = time.time()
    rc, text, out_path = run_under_tsan(snippet, model, libtsan, archer, TSAN_TIMEOUT)
    elapsed = time.time() - start
    n_reports = len(REPORT_PATTERN.findall(text))
    with open(os.path.join(log_folder, f'{model}.summary.txt'), 'w') as f:
        f.write(f'ThreadSanitizer summary for model: {model}\n')
        f.write(f'ThreadSanitizer reports (post-suppression): {n_reports}\n')

    if rc is None:
        print(
            f'[FAIL] {model} timed out after {elapsed:.2f} s; {n_reports} report(s) before the timeout'
        )
        return True
    if rc != 0:
        print(f'[FAIL] {model} returned exit code {rc},\t\t{elapsed:.2f} s')
        with open(out_path, errors='replace') as f:
            print(f'--- last lines of {out_path} ---')
            print('\n'.join(f.read().splitlines()[-20:]))
        return True
    if n_reports:
        print(
            f'[FAIL] ThreadSanitizer found {n_reports} report(s) for model {model},\t\t{elapsed:.2f} s'
        )
        for line in sorted(set(SUMMARY_PATTERN.findall(text))):
            print(f'    {line}')
        return True
    print(f'[OK] TSan check finished for {model},\t\t{elapsed:.2f} s')
    return False


def main():
    libtsan = find_lib('TSAN_LIB', ['libclang_rt.tsan-x86_64.so'])
    archer = find_lib('TSAN_ARCHER_LIB', ['libarcher.so', 'libarcher.so.bak'])
    canary = os.environ.get('TSAN_CANARY')
    for what, value in (
        ('the TSan runtime (set TSAN_LIB)', libtsan),
        ('libarcher.so (set TSAN_ARCHER_LIB)', archer),
        ('TSAN_CANARY (the library built from helper_scripts/tsan_canary.cpp)', canary),
        (suppression_file, os.path.exists(suppression_file) or None),
    ):
        if not value:
            print(f'Error: not found: {what}')
            sys.exit(1)
    print(f'TSan runtime: {libtsan}\nArcher: {archer}')

    # Is what runs actually instrumented, and can this setup see a race at all?
    missing = uninstrumented_modules()
    if missing:
        print('Error: darts is not a ThreadSanitizer build; no __tsan_func_entry in:')
        print('\n'.join(f'    {m}' for m in missing))
        sys.exit(1)
    if not check_canary(canary, libtsan, archer):
        sys.exit(1)
    print('[OK] canary: ThreadSanitizer reports a deliberate data race')

    failed = [m for m in tsan_models if check_model(m, libtsan, archer)]
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
