import glob
import importlib
import os
import re
import shutil
import subprocess
import sys
import time

valgrind_models = [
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
    # geomechanics: Model() needs constructor arguments, so this runs through
    # the model's own main.run(), see entry_point_runs below
    'THM_vs_nucleus_of_strain',
]

# Models run through main.run(**<kwargs>) instead of Model().init()/run().
# main.run() is called rather than main.run_test(): run_test catches an
# exception of the run and compares the result with a committed reference, but
# this check is about memory errors, not results (the regression suite compares
# them), so a case can be used that has no reference. An exception of the run
# reaches run_model() and fails the model.
entry_point_runs = {
    # The settings of run_test() for the suite's THM case, on the smallest box
    # mesh with the doublet wells in separate cells: 7x7x5 = 245 cells instead
    # of the suite's 17x17x15 = 4335. decouple_geomech and cache_discretization
    # take the case's values, as run_test() sets them. No well time series: it
    # only adds Python-side output and plotting, which memcheck has nothing to
    # check in.
    'THM_vs_nucleus_of_strain': dict(
        model_folder='thm_rect_7x7x5',
        generate_mesh=True,
        sim_time=30.0,
        report_step=30.0,
        clear_output_dir=True,
        solver_type='by_env_var',
        save_well_time_data=False,
    ),
}

# if the user passed extra models, append them (comma-separated):
extra = os.environ.get('APPEND_VALGRIND_MODEL')
if extra:
    for m in extra.split(','):
        m = m.strip()
        if m and m not in valgrind_models:
            valgrind_models.append(m)

# folder with logs to be reported
log_folder = os.path.join('models', '_valgrind_logs')

# valgrind suppression file
suppression_file = 'helper_scripts/valgrind-python.supp'

# A ThreadSanitizer build (one build for this check and tsan_check.py) calls the
# __tsan_* hooks, but the TSan runtime cannot run under Valgrind: it reserves
# terabytes of shadow memory at fixed addresses and replaces malloc. Its no-op
# stand-in, built from helper_scripts/tsan_stub.c, is preloaded instead.
tsan_stub = os.environ.get('TSAN_STUB_LIB')

# patterns to extract leak info and errors from Valgrind log
MSG_PATTERNS = {
    'definitely_lost': r'definitely lost:\s+([\d,]+) bytes in ([\d,]+) blocks',
    'indirectly_lost': r'indirectly lost:\s+([\d,]+) bytes in ([\d,]+) blocks',
    'possibly_lost': r'possibly lost:\s+([\d,]+) bytes in ([\d,]+) blocks',
    'still_reachable': r'still reachable:\s+([\d,]+) bytes in ([\d,]+) blocks',
    'error_summary': r'ERROR SUMMARY:\s+(\d+)',  # total errors
}


def run_model(model):
    # add it also to system path to load modules
    sys.path.insert(0, os.path.abspath(r'.'))

    # clear any cached bytecode
    shutil.rmtree("__pycache__", ignore_errors=True)

    # import the model definition and run
    try:
        # assume model.py defines a class Model
        if model in entry_point_runs:
            main = importlib.import_module('main')
            main.run(**entry_point_runs[model])
        else:
            mod = importlib.import_module('model')
            m = mod.Model()
            m.init(platform='cpu')
            m.set_output()
            m.run(
                days=m.ts_control.dt_first,
                save_well_data=False,
                save_reservoir_data=False,
            )
        print(f"[OK] {model}")
        success = True
    except Exception as e:
        print(f"[FAIL] {model} → {e}")
        success = False

    return success


def analyze_log(log_path):
    """Parse Valgrind log and return a list of summary dicts plus accumulated error count."""
    try:
        content = open(log_path).read()
    except FileNotFoundError:
        return [], 1

    # split into per-process report blocks by HEAP SUMMARY
    blocks = re.split(r"(?m)==\d+==\s+HEAP SUMMARY:", content)
    summary_list = []
    total_errors = 0

    # first block may contain header before first HEAP SUMMARY; skip it
    for block in blocks[1:]:
        # Prepend the HEAP SUMMARY: marker to each block
        block = 'HEAP SUMMARY:' + block
        report = {}
        # Extract PID if present
        pid_match = re.search(r'==([0-9]+)==', block)
        report['pid'] = pid_match.group(1) if pid_match else None
        # For each pattern
        for key, pattern in MSG_PATTERNS.items():
            match = re.search(pattern, block)
            if match:
                if key == 'error_summary':
                    err = int(match.group(1))
                    report[key] = err
                    total_errors += err
                else:
                    report[key] = {'bytes': match.group(1), 'blocks': match.group(2)}
        summary_list.append(report)

    return summary_list, total_errors


def valgrind_invocation(vg_log, py_snippet):
    """The command and environment that run py_snippet in `darts -c` under Valgrind, logging to vg_log.<pid>.

    Models and the canary go through this one function, so the canary proves the setup the models run in.
    Raises subprocess.CalledProcessError if the darts package cannot be located.
    """
    # Absolute paths for the suppression file and the logs: valgrind traces
    # child processes that may run in different working directories (the
    # Python snippet does os.chdir to the model directory)
    abs_suppression_file = os.path.abspath(suppression_file)

    cmd = [
        'valgrind',
        '--trace-children=yes',
        '--error-exitcode=0',
        f'--suppressions={abs_suppression_file}',
        '--gen-suppressions=all',
        # Write one log per traced PID (%p -> pid). A single shared --log-file
        # under --trace-children=yes is corrupted by concurrent writers (it ends
        # up with NUL holes), which makes whole-process HEAP SUMMARY blocks
        # unparseable and silently drops their errors from analyze_log.
        f'--log-file={vg_log}.%p',
        '--',
        'darts',
        '-c',
        py_snippet,
    ]

    # set environment: disable pymalloc so Valgrind sees everything
    env = os.environ.copy()
    env['PYTHONMALLOC'] = 'malloc'

    # numpy's AVX2/AVX512 sort kernels (x86-simd-sort) are huge unrolled functions that exhaust
    # VEX temporary storage ("vex: the `impossible' happened") when Valgrind JIT-translates them
    # (numpy >= 2.x names the targets X86_V3/X86_V4/..., older releases AVX2/AVX512_*)
    env.setdefault(
        'NPY_DISABLE_CPU_FEATURES',
        'X86_V3 X86_V4 AVX512_ICL AVX512_SPR AVX2 AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL',
    )

    if tsan_stub:
        env['LD_PRELOAD'] = ':'.join(p for p in (tsan_stub, env.get('LD_PRELOAD')) if p)
        # LLVM libomp loads Archer by itself when it finds libarcher.so, and
        # Archer needs the real TSan runtime
        env['OMP_TOOL'] = 'disabled'

    darts_path = (
        subprocess.check_output(
            [
                'python',
                '-c',
                'import os, darts; print(os.path.dirname(darts.__file__))',
            ]
        )
        .decode()
        .strip()
    )
    env['LD_LIBRARY_PATH'] = f"{darts_path}:{env.get('LD_LIBRARY_PATH', '')}"
    return cmd, env


def merge_pid_logs(vg_log):
    """Merge the per-PID logs (vg_log.<pid>) into a single clean vg_log.

    The artifact stays one file and analyze_log sees every traced process. Each per-PID file is written by a
    single writer, so it is free of the NUL corruption that a shared --log-file produced.
    """
    parts = sorted(glob.glob(f'{vg_log}.*'))
    if parts:
        with open(vg_log, 'w') as merged:
            for part in parts:
                with open(part) as pf:
                    merged.write(pf.read())
                os.remove(part)


def check_canary(canary, timeout=1800):
    """True if Memcheck, run as it runs the models, reports the canary's heap overrun with its source line."""
    vg_log = os.path.join(os.path.abspath(log_folder), 'canary.vg.log')
    snippet = (
        f'import ctypes; ctypes.CDLL({os.path.abspath(canary)!r}).valgrind_canary()'
    )
    try:
        cmd, env = valgrind_invocation(vg_log, snippet)
    except subprocess.CalledProcessError as e:
        print(f'Failed to determine DARTS path: {e}')
        return False
    prog_out = os.path.join(os.path.abspath(log_folder), 'canary.log')
    with open(prog_out, 'w') as out_f:
        try:
            subprocess.run(
                cmd, stdout=out_f, stderr=subprocess.STDOUT, env=env, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            print('Error: timeout running the Valgrind canary')
            return False
    merge_pid_logs(vg_log)
    try:
        with open(vg_log, errors='replace') as f:
            text = f.read()
    except FileNotFoundError:
        text = ''
    if 'Invalid write of size 1' not in text:
        print(
            f'Error: the canary {canary} (a heap overrun) was not reported: '
            'the checks below would pass whatever the models do'
        )
        return False
    if 'valgrind_canary.c:' not in text:
        print(
            f'Error: the canary report in {vg_log} has no source line: '
            'Valgrind cannot read the debug info of the build'
        )
        return False
    return True


def run_valgrind_for_model(model, timeout=1800):
    # model path
    model_path = os.path.join('models', model)
    if not os.path.isdir(model_path):
        print(f"[SKIP] Model directory not found: {model_path}")
        return True  # failed

    # file paths (absolute to avoid path issues when cwd changes)
    abs_log_folder = os.path.abspath(log_folder)
    vg_log = os.path.join(abs_log_folder, f'{model}.vg.log')
    prog_out = os.path.join(abs_log_folder, f'{model}.log')
    prog_err = os.path.join(abs_log_folder, f'{model}_err.log')
    summary_file = os.path.join(abs_log_folder, f'{model}.summary.txt')

    # ensure nested model paths have a directory to write into
    os.makedirs(os.path.dirname(vg_log), exist_ok=True)

    # Build the inline Python snippet to invoke run_model_direct
    py_snippet = (
        'import sys, os; '
        'from helper_scripts.valgrind_check import run_model; '
        f'model_path = os.path.join("models", "{model}"); '
        'os.chdir(model_path); '
        f'sys.exit(0 if run_model(model="{model}") else 1)'
    )

    try:
        cmd, env = valgrind_invocation(vg_log, py_snippet)
    except subprocess.CalledProcessError as e:
        print(f'Failed to determine DARTS path: {e}')
        return True  # failed

    print(f'Running Valgrind for model {model}...')
    starting_time = time.time()

    with open(prog_out, 'w') as out_f, open(prog_err, 'w') as err_f:
        try:
            proc = subprocess.run(
                cmd, stdout=out_f, stderr=err_f, env=env, timeout=timeout
            )
        except subprocess.TimeoutExpired:
            print(f'ERROR: timeout profiling model {model}')
            return True  # failed

    merge_pid_logs(vg_log)

    # analyze and write summary
    summary_list, total_errors = analyze_log(vg_log)
    with open(summary_file, 'w') as sf:
        sf.write(f'Valgrind summary for model: {model}\n')
        for report in summary_list:
            pid = report.get('pid', 'unknown')
            sf.write(f"\nReport for PID: {pid}\n")
            for k, v in report.items():
                if k == 'pid':
                    continue
                if isinstance(v, dict):
                    sf.write(f"  {k}: {v['bytes']} bytes in {v['blocks']} blocks\n")
                else:
                    sf.write(f"  {k}: {v}\n")
        sf.write(f"\nAccumulated ERROR SUMMARY: {total_errors}\n")

    ending_time = time.time()
    elapsed = ending_time - starting_time

    if proc.returncode != 0:
        print(
            f'[FAIL] {model} returned exit code {proc.returncode},\t\t{elapsed:.2f} s'
        )
        return True  # failed, erros while model running
    elif total_errors != 0:
        print(
            f'[FAIL] Valgrind detected {total_errors} errors for model {model},\t\t{elapsed:.2f} s'
        )
        return True  # failed, found memory errors
    else:
        print(f'[OK] profiling is finished for {model},\t\t{elapsed:.2f} s')
        return False  # success


def tsan_instrumented():
    """Whether the installed darts is a ThreadSanitizer build, found without importing it."""
    # imported here, not at the top: run as a script this file has helper_scripts/ on sys.path,
    # but its model processes import it as helper_scripts.valgrind_check
    from tsan_check import extension_modules, imports_tsan

    return any(imports_tsan(p) for p in extension_modules())


def main():
    # check for valgrind availability
    if not shutil.which('valgrind'):
        print('Error: valgrind not found in PATH')
        sys.exit(1)
    if tsan_instrumented() and not (tsan_stub and os.path.isfile(tsan_stub)):
        print(
            'Error: darts is a ThreadSanitizer build; set TSAN_STUB_LIB to the library built by '
            '`cc -O2 -fPIC -shared -o libtsan_stub.so helper_scripts/tsan_stub.c`'
        )
        sys.exit(1)

    canary = os.environ.get('VALGRIND_CANARY')
    if not (canary and os.path.isfile(canary)):
        print(
            'Error: set VALGRIND_CANARY to the library built by '
            '`cc -g -O0 -fPIC -shared -o libvalgrind_canary.so helper_scripts/valgrind_canary.c`'
        )
        sys.exit(1)

    # create log folder
    os.makedirs(log_folder, exist_ok=True)

    # Before any model: make sure the setup can see a memory error at all.
    if not check_canary(canary):
        sys.exit(1)
    print('[OK] canary: Valgrind reports a deliberate heap overrun')

    # run models
    all_ok = True
    for model in valgrind_models:
        result = run_valgrind_for_model(model)
        if result:
            all_ok = False

    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
