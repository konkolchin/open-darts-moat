"""
Parity harness of DFM wells: records per-assembly traces of DFM models and compares
them on raw bits. Not collected by pytest; run it with the open-DARTS environment::

    python tests/dfm_trace.py list
    python tests/dfm_trace.py record SCENARIO TRACE [--max-steps N] [--pipe-kw K=V]
    python tests/dfm_trace.py suite DIR [--scenario S] [--repeat 2] [--max-steps N]
    python tests/dfm_trace.py compare A B [--allow-missing] [--ignore FIELD]
    python tests/dfm_trace.py stats TRACE

``suite`` records each scenario ``--repeat`` times, each in its own process, as
``DIR/<scenario>.r<k>.trace`` and checks that the repeats are identical. ``compare``
takes two traces or two suite directories, reports the first divergent call, array,
index and magnitude, and exits with 1 unless all records are identical bit for bit
and both directories hold the same scenarios; ``--ignore`` leaves fields out, e.g. the
interpolator counters ``itor_points`` and ``itor_py``, which differ between backends.

A trace holds:

- per call of ``DFMWellModel.assemble_dfm_linear_system``: the step, attempt, Newton
  iteration, dt and t; per DFM well the well slices of X and Xn, the well rows of
  ``op_vals_arr`` and ``op_ders_arr``, the lagged inputs C00, vD0, w0 and S_m, the
  pipe's segment and face properties with their derivatives and
  ``phases_vels(_ders)``; after ``apply_rhs_flux`` (CPU only) the well rows of the
  Jacobian, the well-block RHS and digests of the whole Jacobian and RHS; for every
  interpolator the cached supporting points and the entries into its Python
  evaluator, sampled before the assembly, around the DFM call and after the assembly;
- per accepted step: the pipe snapshot, and the number of bits by which a re-flash
  of X differs from the flash of the last iteration;
- per run: the performance data (counts and final X) and the timers, never compared.
"""

import argparse
import ast
import gzip
import hashlib
import os
import pickle
import runpy
import shutil
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor

try:
    import darts  # darts loads its own libstdc++, which must come before numpy's
except ImportError:  # compare and stats need only numpy
    darts = None

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_ROOT = os.path.join(os.path.dirname(HERE), "models", "dfm_well")
MODELS = {
    "thermal": "1ph_1comp_thermal_dfm_well_vs_olga",
    "coupled": "2ph_1comp_coupled_dfm_well_reservoir",
    "inclined": "2ph_2comp_isothermal_dfm_inclined_well_vs_olga",
    "vertical": "2ph_2comp_isothermal_dfm_vertical_well_vs_olga",
}
# every model and driver with the default pipe properties and with the 'direct' opt-out
DIRECT = {"prop_eval_method": "direct"}
LEGACY_OBL = {"prop_eval_method": "OBL", "backend": "legacy"}
SCENARIOS = {
    f"{model}-{driver}{suffix}": dict(model=model, driver=driver, pipe_kw=kw)
    for model in MODELS
    for driver in ("ci", "main")
    for suffix, kw in (("", {}), ("-direct", DIRECT))
}
# the implicit momentum presets on the vertical and coupled models
for model in ("vertical", "coupled"):
    for preset in ("implicit_friction", "implicit_local", "fully_implicit"):
        SCENARIOS[f"{model}-ci-{preset}"] = dict(
            model=model, driver="ci", pipe_kw={"momentum": preset}
        )
SCENARIOS["switch"] = dict(model="vertical", driver="switch", pipe_kw={})
SCENARIOS["retry"] = dict(model="vertical", driver="ci", pipe_kw={}, retry_at=20)
SCENARIOS["legacy-obl"] = dict(model="vertical", driver="ci", pipe_kw=LEGACY_OBL)
SCENARIOS["stub-sat"] = dict(model="vertical", driver="ci", pipe_kw={}, stub="sat")
# after 20 steps the water that stub-top keeps in the head segment hangs the flash
SCENARIOS["stub-top"] = dict(
    model="vertical", driver="ci", pipe_kw={}, stub="top", max_steps=20
)
# Model methods that run between engine.prepare_assembly and engine.finish_assembly
DFM_CALLS = ("begin_dfm_attempt", "_fill_python_pipes", "_write_attempt_inputs")
SEG = ("xG_mass", "xL_mass", "sG", "sL", "rhoG", "rhoL", "muG", "muL")
FACE = ("sG", "sL", "rhoG", "rhoL")
# Pipe attributes in the order Pipe.eval_phase_vels computes them
PIPE_LISTS = (
    ("seg0", "iter_phases_props0", SEG),
    ("face0", "iter_phases_props0_face", SEG),
    ("seg", "iter_phases_props", SEG),
    ("face", "iter_phases_props_face", FACE),
    ("face_der", "iter_phases_props_face_ders", FACE),
)
PIPE_ATTRS = """rhoM_face rhoM_face_der rhoM_adjusted_face rhoM_adjusted_face_der rhoM_vM
rhoM_vM_der vM vG vL vG_der vL_der""".split()
# Rows of ms_well.dfm.out (dfm_well.h) that hold a native evaluation, by the record name
# of the Pipe attribute that holds a Python one
NATIVE_OUT = {
    "pipe/vG": 0,
    "pipe/vL": 1,
    "pipe/vM": 2,
    "pipe/rhoM_vM": 3,
    "pipe/rhoM_face": 4,
    "face/sG": 5,
    "face/sL": 6,
    "face/rhoG": 7,
    "face/rhoL": 8,
}


class _Stop(BaseException):
    """Ends a recording after --max-steps accepted steps."""


class _State:
    """Recording state of one model."""

    def __init__(self, model, idx):
        self.model, self.idx, self.step, self.attempt = model, idx, 0, -1
        self.samples, self.last, self.itors = None, None, None


class Recorder:
    """
    Wraps the DFM hooks of every DFMWellModel created after :meth:`install` and
    collects the trace.

    :param max_steps: Raise _Stop once a model has accepted this many steps
    :param arrays: Record arrays and re-flashes; False keeps counters and run data
    """

    def __init__(self, max_steps=None, arrays=True):
        self.max_steps, self.arrays = max_steps, arrays
        self.states, self.calls, self.accepts = [], [], []
        self.entries = {}  # id(evaluator) -> entries into evaluate or evaluate_batch

    def install(self):
        from darts.models.dfm_model import DFMWellModel

        init = DFMWellModel.__init__

        def __init__(model, *args, **kwargs):
            init(model, *args, **kwargs)
            self.attach(model)

        DFMWellModel.__init__ = __init__

    def attach(self, model):
        """Shadow the DFM hooks of model with recording wrappers."""
        if any(st.model is model for st in self.states):
            return
        st = _State(model, len(self.states))
        self.states.append(st)
        assemble = model.assemble_dfm_linear_system
        model.assemble_dfm_linear_system = self._assembly(st, assemble)
        model.apply_rhs_flux = self._rhs_flux(st, model.apply_rhs_flux)
        model.accept_pipe_states = self._accept(st, model.accept_pipe_states)
        after = model.after_converged_timestep
        model.after_converged_timestep = self._after_step(st, after)
        for name in DFM_CALLS:
            if hasattr(model, name):
                setattr(model, name, self._dfm_call(st, getattr(model, name)))

    def _assembly(self, st, assemble):
        def assemble_dfm_linear_system(dt, t, iter_counter):
            if iter_counter == 0:
                st.attempt += 1
            call = dict(model=st.idx, step=st.step, attempt=st.attempt)
            call.update(iter=iter_counter, dt=dt, t=t)
            st.samples = [self._sample(st), None, None]
            try:
                call["rc"] = assemble(dt, t, iter_counter)
                return call["rc"]
            except Exception as err:
                call["error"] = repr(err)
                raise
            finally:
                st.samples.append(self._sample(st))
                missing = ([-1] * len(st.itors),) * 2
                for k, kind in enumerate(("itor_points", "itor_py")):
                    call[kind] = np.array([(s or missing)[k] for s in st.samples])
                if self.arrays:
                    call["arrays"] = _well_arrays(st.model, dt)
                self.calls.append(call)
                st.last, st.samples = call, None

        return assemble_dfm_linear_system

    def _dfm_call(self, st, fn):
        def dfm_call(*args, **kwargs):
            if st.samples and st.samples[1] is None:
                st.samples[1] = self._sample(st)
            try:
                return fn(*args, **kwargs)
            finally:
                if st.samples:
                    st.samples[2] = self._sample(st)

        return dfm_call

    def _rhs_flux(self, st, apply):
        def apply_rhs_flux(dt, t):
            apply(dt, t)
            call, engine = st.last, st.model.physics.engine
            if call and "jac_digest" not in call and st.model.platform == "cpu":
                for key, arr in (
                    ("jac_digest", engine.jac_vals),
                    ("rhs_digest", engine.RHS),
                ):
                    digest = hashlib.blake2b(_bits(arr).tobytes(), digest_size=16)
                    call[key] = digest.hexdigest()
                if self.arrays:
                    call["arrays"].update(_well_rows(st.model))

        return apply_rhs_flux

    def _accept(self, st, accept):
        def accept_pipe_states():
            m = st.model
            pipes = [(w, m.wells[w.name]) for w in _dfm_wells(m)]
            before = [p.__dict__.get("_accepted_pipe_state") for _, p in pipes]
            reflash = {}
            if self.arrays and st.last and st.last["step"] == st.step and _commits(m):
                dt, t = st.last["dt"], st.last["t"]
                reflash = {
                    w.name: _reflash(m, w, p, dt, t)
                    for w, p in pipes
                    if getattr(p, "backend", "legacy") == "legacy"
                }
            accept()
            after = [p.__dict__.get("_accepted_pipe_state") for _, p in pipes]
            if all(x is y for x, y in zip(after, before, strict=True)):
                return  # nothing committed
            st.step, st.attempt = st.step + 1, -1
            rec = dict(
                model=st.idx, step=st.step, t=m.physics.engine.t, reflash=reflash
            )
            if self.arrays:
                rec["arrays"] = _snapshot_arrays(m, pipes)
            self.accepts.append(rec)

        return accept_pipe_states

    def _after_step(self, st, after):
        def after_converged_timestep():
            after()
            if self.max_steps and st.step >= self.max_steps:
                raise _Stop

        return after_converged_timestep

    def _sample(self, st):
        if st.itors is None:
            st.itors = _interpolators(st.model.physics)
            for _, _, evaluator in st.itors:
                self._count_entries(evaluator)
        points = [itor.get_n_cached_points() for _, itor, _ in st.itors]
        return points, [self.entries[id(ev)] for _, _, ev in st.itors]

    def _count_entries(self, evaluator):
        """Count the entries into the Python evaluate and evaluate_batch of evaluator;
        calls nested in one of them do not count."""
        key, depth = id(evaluator), [0]
        if key in self.entries:
            return
        self.entries[key] = 0

        def counted(fn):
            def shim(*args, **kwargs):
                if depth[0] == 0:
                    self.entries[key] += 1
                depth[0] += 1
                try:
                    return fn(*args, **kwargs)
                finally:
                    depth[0] -= 1

            return shim

        for name in ("evaluate", "evaluate_batch"):
            if isinstance(getattr(type(evaluator), name, None), types.FunctionType):
                # the C++ trampolines look the method up on the instance
                setattr(evaluator, name, counted(getattr(evaluator, name)))

    def runs(self):
        """Meta data, performance data and timers of every recorded model."""
        from darts.tools.cicd_tools import get_performance_data

        out = []
        for st in self.states:
            m, physics = st.model, st.model.physics
            meta = dict(n_vars=physics.n_vars, n_ops=physics.n_ops, wells={})
            meta.update(p_var=physics.vars.index("pressure"))
            meta["itors"] = [name for name, _, _ in st.itors or ()]
            for w in _dfm_wells(m):
                pipe = m.wells[w.name]
                liquids = [
                    getattr(pipe, k, None) for k in ("l_idx", "la_idx", "lb_idx")
                ]
                meta["wells"][w.name] = dict(
                    n_seg=w.num_segments,
                    sat_op=physics.reservoir_operators[0].SAT_OP,
                    g=pipe.g_idx,
                    liquids=[i for i in liquids if i is not None],
                )
            run = dict(meta=meta, timers=_timers(m.timer))
            if hasattr(physics, "engine"):
                run["perf"] = get_performance_data(m)
            out.append(run)
        return out


def _commits(model):
    """Whether accept_pipe_states will store the pipe states: when the engine has
    accepted a step since the last commit, or always with a model that has no accept
    epoch, where only after_converged_timestep calls it."""
    epoch = getattr(model, "_dfm_accept_epoch", None)
    return epoch is None or model.physics.engine.n_accepted_steps != epoch


def _dfm_wells(model):
    from darts.engines import ms_well

    return [w for w in model.reservoir.wells if w.ms_type == ms_well.MS_Type.DFM]


def _interpolators(physics):
    """(name, interpolator, evaluator) of every interpolator of physics."""
    out = [
        (f"acc_flux_itor[{r}]", itor, physics.reservoir_operators[r])
        for r, itor in physics.acc_flux_itor.items()
    ]
    out.append(("acc_flux_w_itor", physics.acc_flux_w_itor, physics.well_operators))
    out.append(("well_ctrl_itor", physics.well_ctrl_itor, physics.well_ctrl_operators))
    out.append(
        ("thermal_var_itor", physics.thermal_var_itor, physics.thermal_var_operator)
    )
    return out + [
        (f"property_itor[{r}]", itor, physics.property_operators[r])
        for r, itor in physics.property_itor.items()
    ]


def _block_slice(arr, well, width):
    a = well.well_head_idx
    return np.array(np.asarray(arr)[a * width : (a + well.num_segments) * width])


def _well_arrays(model, dt):
    """Engine and pipe arrays of every DFM well after an assembly, keyed well/name."""
    e, nv, nops = model.physics.engine, model.physics.n_vars, model.physics.n_ops
    out = {}
    for w in _dfm_wells(model):
        pipe = model.wells[w.name]
        arrays = dict(X=_block_slice(e.X, w, nv), Xn=_block_slice(e.Xn, w, nv))
        arrays["op_vals"] = _block_slice(e.op_vals_arr, w, nops)
        arrays["op_ders"] = _block_slice(e.op_ders_arr, w, nops * nv)
        if hasattr(pipe, "w0"):
            arrays.update(_lagged_inputs(pipe, dt))
        for name, source in pipe.source_sinks.items():
            arrays[f"src/{name}"] = getattr(source, "current_rate", np.nan)
        backend = getattr(pipe, "backend", "legacy")
        # an evaluation with 'operators' properties gives no segment properties, and a
        # native one keeps its values in w.dfm.out
        skip = dict(legacy=(), python=("seg",), native=("seg", "face", "face_der"))
        for prefix, attr, names in PIPE_LISTS:
            if prefix in skip[backend]:
                continue
            values = getattr(pipe, attr, ())
            arrays.update(
                (f"{prefix}/{n}", v) for n, v in zip(names, values, strict=False)
            )
        if backend == "native":
            rows = np.asarray(w.dfm.out)
            arrays.update((name, rows[r]) for name, r in NATIVE_OUT.items())
        else:
            arrays.update(
                (f"pipe/{a}", getattr(pipe, a)) for a in PIPE_ATTRS if hasattr(pipe, a)
            )
        arrays.update(vels=w.phases_vels, vel_ders=w.phases_vels_ders)
        out.update((f"{w.name}/{k}", np.array(v)) for k, v in arrays.items())
    return out


def _lagged_inputs(pipe, dt):
    """C00, vD0, w0 and S_m, the lagged momentum term with the expression of
    Pipe.begin_attempt (Pipe.S_m)."""
    geom, dt, vM0 = pipe.geometry, dt * 24 * 60 * 60, pipe.velocities0[1]
    s_m = (pipe.delta_p0 - pipe.delta_m0) / (
        geom.pipe_internal_A * (geom.z_p - geom.z_m)
    ) - pipe.rhoM0_face * vM0 / dt
    return {"lag/C00": pipe.C00, "lag/vD0": pipe.vD0, "lag/w0": pipe.w0, "lag/Sm": s_m}


def _well_rows(model):
    """Jacobian rows (CSR offsets, columns, values) and RHS of every DFM well."""
    e, nv = model.physics.engine, model.physics.n_vars
    rows, cols, vals = (np.asarray(x) for x in (e.jac_rows, e.jac_cols, e.jac_vals))
    out = {}
    for w in _dfm_wells(model):
        a, b = w.well_head_idx, w.well_head_idx + w.num_segments
        r0, r1 = rows[a], rows[b]
        out[f"{w.name}/jac_rows"] = rows[a : b + 1] - r0
        out[f"{w.name}/jac_cols"] = cols[r0:r1].copy()
        out[f"{w.name}/jac_vals"] = vals[r0 * nv * nv : r1 * nv * nv].copy()
        out[f"{w.name}/rhs"] = _block_slice(e.RHS, w, nv)
    return out


def _snapshot_arrays(model, pipes):
    """X and the accepted pipe state of every DFM well, keyed well/name."""
    out = {}
    for w, pipe in pipes:
        out[f"{w.name}/X"] = _block_slice(
            model.physics.engine.X, w, model.physics.n_vars
        )
        for key, value in (pipe.__dict__.get("_accepted_pipe_state") or {}).items():
            if isinstance(value, list):
                out.update(
                    (f"{w.name}/snap/{n}", np.array(v))
                    for n, v in zip(SEG, value, strict=True)
                )
            else:
                out[f"{w.name}/snap/{key}"] = np.array(value)
    return out


def _reflash(model, well, pipe, dt, t):
    """Bits of the segment properties that differ when a legacy pipe flashes X again
    as the last iteration did; 'operators' properties evaluate no segment properties
    in an iteration."""
    x = _block_slice(model.physics.engine.X, well, model.physics.n_vars)
    last, saved = pipe.iter_phases_props, dict(pipe.__dict__)
    try:
        pipe.eval_phase_vels(x, x, dt, t, 1, 0)  # flag 0 keeps the lagged state
        again = pipe.iter_phases_props
    finally:
        pipe.__dict__.clear()
        pipe.__dict__.update(saved)
    return sum(
        int(np.count_nonzero(_bits(a) != _bits(b)))
        for a, b in zip(last, again, strict=True)
    )


def _timers(node):
    return {k: (v.get_timer(), _timers(v)) for k, v in node.node.items()}


def _stub_pipe(kind):
    """
    Research stubs on the vertical model: 'sat' rescales the gas-saturation operator
    derivatives, as MoleHydratePipe transforms them; 'top' blocks downward liquid
    flow through interface 0 with a zero velocity and derivative row, as the outlet
    modes of PhasePropertyPipe do.
    """
    from darts.pipes.pipe import Pipe

    class SatDerivativePipe(Pipe):
        def _get_local_op_derivatives(self, op_idx):
            der = super()._get_local_op_derivatives(op_idx)
            gas_sat = self.physics.reservoir_operators[0].SAT_OP + self.g_idx
            return 0.75 * der if op_idx == gas_sat else der

    class TopBlockedPipe(Pipe):
        def eval_phase_vels(self, *args, **kwargs):
            vels = super().eval_phase_vels(*args, **kwargs)
            if self.vL[0] > 0:
                self.vL[0] = vels[self.geometry.num_interfaces] = 0.0
                self.vL_der[0] = 0.0
            return vels

    return {"sat": SatDerivativePipe, "top": TopBlockedPipe}[kind]


def _patch_pipe_kwargs(kw):
    """Pass kw to every Pipe constructor, e.g. prop_eval_method='OBL'."""
    from darts.pipes.pipe import Pipe

    init = Pipe.__init__

    def __init__(self, *args, **kwargs):
        init(self, *args, **{**kwargs, **kw})

    Pipe.__init__ = __init__


def _raise_once(n):
    """Pre-routine raising RecoverableEvaluationError at its n-th call, which cuts
    that timestep."""
    from darts.nonlinear_solvers import RecoverableEvaluationError

    calls = [0]

    def forced_retry(solver, dt, t, iteration):
        calls[0] += 1
        if calls[0] == n:
            raise RecoverableEvaluationError("forced retry of the DFM parity harness")

    return forced_retry


def _drive_ci(module, scenario, work):
    """The driver of models/run_test_suite2.py::check_performance."""
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    if "retry_at" in scenario:
        m.nonlinear_solver.spec.pre_routines.append(_raise_once(scenario["retry_at"]))
    m.run(save_well_data=False, save_reservoir_data=False)


def _drive_main(module, scenario, work):
    sys.argv = ["main.py"]
    runpy.run_path(os.path.join(work, "main.py"), run_name="__main__")


def _drive_switch(module, scenario, work):
    script = os.path.join(HERE, "dfm_scenarios", "stream_switch.py")
    sys.argv = [script, "--model-dir", work]
    runpy.run_path(script, run_name="__main__")


DRIVERS = {"ci": _drive_ci, "main": _drive_main, "switch": _drive_switch}


def record(name, trace, models_root=MODELS_ROOT, work=None, max_steps=None, kw=None):
    """Run scenario name in a fresh copy of its model directory, write its trace."""
    from darts.engines import redirect_darts_output

    scenario, trace = SCENARIOS[name], os.path.abspath(trace)
    work = os.path.abspath(work or trace + ".work")
    shutil.rmtree(work, ignore_errors=True)
    source = os.path.join(models_root, MODELS[scenario["model"]])
    shutil.copytree(source, work, ignore=shutil.ignore_patterns("__pycache__"))
    os.chdir(work)
    sys.path.insert(0, work)
    redirect_darts_output("run.log")
    limits = [n for n in (max_steps, scenario.get("max_steps")) if n]
    max_steps = min(limits) if limits else None
    rec = Recorder(max_steps)
    rec.install()
    kw = {**scenario["pipe_kw"], **(kw or {})}
    if kw:
        _patch_pipe_kwargs(kw)
    import model as module  # the model.py of the copy

    if "stub" in scenario:
        module.Pipe = _stub_pipe(scenario["stub"])
    try:
        DRIVERS[scenario["driver"]](module, scenario, work)
    except _Stop:
        pass
    info = os.path.join(os.path.dirname(darts.__file__), "build_info.txt")
    meta = dict(scenario=name, pipe_kw=kw, max_steps=max_steps, darts=darts.__file__)
    meta["build"] = open(info).read().strip() if os.path.exists(info) else ""
    data = dict(meta=meta, runs=rec.runs(), calls=rec.calls, accepts=rec.accepts)
    with gzip.open(trace, "wb", compresslevel=1) as f:
        pickle.dump(data, f, protocol=4)


def load(path):
    with gzip.open(path, "rb") as f:
        return pickle.load(f)


def _bits(a):
    """Raw bits of a numeric array as unsigned integers."""
    a = np.ascontiguousarray(a)
    return a.view(f"u{a.dtype.itemsize}")


def _numeric(x):
    numbers = (np.ndarray, np.generic, int, float)
    return isinstance(x, numbers) and np.asarray(x).dtype.kind in "biuf"


def _diff(a, b):
    """
    None if a and b have the same raw bits; else the first differing flat index, both
    values there, the number of differing entries, the largest |a - b| and whether
    all differences are equal under == (signed zeros and NaN payloads).
    """
    out = dict(index=None, a=a, b=b, n=1, size=1, max_abs=np.nan, value_equal=False)
    if not (_numeric(a) and _numeric(b)):
        return None if a == b else out
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        out.update(a=f"{a.dtype}{a.shape}", b=f"{b.dtype}{b.shape}")
        return out
    fa, fb = a.ravel(), b.ravel()
    ne = np.flatnonzero(_bits(fa) != _bits(fb))
    if ne.size == 0:
        return None
    da, db = fa[ne].astype(float), fb[ne].astype(float)
    with np.errstate(invalid="ignore"):
        delta = np.abs(da - db)
    finite = delta[np.isfinite(delta)]
    out.update(index=int(ne[0]), a=fa[ne[0]], b=fb[ne[0]], n=int(ne.size), size=fa.size)
    out["max_abs"] = float(finite.max()) if finite.size else np.nan
    out["value_equal"] = bool(np.all((da == db) | (np.isnan(da) & np.isnan(db))))
    return out


def _union(a, b):
    return list(a) + [k for k in b if k not in a]


def _record_diffs(ra, rb, ignore=()):
    """(field, difference) of two records: fields first, then arrays in data-flow
    order; the re-flash counts are statistics, not compared, nor are the fields named
    in ignore, which also match the array of that name of every well."""
    out = []
    for fa, fb in ((ra, rb), (ra.get("arrays", {}), rb.get("arrays", {}))):
        for key in _union(fa, fb):
            if key in ("arrays", "reflash") or key.rsplit("/", 1)[-1] in ignore:
                continue
            if key not in fa or key not in fb:
                out.append((key, "missing in " + ("A" if key not in fa else "B")))
            elif (d := _diff(_field(fa, key), _field(fb, key))) is not None:
                out.append((key, d))
    return out


def _field(record, key):
    """A record field; the status None of an assembly that returned no status
    compares as 0."""
    return 0 if key == "rc" and record[key] is None else record[key]


def _describe(d):
    if isinstance(d, str):
        return d
    a, b = (x.item() if isinstance(x, np.generic) else x for x in (d["a"], d["b"]))
    if d["index"] is None:
        return f"{a!r} vs {b!r}"
    rel = d["max_abs"] / max(abs(float(a)), abs(float(b)), 1e-300)
    equal = (
        ", equal under == (signed zeros or NaN payloads)" if d["value_equal"] else ""
    )
    return (
        f"index {d['index']}: {a!r} vs {b!r}; {d['n']} of {d['size']} "
        f"differ, max |d| {d['max_abs']:.3e} (relative {rel:.1e}){equal}"
    )


def _where(r):
    keys = ("model", "step", "attempt", "iter", "t", "dt")
    return ", ".join(f"{k} {r[k]!r}" for k in keys if k in r)


def compare(a, b, allow_missing=False, ignore=()):
    """Compare traces a and b record by record, without the fields of ignore; return
    (identical, report lines)."""
    lines, identical = [], True
    for section in ("calls", "accepts"):
        if len(a[section]) != len(b[section]):
            identical = False
            lines.append(f"{section}: {len(a[section])} in A, {len(b[section])} in B")
        n_diff = n_value_equal = 0
        for k, (ra, rb) in enumerate(zip(a[section], b[section], strict=False)):
            diffs = _record_diffs(ra, rb, ignore)
            diffs = [
                (f, d) for f, d in diffs if not (allow_missing and isinstance(d, str))
            ]
            if not diffs:
                continue
            n_value_equal += all(
                isinstance(d, dict) and d["value_equal"] for _, d in diffs
            )
            if n_diff == 0:
                lines.append(f"first divergent {section[:-1]} #{k} ({_where(ra)}):")
                lines += [f"  {f}: {_describe(d)}" for f, d in diffs[:12]]
                if len(diffs) > 12:
                    lines.append(f"  ... and {len(diffs) - 12} more fields")
            n_diff += 1
        if n_diff:
            identical = False
            lines.append(
                f"{section}: {n_diff} records differ, {n_value_equal} of them only in "
                "signed zeros or NaN payloads"
            )
    if len(a["runs"]) != len(b["runs"]):
        identical = False
        lines.append(f"runs: {len(a['runs'])} in A, {len(b['runs'])} in B")
    for k, (ra, rb) in enumerate(zip(a["runs"], b["runs"], strict=False)):
        pa, pb = ra.get("perf", {}), rb.get("perf", {})
        diffs = [(f, _diff(pa.get(f), pb.get(f))) for f in _union(pa, pb)]
        diffs = [(f, d) for f, d in diffs if d is not None]
        identical &= not diffs
        lines += [f"run {k} {f}: {_describe(d)}" for f, d in diffs]
        lines.append(f"run {k}: {_run_delta(a, b, k)}")
    for name, trace in (("A", a), ("B", b)):
        s = stats(trace)
        lines.append(
            f"{name}: " + ", ".join(f"{k} {s[k]}" for k in s if k != "counters")
        )
    return identical, lines


def _run_delta(a, b, k):
    """Change of the counts of run k, max |dp| of its final X and max |dv| over the
    accepted steps at equal t."""
    pa, pb = a["runs"][k].get("perf", {}), b["runs"][k].get("perf", {})
    keys = ("timesteps", "newton iterations", "linear iterations", "wasted timesteps")
    out = [f"d{key} {pb.get(key, 0) - pa.get(key, 0):+d}" for key in keys]
    xa, xb = np.asarray(pa.get("solution", [])), np.asarray(pb.get("solution", []))
    p, nv = a["runs"][k]["meta"]["p_var"], a["runs"][k]["meta"]["n_vars"]
    if xa.size and xa.shape == xb.shape:
        out.append(f"max|dp| {np.max(np.abs(xa[p::nv] - xb[p::nv])):.3e}")
    dv, tb = [], {(r["model"], r["t"]): r for r in b["accepts"]}
    for ra in a["accepts"]:
        rb = tb.get((ra["model"], ra["t"]))
        if ra["model"] != k or rb is None:
            continue
        aa, ab = ra.get("arrays", {}), rb.get("arrays", {})
        keys = [f for f in aa if f.endswith(("/snap/vG", "/snap/vL")) and f in ab]
        dv += [np.max(np.abs(aa[f] - ab[f]), initial=0.0) for f in keys]
    if dv:
        out.append(f"max|dv| {max(dv):.3e} m/s at {len(dv)} accepted velocities")
    return ", ".join(out)


def stats(trace):
    """Counts, gate statistics, re-flash bits and interpolator counters of a trace."""
    out, small, absent = {}, 0, 0
    for r, run in enumerate(trace["runs"]):
        perf = run.get("perf", {})
        keys = ("timesteps", "newton iterations", "linear iterations")
        out[f"run {r} TS/NI/LI"] = "/".join(str(perf.get(k)) for k in keys)
    for call in trace["calls"]:
        meta, arrays = trace["runs"][call["model"]]["meta"], call.get("arrays", {})
        for name, w in meta["wells"].items():
            for phase in ("sG", "sL"):
                s = arrays.get(f"{name}/face/{phase}")
                small += 0 if s is None else int(np.count_nonzero((s > 0) & (s < 1e-6)))
            if f"{name}/seg/sG" not in arrays:
                continue
            ops = arrays[f"{name}/op_vals"].reshape(w["n_seg"], meta["n_ops"])
            sat = ops[:, w["sat_op"] :]
            for flash, op in (
                (arrays[f"{name}/seg/sG"], sat[:, w["g"]]),
                (arrays[f"{name}/seg/sL"], sat[:, w["liquids"]].sum(axis=1)),
            ):
                absent += int(np.count_nonzero((flash == 0) != (op == 0)))
    out["faces with 0 < s < 1e-6"] = small
    out["flash-operator phase-absence disagreements"] = absent
    reflash = [v for acc in trace["accepts"] for v in acc.get("reflash", {}).values()]
    out["re-flash differing bits"] = sum(reflash)
    out["counters"] = counters(trace)
    return out


def counters(trace):
    """Supporting points generated and Python entries per (model, interpolator,
    kind), split into the prepare stage, the DFM call and the finish stage."""
    out = {}
    for call in trace["calls"]:
        names = trace["runs"][call["model"]]["meta"]["itors"]
        for kind in ("itor_points", "itor_py"):
            s0, s1, s2, s3 = call[kind].astype(np.int64)
            if s1[0] < 0:  # no DFM call in this assembly
                s1 = s2 = s3
            for i, name in enumerate(names):
                key = (call["model"], name, kind)
                parts = [s1[i] - s0[i], s2[i] - s1[i], s3[i] - s2[i]]
                out[key] = out.get(key, np.zeros(3, np.int64)) + parts
    return out


def _kv(text):
    key, value = text.split("=", 1)
    try:
        return key, ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return key, value


def suite(args):
    """Record every scenario --repeat times, each in its own process, and check that
    the repeats are identical."""
    os.makedirs(args.out, exist_ok=True)
    names = args.scenario or list(SCENARIOS)
    options = ["--models-root", args.models_root]
    options += ["--max-steps", str(args.max_steps)] if args.max_steps else []
    options += [x for kv in args.pipe_kw or () for x in ("--pipe-kw", kv)]

    def run(job):
        name, k = job
        trace = os.path.join(args.out, f"{name}.r{k}.trace")
        if os.path.exists(trace):  # a failed recording must leave no trace to compare
            os.remove(trace)
        work = os.path.join(args.out, "work", f"{name}.r{k}")
        cmd = [sys.executable, os.path.abspath(__file__), "record", name, trace]
        with open(trace + ".log", "w") as log:
            cmd += ["--work", work, *options]
            try:
                return subprocess.call(
                    cmd, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout
                )
            except subprocess.TimeoutExpired:
                log.write(f"\nkilled after --timeout {args.timeout:g} s\n")
                return -1

    jobs = [(name, k) for name in names for k in range(1, args.repeat + 1)]
    with ThreadPoolExecutor(args.jobs) as pool:
        rcs = dict(zip(jobs, pool.map(run, jobs), strict=True))
    ok = True
    for name in names:
        traces = [
            os.path.join(args.out, f"{name}.r{k}.trace")
            for k in range(1, args.repeat + 1)
        ]
        failed = [t for k, t in enumerate(traces, 1) if rcs[(name, k)] != 0]
        if failed:
            ok = False
            print(f"{name:20s} FAILED, see {failed[0]}.log")
            continue
        first = load(traces[0])
        same = all(compare(first, load(t))[0] for t in traces[1:])
        ok &= same
        counts = stats(first)["run 0 TS/NI/LI"]
        repeats = (
            "" if len(traces) == 1 else f", repeats {'identical' if same else 'DIFFER'}"
        )
        print(f"{name:20s} {len(first['calls']):5d} calls, TS/NI/LI {counts}{repeats}")
    return 0 if ok else 1


def compare_paths(a, b, allow_missing=False, ignore=()):
    """Compare two traces, or the first repeats of the scenarios of two suite
    directories; a scenario in only one directory fails unless allow_missing."""
    if not os.path.isdir(a):
        identical, lines = compare(load(a), load(b), allow_missing, ignore)
        print("\n".join(lines + ["IDENTICAL" if identical else "DIFFERENT"]))
        return 0 if identical else 1
    na, nb = ({f for f in os.listdir(d) if f.endswith(".r1.trace")} for d in (a, b))
    common, one_sided = sorted(na & nb), sorted(na ^ nb)
    n_bad = 0
    for f in common:
        traces = (load(os.path.join(a, f)), load(os.path.join(b, f)))
        identical, lines = compare(*traces, allow_missing, ignore)
        print(
            f"== {f[: -len('.r1.trace')]}: {'IDENTICAL' if identical else 'DIFFERENT'}"
        )
        if not identical:
            n_bad += 1
            print("\n".join("   " + line for line in lines))
    for f in one_sided:
        print(f"== {f[: -len('.r1.trace')]}: only in {'A' if f in na else 'B'}")
    print(f"{len(common) - n_bad} of {len(common)} scenarios identical")
    return 0 if common and not n_bad and (allow_missing or not one_sided) else 1


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list the scenarios")
    rec = sub.add_parser("record", help="record one scenario")
    rec.add_argument("scenario", choices=SCENARIOS)
    rec.add_argument("trace")
    rec.add_argument("--work", help="copy of the model directory (default TRACE.work)")
    run = sub.add_parser("suite", help="record scenarios repeatedly, check repeats")
    run.add_argument("out")
    run.add_argument("--scenario", action="append", choices=SCENARIOS)
    run.add_argument("--repeat", type=int, default=2)
    run.add_argument("--jobs", type=int, default=8)
    run.add_argument(
        "--timeout", type=float, default=3600, help="kill a recording after N seconds"
    )
    for s in (rec, run):
        s.add_argument("--models-root", default=MODELS_ROOT, help="DFM model folder")
        s.add_argument("--max-steps", type=int, help="stop after N accepted steps")
        s.add_argument("--pipe-kw", action="append", metavar="KEY=VALUE")
    cmp = sub.add_parser("compare", help="compare two traces or suite directories")
    cmp.add_argument("a")
    cmp.add_argument("b")
    cmp.add_argument(
        "--allow-missing",
        action="store_true",
        help="skip one-sided fields and scenarios",
    )
    cmp.add_argument(
        "--ignore", action="append", default=[], metavar="FIELD", help="skip FIELD"
    )
    st = sub.add_parser("stats", help="print the statistics of a trace")
    st.add_argument("trace")
    args = p.parse_args(argv)
    if args.cmd == "list":
        print("\n".join(f"{name:20s} {s}" for name, s in SCENARIOS.items()))
    elif args.cmd == "record":
        kw = dict(_kv(kv) for kv in args.pipe_kw or ())
        record(
            args.scenario, args.trace, args.models_root, args.work, args.max_steps, kw
        )
    elif args.cmd == "suite":
        return suite(args)
    elif args.cmd == "compare":
        return compare_paths(args.a, args.b, args.allow_missing, args.ignore)
    else:
        s = stats(load(args.trace))
        print("\n".join(f"{k}: {v}" for k, v in s.items() if k != "counters"))
        for (m, name, kind), v in sorted(s["counters"].items()):
            print(f"model {m} {name:20s} {kind:11s} prepare/dfm/finish {v.tolist()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
