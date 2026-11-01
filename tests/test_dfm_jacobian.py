"""
Finite-difference checks of the DFM phase-velocity derivatives of the public DFM
models.

Each model runs for 60 s; an attempt then starts at the converged state and the well
segments are perturbed as a Newton iterate would perturb them. At that state, with the
lagged terms of the attempt frozen:

- velocity level: the derivatives of the interface velocities, which the pipe takes
  from the well operators, against central differences of the velocities, with the
  well operators at each perturbed state from ``acc_flux_w_itor``; the 'python' and
  'native' backends also take the saturations and densities from them, and the native
  velocities come from ``ms_well.dfm.evaluate``; a fully implicit well adds the
  derivatives over the other segments, (dv/dG)(dG/dX) from its factors in
  ``ms_well.dfm.fi``;
- assembly level: the Jacobian of the well segment rows against central differences
  of the residual (assembly and ``apply_rhs_flux``), over the columns of the well
  blocks and of the reservoir cells they perforate.

The error is the largest difference in a row (an interface and phase, or a residual)
scaled by the largest entry of that row, at assembly level at least 1e-8 of the largest
entry of its equation over the well, below which the rows of a nearly absent component
(CO2 at 1e-10 in a water column) hold only rounding noise; a non-finite velocity or
derivative makes it infinite. At assembly level each difference is first reduced by the
rounding error of the differenced residuals, eps (|r(x + h)| + |r(x - h)|)/h, which
dominates rows whose entries are tiny against their residual, such as a dissolved
component in a liquid segment, once a dense well row has entries in every well column.
Entries whose step changes a flow direction are skipped, at velocity level also those
whose step changes a presence gate; in a dense well, whose faces all couple, such a
change at any face, or of the frozen upwind directions, skips the whole column. At both
levels, entries whose step leaves the OBL cell of the perturbed block are skipped.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "dfm_well"
MODELS = {
    "thermal": "1ph_1comp_thermal_dfm_well_vs_olga",
    "coupled": "2ph_1comp_coupled_dfm_well_reservoir",
    "inclined": "2ph_2comp_isothermal_dfm_inclined_well_vs_olga",
    "vertical": "2ph_2comp_isothermal_dfm_vertical_well_vs_olga",
}
DT = 1 / 86400  # day
# Direct pipe properties come from the flash and their derivatives from the OBL well
# operators, so their errors are those of the OBL interpolation of the flash.
DIRECT_BOUND = {"thermal": 1e-5, "coupled": 2e-4, "inclined": 3e-3, "vertical": 3e-3}


def mid_newton_model(name, work, monkeypatch, **pipe_kw):
    """The model after 60 s, with an attempt started and its well segments perturbed."""
    from darts.engines import redirect_darts_output
    from darts.pipes.pipe import Pipe

    shutil.copytree(MODELS_DIR / MODELS[name], work)
    monkeypatch.chdir(work)
    init = Pipe.__init__

    def pipe_init(self, *args, **kwargs):
        init(self, *args, **{**kwargs, **pipe_kw})

    monkeypatch.setattr(Pipe, "__init__", pipe_init)
    spec = importlib.util.spec_from_file_location(f"dfm_fd_{name}", work / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    redirect_darts_output("run.log")
    m = module.Model()
    m.init(platform="cpu")
    m.set_output()
    m.run(60 / 86400, save_well_data=False, save_reservoir_data=False, verbose=0)

    e, nv, w = m.physics.engine, m.physics.n_vars, m.reservoir.wells[0]
    m.assemble_dfm_linear_system(DT, e.t, 0)
    a, ns = w.well_head_idx, w.num_segments
    seg = np.asarray(e.X)[a * nv : (a + ns) * nv]
    rng = np.random.default_rng(0)
    seg[0::nv] += 0.3 * rng.standard_normal(ns)  # bar
    for v in range(1, nv):
        if m.physics.vars[v] in ("enthalpy", "temperature"):
            seg[v::nv] *= 1 + 2e-3 * rng.standard_normal(ns)
        else:
            z = seg[v::nv] + 0.02 * rng.standard_normal(ns)
            seg[v::nv] = np.clip(z, 1e-8, 1 - 1e-8)
    return m


def fd_steps(m, x):
    """Central-difference step of every entry of the block-major state x, and whether
    the step leaves the OBL cell of the entry."""
    var = np.arange(x.size) % m.physics.n_vars
    origin = np.take(m.physics.axes_origin, var)
    step = np.take(m.physics.axes_step, var)
    h = 1e-6 * np.maximum(1.0, np.abs(x))
    cells = [np.floor((x + s * h - origin) / step) for s in (-1, 0, 1)]
    return h, (cells[0] != cells[1]) | (cells[2] != cells[1])


def row_scaled_error(analytic, numeric, keep, rounding=0.0, floor=0.0):
    """Largest |analytic - numeric| of each row over its kept entries, less the rounding
    error of numeric, scaled by the largest analytic or kept numeric entry of the row, or
    by the row's floor if larger; inf if an analytic or kept numeric entry is not
    finite."""
    if not (np.isfinite(analytic).all() and np.isfinite(numeric[keep]).all()):
        return np.inf
    err = 0.0
    rounding = np.broadcast_to(rounding, analytic.shape)
    floor = np.broadcast_to(floor, len(analytic))
    for an, fd, ro, k, fl in zip(analytic, numeric, rounding, keep, floor, strict=True):
        scale = max(np.abs(an).max(initial=0), np.abs(fd[k]).max(initial=0), fl)
        if scale > 0:
            err = max(err, (np.abs(an[k] - fd[k]) - ro[k]).max() / scale)
    return err


def velocity_fd_error(m):
    """Row-scaled error of the interface velocity derivatives of the first well."""
    from darts.engines import index_vector, value_vector

    physics, e, w = m.physics, m.physics.engine, m.reservoir.wells[0]
    pipe, nv, nops = m.wells[w.name], physics.n_vars, physics.n_ops
    a, ns = w.well_head_idx, w.num_segments
    x0 = np.array(np.asarray(e.X)[a * nv : (a + ns) * nv])
    xn = np.array(np.asarray(e.Xn)[a * nv : (a + ns) * nv])
    vals = np.asarray(e.op_vals_arr)[a * nops : (a + ns) * nops]
    ders = np.asarray(e.op_ders_arr)[a * nops * nv : (a + ns) * nops * nv]
    blocks = index_vector(np.arange(ns, dtype=np.int32))

    def velocities(x):
        """Gas and liquid velocities (phase, interface), their derivatives (phase,
        interface, segment m | m + 1 variable) and per-interface gates at well state x;
        the lagged terms are frozen."""
        ops = value_vector(np.zeros(vals.size)), value_vector(np.zeros(ders.size))
        physics.acc_flux_w_itor.evaluate_with_derivatives(value_vector(x), blocks, *ops)
        vals[:], ders[:] = ops
        if pipe.backend == "native":
            vel, der = w.dfm.evaluate(x, vals, ders, DT)
            v = np.array(pipe.interface_vels(vel))
            dv = np.array(pipe.interface_vels(der)).reshape(2, ns - 1, 2 * nv)
            sG_face, sL_face = np.asarray(w.dfm.out)[5:7]
        else:
            v = pipe.eval_phase_vels(xn, x, DT, e.t, 1, 0).reshape(2, ns - 1)
            dv = np.array([pipe.vG_der, pipe.vL_der])
            sG_face, sL_face = pipe.iter_phases_props_face[:2]
        if pipe.backend == "legacy":
            sG, sL = pipe.iter_phases_props[2:4]
        else:
            (sG, sL, _, _), _ = pipe._operator_props(vals.reshape(ns, nops))
        gates = [sG_face != 0, sL_face > 0, sG[:-1] == 0, sG[1:] == 0, sL[:-1] == 0]
        gates += [sL[1:] == 0, np.sign(v[0]), np.sign(v[1])]
        if w.dfm.dense:
            gates += list(frozen_directions(w))
        return v, dv, np.stack(gates, axis=1)

    v0, dv0, gates0 = velocities(x0)
    if not np.isfinite(v0).all():
        return np.inf
    analytic = np.zeros((2, ns - 1, ns * nv))
    if w.dfm.dense:  # fi: J_GG 4K | dG/dX [segment][variable][K] | dv/dG [phase][K] | u
        K, fi = ns - 1, np.asarray(w.dfm.fi)
        dGdX = fi[4 * K : 4 * K + ns * nv * K].reshape(ns * nv, K)
        dvdG = fi[4 * K + ns * nv * K :][: w.dfm.nph * K].reshape(-1, K)
        analytic[:] = dvdG[list(w.dfm.mobile[:2]), :, None] * dGdX.T[None]
    for f in range(ns - 1):
        analytic[:, f, f * nv : (f + 2) * nv] = dv0[:, f]
    numeric, keep = np.zeros_like(analytic), np.ones(analytic.shape, bool)
    h, crosses = fd_steps(m, x0)
    for j in range(ns * nv):
        dx = h[j] * np.eye(1, ns * nv, j)[0]
        (vp, _, gp), (vm, _, gm) = velocities(x0 + dx), velocities(x0 - dx)
        numeric[:, :, j] = (vp - vm) / (2 * h[j])
        changed = np.any((gp != gates0) | (gm != gates0), axis=1)
        keep[:, :, j] = ~(crosses[j] | (changed.any() if w.dfm.dense else changed))
    shape = (2 * (ns - 1), ns * nv)
    return row_scaled_error(*(x.reshape(shape) for x in (analytic, numeric, keep)))


def frozen_directions(w):
    """The upwind directions of the mobile phases (2, interface) of the last fully
    implicit evaluation of a dense well."""
    K = w.dfm.n_if
    return np.asarray(w.dfm.fi_dir)[: w.dfm.nph * K].reshape(-1, K)[
        list(w.dfm.mobile[:2])
    ]


def assembly_fd_error(m):
    """Row-scaled error of the Jacobian of the segment rows of the first well."""
    e, nv, w = m.physics.engine, m.physics.n_vars, m.reservoir.wells[0]
    a, ns, t = w.well_head_idx, w.num_segments, e.t
    x0 = np.array(e.X)
    blocks = list(range(a, a + ns)) + sorted({int(p[1]) for p in w.perforations})
    cols = np.array([b * nv + v for b in blocks for v in range(nv)])
    # the balances of the segments below the wellhead, whose row is the control
    segments = np.arange(a + 1, a + ns)

    def residual(x):
        """The segment rows at x, and the flow directions: those of the engine's upwind
        choice and, in a dense well, the frozen ones."""
        np.asarray(e.X)[:] = x
        m.assemble_dfm_linear_system(DT, t, 1)
        m.apply_rhs_flux(DT, t)
        directions = np.sign(w.phases_vels)
        if w.dfm.dense:
            directions = np.append(directions, frozen_directions(w))
        return np.array(e.RHS).reshape(-1, nv)[segments].ravel(), directions

    _, directions0 = residual(x0)
    ptr, col_idx, values = (np.asarray(v) for v in (e.jac_rows, e.jac_cols, e.jac_vals))
    jac = np.zeros((nv * len(segments), x0.size))
    for i, r in enumerate(segments):
        for k in range(ptr[r], ptr[r + 1]):
            c = col_idx[k]
            block = values[k * nv * nv : (k + 1) * nv * nv].reshape(nv, nv)
            jac[i * nv : (i + 1) * nv, c * nv : (c + 1) * nv] = block
    jac = jac[:, cols]
    h, crosses = fd_steps(m, x0)
    fd, rounding = np.zeros_like(jac), np.zeros_like(jac)
    skip = crosses[cols].copy()
    for i, j in enumerate(cols):
        xp, xm = x0.copy(), x0.copy()
        xp[j] += h[j]
        xm[j] -= h[j]
        (rp, dp), (rm, dm) = residual(xp), residual(xm)
        fd[:, i] = (rp - rm) / (2 * h[j])
        rounding[:, i] = np.finfo(float).eps * (np.abs(rp) + np.abs(rm)) / h[j]
        skip[i] |= np.any(dp != directions0) or np.any(dm != directions0)
    keep = np.broadcast_to(~skip, jac.shape)
    equations = np.abs(jac).reshape(len(segments), nv, -1).max(axis=(0, 2))
    return row_scaled_error(
        jac, fd, keep, rounding, np.tile(1e-8 * equations, len(segments))
    )


# backward steps from compositions clipped at 1e-8 (skipped as they leave their OBL
# cell) evaluate the brine viscosity at negative CO2 fractions
@pytest.mark.filterwarnings("ignore:invalid value encountered in scalar power")
@pytest.mark.parametrize(
    "prop_eval_method, backend, momentum, momentum_flux",
    [
        ("direct", "legacy", "semi_explicit", None),
        ("OBL", "legacy", "semi_explicit", None),
        ("OBL", "python", "semi_explicit", None),
        ("OBL", "native", "semi_explicit", None),
        ("OBL", "native", "implicit_friction", None),
        ("OBL", "native", "implicit_local", None),
        ("OBL", "native", "fully_implicit", "upwind"),
        ("OBL", "native", "fully_implicit", "centred"),
    ],
)
@pytest.mark.parametrize("name", MODELS)
def test_dfm_jacobian(
    name, prop_eval_method, backend, momentum, momentum_flux, tmp_path, monkeypatch
):
    kw = dict(prop_eval_method=prop_eval_method, backend=backend, momentum=momentum)
    kw |= dict(momentum_flux=momentum_flux)
    m = mid_newton_model(name, tmp_path / name, monkeypatch, **kw)
    velocity, assembly = velocity_fd_error(m), assembly_fd_error(m)
    errors = f"velocity {velocity:.2e}, assembly {assembly:.2e}"
    w = m.reservoir.wells[0]
    if momentum != "semi_explicit":
        # the face solves stop at 1e-10 of G, and no evaluation fell back
        assert w.dfm.level == w.dfm.policy and w.dfm.n_fallback == 0
        assert velocity < 1e-6 and assembly < 1e-4, errors
    elif prop_eval_method == "OBL":
        # 'OBL' properties are operator values; the IPR of the OLGA models
        # differentiates its flux numerically
        assert velocity < 1e-8 and assembly < 1e-5, errors
    else:
        assert max(velocity, assembly) < DIRECT_BOUND[name], errors
