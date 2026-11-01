"""
Two DFM wells in one model: the thermal OLGA model with the DFM wells I1 and I2 and the
EPM well E1 between them, in this order. I1 exchanges heat laterally with a reservoir
cell on every segment and has two perforations in its bottom segment.

- The interface map of the engine (``dfm_slot``, ``dfm_if``, ``dfm_well_if_start``)
  equals the one derived from the connection list, and the velocity arrays keep the size
  that ``engine.init`` gave them.
- At every DFM connection, the phase fluxes of an assembly equal tran * S * v * F of
  the upwind segment on raw bits, for the velocities of the pipes and for synthetic
  velocities of both signs.
- Before any velocity is written, the velocity arrays are zero and an assembly reads
  them.
- With I1 rate-controlled, so that its wellhead segment exchanges heat with the cell
  before it in the row: the control row leaves that cell's block empty, the control
  equations hold at convergence, and the row matches central differences of its
  residual.

Each of these also runs with I1 dense (``ms_well.dfm.dense``), with connections without
transmissibility between its non-adjacent segments, which hold no flux. A dense well
also has:

- row coefficients u (``dfm.fi``) equal to differences of the residual over the
  interface velocities, the rate per unit velocity in a rate-controlled wellhead row;
- with synthetic factors dG/dX and dv/dG at a level with a current acceleration, the
  Jacobian of a dense reference: central differences of the residual with velocities
  that move by (dv/dG)(dG/dX) dX over the segments a face does not join;
- as a semi_explicit native well, the residual and two-point blocks of the unflagged
  model on raw bits at an identical state, and zero coupling blocks;
- guards: at most 100 segments, no connect_segments link inside the well, TPFA only.
"""

import importlib.util
import shutil
from pathlib import Path

import numpy as np
import pytest

THERMAL = Path(__file__).resolve().parents[1] / "models" / "dfm_well"
THERMAL = THERMAL / "1ph_1comp_thermal_dfm_well_vs_olga"
DT = 1 / 86400  # day
N_SEG = 20


def two_well_model(
    work, controlled=("I2",), dense=None, backend="legacy", n_seg=N_SEG, links=(), **kw
):
    """
    The model, initialized on the CPU in a copy of the thermal model's folder at work.

    :param controlled: DFM wells that inject gas at a mass rate; the others have no
        control. E1 produces at a fixed BHP.
    :param dense: dfm.policy of each DFM well flagged dense, by name: the level of a
        well evaluated in Python
    :param backend: backend of the pipes
    :param n_seg: segments of each DFM well
    :param links: pairs of segments of I1 joined by connect_segments
    :param kw: arguments of init
    """
    from darts.engines import ms_well, redirect_darts_output, value_vector
    from darts.engines import well_control_iface as wci
    from darts.pipes.add_lateral_heat_exchange import (
        add_numerical_well_lateral_heat_transfer,
    )
    from darts.pipes.define_pipe_geometry import PipeGeometry
    from darts.pipes.linear_dfm_well_ipr import (
        LinearDFMWellIPR,
        LinearDFMWellIPRConnection,
        PI_Type,
    )
    from darts.pipes.pipe import Pipe
    from darts.pipes.set_initial_conditions import LinearAmbientTemperature

    shutil.copytree(THERMAL, work)
    spec = importlib.util.spec_from_file_location("dfm_two_wells", work / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class Model(module.Model):
        def set_wells(self):
            ipr = []
            for name in ("I1", "E1", "I2"):
                if name == "E1":
                    self.reservoir.add_well(name)
                    self.reservoir.add_perforation(name, res_cell_idx=(2, 1, 1))
                    continue
                geometry = PipeGeometry(name, 50 * np.ones(n_seg), 0.1, 0.0, 2.5e-5)
                ic = dict(phases_names=["G"], phases_compositions=[[1]])
                ic["pipe_intervals"] = [[0, geometry.pipe_length]]
                ic = LinearAmbientTemperature(
                    name, geometry, self.physics, 5.0, 298.15, 0.025, 0, ic, False
                )
                # the tests write velocities between prepare_assembly and
                # finish_assembly, which would evaluate a native well
                self.wells[name] = Pipe(
                    name, geometry, self.physics, self.reservoir, ic, backend=backend
                )
                self.reservoir.add_well(
                    name, ms_well.MS_Type.DFM, well_geometry=geometry
                )
                if name in (dense or {}):
                    dfm = self.reservoir.get_well(name).dfm
                    dfm.dense, dfm.policy = True, dense[name]
                for cell in [(1, 1, 1), (2, 1, 1)][: 2 if name == "I1" else 1]:
                    self.reservoir.add_perforation(
                        name,
                        cell,
                        n_seg,
                        geometry.pipe_ID,
                        well_index=0.0,
                        well_indexD=0.0,
                    )
                ipr.append(LinearDFMWellIPRConnection(name, 0, 1e5, PI_Type.MASS))
                if name == "I1":
                    cells = np.ones(n_seg, dtype=int)
                    add_numerical_well_lateral_heat_transfer(
                        name, geometry, self.reservoir, cells, 0.1
                    )
            self.linear_ipr = LinearDFMWellIPR(self, ipr)
            if links:
                self.reservoir.connected_well_segments = {("I1", "I1"): links}

        def set_initial_conditions(self):
            state = {self.physics.vars[0]: 5.88812, "temperature": 321.9}
            self.physics.set_initial_conditions_from_array(self.reservoir.mesh, state)
            for w in self._dfm_wells():
                ic = self.wells[w.name].initial_conditions
                w.init_state = value_vector(ic.initial_conditions_vector)

        def set_well_controls(self):
            for w in self.reservoir.wells:
                if w.name == "E1":
                    self.physics.set_well_controls(w.control, wci.BHP, False, 5.5)
                elif w.name in controlled:
                    self.physics.set_well_controls(
                        w.control, wci.MASS_RATE, True, 86400.0, "G", [], 293.15
                    )

    redirect_darts_output(str(work / "run.log"))
    m = Model()
    m.init(platform="cpu", **kw)
    m.set_output(output_folder=str(work / "output"))
    return m


def interfaces(m):
    """(well, interface, upper block, lower block) of every DFM interface, in wells
    order, and the start of each well in that list."""
    out, start = [], [0]
    for w in m._dfm_wells():
        a = w.well_head_idx
        out += [(w, k, a + k, a + k + 1) for k in range(w.num_segments - 1)]
        start.append(len(out))
    return out, start


def dfm_connections(m):
    """(connection, interface index, row block, column block) of every connection that
    joins two adjacent segments of a DFM well, from the connection list."""
    mesh = m.reservoir.mesh
    upper = {a: k for k, (_, _, a, _) in enumerate(interfaces(m)[0])}
    out = []
    for c, (i, j) in enumerate(zip(mesh.block_m, mesh.block_p, strict=True)):
        k = upper.get(min(i, j))
        if k is not None and max(i, j) == min(i, j) + 1:
            out.append((c, k, i, j))
    return out


def coupling_connections(m):
    """Connections that join two non-adjacent segments of a dense DFM well, from the
    connection list."""
    mesh, well = m.reservoir.mesh, {}
    for w in m._dfm_wells():
        if w.dfm.dense:
            blocks = range(w.well_head_idx, w.well_head_idx + w.num_segments)
            well.update(dict.fromkeys(blocks, w.name))
    pairs = enumerate(zip(mesh.block_m, mesh.block_p, strict=True))
    return [
        c
        for c, (i, j) in pairs
        if i in well and well.get(j) == well[i] and abs(i - j) > 1
    ]


def factors(w, nph, nv):
    """Views of dG/dX (segment, variable, face), dv/dG (phase, face) and u (face, upper
    | lower segment, phase, equation) in the dfm.fi of dense well w."""
    n_if = w.num_segments - 1
    sizes = [4 * n_if, w.num_segments * nv * n_if, nph * n_if]
    _, dGdX, dvdG, u = np.split(np.asarray(w.dfm.fi), np.cumsum(sizes))
    return (
        dGdX.reshape(-1, nv, n_if),
        dvdG.reshape(nph, n_if),
        u.reshape(n_if, 2, nph, nv),
    )


def well_jacobian(m, w):
    """Copy of the Jacobian of the rows and columns of well w, indexed (segment,
    equation, segment, variable); blocks outside the pattern are zero."""
    e, nv, h, n = m.physics.engine, m.physics.n_vars, w.well_head_idx, w.num_segments
    rows, cols = np.asarray(e.jac_rows), np.asarray(e.jac_cols)
    vals = np.asarray(e.jac_vals).reshape(-1, nv, nv)
    jac = np.zeros((n, nv, n, nv))
    for r in range(n):
        for k in range(rows[h + r], rows[h + r + 1]):
            if h <= cols[k] < h + n:
                jac[r, :, cols[k] - h] = vals[k]
    return jac


def raw_blocks(m):
    """The raw bits of every Jacobian block, by (row block, column block)."""
    e, nv = m.physics.engine, m.physics.n_vars
    rows, cols = np.asarray(e.jac_rows), np.asarray(e.jac_cols)
    vals = np.asarray(e.jac_vals).reshape(-1, nv * nv).view(np.uint64)
    return {
        (i, int(cols[k])): vals[k].tobytes()
        for i in range(rows.size - 1)
        for k in range(rows[i], rows[i + 1])
    }


def run_steps(m, days):
    m.run(days, save_well_data=False, save_reservoir_data=False, verbose=0)


def flux_mismatches(m, dt):
    """DFM connections and phases whose fluxes of the last assembly differ on raw bits
    from tran * S * v * F of the upwind segment, the velocity v of the row being -v of
    the interface in the row of its upper segment and +v in that of its lower one."""
    physics, e = m.physics, m.physics.engine
    ops, nv, nc = physics.reservoir_operators[0], physics.n_vars, physics.nc
    ov = np.asarray(e.op_vals_arr).reshape(-1, physics.n_ops)
    tran = np.asarray(m.reservoir.mesh.tran)
    darcy = np.asarray(e.darcy_fluxes).reshape(-1, physics.nph, nc)
    ifs = interfaces(m)[0]
    bad = []
    for c, k, i, j in dfm_connections(m):
        w, f = ifs[k][:2]
        vels = np.asarray(w.phases_vels).reshape(physics.nph, -1)
        for p in range(physics.nph):
            v = -vels[p, f] if i < j else vels[p, f]
            up = i if v < 0 else j
            rate = tran[c] * ov[up, ops.SAT_OP + p] * v
            expected = -rate * (ov[up, ops.FLUX_OP + p * nv :][:nc] * dt) / dt
            if (darcy[c, p].view(np.uint64) != expected.view(np.uint64)).any():
                bad.append((w.name, f, int(i), int(j), p))
    return bad


DENSE = pytest.mark.parametrize("dense", [None, {"I1": 0}], ids=["two_point", "dense"])


@DENSE
def test_interface_map_matches_the_connection_list(dense, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = two_well_model(tmp_path / "model", dense=dense)
    e, mesh = m.physics.engine, m.reservoir.mesh
    ifs, start = interfaces(m)
    assert np.array_equal(e.dfm_if, [(f, a, b) for _, f, a, b in ifs])
    assert np.array_equal(e.dfm_well_if_start, start)
    base = int(np.asarray(e.jac_rows)[mesh.n_res_blocks]) - mesh.n_res_blocks
    slot = np.full(len(mesh.block_m) - base, -1)
    for c, k, i, _ in dfm_connections(m):
        assert i >= mesh.n_res_blocks
        slot[c - base] = k
    coupling = coupling_connections(m)
    slot[np.array(coupling, dtype=int) - base] = -2
    assert len(coupling) == ((N_SEG - 1) * (N_SEG - 2) if dense else 0)
    assert e.dfm_slot_base == base
    assert np.array_equal(e.dfm_slot, slot)
    assert np.bincount(slot[slot >= 0], minlength=len(ifs)).tolist() == [2] * len(ifs)
    # the well columns of every row of a dense well are its segments, in order
    rows, cols = np.asarray(e.jac_rows), np.asarray(e.jac_cols)
    for w in m._dfm_wells():
        h, n = w.well_head_idx, w.num_segments if w.dfm.dense else 0
        for r in range(h, h + n):
            row = cols[rows[r] : rows[r + 1]]
            assert row[row >= mesh.n_res_blocks].tolist() == list(range(h, h + n))

    # a flat array of the same size is copied in, any other size or shape raises
    w = m.reservoir.get_well("I2")
    n = np.asarray(w.phases_vels).size
    w.phases_vels = np.arange(n)
    assert np.array_equal(w.phases_vels, np.arange(n))
    for bad in (np.zeros(n + 1), np.zeros((n, 1)), None):
        with pytest.raises(ValueError, match="flat array of"):
            w.phases_vels = bad
    assert np.array_equal(w.phases_vels, np.arange(n))


@DENSE
def test_fluxes_use_the_velocities_of_their_interface(dense, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = two_well_model(tmp_path / "model", dense=dense)
    e = m.physics.engine
    e.enable_flux_output()
    run_steps(m, 20 / 86400)
    m.assemble_dfm_linear_system(DT, e.t, 1)
    assert all(np.asarray(w.phases_vels).any() for w in m._dfm_wells())
    assert flux_mismatches(m, DT) == []

    rng = np.random.default_rng(1)
    assert e.prepare_assembly(DT) == 0
    for w in m._dfm_wells():
        v = np.asarray(w.phases_vels)
        v[:] = rng.uniform(0.5, 2.0, v.size) * rng.choice([-1.0, 1.0], v.size)
        w.phases_vels_ders[:] = rng.standard_normal(np.asarray(w.phases_vels_ders).size)
    assert e.finish_assembly(DT) == 0
    assert flux_mismatches(m, DT) == []
    darcy = np.asarray(e.darcy_fluxes).reshape(-1, m.physics.nph * m.physics.nc)
    assert not darcy[coupling_connections(m)].any()


@DENSE
def test_assembly_before_the_first_fill_reads_zeros(dense, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = two_well_model(tmp_path / "model", dense=dense)
    e, nph, nv = m.physics.engine, m.physics.nph, m.physics.n_vars
    for w in m._dfm_wells():
        n_if = w.num_segments - 1
        assert np.array_equal(w.phases_vels, np.zeros(nph * n_if))
        assert np.array_equal(w.phases_vels_ders, np.zeros(nph * n_if * 2 * nv))
    e.enable_flux_output()
    e.test_assembly(1, 0, 0)
    darcy = np.asarray(e.darcy_fluxes).reshape(-1, nph * m.physics.nc)
    assert not darcy[[c for c, _, _, _ in dfm_connections(m)]].any()
    assert np.isfinite(e.RHS).all()


@DENSE
def test_control_row_of_a_wellhead_with_lateral_heat(dense, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    m = two_well_model(tmp_path / "model", controlled=("I1", "I2"), dense=dense)
    run_steps(m, 20 / 86400)
    e, nv, w = m.physics.engine, m.physics.n_vars, m.reservoir.get_well("I1")
    h, x0, t = w.well_head_idx, np.array(e.X), e.t
    # the converged mass rate and injection temperature
    assert np.abs(np.asarray(e.RHS)[h * nv : (h + 1) * nv]).max() < 1e-3

    def residual(x):
        np.asarray(e.X)[:] = x
        m.assemble_dfm_linear_system(DT, t, 1)
        return np.array(e.RHS)[h * nv : (h + 1) * nv]

    residual(x0)
    rows, cols, vals = (np.asarray(v) for v in (e.jac_rows, e.jac_cols, e.jac_vals))
    blocks = cols[rows[h] : rows[h + 1]]
    jac = vals[rows[h] * nv * nv : rows[h + 1] * nv * nv].reshape(-1, nv, nv)
    jac = np.concatenate(list(jac), axis=1)  # (equation, block * nv + variable)
    # the lateral cell, the wellhead, the body, and the other segments of a dense well
    assert blocks.tolist() == [1, *range(h, h + (N_SEG if dense else 2))]
    assert not jac[:, :nv].any()
    fd = np.zeros_like(jac)
    for k, j in enumerate(b * nv + v for b in blocks for v in range(nv)):
        dx = 1e-6 * max(1.0, abs(x0[j])) * np.eye(1, x0.size, j)[0]
        fd[:, k] = (residual(x0 + dx) - residual(x0 - dx)) / (2 * dx[j])
    scale = np.maximum(np.abs(jac).max(axis=1), np.abs(fd).max(axis=1))
    assert (np.abs(jac - fd).max(axis=1) / scale).max() < 1e-4


@pytest.mark.parametrize("controlled", [("I2",), ("I1", "I2")], ids=["open", "rate"])
def test_row_coefficients_are_residual_derivatives(controlled, tmp_path, monkeypatch):
    """The rows of a dense well are linear in each interface velocity while its sign
    holds: u equals differences of the residual over it, and no other row moves."""
    monkeypatch.chdir(tmp_path)
    m = two_well_model(tmp_path / "model", controlled, dense={"I1": 0})
    e, nph, nv = m.physics.engine, m.physics.nph, m.physics.n_vars
    w = m.reservoir.get_well("I1")
    h, n_if, v = w.well_head_idx, w.num_segments - 1, np.asarray(w.phases_vels)
    rng = np.random.default_rng(2)
    v0 = rng.uniform(0.5, 2.0, v.size) * rng.choice([-1.0, 1.0], v.size)

    def residual(dv):
        v[:] = v0 + dv
        assert e.finish_assembly(DT) == 0
        return np.array(e.RHS).reshape(-1, nv)

    assert e.prepare_assembly(DT) == 0
    r0, u = residual(0.0), factors(w, nph, nv)[2].copy()
    for f in range(n_if):
        for p in range(nph):
            dv = np.zeros(v.size)
            dv[p * n_if + f] = 4.0 * v0[p * n_if + f]
            diff = residual(dv) - r0
            fd = diff[h + f : h + f + 2] / dv[p * n_if + f]
            assert (np.abs(fd - u[f, :, p]) <= 1e-9 * np.abs(u[f, :, p])).all()
            diff[h + f : h + f + 2] = 0.0
            assert not diff.any()
    if "I1" in controlled:  # the gas rate equation is the only control equation with v
        assert u[0, 0, m.wells["I1"].g_idx, 0] and not u[0, 0, :, 1:].any()


@pytest.mark.parametrize("controlled", [("I2",), ("I1", "I2")], ids=["open", "rate"])
def test_nonlocal_blocks_match_a_dense_reference(controlled, tmp_path, monkeypatch):
    """With synthetic factors, the Jacobian of a dense well at a level with a current
    acceleration is the two-point Jacobian plus central differences of the residual over
    each segment variable X_s, through velocities that move by (dv/dG)(dG/dX_s) dX_s at
    the faces that do not join s; a dense well at level 0 keeps its two-point Jacobian."""
    from darts.pipes.pipe import POL_ACCEL, POL_FRICTION

    monkeypatch.chdir(tmp_path)
    dense = {"I1": POL_FRICTION | POL_ACCEL, "I2": 0}
    m = two_well_model(tmp_path / "model", controlled, dense=dense)
    e, nph, nv = m.physics.engine, m.physics.nph, m.physics.n_vars
    w1, w2 = (m.reservoir.get_well(name) for name in dense)
    rng = np.random.default_rng(3)
    assert e.prepare_assembly(DT) == 0
    for w in (w1, w2):
        v = np.asarray(w.phases_vels)
        v[:] = rng.uniform(0.5, 2.0, v.size) * rng.choice([-1.0, 1.0], v.size)
        w.phases_vels_ders[:] = rng.standard_normal(np.asarray(w.phases_vels_ders).size)
    assert e.finish_assembly(DT) == 0  # factors 0
    jac0, rhs0 = [well_jacobian(m, w) for w in (w1, w2)], np.array(e.RHS)
    for w in (w1, w2):
        dGdX, dvdG, _ = factors(w, nph, nv)
        dGdX[:] = rng.uniform(-1.0, 1.0, dGdX.shape)
        dvdG[:] = rng.uniform(0.5, 2.0, dvdG.shape)
    assert e.finish_assembly(DT) == 0
    jac1 = well_jacobian(m, w1)
    assert np.array_equal(np.asarray(e.RHS).view(np.uint64), rhs0.view(np.uint64))
    assert np.array_equal(well_jacobian(m, w2).view(np.uint64), jac0[1].view(np.uint64))

    # |dv| <= 0.4 < |v|: no velocity changes sign, so the rows stay linear in v
    dGdX, dvdG, _ = factors(w1, nph, nv)
    n, h, eps = w1.num_segments, w1.well_head_idx, 0.2
    v = np.asarray(w1.phases_vels)
    v0, ref = v.copy(), np.zeros_like(jac1)
    for s in range(n):
        far = np.ones(n - 1)
        far[max(s - 1, 0) : s + 1] = 0.0  # faces s - 1 and s join s
        for k in range(nv):
            r = []
            for sign in (1.0, -1.0):
                v[:] = v0 + (sign * eps * dvdG * dGdX[s, k] * far).ravel()
                assert e.finish_assembly(DT) == 0
                r.append(np.array(e.RHS).reshape(-1, nv)[h : h + n])
            ref[:, :, s, k] = (r[0] - r[1]) / (2 * eps)
    err = np.abs(jac1 - jac0[0] - ref).max(axis=(2, 3))
    scale = np.abs(ref).max(axis=(2, 3))
    assert (err <= 1e-8 * scale).all()
    assert scale[:, 0].all()  # every row has non-local blocks


def test_dense_semi_explicit_well_assembles_the_two_point_system(tmp_path, monkeypatch):
    """At an identical state, a native semi_explicit well flagged dense assembles the
    residual and the blocks of the unflagged model on raw bits, and zero coupling
    blocks, at the first iteration of an attempt and the next one."""
    monkeypatch.chdir(tmp_path)
    ms = [
        two_well_model(tmp_path / f"model{k}", dense=dense, backend="native")
        for k, dense in enumerate((None, {"I1": 0}))
    ]
    n_res, nv = ms[0].reservoir.mesh.n_res_blocks, ms[0].physics.n_vars
    x = np.array(ms[0].physics.engine.X).reshape(-1, nv)
    rng = np.random.default_rng(4)
    for it in (0, 1):
        x[n_res:, 0] *= 1 + 1e-3 * rng.uniform(-1.0, 1.0, len(x) - n_res)
        rhs, blocks = [], []
        for m in ms:
            np.asarray(m.physics.engine.X)[:] = x.ravel()
            assert m.assemble_dfm_linear_system(DT, 0.0, it) == 0
            v = np.asarray(m.reservoir.get_well("I1").phases_vels)
            assert v.reshape(m.physics.nph, -1)[m.wells["I1"].g_idx].all()
            rhs.append(np.array(m.physics.engine.RHS).view(np.uint64))
            blocks.append(raw_blocks(m))
        assert np.array_equal(*rhs)
        assert all(blocks[1][key] == raw for key, raw in blocks[0].items())
        coupling = blocks[1].keys() - blocks[0].keys()
        mesh = ms[1].reservoir.mesh
        pairs = {
            (mesh.block_m[c], mesh.block_p[c]) for c in coupling_connections(ms[1])
        }
        assert coupling == pairs
        assert not any(
            np.frombuffer(blocks[1][key], np.uint64).any() for key in coupling
        )


def test_dense_well_guards(tmp_path, monkeypatch):
    """A dense well has at most 100 segments, no connect_segments link between its own
    segments, and the TPFA discretization."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="at most 100"):
        two_well_model(tmp_path / "long", dense={"I1": 0}, n_seg=101)
    with pytest.raises(RuntimeError, match="connect_segments"):
        two_well_model(tmp_path / "link", dense={"I1": 0}, links=[(2, 5)])
    with pytest.raises(ValueError, match="TPFA"):
        two_well_model(tmp_path / "mpfa", dense={"I1": 0}, discr_type="mpfa")
