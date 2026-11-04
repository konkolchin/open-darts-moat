"""Nonlinear convergence monitor of the Darcy fluxes of the super engines.

:class:`DarcyFluxMonitor` follows every Newton iteration of a model that runs
``engine_super_cpu`` or ``engine_super_gpu`` and records, per iteration, which
faces and cells switched between consecutive iterates and how much of the
residual left after the update the switches cause:

- counts per phase: reversals of the phase potential, reversals of a nonzero
  phase flux, activations and deactivations of the upstream mobility,
  appearance and disappearance of the phase in reservoir cells, and faces whose
  phase flux reversed at least twice within the timestep attempt (flip-flops);
- the Taylor remainder of the face fluxes and of the accumulation along the
  update actually applied, scattered to the cell residuals and measured with
  the norm of the convergence check. The face part is split into faces with a
  reversal of a nonzero phase flux, faces with an activation or deactivation,
  faces next to a cell where a phase appeared or disappeared, and smooth
  faces. On CPU, the remainder of the whole residual follows from the assembled
  Jacobian, which also gives the residual of the linear model (chopping and
  linear-solver tolerance) and the remainder of the terms the monitor does not
  rebuild (wells, kinetics, diffusion, conduction).

:meth:`DarcyFluxMonitor.probe` solves single timesteps of given sizes from the
last accepted state with the timestep control out of the loop.
"""

import copy
import re
import time

import numpy as np

_MISSING = object()


class _Layout:
    """Operator offsets of the super engines (engine_super_cpu.hpp) for ``ne``
    equations and ``nph`` phases."""

    def __init__(self, ne: int, nph: int):
        self.FLUX = ne
        kin = ne + ne * nph + 2 * nph + ne * nph  # after flux, density, upsat, gradient
        self.GRAV = kin + ne
        self.PC = self.GRAV + nph
        self.MULT = self.PC + nph
        self.LAMBDA = self.MULT + 1
        self.SAT = self.LAMBDA + nph
        # saturation, enthalpy, temperature and pressure operators close the set
        self.N_OPS = self.SAT + 2 * nph + 2


class DarcyFluxMonitor:
    """Per-iteration switch counts and Taylor remainders of the Darcy face fluxes.

    Attach the monitor after ``model.init()`` (and after any ``model.reset()``,
    which may replace the nonlinear solver). It wraps ``run_timestep`` and
    ``on_iteration`` of the model's nonlinear solver (and of its fallback
    solvers) on the instance, and analyses every assembled iterate before the
    convergence check. :meth:`detach` restores the solver.

    Faces are the connections of the mesh, each taken once (``block_m <
    block_p``), reservoir faces and well connections alike; the flux of a face
    is the PPU Darcy flux of the engine out of ``block_m``. Operator values come
    from the engine on CPU and from the model's interpolators on GPU (the same
    device kernel as the engine's assembly).

    Results:

    - :meth:`iterations`: one row per analysed iterate (``attempt``, ``probe``,
      ``t``, ``dt``, ``iteration``, the residuals of the solver, per equation
      ``R_<eq>``, the residual in the norm of the solver, and per phase
      ``active_<phase>``, the faces with a nonzero upstream mobility). From the
      second iterate of an attempt on: per variable ``dX_<var>``, the largest
      update over the reservoir cells; per phase the counts
      ``potential_reversal_``, ``reversal_``, ``activation_``,
      ``deactivation_``, ``appear_``, ``disappear_`` and ``flipflop_``; per
      equation the normalized remainders ``E_face_upwind_``,
      ``E_face_mobility_``, ``E_face_state_``, ``E_face_smooth_``,
      ``E_acc_state_``, ``E_acc_smooth_``, their sums ``E_switch_`` (all but the
      smooth parts) and ``E_smooth_``, and on CPU ``E_total_``, ``E_other_``
      (``E_total`` minus the parts) and ``R_linear_`` (residual of the linear
      model, ``R`` minus ``E_total``).
    - :meth:`attempts`: one row per timestep attempt.
    - :attr:`face_totals` / :attr:`cell_totals`: per-face and per-cell event
      counts summed over all iterations outside probes; :meth:`to_cells` maps
      face values to reservoir cells, :meth:`face_fluxes` gives the face fluxes
      at the current state.

    :param model: initialized ``DartsModel`` with a super engine
    """

    def __init__(self, model):
        engine = model.physics.engine
        name = type(engine).__name__
        if not re.fullmatch(r"engine_super_(cpu|gpu)\d+_\d+(_t)?", name):
            raise NotImplementedError(
                f"DarcyFluxMonitor supports engine_super_cpu and engine_super_gpu, not {name}"
            )
        if getattr(engine, "flux_scheme", "ppu") != "ppu":
            raise NotImplementedError(
                "DarcyFluxMonitor rebuilds the PPU face fluxes (engine.flux_scheme 'ppu')"
            )
        if getattr(engine.params, "gravity_phase_presence", False):
            raise NotImplementedError(
                "DarcyFluxMonitor rebuilds the face density as the mean of the two cells"
            )
        if model.has_dfm_well:
            raise NotImplementedError("DarcyFluxMonitor does not support DFM wells")
        self.gpu = name.startswith("engine_super_gpu")
        if self.gpu and engine.get_n_history() > 0:
            raise NotImplementedError(
                "DarcyFluxMonitor does not support history fields on GPU"
            )
        physics, mesh = model.physics, model.reservoir.mesh
        self.model = model
        self.nv, self.nph = physics.n_vars, physics.nph
        self.layout = _Layout(self.nv, self.nph)
        if engine.get_n_ops() != self.layout.N_OPS:
            raise ValueError(
                f"engine has {engine.get_n_ops()} operators, the super-engine layout {self.layout.N_OPS}"
            )
        self.phases = list(physics.phases)
        self.equations = list(physics.components) + (
            ["energy"] if physics.thermal else []
        )
        self.variables = list(physics.vars)
        self.nb, self.nres = mesh.n_blocks, mesh.n_res_blocks

        block_m, block_p = np.asarray(mesh.block_m), np.asarray(mesh.block_p)
        once = np.flatnonzero(block_m < block_p)
        if 2 * once.size != block_m.size:
            raise ValueError("every mesh connection must be stored in both directions")
        self.m = block_m[once].astype(np.intp)
        self.p = block_p[once].astype(np.intp)
        self.tran = np.asarray(mesh.tran)[once]
        self.grav = np.asarray(mesh.grav_coef)[once]
        self.res_face = (self.m < self.nres) & (self.p < self.nres)
        self.pv = (np.asarray(mesh.volume) * np.asarray(mesh.poro))[: self.nb]
        spe = np.asarray(mesh.cell_spe)
        self.spe = spe[: self.nb] if physics.thermal and np.any(spe) else None
        self.permporo = bool(engine.params.enable_permporo)

        if self.gpu:
            from darts.engines import index_vector, value_vector

            # per operator region: block indices, and compact state / output buffers
            # holding the blocks of the region only
            op_num = np.asarray(mesh.op_num)[: self.nb]
            n_ops, nv = self.layout.N_OPS, self.nv
            self._regions = []
            for region, itor in enumerate(model.op_list):
                idx = np.flatnonzero(op_num == region)
                if idx.size:
                    self._regions.append(
                        (
                            itor,
                            idx,
                            value_vector(np.zeros(idx.size * nv)),
                            index_vector(np.arange(idx.size, dtype=np.int32)),
                            value_vector(np.zeros(idx.size * n_ops)),
                            value_vector(np.zeros(idx.size * n_ops * nv)),
                        )
                    )
            self._ov = np.zeros((self.nb, n_ops))
            self._od = np.zeros((self.nb, n_ops, nv))
            self._jac = None
        else:
            rows = np.asarray(engine.jac_rows)
            self._jac = (
                (
                    np.repeat(np.arange(self.nb), np.diff(rows)),
                    np.array(engine.jac_cols),
                )
                if rows.size == self.nb + 1
                else None
            )

        nf = self.m.size
        self.face_totals = {
            key: np.zeros((nf, self.nph), np.int64)
            for key in ("reversal", "activation", "deactivation")
        }
        self.cell_totals = {
            key: np.zeros((self.nres, self.nph), np.int64)
            for key in ("appear", "disappear")
        }
        self.seconds = 0.0  # wall time spent in the analysis of the iterates
        self._rows, self._attempt_rows = [], []
        self._attempt = self._prev = None
        self._flips = np.zeros((nf, self.nph), np.int32)
        self._probing = False
        self._patched = []
        self._solver = model.nonlinear_solver
        self._attach(self._solver)

    # ------------------------------------------------------------------ hooks

    def _patch(self, obj, name, value):
        self._patched.append((obj, name, obj.__dict__.get(name, _MISSING)))
        setattr(obj, name, value)

    def _attach(self, solver):
        run_timestep = solver.run_timestep
        on_iteration = solver.on_iteration
        make_fallback = solver._make_fallback_solver

        def run_timestep_hook(dt, t, verbose=None):
            self._begin(dt, t)
            converged = run_timestep(dt, t, verbose)
            self._end(solver, converged)
            return converged

        def on_iteration_hook(iteration, dt, t):
            on_iteration(iteration, dt, t)
            if self._attempt is not None:
                start = time.perf_counter()
                self._record(solver, iteration, dt, t)
                self.seconds += time.perf_counter() - start

        def make_fallback_hook(fallback):
            fallback_solver = make_fallback(fallback)
            self._attach(fallback_solver)
            return fallback_solver

        self._patch(solver, "run_timestep", run_timestep_hook)
        self._patch(solver, "on_iteration", on_iteration_hook)
        self._patch(solver, "_make_fallback_solver", make_fallback_hook)

    def detach(self):
        """Restore the nonlinear solvers the monitor wrapped."""
        for obj, name, old in reversed(self._patched):
            if old is _MISSING:
                obj.__dict__.pop(name, None)
            else:
                setattr(obj, name, old)
        self._patched.clear()
        self._prev = None

    def _begin(self, dt, t):
        self._attempt = {
            "attempt": len(self._attempt_rows),
            "probe": self._probing,
            "t": t,
            "dt": dt,
        }
        self._prev = None
        self._flips[:] = 0

    def _end(self, solver, converged):
        status = solver.status
        reason = status.divergence_reason
        if reason is None and status.linear_solver_rc:
            reason = f"linear solver rc {status.linear_solver_rc}"
        self._attempt.update(
            converged=bool(converged),
            n_newton=status.n_newton,
            residual=status.newton_residual,
            well_residual=status.well_residual,
            reason=reason,
        )
        self._attempt_rows.append(self._attempt)
        self._attempt = self._prev = None

    # ------------------------------------------------------------------ analysis

    def _operators(self, engine):
        """Operator values (n_blocks, n_ops) and derivatives (n_blocks, n_ops, n_vars)
        at the current iterate."""
        nb, n_ops, nv = self.nb, self.layout.N_OPS, self.nv
        if not self.gpu:
            return (
                np.asarray(engine.op_vals_arr)[: nb * n_ops].reshape(nb, n_ops),
                np.asarray(engine.op_ders_arr)[: nb * n_ops * nv].reshape(
                    nb, n_ops, nv
                ),
            )
        X = np.asarray(engine.X)[: nb * nv].reshape(nb, nv)
        for itor, idx, states, local, values, derivatives in self._regions:
            np.asarray(states)[:] = X[idx].ravel()
            itor.evaluate_with_derivatives(states, local, values, derivatives)
            self._ov[idx] = np.asarray(values).reshape(-1, n_ops)
            self._od[idx] = np.asarray(derivatives).reshape(-1, n_ops, nv)
        return self._ov, self._od

    def _faces(self, X, ov):
        """PPU Darcy fluxes out of ``block_m`` (``F``: n_faces, n_phases, n_eqs) as
        engine_super_cpu assembles them, the upstream side (``up``, True:
        ``block_m``) and the activity (``active``: nonzero upstream mobility) per
        face and phase, and the factors of the flux that :meth:`_flux_change`
        linearizes."""
        lay, m, p, nph, ne = self.layout, self.m, self.p, self.nph, self.nv
        G = ov[:, lay.GRAV : lay.GRAV + nph]
        PC = ov[:, lay.PC : lay.PC + nph]
        LAM = ov[:, lay.LAMBDA : lay.LAMBDA + nph]
        FL = ov[:, lay.FLUX : lay.FLUX + ne * nph].reshape(-1, nph, ne)

        # phase potential difference seen from block_m, in the engine's order of operations
        dphi = (
            (X[p, 0] - X[m, 0])[:, None]
            + (G[m] + G[p]) / 2 * self.grav[:, None]
            - PC[p]
            + PC[m]
        )
        up = dphi < 0  # the phase leaves block_m
        lam = np.where(up, LAM[m], LAM[p])
        q = self.tran[:, None] * lam * dphi
        flu = np.where(up[..., None], FL[m], FL[p])
        mult = np.ones(m.size)
        if self.permporo:
            r = self.res_face
            Mm, Mp = ov[m[r], lay.MULT], ov[p[r], lay.MULT]
            mult[r] = 2 * Mm * Mp / (Mm + Mp)
        F = -(q * mult[:, None])[..., None] * flu
        faces = {"F": F, "up": up, "active": lam > 0}
        faces.update(dphi=dphi, lam=lam, q=q, flu=flu, mult=mult)
        if self.spe is not None:
            # potential-energy flux of the energy equation (not scaled by the multiplier)
            faces["Gu"] = np.where(up, G[m], G[p])
            faces["su"] = np.where(up, self.spe[m][:, None], self.spe[p][:, None])
            F[:, :, -1] -= q * faces["Gu"] * faces["su"]
        return faces

    def _flux_change(self, prev, dX):
        """Change of the face fluxes of :meth:`_faces` that their linearization at
        the previous iterate ``prev`` predicts for the update ``dX`` (the engine's
        flux Jacobian applied to ``dX``). The operator derivatives are contracted
        with ``dX`` per cell before they are gathered to the faces."""
        m, p, up = self.m, self.p, prev["up"]

        def contract(name):  # (n_blocks, ..., n_vars) . (n_blocks, n_vars)
            return np.einsum("b...v,bv->b...", prev[name], dX)

        dG, dPC, dLAM, dFL = (contract(k) for k in ("dG", "dPC", "dLAM", "dFL"))
        ddphi = (
            (dX[p, 0] - dX[m, 0])[:, None]
            + (dG[m] + dG[p]) / 2 * self.grav[:, None]
            - dPC[p]
            + dPC[m]
        )
        dq = self.tran[:, None] * (
            prev["lam"] * ddphi + np.where(up, dLAM[m], dLAM[p]) * prev["dphi"]
        )
        dflu = np.where(up[..., None], dFL[m], dFL[p])
        mult = prev["mult"][:, None]
        dF = (
            -(mult * dq)[..., None] * prev["flu"] - (mult * prev["q"])[..., None] * dflu
        )
        if self.permporo:
            r, dM, M = self.res_face, contract("dM"), prev["M"]
            Mm, Mp = M[m[r]], M[p[r]]
            dmult = np.zeros(m.size)
            dmult[r] = 2 * (Mp**2 * dM[m[r]] + Mm**2 * dM[p[r]]) / (Mm + Mp) ** 2
            dF -= (prev["q"] * dmult[:, None])[..., None] * prev["flu"]
        if self.spe is not None:
            dGu = np.where(up, dG[m], dG[p])
            dF[:, :, -1] -= (dq * prev["Gu"] + prev["q"] * dGu) * prev["su"]
        return dF

    def _scatter(self, e):
        """Cell residual of face values ``e`` (n_faces, n_eqs): + on ``block_m``, - on ``block_p``."""
        out = np.empty((self.nb, e.shape[1]))
        for c in range(e.shape[1]):
            out[:, c] = np.bincount(self.m, e[:, c], self.nb) - np.bincount(
                self.p, e[:, c], self.nb
            )
        return out

    def _normalizer(self, norm, pv_acc):
        """Per-equation norm of a cell residual as the engine's convergence check
        computes it (``calc_newton_residual_L1/L2/Linf``) over the reservoir cells."""
        from darts.nonlinear_solvers.base import Norm

        a, tiny = pv_acc[: self.nres], np.finfo(float).tiny
        if norm is Norm.LINF:
            den = np.maximum(np.abs(a), tiny)
            return lambda v: np.max(np.abs(v[: self.nres]) / den, axis=0)
        if norm is Norm.L1:
            den = np.maximum(np.abs(a.sum(axis=0)), tiny)
            return lambda v: np.abs(v[: self.nres].sum(axis=0)) / den
        den = np.sqrt(np.maximum((a**2).sum(axis=0), tiny))
        return lambda v: np.sqrt((v[: self.nres] ** 2).sum(axis=0)) / den

    def _put(self, row, prefix, values):
        for c, eq in enumerate(self.equations):
            row[f"{prefix}_{eq}"] = float(values[c])

    def _count(self, row, **flags):
        """Per-phase counts ``<name>_<phase>`` of the (n, n_phases) boolean ``flags``."""
        for name, flag in flags.items():
            counts = np.count_nonzero(flag, axis=0)
            for j, ph in enumerate(self.phases):
                row[f"{name}_{ph}"] = int(counts[j])

    def _record(self, solver, iteration, dt, t):
        engine, nb, nv, nres = self.model.physics.engine, self.nb, self.nv, self.nres
        lay, nph = self.layout, self.nph
        X = np.array(engine.X)[: nb * nv].reshape(nb, nv)
        rhs = np.array(engine.RHS)[: nb * nv].reshape(nb, nv)
        ov, od = self._operators(engine)
        faces = self._faces(X, ov)
        acc = ov[:, :nv].copy()
        present = ov[:, lay.SAT : lay.SAT + nph] > 0
        # cell derivatives the linearization at this iterate needs at the next one
        state = {
            "X": X,
            "rhs": rhs,
            "acc": acc,
            "present": present,
            "dacc": od[:, :nv].copy(),
            "dG": od[:, lay.GRAV : lay.GRAV + nph].copy(),
            "dPC": od[:, lay.PC : lay.PC + nph].copy(),
            "dLAM": od[:, lay.LAMBDA : lay.LAMBDA + nph].copy(),
            "dFL": od[:, lay.FLUX : lay.FLUX + nv * nph]
            .reshape(nb, nph, nv, nv)
            .copy(),
            "jac": None,
        }
        if self.permporo:
            state.update(M=ov[:, lay.MULT].copy(), dM=od[:, lay.MULT].copy())
        if self._jac is not None:
            state["jac"] = np.array(engine.jac_vals).reshape(-1, nv, nv)

        status = solver.status
        row = {
            "attempt": self._attempt["attempt"],
            "probe": self._probing,
            "t": t,
            "dt": dt,
            "iteration": iteration,
            "residual": status.newton_residual,
            "well_residual": status.well_residual,
        }
        norm = self._normalizer(solver.spec.norm, self.pv[:, None] * acc)
        self._put(row, "R", norm(rhs))
        self._count(row, active=faces["active"])

        prev = self._prev
        if prev is not None:
            dX = X - prev["X"]
            for k, var in enumerate(self.variables):
                row[f"dX_{var}"] = float(np.abs(dX[:nres, k]).max()) if nres else 0.0
            up, active = faces["up"], faces["active"]
            potential_reversal = up != prev["up"]
            reversal = potential_reversal & (active | prev["active"])
            activation = active & ~prev["active"]
            deactivation = prev["active"] & ~active
            appear = present & ~prev["present"]
            disappear = prev["present"] & ~present
            self._flips += reversal
            self._count(
                row,
                potential_reversal=potential_reversal,
                reversal=reversal,
                activation=activation,
                deactivation=deactivation,
                appear=appear[:nres],
                disappear=disappear[:nres],
                flipflop=self._flips >= 2,
            )
            if not self._probing:
                self.face_totals["reversal"] += reversal
                self.face_totals["activation"] += activation
                self.face_totals["deactivation"] += deactivation
                self.cell_totals["appear"] += appear[:nres]
                self.cell_totals["disappear"] += disappear[:nres]

            # face classes, first match: reversal of a nonzero flux, activity change,
            # phase-state change in either cell, smooth
            cell_switch = (appear | disappear).any(axis=1)
            face_class = np.full(self.m.size, 3, np.int8)
            face_class[cell_switch[self.m] | cell_switch[self.p]] = 2
            face_class[(activation | deactivation).any(axis=1)] = 1
            face_class[reversal.any(axis=1)] = 0

            # Taylor remainder of the face fluxes along the applied update, as residual
            e = dt * (faces["F"] - prev["F"] - self._flux_change(prev, dX)).sum(axis=1)
            parts = {
                name: self._scatter(np.where((face_class == c)[:, None], e, 0.0))
                for c, name in enumerate(
                    ("face_upwind", "face_mobility", "face_state", "face_smooth")
                )
            }
            e_acc = self.pv[:, None] * (
                acc - prev["acc"] - np.einsum("bcv,bv->bc", prev["dacc"], dX)
            )
            parts["acc_state"] = np.where(cell_switch[:, None], e_acc, 0.0)
            parts["acc_smooth"] = np.where(cell_switch[:, None], 0.0, e_acc)
            switch = (
                parts["face_upwind"]
                + parts["face_mobility"]
                + parts["face_state"]
                + parts["acc_state"]
            )
            smooth = parts["face_smooth"] + parts["acc_smooth"]
            for name, vec in parts.items():
                self._put(row, f"E_{name}", norm(vec))
            self._put(row, "E_switch", norm(switch))
            self._put(row, "E_smooth", norm(smooth))
            if prev["jac"] is not None:
                rows_of, cols = self._jac
                jdx = np.einsum("kcv,kv->kc", prev["jac"], dX[cols])
                linear = np.stack(
                    [np.bincount(rows_of, jdx[:, c], nb) for c in range(nv)], axis=1
                )
                total = rhs - prev["rhs"] - linear
                self._put(row, "E_total", norm(total))
                self._put(row, "E_other", norm(total - switch - smooth))
                self._put(row, "R_linear", norm(rhs - total))

        faces.update(state)
        self._prev = faces
        self._rows.append(row)

    # ------------------------------------------------------------------ results

    def iterations(self):
        """One row per analysed iterate (see the class docstring), as a DataFrame."""
        import pandas as pd

        return pd.DataFrame(self._rows)

    def attempts(self):
        """One row per timestep attempt (``attempt``, ``probe``, ``t``, ``dt``,
        ``converged``, ``n_newton``, final residuals, ``reason`` of a failure
        reported by the solver), as a DataFrame."""
        import pandas as pd

        return pd.DataFrame(self._attempt_rows)

    def face_fluxes(self):
        """PPU Darcy fluxes out of ``block_m`` (n_faces, n_phases, n_eqs) at the
        engine state ``X``, from the operators of the last assembly on CPU (so
        ``X`` must not have changed since) and evaluated at ``X`` on GPU."""
        engine = self.model.physics.engine
        X = np.array(engine.X)[: self.nb * self.nv].reshape(self.nb, self.nv)
        return self._faces(X, self._operators(engine)[0])["F"]

    def to_cells(self, face_values):
        """Sum of face values (n_faces[, k]) over the faces of every reservoir
        cell (n_res_blocks[, k])."""
        v = np.asarray(face_values, dtype=float)
        flat = v.ndim == 1
        v = v.reshape(v.shape[0], -1)
        out = np.stack(
            [
                (
                    np.bincount(self.m, v[:, k], self.nb)
                    + np.bincount(self.p, v[:, k], self.nb)
                )[: self.nres]
                for k in range(v.shape[1])
            ],
            axis=1,
        )
        return out[:, 0] if flat else out

    # ------------------------------------------------------------------ probe

    def probe(self, dts, max_iterations=50, stationary_point_detection=False):
        """Solve one timestep of every size in ``dts`` from the last accepted state
        with the timestep control out of the loop.

        Every solve runs the model's nonlinear solver (its spec, corrections and
        divergence guard) for at most ``max_iterations`` iterations, by default
        without the stationary-point detection; the convergence verdict is
        recorded and the engine is then rolled back to the last accepted state,
        whatever the verdict. The solver statistics and the timestep histories
        of the model are restored. Well constraint switches made during a probe
        are kept, as after any failed timestep. The iterates are recorded with
        ``probe=True``.

        :param dts: timestep sizes [days]
        :param max_iterations: iteration limit of every solve
        :param stationary_point_detection: keep the stationary-point detection
            of the solver
        :returns: DataFrame with one row per ``dt``: ``converged``, ``n_newton``,
            the final ``residual``, the last contraction ``rate`` r_n / r_n-1, the
            observed ``order`` log(r_n / r_n-1) / log(r_n-1 / r_n-2), the
            failure ``reason`` reported by the solver and the ``attempt`` index
        """
        import pandas as pd

        model = self.model
        if not self._patched or model.nonlinear_solver is not self._solver:
            raise RuntimeError("the monitor is not attached to model.nonlinear_solver")
        solver, ts_control = model.nonlinear_solver, model.ts_control
        spec, engine = solver.spec, model.physics.engine
        t = engine.t
        saved_spec = spec.max_iterations, spec.stationary_point_tolerance
        saved_stats = copy.deepcopy(solver.stats.__dict__)
        lengths = (
            len(ts_control.time),
            len(ts_control.time_step_size),
            len(solver.n_newton_iters),
        )
        saved_hooks = {
            name: solver.__dict__.get(name, _MISSING)
            for name in ("converged", "_failure_message")
        }
        verdict = {}

        def converged():
            verdict["converged"] = type(solver).converged(solver)
            return False  # the engine rolls back to the last accepted state

        rows = []
        try:
            spec.max_iterations = max_iterations
            if not stationary_point_detection:
                spec.stationary_point_tolerance = np.finfo(float).tiny
            solver.converged = converged
            solver._failure_message = lambda dt: ""
            self._probing = True
            for dt in dts:
                verdict.clear()
                solver.run_timestep(float(dt), t, 0)
                attempt = self._attempt_rows[-1]
                attempt["converged"] = verdict.get("converged", False)
                r = np.array([h[0] for h in solver.status.residual_history])
                rate = order = np.nan
                if r.size >= 2 and r[-2] > 0:
                    rate = r[-1] / r[-2]
                if r.size >= 3 and np.all(r[-3:] > 0) and r[-2] != r[-3]:
                    order = np.log(r[-1] / r[-2]) / np.log(r[-2] / r[-3])
                rows.append(
                    {
                        "dt": float(dt),
                        "converged": attempt["converged"],
                        "n_newton": attempt["n_newton"],
                        "residual": r[-1] if r.size else np.nan,
                        "rate": rate,
                        "order": order,
                        "reason": attempt["reason"],
                        "attempt": attempt["attempt"],
                    }
                )
        finally:
            self._probing = False
            for name, old in saved_hooks.items():
                if old is _MISSING:
                    solver.__dict__.pop(name, None)
                else:
                    setattr(solver, name, old)
            spec.max_iterations, spec.stationary_point_tolerance = saved_spec
            solver.stats.__dict__.update(saved_stats)
            del ts_control.time[lengths[0] :]
            del ts_control.time_step_size[lengths[1] :]
            del solver.n_newton_iters[lengths[2] :]
        return pd.DataFrame(rows)
