"""Nonlinear convergence monitor of the Darcy fluxes of the super engines.

:class:`DarcyFluxMonitor` follows every Newton iteration of a model that runs
``engine_super_cpu`` or ``engine_super_gpu`` and records, per iteration, which
faces and cells switched between consecutive iterates and how much of the
residual left after the update the switches cause:

- counts per phase: reversals of the phase potential, reversals of a nonzero
  phase flux, activations and deactivations of the upstream mobility,
  appearance and disappearance of the phase in reservoir cells, and faces whose
  phase flux reversed at least twice within the timestep attempt (flip-flops);
  with hybrid upwinding (``model.discretization.upwinding = IHU()``) a reversal on an IHU
  face is a change of side of the donor of its viscous, gravity or capillary
  part, or a sign change of the phase flux;
- the Taylor remainder of the face fluxes and of the accumulation along the
  update actually applied, scattered to the cell residuals and measured with
  the norm of the convergence check. The face part is split by phase flux:
  fluxes of a phase that reversed, of a phase whose activity changed, fluxes
  next to a cell where a phase appeared or disappeared, and smooth fluxes. On CPU, the remainder of the whole residual follows from the assembled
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


_INV_PI = 0.31830988618379067154


class _Layout:
    """Operator offsets of the super engines (engine_super_cpu.hpp) for ``ne``
    equations and ``nph`` phases."""

    def __init__(self, ne: int, nph: int):
        self.FLUX = ne
        kin = ne + ne * nph + 2 * nph + ne * nph  # after flux, density, upsat, gradient
        self.GRAV = kin + ne
        self.PC = self.GRAV + nph
        self.MULT = self.PC + nph
        self.LAMBDA = self.MULT + nph
        self.SAT = self.LAMBDA + nph
        # saturation, enthalpy, temperature and pressure operators close the set
        self.N_OPS = self.SAT + 2 * nph + 2


def _face_weights(saturation, s_m, s_p, rho_m, rho_p):
    """Weights ``(c_m, c_p, e_m, e_p)`` of the face density (c_m rho_m + c_p rho_p) / 2
    of gravity_face_weights (engines/src/ihu_flux.hpp) for the saturation weights,
    ``e`` the derivatives with respect to the saturations; None for the mean."""
    if not saturation:
        return None
    w_m, w_p = np.maximum(s_m, 0.0) + 1e-10, np.maximum(s_p, 0.0) + 1e-10
    inv_w = 1 / (w_m + w_p)
    e_m = np.where(s_m > 0, w_p * (rho_m - rho_p) * inv_w * inv_w, 0.0)
    e_p = np.where(s_p > 0, w_m * (rho_p - rho_m) * inv_w * inv_w, 0.0)
    return 2 * w_m * inv_w, 2 * w_p * inv_w, e_m, e_p


def _face_density(w, G_m, G_p):
    """Face density (n, n_phases) for the weights of :func:`_face_weights`."""
    return (G_m + G_p) / 2 if w is None else (w[0] * G_m + w[1] * G_p) / 2


def _face_density_change(w, dG_m, dG_p, dS_m, dS_p):
    """Change of :func:`_face_density` for the cell changes of density and saturation."""
    if w is None:
        return (dG_m + dG_p) / 2
    return (w[0] * dG_m + w[1] * dG_p) / 2 + w[2] * dS_m + w[3] * dS_p


class DarcyFluxMonitor:
    """Per-iteration switch counts and Taylor remainders of the Darcy face fluxes.

    Attach the monitor after ``model.init()`` (and after any ``model.reset()``,
    which may replace the nonlinear solver). It wraps ``run_timestep`` and
    ``on_iteration`` of the model's nonlinear solver (and of its fallback
    solvers) on the instance, and analyses every assembled iterate before the
    convergence check. :meth:`detach` restores the solver.

    Faces are the connections of the mesh, each taken once (``block_m <
    block_p``), reservoir faces and well connections alike; the flux of a face
    is the Darcy flux of the engine out of ``block_m``: PPU, or with
    ``upwinding = IHU()`` the WA-HU flux of engines/src/ihu_flux.hpp on
    reservoir faces inside one property region (``fi``), with the face density
    of ``terms.gravity_face_density``. Operator values come from the engine
    on CPU and from the model's interpolators on GPU (the same device kernel as
    the engine's assembly).

    Results:

    - :meth:`iterations`: one row per analysed iterate (``attempt``, ``probe``,
      ``t``, ``dt``, ``iteration``, the residuals of the solver, per equation
      ``R_<eq>``, the residual in the norm of the solver, and per phase
      ``active_<phase>``, the faces with a nonzero upstream mobility). From the
      second iterate of an attempt on: per variable ``dX_<var>``, the largest
      update over the reservoir cells; per phase the counts
      ``potential_reversal_``, ``reversal_``, ``activation_``,
      ``deactivation_``, ``appear_``, ``disappear_`` and ``flipflop_``; with
      IHU the number of faces whose viscous, gravity or capillary donor changed
      side, ``viscous_reversal``, ``gravity_reversal``, ``capillary_reversal``; per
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
        self.scheme = getattr(engine, "flux_scheme", "ppu")
        if self.scheme not in ("ppu", "ihu"):
            raise NotImplementedError(f"unknown engine.flux_scheme {self.scheme!r}")
        from darts.engines import sim_params

        if engine.params.transport_scheme != sim_params.spu:
            raise NotImplementedError(
                "DarcyFluxMonitor rebuilds single-point upstream fluxes, not WENO2"
            )
        self.saturation_weights = (
            engine.params.gravity_face_density == sim_params.grav_density_saturation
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
        # IHU faces: reservoir faces inside one property region (engine_super_cpu/gpu)
        op_num = np.asarray(mesh.op_num)[: self.nb]
        if self.scheme == "ihu":
            if self.nph != 2:
                raise NotImplementedError("IHU is two-phase")
            self.fi = np.flatnonzero(self.res_face & (op_num[self.m] == op_num[self.p]))
            self.ihu_gamma = float(engine.ihu_smoothing)
            self.ihu_rho_ref = float(engine.ihu_reference_density)
        else:
            self.fi = np.zeros(0, np.intp)
        self.is_ihu = np.zeros(self.m.size, bool)
        self.is_ihu[self.fi] = True
        # PPU faces: all faces, a slice (views, no copies), unless IHU takes some
        self.pf = np.flatnonzero(~self.is_ihu) if self.fi.size else slice(None)

        if self.gpu:
            from darts.engines import index_vector, value_vector

            # per operator region: block indices, and compact state / output buffers
            # holding the blocks of the region only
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
        if self.scheme == "ihu":
            for key in ("viscous_reversal", "gravity_reversal", "capillary_reversal"):
                self.face_totals[key] = np.zeros(nf, np.int64)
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
        """Darcy fluxes out of ``block_m`` (``F``: n_faces, n_phases, n_eqs) as
        engine_super_cpu/gpu assembles them, the PPU upstream side (``up``, True:
        ``block_m``, the sign of the phase potential on every face) and the
        activity (``active``: nonzero upstream mobility, on IHU faces nonzero
        phase flux) per face and phase, and the factors of the flux that
        :meth:`_flux_change` linearizes: of the PPU faces (``self.pf``) and, under
        ``ihu``, of the IHU faces (``self.fi``, :meth:`_ihu`)."""
        lay, nph, ne = self.layout, self.nph, self.nv
        G = ov[:, lay.GRAV : lay.GRAV + nph]
        PC = ov[:, lay.PC : lay.PC + nph]
        LAM = ov[:, lay.LAMBDA : lay.LAMBDA + nph]
        S = ov[:, lay.SAT : lay.SAT + nph]
        FL = ov[:, lay.FLUX : lay.FLUX + ne * nph].reshape(-1, nph, ne)
        mult = np.ones((self.m.size, nph))
        if self.permporo:
            r = self.res_face
            Mm = ov[self.m[r], lay.MULT : lay.MULT + nph]
            Mp = ov[self.p[r], lay.MULT : lay.MULT + nph]
            s = Mm + Mp
            mult[r] = np.where(s == 0, 0.0, 2 * Mm * Mp / np.where(s == 0, 1.0, s))

        # PPU faces; phase potential difference seen from block_m, in the engine's order of operations
        pf = self.pf
        m, p, tran, grav = self.m[pf], self.p[pf], self.tran[pf], self.grav[pf]
        w = _face_weights(self.saturation_weights, S[m], S[p], G[m], G[p])
        dphi = (
            (X[p, 0] - X[m, 0])[:, None]
            + _face_density(w, G[m], G[p]) * grav[:, None]
            - PC[p]
            + PC[m]
        )
        up = dphi < 0  # the phase leaves block_m
        lam = np.where(up, LAM[m], LAM[p])
        q = tran[:, None] * lam * dphi
        flu = np.where(up[..., None], FL[m], FL[p])
        F = -(q * mult[pf])[..., None] * flu
        ppu = dict(dphi=dphi, up=up, lam=lam, q=q, flu=flu, w=w)
        if self.spe is not None:
            # potential-energy flux of the energy equation (not scaled by the multiplier)
            ppu["Gu"] = np.where(up, G[m], G[p])
            ppu["su"] = np.where(up, self.spe[m][:, None], self.spe[p][:, None])
            F[:, :, -1] -= q * ppu["Gu"] * ppu["su"]
        active = lam > 0
        faces = {"ppu": ppu, "mult": mult}
        if not self.fi.size:
            faces.update(F=F, up=up, active=active)
            return faces

        # cell values of the IHU kernel, copied: on CPU ``ov`` is the engine's memory
        P = {
            "LAM": LAM.copy(),
            "G": G.copy(),
            "S": S.copy(),
            "PC": PC.copy(),
            "FL": FL.copy(),
        }
        if self.spe is not None:  # potential energy of the phase mass in the energy row
            P["FL"][:, :, -1] += G * self.spe[:, None]
        ihu = self._ihu(X, P, mult[self.fi])
        nf = self.m.size
        faces["F"] = np.empty((nf, nph, ne))
        faces["up"] = np.empty((nf, nph), bool)
        faces["active"] = np.empty((nf, nph), bool)
        faces["F"][pf], faces["up"][pf], faces["active"][pf] = F, up, active
        fi = self.fi
        faces["F"][fi] = ihu["F"]
        faces["up"][fi] = ihu["pot"] > 0  # the PPU potential difference is -pot
        faces["active"][fi] = ihu["active"]
        faces.update(ihu=ihu, P=P)
        return faces

    def _ihu(self, X, P, mult):
        """WA-HU TV fluxes of engines/src/ihu_flux.hpp out of ``block_m`` on the IHU
        faces (``F``: n, 2, n_eqs) from the cell values ``P`` of the operators and
        the face multipliers ``mult`` (n, 2) of the phase mobilities, the donors and
        terms that decide its switches, and the intermediate values
        :meth:`_ihu_change` linearizes.
        Expressions follow the kernel's order of operations."""
        f = self.fi
        m, p = self.m[f], self.p[f]
        T, g = self.tran[f], self.grav[f]
        Lm, Lp = P["LAM"][m], P["LAM"][p]
        lm, lp = mult * Lm, mult * Lp
        w = _face_weights(
            self.saturation_weights, P["S"][m], P["S"][p], P["G"][m], P["G"][p]
        )
        if w is None:
            gp = g[:, None] * (P["G"][m] + P["G"][p]) / 2
        else:
            gp = g[:, None] * (w[0] * P["G"][m] + w[1] * P["G"][p]) / 2
        cap = P["PC"][p] - P["PC"][m]
        pot = (X[m, 0] - X[p, 0])[:, None] - gp + cap
        scale = np.abs(g) * self.ihu_rho_ref
        smooth = (scale > 0)[:, None]
        sc = np.where(scale > 0, scale, 1.0)[:, None]
        arg = self.ihu_gamma * pot / sc
        beta = np.where(smooth, 0.5 + _INV_PI * np.arctan(arg), (pot >= 0) * 1.0)
        lwa = beta * lm + (1 - beta) * lp
        ut = T * lwa[:, 0] * pot[:, 0] + T * lwa[:, 1] * pot[:, 1]

        # viscous part: both mobilities upstream of the total velocity
        vm = ut >= 0
        lv = np.where(vm[:, None], lm, lp)
        sv = lv[:, 0] + lv[:, 1]
        okv = sv > 0
        svs = np.where(okv, sv, 1.0)[:, None]
        qV = np.where(okv[:, None], lv / svs * ut[:, None], 0.0)

        def exchange(fd):
            # phase 0 from block_m and phase 1 from block_p when fd >= 0, else swapped
            d0 = fd >= 0
            l0 = np.where(d0, lm[:, 0], lp[:, 0])
            l1 = np.where(d0, lp[:, 1], lm[:, 1])
            s = l0 + l1
            ok = s > 0
            ex = np.where(ok, l0 * l1 / np.where(ok, s, 1.0), 0.0)
            q0 = T * ex * fd
            return dict(
                d0=d0, l0=l0, l1=l1, s=s, ok=ok, ex=ex, fd=fd, q=np.stack([q0, -q0], 1)
            )

        gx = exchange(gp[:, 1] - gp[:, 0])
        cx = exchange(cap[:, 0] - cap[:, 1])
        FLm, FLp = P["FL"][m], P["FL"][p]
        F = np.zeros((f.size, 2, FLm.shape[2]))
        for q in (qV, gx["q"], cx["q"]):
            F += q[..., None] * np.where((q >= 0)[..., None], FLm, FLp)
        qnet = qV + gx["q"] + cx["q"]
        return dict(
            F=F,
            vm=vm,
            gm0=gx["d0"],
            cm0=cx["d0"],
            qV=qV,
            exG=gx["ex"],
            exC=cx["ex"],
            qnet=qnet,
            # the phase can cross the face: mobile at its viscous donor or in an exchange
            active=(lv > 0) | (gx["ex"] > 0)[:, None] | (cx["ex"] > 0)[:, None],
            pot=pot,
            w=w,
            mult=mult,
            Lm=Lm,
            Lp=Lp,
            lm=lm,
            lp=lp,
            smooth=smooth,
            sc=sc,
            arg=arg,
            beta=beta,
            lwa=lwa,
            ut=ut,
            lv=lv,
            svs=svs,
            okv=okv,
            gx=gx,
            cx=cx,
            FLm=FLm,
            FLp=FLp,
        )

    def _ihu_change(self, c, dX, dP, dmult):
        """Change of the fluxes of :meth:`_ihu` (intermediates ``c``) that the
        kernel's derivatives predict for the update ``dX``, the cell changes ``dP``
        of the operators and the change ``dmult`` of the face multipliers, at fixed
        donors."""
        f = self.fi
        m, p = self.m[f], self.p[f]
        T, g = self.tran[f], self.grav[f]
        dlm = c["mult"] * dP["LAM"][m] + dmult * c["Lm"]
        dlp = c["mult"] * dP["LAM"][p] + dmult * c["Lp"]
        dgp = g[:, None] * _face_density_change(
            c["w"], dP["G"][m], dP["G"][p], dP["S"][m], dP["S"][p]
        )
        dcap = dP["PC"][p] - dP["PC"][m]
        dpot = (dX[m, 0] - dX[p, 0])[:, None] - dgp + dcap
        dbeta = (
            np.where(
                c["smooth"],
                _INV_PI * self.ihu_gamma / c["sc"] / (1 + c["arg"] * c["arg"]),
                0.0,
            )
            * dpot
        )
        dlwa = c["beta"] * dlm + (1 - c["beta"]) * dlp + dbeta * (c["lm"] - c["lp"])
        dut = (T[:, None] * (dlwa * c["pot"] + c["lwa"] * dpot)).sum(axis=1)
        lv, svs, ut = c["lv"], c["svs"], c["ut"]
        dlv = np.where(c["vm"][:, None], dlm, dlp)
        dfr0 = (lv[:, 1] * dlv[:, 0] - lv[:, 0] * dlv[:, 1]) / svs[:, 0] ** 2
        dqV = np.where(
            c["okv"][:, None],
            np.stack([dfr0, -dfr0], 1) * ut[:, None] + lv / svs * dut[:, None],
            0.0,
        )

        def dexchange(x, dfd):
            dl0 = np.where(x["d0"], dlm[:, 0], dlp[:, 0])
            dl1 = np.where(x["d0"], dlp[:, 1], dlm[:, 1])
            ss = np.where(x["ok"], x["s"], 1.0)
            dex = np.where(
                x["ok"], (x["l1"] ** 2 * dl0 + x["l0"] ** 2 * dl1) / (ss * ss), 0.0
            )
            dq0 = T * (dex * x["fd"] + x["ex"] * dfd)
            return np.stack([dq0, -dq0], 1)

        dqG = dexchange(c["gx"], dgp[:, 1] - dgp[:, 0])
        dqC = dexchange(c["cx"], dcap[:, 0] - dcap[:, 1])
        FLm, FLp = c["FLm"], c["FLp"]
        dFLm, dFLp = dP["FL"][m], dP["FL"][p]
        dF = np.zeros_like(FLm)
        for q, dq in ((c["qV"], dqV), (c["gx"]["q"], dqG), (c["cx"]["q"], dqC)):
            fm = (q >= 0)[..., None]
            dF += dq[..., None] * np.where(fm, FLm, FLp) + q[..., None] * np.where(
                fm, dFLm, dFLp
            )
        return dF

    def _flux_change(self, prev, dX):
        """Change of the face fluxes of :meth:`_faces` that their linearization at
        the previous iterate ``prev`` predicts for the update ``dX`` (the engine's
        flux Jacobian applied to ``dX``). The operator derivatives are contracted
        with ``dX`` per cell before they are gathered to the faces."""
        pp, pf = prev["ppu"], self.pf
        m, p, up = self.m[pf], self.p[pf], pp["up"]

        def contract(name):  # (n_blocks, ..., n_vars) . (n_blocks, n_vars)
            return np.einsum("b...v,bv->b...", prev[name], dX)

        dG, dPC, dLAM, dFL, dS = (
            contract(k) for k in ("dG", "dPC", "dLAM", "dFL", "dS")
        )
        ddphi = (
            (dX[p, 0] - dX[m, 0])[:, None]
            + _face_density_change(pp["w"], dG[m], dG[p], dS[m], dS[p])
            * self.grav[pf][:, None]
            - dPC[p]
            + dPC[m]
        )
        dq = self.tran[pf][:, None] * (
            pp["lam"] * ddphi + np.where(up, dLAM[m], dLAM[p]) * pp["dphi"]
        )
        dflu = np.where(up[..., None], dFL[m], dFL[p])
        mult = prev["mult"][pf]
        dFp = -(mult * dq)[..., None] * pp["flu"] - (mult * pp["q"])[..., None] * dflu
        dmult = np.zeros((self.m.size, self.nph))
        if self.permporo:
            r, dM, M = self.res_face, contract("dM"), prev["M"]
            Mm, Mp = M[self.m[r]], M[self.p[r]]
            s = Mm + Mp
            dmult[r] = np.where(
                s == 0,
                0.0,
                2
                * (Mp**2 * dM[self.m[r]] + Mm**2 * dM[self.p[r]])
                / np.where(s == 0, 1.0, s) ** 2,
            )
            dFp -= (pp["q"] * dmult[pf])[..., None] * pp["flu"]
        if self.spe is not None:
            dGu = np.where(up, dG[m], dG[p])
            dFp[:, :, -1] -= (dq * pp["Gu"] + pp["q"] * dGu) * pp["su"]
        if not self.fi.size:
            return dFp
        dF = np.empty((self.m.size,) + dFp.shape[1:])
        dF[pf] = dFp
        fi = self.fi
        dP = {"LAM": dLAM, "G": dG, "S": dS, "PC": dPC, "FL": dFL}
        if self.spe is not None:
            dP["FL"] = dFL.copy()
            dP["FL"][:, :, -1] += dG * self.spe[:, None]
        dF[fi] = self._ihu_change(prev["ihu"], dX, dP, dmult[fi])
        return dF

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
            "dS": od[:, lay.SAT : lay.SAT + nph].copy(),
            "dFL": od[:, lay.FLUX : lay.FLUX + nv * nph]
            .reshape(nb, nph, nv, nv)
            .copy(),
            "jac": None,
        }
        if self.permporo:
            state.update(
                M=ov[:, lay.MULT : lay.MULT + nph].copy(),
                dM=od[:, lay.MULT : lay.MULT + nph].copy(),
            )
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
            ihu_switches = {}
            if self.fi.size:
                # IHU faces switch for a phase where a donor of its viscous, gravity or
                # capillary part changes side while that part flows, or where its flux
                # changes sign
                ih, ihp = faces["ihu"], prev["ihu"]
                vis_phase = (ih["vm"] != ihp["vm"])[:, None] & (
                    (ih["qV"] != 0) | (ihp["qV"] != 0)
                )
                vis = vis_phase.any(axis=1)
                grv = (ih["gm0"] != ihp["gm0"]) & ((ih["exG"] > 0) | (ihp["exG"] > 0))
                cap = (ih["cm0"] != ihp["cm0"]) & ((ih["exC"] > 0) | (ihp["exC"] > 0))
                sign_change = np.sign(ih["qnet"]) * np.sign(ihp["qnet"]) < 0
                reversal[self.fi] = sign_change | vis_phase | (grv | cap)[:, None]
                ihu_switches = dict(
                    viscous_reversal=vis, gravity_reversal=grv, capillary_reversal=cap
                )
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
            for name, flag in ihu_switches.items():
                row[name] = int(np.count_nonzero(flag))
            if not self._probing:
                self.face_totals["reversal"] += reversal
                self.face_totals["activation"] += activation
                self.face_totals["deactivation"] += deactivation
                self.cell_totals["appear"] += appear[:nres]
                self.cell_totals["disappear"] += disappear[:nres]
                for name, flag in ihu_switches.items():
                    self.face_totals[name][self.fi] += flag

            # classes of the phase fluxes of every face, first match: reversal of that
            # phase, change of its activity, phase-state change in either cell, smooth
            cell_switch = (appear | disappear).any(axis=1)
            flux_class = np.full((self.m.size, nph), 3, np.int8)
            flux_class[cell_switch[self.m] | cell_switch[self.p]] = 2
            flux_class[activation | deactivation] = 1
            flux_class[reversal] = 0

            # Taylor remainder of the phase fluxes along the applied update, as residual,
            # scattered per class in one pass
            e = dt * (faces["F"] - prev["F"] - self._flux_change(prev, dX))
            by_class = np.zeros((4 * nb, nv))
            for j in range(nph):
                k = flux_class[:, j].astype(np.intp) * nb
                for c in range(nv):
                    by_class[:, c] += np.bincount(k + self.m, e[:, j, c], 4 * nb)
                    by_class[:, c] -= np.bincount(k + self.p, e[:, j, c], 4 * nb)
            by_class = by_class.reshape(4, nb, nv)
            parts = dict(
                zip(
                    ("face_upwind", "face_mobility", "face_state", "face_smooth"),
                    by_class,
                    strict=True,
                )
            )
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
