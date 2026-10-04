"""Fluid-space evaluation of the element-based reactive-flow operators.

The speciation (PHREEQC/Reaktoro flash) behind :class:`ElementBasedReactiveFlow`
depends only on the fluid sub-state ``y = (p, fluid element fractions)``: the
mineral entries of the state never enter it, and every engine operator depends
on them only through the molar volume of the rock+fluid mixture. This module
exploits that split:

* :class:`FluidFieldsEvaluator` -- ``y -> F(y)``: the unchanged
  :class:`ReservoirOperators` evaluated at the zero-mineral state (one flash;
  every operator that does not depend on the minerals comes out final), plus the
  fluid molar volume ``v_f`` and the surface rate ``R_m`` of every mineral.
* a *fields provider* delivering ``F`` and ``dF/dy`` for a batch of points:
  an adaptive OBL table over ``y`` only (built by
  ``PhysicsBase.create_interpolator`` around the evaluator, ``n_minerals`` fewer
  axes than the state) or :class:`DirectFields` (per-point flash with
  finite-difference gradients, no table).
* :class:`FluidSpaceOperators` -- the engine-facing operator set: gathers ``y``
  for the requested blocks, calls the provider, copies the mineral-independent
  operators with their interpolant gradients and composes the accumulation, the
  kinetic source and the permeability multiplier -- the only mineral-dependent
  operators -- with their exact gradients (:class:`~darts.physics.base.dual.Dual`).

Applicability (checked at construction): kinetic minerals only, whose amounts
do not enter the flash (probed once at the first evaluation), isothermal,
``extrapolation_flag=False``, no history fields. The composition runs on the host; a
GPU engine reads its results through the host mirror of ``operator_set_gradient_evaluator_cpu``.
"""

import numpy as np

from darts.interpolators import (
    index_vector,
    operator_set_evaluator_iface,
    operator_set_gradient_evaluator_cpu,
    value_vector,
)
from darts.physics.base.dual import Dual
from darts.physics.properties.flash_exceptions import FlashError


class FluidFieldsEvaluator(operator_set_evaluator_iface):
    """Point evaluator ``y -> F(y)`` (``n_fields = n_ops + 1 + n_min``)::

        [0, n_ops)            ReservoirOperators.evaluate at the zero-mineral state
                              (ACC / KIN / MULT slots are placeholders, recomposed later)
        n_ops                 v_f: fluid molar volume [m3/kmol] = 1 / rho_f
        n_ops + 1 + m         R_m: surface rate of mineral m [mol/s/m2]

    :param reservoir_operators: the region's :class:`ReservoirOperators`
    """

    def __init__(self, reservoir_operators):
        super().__init__()
        ops = reservoir_operators
        prop = ops.property
        if ops.thermal:
            raise NotImplementedError(
                "fluid-space operators: thermal formulation not supported"
            )
        if ops.extrapolation_flag:
            raise NotImplementedError(
                "fluid-space operators: extrapolation_flag must be False"
            )
        self.mineral_keys = list(prop.kinetic_rate_ev)
        if self.mineral_keys != list(prop.rock_density_ev):
            raise ValueError(
                "kinetic_rate_ev and rock_density_ev must list the minerals in the same order"
            )
        self.ops, self.prop = ops, prop
        self.y_axes = [0] + [int(i) for i in np.flatnonzero(prop.f_mask_state)]
        self.n_ops, self.n_min = ops.n_ops, len(self.mineral_keys)
        self.n_fields = self.n_ops + 1 + self.n_min
        self._state = value_vector(
            np.zeros(1 + prop.nc - 1)
        )  # zero-mineral state buffer
        self._values = value_vector(np.zeros(self.n_ops))

    def evaluate(self, state, values):
        x = np.asarray(self._state)
        x[self.y_axes] = np.asarray(state)[: len(self.y_axes)]
        self.ops.evaluate(self._state, self._values)
        prop = self.prop
        v = np.asarray(values)
        v[: self.n_ops] = np.asarray(self._values)
        v[self.n_ops] = 1.0 / np.sum(prop.dens_m * prop.sat)
        for m, k in enumerate(self.mineral_keys):
            v[self.n_ops + 1 + m] = prop.kinetic_rate_ev[k].surface_rate(
                prop.kin_state, prop.temperature
            )
        if not np.all(np.isfinite(v[: self.n_fields])):
            raise FlashError(
                f"fluid-space fields are not finite at y = {np.asarray(state)}"
            )
        return 0


class DirectFields(operator_set_gradient_evaluator_cpu):
    """Table-free fields provider: ``F`` from a flash per point and ``dF/dy`` by
    central finite differences along the fluid axes (forward differences where the
    step would cross the composition floor), ``1 + 2 ny`` flashes per point in one
    ``evaluate_batch`` call (parallel when the evaluator is a ParallelEvaluator)."""

    def __init__(
        self,
        fields_evaluator,
        h_rel: float = 1e-4,
        h_min: float = 1e-9,
        z_floor: float = 1e-11,
    ):
        """Step ``h = max(h_rel |y|, h_min)`` per axis: large enough that the flash
        solver's own convergence noise does not dominate the difference quotient,
        small enough for the truncation error to stay below the Newton tolerance."""
        super().__init__()
        self.evaluator = fields_evaluator
        self.n_fields, self.ny = fields_evaluator.n_fields, len(fields_evaluator.y_axes)
        self.h_rel, self.h_min, self.z_floor = h_rel, h_min, z_floor
        self.n_flash = 0

    def get_n_ops(self):
        return self.n_fields

    def evaluate(self, state, values):
        self.n_flash += 1
        return self.evaluator.evaluate(state, values)

    def evaluate_with_derivatives(self, states, states_idxs, values, derivatives):
        idx = np.asarray(states_idxs)
        ny, nf = self.ny, self.n_fields
        Y = np.asarray(states).reshape(-1, ny)[idx]
        n = len(idx)
        h = np.maximum(self.h_rel * np.abs(Y), self.h_min)
        lo, hi = Y - h, Y + h
        lo[:, 1:] = np.where(lo[:, 1:] < self.z_floor, Y[:, 1:], lo[:, 1:])
        # points: [y, y + h e_1, ..., y + h e_ny, y - h e_1, ..., y - h e_ny] per row
        P = np.repeat(Y[:, None, :], 1 + 2 * ny, axis=1)
        for j in range(ny):
            P[:, 1 + j, j] = hi[:, j]
            P[:, 1 + ny + j, j] = lo[:, j]
        n_points = n * (1 + 2 * ny)
        out = value_vector(np.zeros(n_points * nf))
        self.evaluator.evaluate_batch(value_vector(P.ravel()), n_points, out, nf)
        out = np.asarray(out).reshape(n, 1 + 2 * ny, nf)
        self.n_flash += n_points
        V = np.asarray(values).reshape(-1, nf)
        D = np.asarray(derivatives).reshape(-1, nf, ny)
        V[idx] = out[:, 0, :]
        for j in range(ny):
            D[idx, :, j] = (out[:, 1 + j, :] - out[:, 1 + ny + j, :]) / (
                hi[:, j] - lo[:, j]
            )[:, None]
        return 0


class FluidSpaceOperators(operator_set_gradient_evaluator_cpu):
    """Engine-facing operator set composed from fluid-space fields.

    :param provider: fields provider with the interpolator contract on compact ``y``
        arrays (stride ``ny``): an OBL table over ``y`` or :class:`DirectFields`
    :param n_ops_provider: operator slots the provider writes per point (the
        effective ``n_ops`` of the table, which may be padded)
    :param fields_evaluator: the region's :class:`FluidFieldsEvaluator` (layout source)
    :param n_vars: number of state variables (engine)
    """

    CHUNK = 20_000  # blocks composed per pass (bounds the temporary gradient arrays)

    def __init__(self, provider, n_ops_provider, fields_evaluator, n_vars):
        super().__init__()
        self.provider = provider
        self.n_ops_provider = int(n_ops_provider)
        fe = fields_evaluator
        self.ops, self.prop = fe.ops, fe.prop
        self.y_axes, self.n_fields, self.n_ops, self.n_min = (
            fe.y_axes,
            fe.n_fields,
            fe.n_ops,
            fe.n_min,
        )
        self.mineral_keys = fe.mineral_keys
        self.set_host_mirror_shape(int(n_vars), self.n_ops)  # for a GPU engine
        self.n_vars, self.ny = int(n_vars), len(fe.y_axes)
        if self.n_ops_provider < self.n_fields:
            raise ValueError("fields provider writes fewer slots than there are fields")
        prop = self.prop
        self.s_axes = [int(i) for i in np.flatnonzero(prop.s_mask_state)]
        self.f_axes = [int(i) for i in np.flatnonzero(prop.f_mask_state)]
        # kinetic source: rate_m = -area(sat_m) (rho_s,m 1000) R_m 86400/1000 [kmol/d/m3] with the
        # mineral volume fraction sat_m = z_m / (rho_s,m vol_sum); stoichiometry scatters it
        self.stoich = np.asarray(prop.stoich_matrix, dtype=float)
        self._probe_laws()
        self._checked = False
        self.n_evaluations = 0

    def _probe_laws(self):
        """The perm-poro, surface-area and rock-density laws are evaluated on dual
        numbers: they must be plain arithmetic (no branches / numpy ufuncs)."""
        prop = self.prop
        d = Dual.var(np.array([0.3]), 0, 1)
        laws = (
            [('permporo_mult_ev', prop.permporo_mult_ev)]
            + [
                (f'rock_density_ev[{k!r}]', prop.rock_density_ev[k])
                for k in self.mineral_keys
            ]
            + [
                (
                    f'kinetic_rate_ev[{k!r}].surface_area_ev',
                    prop.kinetic_rate_ev[k].surface_area_ev,
                )
                for k in self.mineral_keys
            ]
        )
        for name, law in laws:
            try:
                if not isinstance(law.evaluate(d), Dual):
                    raise TypeError("result is not a dual number")
            except Exception as exc:
                raise NotImplementedError(
                    f"fluid-space operators: {name}.evaluate must be plain arithmetic to be "
                    f"differentiated ({exc})"
                ) from exc

    def get_n_ops(self):
        return self.n_ops

    def evaluate(self, state, values):
        vals, _ = self.compose(np.asarray(state)[None, :])
        np.asarray(values)[:] = vals[0]
        return 0

    def evaluate_with_derivatives(self, states, states_idxs, values, derivatives):
        idx = np.asarray(states_idxs)
        X = np.asarray(states).reshape(-1, self.n_vars)
        V = np.asarray(values).reshape(-1, self.n_ops)
        D = np.asarray(derivatives).reshape(-1, self.n_ops, self.n_vars)
        if not self._checked and len(idx):
            self._check_flash_ignores_minerals(X[idx[0]])
        for start in range(0, len(idx), self.CHUNK):
            sel = idx[start : start + self.CHUNK]
            V[sel], D[sel] = self.compose(X[sel])
        self.n_evaluations += 1
        return 0

    def _check_flash_ignores_minerals(self, x):
        """Probe the assumption behind the split: perturbing the mineral entries of
        a state must leave the flash output unchanged."""
        self._checked = True
        flash = self.prop.flash_ev
        xa, xb = np.array(x, dtype=float), np.array(x, dtype=float)
        xa[self.s_axes], xb[self.s_axes] = 0.0, 0.3 / max(len(self.s_axes), 1)
        ra, rb = flash.evaluate(xa), flash.evaluate(xb)
        same = (
            np.allclose([ra[0]], [rb[0]], rtol=1e-8, atol=1e-14)
            and np.allclose(ra[1], rb[1], rtol=1e-8, atol=1e-14)
            and all(
                np.isclose(ra[4][k], rb[4][k], rtol=1e-8, atol=1e-14) for k in ra[4]
            )
        )
        if not same:
            raise ValueError(
                "fluid-space operators: the flash depends on the mineral entries of the state"
            )

    def fields_at(self, X):
        """``F`` (n, n_fields) and ``dF/dy`` (n, n_fields, ny) from the provider."""
        n = X.shape[0]
        Y = np.ascontiguousarray(X[:, self.y_axes])
        Fv = value_vector(np.zeros(n * self.n_ops_provider))
        dFv = value_vector(np.zeros(n * self.n_ops_provider * self.ny))
        rc = self.provider.evaluate_with_derivatives(
            value_vector(Y.ravel()), index_vector(np.arange(n, dtype=np.int32)), Fv, dFv
        )
        F = np.asarray(Fv).reshape(n, self.n_ops_provider)[:, : self.n_fields]
        dF = np.asarray(dFv).reshape(n, self.n_ops_provider, self.ny)[
            :, : self.n_fields, :
        ]
        if rc != 0 or not (np.all(np.isfinite(F)) and np.all(np.isfinite(dF))):
            raise FlashError(
                f"fluid-space fields provider failed (rc={rc}) or returned non-finite fields"
            )
        return F, dF

    def compose(self, X):
        """All operators (n, n_ops) and gradients (n, n_ops, n_vars) for states ``X``."""
        F, dF = self.fields_at(X)
        n, nd = X.shape
        ops, prop = self.ops, self.prop
        nc, ns = prop.nc, prop.n_solid
        # mineral-independent operators: tabulated values, gradients on the fluid axes
        values = F[:, : self.n_ops].copy()
        ders = np.zeros((n, self.n_ops, nd))
        ders[:, :, self.y_axes] = dF[:, : self.n_ops, :]

        def fld(j):
            return Dual.field(F[:, j], dF[:, j, :], self.y_axes, nd)

        p = Dual.var(X[:, 0], 0, nd)
        z_s = [Dual.var(X[:, k], k, nd) for k in self.s_axes]
        z_f = [Dual.var(X[:, k], k, nd) for k in self.f_axes]
        eps = (
            prop.eps_z
        )  # closure of the last fluid element, clamped as in get_overall_composition
        z_f.append(
            Dual.minimum(Dual.maximum(1.0 - Dual.sum(z_f), eps), 1.0 - (nc - 1) * eps)
        )
        v_f = fld(self.n_ops)
        R = [fld(self.n_ops + 1 + m) for m in range(self.n_min)]
        rho_s = [
            prop.rock_density_ev[k].evaluate(p) / prop.Mw[k] for k in self.mineral_keys
        ]  # [kmol/m3]
        S = Dual.sum(z_s)
        vol_sum = (1.0 - S) * v_f + Dual.sum(
            [z_s[m] / rho_s[m] for m in range(ns)]
        )  # [m3 per kmol of mixture]
        rho_t = 1.0 / vol_sum

        out = {}
        for m in range(ns):
            out[ops.ACC_OP + m] = z_s[m] * rho_t
        for i in range(nc - ns):
            out[ops.ACC_OP + ns + i] = (1.0 - S) * z_f[i] * rho_t
        for m, k in enumerate(self.mineral_keys):
            sat_m = z_s[m] / rho_s[m] * rho_t
            rate = (
                prop.kinetic_rate_ev[k].surface_area_ev.evaluate(sat_m)
                * rho_s[m]
                * R[m]
                * (-86400.0)
            )
            for i in np.flatnonzero(self.stoich[m]):
                slot = ops.KIN_OP + int(i)
                term = rate * float(self.stoich[m, i])
                out[slot] = term if slot not in out else out[slot] + term
        out[ops.MULT_OP] = prop.permporo_mult_ev.evaluate(
            (1.0 - S) * v_f * rho_t
        )  # k/k_max(porosity multiplier)
        for slot, d in out.items():
            values[:, slot] = d.val
            ders[:, slot, :] = d.der
        return values, ders
