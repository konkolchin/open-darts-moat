"""Fluid-space evaluation of the element-based reactive-flow operators.

The speciation (PHREEQC/Reaktoro flash) behind :class:`ElementBasedReactiveFlow`
depends only on the fluid sub-state ``y = (p, fluid element fractions)``: the
mineral entries of the state never enter it, and every engine operator depends
on them only through the molar volume of the rock+fluid mixture. This module
exploits that split:

* :class:`FluidFieldsEvaluator` -- ``y -> F(y)``: the unchanged
  :class:`ReservoirOperators` evaluated at the zero-mineral state (one flash;
  every operator that does not depend on the minerals comes out final), plus the
  fluid molar volume ``v_f`` and the kinetic fields (below).
* a *fields provider* delivering ``F`` and ``dF/dy`` for a batch of points:
  an adaptive OBL table over ``y`` only (built by
  ``PhysicsBase.create_interpolator`` around the evaluator, ``n_minerals`` fewer
  axes than the state) or :class:`DirectFields` (per-point flash with
  finite-difference gradients, no table).
* :class:`FluidSpaceOperators` -- the engine-facing operator set: gathers ``y``
  for the requested blocks, calls the provider, copies the mineral-independent
  operators with their interpolant gradients and composes the accumulation, the
  kinetic source and the permeability multipliers -- the only mineral-dependent
  operators -- with their exact gradients.

The kinetic fields (``ElementBasedReactiveFlow(kinetic_fields=...)``):

* ``'rates'`` (default): the surface rate ``R_m`` of every mineral, evaluated at the
  table nodes and interpolated. Between nodes from undersaturated to capped saturation
  ratios the interpolated rates can dissolve a mineral where the minerals it converts
  into precipitate (dolomite against calcite and magnesite).
* ``'log_kin_state'``: log10 of the ``kin_state`` entries the kinetic laws read
  (saturation ratios, activities); :class:`FluidSpaceOperators` evaluates the laws per
  cell on the interpolated entries. ``log SR`` is affine in the log activities, so the
  relations between minerals that share species (``SR_dolomite = K SR_calcite
  SR_magnesite``) hold between the nodes as at them. In the first interval of an axis,
  whose node at the composition floor has saturation ratios orders of magnitude below
  the next node's, the interpolated log10 values move the saturation point away from
  the flash's and make the rates steep, which costs Newton iterations.

The composition is written once (:meth:`FluidSpaceOperators.compose_expr`) and runs on
one of two backends (``ElementBasedReactiveFlow(composer=...)``):

* ``'python'``: :class:`~darts.physics.base.dual.Dual` arrays in numpy on the host
  (:meth:`FluidSpaceOperators.compose`); a GPU engine reads the results through the
  host mirror of ``operator_set_gradient_evaluator_cpu``.
* ``'native'``: traced once into an :class:`~darts.physics.base.op_program.OpProgram`
  (:meth:`FluidSpaceOperators.trace`) and executed per cell by
  ``darts.interpolators.operator_set_program_evaluator`` on the platform of the engine.

Applicability (checked at construction): kinetic minerals only, whose amounts
do not enter the flash (probed once by :class:`FluidFieldsEvaluator` at its first
evaluation), a capillary pressure that does not change with the solid volume
fraction, isothermal, ``extrapolation_flag=False``, no history fields.
"""

import numpy as np

from darts.interpolators import (
    index_vector,
    operator_set_evaluator_iface,
    operator_set_gradient_evaluator_cpu,
    value_vector,
)
from darts.physics.base.dual import Dual, DualAlgebra
from darts.physics.base.op_program import TraceError, trace_program
from darts.physics.properties.flash_exceptions import FlashError

LN10 = float(np.log(10.0))
# the log10 field of a zero kin_state entry (an absent species): log10 of the smallest
# normal double
LOG10_FLOOR = float(np.log10(np.finfo(float).tiny))


class FluidFieldsEvaluator(operator_set_evaluator_iface):
    """Point evaluator ``y -> F(y)`` (``n_fields = n_ops + 1 + n_kin``)::

        [0, n_ops)            ReservoirOperators.evaluate at the zero-mineral state
                              (ACC / KIN / MULT slots are placeholders, recomposed later)
        n_ops                 v_f: fluid molar volume [m3/kmol] = 1 / rho_f
        n_ops + 1 + m         'rates': R_m, surface rate of mineral m [mol/s/m2]
        n_ops + 1 + i         'log_kin_state': log10 kin_state[kin_state_keys[i]]
                              (LOG10_FLOOR for a zero entry)

    The first successful evaluation also probes that the flash ignores the mineral
    entries of the state (``ValueError`` otherwise, at every later evaluation too). A
    table served entirely from the point cache never evaluates, so it is not probed.

    :param reservoir_operators: the region's :class:`ReservoirOperators`
    :param kinetic_fields: ``'rates'`` or ``'log_kin_state'`` (see the module docstring)
    """

    def __init__(self, reservoir_operators, kinetic_fields: str = 'rates'):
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
        for name in ('rock_density_ev', 'rock_compr_ev'):
            if list(getattr(prop, name)) != self.mineral_keys:
                raise ValueError(
                    f"kinetic_rate_ev and {name} must list the same minerals in the same order"
                )
        n_rows = np.shape(prop.stoich_matrix)[0]
        if not len(self.mineral_keys) == prop.n_solid == n_rows:
            raise ValueError(
                f"{len(self.mineral_keys)} kinetic minerals for {prop.n_solid} solid "
                f"components and {n_rows} stoichiometric rows"
            )
        minerals = [str(m) for m in prop.minerals]
        if set(self.mineral_keys) == set(minerals) and self.mineral_keys != minerals:
            raise ValueError(
                f"the mineral evaluators must follow the solid components {minerals}"
            )
        self.ops, self.prop = ops, prop
        self._check_capillary_pressure_ignores_minerals()
        self.y_axes = [0] + [int(i) for i in np.flatnonzero(prop.f_mask_state)]
        self.s_axes = [int(i) for i in np.flatnonzero(prop.s_mask_state)]
        self.n_ops, self.n_min = ops.n_ops, len(self.mineral_keys)
        # the fields are the reservoir operators' values: their cache entries age with them
        self.cache_version = getattr(ops, 'cache_version', '')
        if kinetic_fields == 'rates':
            self.kin_state_keys, n_kin = [], self.n_min
        elif kinetic_fields == 'log_kin_state':
            # every entry the laws read, once, in the order of the minerals and their
            # mechanisms: the layout of the fields, so it names the cache
            self.kin_state_keys = list(
                dict.fromkeys(
                    key
                    for k in self.mineral_keys
                    for key in prop.kinetic_rate_ev[k].kin_state_keys
                )
            )
            n_kin = len(self.kin_state_keys)
            self.cache_version += '_log:' + ','.join(self.kin_state_keys)
        else:
            raise ValueError(
                f"kinetic_fields must be 'rates' or 'log_kin_state', got {kinetic_fields!r}"
            )
        self.kinetic_fields = kinetic_fields
        self.n_fields = self.n_ops + 1 + n_kin
        self._state = value_vector(
            np.zeros(1 + prop.nc - 1)
        )  # zero-mineral state buffer
        self._values = value_vector(np.zeros(self.n_ops))
        self._checked = False

    def evaluate(self, state, values):
        x = np.asarray(self._state)
        x[self.y_axes] = np.asarray(state)[: len(self.y_axes)]
        probe = None if self._checked else x.copy()
        self.ops.evaluate(self._state, self._values)
        prop = self.prop
        v = np.asarray(values)
        v[: self.n_ops] = np.asarray(self._values)
        v[self.n_ops] = 1.0 / np.sum(prop.dens_m * prop.sat)
        if self.kinetic_fields == 'rates':
            for m, k in enumerate(self.mineral_keys):
                v[self.n_ops + 1 + m] = prop.kinetic_rate_ev[k].surface_rate(
                    prop.kin_state, prop.temperature
                )
        else:
            kin = [prop.kin_state[key] for key in self.kin_state_keys]
            with np.errstate(divide='ignore'):  # a zero entry: the floor
                log_kin = np.maximum(np.log10(kin), LOG10_FLOOR)
            v[self.n_ops + 1 : self.n_fields] = log_kin
        if not np.all(np.isfinite(v[: self.n_fields])):
            raise FlashError(
                f"fluid-space fields are not finite at y = {np.asarray(state)}"
            )
        if probe is not None:
            self._check_flash_ignores_minerals(probe)
        return 0

    def _check_capillary_pressure_ignores_minerals(self):
        """``PC_OP`` is copied from the zero-mineral state, but the property container
        evaluates the capillary pressure on the overall saturations, solids included:
        the law must give the same pressures with and without a solid volume fraction
        at the same fluid saturations (a constant law, such as the default zero, does)."""
        prop, nph = self.prop, self.prop.nph
        fluid = np.zeros(nph + 1)
        fluid[:nph] = np.arange(1, nph + 1) / (nph * (nph + 1) / 2)  # unequal, sum 1
        with_solid = 0.7 * fluid
        with_solid[nph] = 0.3
        pc = prop.capillary_pressure_ev
        if not np.allclose(
            np.asarray(pc.evaluate(fluid), dtype=float),
            np.asarray(pc.evaluate(with_solid), dtype=float),
            rtol=1e-12,
            atol=0.0,
        ):
            raise NotImplementedError(
                "fluid-space operators: the capillary pressure changes with the solid "
                "volume fraction (it is evaluated on the overall saturations), so PC_OP "
                "cannot be taken from the zero-mineral state"
            )

    def _check_flash_ignores_minerals(self, x):
        """Probe the assumption behind the split: the flash at the zero-mineral state
        ``x`` and at a state with the same fluid entries plus mineral content must
        agree. It runs after the first evaluated point (and after later ones until it
        passes), so that the point's own flash is not preceded by the probe (flashes may
        warm-start from their previous call)."""
        flash = self.prop.flash_ev
        xa, xb = np.array(x, dtype=float), np.array(x, dtype=float)
        xa[self.s_axes], xb[self.s_axes] = 0.0, 0.3 / max(len(self.s_axes), 1)
        ra = _flash_outputs(flash.evaluate(xa))
        rb = _flash_outputs(flash.evaluate(xb))
        same = all(
            np.allclose(a, b, rtol=1e-8, atol=1e-14)
            for a, b in zip(ra[:3], rb[:3], strict=True)
        ) and all(
            np.isclose(ra[i][k], rb[i][k], rtol=1e-8, atol=1e-14)
            for i in (3, 4)
            for k in ra[i]
        )
        if not same:
            raise ValueError(
                "fluid-space operators: the flash depends on the mineral entries of the state"
            )
        self._checked = True


def _flash_outputs(result):
    """Copies of the flash outputs the operators read, which the probe compares:
    vapour fraction, liquid and gas compositions, phase molar densities and kinetic
    state (a flash may reuse its output buffers)."""
    return (
        float(result[0]),
        np.array(result[1], dtype=float),
        np.array(result[2], dtype=float),
        dict(result[3]),
        dict(result[4]),
    )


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
        rc = self.evaluator.evaluate_batch(value_vector(P.ravel()), n_points, out, nf)
        if rc:
            return int(rc)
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

    The mineral-dependent operators are written once in :meth:`compose_expr`;
    :meth:`compose` evaluates them on dual numbers (this operator set, the
    ``composer='python'`` backend) and :meth:`trace` records them as an operator
    program for the native backend.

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
        self.kinetic_fields, self.kin_state_keys = fe.kinetic_fields, fe.kin_state_keys
        self.set_host_mirror_shape(int(n_vars), self.n_ops)  # for a GPU engine
        self.n_vars, self.ny = int(n_vars), len(fe.y_axes)
        if self.n_ops_provider < self.n_fields:
            raise ValueError("fields provider writes fewer slots than there are fields")
        prop = self.prop
        self.s_axes = [int(i) for i in np.flatnonzero(prop.s_mask_state)]
        self.f_axes = [int(i) for i in np.flatnonzero(prop.f_mask_state)]
        # kinetic source: rate_m = -area(sat_m) (rho_s,m 1000) R_m 86400/1000 [kmol/d/m3] with the
        # mineral volume fraction above the composition floor sat_m = (z_m - min_z) / (rho_s,m vol_sum);
        # stoichiometry scatters it
        self.stoich = np.asarray(prop.stoich_matrix, dtype=float)
        self._probe_laws()
        self.n_evaluations = 0

    def _probe_laws(self):
        """The perm-poro, surface-area and rock-density laws, and with
        ``kinetic_fields='log_kin_state'`` the kinetic laws (``surface_rate`` with the
        minimum as an argument), are evaluated on dual numbers: they must be plain
        arithmetic (no branches / numpy ufuncs)."""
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
        laws = [(f'{name}.evaluate', law.evaluate) for name, law in laws]
        if self.kinetic_fields == 'log_kin_state':
            laws += [
                (
                    f'kinetic_rate_ev[{k!r}].surface_rate',
                    lambda s, kr=prop.kinetic_rate_ev[k]: kr.surface_rate(
                        dict.fromkeys(kr.kin_state_keys, s),
                        prop.temperature,
                        Dual.minimum,
                    ),
                )
                for k in self.mineral_keys
            ]
        for name, law in laws:
            try:
                if not isinstance(law(d), Dual):
                    raise TypeError("result is not a dual number")
            except Exception as exc:
                raise NotImplementedError(
                    f"fluid-space operators: {name} must be plain arithmetic to be "
                    f"differentiated ({exc})"
                ) from exc

    def get_n_ops(self):
        return self.n_ops

    def evaluate(self, state, values):
        """Operator values for one state; 0, or -2 if a value is not finite."""
        vals, _ = self.compose(np.asarray(state)[None, :])
        np.asarray(values)[:] = vals[0]
        return 0 if np.isfinite(vals).all() else -2

    def evaluate_with_derivatives(self, states, states_idxs, values, derivatives):
        """Values and gradients of the requested blocks; 0, or -2 if a value or a
        gradient entry is not finite (the code of ``operator_set_program_evaluator``,
        which makes the engine abandon the Newton iteration)."""
        idx = np.asarray(states_idxs)
        X = np.asarray(states).reshape(-1, self.n_vars)
        V = np.asarray(values).reshape(-1, self.n_ops)
        D = np.asarray(derivatives).reshape(-1, self.n_ops, self.n_vars)
        finite = True
        for start in range(0, len(idx), self.CHUNK):
            sel = idx[start : start + self.CHUNK]
            vals, ders = self.compose(X[sel])
            V[sel], D[sel] = vals, ders
            finite = finite and np.isfinite(vals).all() and np.isfinite(ders).all()
        self.n_evaluations += 1
        return 0 if finite else -2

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

    def compose_expr(self, A, x, f):
        """The mineral-dependent operators as expressions of the state and the fields,
        the single source of the composition for every backend.

        :param A: algebra namespace with ``minimum``, ``maximum`` and ``sum``
            (:class:`~darts.physics.base.dual.DualAlgebra` or a
            :class:`~darts.physics.base.op_program.TapeBuilder`)
        :param x: ``x(k)`` -> state entry ``k``
        :param f: ``f(j)`` -> field ``j`` of the provider (gradient on ``y_axes``)
        :returns: ``{slot: expression}`` for the accumulation, the kinetic source of
            the reacting elements and the permeability multipliers of the phases
        """
        ops, prop = self.ops, self.prop
        nc, ns = prop.nc, prop.n_solid
        p = x(0)
        z_s = [x(k) for k in self.s_axes]
        z_f = [x(k) for k in self.f_axes]
        eps = (
            prop.eps_z
        )  # closure of the last fluid element, clamped as in get_overall_composition
        z_f.append(A.minimum(A.maximum(1.0 - A.sum(z_f), eps), 1.0 - (nc - 1) * eps))
        v_f = f(self.n_ops)
        if self.kinetic_fields == 'rates':
            R = [f(self.n_ops + 1 + m) for m in range(self.n_min)]
        else:  # the kinetic laws on the interpolated kin_state entries
            kin = {
                key: (f(self.n_ops + 1 + i) * LN10).exp()
                for i, key in enumerate(self.kin_state_keys)
            }
            R = [
                prop.kinetic_rate_ev[k].surface_rate(kin, prop.temperature, A.minimum)
                for k in self.mineral_keys
            ]
        rho_s = [
            prop.rock_density_ev[k].evaluate(p) / prop.Mw[k] for k in self.mineral_keys
        ]  # [kmol/m3]
        S = A.sum(z_s)
        vol_sum = (1.0 - S) * v_f + A.sum(
            [z_s[m] / rho_s[m] for m in range(ns)]
        )  # [m3 per kmol of mixture]
        rho_t = 1.0 / vol_sum

        out = {}
        for m, k in enumerate(self.mineral_keys):
            # the amount up to the composition floor is inert, as in the kinetics: it
            # counts at the mineral density rho_s, not at the mixture density rho_t
            min_z = prop.kinetic_rate_ev[k].min_z
            out[ops.ACC_OP + m] = (z_s[m] - min_z) * rho_t + min_z * rho_s[m]
        for i in range(nc - ns):
            out[ops.ACC_OP + ns + i] = (1.0 - S) * z_f[i] * rho_t
        for m, k in enumerate(self.mineral_keys):
            sat_m = (z_s[m] - prop.kinetic_rate_ev[k].min_z) / rho_s[m] * rho_t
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
        # k/k_max (porosity multiplier); the law gives one value (a dual number, see
        # _probe_laws), the multiplier of every fluid phase
        mult = prop.permporo_mult_ev.evaluate((1.0 - S) * v_f * rho_t)
        for j in range(ops.nph):
            out[ops.MULT_OP + j] = mult
        return out

    def compose(self, X):
        """All operators (n, n_ops) and gradients (n, n_ops, n_vars) for states ``X``."""
        F, dF = self.fields_at(X)
        n, nd = X.shape
        # mineral-independent operators: tabulated values, gradients on the fluid axes
        values = F[:, : self.n_ops].copy()
        ders = np.zeros((n, self.n_ops, nd))
        ders[:, :, self.y_axes] = dF[:, : self.n_ops, :]
        out = self.compose_expr(
            DualAlgebra,
            lambda k: Dual.var(X[:, k], k, nd),
            lambda j: Dual.field(F[:, j], dF[:, j, :], self.y_axes, nd),
        )
        for slot, d in out.items():
            values[:, slot] = d.val
            ders[:, slot, :] = d.der
        return values, ders

    def trace(self):
        """The composition as an :class:`~darts.physics.base.op_program.OpProgram`:
        the slots of :meth:`compose_expr` computed by the program, every other slot
        passed through from the provider field of the same index (provider stride
        ``n_ops_provider``).

        The laws are evaluated once, here: the program holds their constants as they
        are now, and a later change of a law's parameters does not reach it (the
        Python composer evaluates the laws at every call).

        :raises TraceError: if a law evaluated in :meth:`compose_expr` cannot be traced
        """
        try:
            return trace_program(
                self.compose_expr,
                self.n_vars,
                self.y_axes,
                self.n_ops,
                self.n_ops_provider,
            )
        except TraceError as exc:
            raise TraceError(
                f"fluid-space operators: the composition cannot be traced ({exc}); "
                "the laws it evaluates must be plain arithmetic for composer='native'"
            ) from exc
