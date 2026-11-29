"""Built-in phase boundaries for :class:`~darts.nonlinear_solvers.PhaseStopSpec`.

:func:`phase_disappearance` builds the boundary at which a fluid phase j disappears from
a reservoir block, from the tie-line of the Newton iterate: the phase compositions
``x_jc = ops[FLUX_OP + j * ne + c] / ops[DENS_OP + j]`` of the iterate's operator values
(``c`` the component's index in the physics' component list), frozen within the
iteration, and the lever rule. For a lever vector ``u`` over the fluid components, with
``l_j = u . x_j`` and ``l_k = u . x_k`` for the remaining phase k, the frozen-tie-line
phase fraction of j is::

    nu_j = (u . n / sum(n) - l_k) / (l_j - l_k)

where ``n`` are the fluid amounts of the block, an affine map ``n = A z + b`` of its
composition variables (solids excluded). Phase j vanishes at ``nu_j = 0``. The stop aims
at ``u . n = l* sum(n)``, with ``l* = l_k - margin * s * |l_k|`` and
``s = sign(l_j - l_k)``, i.e. at ``nu_j* = -margin |l_k| / |l_j - l_k|`` (for the
tie-line lever, whose ``l_k`` has no scale of its own, ``l* = l_k - margin (l_j - l_k)``
and ``nu_j* = -margin``): just past the boundary for ``margin > 0``, just inside it for
``margin < 0``. That target is the hyperplane ``g(n) = s sum_c (u_c - l*) n_c = 0``
through the origin of fluid-amount space, so the fraction of the update that reaches it,
``alpha = g(n) / g(dn)``, is exact for any affine map and any lever.
"""

import warnings

import numpy as np

_LEVERS = ("key", "rr", "ls")


def _index(names, item, what):
    """Position of ``item`` (a name or an index) in ``names``."""
    if isinstance(item, str):
        if item not in names:
            raise ValueError(f"unknown {what} {item!r}, expected one of {names}")
        return names.index(item)
    if isinstance(item, bool) or not isinstance(item, int | np.integer):
        raise TypeError(f"{what} must be a name or an index, got {item!r}")
    if not 0 <= item < len(names):
        raise ValueError(f"{what} index {item} out of range for {names}")
    return int(item)


def phase_disappearance(
    physics,
    phase,
    remaining,
    *,
    lever="key",
    key=None,
    margin=1e-3,
    saturation=None,
    presence=1e-6,
    face_tol=None,
    components=None,
    state_map=None,
):
    """Boundary for :class:`~darts.nonlinear_solvers.PhaseStopSpec` that keeps a block
    holding phases ``phase`` (j) and ``remaining`` (k) at the Newton iterate from losing
    phase j across its frozen-tie-line boundary in one iteration (see the module
    docstring). A block whose update would cross the target is stopped only if both
    phases are present (``DENS`` and ``SAT`` > 0), no other fluid phase that holds one
    of their components is (``SAT`` > 0: it takes a share of the fluid amounts),
    ``nu_j > presence``, ``l_j != l_k``, the boundary and the target lie off the
    composition floor, the iterate lies off the target by more than round-off (``g0``
    above ``1e-12`` of its scale) and the stopped update keeps a positive fluid amount;
    otherwise its ``g0`` is NaN. The fluid phases are the first ``np_fl`` of the
    property container, so a solid phase never exempts a block. Components that neither
    phase holds (e.g. one that only an immobile third phase holds) are left out of the
    lever rule. The state map reads compositions, not their logarithms: with
    ``ChopSpec(log_transform=True)`` the boundary raises a ``ValueError``.

    The dew point of the aqueous phase of a binary H2O-CO2 fluid, landing at 0.999 times
    the water fraction of the vapour::

        PhaseStopSpec(boundary=phase_disappearance(self.physics, "Aq", "V", key="H2O"))

    :param physics: the model's physics (the reservoir operators of its first region
        give the operator layout) or a reservoir operator set (``FLUX_OP``, ``DENS_OP``,
        ``SAT_OP``, ``ne`` and the ``phases_name``/``components_name`` of its property
        container).
    :param phase: the disappearing phase j, a name or an index of the phases.
    :param remaining: the phase k that remains, a name or an index.
    :param lever: ``'key'``: ``u`` is the unit vector of component ``key``; ``'rr'``:
        ``u_c = x_jc / x_kc = 1 / K_c``, the frozen-K Rachford-Rice boundary (exact for
        constant K values); ``'ls'``: ``u = x_j - x_k``, the tie-line direction. In a
        binary fluid all three give the same boundary.
    :param key: the component of ``lever='key'``, a name or an index; ``None``: per
        block, the component phase j is most enriched in (the largest ``x_jc / x_kc``).
    :param margin: signed offset of the target relative to ``l_k`` (for ``lever='ls'``
        the phase fraction ``nu_j* = -margin``), ``|margin| < 1``. ``> 0`` lands a
        stopped block just past the boundary, where phase j has gone, so the next
        iteration normally leaves it alone; ``< 0`` just inside it, with a small
        ``nu_j`` left, which needs ``PhaseStopSpec.max_stops_per_cell`` against a creep
        of stops.
    :param saturation: ``None`` or the saturation of phase j at which a stopped block lands,
        inside the phase region: ``nu_j* = S rho_j / (S rho_j + (1 - S) rho_k)`` with the
        iterate's molar densities. It replaces ``margin`` and, like ``margin < 0``, needs
        ``PhaseStopSpec.max_stops_per_cell``. A gas phase that a brine dissolves at a
        bubble point keeps a target saturation of its own, whatever the solubility.
    :param presence: ``None`` (no test) or the smallest frozen-tie-line phase fraction
        ``nu_j`` of a block that is stopped; traces of phase j take the full update.
        ``None`` (the hydrate model's rule) also stops a block between the boundary and
        the target, e.g. one landed past the boundary that its flash still sees with
        phase j; combine it with ``PhaseStopSpec.max_stops_per_cell``.
    :param face_tol: composition floor of the boundary; ``None``: 10 times
        ``physics.sim_eps``, the floor of the Newton update. A block is exempt when the
        boundary point ``x_k`` or the target on the frozen tie-line,
        ``x_k + nu_j* (x_j - x_k)``, puts a component that phase j holds above
        ``face_tol`` at or below it: there the boundary lies on a face of the
        composition simplex (e.g. phase j holds a component that phase k cannot), which
        the composition correction handles. Also the smallest ``x_kc`` of the ``'rr'``
        lever.
    :param components: the fluid components (names or indices) in the order of the rows
        of the state map; ``None``: all components but the solids.
    :param state_map: ``None`` or ``(cols, A, b)``: the fluid amounts
        ``n = X[:, cols] @ A.T + b`` (``b`` may be ``None``). ``None`` maps the
        compositional state ``[p, z_0, ..., z_{nc-2}(, T)]``: with
        ``engine.n_solid > 0`` the solids are the first components and the fluid
        compositions form a simplex of their own (the closure is the last fluid
        component, as in the composition correction and the chop of the engine);
        otherwise solids, if any (``nc_sol``), are the last components, and the closure
        is a solid, or the last fluid component without solids.
    :returns: ``boundary(solver, X, dX, ops) -> (g0, dg)``.
    """
    if lever not in _LEVERS:
        raise ValueError(f"lever must be one of {_LEVERS}, got {lever!r}")
    if key is not None and lever != "key":
        raise ValueError(f"key is the component of lever='key', got lever={lever!r}")
    if saturation is not None and not 0 < saturation < 1:  # also rejects NaN
        raise ValueError(f"saturation must lie in (0, 1), got {saturation!r}")
    if not (np.isfinite(margin) and abs(margin) < 1):
        raise ValueError(f"margin must be finite with |margin| < 1, got {margin!r}")
    for name, value in (("presence", presence), ("face_tol", face_tol)):
        if value is not None and not value >= 0:  # also rejects NaN
            raise ValueError(f"{name} must be >= 0 or None, got {value!r}")
    is_physics = hasattr(physics, "reservoir_operators")
    prop = None if is_physics else physics.property
    phases = list(physics.phases if is_physics else prop.phases_name)
    names = list(physics.components if is_physics else prop.components_name)
    j, k = _index(phases, phase, "phase"), _index(phases, remaining, "phase")
    if j == k:
        raise ValueError(f"phase and remaining are the same phase {phases[j]!r}")
    chosen = (
        None
        if components is None
        else [_index(names, c, "component") for c in components]
    )
    if state_map is not None:
        cols, A, b = state_map
        cols, A = [int(c) for c in cols], np.asarray(A, dtype=float)
        b = np.zeros(A.shape[0]) if b is None else np.asarray(b, dtype=float)
    cache = {}

    def layout(solver):
        """Operator columns and state map, resolved once per engine."""
        engine = solver.engine
        if cache.get("engine") is engine:
            return cache
        ops = (
            next(iter(physics.reservoir_operators.values())) if is_physics else physics
        )
        nc, n_solid = len(names), int(getattr(engine, "n_solid", 0))
        if chosen is not None:
            fluid = chosen
        elif n_solid:
            fluid = list(range(n_solid, nc))
        else:  # solids last; the element-based chemistry operators set nc_fl = -1
            nc_fl = getattr(ops, "nc_fl", nc)
            fluid = list(range(nc_fl if nc_fl > 0 else nc))
        if state_map is None:  # the composition columns z_0 .. z_{nc-2}
            m_cols, m_b = list(range(1, nc)), np.zeros(len(fluid))
            m_A = np.zeros((len(fluid), nc - 1))
            for r, c in enumerate(fluid):
                if c < nc - 1:
                    m_A[r, c] = 1.0
                else:  # the closure of its simplex
                    m_A[r, n_solid:], m_b[r] = -1.0, 1.0
        else:
            m_cols, m_A, m_b = cols, A, b
            if m_A.shape != (len(fluid), len(m_cols)) or m_b.shape != (len(fluid),):
                raise ValueError(
                    f"state_map: A must be {len(fluid)} x {len(m_cols)} and b of "
                    f"length {len(fluid)} for the fluid components "
                    f"{[names[c] for c in fluid]}, got {m_A.shape} and {m_b.shape}"
                )
        if key is not None and _index(names, key, "component") not in fluid:
            raise ValueError(
                f"key {key!r} is not a fluid component {[names[c] for c in fluid]}"
            )
        stop = getattr(getattr(solver, "spec", None), "phase_stop", None)
        inside = margin < 0 or saturation is not None
        if inside and stop is not None and stop.max_stops_per_cell is None:
            warnings.warn(
                "phase_disappearance with margin < 0 or a saturation lands a block inside the phase "
                "region, where later iterations stop it again; set "
                "PhaseStopSpec.max_stops_per_cell (e.g. 1)",
                RuntimeWarning,
                stacklevel=2,
            )
        sim_eps = getattr(
            physics if is_physics else solver.model.physics, "sim_eps", 0.0
        )
        n_fl = getattr(ops.property, "np_fl", -1)
        n_fl = n_fl if n_fl > 0 else len(phases)  # the chemistry operators set -1
        others = [p for p in range(n_fl) if p not in (j, k)]
        flux = ops.FLUX_OP + ops.ne * np.arange(len(phases))[:, None] + fluid
        cache.update(
            engine=engine,
            # DENS_j, DENS_k, FLUX of the fluid components in phases j and k, then SAT
            # and FLUX of each other fluid phase
            ops_cols=[ops.DENS_OP + j, ops.DENS_OP + k, *flux[j], *flux[k]]
            + [c for p in others for c in (ops.SAT_OP + p, *flux[p])],
            nF=len(fluid),
            sat=(ops.SAT_OP + j, ops.SAT_OP + k),
            # n_r = b_r + sum of coef * X[:, col] over the nonzero coefficients of row r
            terms=[
                [(a, c) for a, c in zip(row, m_cols, strict=False) if a != 0]
                for row in m_A.tolist()
            ],
            b=m_b.tolist(),
            used={m_cols[i] for i in np.flatnonzero(np.any(m_A != 0, axis=0))},
            key=None if key is None else fluid.index(_index(names, key, "component")),
            face_tol=10.0 * sim_eps if face_tol is None else face_tol,
        )
        return cache

    def boundary(solver, X, dX, ops):
        if solver.spec.chop.log_transform:
            raise ValueError(
                "phase_disappearance maps the compositions of the state, which "
                "ChopSpec(log_transform=True) replaces by their logarithms"
            )
        L = layout(solver)
        scaled = getattr(solver, "phase_stop_variables", None)
        if scaled is not None and not L["used"] <= set(scaled):
            raise ValueError(
                f"phase_disappearance reads state columns {sorted(L['used'])}; "
                f"PhaseStopSpec.variables {scaled} must scale all of them for the stop "
                "to land on the boundary"
            )
        nb, (sj, sk) = X.shape[0], L["sat"]
        g0, dg = np.full(nb, np.nan), np.full(nb, np.nan)
        both = (ops[:, sj] > 0) & (ops[:, sk] > 0)
        rows = np.flatnonzero(both)
        if not rows.size:
            return g0, dg
        # one gather of the operator columns (a strided read per column costs as much),
        # then whole-column arithmetic, on all rows when most blocks hold both phases
        full = 2 * rows.size > nb
        sel = slice(None) if full else rows
        F = ops[:, L["ops_cols"]] if full else ops[np.ix_(rows, L["ops_cols"])]
        nF, ft, kk = L["nF"], L["face_tol"], L["key"]
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            xj = [F[:, 2 + c] / F[:, 0] for c in range(nF)]
            xk = [F[:, 2 + nF + c] / F[:, 1] for c in range(nF)]
            held = [(xjc > 0) | (xkc > 0) for xjc, xkc in zip(xj, xk, strict=False)]
            # another fluid phase present with a component of phases j and k holds a
            # share of the fluid amounts that their lever rule leaves out
            third = np.zeros(len(F), dtype=bool)
            for o in range(2 + 2 * nF, F.shape[1], 1 + nF):  # its SAT, then FLUX
                share = [h & (F[:, o + 1 + c] > 0) for c, h in enumerate(held)]
                third |= (F[:, o] > 0) & np.any(share, axis=0)
            # components neither phase holds in any block drop out of the lever rule
            C = [c for c in range(nF) if held[c].any()]
            if not C or (kk is not None and kk not in C):
                return g0, dg
            xj, xk, held = ([w[c] for c in C] for w in (xj, xk, held))
            z = {c: X[sel, c] for c in L["used"]}
            dz = {c: dX[sel, c] for c in L["used"]}
            n = [_combine(L["terms"][c], z, L["b"][c]) for c in C]
            dn = [_combine(L["terms"][c], dz, 0.0) for c in C]
            if lever == "rr":
                u = [
                    np.where(h, xjc / np.maximum(xkc, ft), 0.0)
                    for h, xjc, xkc in zip(held, xj, xk, strict=False)
                ]
            elif lever == "ls":
                u = [xjc - xkc for xjc, xkc in zip(xj, xk, strict=False)]
            elif kk is not None:
                kk = C.index(kk)
                u = [float(c == kk) for c in range(len(C))]
            else:  # per block, the component phase j is most enriched in
                ratio = [
                    np.where(h, xjc / xkc, -np.inf)
                    for h, xjc, xkc in zip(held, xj, xk, strict=False)
                ]
                best = np.argmax(ratio, axis=0)
                u = [best == c for c in range(len(C))]
            lj, lk = (xj[kk], xk[kk]) if kk is not None else (_dot(u, xj), _dot(u, xk))
            s = np.sign(lj - lk)
            # the tie-line lever's l_k has no scale of its own: its target is -margin
            if saturation is not None:  # the phase fraction of the target saturation
                rj, rk = F[:, 0], F[:, 1]
                nu_t = saturation * rj / (saturation * rj + (1.0 - saturation) * rk)
                l_star = lk + nu_t * (lj - lk)
            elif lever == "ls":
                l_star = lk - margin * (lj - lk)
            else:
                l_star = lk * (1.0 - margin * s * np.where(lk < 0, -1.0, 1.0))
            G = [
                np.where(h, s * (uc - l_star), 0.0)
                for h, uc in zip(held, u, strict=False)
            ]
            a, d = _dot(G, n), _dot(G, dn)
            valid = np.isfinite(a) & np.isfinite(d) & (F[:, 0] > 0) & (F[:, 1] > 0)
            valid &= ~third
            a[~valid] = np.nan
            # the guards, on the blocks the full update would carry across the target
            hit = np.flatnonzero((a > 0) & (d > a) & (both if full else True))
            if hit.size:
                pick = [v[hit] if np.ndim(v) else v for v in u]
                xj_h, xk_h, held_h = ([v[hit] for v in w] for w in (xj, xk, held))
                n_h, dn_h = ([v[hit] if np.ndim(v) else v for v in w] for w in (n, dn))
                lj_h, lk_h = lj[hit], lk[hit]
                total = sum(
                    np.where(h, v, 0.0) for h, v in zip(held_h, n_h, strict=False)
                )
                ok = total > 0
                if presence is not None:
                    ok &= (_dot(pick, n_h) / total - lk_h) / (lj_h - lk_h) > presence
                # a block on its target to round-off (stopped there before, on the same
                # tie-line) is not stopped again with an alpha of round-off: g0 must
                # exceed 1e-12 of its scale for amounts of the block's total
                ok &= a[hit] > 1e-12 * total * sum(np.abs(g[hit]) for g in G)
                # the boundary (nu_j = 0: phase k alone) and the target on the frozen
                # tie-line keep the components of phase j off the floor; one that phase
                # k lacks puts the boundary on a face of the simplex
                nu_star = (l_star[hit] - lk_h) / (lj_h - lk_h)
                for xjc, xkc in zip(xj_h, xk_h, strict=False):
                    low = np.minimum(xkc, xkc + nu_star * (xjc - xkc))
                    ok &= ~((xjc > ft) & (low <= ft))
                # and the stopped update a positive fluid amount
                change = sum(
                    np.where(h, v, 0.0) for h, v in zip(held_h, dn_h, strict=False)
                )
                ok &= total - a[hit] / d[hit] * change > 0
                a[hit[~ok]] = np.nan
        if full:
            a[~both] = np.nan
            return a, d
        g0[rows], dg[rows] = a, d
        return g0, dg

    return boundary


def _combine(terms, cols, const):
    """``sum(coef * cols[col]) + const`` over the ``(coef, col)`` terms of a fluid
    amount."""
    out = None
    for coef, c in terms:
        term = cols[c] if coef == 1.0 else coef * cols[c]
        out = term if out is None else out + term
    if out is None:
        return const
    return out + const if const else out


def _dot(u, x):
    """Per-block ``sum_c u_c x_c`` of two component lists, added in component order."""
    out = u[0] * x[0]
    for uc, xc in zip(u[1:], x[1:], strict=False):
        out = out + uc * xc
    return out
