"""
Well indices of wells along arbitrary trajectories: connection factors (CF, the WI of a
perforation in open-DARTS units m³·cP/(day·bar) for lengths in m and permeabilities in
mD) and geometric thermal well indices (WID [m]).

The projection CF applies Peaceman (1983) along each local axis of a cell to the length
of the pieces along that axis and combines the axes in quadrature (the convention of
ECLIPSE, OPM and ResInsight, with the constant 0.28). Every function evaluates one
completion group per row (the pieces of one completion of one branch in one cell); a
connection sums the values of its groups.
"""

from dataclasses import dataclass

import numpy as np

DARCY = 0.008526714671916  # open-DARTS (struct_discretizer.py); ECLIPSE 100: 0.008527
_A, _B = [1, 2, 0], [2, 0, 1]  # the transverse axes (a, b) of the local axes 1, 2, 3


@dataclass(frozen=True, eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class WIOptions:
    """
    Well-index options of a trajectory well.

    :param method: 'projection'.
    :param perm_axes: 'model': the tensor the discretizer simulates, in the cell frame;
        'cell': PERMX, PERMY, PERMZ along the cell axes (ECLIPSE parity on hexahedral
        grids; on U and M meshes along the moment axes closest to x, y, z).
    :param ntg: Net-to-gross per source cell of the projection CFs (radial CFs take
        none); None: 1 (open-DARTS reads no NTG).
    :param ntg_in_r0: True: NTG scales the third cell size in r0 and Kh along the third
        axis (OPM); False: Kh only (ResInsight).
    :param darcy: Darcy constant of the CF units.
    :param fracture_cf: None: the projection CF of fracture pieces; a value: the CF of
        a fracture contact (a record, or a fracture visit of a DFM 'per_segment' well,
        whose records are per CV), shared by length among its records and completion
        groups, each share times its group's multiplier.
    """

    method: str = "projection"
    perm_axes: str = "model"
    ntg: np.ndarray | None = None
    ntg_in_r0: bool = True
    darcy: float = DARCY
    fracture_cf: float | None = None

    def __post_init__(self):
        if self.method != "projection":
            raise ValueError(f"WIOptions: method {self.method!r} is not 'projection'")


def projection_cf(
    L, k, D, rw, skin=0.0, ntg=1.0, ntg_in_r0=True, darcy=DARCY, labels=None
):
    """
    Projection CF of completion groups: CF_d = darcy·2π·Kh_d/(ln(r0_d/rw) + skin) per
    local axis d, combined in quadrature. Kh_d = sqrt(det K_t,d)·L_d for the transverse
    block K_t,d of k (the axes other than d; NTG multiplies Kh_3); r0_d is Peaceman's
    radius on the diagonal of K_t,d, exact when K_t,d is diagonal, raised to 1.1 rw
    where it is smaller. An axis whose K_t,d is singular (zero permeability) has CF_d =
    0. Multipliers are not applied.

    :param L: (n, 3) lengths of the group's pieces along the cell axes [m]
        (projection_lengths).
    :param k: (n, 3, 3) permeability tensors in the cell frame [mD].
    :param D: (n, 3) cell sizes along the axes [m].
    :param rw: Well radius [m], a scalar or (n,), as skin and ntg.
    :param ntg_in_r0: Also scale D_3 in r0 by NTG (OPM); False: ResInsight.
    :param darcy: Darcy constant.
    :param labels: Names of the rows (e.g. well and cell) for the error message.
    :return: cf (n,), Kh = |(Kh_1, Kh_2, Kh_3)| (n,) [mD·m], r0 (n, 3) [m] (NaN on
        axes without permeability) and n_clamped (n,), the number of radii raised on
        axes with length.
    :raises ValueError: if a tensor k is not finite, symmetric and positive
        semidefinite (to round-off), or ln(r0_d/rw) + skin <= 0 on an axis with
        permeability and length.
    """
    L, D, k = np.atleast_2d(L), np.atleast_2d(D), np.reshape(k, (-1, 3, 3))
    fin = np.isfinite(k).all(axis=(1, 2))
    kf = np.where(fin[:, None, None], k, 0.0)
    tol = 1e-12 * np.abs(kf).max(axis=(1, 2))  # the round-off of R K Rᵀ
    sym = np.abs(kf - kf.transpose(0, 2, 1)).max(axis=(1, 2)) <= tol
    ok = fin & sym & (np.linalg.eigvalsh(kf)[:, 0] >= -tol)
    what = "k is not finite, symmetric and positive semidefinite"
    _check(ok, labels, what, k=k.reshape(-1, 9))
    n = len(L)
    rw, skin, ntg = (np.broadcast_to(np.asarray(v, float), n) for v in (rw, skin, ntg))
    kd, ones = np.diagonal(k, axis1=1, axis2=2), np.ones((n, 2))
    det = kd[:, _A] * kd[:, _B] - k[:, _A, _B] ** 2  # the (d, d) cofactors of k
    on, Dr = det > 0, D * np.c_[ones, ntg if ntg_in_r0 else np.ones(n)]
    use = on & (L > 0)  # the axes that carry CF
    with np.errstate(divide="ignore", invalid="ignore"):  # axes without permeability
        q = (kd[:, _B] / kd[:, _A]) ** 0.25  # Peaceman's radius for ka, kb:
        r0 = 0.28 * np.hypot(q * Dr[:, _A], Dr[:, _B] / q) / (q + 1 / q)
        clamped = use & (r0 < 1.1 * rw[:, None])
        r0 = np.where(on, np.maximum(r0, 1.1 * rw[:, None]), np.nan)
        den = np.log(r0 / rw[:, None]) + skin[:, None]
    _check(~use | (den > 0), labels, "ln(r0/rw) + skin <= 0", r0=r0, rw=rw, skin=skin)
    kh = np.sqrt(np.where(on, det, 0.0)) * L * np.c_[ones, ntg]
    cf = darcy * 2 * np.pi * kh / np.where(use, den, 1.0)
    return np.linalg.norm(cf, axis=1), np.linalg.norm(kh, axis=1), r0, clamped.sum(1)


def projection_lengths(dP, k):
    """
    Lengths of straight pieces along the cell axes for projection_cf: |ΔP_d|, scaled
    where k has off-diagonal entries by s = sqrt(ΔPᵀ adj(k) ΔP / Σ_d adj(k)_dd ΔP_d²).
    The axis terms Kh_d = sqrt(adj(k)_dd)·L_d then combine to Kh = sqrt(ΔPᵀ adj(k) ΔP)
    = |ΔP|·sqrt(det k tᵀk⁻¹t), the continuum value in any cell frame; without s they
    would omit the off-diagonal cofactors of k. A completion group sums the lengths of
    its pieces p (the sum rule), so its Kh is frame-invariant only where they are
    collinear; for a bent group it depends on the cell frame, also for isotropic k,
    within sqrt(Σ Kh_p²) <= Kh <= Σ Kh_p.

    :param dP: (n, 3) pieces in the cell frame [m].
    :param k: (n, 3, 3) permeability tensors in the cell frame [mD].
    """
    adj = np.cross(k[:, _A], k[:, _B])  # rows: the cofactors of k
    full = np.einsum("ni,nij,nj->n", dP, adj, dP)
    axes = np.einsum("ni,ni->n", dP**2, np.diagonal(adj, axis1=1, axis2=2))
    off = np.any(k * (1 - np.eye(3)) != 0, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(off & (axes > 0), np.sqrt(np.maximum(full / axes, 0)), 1.0)
    return np.abs(dP) * s[:, None]


def thermal_wid(L_th, D, r_wb, lam_eff=0.0, resistance=0.0):
    """
    Geometric thermal well index of groups [m]: per local axis d, WID_d = 2π·L_d/(ln(r0_d
    /r_wb) + 2π·lam_eff·R') with Peaceman's isotropic r0_d = 0.14·sqrt(D_a² + D_b²),
    raised to 1.1 r_wb where smaller, combined in quadrature; no skin and no NTG. A
    record with tranD = 2·WID conducts WID·(1 - φ)λ of its cell in the engine.

    :param L_th: (n, 3) lengths of all the group's pieces along the cell axes [m].
    :param D: (n, 3) cell sizes [m].
    :param r_wb: Borehole radius [m].
    :param lam_eff: (1 - φ)·λ of the cells [kJ/(m·day·K)], used where R' > 0.
    :param resistance: Series completion resistance per unit length R' [m·day·K/kJ].
    """
    L_th, D = np.atleast_2d(L_th), np.atleast_2d(D)
    r_wb = np.asarray(r_wb, float)[..., None]
    r0 = np.maximum(0.14 * np.hypot(D[:, _A], D[:, _B]), 1.1 * r_wb)
    series = _series(lam_eff, resistance)[..., None]
    return np.linalg.norm(2 * np.pi * L_th / (np.log(r0 / r_wb) + series), axis=1)


def radial_cf(L, k_r, r_c, rw, skin=0.0, darcy=DARCY, labels=None):
    """
    CF of groups of length L (MD) in ring-0 cells of radial grids, the exact radial
    formula darcy·2π·k_r·L/(ln(r_c/rw) + skin).

    :param k_r: Radial permeability [mD], >= 0.
    :param r_c: Radius of the ring-0 cell centre [m]; rw must be smaller.
    """
    args = map(np.asarray, (L, k_r, r_c, rw, skin))
    L, k_r, r_c, rw, skin = np.broadcast_arrays(*args)
    _check(k_r >= 0, labels, "k_r must be >= 0", k_r=k_r)
    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.log(r_c / rw) + skin
    what = "rw must lie inside the ring-0 centre r_c, with ln(r_c/rw) + skin > 0"
    _check((rw < r_c) & (den > 0), labels, what, rw=rw, r_c=r_c, skin=skin)
    return darcy * 2 * np.pi * k_r * L / den


def radial_wid(L, r_c, r_wb, lam_eff=0.0, resistance=0.0, labels=None):
    """Thermal well index of groups of length L (MD) in ring-0 cells [m], 2π·L/(ln(r_c
    /r_wb) + 2π·lam_eff·R') for r_wb < r_c, in the units of thermal_wid."""
    L, r_c, r_wb = np.broadcast_arrays(*map(np.asarray, (L, r_c, r_wb)))
    what = "the borehole radius must lie inside the ring-0 centre r_c"
    _check(r_wb < r_c, labels, what, r_wb=r_wb, r_c=r_c)
    return 2 * np.pi * L / (np.log(r_c / r_wb) + _series(lam_eff, resistance))


def radial_resistance(radii, conductivities) -> float:
    """
    Series resistance per unit length of concentric layers (casing, cement, ...).

    :param radii: Layer radii r_0 < r_1 < ... < r_n [m].
    :param conductivities: λ_i of the layer between r_i and r_i+1 [kJ/(m·day·K)].
    :return: R' = Σ ln(r_i+1/r_i)/(2π·λ_i) [m·day·K/kJ].
    """
    r, lam = np.asarray(radii, float), np.asarray(conductivities, float)
    if r.size != lam.size + 1 or not (r[0] > 0 and np.all(np.diff(r) > 0)):
        raise ValueError("radii must increase from r_0 > 0, one more than the layers")
    return float(np.sum(np.log(r[1:] / r[:-1]) / (2 * np.pi * lam)))


def _series(lam_eff, resistance):
    """2π·λ_eff·R', zero where R' = 0 (λ_eff is then not needed)."""
    res = np.asarray(resistance, float)
    return 2 * np.pi * np.where(res > 0, np.asarray(lam_eff, float) * res, 0.0)


def _check(ok, labels, what, **values):
    """Raise ValueError at the first row that is not all True in ok, naming the row
    (labels[row], else its index), what is wrong and the values there."""
    ok = np.asarray(ok)
    bad = np.flatnonzero(~(ok.all(axis=1) if ok.ndim == 2 else np.atleast_1d(ok)))
    if bad.size:
        i = int(bad[0])
        at = ", ".join(f"{k} {v[i] if np.ndim(v) else v}" for k, v in values.items())
        row = f"row {i}" if labels is None else labels[i]
        raise ValueError(f"{row}: {what} ({at})")
