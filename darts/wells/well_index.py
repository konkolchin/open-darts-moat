"""
Compute the well indices of wells along arbitrary trajectories.

The connection factor (CF) is the well index (WI) of a perforation, in the open-DARTS
units m³·cP/(day·bar) for lengths in m and permeabilities in mD; the thermal well index
(WID) is geometric, in m. :func:`projection_cf` computes the CF as ECLIPSE, OPM and
ResInsight do: Peaceman's formula (1983), with the constant 0.28, for the path length
along each local cell axis, with the three axes combined as the square root of the sum
of squares. The functions that compute a CF or WID evaluate one completion group per
row: the pieces of the path in one cell under one completion of one branch. A connection
sums the values of its groups.
"""

from dataclasses import dataclass

import numpy as np

DARCY = 0.008526714671916  # as in struct_discretizer.py; ECLIPSE 100 uses 0.008527
_A, _B = [1, 2, 0], [2, 0, 1]  # the other two axes (a, b) of the local axes 1, 2, 3


@dataclass(frozen=True, eq=False)  # generated __eq__ and __hash__ fail on numpy fields
class WIOptions:
    """
    Options for computing the well indices of a trajectory well.

    :param method: Method for the connection factors (CF); only ``'projection'``.
    :param perm_axes: Permeability that the CF uses. ``'model'``: the tensor that the
        discretizer simulates, in the cell's frame. ``'cell'``: PERMX, PERMY and PERMZ
        along the cell axes, as ECLIPSE does on hexahedral grids; on U and M meshes,
        along the axes of the cell's second moments closest to x, y and z.
    :param ntg: Net-to-gross ratio per source cell id of the trace, for the projection
        CF only. ``None`` means 1; open-DARTS does not read NTG.
    :param ntg_in_r0: ``True``: NTG also scales the third cell size in Peaceman's radius
        r0, as OPM does. ``False``: NTG scales Kh only, as ResInsight does.
    :param darcy: Darcy constant, the unit conversion factor of the CF.
    :param fracture_cf: CF of each fracture contact, shared among its connections and
        completion groups by path length, each share times its completion's multiplier.
        A contact is a fracture connection, or a fracture visit of a DFM well with
        ``link_rule='per_segment'``. ``None`` uses the projection CF.
    :raises ValueError: If ``method`` is not ``'projection'``.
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
    Compute the projection connection factors (CF) of completion groups.

    For each local cell axis d, CF_d = darcy·2π·Kh_d/(ln(r0_d/rw) + skin), and the CF of
    a group is sqrt(CF_1² + CF_2² + CF_3²). Kh_d = sqrt(det K_t,d)·L_d, with K_t,d the
    2×2 block of k for the two other axes; NTG multiplies Kh_3. r0_d is Peaceman's
    radius from the diagonal of K_t,d (exact when K_t,d is diagonal), raised to 1.1·rw
    where smaller. Completion multipliers are not applied.

    :param L: Lengths along the cell axes [m], shape (n, 3): per group, the sum of
        :func:`projection_lengths` over its pieces.
    :param k: Permeability tensors in the cell frame [mD], shape (n, 3, 3).
    :param D: Cell sizes along the cell axes [m], shape (n, 3).
    :param rw: Well radius [m], a scalar or one value per row, as ``skin`` and ``ntg``.
    :param skin: Skin factor.
    :param ntg: Net-to-gross ratio.
    :param ntg_in_r0: Whether NTG also scales D_3 in r0, as in OPM, or Kh_3 only.
    :param darcy: Darcy constant, the unit conversion factor of the CF.
    :param labels: Row names for error messages; ``None`` uses the row numbers.
    :return: ``(cf, kh, r0, n_clamped)`` per row: the CF [m³·cP/(day·bar)], the norm of
        (Kh_1, Kh_2, Kh_3) [mD·m], the radii r0_d [m] (NaN on axes without
        permeability), and the number of radii raised to 1.1·rw on axes with length.
    :raises ValueError: If k is not finite, symmetric and positive semidefinite to
        round-off, or ln(r0_d/rw) + skin <= 0 on an axis with permeability and length.
    """
    L, D, k = np.atleast_2d(L), np.atleast_2d(D), np.reshape(k, (-1, 3, 3))
    fin = np.isfinite(k).all(axis=(1, 2))
    kf = np.where(fin[:, None, None], k, 0.0)
    tol = 1e-12 * np.abs(kf).max(axis=(1, 2))  # round-off of the rotated tensor R K Rᵀ
    sym = np.abs(kf - kf.transpose(0, 2, 1)).max(axis=(1, 2)) <= tol
    ok = fin & sym & (np.linalg.eigvalsh(kf)[:, 0] >= -tol)
    what = "k is not finite, symmetric and positive semidefinite"
    _check(ok, labels, what, k=k.reshape(-1, 9))
    n = len(L)
    rw, skin, ntg = (np.broadcast_to(np.asarray(v, float), n) for v in (rw, skin, ntg))
    kd, ones = np.diagonal(k, axis1=1, axis2=2), np.ones((n, 2))
    det = kd[:, _A] * kd[:, _B] - k[:, _A, _B] ** 2  # the (d, d) cofactors of k
    on, Dr = det > 0, D * np.c_[ones, ntg if ntg_in_r0 else np.ones(n)]
    use = on & (L > 0)  # the axes that contribute to the CF
    with np.errstate(divide="ignore", invalid="ignore"):  # axes without permeability
        q = (kd[:, _B] / kd[:, _A]) ** 0.25  # Peaceman's radius from ka and kb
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
    Compute the lengths of straight pieces along the cell axes, for the projection CF.

    The length along axis d is abs(ΔP_d). Where k has off-diagonal entries, the lengths
    are multiplied by s = sqrt(ΔPᵀ adj(k) ΔP / Σ_d adj(k)_dd ΔP_d²), with adj(k) the
    adjugate of k, so that the axis terms Kh_d = sqrt(adj(k)_dd)·L_d of
    :func:`projection_cf` combine to Kh = sqrt(ΔPᵀ adj(k) ΔP) = l·sqrt(det k·tᵀk⁻¹t),
    the value of a piece of length l and direction t in any cell frame. A completion
    group sums the lengths of its pieces, so the Kh of a bent group depends on the cell
    frame, also for isotropic k.

    :param dP: Pieces as vectors from start to end in the cell frame [m], shape (n, 3).
    :param k: Permeability tensors in the cell frame [mD], shape (n, 3, 3).
    :return: Lengths along the cell axes [m], shape (n, 3).
    """
    adj = np.cross(k[:, _A], k[:, _B])  # the cofactor matrix of k, row by row
    full = np.einsum("ni,nij,nj->n", dP, adj, dP)
    axes = np.einsum("ni,ni->n", dP**2, np.diagonal(adj, axis1=1, axis2=2))
    off = np.any(k * (1 - np.eye(3)) != 0, axis=(1, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(off & (axes > 0), np.sqrt(np.maximum(full / axes, 0)), 1.0)
    return np.abs(dP) * s[:, None]


def thermal_wid(L_th, D, r_wb, lam_eff=0.0, resistance=0.0):
    """
    Compute the geometric thermal well indices (WID) of completion groups.

    For each local cell axis d, WID_d = 2π·L_d/(ln(r0_d/r_wb) + 2π·lam_eff·R'), with
    Peaceman's radius r0_d = 0.14·sqrt(D_a² + D_b²) of the other two axes, raised to
    1.1·r_wb where smaller. A group's WID is sqrt(WID_1² + WID_2² + WID_3²).

    :param L_th: Lengths along cell axes of all pieces, open or not [m], shape (n, 3).
    :param D: Cell sizes along the cell axes [m], shape (n, 3).
    :param r_wb: Borehole radius [m], a scalar or one value per row.
    :param lam_eff: (1 - φ)·λ of the cells [kJ/(m·day·K)], used only where R' > 0.
    :param resistance: Series thermal resistance per unit length, R' [m·day·K/kJ].
    :return: WID per row [m].
    """
    L_th, D = np.atleast_2d(L_th), np.atleast_2d(D)
    r_wb = np.asarray(r_wb, float)[..., None]
    r0 = np.maximum(0.14 * np.hypot(D[:, _A], D[:, _B]), 1.1 * r_wb)
    series = _series(lam_eff, resistance)[..., None]
    return np.linalg.norm(2 * np.pi * L_th / (np.log(r0 / r_wb) + series), axis=1)


def radial_cf(L, k_r, r_c, rw, skin=0.0, darcy=DARCY, labels=None):
    """
    Compute the connection factors (CF) of completion groups in radial grids.

    In the ring-0 cells, which hold the well, CF = darcy·2π·k_r·L/(ln(r_c/rw) + skin),
    the exact radial formula. All arguments are scalars or one value per row.

    :param L: Length of each group along the well, in MD [m].
    :param k_r: Radial permeability of the cell [mD], >= 0.
    :param r_c: Radius of the ring-0 cell centre [m], larger than ``rw``.
    :param rw: Well radius [m].
    :param skin: Skin factor.
    :param darcy: Darcy constant, the unit conversion factor of the CF.
    :param labels: Row names for error messages; ``None`` uses the row numbers.
    :return: CF per row [m³·cP/(day·bar)].
    :raises ValueError: If ``k_r`` < 0, ``rw`` >= ``r_c``, or ln(r_c/rw) + skin <= 0.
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
    """
    Compute the thermal well indices (WID) of completion groups in radial grids.

    :param L: Length of each group along the well, in MD [m].
    :param r_c: Radius of the ring-0 cell centre [m], larger than ``r_wb``.
    :param r_wb: Borehole radius [m].
    :param lam_eff: (1 - φ)·λ of the cells [kJ/(m·day·K)], used only where R' > 0.
    :param resistance: Series thermal resistance per unit length, R' [m·day·K/kJ].
    :param labels: Row names for error messages; ``None`` uses the row numbers.
    :return: WID per row [m], 2π·L/(ln(r_c/r_wb) + 2π·lam_eff·R').
    :raises ValueError: If ``r_wb`` >= ``r_c``.
    """
    L, r_c, r_wb = np.broadcast_arrays(*map(np.asarray, (L, r_c, r_wb)))
    what = "the borehole radius must lie inside the ring-0 centre r_c"
    _check(r_wb < r_c, labels, what, r_wb=r_wb, r_c=r_c)
    return 2 * np.pi * L / (np.log(r_c / r_wb) + _series(lam_eff, resistance))


def radial_resistance(radii, conductivities) -> float:
    """
    Compute the thermal resistance per unit length of concentric layers in series.

    :param radii: Radii of the layer boundaries [m], 0 < r_0 < r_1 < ... < r_n.
    :param conductivities: Thermal conductivity λ_i of the layer between r_i and r_(i+1)
        [kJ/(m·day·K)], one value per layer.
    :return: R' = Σ_i ln(r_(i+1)/r_i)/(2π·λ_i) [m·day·K/kJ], to pass as
        ``thermal_resistance`` of a well or a ``Completion``.
    :raises ValueError: If the radii do not increase from r_0 > 0, or there is not
        exactly one more radius than conductivities.
    """
    r, lam = np.asarray(radii, float), np.asarray(conductivities, float)
    if r.size != lam.size + 1 or not (r[0] > 0 and np.all(np.diff(r) > 0)):
        raise ValueError("radii must increase from r_0 > 0, one more than the layers")
    return float(np.sum(np.log(r[1:] / r[:-1]) / (2 * np.pi * lam)))


def _series(lam_eff, resistance):
    """Return the series term 2π·λ_eff·R', zero where R' = 0 (λ_eff is not needed)."""
    res = np.asarray(resistance, float)
    return 2 * np.pi * np.where(res > 0, np.asarray(lam_eff, float) * res, 0.0)


def _check(ok, labels, what, **values):
    """
    Raise ValueError for the first row where ``ok`` is not all True, naming the row
    (``labels[row]``, else its index), ``what`` is wrong and the given values there.
    """
    ok = np.asarray(ok)
    bad = np.flatnonzero(~(ok.all(axis=1) if ok.ndim == 2 else np.atleast_1d(ok)))
    if bad.size:
        i = int(bad[0])
        at = ", ".join(f"{k} {v[i] if np.ndim(v) else v}" for k, v in values.items())
        row = f"row {i}" if labels is None else labels[i]
        raise ValueError(f"{row}: {what} ({at})")
