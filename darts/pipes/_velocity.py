import math

import numpy as np
from numba import njit


@njit(cache=True, error_model="numpy")
def _average_phase_properties(
    saturation: np.ndarray,
    density: np.ndarray,
    viscosity: np.ndarray,
    composition: np.ndarray,
    liquid: bool,
) -> tuple:
    """
    Average one phase's segment properties at the internal pipe interfaces.

    For N segments, return N - 1 interface values. When both neighboring
    segments contain the phase, density and viscosity use arithmetic means;
    composition is weighted by density times saturation. When only one side
    contains the phase, copy that side's properties.

    Liquid presence is determined by positive density times saturation; if
    neither side has liquid, return zeros. Gas presence is determined by
    nonzero saturation; if neither side has gas, copy the right side.

    :param saturation: Segment phase saturations, shape (N,).
    :param density: Segment phase densities [kg/m3], shape (N,).
    :param viscosity: Segment phase viscosities [Pa.s], shape (N,).
    :param composition: Segment component mass fractions, shape (N, nc_fl).
    :param liquid: Whether to use the liquid presence and zero-weight rules.
    :return: Interface density, viscosity, and component mass-fraction arrays,
        with shapes (N - 1,), (N - 1,), and (N - 1, nc_fl), respectively.
    """
    n = len(saturation) - 1
    rho = np.zeros(n)
    mu = np.zeros(n)
    x = np.zeros((n, composition.shape[1]))
    for i in range(n):
        left_weight = density[i] * saturation[i]
        right_weight = density[i + 1] * saturation[i + 1]
        total_weight = left_weight + right_weight
        if liquid:
            from_right = left_weight == 0 and right_weight > 0
            from_left = right_weight == 0 and left_weight > 0
            average = total_weight > 0
        else:
            from_right = saturation[i] == 0
            from_left = saturation[i + 1] == 0
            average = True
        if from_right:
            rho[i], mu[i] = density[i + 1], viscosity[i + 1]
            x[i] = composition[i + 1]
        elif from_left:
            rho[i], mu[i] = density[i], viscosity[i]
            x[i] = composition[i]
        elif average:
            rho[i] = (density[i] + density[i + 1]) / 2
            mu[i] = (viscosity[i] + viscosity[i + 1]) / 2
            for j in range(composition.shape[1]):
                x[i, j] = (
                    composition[i, j] * density[i] * saturation[i]
                    + composition[i + 1, j] * density[i + 1] * saturation[i + 1]
                ) / total_weight
    return rho, mu, x


@njit(cache=True, error_model="numpy")
def _colebrook_fanning(reynolds: np.ndarray, relative_roughness: float) -> np.ndarray:
    """
    Solve the Fanning Colebrook equation in inverse square-root coordinates.

    With u = 1 / sqrt(f_F), solve
    u + 4 * log10(relative_roughness / 3.7065 + 1.2613 * u / Re) = 0.
    Here f_F is the Fanning factor, equal to one quarter of the Darcy factor.

    Newton iterations start from f_F = 0.005. A nonpositive proposed u is
    replaced by half the current u to keep the logarithm argument positive.
    Stop when the relative change in u is at most 1e-13, or after 30 iterations.
    Return the final estimate without a convergence flag; the caller determines
    which estimates to accept and which interfaces require a scalar fallback.

    :param reynolds: One-dimensional turbulent Reynolds numbers, Re > 2400.
    :param relative_roughness: Wall roughness divided by internal pipe diameter;
        must satisfy 0 <= relative_roughness < 3.7065 for this solver.
    :return: Dimensionless Fanning friction factors, one per Reynolds number.
    """
    result = np.empty_like(reynolds)
    for i in range(len(reynolds)):
        inverse_root = 1.0 / math.sqrt(0.005)
        coefficient = 1.2613 / reynolds[i]
        for _ in range(30):
            argument = relative_roughness / 3.7065 + coefficient * inverse_root
            residual = inverse_root + 4.0 * math.log10(argument)
            derivative = 1.0 + 4.0 * coefficient / (math.log(10.0) * argument)
            step = residual / derivative
            candidate = inverse_root - step
            if candidate <= 0:
                candidate = inverse_root / 2
            if abs(candidate - inverse_root) <= 1e-13 * inverse_root:
                inverse_root = candidate
                break
            inverse_root = candidate
        result[i] = 1.0 / inverse_root**2
    return result


@njit(cache=True, error_model="numpy")
def _phase_velocity_kernel(
    segment_saturations: tuple,
    face_properties: tuple,
    coefficients: tuple,
    derivatives: tuple,
    differentiate: bool,
) -> tuple:
    """
    Evaluate gas and combined-liquid velocities and optional local OBL derivatives.

    Positive velocity at interface i points from segment i to segment i + 1.
    A phase cannot flow from a segment where its saturation is zero: both its
    velocity and derivative row are set to zero for such an upstream segment.
    The profile parameter C00 and drift velocity vD0 are held fixed when
    differentiating; their derivatives are not included.

    :param segment_saturations: Tuple (sG, sL) of segment saturation arrays,
        each with N entries; sL combines the mobile liquid phases.
    :param face_properties: Tuple (sG_face, sL_face, rhoG_face, rhoL_face), each
        with N - 1 entries; densities are in kg/m3.
    :param coefficients: Tuple (C00, rhoM_vM, rhoM_adjusted_face, vD0) of
        interface arrays: dimensionless profile parameter, mixture mass flux
        [kg/m2/s], adjusted mixture density [kg/m3], and drift velocity [m/s].
    :param derivatives: Tuple of derivatives for sG_face, sL_face, rhoG_face,
        rhoL_face, rhoM_vM, and rhoM_adjusted_face, in that order. Each array
        has shape (N - 1, 2 * n_vars), with left-segment variables followed by
        right-segment variables. When differentiation is disabled, pass arrays
        with shape (N - 1, 0).
    :param differentiate: Whether to compute the local OBL velocity derivatives.
    :return: Tuple (vG, vL, vG_der, vL_der). Velocities are interface arrays in
        m/s; derivatives are per primary variable and have shape
        (N - 1, 2 * n_vars), or (N - 1, 0) when differentiation is disabled.
    """
    sG, sL = segment_saturations
    sG_face, sL_face, rhoG_face, rhoL_face = face_properties
    C00, rhoM_vM, rhoM_adjusted_face, vD0 = coefficients
    (
        sG_face_der,
        sL_face_der,
        rhoG_face_der,
        rhoL_face_der,
        rhoM_vM_der,
        rhoM_adjusted_face_der,
    ) = derivatives
    num_interfaces = len(sG_face)
    vG_der = np.empty((num_interfaces, 0))
    vL_der = np.empty((num_interfaces, 0))
    if differentiate:
        vG_der = np.zeros((num_interfaces, derivatives[0].shape[1]))
        vL_der = np.zeros((num_interfaces, derivatives[0].shape[1]))

    vG = np.zeros(num_interfaces)
    for i in range(num_interfaces):
        if sG_face[i] != 0:
            vG[i] = (
                C00[i] * rhoM_vM[i] / rhoM_adjusted_face[i]
                + rhoL_face[i] * vD0[i] / rhoM_adjusted_face[i]
            )

            if differentiate:
                for j in range(vG_der.shape[1]):
                    vG_der[i, j] = C00[i] * (
                        rhoM_vM_der[i, j] * rhoM_adjusted_face[i]
                        - rhoM_adjusted_face_der[i, j] * rhoM_vM[i]
                    ) / (rhoM_adjusted_face[i] ** 2) + vD0[i] * (
                        rhoL_face_der[i, j] * rhoM_adjusted_face[i]
                        - rhoM_adjusted_face_der[i, j] * rhoL_face[i]
                    ) / (rhoM_adjusted_face[i] ** 2)

    vL = np.zeros(num_interfaces)
    for i in range(num_interfaces):
        if sL_face[i] > 0:
            vL[i] = (1 - C00[i] * sG_face[i]) * rhoM_vM[i] / (
                sL_face[i] * rhoM_adjusted_face[i]
            ) - sG_face[i] * rhoG_face[i] * vD0[i] / (
                sL_face[i] * rhoM_adjusted_face[i]
            )

            if differentiate:
                for j in range(vL_der.shape[1]):
                    vL_der[i, j] = (
                        (
                            -C00[i] * sG_face_der[i, j] * rhoM_vM[i]
                            + (1 - C00[i] * sG_face[i]) * rhoM_vM_der[i, j]
                        )
                        * sL_face[i]
                        * rhoM_adjusted_face[i]
                        - (
                            sL_face_der[i, j] * rhoM_adjusted_face[i]
                            + sL_face[i] * rhoM_adjusted_face_der[i, j]
                        )
                        * (1 - C00[i] * sG_face[i])
                        * rhoM_vM[i]
                    ) / ((sL_face[i] * rhoM_adjusted_face[i]) ** 2) - (
                        (
                            vD0[i]
                            * (
                                sG_face_der[i, j] * rhoG_face[i]
                                + sG_face[i] * rhoG_face_der[i, j]
                            )
                        )
                        * (sL_face[i] * rhoM_adjusted_face[i])
                        - (
                            sL_face_der[i, j] * rhoM_adjusted_face[i]
                            + sL_face[i] * rhoM_adjusted_face_der[i, j]
                        )
                        * sG_face[i]
                        * rhoG_face[i]
                        * vD0[i]
                    ) / ((sL_face[i] * rhoM_adjusted_face[i]) ** 2)

    for i in range(num_interfaces):
        if vG[i] > 0 and sG[i] == 0:
            vG[i] = 0
            if differentiate:
                vG_der[i, :] = 0
        elif vG[i] < 0 and sG[i + 1] == 0:
            vG[i] = 0
            if differentiate:
                vG_der[i, :] = 0

        if vL[i] > 0 and sL[i] == 0:
            vL[i] = 0
            if differentiate:
                vL_der[i, :] = 0
        elif vL[i] < 0 and sL[i + 1] == 0:
            vL[i] = 0
            if differentiate:
                vL_der[i, :] = 0
    return vG, vL, vG_der, vL_der


def _dfm_iteration(segments, pressure, blocks, lag, dz, g_cos, exclude_top):
    """
    Evaluate one Newton iteration of the semi-explicit drift-flux momentum equation of a
    pipe: interface saturations and densities, mixture densities, the mixture mass flux
    and the phase velocities, with their derivatives when blocks is given. The lagged
    terms are constants under differentiation. Pipe.evaluate calls it, and a native
    implementation must reproduce it operation by operation.

    Interface i joins segments i and i + 1; a positive velocity points from i to i + 1.

    :param segments: Tuple (sG, sL, rhoG, rhoL) of segment arrays with N entries; sL and
        rhoL combine the mobile liquid phases; densities in kg/m3.
    :param pressure: Segment pressures [Pa], N entries.
    :param blocks: Interface derivative blocks (left, right) of sG, sL, rhoG, rhoL and the
        pressure [Pa], in that order, from Pipe._interface_derivative_blocks, each of shape
        (N - 1, 2 * n_vars); None to skip the derivatives.
    :param lag: Tuple (C00, vD0, w0, S_m) of lagged interface arrays: profile parameter,
        drift velocity [m/s], momentum weight [s] and momentum source [kg/m2/s2].
    :param dz: z_p - z_m of every interface [m].
    :param g_cos: Gravitational acceleration times the cosine of the inclination of every
        interface [m/s2].
    :param exclude_top: Whether interface 0 takes the saturations and densities of segment 1.
    :return: Dict of the interface arrays, keyed by the Pipe attribute that holds them;
        velocities in m/s, velocity derivatives in m/day.
    """
    sG, sL, rhoG, rhoL = segments
    C00, vD0, w0, S_m = lag
    differentiate = blocks is not None
    if differentiate:
        sG_lr, sL_lr, rhoG_lr, rhoL_lr, (p_m_der, p_p_der) = blocks
    p_m = pressure[:-1]
    p_p = pressure[1:]

    # Interface saturations are means; a density comes from the other side where the
    # phase is absent
    sG_face = (sG[:-1] + sG[1:]) / 2
    sL_face = (sL[:-1] + sL[1:]) / 2
    if differentiate:
        sG_face_der = (sG_lr[0] + sG_lr[1]) / 2
        sL_face_der = (sL_lr[0] + sL_lr[1]) / 2

    gas_from_right = sG[:-1] == 0
    gas_from_left = ~gas_from_right & (sG[1:] == 0)
    liquid_from_right = sL[:-1] == 0
    liquid_from_left = ~liquid_from_right & (sL[1:] == 0)
    rhoG_face = (rhoG[:-1] + rhoG[1:]) / 2
    rhoL_face = (rhoL[:-1] + rhoL[1:]) / 2
    rhoG_face[gas_from_right] = rhoG[1:][gas_from_right]
    rhoG_face[gas_from_left] = rhoG[:-1][gas_from_left]
    rhoL_face[liquid_from_right] = rhoL[1:][liquid_from_right]
    rhoL_face[liquid_from_left] = rhoL[:-1][liquid_from_left]

    if differentiate:
        rhoG_face_der = (rhoG_lr[0] + rhoG_lr[1]) / 2
        rhoL_face_der = (rhoL_lr[0] + rhoL_lr[1]) / 2
        rhoG_face_der[gas_from_right] = rhoG_lr[1][gas_from_right]
        rhoG_face_der[gas_from_left] = rhoG_lr[0][gas_from_left]
        rhoL_face_der[liquid_from_right] = rhoL_lr[1][liquid_from_right]
        rhoL_face_der[liquid_from_left] = rhoL_lr[0][liquid_from_left]

    if exclude_top:
        sG_face[0] = sG[1]
        sL_face[0] = sL[1]
        rhoG_face[0] = rhoG[1]
        rhoL_face[0] = rhoL[1]
        if differentiate:
            sG_face_der[0, :] = sG_lr[1][0, :]
            sL_face_der[0, :] = sL_lr[1][0, :]
            rhoG_face_der[0, :] = rhoG_lr[1][0, :]
            rhoL_face_der[0, :] = rhoL_lr[1][0, :]

    # Mixture density and the adjusted-mixture density of the drift-flux closure
    num = sG_face * rhoG_face + sL_face * rhoL_face
    den = sG_face + sL_face
    rhoM_face = num / den
    rhoM_adjusted_face = C00 * sG_face * rhoG_face + (1 - C00 * sG_face) * rhoL_face
    attrs = dict(iter_phases_props_face=[sG_face, sL_face, rhoG_face, rhoL_face])
    if differentiate:
        rhoM_face_der = (
            (
                sG_face_der * rhoG_face[:, None]
                + sG_face[:, None] * rhoG_face_der
                + sL_face_der * rhoL_face[:, None]
                + sL_face[:, None] * rhoL_face_der
            )
            * den[:, None]
            - (sG_face_der + sL_face_der) * num[:, None]
        ) / den[:, None] ** 2
        rhoM_adjusted_face_der = (
            C00[:, None]
            * (sG_face_der * rhoG_face[:, None] + sG_face[:, None] * rhoG_face_der)
            - C00[:, None] * sG_face_der * rhoL_face[:, None]
            + (1 - C00[:, None] * sG_face[:, None]) * rhoL_face_der
        )

    # Mixture mass flux of the semi-explicit momentum equation
    rhoM_vM = -w0 * (p_p - p_m) / dz + w0 * g_cos * rhoM_face - w0 * S_m
    vM = rhoM_vM / rhoM_face
    if differentiate:
        rhoM_vM_der = (
            -w0[:, None] * (p_p_der - p_m_der) / dz[:, None]
            + w0[:, None] * g_cos[:, None] * rhoM_face_der
        )
        derivatives = (
            sG_face_der,
            sL_face_der,
            rhoG_face_der,
            rhoL_face_der,
            rhoM_vM_der,
            rhoM_adjusted_face_der,
        )
    else:
        derivatives = (np.empty((len(sG_face), 0)),) * 6
    vG, vL, vG_der, vL_der = _phase_velocity_kernel(
        (sG, sL),
        (sG_face, sL_face, rhoG_face, rhoL_face),
        (C00, rhoM_vM, rhoM_adjusted_face, vD0),
        derivatives,
        differentiate,
    )
    attrs.update(rhoM_face=rhoM_face, rhoM_adjusted_face=rhoM_adjusted_face)
    attrs.update(rhoM_vM=rhoM_vM, vM=vM, vG=vG, vL=vL)
    if differentiate:
        vG_der *= 24 * 60 * 60  # m/s to m/day
        vL_der *= 24 * 60 * 60
        attrs.update(iter_phases_props_face_ders=list(derivatives[:4]))
        attrs.update(rhoM_face_der=rhoM_face_der, rhoM_vM_der=rhoM_vM_der)
        attrs.update(rhoM_adjusted_face_der=rhoM_adjusted_face_der)
        attrs.update(vG_der=vG_der, vL_der=vL_der)
    return attrs
