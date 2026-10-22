"""Versioned, pure validity gates (design section 6.2). Scientific tolerances live here, separate
from the deterministic replay tolerances of ``darts.tools.cicd_tools``."""

from __future__ import annotations

import numpy as np
from scipy.special import ndtr

GATES_VERSION = "0.3.0"


def normalized_residuals(
    predicted: np.ndarray, observed: np.ndarray, sigma: np.ndarray
) -> np.ndarray:
    return (
        np.asarray(predicted, dtype=float) - np.asarray(observed, dtype=float)
    ) / np.asarray(sigma, dtype=float)


def chi2(
    predicted_ensemble: np.ndarray, observed: np.ndarray, sigma: np.ndarray
) -> float:
    """Ensemble mean of the reduced chi-square with a diagonal covariance (degrees of freedom = nd)."""
    r = normalized_residuals(np.atleast_2d(predicted_ensemble), observed, sigma)
    return float(np.mean(np.mean(r**2, axis=1)))


def chi2_band(value: float, low: float = 0.5, high: float = 2.0) -> bool:
    return low <= value <= high


def held_out_rmse(
    predicted_ensemble: np.ndarray, observed: np.ndarray, sigma: np.ndarray
) -> float:
    """Normalized RMSE of the ensemble mean on held-out data."""
    mean = np.mean(np.atleast_2d(predicted_ensemble), axis=0)
    return float(np.sqrt(np.mean(normalized_residuals(mean, observed, sigma) ** 2)))


def coverage(
    predicted_ensemble: np.ndarray,
    observed: np.ndarray,
    sigma: np.ndarray,
    level: float = 0.8,
) -> float:
    """Fraction of observations inside the central ``level`` interval of the predictive
    distribution: the ensemble, each member blurred by the Gaussian observation error ``sigma``
    (a datum the members agree on is covered when it lies within the noise)."""
    ens = np.atleast_2d(predicted_ensemble)
    obs = np.asarray(observed, dtype=float)
    cdf = np.mean(ndtr((obs - ens) / np.asarray(sigma, dtype=float)), axis=0)
    return float(np.mean((cdf >= (1 - level) / 2) & (cdf <= (1 + level) / 2)))


def information(predicted_ensemble: np.ndarray, sigma: np.ndarray) -> dict:
    """Joint information of data in a prior-predictive ensemble, from the singular values ``s`` of
    the ensemble anomalies over the noise ``sigma`` (data whitened first when their errors are
    correlated). A direction with ``s**2 > 1`` spreads beyond the noise, and several individually
    weak data can add up to one; with more data than members the sample ``s**2`` are biased
    upwards, so a count near the threshold is not a finding. ``dof_signal``, the sum of
    ``s**2 / (1 + s**2)``, is the number of directions the data constrain in a linear-Gaussian
    update (each direction's variance shrinks by ``1 / (1 + s**2)``), without a threshold: data
    below the noise still move the ensemble a little."""
    ens = np.atleast_2d(np.asarray(predicted_ensemble, dtype=float))
    anomalies = (ens - ens.mean(axis=0)) / np.sqrt(max(ens.shape[0] - 1, 1))
    s2 = (
        np.linalg.svd(anomalies / np.asarray(sigma, dtype=float), compute_uv=False) ** 2
    )
    return {
        "directions_above_noise": int((s2 > 1.0).sum()),
        "largest_s2": float(s2[0]) if s2.size else 0.0,
        "dof_signal": float((s2 / (1.0 + s2)).sum()),
    }


def spread_ratio(posterior: np.ndarray, prior: np.ndarray) -> float:
    """Mean posterior standard deviation over mean prior standard deviation (collapse diagnostic)."""
    return float(
        np.mean(np.std(posterior, axis=0, ddof=1))
        / max(np.mean(np.std(prior, axis=0, ddof=1)), 1e-300)
    )


def gradient_angle(g1: np.ndarray, g2: np.ndarray) -> float:
    g1, g2 = np.asarray(g1, dtype=float), np.asarray(g2, dtype=float)
    c = g1 @ g2 / max(np.linalg.norm(g1) * np.linalg.norm(g2), 1e-300)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def regret(
    objective: float,
    reference: float,
    baseline: float,
    eps_abs: float = 1e-9,
    eps_rel: float = 1e-3,
    maximize: bool = True,
) -> float | None:
    """Normalized regret; ``None`` when the benchmark is uninformative (reference too close to baseline)."""
    sign = 1.0 if maximize else -1.0
    gap = sign * (reference - baseline)
    floor = max(eps_abs, eps_rel * abs(reference))
    if gap < floor:
        return None
    return float(sign * (reference - objective) / gap)


def budget_exceeded(simulations: int, budget: int) -> bool:
    return simulations > budget
