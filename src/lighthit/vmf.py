"""The von Mises-Fisher distribution on the sphere, as LightHit uses it.

A direction spread about a mean direction ``m`` with concentration ``kappa``
has the density per steradian

    f(alpha) = kappa exp(kappa (cos alpha - 1)) / (2 pi (1 - exp(-2 kappa))),

``alpha`` the angle to ``m``. ``kappa = inf`` is a sharp direction. LightHit
uses it for the spread of the particle direction inside a Geant4 step
(:class:`lighthit.g4_source.StepSpread`) and for the directions of shower
nodes (:mod:`lighthit.shower_nodes`). All functions accept arrays and
``kappa = inf``.
"""
from __future__ import annotations

import numpy as np


def mean_resultant(kappa):
    """``r' = <cos alpha> = coth(kappa) - 1/kappa`` (1 for ``kappa = inf``)."""
    k = np.asarray(kappa, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(k), 1.0 / np.tanh(k) - 1.0 / k, 1.0)


def moments(kappa):
    """Mean resultant ``r'`` and the second moment of the direction along each
    transverse axis, ``E[(d.e)^2] = r'/kappa`` (1 and 0 for ``kappa = inf``)."""
    k = np.asarray(kappa, float)
    r = mean_resultant(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        return r, np.where(np.isfinite(k), r / k, 0.0)


def kappa_of_spread(spread, *, rtol=1e-13, max_iterations=100):
    """``kappa`` whose mean resultant is ``1 - spread`` (``inf`` for zero spread).

    Solves ``1/kappa - 2 e^{-2 kappa} / (1 - e^{-2 kappa}) = spread`` by Newton's
    method from the approximation ``r (3 - r^2) / (1 - r^2)``, ``r = 1 - spread``,
    until the relative step is below ``rtol``.
    """
    s = np.asarray(spread, float)
    spread_out = s > 0
    r = 1.0 - s[spread_out]
    k = r * (3.0 - r * r) / (s[spread_out] * (1.0 + r))
    for _ in range(max_iterations):
        e = np.exp(-2.0 * k)
        g = 1.0 / k - 2.0 * e / -np.expm1(-2.0 * k) - s[spread_out]
        dg = -1.0 / (k * k) + 4.0 * e / np.expm1(-2.0 * k) ** 2
        step = g / dg
        k = np.maximum(k - step, 0.5 * k)
        if np.all(np.abs(step) <= rtol * k):
            break
    else:
        raise RuntimeError("kappa_of_spread did not converge")
    out = np.full(s.shape, np.inf)
    out[spread_out] = k
    return out


def legendre(kappa, degree):
    """``A_l(kappa) = I_{l+1/2}(kappa) / I_{1/2}(kappa)``, l = 0..degree: the mean of
    ``P_l(cos alpha)``; shape ``(degree + 1,) + kappa.shape``.

    Both from the recurrence ``A_{l+1} = A_{l-1} - (2l + 1) / kappa A_l``: upward from
    ``A_0 = 1``, ``A_1 = r'`` where ``kappa >= 2 degree + 1`` (no step amplifies an
    error much there); below, downward for the ratios ``A_l / A_{l-1} = kappa / (2l + 1 +
    kappa A_{l+1} / A_l)`` (Miller), started at zero ``2 degree + 10`` levels above
    ``degree``. Against the Bessel ratios: within 1e-14 for degree 20, 1e-12 for 40.
    """
    k = np.asarray(kappa, float)
    out = np.empty((degree + 1,) + k.shape)
    out[0] = 1.0
    if degree == 0:
        return out
    upward = k >= 2 * degree + 1
    ku = k[upward]
    rows = [np.ones_like(ku), mean_resultant(ku)]
    for ell in range(1, degree):
        rows.append(rows[ell - 1] - (2 * ell + 1) / ku * rows[ell])
    out[:, upward] = np.array(rows)
    kd = k[~upward]
    ratio = np.zeros_like(kd)
    ratios = np.empty((degree + 1,) + kd.shape)
    for ell in range(3 * degree + 10, 0, -1):
        ratio = kd / (2 * ell + 1 + kd * ratio)
        if ell <= degree:
            ratios[ell] = ratio
    out[1:, ~upward] = np.cumprod(ratios[1:], axis=0)
    return out


def log_density(kappa, cosine):
    """``log f`` per steradian at ``cos(alpha)``, stable for small and large finite kappa."""
    k = np.asarray(kappa, float)
    return (np.log(k) - np.log(2.0 * np.pi) - k - np.log1p(-np.exp(-2.0 * k))
            + k * np.asarray(cosine, float))
