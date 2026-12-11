r"""Compiled rate of order 1 for the adaptive quadratures of :mod:`lighthit.single`.

Why
---
:func:`lighthit.single.single_spectrum` and :func:`lighthit.single.single_bins`
evaluate the rate of order 1 at thousands of single paths chosen by
:mod:`scipy.integrate`. A NumPy call per path is dominated by its overhead;
compiled scalar kernels remove it: one call of the integrand with 17
frequencies takes about 1 microsecond (``PYTHONPATH=src python
scripts/time_green_kernels.py``). The quadratures, their tolerances and the
48-point spheroid rule are unchanged; only the integrand is compiled.

The formulas are those of :func:`lighthit.single.path_rate_numpy` (steps 1-2 of
:mod:`lighthit.single`); ``tests/test_single_fast.py`` checks the kernels
against it. Importing this module needs Numba (the ``accelerate`` extra);
:mod:`lighthit.single` selects it lazily and falls back to NumPy without it.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True, fastmath=False, inline="always")
def _hg_phase_scalar(cosine, g):
    r"""HG phase function :math:`p(\cos\theta)` per steradian, ``cosine`` clipped to [-1, 1]."""
    if cosine < -1.0:
        cosine = -1.0
    elif cosine > 1.0:
        cosine = 1.0
    return ((1.0 - g * g)
            / (4.0 * np.pi * (1.0 + g * g - 2.0 * g * cosine) ** 1.5))


@njit(cache=True, fastmath=False, inline="always")
def single_scattering_path_rate(path_m: float, radius_m: float, cosine: float,
                                speed_m_per_ns: float, scattering_per_m: float,
                                extinction_per_m: float, g: float, nodes: np.ndarray,
                                weights: np.ndarray) -> float:
    r"""Rate of order 1 :math:`d\Phi_1/dt` (m\ :sup:`-2` ns\ :sup:`-1`) at one total path :math:`S`.

    Directed photon (``cosine`` finite):
    :math:`\mu_s v\, p(\cos\theta_s)\, e^{-\mu_t S}/(b\,(S - rc))`;
    isotropic flash (``cosine`` NaN):
    :math:`2\mu_s v\, e^{-\mu_t S}\, Y\langle p\rangle/(rS)`; see
    :func:`lighthit.single.path_rate_numpy`. Zero for :math:`S \le r`: the
    isotropic rate is infinite at the front, but one point has zero measure
    in the integrals.

    Parameters
    ----------
    path_m : float
        :math:`S`, m.
    radius_m : float
        :math:`r`, m.
    cosine : float
        :math:`\hat r\cdot\hat s_0`, or NaN.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    scattering_per_m, extinction_per_m : float
        :math:`\mu_s`, :math:`\mu_t`, 1/m.
    g : float
        HG anisotropy.
    nodes, weights : arrays
        :func:`lighthit.single.spheroid_rule`.

    Returns
    -------
    float

    Example
    -------
    The kernel equals the NumPy formula:

    >>> from lighthit.medium import synthetic_medium
    >>> from lighthit.single import path_rate_numpy, spheroid_rule
    >>> medium = synthetic_medium()
    >>> nodes, weights = spheroid_rule()
    >>> geometry = dict(radius_m=20.0, cosine=float("nan"), speed_m_per_ns=medium.speed_m_per_ns,
    ...                 scattering_per_m=medium.scattering_per_m,
    ...                 extinction_per_m=medium.extinction_per_m, g=medium.g,
    ...                 nodes=nodes, weights=weights)
    >>> rate = single_scattering_path_rate(25.0, **geometry)
    >>> bool(rate == path_rate_numpy(25.0, **geometry)), f"{rate:.4e}"
    (True, '1.3894e-08')
    """
    if path_m <= radius_m:
        return 0.0

    attenuation = np.exp(-extinction_per_m * path_m)
    if not np.isnan(cosine):
        # directed photon: scattering at a s0, then the flight b
        a = ((path_m - radius_m) * (path_m + radius_m)
             / (2.0 * (path_m - radius_m * cosine)))
        b = path_m - a
        scattering_cosine = (radius_m * cosine - a) / b
        return (scattering_per_m * speed_m_per_ns
                * _hg_phase_scalar(scattering_cosine, g) * attenuation
                / (b * (path_m - radius_m * cosine)))

    # isotropic flash: mean of p over the spheroid, cos(theta_s) = 1 - 2 delta cosh^2 y
    Y = 0.5 * np.log1p(2.0 * radius_m / (path_m - radius_m))
    if g == 0.0:
        average = 1.0 / (4.0 * np.pi)
    else:
        delta = ((path_m - radius_m) * (path_m + radius_m)
                 / (path_m * path_m))
        average = 0.0
        for i in range(len(nodes)):
            value = np.cosh(Y * nodes[i])
            angle = 1.0 - 2.0 * delta * value * value
            average += _hg_phase_scalar(angle, g) * weights[i]
    return (2.0 * speed_m_per_ns * scattering_per_m * attenuation
            * Y * average / (radius_m * path_m))


# Hot loop of single_spectrum: 0.7 (directed) to 1.2 (isotropic) microseconds per call
# with 17 frequencies (PYTHONPATH=src python scripts/time_green_kernels.py, on a
# loaded 14-core Mac, 2026-12-12).
@njit(cache=True, fastmath=False)
def single_spectrum_integrand(path_m: float, radius_m: float, cosine: float,
                              speed_m_per_ns: float, scattering_per_m: float,
                              extinction_per_m: float, g: float, nodes: np.ndarray,
                              weights: np.ndarray, omega_per_ns: np.ndarray) -> np.ndarray:
    r"""Integrand of :func:`lighthit.single.single_spectrum` at one path, for all frequencies.

    .. math::
        \frac{1}{v}\,\frac{d\Phi_1}{dt}\Big|_S\; e^{i\omega S/v} .

    Parameters
    ----------
    path_m : float
        :math:`S`, m.
    radius_m, cosine, speed_m_per_ns, scattering_per_m, extinction_per_m, g, nodes, weights
        As in :func:`single_scattering_path_rate`.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.

    Returns
    -------
    (W,) complex array
        m\ :sup:`-3`.

    Example
    -------
    At :math:`\omega = 0` it is the rate divided by :math:`v`:

    >>> from lighthit.medium import synthetic_medium
    >>> from lighthit.single import spheroid_rule
    >>> medium = synthetic_medium()
    >>> nodes, weights = spheroid_rule()
    >>> geometry = dict(radius_m=20.0, cosine=float("nan"), speed_m_per_ns=medium.speed_m_per_ns,
    ...                 scattering_per_m=medium.scattering_per_m,
    ...                 extinction_per_m=medium.extinction_per_m, g=medium.g,
    ...                 nodes=nodes, weights=weights)
    >>> value = single_spectrum_integrand(25.0, omega_per_ns=np.array([0.0]), **geometry)[0]
    >>> f"{value.real * medium.speed_m_per_ns:.4e}"
    '1.3894e-08'
    """
    out = np.empty(len(omega_per_ns), dtype=np.complex128)
    if path_m <= radius_m:
        out[:] = 0.0
        return out
    value = single_scattering_path_rate(
        path_m, radius_m, cosine, speed_m_per_ns, scattering_per_m,
        extinction_per_m, g, nodes, weights) / speed_m_per_ns
    time_ns = path_m / speed_m_per_ns
    for i in range(len(omega_per_ns)):
        phase = omega_per_ns[i] * time_ns
        out[i] = value * (np.cos(phase) + 1j * np.sin(phase))
    return out


__all__ = ["single_scattering_path_rate", "single_spectrum_integrand"]
