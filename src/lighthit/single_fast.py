r"""Compiled rate of order 1 for the adaptive quadratures of :mod:`lighthit.single`.

Why
---
:func:`lighthit.single.single_spectrum` and :func:`lighthit.single.single_bins`
evaluate the rate of order 1 at thousands of single paths chosen by
:mod:`scipy.integrate`. A NumPy call per path is dominated by its overhead;
compiled scalar kernels remove it: one call of the integrand with 17
frequencies takes about 1 microsecond (``PYTHONPATH=src python
scripts/time_green_kernels.py``). The quadratures, their tolerances and the
48-point spheroid rule are those of :mod:`lighthit.single`. This module
compiles the integrand.

Notation
--------
==================  ======================  ===================================
symbol              code                    meaning and unit
==================  ======================  ===================================
:math:`S`           ``path_m``              total path, m
:math:`r`           ``radius_m``            source to receiver distance, m
:math:`c`           ``cosine``              initial direction cosine
:math:`v`           ``speed_m_per_ns``      photon speed, m/ns
:math:`\mu_s`       ``scattering_per_m``    scattering coefficient, 1/m
:math:`\mu_t`       ``extinction_per_m``    extinction coefficient, 1/m
:math:`g`           ``g``                   mean scattering cosine
:math:`a,\ b`       ``a_m``, ``b_m``        path before and after scattering, m
:math:`Y,\ \delta`  ``Y``, ``delta``        spheroid parameters, dimensionless
:math:`x_i,\ w_i`   ``nodes``, ``weights``  spheroid rule on :math:`[0,1]`
:math:`\omega`      ``omega_per_ns``        angular frequency, rad/ns
==================  ======================  ===================================

Method
------
1. Directed photon. The first leg ends at :math:`a\hat s_0`, and
   :math:`b = |\mathbf r-a\hat s_0| = S-a`. Squaring gives
   :math:`r^2-2arc+a^2=(S-a)^2`, hence

   .. math::
       a = \frac{(S-r)(S+r)}{2(S-rc)},\qquad
       b = S-a,\qquad \cos\theta_s = \frac{rc-a}{b}.

   The Jacobian :math:`dS/da=1+(a-rc)/b=(S-rc)/b` combines with
   the geometric factor :math:`1/b^2` to give :math:`1/[b(S-rc)]`.
2. Isotropic flash. Scattering points at fixed :math:`S` lie on a
   spheroid with foci at source and receiver. In its coordinate :math:`y`
   the phase-function mean from :func:`lighthit.single.spheroid_rule` is

   .. math::
       Y = \tfrac12\ln\!\left(1+\frac{2r}{S-r}\right) = \operatorname{artanh}(r/S),
       \qquad \delta = \frac{(S-r)(S+r)}{S^2}, \qquad
       \langle p\rangle = \sum_i w_i\,p\big(1-2\delta\cosh^2(Y x_i)\big).

3. Spectrum. Convert the rate per unit time to the rate per unit path
   with :math:`dt/dS=1/v` and multiply by :math:`e^{i\omega S/v}`.

The formulas are those of :func:`lighthit.single.path_rate_numpy` (steps 1-2 of
:mod:`lighthit.single`); ``tests/test_single_fast.py`` checks the kernels
against it. Importing this module needs Numba (the ``accelerate`` extra);
:mod:`lighthit.single` selects it lazily and falls back to NumPy without it.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from ._phase_function_numba import PhaseTable, phase_density

@njit(cache=True, fastmath=False, inline="always")
def _hg_phase_scalar(cosine: float, g: float) -> float:
    r"""Henyey–Greenstein phase function :math:`p(\cos\theta)` per steradian.

    .. math::
        p(\mu) = \frac{1-g^2}{4\pi(1+g^2-2g\mu)^{3/2}}, \qquad \mu = \cos\theta.

    Roundoff in either geometry can place the scattering cosine just
    outside :math:`[-1,1]`, so clip it to that interval.
    """
    if cosine < -1.0:
        cosine = -1.0
    elif cosine > 1.0:
        cosine = 1.0
    return ((1.0 - g * g)
            / (4.0 * np.pi * (1.0 + g * g - 2.0 * g * cosine) ** 1.5))


@njit(cache=True, fastmath=False, inline="always")
def _phase_scalar(cosine: float, g: float, table: PhaseTable | None) -> float:
    r""":math:`p` per steradian: HG with ``g``, or the ``table`` of another function."""
    if table is None:
        return _hg_phase_scalar(cosine, g)
    return phase_density(1.0 - cosine, table)


@njit(cache=True, fastmath=False, inline="always")
def _directed_rate(path_m: float, radius_m: float, cosine: float, speed_m_per_ns: float,
                   scattering_per_m: float, attenuation: float, g: float,
                   table: PhaseTable | None) -> float:
    r"""Rate for a photon initially directed along :math:`\hat s_0` (step 1)."""
    # a + |r - a s0| = S fixes the two legs.
    path_minus_projection_m = path_m - radius_m * cosine
    a_m = (path_m - radius_m) * (path_m + radius_m) / (2.0 * path_minus_projection_m)
    b_m = path_m - a_m
    scattering_cosine = (radius_m * cosine - a_m) / b_m
    return (scattering_per_m * speed_m_per_ns
            * _phase_scalar(scattering_cosine, g, table) * attenuation
            / (b_m * path_minus_projection_m))


@njit(cache=True, fastmath=False, inline="always")
def _spheroid_phase_mean(path_m: float, radius_m: float, Y: float, g: float,
                         nodes: np.ndarray, weights: np.ndarray, table: PhaseTable | None) -> float:
    r"""Mean of :math:`p(1-2\delta\cosh^2 y)` on :math:`[0,Y]` (step 2)."""
    if table is None and g == 0.0:
        return 1.0 / (4.0 * np.pi)

    delta = (path_m - radius_m) * (path_m + radius_m) / (path_m * path_m)
    average = 0.0
    for i in range(len(nodes)):
        cosh_y = np.cosh(Y * nodes[i])
        scattering_cosine = 1.0 - 2.0 * delta * cosh_y * cosh_y
        average += _phase_scalar(scattering_cosine, g, table) * weights[i]
    return average


@njit(cache=True, fastmath=False, inline="always")
def _isotropic_flash_rate(path_m: float, radius_m: float, speed_m_per_ns: float,
                           scattering_per_m: float, attenuation: float, g: float,
                           nodes: np.ndarray, weights: np.ndarray, table: PhaseTable | None) -> float:
    r"""Rate :math:`2v\mu_s e^{-\mu_t S}Y\langle p\rangle/(rS)` of a flash (step 2)."""
    Y = 0.5 * np.log1p(2.0 * radius_m / (path_m - radius_m))
    average = _spheroid_phase_mean(path_m=path_m, radius_m=radius_m, Y=Y, g=g, nodes=nodes, weights=weights,
                                   table=table)
    return (2.0 * speed_m_per_ns * scattering_per_m * attenuation
            * Y * average / (radius_m * path_m))


@njit(cache=True, fastmath=False, inline="always")
def single_scattering_path_rate(path_m: float, radius_m: float, cosine: float,
                                speed_m_per_ns: float, scattering_per_m: float,
                                extinction_per_m: float, g: float, nodes: np.ndarray,
                                weights: np.ndarray, table: PhaseTable | None = None) -> float:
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
        Source to receiver distance :math:`r>0`, m.
    cosine : float
        :math:`c=\hat r\cdot\hat s_0` for a directed photon, or NaN for a flash.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    scattering_per_m, extinction_per_m : float
        :math:`\mu_s`, :math:`\mu_t`, 1/m.
    g : float
        HG anisotropy; with a ``table`` it is not read.
    nodes, weights : arrays
        :func:`lighthit.single.spheroid_rule`.
    table : PhaseTable, optional
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.table`).

    Returns
    -------
    float
        Fluence rate, m\ :sup:`-2` ns\ :sup:`-1`.

    Notes
    -----
    For isotropic scattering (:math:`g=0`) the mean is exactly
    :math:`1/(4\pi)` without quadrature. For fixed :math:`r>0` the
    isotropic-flash rate grows in proportion to the logarithmically
    divergent :math:`Y` as :math:`S\downarrow r`. A directed photon with
    :math:`c<1` has :math:`a\to 0` and :math:`b\to r` in that limit. The
    on-axis case :math:`c=1` has :math:`b=(S-r)/2` and a singular front.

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
    >>> bool(abs(rate / path_rate_numpy(25.0, **geometry) - 1) < 1e-13), f"{rate:.4e}"
    (True, '1.3894e-08')

    With isotropic scattering and the same geometry,
    :math:`Y=\tfrac12\ln((25+20)/(25-20))=\ln 3`.
    Divide the rate by :math:`\mu_s v e^{-\mu_t S}/(2\pi rS)` to recover it.

    >>> geometry["g"] = 0.0
    >>> rate = single_scattering_path_rate(path_m=25.0, **geometry)
    >>> scale = medium.scattering_per_m * medium.speed_m_per_ns * np.exp(-medium.extinction_per_m * 25.0)
    >>> round(float(rate / (scale / (2 * np.pi * 20 * 25))), 4)
    1.0986
    >>> single_scattering_path_rate(path_m=20.0, **geometry)
    0.0
    """
    if path_m <= radius_m:
        return 0.0

    attenuation = np.exp(-extinction_per_m * path_m)
    is_isotropic_flash = np.isnan(cosine)
    # 1. Directed photon.
    if not is_isotropic_flash:
        return _directed_rate(path_m=path_m, radius_m=radius_m, cosine=cosine, speed_m_per_ns=speed_m_per_ns,
                              scattering_per_m=scattering_per_m, attenuation=attenuation, g=g,
                              table=table)

    # 2. Isotropic flash.
    return _isotropic_flash_rate(path_m=path_m, radius_m=radius_m, speed_m_per_ns=speed_m_per_ns,
                                  scattering_per_m=scattering_per_m, attenuation=attenuation, g=g,
                                  nodes=nodes, weights=weights, table=table)


# Hot loop of single_spectrum: 0.7 (directed) to 1.2 (isotropic) microseconds per call
# with 17 frequencies (PYTHONPATH=src python scripts/time_green_kernels.py, on a
# loaded 14-core Mac, 2026-12-12).
@njit(cache=True, fastmath=False)
def single_spectrum_integrand(path_m: float, radius_m: float, cosine: float,
                              speed_m_per_ns: float, scattering_per_m: float,
                              extinction_per_m: float, g: float, nodes: np.ndarray,
                              weights: np.ndarray, omega_per_ns: np.ndarray,
                              table: PhaseTable | None = None) -> np.ndarray:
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
    table : PhaseTable, optional
        As in :func:`single_scattering_path_rate`.

    Returns
    -------
    (W,) complex array
        m\ :sup:`-3`. All frequencies give zero at and before the front.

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

    At :math:`\omega = \pi v/(2S)`, the phase factor is :math:`i`.

    >>> quarter_turn_per_ns = np.pi * medium.speed_m_per_ns / (2 * 25.0)
    >>> spectrum = single_spectrum_integrand(path_m=25.0, omega_per_ns=np.array([quarter_turn_per_ns]), **geometry)
    >>> complex(np.round(spectrum[0] / value.real, 12))
    1j
    """
    out = np.empty(len(omega_per_ns), dtype=np.complex128)
    # Every frequency has zero weight at and before the front.
    if path_m <= radius_m:
        out[:] = 0.0
        return out
    # 3. Rate per unit path and the Fourier phase at t = S/v.
    rate_per_m = single_scattering_path_rate(
        path_m=path_m, radius_m=radius_m, cosine=cosine, speed_m_per_ns=speed_m_per_ns,
        scattering_per_m=scattering_per_m, extinction_per_m=extinction_per_m, g=g, nodes=nodes,
        weights=weights, table=table) / speed_m_per_ns
    time_ns = path_m / speed_m_per_ns
    for i in range(len(omega_per_ns)):
        phase = omega_per_ns[i] * time_ns
        out[i] = rate_per_m * (np.cos(phase) + 1j * np.sin(phase))
    return out


__all__ = ["single_scattering_path_rate", "single_spectrum_integrand"]
