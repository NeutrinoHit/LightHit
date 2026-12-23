r"""The cone of a spread direction (step 7 of :mod:`lighthit.direct_ring`).

Why
---
A Geant4 step carries the spread of the particle direction inside it, a
von Mises-Fisher distribution vMF(:math:`\kappa`) about the chord. The sharp
Cherenkov ring of :mod:`lighthit.direct_ring` then smears across the sphere of
an OM, and the sharp-ring formula fails once the spread :math:`\sigma` is
comparable to the angular radius :math:`\rho` of the sphere. This module holds
the photon density of such a cone, its mean over the cap of an OM sphere, the
chord smeared across the cone (narrow spread), the light of a pair wavelength
by wavelength or in sub-bands of the spectrum (wide spread), and the bounds
of step 8 for a spread step. The derivations are in the docstring of
:mod:`lighthit.direct_ring`; the steps below are its steps.

Notation
--------
===========================  =======================  =========================================
symbol                       code                     meaning
===========================  =======================  =========================================
:math:`\kappa`               ``kappa``                vMF concentration of the step direction
:math:`\sigma`               ``sigma_rad``            spread of the direction, rad,
                                                       :math:`\sigma^2 \approx 1/\kappa`
:math:`\alpha`               ``alpha_rad``            angle between the step and the line to the
                                                       OM centre, rad
:math:`\theta`               ``theta``                Cherenkov angle :math:`\arccos(1/\beta n)`
:math:`\rho`                 ``rho_rad``              angular radius :math:`\arcsin(R/r)` of the OM
:math:`r`, :math:`R`          ``r_m``, ``radius_m``    distance to the OM centre, radius of the OM, m
:math:`P`                     ``prefactor``            :math:`A\,a\,\Omega/(\pi R^2\,\pi^2\rho^2)`, per pair
:math:`w_0, w_2`              ``w0``, ``w2``           light coefficients of the piece, nm
:math:`L_{0k}, L_{2k}`        ``sub_band_light0/2``    light tables of sub-band :math:`k` at :math:`r`
:math:`y`                     ``y``                    :math:`\sigma/\rho`
:math:`x_o`                   ``x_over_sigmas``        columns of the chord table reach
                                                       :math:`|x| = 1 + x_o y`
===========================  =======================  =========================================

Method
------
The steps are those of :mod:`lighthit.direct_ring`.

4. The wavelength interval where the cone meets the cap (narrow spread:
   widened by ``spread_sigmas`` :math:`\sigma`), cut at the edges of the
   sharp chord and at the knots of the tables.
5. Gauss-Legendre over the segments between the cuts.
6. Arrival time :math:`t_e + r/v_g` of every node, added to the time bins.
7. The angular factor of a node: the smeared chord (narrow spread) or the cap
   mean of :func:`spread_cone_density` (wide spread).
8. The bound of the pair; a pair below ``pair_tolerance_pe`` is skipped and
   its bound is summed per OM.

Every pair is one of two cases, chosen by :func:`is_wide_spread`:
:func:`spread_pair_in_sub_bands` (wide spread, the whole band radiates) or
:func:`spread_pair_per_wavelength`. :func:`spread_pair` chooses.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit

from .constants import C_VACUUM_M_PER_NS
from ._ring_light_numba import (GRAZING_MARGIN_RAD, SMALLEST_BOUND_ANGLE_RAD, add_to_bins, cap_solid_angle,
                                distance_table, end_piece_node, grid_position, inner_piece_node, interpolate,
                                light_per_nm, sort_in_place, wavelength_of_phase_index)

if TYPE_CHECKING:
    from ._direct_ring_numba import Numerics, Tables
    from ._ring_light_numba import Clock, Node, Pair, Piece, Sums


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

#: Where the direction density of a spread cone is sampled for its peak, in
#: spread sigmas about the cone (step 8; the margin is checked by
#: ``test_sampled_peak_of_the_spread_cone_is_within_the_margin``).
PEAK_SAMPLES_SIGMA = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
#: :func:`bessel_i0_scaled`: power series up to this argument, the asymptotic series above.
BESSEL_SERIES_LIMIT = 15.0
#: :func:`bessel_i0_scaled`: the power series stops when a term is below this
#: fraction of the sum (below the float64 resolution).
BESSEL_SERIES_RTOL = 1e-17
#: :func:`bessel_i0_scaled`: terms of the asymptotic series after the first. The
#: series diverges, so its length is a choice: 11 terms at the limit 15 leave a relative error
#: of 4.1e-11 against ``scipy.special.i0e`` just above the limit (measured by
#: ``test_bessel_i0_scaled``, which also holds 1.4e-15 below it), negligible beside the
#: 2e-5 of the cap quadrature (``test_spread_cone_cap_mean_against_a_dense_cap``).
BESSEL_ASYMPTOTIC_TERMS = 11
#: :func:`bessel_i0_scaled`: largest number of terms of the power series; the
#: term :math:`m` = 45 at the limit 15 is below 1e-20 of the sum.
BESSEL_SERIES_TERMS = 48
#: :math:`1/m^2` of the power series and :math:`(2m - 1)^2/(8m)` of the
#: asymptotic one, so that a term costs no division.
BESSEL_SERIES_FACTORS = np.array([0.0] + [1.0 / (m * m) for m in range(1, BESSEL_SERIES_TERMS)])
BESSEL_ASYMPTOTIC_FACTORS = np.array([0.0] + [(2.0 * m - 1.0) ** 2 / (8.0 * m)
                                              for m in range(1, BESSEL_ASYMPTOTIC_TERMS + 1)])


# ---------------------------------------------------------------------------
# The density of the cone and its cap mean
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def bessel_i0_scaled(z: float) -> float:
    r""":math:`e^{-z} I_0(z)` for :math:`z \ge 0`.

    Power series :math:`I_0(z) = \sum_m (z^2/4)^m/(m!)^2` up to
    ``BESSEL_SERIES_LIMIT``; above it the asymptotic series
    :math:`e^{-z} I_0(z) = (2\pi z)^{-1/2}\,\sum_m a_m`,
    :math:`a_m = a_{m-1}(2m - 1)^2/(8 m z)`. Against
    ``scipy.special.i0e``: within 1.4e-15 below the limit and 4.1e-11 just
    above it (``test_bessel_i0_scaled``).

    Parameters
    ----------
    z : float
        Argument, :math:`\ge 0`.

    Returns
    -------
    float

    Example
    -------
    >>> round(bessel_i0_scaled(1.0), 12)
    0.465759607594
    """
    if z <= BESSEL_SERIES_LIMIT:
        term = 1.0
        total = 1.0
        quarter_z2 = 0.25 * z * z
        for m in range(1, BESSEL_SERIES_TERMS):
            term *= quarter_z2 * BESSEL_SERIES_FACTORS[m]
            total += term
            if term < BESSEL_SERIES_RTOL * total:
                break
        return total * np.exp(-z)
    inverse_z = 1.0 / z
    term = 1.0
    total = 1.0
    for m in range(1, BESSEL_ASYMPTOTIC_TERMS + 1):
        term *= BESSEL_ASYMPTOTIC_FACTORS[m] * inverse_z
        total += term
    return total / np.sqrt(2.0 * np.pi * z)


@njit(cache=True, nogil=True, inline="always")
def vmf_normalisation(kappa: float) -> float:
    r""":math:`\kappa/(2\pi(1 - e^{-2\kappa})) = \kappa e^{\kappa}/(4\pi\sinh\kappa)`:
    the vMF density at its mean direction, and the largest value of
    :func:`spread_cone_density`.

    Parameters
    ----------
    kappa : float
        :math:`\kappa > 0`.

    Returns
    -------
    float
        Per steradian.

    Example
    -------
    >>> round(vmf_normalisation(1000.0) * 2 * np.pi / 1000.0, 12)
    1.0
    """
    return kappa / (2.0 * np.pi * (-np.expm1(-2.0 * kappa)))


@njit(cache=True, nogil=True, inline="always")
def spread_cone_density(kappa: float, alpha: float, theta: float) -> float:
    r"""Photon directions per steradian of a cone whose axis is spread (step 7).

    A cone of half angle :math:`\theta` about a direction drawn from
    vMF(:math:`\kappa`) around :math:`\hat d`, at the angle :math:`\alpha`
    from :math:`\hat d` (unit integral over the sphere):

    .. math::
        p(\alpha) = \frac{\kappa}{4\pi\sinh\kappa}\,
            e^{\kappa\cos\alpha\cos\theta}\, I_0(\kappa\sin\alpha\sin\theta)
          = \frac{\kappa\, e^{-\kappa(1 - \cos(\alpha - \theta))}}{2\pi(1 - e^{-2\kappa})}\,
            e^{-z} I_0(z), \quad z = \kappa\sin\alpha\sin\theta .

    Derivation: the photon direction :math:`\hat k` sees the axes
    :math:`\hat u` on the circle at :math:`\theta` around it, uniform in the
    azimuth :math:`\varphi`, with
    :math:`\hat d\cdot\hat u = \cos\alpha\cos\theta + \sin\alpha\sin\theta\cos\varphi`;
    the mean of :math:`e^{\kappa \hat d\cdot\hat u}` over :math:`\varphi`
    gives :math:`I_0`. For :math:`\kappa \to \infty` it is the sharp cone
    :math:`\delta(\cos\alpha - \cos\theta)/(2\pi)`, near which it is a
    Gaussian of variance :math:`1/\kappa` in :math:`\alpha - \theta`.

    Parameters
    ----------
    kappa : float
        :math:`\kappa > 0`.
    alpha, theta : float
        :math:`\alpha` and :math:`\theta`, rad.

    Returns
    -------
    float
        :math:`p(\alpha)`, 1/sr.

    Example
    -------
    On the cone, :math:`p \approx \sqrt{\kappa/2\pi}/(2\pi\sin\theta)`:

    >>> p = spread_cone_density(1e4, 0.7, 0.7)
    >>> round(float(p * 2 * np.pi * np.sin(0.7) / np.sqrt(1e4 / (2 * np.pi))), 4)
    1.0
    """
    return cone_density_of_cosines(normalisation=vmf_normalisation(kappa), kappa=kappa, cos_alpha=np.cos(alpha),
                                   sin_alpha=np.sin(alpha), cos_theta=np.cos(theta), sin_theta=np.sin(theta))


@njit(cache=True, nogil=True, inline="always")
def cone_density_of_cosines(normalisation: float, kappa: float, cos_alpha: float, sin_alpha: float,
                            cos_theta: float, sin_theta: float) -> float:
    r""":func:`spread_cone_density` from the cosines and sines of :math:`\alpha` and :math:`\theta`.

    The cap mean takes many :math:`\alpha` at one :math:`\theta` and
    :math:`\kappa`, so the normalisation and the functions of
    :math:`\theta` are evaluated once.

    Parameters
    ----------
    normalisation : float
        :func:`vmf_normalisation` of ``kappa``.
    kappa : float
        :math:`\kappa > 0`.
    cos_alpha, sin_alpha, cos_theta, sin_theta : float

    Returns
    -------
    float
        :math:`p(\alpha)`, 1/sr.

    Example
    -------
    >>> p = cone_density_of_cosines(vmf_normalisation(4.0), 4.0, np.cos(0.6), np.sin(0.6), np.cos(0.7), np.sin(0.7))
    >>> bool(p == spread_cone_density(4.0, 0.6, 0.7))
    True
    """
    z = kappa * sin_alpha * sin_theta
    cos_difference = cos_alpha * cos_theta + sin_alpha * sin_theta
    return normalisation * np.exp(-kappa * (1.0 - cos_difference)) * bessel_i0_scaled(z)


@njit(cache=True, nogil=True, inline="always")
def spread_cone_cap_mean(kappa: float, alpha: float, theta: float, rho: float, cap_nodes: np.ndarray,
                         cap_weights: np.ndarray) -> float:
    r"""Mean of :func:`spread_cone_density` over the cap of angular radius :math:`\rho`
    centred at :math:`\alpha` (step 7, wide spread).

    Gauss-Legendre in :math:`u = a^2/\rho^2` (uniform in area) with the
    ``m`` nodes ``cap_nodes``, times :math:`2m` equally spaced azimuths; the
    centre of the cap alone when there are no nodes.

    .. math::
        \bar p = \sum_i \frac{w_i}{2} \frac{1}{2m}\sum_{b} p(\psi_{ib}), \quad
        a_i = \rho\sqrt{(x_i + 1)/2}, \quad
        \varphi_b = \frac{2\pi (b + 1/2)}{2m}, \quad
        \cos\psi_{ib} = \cos\alpha\cos a_i + \sin\alpha\sin a_i\cos\varphi_b .

    The area element :math:`\sin a\, da\, d\varphi` of the cap is taken as
    :math:`a\, da\, d\varphi`, a relative weight error of order
    :math:`\rho^2/6` (1e-4 at :math:`\rho = 0.025` rad, an OM of
    :math:`R = 0.2` m at :math:`r = 8` m).

    Parameters
    ----------
    kappa, alpha, theta : float
        As :func:`spread_cone_density`.
    rho : float
        Angular radius of the cap, rad.
    cap_nodes, cap_weights : (m,) arrays
        Gauss-Legendre on :math:`[-1, 1]`.

    Returns
    -------
    float
        :math:`\bar p`, 1/sr. Against a dense 2D quadrature in ``test_spread_cone_cap_mean``.

    Example
    -------
    A wide density is nearly flat over a small cap:

    >>> x, w = np.polynomial.legendre.leggauss(6)
    >>> mean = spread_cone_cap_mean(kappa=2.0, alpha=0.7, theta=0.7, rho=0.01, cap_nodes=x, cap_weights=w)
    >>> round(mean / spread_cone_density(2.0, 0.7, 0.7), 4)
    1.0
    """
    m = len(cap_nodes)
    if m == 0:
        return spread_cone_density(kappa, alpha, theta)
    normalisation = vmf_normalisation(kappa)
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    total = 0.0
    for i in range(m):
        a = rho * np.sqrt(0.5 * (cap_nodes[i] + 1.0))
        cos_a, sin_a = np.cos(a), np.sin(a)
        for azimuth in range(2 * m):
            phi = 2.0 * np.pi * (azimuth + 0.5) / (2 * m)
            cos_psi = min(max(cos_alpha * cos_a + sin_alpha * sin_a * np.cos(phi), -1.0), 1.0)
            density = cone_density_of_cosines(normalisation=normalisation, kappa=kappa, cos_alpha=cos_psi,
                                              sin_alpha=np.sqrt(1.0 - cos_psi * cos_psi), cos_theta=cos_theta,
                                              sin_theta=sin_theta)
            total += 0.5 * cap_weights[i] / (2 * m) * density
    return total


@njit(cache=True, nogil=True, inline="always")
def smeared_chord(table: np.ndarray, y0: float, log_step: float, x_over_sigmas: float, x: float, y: float) -> float:
    r"""Chord of the unit cap through a cone spread across it by a Gaussian (step 7, narrow).

    :math:`c(x, y) = \int_{-1}^{1}\sqrt{1 - t^2}\, N(t - x; y)\, dt`,
    bilinear in the table of :func:`lighthit.direct_ring.band_table`
    (:math:`\ln y` between rows, :math:`|x|` along a row); the sharp chord
    :math:`\sqrt{1 - x^2}` below the first row, 0 beyond the end of a row.

    Row :math:`i` holds :math:`c` at :math:`y_i = y_0 e^{i\,\mathrm{log\_step}}`
    on :math:`|x|` from 0 to :math:`1 + x_o y_i` in ``cols - 1`` equal steps;
    beyond :math:`1 + x_o y_i` (:math:`x_o` spreads past the cap edge) the
    smeared chord is taken as 0.

    Parameters
    ----------
    table : (rows, cols) array
        :math:`c` on the grid of :func:`lighthit.direct_ring.band_table`.
    y0, log_step, x_over_sigmas : float
        :math:`y` of the first row, step of :math:`\ln y`, :math:`x_o`.
    x : float
        :math:`(\theta - \alpha)/\rho`.
    y : float
        :math:`\sigma/\rho`.

    Returns
    -------
    float
        :math:`c(x, y)`. Against the integral itself in ``test_smeared_chord``.

    Example
    -------
    >>> smeared_chord(table=np.zeros((2, 2)), y0=0.01, log_step=1.0, x_over_sigmas=6.0, x=0.6, y=0.001)
    0.8
    """
    x = abs(x)
    if y < y0:
        return np.sqrt(1.0 - x * x) if x < 1.0 else 0.0
    rows, columns = table.shape
    row_position = np.log(y / y0) / log_step
    row = min(int(row_position), rows - 2)
    row_fraction = min(row_position - row, 1.0)
    out = 0.0
    for k in range(2):
        y_row = y0 * np.exp((row + k) * log_step)
        column_position = x / (1.0 + x_over_sigmas * y_row) * (columns - 1)
        column = int(column_position)
        if column >= columns - 1:
            continue
        column_fraction = column_position - column
        value = table[row + k, column] + column_fraction * (table[row + k, column + 1] - table[row + k, column])
        out += value * (row_fraction if k == 1 else 1.0 - row_fraction)
    return out


@njit(cache=True, nogil=True, inline="always")
def cap_light(r_m: float, radius_m: float, sub_light: np.ndarray, dr_m: float) -> float:
    r""":math:`\Omega(r)/(\pi R^2)` times the light of all sub-bands at :math:`r`
    (last column of ``sub_light``): the part of a pair's bound that depends on
    :math:`r` alone; it decreases with :math:`r` (step 8).

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    sub_light : (M, K + 1) array
        :math:`L_{0k}(r)` with the sum in the last row.
    dr_m : float
        :math:`\Delta r`, m.

    Returns
    -------
    float
        1/(m^2 nm).

    Example
    -------
    >>> light = cap_light(r_m=10.0, radius_m=0.2, sub_light=np.ones((100, 2)), dr_m=1.0)
    >>> round(light * 10.0 ** 2, 4)
    1.0001
    """
    return (cap_solid_angle(r_m, radius_m) / (np.pi * radius_m * radius_m)
            * distance_table(table=sub_light, dr_m=dr_m, r_m=r_m, band=sub_light.shape[1] - 1))


@njit(cache=True, nogil=True)
def spread_peak_density(kappa: float, sigma: float, theta_mid: float, peak_margin: float) -> float:
    r"""Upper bound of the direction density of a spread cone (step 8).

    The largest of :func:`spread_cone_density` at ``PEAK_SAMPLES_SIGMA``
    spread sigmas about the cone, times ``peak_margin``, and never above its
    maximum :func:`vmf_normalisation`.

    Parameters
    ----------
    kappa, sigma : float
        :math:`\kappa` and :math:`\sigma` (rad) of the step.
    theta_mid : float
        Middle of the cone band, rad.
    peak_margin : float
        ``spread_peak_margin``, :math:`\ge 1`: the factor that lifts the
        sampled peak to a bound of the true maximum between the samples. The
        samples lie at most 2.2 % below the peak (measured by
        ``test_sampled_peak_of_the_spread_cone_is_within_the_margin``), so the
        default 1.2 bounds it.

    Returns
    -------
    float
        1/sr. ``test_sampled_peak_of_the_spread_cone_is_within_the_margin``
        checks that it bounds the density.

    Example
    -------
    >>> kappa = 1e4
    >>> peak = spread_peak_density(kappa=kappa, sigma=0.01, theta_mid=0.7, peak_margin=1.2)
    >>> round(peak / spread_cone_density(kappa, 0.7, 0.7), 6)
    1.2
    """
    peak = 0.0
    for fraction in PEAK_SAMPLES_SIGMA:
        peak = max(peak, spread_cone_density(kappa, min(max(theta_mid + fraction * sigma, 0.0), np.pi),
                                             theta_mid))
    return min(peak_margin * peak, vmf_normalisation(kappa))


@njit(cache=True, nogil=True)
def reach_of_spread_step(scale: float, radius_m: float, sub_light: np.ndarray, dr_m: float,
                         pair_tolerance_pe: float) -> float:
    r"""Distance beyond which no pair of a spread step reaches ``pair_tolerance_pe`` (step 8).

    The bound of a pair at distance :math:`r` is ``scale`` times
    :func:`cap_light`, decreasing with :math:`r`; ``scale`` is the largest
    :math:`A\,a` times the peak density times the light :math:`w_0` of a
    piece. Bisection between :math:`R` and the end of the sub-band table, to
    the table step.

    Parameters
    ----------
    scale : float
        :math:`\max(A\,a)\, p_{max}\, w_0`.
    radius_m : float
        :math:`R`, m.
    sub_light : (M, K + 1) array
        :math:`L_{0k}(r)` with the sum in the last row.
    dr_m : float
        :math:`\Delta r`, m.
    pair_tolerance_pe : float
        Charge below which a pair is skipped, pe (``pair_tolerance_pe`` of
        :class:`lighthit.direct_ring.RingConfig`).

    Returns
    -------
    float
        The distance, m.

    Example
    -------
    With :math:`L = 1` everywhere the bound is ``scale`` :math:`\Omega/(\pi R^2) \approx` ``scale``
    :math:`/r^2`, which reaches 1e-8 at :math:`r = 100` m:

    >>> reach = reach_of_spread_step(scale=1e-4, radius_m=0.2, sub_light=np.ones((1001, 2)), dr_m=1.0,
    ...                              pair_tolerance_pe=1e-8)
    >>> 100.0 < reach < 101.0
    True
    """
    low, high = radius_m, dr_m * (sub_light.shape[0] - 1)
    if scale * cap_light(r_m=low, radius_m=radius_m, sub_light=sub_light, dr_m=dr_m) <= pair_tolerance_pe:
        return low
    if scale * cap_light(r_m=high, radius_m=radius_m, sub_light=sub_light, dr_m=dr_m) > pair_tolerance_pe:
        return high
    while high - low > dr_m:
        middle = 0.5 * (low + high)
        if scale * cap_light(r_m=middle, radius_m=radius_m, sub_light=sub_light, dr_m=dr_m) > pair_tolerance_pe:
            low = middle
        else:
            high = middle
    return high




# ---------------------------------------------------------------------------
# One pair (piece, OM) of a spread step
# ---------------------------------------------------------------------------

class WavelengthInterval(NamedTuple):
    r"""The wavelengths where the cone of a piece meets the cap of an OM (step 4)."""
    low_nm: float            #: :math:`\lambda_a`, nm
    high_nm: float           #: :math:`\lambda_b`, nm


class CapQuadrature(NamedTuple):
    r"""Gauss-Legendre nodes and weights on :math:`[-1, 1]` of the cap rule (:func:`spread_cone_cap_mean`)."""
    nodes: np.ndarray        #: nodes :math:`x_i`, (m,); empty: the centre of the cap alone
    weights: np.ndarray      #: weights :math:`w_i`, (m,)


class NodeLight(NamedTuple):
    r"""Detected light of one wavelength node and the speed that carries it (steps 5-7)."""
    radiates: bool                #: False when the cone does not exist (:math:`\cos\theta \ge 1`) or misses the cap
    light: float                  #: charge of the node, pe
    group_speed_m_per_ns: float   #: :math:`v_g = c/n_g` at the node, m/ns


@njit(cache=True, nogil=True, inline="always")
def is_wide_spread(sigma_rad: float, y: float, numerics: Numerics, tables: Tables) -> bool:
    r"""Whether the cone is spread too wide for the smeared chord (step 7).

    True when :math:`\sigma` exceeds ``band_sigma_rad`` or :math:`y = \sigma/\rho`
    lies beyond the last row of the chord table (``chord_y_max``): the cap mean
    of :func:`spread_cone_cap_mean` is used then. The one criterion of
    :func:`spread_pair` and :func:`spread_pair_per_wavelength`.

    Parameters
    ----------
    sigma_rad : float
        :math:`\sigma`, rad.
    y : float
        :math:`\sigma/\rho`.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).

    Returns
    -------
    bool

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> numerics = ring_numerics(RingConfig())
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> is_wide_spread(sigma_rad=0.05, y=2.3, numerics=numerics, tables=tables)
    True
    >>> is_wide_spread(sigma_rad=0.0032, y=0.1, numerics=numerics, tables=tables)
    False
    """
    return sigma_rad > numerics.band_sigma_rad or y >= tables.chord_y_max


@njit(cache=True, nogil=True, inline="always")
def sub_band_pair_bound(pair: Pair, piece: Piece, light_all: float, theta_low: float, theta_high: float) -> float:
    r"""Upper bound of the charge of a pair in sub-bands (step 8).

    On a cone at the angle :math:`\gamma` from the cap
    :math:`p \le \kappa/(2\pi(1 - e^{-2\kappa}))\, e^{-\kappa(1 - \cos\gamma)}`
    (:func:`vmf_normalisation`): in the second form of
    :func:`spread_cone_density` :math:`e^{-z} I_0(z) \le 1` and
    :math:`\cos(\alpha - \theta) \le \cos\gamma`. The bound is capped at the
    peak density of the piece:

    .. math::
        Q \le P\,\pi^2\rho^2\, \min\!\big(p_{max}(\gamma),\, p_{peak}\big)\,
              \big(w_0 + \max(w_2, 0)\big)\, L_0(r), \qquad
        \gamma = \max(|\alpha - \theta_c| - \Delta/2 - \rho,\ 0),

    :math:`\theta_c = (\theta_{low} + \theta_{high})/2` the middle of the band,
    :math:`\Delta = |\theta_{high} - \theta_{low}|` its width and
    :math:`L_0 = \sum_k L_{0k}` the light of all sub-bands. :math:`\gamma` is
    the angle from the cap to the nearest cone of the band: every sub-band
    cone lies between :math:`\theta_{low}` and :math:`\theta_{high}`, so for an
    OM outside the band the nearest edge, not the middle, sets the largest
    density. The angle to the middle cone would be an estimate, below the
    charge near the band edges.

    The term :math:`w_2 L_{2k}` of :func:`spread_pair_in_sub_bands` enters as
    :math:`\max(w_2, 0)\,L_{0k}`: :math:`L_{2k}` is :math:`L_{0k}` with
    :math:`1/n^2 \le 1` inside the same non-negative sum
    (:func:`lighthit.direct_ring.sub_band_tables`), so
    :math:`w_2 L_{2k} \le \max(w_2, 0)\,L_{0k}`. For the Frank-Tamm light
    :math:`w_2 = -w_0/\beta^2 < 0` (:mod:`lighthit.direct_ring`) and the
    term is zero.

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter (:math:`\kappa`, ``peak_density``, :math:`w_0`, :math:`w_2`).
    light_all : float
        :math:`L_0(r)`, the sum of the sub-bands in the last column of the table.
    theta_low, theta_high : float
        Cone angles of the two ends of the band, rad.

    Returns
    -------
    float
        The bound, pe.

    Example
    -------
    With the OM on the middle cone and a sharp-enough cone, :math:`\gamma = 0`
    and the bound is the peak density times :math:`P\pi^2\rho^2 w_0 L_0`:

    >>> from lighthit._ring_light_numba import Pair, Piece
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=0.7, rho_rad=0.02, prefactor=1.0)
    >>> piece = Piece(beta=1.0, theta_min=0.7, sigma_rad=0.05, kappa=400.0, peak_density=0.5,
    ...               w0=2.0, w2=-2.0, t_emit_ns=0.0)
    >>> bound = sub_band_pair_bound(pair=pair, piece=piece, light_all=3.0, theta_low=0.68, theta_high=0.72)
    >>> round(float(bound / (np.pi ** 2 * 0.02 ** 2 * 0.5 * 2.0 * 3.0)), 9)
    1.0
    """
    theta_c = 0.5 * (theta_low + theta_high)
    gamma = max(abs(pair.alpha_rad - theta_c) - 0.5 * abs(theta_high - theta_low) - pair.rho_rad, 0.0)
    p_upper = min(vmf_normalisation(piece.kappa) * np.exp(-piece.kappa * (1.0 - np.cos(gamma))),
                  piece.peak_density)
    return (pair.prefactor * np.pi * np.pi * pair.rho_rad * pair.rho_rad * p_upper
            * (piece.w0 + max(piece.w2, 0.0)) * light_all)


@njit(cache=True, nogil=True, inline="always")
def spread_pair_in_sub_bands(pair: Pair, piece: Piece, cap_nodes: np.ndarray, cap_weights: np.ndarray,
                             tables: Tables, clock: Clock, numerics: Numerics, sums: Sums) -> int:
    r"""Charge and bins of one piece of a widely spread step at one OM (steps 6-8).

    The whole band radiates (:math:`\beta n_{min} > 1`). Per sub-band
    :math:`k` of the spectrum, with its light-weighted index :math:`n_k`,

    .. math::
        Q_k = \frac{A\, a\, \Omega}{\pi R^2}\; \bar p_k\;
              \big(w_0 L_{0k}(r) + w_2 L_{2k}(r)\big),

    :math:`\bar p_k` the cap mean of :func:`spread_cone_density` at
    :math:`\cos\theta_k = 1/(\beta n_k)` (:func:`spread_cone_cap_mean`),
    :math:`L_{0k}, L_{2k}` the tables ``sub_band_light0``, ``sub_band_light2``
    (:math:`A\,a\,\Omega/(\pi R^2) = P\pi^2\rho^2`). One :math:`\bar p` at the
    middle of the band serves all sub-bands when :math:`\sigma` exceeds
    ``spread_shared_ratio`` band widths. Sub-band :math:`k` arrives at
    :math:`t_e + r/v_{g,k}`. A sub-band with :math:`Q_k \le 0` adds nothing.

    The bound of step 8 is :func:`sub_band_pair_bound`.

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    cap_nodes, cap_weights : arrays
        The cap quadrature (:func:`spread_cone_cap_mean`).
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Charge, bins and skipped bounds, changed in place.

    Returns
    -------
    int
        1 when the pair was evaluated, 0 when the cone misses the cap or the
        pair was skipped by its bound. Against a numpy version of the
        formula in ``test_spread_ring_against_numpy``.

    Example
    -------
    A wide spread, :math:`\kappa = 400` (:math:`\sigma = 0.05` rad), with the
    middle cap rule (:math:`y = \sigma/\rho` = 2.3). The OM sits at
    :math:`(6.65, 0, 7.47)` m, :math:`r \approx 10` m, of the
    ``example_kernel``; ``area_m2`` is its round effective area; the cone
    angle 0.735 rad is that of the middle of the band of the example water:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Clock, Pair, Piece, Sums, pair_prefactor
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(tables.radius_m / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha_rad=alpha, rho_rad=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=tables.radius_m))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.05, kappa=400.0,
    ...               peak_density=spread_peak_density(kappa=400.0, sigma=0.05, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> numerics = ring_numerics(RingConfig())
    >>> spread_pair_in_sub_bands(pair=pair, piece=piece, cap_nodes=numerics.mid_cap_nodes,
    ...                          cap_weights=numerics.mid_cap_weights, tables=tables, clock=clock,
    ...                          numerics=numerics, sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.0023
    """
    om, r_m, alpha, rho, prefactor = pair.om, pair.r_m, pair.alpha_rad, pair.rho_rad, pair.prefactor
    beta, kappa = piece.beta, piece.kappa
    n_phase_sub_band, sub_light0 = tables.sub_band_n_phase, tables.sub_band_light0
    sub_light2, dr_m = tables.sub_band_light2, tables.sub_band_dr_m
    light_all = distance_table(table=sub_light0, dr_m=dr_m, r_m=r_m, band=sub_light0.shape[1] - 1)
    theta_low = np.arccos(1.0 / (beta * n_phase_sub_band[0]))
    theta_high = np.arccos(1.0 / (beta * n_phase_sub_band[len(n_phase_sub_band) - 1]))
    cap_factor = prefactor * np.pi * np.pi * rho * rho
    # 8. bound of the pair
    if numerics.pair_tolerance_pe > 0.0:
        bound = sub_band_pair_bound(pair=pair, piece=piece, light_all=light_all, theta_low=theta_low,
                                    theta_high=theta_high)
        if bound < numerics.pair_tolerance_pe:
            sums.skipped[om] += bound
            return 0
    # 7. one angular factor for the whole band when the spread is much wider than it
    shared = piece.sigma_rad > numerics.spread_shared_ratio * abs(theta_high - theta_low)
    if shared:
        p_shared = spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=0.5 * (theta_low + theta_high), rho=rho,
                                        cap_nodes=cap_nodes, cap_weights=cap_weights)
    total = 0.0
    for k in range(len(n_phase_sub_band)):
        if shared:
            p_mean = p_shared
        else:
            cos_theta = 1.0 / (beta * n_phase_sub_band[k])
            p_mean = spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=np.arccos(cos_theta), rho=rho,
                                          cap_nodes=cap_nodes, cap_weights=cap_weights)
        light = cap_factor * p_mean * (
            piece.w0 * distance_table(table=sub_light0, dr_m=dr_m, r_m=r_m, band=k)
            + piece.w2 * distance_table(table=sub_light2, dr_m=dr_m, r_m=r_m, band=k))
        if light <= 0.0:
            continue
        total += light
        # 6. arrival time of the sub-band
        add_to_bins(bins=sums.bins, j=om, light=light, t_emit_ns=piece.t_emit_ns, r_m=r_m,
                    group_speed=tables.sub_band_group_speed[k], radius_m=tables.radius_m, clock=clock)
    sums.charge[om] += total
    return 1


# ---------------------------------------------------------------------------
# Steps 4 and 8 per wavelength: the interval and the bound of the pair
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def wide_interval(piece: Piece, tables: Tables) -> WavelengthInterval:
    r"""Wavelengths that radiate for a wide spread of a slow step (step 4).

    From :math:`\lambda_0` to the wavelength where :math:`n(\lambda) = 1/\beta`:
    only the shorter wavelengths have :math:`n > 1/\beta`, and a wide spread
    puts light on the cap at every such wavelength. An empty interval
    (:math:`\lambda_b \le \lambda_a`) means no radiation.

    Parameters
    ----------
    piece : Piece
        The point emitter (:math:`\beta`).
    tables : Tables
        Tables of the kernel (``n_phase``, ``lambda0_nm``, ``step_nm``).

    Returns
    -------
    WavelengthInterval

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> from lighthit._ring_light_numba import Piece
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> piece = Piece(beta=1.0, theta_min=0.0, sigma_rad=0.05, kappa=400.0, peak_density=0.0,
    ...               w0=1.0, w2=-1.0, t_emit_ns=0.0)
    >>> wide_interval(piece=piece, tables=tables).low_nm == tables.lambda0_nm
    True
    """
    lambda_b_nm = wavelength_of_phase_index(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm,
                                            step_nm=tables.step_nm, n=1.0 / piece.beta)
    return WavelengthInterval(low_nm=tables.lambda0_nm, high_nm=lambda_b_nm)


@njit(cache=True, nogil=True, inline="always")
def narrow_interval(pair: Pair, piece: Piece, tables: Tables, numerics: Numerics) -> WavelengthInterval:
    r"""Wavelengths whose cone meets the cap for a narrow spread (step 4).

    The cap spans :math:`\alpha \pm \rho`, widened by ``spread_sigmas``
    :math:`\sigma` on both sides, kept inside :math:`[0, \pi/2 - \epsilon]`
    (``GRAZING_MARGIN_RAD``). With :math:`n` decreasing, :math:`\theta`
    decreases with :math:`\lambda`, so the larger angle gives :math:`\lambda_a`:

    .. math::
        \lambda_a: \; n = \frac{1}{\beta\cos\alpha_{high}}, \qquad
        \lambda_b: \; n = \frac{1}{\beta\cos\alpha_{low}} .

    Parameters
    ----------
    pair : Pair
        The OM (:math:`\alpha`, :math:`\rho`).
    piece : Piece
        The point emitter (:math:`\beta`, :math:`\sigma`).
    tables : Tables
        Tables of the kernel.
    numerics : Numerics
        Settings (``spread_sigmas``).

    Returns
    -------
    WavelengthInterval
        Empty (:math:`\lambda_b \le \lambda_a`) when no cone meets the cap.

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Pair, Piece
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=0.728, rho_rad=0.004, prefactor=1.0)
    >>> piece = Piece(beta=1.0, theta_min=0.7, sigma_rad=0.0005, kappa=1e5, peak_density=0.0,
    ...               w0=1.0, w2=-1.0, t_emit_ns=0.0)
    >>> interval = narrow_interval(pair=pair, piece=piece, tables=tables, numerics=ring_numerics(RingConfig()))
    >>> interval.low_nm < interval.high_nm
    True
    """
    widening = numerics.spread_sigmas * piece.sigma_rad
    alpha_high = min(pair.alpha_rad + pair.rho_rad + widening, 0.5 * np.pi - GRAZING_MARGIN_RAD)
    alpha_low = max(pair.alpha_rad - pair.rho_rad - widening, 0.0)
    lambda_a_nm = wavelength_of_phase_index(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm,
                                            step_nm=tables.step_nm, n=1.0 / (piece.beta * np.cos(alpha_high)))
    lambda_b_nm = wavelength_of_phase_index(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm,
                                            step_nm=tables.step_nm, n=1.0 / (piece.beta * np.cos(alpha_low)))
    return WavelengthInterval(low_nm=lambda_a_nm, high_nm=lambda_b_nm)


@njit(cache=True, nogil=True, inline="always")
def wide_pair_bound(pair: Pair, piece: Piece, tables: Tables, interval: WavelengthInterval) -> float:
    r"""Upper bound of the charge of a wide-spread pair, wavelength by wavelength (step 8).

    .. math::
        Q \le P\,\pi^2\rho^2\, p_{peak}\, w_0\; \Big(\frac{\epsilon}{\lambda^2}\Big)_{max}\,
              e^{-\mu_{min} r}\, (\lambda_b - \lambda_a),

    the angular factor bounded by :math:`\pi^2\rho^2 p_{peak}`, the rest of the
    light by its largest value over the table.

    Parameters
    ----------
    pair : Pair
        The OM (:math:`r`, :math:`\rho`, :math:`P`).
    piece : Piece
        The point emitter (``peak_density``, :math:`w_0`).
    tables : Tables
        Tables of the kernel (``efficiency_over_lambda2_max``, ``mu_min_per_m``).
    interval : WavelengthInterval
        :math:`[\lambda_a, \lambda_b]`.

    Returns
    -------
    float
        The bound, pe.

    Example
    -------
    With unit efficiency, no absorption and a unit interval the bound is
    :math:`P\pi^2\rho^2 p_{peak} w_0`:

    >>> from types import SimpleNamespace
    >>> from lighthit._ring_light_numba import Pair, Piece
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=0.7, rho_rad=0.1, prefactor=2.0)
    >>> piece = Piece(beta=1.0, theta_min=0.7, sigma_rad=0.05, kappa=400.0, peak_density=0.5,
    ...               w0=3.0, w2=0.0, t_emit_ns=0.0)
    >>> tables = SimpleNamespace(efficiency_over_lambda2_max=1.0, mu_min_per_m=0.0)
    >>> bound = wide_pair_bound.py_func(pair, piece, tables, WavelengthInterval(300.0, 301.0))
    >>> round(float(bound / (2.0 * np.pi ** 2 * 0.1 ** 2 * 0.5 * 3.0)), 9)
    1.0
    """
    transmission = np.exp(-tables.mu_min_per_m * pair.r_m)
    width_nm = interval.high_nm - interval.low_nm
    return (pair.prefactor * np.pi * np.pi * pair.rho_rad * pair.rho_rad * piece.peak_density * piece.w0
            * tables.efficiency_over_lambda2_max * transmission * width_nm)


@njit(cache=True, nogil=True, inline="always")
def narrow_pair_bound(pair: Pair, piece: Piece, tables: Tables, numerics: Numerics,
                      interval: WavelengthInterval) -> float:
    r"""Upper bound of the charge of a narrow-spread pair, wavelength by wavelength (step 8).

    .. math::
        Q \le \frac{P\,\rho\, w_0}{\sin\alpha_{low}}\;
              \Big(\frac{\epsilon}{\lambda^2}\Big)_{max}\,
              e^{-\mu_{min} r}\, (\lambda_b - \lambda_a),

    the smeared chord :math:`c \le 1` over :math:`\sin\theta \ge \sin\alpha_{low}`,
    with :math:`\alpha_{low} = \max(\alpha - \rho - s\sigma, 0)`, :math:`s` the
    ``spread_sigmas``, kept above ``SMALLEST_BOUND_ANGLE_RAD`` so the bound
    stays finite at :math:`\alpha_{low} = 0`.

    Parameters
    ----------
    pair : Pair
        The OM (:math:`r`, :math:`\alpha`, :math:`\rho`, :math:`P`).
    piece : Piece
        The point emitter (:math:`\sigma`, :math:`w_0`).
    tables : Tables
        Tables of the kernel (``efficiency_over_lambda2_max``, ``mu_min_per_m``).
    numerics : Numerics
        Settings (``spread_sigmas``).
    interval : WavelengthInterval
        :math:`[\lambda_a, \lambda_b]`.

    Returns
    -------
    float
        The bound, pe.

    Example
    -------
    With unit efficiency, no absorption, a unit interval and :math:`\alpha_{low} = \pi/2`
    (:math:`\sin = 1`) the bound is :math:`P\rho w_0`:

    >>> from types import SimpleNamespace
    >>> from lighthit._ring_light_numba import Pair, Piece
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=1.6, rho_rad=0.1, prefactor=2.0)
    >>> piece = Piece(beta=1.0, theta_min=1.0, sigma_rad=0.0, kappa=1e5, peak_density=0.0,
    ...               w0=3.0, w2=0.0, t_emit_ns=0.0)
    >>> tables = SimpleNamespace(efficiency_over_lambda2_max=1.0, mu_min_per_m=0.0)
    >>> numerics = SimpleNamespace(spread_sigmas=0.0)
    >>> bound = narrow_pair_bound.py_func(pair, piece, tables, numerics, WavelengthInterval(300.0, 301.0))
    >>> round(float(bound / (2.0 * 0.1 * 3.0 / np.sin(1.5))), 9)
    1.0
    """
    alpha_low = max(pair.alpha_rad - pair.rho_rad - numerics.spread_sigmas * piece.sigma_rad, 0.0)
    transmission = np.exp(-tables.mu_min_per_m * pair.r_m)
    sin_alpha_low = np.sin(max(alpha_low, SMALLEST_BOUND_ANGLE_RAD))
    width_nm = interval.high_nm - interval.low_nm
    return (pair.prefactor * pair.rho_rad * piece.w0 * tables.efficiency_over_lambda2_max
            * transmission / sin_alpha_low * width_nm)


# ---------------------------------------------------------------------------
# Step 4: the breaks of the interval
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def append_break(breaks: np.ndarray, n_breaks: int, lambda_nm: float) -> int:
    """Append ``lambda_nm`` to the first ``n_breaks`` entries of ``breaks``; the new count.

    Parameters
    ----------
    breaks : (N,) array
        Work space.
    n_breaks : int
        Entries in use.
    lambda_nm : float
        The wavelength to append, nm.

    Returns
    -------
    int
        ``n_breaks + 1``.

    Example
    -------
    >>> breaks = np.zeros(3)
    >>> append_break(breaks, 1, 450.0)
    2
    >>> breaks
    array([  0., 450.,   0.])
    """
    breaks[n_breaks] = lambda_nm
    return n_breaks + 1


@njit(cache=True, nogil=True, inline="always")
def append_chord_edge_breaks(breaks: np.ndarray, n_breaks: int, pair: Pair, piece: Piece, tables: Tables,
                             interval: WavelengthInterval) -> int:
    r"""Append the wavelengths of the edges of the sharp chord (narrow spread).

    The sharp chord of the cap ends where the cone touches it, at
    :math:`\theta = \alpha \pm \rho`; the smeared chord has a kink there, so
    the edge is a break of the quadrature when it lies inside
    :math:`(\lambda_a, \lambda_b)` and :math:`0 < \theta < \pi/2`:
    :math:`n(\lambda) = 1/(\beta\cos\theta)`.

    Parameters
    ----------
    breaks : (N,) array
        Work space.
    n_breaks : int
        Entries in use.
    pair : Pair
        The OM (:math:`\alpha`, :math:`\rho`).
    piece : Piece
        The point emitter (:math:`\beta`).
    tables : Tables
        Tables of the kernel.
    interval : WavelengthInterval
        :math:`[\lambda_a, \lambda_b]`.

    Returns
    -------
    int
        The new number of breaks.

    Example
    -------
    The cone angles of the example water run from 0.720 to 0.737 rad at
    :math:`\beta = 1`; an OM at :math:`\alpha = 0.728` with :math:`\rho = 0.004`
    has both edges, 0.724 and 0.732, inside the interval:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Pair, Piece
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=0.728, rho_rad=0.004, prefactor=1.0)
    >>> piece = Piece(beta=1.0, theta_min=0.7, sigma_rad=0.0005, kappa=1e5, peak_density=0.0,
    ...               w0=1.0, w2=-1.0, t_emit_ns=0.0)
    >>> interval = narrow_interval(pair=pair, piece=piece, tables=tables, numerics=ring_numerics(RingConfig()))
    >>> append_chord_edge_breaks(np.zeros(8), 0, pair, piece, tables, interval)
    2
    """
    for edge in (pair.alpha_rad - pair.rho_rad, pair.alpha_rad + pair.rho_rad):
        if 0.0 < edge < 0.5 * np.pi:
            lambda_edge_nm = wavelength_of_phase_index(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm,
                                                       step_nm=tables.step_nm, n=1.0 / (piece.beta * np.cos(edge)))
            if interval.low_nm < lambda_edge_nm < interval.high_nm:
                n_breaks = append_break(breaks, n_breaks, lambda_edge_nm)
    return n_breaks


@njit(cache=True, nogil=True, inline="always")
def append_knot_breaks(breaks: np.ndarray, n_breaks: int, tables: Tables, interval: WavelengthInterval) -> int:
    r"""Append the knots of the tables that lie inside the interval.

    The tables are piecewise linear between the knots ``knots_nm``, so the
    quadrature of step 5 runs between them.

    Parameters
    ----------
    breaks : (N,) array
        Work space.
    n_breaks : int
        Entries in use.
    tables : Tables
        Tables of the kernel (``knots_nm``).
    interval : WavelengthInterval
        :math:`[\lambda_a, \lambda_b]`.

    Returns
    -------
    int
        The new number of breaks.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> tables = SimpleNamespace(knots_nm=np.array([300.0, 400.0, 500.0]))
    >>> append_knot_breaks.py_func(np.zeros(4), 0, tables, WavelengthInterval(350.0, 450.0))
    1
    """
    for k in range(len(tables.knots_nm)):
        if interval.low_nm < tables.knots_nm[k] < interval.high_nm:
            n_breaks = append_break(breaks, n_breaks, tables.knots_nm[k])
    return n_breaks


# ---------------------------------------------------------------------------
# Steps 5-7 at one node
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def segment_node(wide: bool, k: int, low_nm: float, span_nm: float, numerics: Numerics) -> Node:
    r"""Wavelength and weight of node ``k`` of a segment between two breaks (step 5).

    Wide spread: plain Gauss-Legendre (``spread_nodes``, :func:`inner_piece_node`).
    Narrow spread: the nodes of an end piece (``end_nodes``, :func:`end_piece_node`),
    which resolve the square-root edge of the chord.

    Parameters
    ----------
    wide : bool
        Wide spread (:func:`is_wide_spread`).
    k : int
        Node number.
    low_nm, span_nm : float
        The segment :math:`[\lambda_{low}, \lambda_{low} + \mathrm{span}]`, nm.
    numerics : Numerics
        The node sets.

    Returns
    -------
    Node
        :math:`\lambda` and its weight, nm.

    Example
    -------
    The middle node of one Gauss-Legendre node on :math:`[400, 500]` is at 450 nm
    with the weight 100 nm:

    >>> from types import SimpleNamespace
    >>> numerics = SimpleNamespace(spread_nodes=np.array([0.0]), spread_weights=np.array([2.0]))
    >>> segment_node.py_func(True, 0, 400.0, 100.0, numerics)
    Node(lambda_nm=450.0, weight=100.0)
    """
    if wide:
        return inner_piece_node(low_nm=low_nm, span_nm=span_nm, x=numerics.spread_nodes[k],
                                weight=numerics.spread_weights[k])
    return end_piece_node(low_nm=low_nm, span_nm=span_nm, x=numerics.end_nodes[k], weight=numerics.end_weights[k])


@njit(cache=True, nogil=True, inline="always")
def node_light(pair: Pair, piece: Piece, tables: Tables, cap_nodes: np.ndarray, cap_weights: np.ndarray,
               wide: bool, i: int, u: float, lambda_nm: float, weight_nm: float) -> NodeLight:
    r"""Charge of one wavelength node and the speed that carries it (steps 5-7).

    At the node, with :math:`n` interpolated from the table at the cell :math:`i`
    and fraction :math:`u`, and :math:`\cos\theta = 1/(\beta n)`,

    .. math::
        q = P\, w_\lambda\, \ell(\lambda; w_0, w_2, \epsilon, \mu, r)\, A(\lambda),

    :math:`\ell` the light per nanometre (:func:`light_per_nm`), :math:`w_\lambda`
    the node weight, and the angular factor

    .. math::
        A = \begin{cases}
            \pi^2\rho^2\, \bar p(\theta) & \text{wide spread (cap mean)}, \\
            \rho\, c\big((\theta - \alpha)/\rho,\ \sigma/\rho\big)/\sin\theta
                & \text{narrow spread (smeared chord)}.
        \end{cases}

    The :math:`1/\sin\theta` turns the chord of the sharp ring
    :math:`\rho\, c` into the density over the wavelength:
    :math:`\sin\theta = \sqrt{1 - \cos^2\theta}`. A node with
    :math:`\cos\theta \ge 1` (no cone) or :math:`A \le 0` does not radiate.

    Parameters
    ----------
    pair : Pair
        The OM.
    piece : Piece
        The point emitter.
    tables : Tables
        Tables of the kernel.
    cap_nodes, cap_weights : arrays
        The cap quadrature (:func:`spread_cone_cap_mean`).
    wide : bool
        Wide spread (:func:`is_wide_spread`).
    i, u : int, float
        Cell and fraction of the node on the wavelength grid (:func:`grid_position`).
    lambda_nm, weight_nm : float
        Wavelength and quadrature weight of the node, nm.

    Returns
    -------
    NodeLight
        ``radiates``, the charge, :math:`v_g = c/n_g`.

    Example
    -------
    A node with :math:`n = 1/\beta` has no cone, and does not radiate:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> from lighthit._ring_light_numba import Pair, Piece, grid_position
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> pair = Pair(om=0, r_m=10.0, alpha_rad=0.7, rho_rad=0.02, prefactor=1.0)
    >>> piece = Piece(beta=1.0 / tables.n_phase[0], theta_min=0.0, sigma_rad=0.003, kappa=1e5,
    ...               peak_density=0.0, w0=1.0, w2=-1.0, t_emit_ns=0.0)
    >>> node_light(pair=pair, piece=piece, tables=tables, cap_nodes=np.zeros(0), cap_weights=np.zeros(0),
    ...            wide=False, i=0, u=0.0, lambda_nm=tables.lambda0_nm, weight_nm=1.0).radiates
    False
    """
    n = interpolate(tables.n_phase, i, u)
    cos_theta = 1.0 / (piece.beta * n)
    if cos_theta >= 1.0:
        return NodeLight(radiates=False, light=0.0, group_speed_m_per_ns=0.0)
    theta = np.arccos(cos_theta)
    rho = pair.rho_rad
    # 7. the angular factor: cap mean of the spread cone, or the smeared chord
    if wide:
        angular = np.pi * np.pi * rho * rho * spread_cone_cap_mean(
            kappa=piece.kappa, alpha=pair.alpha_rad, theta=theta, rho=rho, cap_nodes=cap_nodes,
            cap_weights=cap_weights)
    else:
        chord = smeared_chord(table=tables.chord, y0=tables.chord_y0, log_step=tables.chord_log_step,
                              x_over_sigmas=tables.chord_x_over_sigmas, x=(theta - pair.alpha_rad) / rho,
                              y=piece.sigma_rad / rho)
        angular = rho * chord / np.sqrt(1.0 - cos_theta * cos_theta)
    if angular <= 0.0:
        return NodeLight(radiates=False, light=0.0, group_speed_m_per_ns=0.0)
    light = (light_per_nm(w0=piece.w0, w2=piece.w2, n=n, lambda_nm=lambda_nm,
                          efficiency_g=interpolate(tables.efficiency_g, i, u),
                          mu_per_m=interpolate(tables.mu_per_m, i, u), r_m=pair.r_m)
             * angular * weight_nm * pair.prefactor)
    return NodeLight(radiates=True, light=light,
                     group_speed_m_per_ns=C_VACUUM_M_PER_NS / interpolate(tables.n_group, i, u))


@njit(cache=True, nogil=True, inline="always")
def spread_pair_per_wavelength(pair: Pair, piece: Piece, cap_nodes: np.ndarray, cap_weights: np.ndarray,
                               tables: Tables, clock: Clock, numerics: Numerics, breaks: np.ndarray,
                               sums: Sums) -> int:
    r"""Charge and bins of one piece of a spread step at one OM, wavelength by
    wavelength (steps 4-8).

    * Narrow spread (:math:`\sigma \le` ``band_sigma_rad`` and
      :math:`y = \sigma/\rho` below the last row of the chord table): near the
      cone :math:`p` is a Gaussian across it, and the chord
      :math:`\sqrt{\rho^2 - (\theta - \alpha)^2}` of the sharp ring becomes
      :math:`\rho\, c\big((\theta - \alpha)/\rho,\ y\big)`
      (:func:`smeared_chord`). The interval of step 4 is widened by
      ``spread_sigmas`` :math:`\sigma` on both sides (:func:`narrow_interval`)
      and cut at the edges :math:`\alpha \pm \rho` of the sharp chord and at
      the knots; every segment between the cuts uses :func:`end_piece_node`.
    * Wide spread of a slow step (:math:`\beta n_{min} \le 1`: only the
      wavelengths with :math:`n(\lambda) > 1/\beta` radiate): the angular
      factor :math:`\pi^2\rho^2\, \bar p(\theta(\lambda))`
      (:func:`spread_cone_cap_mean`) from :math:`\lambda_0` to the wavelength
      of :math:`n = 1/\beta` (:func:`wide_interval`), plain Gauss-Legendre
      (``spread_nodes``) between the knots.

    The charge is the sum over the nodes of :func:`node_light`,

    .. math::
        Q = \sum_{\text{segments}}\ \sum_{\text{nodes}} q(\lambda_i), \qquad
        q = P\, w_\lambda\, \ell(\lambda_i)\, A(\lambda_i),

    a node with :math:`q \le 0` or without a cone is left out. The bounds of
    step 8 are :func:`wide_pair_bound` and :func:`narrow_pair_bound`.

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    cap_nodes, cap_weights : arrays
        The cap quadrature (:func:`spread_cone_cap_mean`).
    breaks : array
        Work space for the breaks of the interval.
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Charge, bins and skipped bounds, changed in place.

    Returns
    -------
    int
        1 when the pair was evaluated, 0 when the cone misses the cap or the
        pair was skipped by its bound. Against a numpy version of the
        formula in ``test_spread_ring_against_numpy``.

    Example
    -------
    A narrow spread, :math:`\kappa = 10^5` (:math:`\sigma = 0.0032` rad), with the
    narrow cap rule; the pair and the water are those of
    :func:`spread_pair_in_sub_bands`. Its charge is close to the sharp ring of
    :func:`lighthit._direct_ring_numba.sharp_pair`:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Clock, Pair, Piece, Sums, pair_prefactor
    >>> from lighthit._direct_ring_numba import sharp_pair
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(tables.radius_m / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha_rad=alpha, rho_rad=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=tables.radius_m))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.0032, kappa=100000.0,
    ...               peak_density=spread_peak_density(kappa=100000.0, sigma=0.0032, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> numerics = ring_numerics(RingConfig())
    >>> spread_pair_per_wavelength(pair=pair, piece=piece, cap_nodes=numerics.narrow_cap_nodes,
    ...                            cap_weights=numerics.narrow_cap_weights, tables=tables, clock=clock,
    ...                            numerics=numerics, breaks=np.empty(len(tables.knots_nm) + 6), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.008345
    """
    om = pair.om
    y = piece.sigma_rad / pair.rho_rad
    wide = is_wide_spread(sigma_rad=piece.sigma_rad, y=y, numerics=numerics, tables=tables)
    # 4. the interval of the wavelengths that reach the cap
    if wide:
        interval = wide_interval(piece=piece, tables=tables)
    else:
        interval = narrow_interval(pair=pair, piece=piece, tables=tables, numerics=numerics)
    if interval.high_nm <= interval.low_nm:
        return 0
    # 8. bound of the pair
    if numerics.pair_tolerance_pe > 0.0:
        if wide:
            bound = wide_pair_bound(pair=pair, piece=piece, tables=tables, interval=interval)
        else:
            bound = narrow_pair_bound(pair=pair, piece=piece, tables=tables, numerics=numerics, interval=interval)
        if bound < numerics.pair_tolerance_pe:
            sums.skipped[om] += bound
            return 0
    # 4. the breaks of the interval: its ends, the edges of the sharp chord and the knots
    n_breaks = append_break(breaks, 0, interval.low_nm)
    if not wide:
        n_breaks = append_chord_edge_breaks(breaks=breaks, n_breaks=n_breaks, pair=pair, piece=piece, tables=tables,
                                            interval=interval)
    n_breaks = append_knot_breaks(breaks=breaks, n_breaks=n_breaks, tables=tables, interval=interval)
    n_breaks = append_break(breaks, n_breaks, interval.high_nm)
    sort_in_place(breaks, n_breaks)
    # 5. the integral over the segments between the breaks
    last_interval = len(tables.n_phase) - 2
    n_nodes = len(numerics.spread_nodes) if wide else len(numerics.end_nodes)
    total = 0.0
    for segment in range(n_breaks - 1):
        low_nm = breaks[segment]
        span_nm = breaks[segment + 1] - low_nm
        if span_nm <= 0.0:
            continue
        for k in range(n_nodes):
            node = segment_node(wide=wide, k=k, low_nm=low_nm, span_nm=span_nm, numerics=numerics)
            i, u = grid_position(lambda_nm=node.lambda_nm, lambda0_nm=tables.lambda0_nm, step_nm=tables.step_nm,
                                 last=last_interval)
            # 6. 7. the charge of the node and its arrival time
            at_node = node_light(pair=pair, piece=piece, tables=tables, cap_nodes=cap_nodes,
                                 cap_weights=cap_weights, wide=wide, i=i, u=u, lambda_nm=node.lambda_nm,
                                 weight_nm=node.weight)
            if not at_node.radiates:
                continue
            total += at_node.light
            add_to_bins(bins=sums.bins, j=om, light=at_node.light, t_emit_ns=piece.t_emit_ns, r_m=pair.r_m,
                        group_speed=at_node.group_speed_m_per_ns, radius_m=tables.radius_m, clock=clock)
    sums.charge[om] += total
    return 1


@njit(cache=True, nogil=True, inline="always")
def cap_quadrature(y: float, numerics: Numerics) -> CapQuadrature:
    r"""The nodes and weights of the cap rule for :math:`y = \sigma/\rho` (step 7).

    ``narrow_cap`` below ``cap_mid_y``, ``mid_cap`` below ``spread_switch``,
    ``wide_cap`` (the centre alone, no nodes) above: the wider the spread, the
    flatter the density over the cap and the fewer nodes it needs.

    Parameters
    ----------
    y : float
        :math:`\sigma/\rho`.
    numerics : Numerics
        The node sets.

    Returns
    -------
    CapQuadrature

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, ring_numerics
    >>> numerics = ring_numerics(RingConfig())
    >>> len(cap_quadrature.py_func(1e9, numerics).nodes)
    0
    """
    if y >= numerics.spread_switch:
        return CapQuadrature(nodes=numerics.wide_cap_nodes, weights=numerics.wide_cap_weights)
    if y >= numerics.cap_mid_y:
        return CapQuadrature(nodes=numerics.mid_cap_nodes, weights=numerics.mid_cap_weights)
    return CapQuadrature(nodes=numerics.narrow_cap_nodes, weights=numerics.narrow_cap_weights)


@njit(cache=True, nogil=True, inline="always")
def spread_pair(pair: Pair, piece: Piece, tables: Tables, clock: Clock, numerics: Numerics, breaks: np.ndarray,
                sums: Sums) -> int:
    r"""One piece of a spread step at one OM (step 7).

    The cap quadrature for :math:`y = \sigma/\rho` (:func:`cap_quadrature`).
    Then :func:`spread_pair_in_sub_bands` when the spread is wide
    (:func:`is_wide_spread`) and the whole band radiates
    (:math:`\beta n_{min} > 1`), else :func:`spread_pair_per_wavelength`.

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    breaks : array
        Work space for the breaks of the interval.
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Charge, bins and skipped bounds, changed in place.

    Returns
    -------
    int
        1 when the pair was evaluated, 0 when the cone misses the cap or the
        pair was skipped by its bound. Against a numpy version of the
        formula in ``test_spread_ring_against_numpy``.

    Example
    -------
    The wide spread of :func:`spread_pair_in_sub_bands`:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Clock, Pair, Piece, Sums, pair_prefactor
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(tables.radius_m / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha_rad=alpha, rho_rad=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=tables.radius_m))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.05, kappa=400.0,
    ...               peak_density=spread_peak_density(kappa=400.0, sigma=0.05, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> spread_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=ring_numerics(RingConfig()),
    ...             breaks=np.empty(len(tables.knots_nm) + 6), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.0023
    """
    y = piece.sigma_rad / pair.rho_rad
    cap = cap_quadrature(y=y, numerics=numerics)
    whole_band_radiates = piece.beta * tables.n_phase_min > 1.0
    if is_wide_spread(sigma_rad=piece.sigma_rad, y=y, numerics=numerics, tables=tables) and whole_band_radiates:
        return spread_pair_in_sub_bands(pair=pair, piece=piece, cap_nodes=cap.nodes, cap_weights=cap.weights,
                                        tables=tables, clock=clock, numerics=numerics, sums=sums)
    return spread_pair_per_wavelength(pair=pair, piece=piece, cap_nodes=cap.nodes, cap_weights=cap.weights,
                                      tables=tables, clock=clock, numerics=numerics, breaks=breaks, sums=sums)
