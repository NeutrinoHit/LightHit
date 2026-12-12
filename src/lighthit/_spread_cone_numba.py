r"""The cone of a spread direction (step 7 of :mod:`lighthit.direct_ring`).

A Geant4 step carries the spread of the particle direction inside it, a
von Mises-Fisher distribution vMF(:math:`\kappa`) about the chord. This module
holds the photon density of such a cone, its mean over the cap of an OM
sphere, the chord smeared across the cone (narrow spread), the light of a
pair wavelength by wavelength or in sub-bands of the spectrum (wide spread),
and the bounds of step 8 for a spread step. The derivations are in the
docstring of :mod:`lighthit.direct_ring`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from .constants import C_VACUUM_M_PER_NS
from ._ring_light_numba import (GRAZING_MARGIN_RAD, SMALLEST_BOUND_ANGLE_RAD, add_to_bins, cap_solid_angle,
                                distance_table, end_piece_node, grid_position, inner_piece_node, interpolate,
                                light_per_nm, sort_in_place, wavelength_of_phase_index)

if TYPE_CHECKING:
    from ._direct_ring_numba import Numerics, Tables
    from ._ring_light_numba import Clock, Pair, Piece, Sums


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
#: :func:`bessel_i0_scaled`: terms of the asymptotic series after the first
#: (within 4.1e-11 of ``scipy.special.i0e`` just above the limit; ``test_bessel_i0_scaled``).
BESSEL_ASYMPTOTIC_TERMS = 11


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
        m = 1
        while True:
            term *= quarter_z2 / (m * m)
            total += term
            if term < BESSEL_SERIES_RTOL * total:
                break
            m += 1
        return total * np.exp(-z)
    term = 1.0
    total = 1.0
    for m in range(1, BESSEL_ASYMPTOTIC_TERMS + 1):
        term *= (2.0 * m - 1.0) * (2.0 * m - 1.0) / (8.0 * m * z)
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
    z = kappa * np.sin(alpha) * np.sin(theta)
    return vmf_normalisation(kappa) * np.exp(-kappa * (1.0 - np.cos(alpha - theta))) * bessel_i0_scaled(z)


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
        \cos\psi_{ib} = \cos\alpha\cos a_i + \sin\alpha\sin a_i\cos\varphi_b .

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
    cos_alpha, sin_alpha = np.cos(alpha), np.sin(alpha)
    total = 0.0
    for i in range(m):
        a = rho * np.sqrt(0.5 * (cap_nodes[i] + 1.0))
        cos_a, sin_a = np.cos(a), np.sin(a)
        for azimuth in range(2 * m):
            phi = 2.0 * np.pi * (azimuth + 0.5) / (2 * m)
            cos_psi = min(max(cos_alpha * cos_a + sin_alpha * sin_a * np.cos(phi), -1.0), 1.0)
            total += 0.5 * cap_weights[i] / (2 * m) * spread_cone_density(kappa, np.arccos(cos_psi), theta)
    return total


@njit(cache=True, nogil=True, inline="always")
def smeared_chord(table: np.ndarray, y0: float, log_step: float, x_over_sigmas: float, x: float, y: float) -> float:
    r"""Chord of the unit cap through a cone spread across it by a Gaussian (step 7, narrow).

    :math:`c(x, y) = \int_{-1}^{1}\sqrt{1 - t^2}\, N(t - x; y)\, dt`,
    bilinear in the table of :func:`lighthit.direct_ring.band_table`
    (:math:`\ln y` between rows, :math:`|x|` along a row); the sharp chord
    :math:`\sqrt{1 - x^2}` below the first row, 0 beyond the end of a row.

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
    i = min(int(row_position), rows - 2)
    u = min(row_position - i, 1.0)
    out = 0.0
    for k in range(2):
        y_row = y0 * np.exp((i + k) * log_step)
        column_position = x / (1.0 + x_over_sigmas * y_row) * (columns - 1)
        m = int(column_position)
        if m >= columns - 1:
            continue
        v = column_position - m
        value = table[i + k, m] + v * (table[i + k, m + 1] - table[i + k, m])
        out += value * (u if k == 1 else 1.0 - u)
    return out


@njit(cache=True, nogil=True, inline="always")
def cap_light(r_m: float, radius_m: float, sub_light: np.ndarray, dr_m: float) -> float:
    r""":math:`\Omega(r)/(\pi R^2)` times the light of all sub-bands at :math:`r`
    (last row of ``sub_light``): the part of a pair's bound that depends on
    :math:`r` alone; it decreases with :math:`r` (step 8).

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    sub_light : (K + 1, M) array
        :math:`L_{0k}(r)` with the sum in the last row.
    dr_m : float
        :math:`\Delta r`, m.

    Returns
    -------
    float
        1/(m^2 nm).

    Example
    -------
    >>> light = cap_light(r_m=10.0, radius_m=0.2, sub_light=np.ones((2, 100)), dr_m=1.0)
    >>> round(light * 10.0 ** 2, 4)
    1.0001
    """
    return (cap_solid_angle(r_m, radius_m) / (np.pi * radius_m * radius_m)
            * distance_table(table=sub_light, dr_m=dr_m, r_m=r_m, row=sub_light.shape[0] - 1))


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
        ``spread_peak_margin``.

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
    sub_light : (K + 1, M) array
        :math:`L_{0k}(r)` with the sum in the last row.
    dr_m : float
        :math:`\Delta r`, m.
    pair_tolerance_pe : float

    Returns
    -------
    float
        The distance, m.

    Example
    -------
    With :math:`L = 1` everywhere the bound is ``scale`` :math:`\Omega/(\pi R^2) \approx` ``scale``
    :math:`/r^2`, which reaches 1e-8 at :math:`r = 100` m:

    >>> reach = reach_of_spread_step(scale=1e-4, radius_m=0.2, sub_light=np.ones((2, 1001)), dr_m=1.0,
    ...                              pair_tolerance_pe=1e-8)
    >>> 100.0 < reach < 101.0
    True
    """
    low, high = radius_m, dr_m * (sub_light.shape[1] - 1)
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
# Steps 4-8 of one pair (piece, OM) of a spread step
# ---------------------------------------------------------------------------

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
    :math:`t_e + r/v_{g,k}`.

    Bound (step 8): :math:`e^{-z} I_0(z) \le 1`, so on a cone at the angle
    :math:`\gamma` from the cap :math:`p \le p(0)\, e^{-\kappa(1 - \cos\gamma)}`.
    The code takes :math:`\gamma = \max(|\alpha - \theta_c| - \rho,\ 0)`,
    :math:`\theta_c` the middle of the band :math:`[\theta_{low}, \theta_{high}]`:
    the angle from the cap to the middle cone. The result is capped at the
    peak density of the piece. For an OM outside the band the cones of the
    nearer half lie up to :math:`(\theta_{high} - \theta_{low})/2` closer to the
    cap and carry more light, so near the band edges this is an estimate and
    no strict upper bound; it bounds the charge when :math:`\kappa` changes
    :math:`e^{-\kappa(1 - \cos\gamma)}` little across half the band.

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
    middle cap rule (:math:`y = \sigma/\rho` = 2.3):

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
    j, r_m, alpha, rho, prefactor = pair
    beta, kappa = piece.beta, piece.kappa
    sub_n, sub_light0 = tables.sub_band_n_phase, tables.sub_band_light0
    sub_light2, dr_m = tables.sub_band_light2, tables.sub_band_dr_m
    light_all = distance_table(table=sub_light0, dr_m=dr_m, r_m=r_m, row=sub_light0.shape[0] - 1)
    theta_low = np.arccos(1.0 / (beta * sub_n[0]))
    theta_high = np.arccos(1.0 / (beta * sub_n[len(sub_n) - 1]))
    # 8. bound of the pair; gap is the angle from the cap to the middle cone of the band
    if numerics.pair_tolerance_pe > 0.0:
        gap = max(max(theta_low, theta_high) - alpha, alpha - min(theta_low, theta_high), 0.0)
        gap = max(gap - rho - 0.5 * abs(theta_high - theta_low), 0.0)
        p_up = min(vmf_normalisation(kappa) * np.exp(-kappa * (1.0 - np.cos(gap))), piece.peak_density)
        bound = prefactor * np.pi * np.pi * rho * rho * p_up * piece.w0 * light_all
        if bound < numerics.pair_tolerance_pe:
            sums.skipped[j] += bound
            return 0
    # 7. one angular factor for the whole band when the spread is much wider than it
    shared = piece.sigma_rad > numerics.spread_shared_ratio * abs(theta_high - theta_low)
    if shared:
        p_shared = spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=0.5 * (theta_low + theta_high), rho=rho,
                                        cap_nodes=cap_nodes, cap_weights=cap_weights)
    total = 0.0
    for k in range(len(sub_n)):
        if shared:
            p_mean = p_shared
        else:
            cos_theta = 1.0 / (beta * sub_n[k])
            p_mean = spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=np.arccos(cos_theta), rho=rho,
                                          cap_nodes=cap_nodes, cap_weights=cap_weights)
        light = prefactor * np.pi * np.pi * rho * rho * p_mean * (
            piece.w0 * distance_table(table=sub_light0, dr_m=dr_m, r_m=r_m, row=k)
            + piece.w2 * distance_table(table=sub_light2, dr_m=dr_m, r_m=r_m, row=k))
        if light <= 0.0:
            continue
        total += light
        # 6. arrival time of the sub-band
        add_to_bins(bins=sums.bins, j=j, light=light, t_emit_ns=piece.t_emit_ns, r_m=r_m,
                    group_speed=tables.sub_band_group_speed[k], radius_m=tables.radius_m, clock=clock)
    sums.charge[j] += total
    return 1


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
      ``spread_sigmas`` :math:`\sigma` on both sides and cut at the edges
      :math:`\alpha \pm \rho` of the sharp chord and at the knots; every piece
      uses :func:`end_piece_node`.
    * Wide spread of a slow step (:math:`\beta n_{min} \le 1`: only the
      wavelengths with :math:`n(\lambda) > 1/\beta` radiate): the angular
      factor :math:`\pi^2\rho^2\, \bar p(\theta(\lambda))`
      (:func:`spread_cone_cap_mean`) from :math:`\lambda_0` to the wavelength
      of :math:`n = 1/\beta`, plain Gauss-Legendre (``spread_nodes``) between
      the knots.

    Bounds (step 8) as in :func:`sharp_pair`, with the widened interval, or
    with the peak density for the wide case.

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
    narrow cap rule; its charge is close to the sharp ring of :func:`sharp_pair`:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import Clock, Pair, Piece, Sums, pair_prefactor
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
    j, r_m, alpha, rho, prefactor = pair
    beta, sigma = piece.beta, piece.sigma_rad
    n_table, lambda0, step_nm, knots = tables.n_phase, tables.lambda0_nm, tables.step_nm, tables.knots_nm
    last = len(n_table) - 2
    y = sigma / rho
    wide = sigma > numerics.band_sigma_rad or y >= tables.chord_y_max
    # 4. the interval and its breaks; 8. bound of the pair
    if wide:
        lambda_a = lambda0
        lambda_b = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm, n=1.0 / beta)
        if lambda_b <= lambda_a:
            return 0
        if numerics.pair_tolerance_pe > 0.0:
            bound = (prefactor * np.pi * np.pi * rho * rho * piece.peak_density * piece.w0
                     * tables.efficiency_over_lambda2_max * np.exp(-tables.mu_min_per_m * r_m) * (lambda_b - lambda_a))
            if bound < numerics.pair_tolerance_pe:
                sums.skipped[j] += bound
                return 0
        n_breaks = 0
        breaks[n_breaks] = lambda_a
        n_breaks += 1
    else:
        alpha_high = min(alpha + rho + numerics.spread_sigmas * sigma, 0.5 * np.pi - GRAZING_MARGIN_RAD)
        alpha_low = max(alpha - rho - numerics.spread_sigmas * sigma, 0.0)
        lambda_a = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm,
                                             n=1.0 / (beta * np.cos(alpha_high)))
        lambda_b = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm,
                                             n=1.0 / (beta * np.cos(alpha_low)))
        if lambda_b <= lambda_a:
            return 0
        if numerics.pair_tolerance_pe > 0.0:
            bound = (prefactor * rho * piece.w0 * tables.efficiency_over_lambda2_max
                     * np.exp(-tables.mu_min_per_m * r_m) / np.sin(max(alpha_low, SMALLEST_BOUND_ANGLE_RAD)) * (lambda_b - lambda_a))
            if bound < numerics.pair_tolerance_pe:
                sums.skipped[j] += bound
                return 0
        n_breaks = 0
        breaks[n_breaks] = lambda_a
        n_breaks += 1
        for edge in (alpha - rho, alpha + rho):          # the edges of the sharp chord
            if 0.0 < edge < 0.5 * np.pi:
                lambda_edge = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm,
                                                        n=1.0 / (beta * np.cos(edge)))
                if lambda_a < lambda_edge < lambda_b:
                    breaks[n_breaks] = lambda_edge
                    n_breaks += 1
    for k in range(len(knots)):
        if lambda_a < knots[k] < lambda_b:
            breaks[n_breaks] = knots[k]
            n_breaks += 1
    breaks[n_breaks] = lambda_b
    n_breaks += 1
    sort_in_place(breaks, n_breaks)
    # 5. the integral over the pieces between the breaks
    total = 0.0
    for piece_of_interval in range(n_breaks - 1):
        low, high = breaks[piece_of_interval], breaks[piece_of_interval + 1]
        span = high - low
        if span <= 0.0:
            continue
        nodes = len(numerics.spread_nodes) if wide else len(numerics.end_nodes)
        for k in range(nodes):
            if wide:
                lambda_nm, weight = inner_piece_node(low_nm=low, span_nm=span, x=numerics.spread_nodes[k],
                                                     weight=numerics.spread_weights[k])
            else:
                lambda_nm, weight = end_piece_node(low_nm=low, span_nm=span, x=numerics.end_nodes[k],
                                                   weight=numerics.end_weights[k])
            i, u = grid_position(lambda_nm=lambda_nm, lambda0_nm=lambda0, step_nm=step_nm, last=last)
            n = interpolate(n_table, i, u)
            cos_theta = 1.0 / (beta * n)
            if cos_theta >= 1.0:
                continue
            theta = np.arccos(cos_theta)
            # 7. the angular factor: cap mean of the spread cone, or the smeared chord
            if wide:
                angular = np.pi * np.pi * rho * rho * spread_cone_cap_mean(
                    kappa=piece.kappa, alpha=alpha, theta=theta, rho=rho, cap_nodes=cap_nodes,
                    cap_weights=cap_weights)
            else:
                angular = rho * smeared_chord(table=tables.chord, y0=tables.chord_y0, log_step=tables.chord_log_step,
                                              x_over_sigmas=tables.chord_x_over_sigmas, x=(theta - alpha) / rho, y=y) \
                    / np.sqrt(1.0 - cos_theta * cos_theta)
            if angular <= 0.0:
                continue
            light = (light_per_nm(w0=piece.w0, w2=piece.w2, n=n, lambda_nm=lambda_nm,
                                  efficiency_g=interpolate(tables.efficiency_g, i, u),
                                  mu_per_m=interpolate(tables.mu_per_m, i, u), r_m=r_m)
                     * angular * weight * prefactor)
            total += light
            # 6. arrival time
            add_to_bins(bins=sums.bins, j=j, light=light, t_emit_ns=piece.t_emit_ns, r_m=r_m,
                        group_speed=C_VACUUM_M_PER_NS / interpolate(tables.n_group, i, u), radius_m=tables.radius_m,
                        clock=clock)
    sums.charge[j] += total
    return 1


@njit(cache=True, nogil=True, inline="always")
def spread_pair(pair: Pair, piece: Piece, tables: Tables, clock: Clock, numerics: Numerics, breaks: np.ndarray,
                sums: Sums) -> int:
    r"""One piece of a spread step at one OM (step 7).

    The cap quadrature for :math:`y = \sigma/\rho`: ``narrow_cap`` below
    ``cap_mid_y``, ``mid_cap`` below ``spread_switch``, ``wide_cap`` (the
    centre alone) above. Then :func:`spread_pair_in_sub_bands` when the
    spread is wide and the whole band radiates, else
    :func:`spread_pair_per_wavelength`.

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
    if y >= numerics.spread_switch:
        cap_nodes, cap_weights = numerics.wide_cap_nodes, numerics.wide_cap_weights
    elif y >= numerics.cap_mid_y:
        cap_nodes, cap_weights = numerics.mid_cap_nodes, numerics.mid_cap_weights
    else:
        cap_nodes, cap_weights = numerics.narrow_cap_nodes, numerics.narrow_cap_weights
    if (piece.sigma_rad > numerics.band_sigma_rad or y >= tables.chord_y_max) and piece.beta * tables.n_phase_min > 1.0:
        return spread_pair_in_sub_bands(pair=pair, piece=piece, cap_nodes=cap_nodes, cap_weights=cap_weights,
                                        tables=tables, clock=clock, numerics=numerics, sums=sums)
    return spread_pair_per_wavelength(pair=pair, piece=piece, cap_nodes=cap_nodes, cap_weights=cap_weights,
                                      tables=tables, clock=clock, numerics=numerics, breaks=breaks, sums=sums)
