r"""Numba kernel of the direct ring: the loops over steps, OMs and wavelengths.

The method, the notation and the derivations are in the docstring of
:mod:`lighthit.direct_ring`; every function here names the step of that
method it computes and repeats its formula. The kernel :func:`order0` takes
four named tuples:

* :class:`Steps`: the light elements and their direction spread;
* :class:`Tables`: medium, OM, chord, sub-band and string tables of one
  transport kernel (:func:`lighthit.direct_ring.ring_tables`);
* :class:`Clock`: the time origin of every OM and the uniform bins;
* :class:`Numerics`: the quadrature nodes and the numbers of
  :class:`lighthit.direct_ring.RingConfig` (:func:`lighthit.direct_ring.ring_numerics`).

Agreement with other code
-------------------------
``tests/test_direct_ring.py`` holds a plain numpy version of every formula of
this file and compares them. The light sink of lighthit-g4
(``cpp/light_sink.cpp``) computes the same ring in C++ while Geant4 makes the
steps; lighthit-g4's test
``tests/test_light.py::test_sink_equals_lighthit_and_does_not_depend_on_threads_or_blocks``
compares it with :func:`lighthit.streamed.stream_elements`, which calls
:func:`order0`, to a relative 1e-11.

Bit for bit
-----------
The order of the floating-point operations is that of the measured route
(the golden outputs of the rewrite): sums run in the same order and products
keep their grouping. The steps are cut into ``Numerics.chunks`` fixed parts
summed in order, so the result does not depend on the number of threads.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from .constants import C_VACUUM_M_PER_NS


# ---------------------------------------------------------------------------
# Inputs and the result of the kernel
# ---------------------------------------------------------------------------

class Steps(NamedTuple):
    r"""Light elements for the kernel, one row per element (``N`` of them).

    The photon yield of an element per nanometre of wavelength is
    :math:`(c_0 + c_2/n(\lambda)^2)/\lambda^2`
    (:class:`lighthit.sources.SpectralLightElements`).
    """
    start_m: np.ndarray        #: start point, (N, 3), m
    direction: np.ndarray      #: unit direction :math:`\hat d`, (N, 3)
    length_m: np.ndarray       #: length :math:`L`, (N,), m
    c0: np.ndarray             #: light coefficient :math:`c_0`, (N,), nm
    c2: np.ndarray             #: light coefficient :math:`c_2`, (N,), nm
    beta: np.ndarray           #: effective velocity :math:`\beta`, (N,)
    start_ns: np.ndarray       #: time at the start, (N,), ns
    end_ns: np.ndarray         #: time at the end, (N,), ns
    sigma_rad: np.ndarray      #: transverse spread :math:`\sigma` of the direction, 0 when sharp, (N,), rad
    kappa: np.ndarray          #: vMF concentration :math:`\kappa` of the direction, 0 when sharp, (N,)


class Tables(NamedTuple):
    r"""Tables of one transport kernel (:func:`lighthit.direct_ring.ring_tables`).

    The field names are the keys of the light-sink plan of lighthit-g4
    (:attr:`lighthit.streamed.StreamPlan.arrays`, read by name by the C++
    sink), so they stay short. The wavelength grid is
    :math:`\lambda_i = \lambda_0 + i\,\Delta\lambda`.
    """
    pos: np.ndarray        #: OM centres :math:`\mathbf{y}_j`, (J, 3), m
    ori: np.ndarray        #: OM orientations (unit vectors), (J, 3)
    area: np.ndarray       #: OM effective areas :math:`A_j`, (J,), m^2
    R: float               #: radius :math:`R` of the OM spheres, m
    n: np.ndarray          #: phase index :math:`n(\lambda_i)`, decreasing
    ng: np.ndarray         #: group index :math:`n_g(\lambda_i)`
    mu: np.ndarray         #: attenuation :math:`\mu_t = \mu_a + \mu_s`, 1/m
    eg: np.ndarray         #: OM efficiency times the entry factor, :math:`\varepsilon\, g(\mu_t R)`
    lam0: float            #: first wavelength :math:`\lambda_0`, nm
    dlam: float            #: grid step :math:`\Delta\lambda`, nm
    knots: np.ndarray      #: knots of the medium and efficiency tables inside the grid, nm
    acc: np.ndarray        #: acceptance :math:`a(c)` on a uniform grid of :math:`c \in [-1, 1]`
    n_max: float           #: largest phase index
    n_min: float           #: smallest phase index
    spec_max: float        #: largest :math:`\varepsilon g/\lambda^2`, 1/nm^2
    mu_min: float          #: smallest :math:`\mu_t`, 1/m
    band: np.ndarray       #: chord table :math:`c(x, y)` (:func:`lighthit.direct_ring.band_table`)
    band_y0: float         #: :math:`y` of its first row
    band_dly: float        #: step of :math:`\ln y` between its rows
    band_xo: float         #: its columns run over :math:`|x| \in [0, 1 + x_o y]`, this is :math:`x_o`
    band_y1: float         #: :math:`y` of its last row
    sub_n: np.ndarray      #: light-weighted phase index of each sub-band, (K,)
    sub_vg: np.ndarray     #: light-weighted group speed of each sub-band, (K,), m/ns
    #: :math:`L_{0k}(r) = \int_k \varepsilon g e^{-\mu_t r}/\lambda^2 d\lambda` on
    #: :math:`r = m\,\Delta r`, (K + 1, M), the last row the sum over the sub-bands
    sub_ln0: np.ndarray
    sub_ln2: np.ndarray    #: :math:`L_{2k}(r)`, the same with :math:`1/n^2` inside, (K, M)
    sub_dr: float          #: :math:`\Delta r`, m
    s_cx: np.ndarray       #: x of the line of each string, (S,), m
    s_cy: np.ndarray       #: y of the line of each string, (S,), m
    s_dev: np.ndarray      #: largest horizontal offset of an OM from its string line, (S,), m
    s_start: np.ndarray    #: first entry of each string in ``om_order``, (S,)
    s_count: np.ndarray    #: number of OMs of each string, (S,)
    om_order: np.ndarray   #: OM indices string by string, by height
    om_z: np.ndarray       #: heights of the OMs in ``om_order``, m


class Clock(NamedTuple):
    """Time origin of every OM and the uniform time bins."""
    origin_ns: np.ndarray   #: time origin of every OM, (J,), ns
    first_edge_ns: float    #: first bin edge relative to the origin, ns
    bin_width_ns: float     #: width of a bin, ns
    bins: int               #: number of bins


class Numerics(NamedTuple):
    """Quadrature nodes and numbers of :class:`lighthit.direct_ring.RingConfig`.

    Nodes and weights are Gauss-Legendre on :math:`[-1, 1]`.
    """
    end_nodes: np.ndarray            #: nodes of the two end pieces of the wavelength interval
    end_weights: np.ndarray
    inner_nodes: np.ndarray          #: nodes of the inner pieces
    inner_weights: np.ndarray
    piece_m: float                   #: longest piece of a step, m
    pair_tolerance_pe: float         #: pairs whose bound is below it are skipped, pe
    spread_switch: float             #: :math:`y = \sigma/\rho` from which the cap centre alone is used
    spread_sigmas: float             #: widening of the cone band for a spread direction, in :math:`\sigma`
    spread_nodes: np.ndarray         #: nodes of the wavelength pieces of a partial band
    spread_weights: np.ndarray
    band_sigma_rad: float            #: widest :math:`\sigma` of the narrow (chord-table) case, rad
    wide_cap_nodes: np.ndarray       #: cap nodes in :math:`u = a^2/\rho^2` for :math:`y \ge` ``spread_switch``
    wide_cap_weights: np.ndarray
    mid_cap_nodes: np.ndarray        #: cap nodes for ``cap_mid_y`` :math:`\le y <` ``spread_switch``
    mid_cap_weights: np.ndarray
    narrow_cap_nodes: np.ndarray     #: cap nodes for :math:`y <` ``cap_mid_y``
    narrow_cap_weights: np.ndarray
    spread_peak_margin: float        #: factor on the sampled peak of the spread cone
    spread_shared_ratio: float       #: one angular factor for all sub-bands above this :math:`\sigma`/band
    cap_mid_y: float
    chunks: int                      #: fixed parts of the step range, summed in order


class RingSums(NamedTuple):
    """What :func:`order0` returns."""
    charge_pe: np.ndarray         #: charge of every OM, (J,), pe
    bins_pe: np.ndarray           #: the charge in the time bins, (J, bins), pe
    skipped_bound_pe: np.ndarray  #: sum of the bounds of the skipped pairs of every OM, (J,), pe
    pairs: int                    #: pairs (piece, OM) evaluated
    om_tests: int                 #: candidate OMs tested


class Piece(NamedTuple):
    """One piece of a step: a point emitter (step 1)."""
    beta: float              #: velocity of the step
    theta_min: float         #: smallest cone angle of the step (sharp: at the smallest index)
    sigma_rad: float         #: transverse spread of the direction, 0 when sharp, rad
    kappa: float             #: vMF concentration, 0 when sharp
    peak_density: float      #: upper bound of the spread-cone density (step 8), 0 when sharp
    w0: float                #: light coefficient :math:`w_0 = c_0/N_p`, nm
    w2: float                #: light coefficient :math:`w_2 = c_2/N_p`, nm
    t_emit_ns: float         #: emission time, ns


class Pair(NamedTuple):
    """A piece and one OM (step 3)."""
    om: int                  #: index :math:`j` of the OM
    r_m: float               #: distance :math:`r` from the piece to the OM centre, m
    alpha: float             #: angle :math:`\alpha` between the step and the line to the centre, rad
    rho: float               #: angular radius :math:`\rho = \arcsin(R/r)` of the sphere, rad
    prefactor: float         #: :math:`A\, a\, \Omega/(\pi R^2\, \pi^2\rho^2)` (:func:`pair_prefactor`)


class Sums(NamedTuple):
    """Arrays the pairs add to."""
    charge: np.ndarray       #: charge of every OM, (J,), pe
    bins: np.ndarray         #: charge in the time bins, (J, bins), pe
    skipped: np.ndarray      #: bounds of the skipped pairs, (J,), pe


class Counts(NamedTuple):
    """Work done on a range of steps (:func:`ring_of_steps`)."""
    pairs: int               #: pairs (piece, OM) evaluated
    om_tests: int            #: candidate OMs tested


class GridPosition(NamedTuple):
    r"""A wavelength on the grid, :math:`\lambda = \lambda_0 + (i + u)\Delta\lambda`."""
    cell: int                #: :math:`i`
    fraction: float          #: :math:`u \in [0, 1]`


class Node(NamedTuple):
    """A node of the wavelength quadrature (step 5)."""
    lambda_nm: float         #: wavelength, nm
    weight: float            #: weight, nm


class NodeLight(NamedTuple):
    """The sharp ring at one wavelength (:func:`sharp_ring_light`)."""
    crosses: bool            #: the cone of this wavelength crosses the cap
    light: float             #: the integrand without the prefactor, photons per nm
    group_speed: float       #: :math:`v_g = c/n_g`, m/ns


# ---------------------------------------------------------------------------
# Numbers of the kernel
# ---------------------------------------------------------------------------

#: Where the direction density of a spread cone is sampled for its peak, in
#: spread sigmas about the cone (step 8; the margin is checked by
#: ``test_sampled_peak_of_the_spread_cone_is_within_the_margin``).
PEAK_SAMPLES_SIGMA = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
#: Margin of the height search on a string, m: a string closer than its offset
#: plus R plus this margin is taken whole, and the height intervals are widened
#: by it. It changes only how many OMs are tested; each is tested exactly.
STRING_MARGIN_M = 1.0
#: Below this :math:`|A|` the height equation :math:`A z^2 + B z + C = 0` is linear.
LINEAR_EQUATION_A = 1e-14
#: The cone angle is kept this far below :math:`\pi/2`, rad (grazing cones:
#: :math:`\cos\theta = 1/(\beta n) > 0` never reaches 0).
GRAZING_MARGIN_RAD = 1e-9
#: An emission point closer to an OM centre than this many radii is inside the
#: sphere (near field); it gives no direct light to that OM.
INSIDE_SPHERE_RATIO = 1.0001
#: Smallest cone angle in the bound of a pair, rad (keeps :math:`1/\sin\theta` finite).
SMALLEST_BOUND_ANGLE_RAD = 1e-3
#: :func:`bessel_i0_scaled`: power series up to this argument, the asymptotic series above.
BESSEL_SERIES_LIMIT = 15.0
#: :func:`bessel_i0_scaled`: the power series stops when a term is below this
#: fraction of the sum (below the float64 resolution).
BESSEL_SERIES_RTOL = 1e-17
#: :func:`bessel_i0_scaled`: terms of the asymptotic series after the first
#: (within 4.1e-11 of ``scipy.special.i0e`` just above the limit; ``test_bessel_i0_scaled``).
BESSEL_ASYMPTOTIC_TERMS = 11


# ---------------------------------------------------------------------------
# Tables and small formulas
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def wavelength_of_phase_index(n_table, lambda0_nm, step_nm, n):
    r"""Wavelength where the decreasing phase index of the table equals ``n`` (step 4).

    Inverse of the linear interpolation of :math:`n(\lambda_i)` on
    :math:`\lambda_i = \lambda_0 + i\,\Delta\lambda`, found by bisection.

    Parameters
    ----------
    n_table : (I,) array
        :math:`n(\lambda_i)`, decreasing.
    lambda0_nm, step_nm : float
        :math:`\lambda_0` and :math:`\Delta\lambda`, nm.
    n : float
        The phase index sought.

    Returns
    -------
    float
        :math:`\lambda`, nm; clipped to the ends of the table.

    Example
    -------
    >>> round(wavelength_of_phase_index(n_table=np.array([1.35, 1.34, 1.33]), lambda0_nm=350.0,
    ...                                  step_nm=10.0, n=1.345), 9)
    355.0
    """
    if n >= n_table[0]:
        return lambda0_nm
    last = len(n_table) - 1
    if n <= n_table[last]:
        return lambda0_nm + last * step_nm
    low, high = 0, last
    while high - low > 1:
        middle = (low + high) >> 1
        if n_table[middle] > n:
            low = middle
        else:
            high = middle
    return lambda0_nm + (low + (n_table[low] - n) / (n_table[low] - n_table[high])) * step_nm


@njit(cache=True, nogil=True, inline="always")
def grid_position(lambda_nm, lambda0_nm, step_nm, last):
    r"""Cell and fraction of a wavelength on the grid: :math:`\lambda = \lambda_0 + (i + u)\Delta\lambda`.

    Parameters
    ----------
    lambda_nm, lambda0_nm, step_nm : float
        :math:`\lambda`, :math:`\lambda_0`, :math:`\Delta\lambda`, nm.
    last : int
        Largest cell :math:`i` (the number of grid points minus 2).

    Returns
    -------
    GridPosition
        :math:`i` and :math:`u`.

    Example
    -------
    >>> grid_position(lambda_nm=353.5, lambda0_nm=350.0, step_nm=1.0, last=8)
    GridPosition(cell=3, fraction=0.5)
    """
    position = (lambda_nm - lambda0_nm) / step_nm
    i = min(int(position), last)
    return GridPosition(i, position - i)


@njit(cache=True, nogil=True, inline="always")
def interpolate(table, i, u):
    """Linear interpolation of ``table`` in cell ``i`` at the fraction ``u``.

    Parameters
    ----------
    table : array
        Values on the grid.
    i : int
        The cell.
    u : float
        The fraction of the cell, 0 to 1.

    Returns
    -------
    float
        ``table[i] + u (table[i + 1] - table[i])``.

    Example
    -------
    >>> interpolate(np.array([1.0, 3.0]), 0, 0.25)
    1.5
    """
    return table[i] + u * (table[i + 1] - table[i])


@njit(cache=True, nogil=True, inline="always")
def distance_table(table, dr_m, r_m, row):
    r"""Row ``row`` of a table on the distances :math:`m\,\Delta r`, linear in :math:`r` (step 7).

    Parameters
    ----------
    table : (K, M) array
        The table.
    dr_m : float
        :math:`\Delta r`, m.
    r_m : float
        :math:`r`, m.
    row : int
        The row.

    Returns
    -------
    float
        The interpolated value; 0 at and beyond the last column.

    Example
    -------
    >>> table = np.array([[0.0, 1.0, 2.0, 3.0]])
    >>> (distance_table(table=table, dr_m=0.5, r_m=0.75, row=0),
    ...  distance_table(table=table, dr_m=0.5, r_m=1.6, row=0))
    (1.5, 0.0)
    """
    position = r_m / dr_m
    m = int(position)
    if m >= table.shape[1] - 1:
        return 0.0
    u = position - m
    return table[row, m] + u * (table[row, m + 1] - table[row, m])


@njit(cache=True, nogil=True, inline="always")
def cap_solid_angle(r_m, radius_m):
    r"""Solid angle of a sphere of radius :math:`R` seen from the distance :math:`r` (step 3).

    .. math::
        \Omega = 2\pi\,\big(1 - \sqrt{1 - R^2/r^2}\big) \;\to\; \pi R^2/r^2
        \quad (r \gg R).

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.

    Returns
    -------
    float
        :math:`\Omega`, sr; :math:`2\pi` for :math:`r \le R`.

    Example
    -------
    >>> round(cap_solid_angle(10.0, 0.2) / (np.pi * 0.2 ** 2 / 10.0 ** 2), 6)
    1.0001
    """
    return 2.0 * np.pi * (1.0 - np.sqrt(1.0 - min((radius_m / r_m) ** 2, 1.0)))


@njit(cache=True, nogil=True, inline="always")
def acceptance_at(acceptance, cosine):
    r"""Acceptance :math:`a(c)` interpolated on its uniform grid of :math:`c \in [-1, 1]` (step 3).

    Parameters
    ----------
    acceptance : (G,) array
        :math:`a` at :math:`c_g = -1 + 2g/(G - 1)`.
    cosine : float
        :math:`c`, the cosine between the ray and the reversed OM orientation.

    Returns
    -------
    float

    Example
    -------
    >>> acceptance_at(np.array([0.0, 0.5, 1.0]), 0.5)
    0.75
    """
    step = 2.0 / (len(acceptance) - 1)
    position = (cosine + 1.0) / step
    i = min(max(int(position), 0), len(acceptance) - 2)
    return acceptance[i] + (position - i) * (acceptance[i + 1] - acceptance[i])


@njit(cache=True, nogil=True, inline="always")
def pair_prefactor(area_m2, acceptance, r_m, rho_rad, radius_m):
    r"""Factor of a pair outside the wavelength integral (step 3).

    .. math::
        P = \frac{A\, a}{\pi R^2}\, \frac{\Omega}{\pi^2\rho^2}:

    the detection probability of a photon crossing the disk :math:`\pi R^2`
    (without :math:`\varepsilon`) times the solid angle of the sphere over the
    flat cap :math:`\pi\rho^2` and the :math:`\pi` of the chord mean (step 5).

    Parameters
    ----------
    area_m2 : float
        :math:`A`, m^2.
    acceptance : float
        :math:`a` at the central ray.
    r_m, rho_rad, radius_m : float
        :math:`r` (m), :math:`\rho` (rad), :math:`R` (m).

    Returns
    -------
    float
        :math:`P`, 1/sr.

    Example
    -------
    >>> round(pair_prefactor(area_m2=0.1, acceptance=1.0, r_m=10.0, rho_rad=np.arcsin(0.02), radius_m=0.2), 6)
    0.253295
    """
    omega = 2.0 * np.pi * (1.0 - np.sqrt(1.0 - (radius_m / r_m) ** 2))
    return area_m2 * acceptance * omega / (np.pi * radius_m * radius_m) / (np.pi * np.pi * rho_rad * rho_rad)


@njit(cache=True, nogil=True, inline="always")
def light_per_nm(w0, w2, n, lambda_nm, efficiency_g, mu_per_m, r_m):
    r"""Detected photons of a piece per nanometre, before the angular factor (step 5).

    .. math::
        S\, \varepsilon g\, e^{-\mu_t r}, \qquad S = \frac{w_0 + w_2/n^2}{\lambda^2} .

    Parameters
    ----------
    w0, w2 : float
        Light coefficients of the piece, nm.
    n : float
        Phase index at :math:`\lambda`.
    lambda_nm : float
        :math:`\lambda`, nm.
    efficiency_g : float
        :math:`\varepsilon g` at :math:`\lambda`.
    mu_per_m, r_m : float
        :math:`\mu_t` (1/m) and :math:`r` (m).

    Returns
    -------
    float
        Photons per nm.

    Example
    -------
    >>> light = light_per_nm(w0=1.0, w2=-1.0, n=1.35, lambda_nm=400.0, efficiency_g=0.25, mu_per_m=0.02, r_m=10.0)
    >>> f"{light:.6e}"
    '5.773371e-07'
    """
    return (w0 + w2 / (n * n)) / (lambda_nm * lambda_nm) * efficiency_g * np.exp(-mu_per_m * r_m)


@njit(cache=True, nogil=True, inline="always")
def sharp_ring_light(lambda_nm, r_m, alpha, rho, beta, w0, w2, t):
    r"""Integrand of the sharp ring at one wavelength, without the prefactor (step 5).

    .. math::
        S\,\varepsilon g\, e^{-\mu_t r}\,
        \frac{\sqrt{\rho^2 - (\theta - \alpha)^2}}{\sin\theta},
        \qquad \cos\theta = \frac{1}{\beta n(\lambda)} .

    Parameters
    ----------
    lambda_nm : float
        :math:`\lambda`, nm.
    r_m, alpha, rho : float
        The pair: :math:`r` (m), :math:`\alpha`, :math:`\rho` (rad).
    beta, w0, w2 : float
        The piece: velocity and light coefficients (nm).
    t : Tables
        The medium on the wavelength grid.

    Returns
    -------
    NodeLight
        Whether the cone of this wavelength crosses the cap, the integrand
        (photons per nm) and the group speed :math:`c/n_g` (m/ns).

    Example
    -------
    At :math:`\beta = 1` the cone of 400 nm (:math:`n = 1.3462`,
    :math:`\theta = 42.0` degrees in the water of
    :func:`lighthit.direct_ring.example_kernel`) crosses the cap of an OM 10 m
    away at 41.7 degrees:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> node = sharp_ring_light(lambda_nm=400.0, r_m=10.0, alpha=np.radians(41.7), rho=0.0216, beta=1.0,
    ...                         w0=1e4, w2=-1e4, t=t)
    >>> node.crosses, round(node.light, 6), round(node.group_speed, 4)
    (True, 0.000133, 0.2178)
    """
    i, u = grid_position(lambda_nm=lambda_nm, lambda0_nm=t.lam0, step_nm=t.dlam, last=len(t.n) - 2)
    n = interpolate(t.n, i, u)
    cos_theta = 1.0 / (beta * n)
    if cos_theta >= 1.0:
        return NodeLight(crosses=False, light=0.0, group_speed=0.0)
    # the chord: sqrt(rho^2 - (theta - alpha)^2)
    deviation = np.arccos(cos_theta) - alpha
    chord_squared = rho * rho - deviation * deviation
    if chord_squared <= 0.0:
        return NodeLight(crosses=False, light=0.0, group_speed=0.0)
    light = (light_per_nm(w0=w0, w2=w2, n=n, lambda_nm=lambda_nm, efficiency_g=interpolate(t.eg, i, u),
                          mu_per_m=interpolate(t.mu, i, u), r_m=r_m)
             * np.sqrt(chord_squared / (1.0 - cos_theta * cos_theta)))
    return NodeLight(crosses=True, light=light, group_speed=C_VACUUM_M_PER_NS / interpolate(t.ng, i, u))


@njit(cache=True, nogil=True, inline="always")
def end_piece_node(low_nm, span_nm, x, weight):
    r"""Wavelength and weight of a node of an end piece of the interval (step 5).

    .. math::
        \lambda = \lambda_a + (\lambda_b - \lambda_a)\,\frac{1 - \cos\pi s}{2}, \quad
        s = \frac{x + 1}{2}, \quad
        d\lambda = (\lambda_b - \lambda_a)\,\frac{\pi}{4}\sin(\pi s)\, dx .

    Near :math:`\lambda_a`, :math:`\lambda - \lambda_a \propto s^2`, so the
    square-root end of the chord becomes linear in :math:`s` and
    Gauss-Legendre integrates it smoothly; the same at :math:`\lambda_b`.

    Parameters
    ----------
    low_nm, span_nm : float
        :math:`\lambda_a` and :math:`\lambda_b - \lambda_a`, nm.
    x, weight : float
        Gauss-Legendre node and weight on :math:`[-1, 1]`.

    Returns
    -------
    Node
        :math:`\lambda` (nm) and its weight (nm).

    Example
    -------
    >>> end_piece_node(low_nm=400.0, span_nm=10.0, x=0.0, weight=2.0)
    Node(lambda_nm=405.0, weight=15.707963267948966)
    """
    s = 0.5 * (x + 1.0)
    return Node(low_nm + span_nm * 0.5 * (1.0 - np.cos(np.pi * s)),
                span_nm * 0.25 * np.pi * np.sin(np.pi * s) * weight)


@njit(cache=True, nogil=True, inline="always")
def inner_piece_node(low_nm, span_nm, x, weight):
    r"""Wavelength and weight of a node of plain Gauss-Legendre on a piece (step 5).

    :math:`\lambda = \lambda_a + (\lambda_b - \lambda_a)(x + 1)/2`.

    Parameters
    ----------
    low_nm, span_nm : float
        :math:`\lambda_a` and :math:`\lambda_b - \lambda_a`, nm.
    x, weight : float
        Gauss-Legendre node and weight on :math:`[-1, 1]`.

    Returns
    -------
    Node
        :math:`\lambda` (nm) and its weight (nm).

    Example
    -------
    >>> inner_piece_node(low_nm=400.0, span_nm=10.0, x=0.0, weight=2.0)
    Node(lambda_nm=405.0, weight=10.0)
    """
    return Node(low_nm + span_nm * 0.5 * (x + 1.0), span_nm * 0.5 * weight)


@njit(cache=True, nogil=True, inline="always")
def add_to_bins(bins, j, light, t_emit_ns, r_m, group_speed, radius_m, clock):
    r"""Add the light of one wavelength to the time bins of OM ``j`` (step 6).

    The light reaches the centre plane of the sphere at
    :math:`t_c = t_e + r/v_g`, counted here from the first bin edge of the
    OM. Light entering at the depth :math:`s` before that plane arrives at
    :math:`t_c - s/v_g`; :math:`s` has the density :math:`2s/R^2` on
    :math:`[0, R]` (uniform over the disk of impact parameters). With
    :math:`t_c` in bin :math:`b` of width :math:`w`, the part arriving before
    the start of the bin is

    .. math::
        P(s > s_e R) = 1 - s_e^2, \qquad s_e = (t_c - b\,w)\, v_g/R,

    and goes to bin :math:`b - 1` (a bin is wider than :math:`R/v_g`).

    Parameters
    ----------
    bins : (J, B) array
        Bins, changed in place.
    j : int
        The OM.
    light : float
        Charge of this wavelength, pe.
    t_emit_ns, r_m : float
        Emission time (ns) and distance (m).
    group_speed : float
        :math:`v_g = c/n_g`, m/ns.
    radius_m : float
        :math:`R`, m.
    clock : Clock
        Origins and bins.

    Returns
    -------
    None
        The light is added to ``bins``.

    Example
    -------
    >>> bins = np.zeros((1, 3))
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=3)
    >>> add_to_bins(bins=bins, j=0, light=1.0, t_emit_ns=0.0, r_m=1.05, group_speed=1.0, radius_m=0.2,
    ...             clock=clock)
    >>> bins.round(6)
    array([[0.9375, 0.0625, 0.    ]])
    """
    arrival_ns = t_emit_ns + r_m / group_speed - clock.origin_ns[j] - clock.first_edge_ns
    bin_width_ns = clock.bin_width_ns
    b = int(np.floor(arrival_ns / bin_width_ns))
    early = 0.0
    if arrival_ns - radius_m / group_speed < b * bin_width_ns:
        s_e = (arrival_ns - b * bin_width_ns) * group_speed / radius_m
        early = 1.0 - s_e * s_e
    if 0 <= b < clock.bins:
        bins[j, b] += light * (1.0 - early)
    if 0 <= b - 1 < clock.bins:
        bins[j, b - 1] += light * early


@njit(cache=True, nogil=True, inline="always")
def sort_in_place(values, count):
    """Insertion sort of the first ``count`` values of ``values`` (a few breaks or roots).

    Parameters
    ----------
    values : array
        Sorted in place.
    count : int
        How many values from the start are sorted.

    Returns
    -------
    None
        ``values[:count]`` is sorted.

    Example
    -------
    >>> values = np.array([3.0, 1.0, 2.0, 0.0])
    >>> sort_in_place(values, 3)
    >>> values
    array([1., 2., 3., 0.])
    """
    for i in range(1, count):
        value = values[i]
        place = i - 1
        while place >= 0 and values[place] > value:
            values[place + 1] = values[place]
            place -= 1
        values[place + 1] = value


# ---------------------------------------------------------------------------
# Step 2: candidate OMs through their strings
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def add_oms_in_heights(om_z, om_order, first, count, z_low_m, z_high_m, candidates, found):
    """Append the OMs of one string with height in ``[z_low_m, z_high_m]`` to the candidates (step 2).

    Parameters
    ----------
    om_z, om_order : arrays
        Heights (m) and indices of the OMs, string by string, by height.
    first, count : int
        Where the string starts in them and its number of OMs.
    z_low_m, z_high_m : float
        The heights, m.
    candidates : (J,) int array
        Candidates, written after the first ``found``.
    found : int

    Returns
    -------
    int
        The new number of candidates.

    Example
    -------
    >>> candidates = np.zeros(4, np.int64)
    >>> add_oms_in_heights(om_z=np.array([0.0, 10.0, 20.0]), om_order=np.array([5, 6, 7]), first=0,
    ...                    count=3, z_low_m=5.0, z_high_m=25.0, candidates=candidates, found=0)
    2
    >>> candidates[:2]
    array([6, 7])
    """
    low, high = first, first + count
    while low < high:
        middle = (low + high) >> 1
        if om_z[middle] < z_low_m:
            low = middle + 1
        else:
            high = middle
    i = low
    while i < first + count and om_z[i] <= z_high_m:
        candidates[found] = om_order[i]
        found += 1
        i += 1
    return found


@njit(cache=True, nogil=True)
def candidate_oms(point_m, direction, theta_min, theta_max, radius_m, tables, candidates, heights,
                  r_cut_m):
    r"""OMs of the strings that the cone band ``[theta_min, theta_max]`` crosses (step 2).

    A string is a vertical line at horizontal distance :math:`h` from the
    point; its OMs lie within :math:`\delta_s` (``s_dev``) of it. Seen from
    the point, such an OM sphere is within the angle
    :math:`\delta = \arcsin\frac{R + \delta_s}{h - \delta_s}` of the line,
    so the band is widened by :math:`\delta`. A point of the line at height
    :math:`z` above the emission point makes the angle :math:`\psi` with the
    step direction,

    .. math::
        \cos\psi(z) = \frac{k_h + z\, d_z}{\sqrt{h^2 + z^2}}, \qquad
        k_h = (\mathbf{c} - \mathbf{x})_\perp \cdot \hat d_\perp ,

    and :math:`\cos\psi = c` for :math:`c` at the two edges of the band
    gives :math:`(d_z^2 - c^2)\, z^2 + 2 k_h d_z\, z + k_h^2 - c^2 h^2 = 0`.
    Between the sorted roots :math:`\cos\psi` is either inside the band or
    not (tested at the middle; squaring added false roots); the OMs within
    the inside intervals, widened by ``STRING_MARGIN_M``, are the candidates.
    ``r_cut_m`` (``inf``: no cut) keeps only heights within that distance.

    Parameters
    ----------
    point_m, direction : (3,) arrays
        Emission point :math:`\mathbf{x}` (m) and :math:`\hat d`.
    theta_min, theta_max : float
        The cone band, rad.
    radius_m : float
        :math:`R`, m.
    tables : Tables
        The strings (``s_*``, ``om_order``, ``om_z``).
    candidates : (J,) int array
        Output.
    heights : (6,) array
        Work space for the roots.
    r_cut_m : float
        Largest distance, m.

    Returns
    -------
    int
        The number of candidates written into ``candidates``. Compared with
        testing every OM by ``test_string_search_equals_testing_every_om``.

    Example
    -------
    The OM 10 m away on the cone of a step going up, and an OM on the axis of
    the step: its vertical line passes through the emission point, closer
    than ``STRING_MARGIN_M``, so it is taken whole and rejected later by the
    test of the cone band.

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47], [0., 0., 10.]]), RingConfig())
    >>> candidates = np.zeros(2, np.int64)
    >>> candidate_oms(point_m=np.zeros(3), direction=np.array([0., 0., 1.]), theta_min=np.arccos(1 / 1.33),
    ...               theta_max=np.arccos(1 / 1.35), radius_m=t.R, tables=t, candidates=candidates,
    ...               heights=np.empty(6), r_cut_m=np.inf)
    2
    """
    sx, sy, sz = point_m[0], point_m[1], point_m[2]
    dx, dy, dz = direction[0], direction[1], direction[2]
    om_z, om_order = tables.om_z, tables.om_order
    found = 0
    cut = r_cut_m < np.inf
    for string in range(len(tables.s_cx)):
        first, count = tables.s_start[string], tables.s_count[string]
        to_line_x, to_line_y = tables.s_cx[string] - sx, tables.s_cy[string] - sy
        h = np.sqrt(to_line_x * to_line_x + to_line_y * to_line_y)
        offset = tables.s_dev[string]
        if cut and h - offset > r_cut_m:
            continue
        # a string through the near field: all its OMs (within the cut)
        if h <= offset + radius_m + STRING_MARGIN_M:
            if cut:
                found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                           z_low_m=sz - r_cut_m, z_high_m=sz + r_cut_m, candidates=candidates,
                                           found=found)
            else:
                for i in range(count):
                    candidates[found] = om_order[first + i]
                    found += 1
            continue
        # the band widened by delta, as cosines
        delta = np.arcsin(min(1.0, (radius_m + offset) / (h - offset)))
        cos_high = np.cos(max(theta_min - delta, 0.0))
        cos_low = np.cos(min(theta_max + delta, np.pi))
        k_h = to_line_x * dx + to_line_y * dy
        z_low = om_z[first] - sz - STRING_MARGIN_M
        z_high = om_z[first + count - 1] - sz + STRING_MARGIN_M
        if cut:
            z_low = max(z_low, -r_cut_m)
            z_high = min(z_high, r_cut_m)
            if z_high <= z_low:
                continue
        # roots of A z^2 + B z + C = 0 at both edges, inside (z_low, z_high)
        n_heights = 2
        heights[0] = z_low
        heights[1] = z_high
        for edge in range(2):
            c = cos_low if edge == 0 else cos_high
            A = dz * dz - c * c
            B = 2.0 * k_h * dz
            C = k_h * k_h - c * c * h * h
            if abs(A) < LINEAR_EQUATION_A:
                if B != 0.0:
                    z = -C / B
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
            else:
                discriminant = B * B - 4.0 * A * C
                if discriminant >= 0.0:
                    root = np.sqrt(discriminant)
                    z = (-B - root) / (2.0 * A)
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
                    z = (-B + root) / (2.0 * A)
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
        sort_in_place(heights, n_heights)
        # the intervals inside the band, adjacent ones merged
        low_kept, high_kept, open_interval = 0.0, 0.0, False
        for i in range(n_heights - 1):
            low, high = heights[i], heights[i + 1]
            if high <= low:
                continue
            middle = 0.5 * (low + high)
            cos_psi = (k_h + middle * dz) / np.sqrt(h * h + middle * middle)
            if cos_low <= cos_psi <= cos_high:
                if open_interval and low <= high_kept:
                    high_kept = high
                else:
                    if open_interval:
                        found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                                   z_low_m=sz + low_kept - STRING_MARGIN_M,
                                                   z_high_m=sz + high_kept + STRING_MARGIN_M,
                                                   candidates=candidates, found=found)
                    low_kept, high_kept, open_interval = low, high, True
        if open_interval:
            found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                       z_low_m=sz + low_kept - STRING_MARGIN_M,
                                       z_high_m=sz + high_kept + STRING_MARGIN_M, candidates=candidates,
                                       found=found)
    return found


# ---------------------------------------------------------------------------
# Step 7: the cone of a spread direction
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def bessel_i0_scaled(z):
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
def vmf_normalisation(kappa):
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
def spread_cone_density(kappa, alpha, theta):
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
def spread_cone_cap_mean(kappa, alpha, theta, rho, cap_nodes, cap_weights):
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
def smeared_chord(table, y0, log_step, x_over_sigmas, x, y):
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
def cap_light(r_m, radius_m, sub_light, dr_m):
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
def spread_peak_density(kappa, sigma, theta_mid, peak_margin):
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
def reach_of_spread_step(scale, radius_m, sub_light, dr_m, pair_tolerance_pe):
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
# Steps 4-6 and 8 of one pair (piece, OM)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def sharp_pair(pair, piece, t, clock, numerics, sums):
    r"""Charge and bins of one piece of a sharp step at one OM (steps 4-6, 8).

    4. The cone crosses the cap where :math:`|\theta(\lambda) - \alpha| < \rho`;
       with :math:`n` decreasing, :math:`\theta` decreases with
       :math:`\lambda`, so the interval is
       :math:`[\lambda_a, \lambda_b] = [\lambda(\theta = \alpha + \rho),\ \lambda(\theta = \alpha - \rho)]`.
    8. The pair is skipped, its bound added to ``sums.skipped``, when

       .. math::
           P\, \rho\, w_0 \max\frac{\varepsilon g}{\lambda^2}\, e^{-\mu_{min} r}\,
           \frac{\lambda_b - \lambda_a}{\sin\theta_{min}}

       is below the tolerance (chord :math:`\le \rho`,
       :math:`w_0 + w_2/n^2 \le w_0` as :math:`w_2 \le 0`).
    5. Over the interval, cut at the knots of the tables,
       :math:`Q = P \int d\lambda` :func:`sharp_ring_light`, :math:`P` the
       prefactor; :func:`end_piece_node` on the two end pieces,
       :func:`inner_piece_node` inside.
    6. Each wavelength goes to the bins at :math:`t_e + r/v_g(\lambda)`
       (:func:`add_to_bins`).

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    t, clock, numerics : Tables, Clock, Numerics
    sums : Sums
        Charge, bins and skipped bounds, changed in place.

    Returns
    -------
    int
        1 when the pair was evaluated, 0 when the cone misses the cap or the
        pair was skipped by its bound. Against a numpy version of the
        formula in ``test_sharp_ring_against_numpy``.

    Example
    -------
    One piece of the step of :func:`lighthit.direct_ring.direct_ring` at its OM 10 m away:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(t.R / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha=alpha, rho=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=t.R))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.0, kappa=0.0, peak_density=0.0,
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> sharp_pair(pair=pair, piece=piece, t=t, clock=clock, numerics=ring_numerics(RingConfig()), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.008454
    """
    j, r_m, alpha, rho, prefactor = pair
    beta, w0, w2, t_emit_ns = piece.beta, piece.w0, piece.w2, piece.t_emit_ns
    n_table, lambda0, step_nm, knots = t.n, t.lam0, t.dlam, t.knots
    end_nodes, end_weights = numerics.end_nodes, numerics.end_weights
    inner_nodes, inner_weights = numerics.inner_nodes, numerics.inner_weights
    bins = sums.bins
    # 4. the interval of wavelengths whose cone crosses the cap
    alpha_high = min(alpha + rho, 0.5 * np.pi - GRAZING_MARGIN_RAD)
    lambda_a = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm,
                                         n=1.0 / (beta * np.cos(alpha_high)))
    lambda_b = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm,
                                         n=1.0 / (beta * np.cos(max(alpha - rho, 0.0))))
    if lambda_b <= lambda_a:
        return 0
    # 8. bound of the pair
    if numerics.pair_tolerance_pe > 0.0:
        bound = (prefactor * rho * w0 * t.spec_max * np.exp(-t.mu_min * r_m)
                 / np.sin(max(piece.theta_min, SMALLEST_BOUND_ANGLE_RAD)) * (lambda_b - lambda_a))
        if bound < numerics.pair_tolerance_pe:
            sums.skipped[j] += bound
            return 0
    # 5. pieces between the knots: [lambda_a, knot], [knot, knot], ..., [knot, lambda_b]
    total = 0.0
    low = lambda_a
    next_knot = 0
    while next_knot < len(knots) and knots[next_knot] <= lambda_a:
        next_knot += 1
    while low < lambda_b:
        high = lambda_b
        if next_knot < len(knots) and knots[next_knot] < lambda_b:
            high = knots[next_knot]
            next_knot += 1
        span = high - low
        end_piece = (low == lambda_a) or (high == lambda_b)
        nodes = len(end_nodes) if end_piece else len(inner_nodes)
        for k in range(nodes):
            if end_piece:
                lambda_nm, weight = end_piece_node(low_nm=low, span_nm=span, x=end_nodes[k], weight=end_weights[k])
            else:
                lambda_nm, weight = inner_piece_node(low_nm=low, span_nm=span, x=inner_nodes[k],
                                                     weight=inner_weights[k])
            crosses, light, group_speed = sharp_ring_light(lambda_nm=lambda_nm, r_m=r_m, alpha=alpha, rho=rho,
                                                           beta=beta, w0=w0, w2=w2, t=t)
            if not crosses:
                continue
            light = light * weight * prefactor
            total += light
            # 6. arrival time
            add_to_bins(bins=bins, j=j, light=light, t_emit_ns=t_emit_ns, r_m=r_m,
                        group_speed=group_speed, radius_m=t.R, clock=clock)
        low = high
    sums.charge[j] += total
    return 1


@njit(cache=True, nogil=True, inline="always")
def spread_pair_in_sub_bands(pair, piece, cap_nodes, cap_weights, t, clock, numerics, sums):
    r"""Charge and bins of one piece of a widely spread step at one OM (steps 6-8).

    The whole band radiates (:math:`\beta n_{min} > 1`). Per sub-band
    :math:`k` of the spectrum, with its light-weighted index :math:`n_k`,

    .. math::
        Q_k = \frac{A\, a\, \Omega}{\pi R^2}\; \bar p_k\;
              \big(w_0 L_{0k}(r) + w_2 L_{2k}(r)\big),

    :math:`\bar p_k` the cap mean of :func:`spread_cone_density` at
    :math:`\cos\theta_k = 1/(\beta n_k)` (:func:`spread_cone_cap_mean`),
    :math:`L_{0k}, L_{2k}` the tables ``sub_ln0``, ``sub_ln2``
    (:math:`A\,a\,\Omega/(\pi R^2) = P\pi^2\rho^2`). One :math:`\bar p` at the
    middle of the band serves all sub-bands when :math:`\sigma` exceeds
    ``spread_shared_ratio`` band widths. Sub-band :math:`k` arrives at
    :math:`t_e + r/v_{g,k}`.

    Bound (step 8): :math:`e^{-z} I_0(z) \le 1`, so :math:`p` is below
    :math:`p(0)\, e^{-\kappa(1 - \cos\gamma)}`, :math:`\gamma` the least angle
    from the cap to the cones of the band, and below the peak density.

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    cap_nodes, cap_weights : arrays
        The cap quadrature (:func:`spread_cone_cap_mean`).
    t, clock, numerics : Tables, Clock, Numerics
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
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(t.R / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha=alpha, rho=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=t.R))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.05, kappa=400.0,
    ...               peak_density=spread_peak_density(kappa=400.0, sigma=0.05, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> numerics = ring_numerics(RingConfig())
    >>> spread_pair_in_sub_bands(pair=pair, piece=piece, cap_nodes=numerics.mid_cap_nodes,
    ...                          cap_weights=numerics.mid_cap_weights, t=t, clock=clock, numerics=numerics, sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.0023
    """
    j, r_m, alpha, rho, prefactor = pair
    beta, kappa = piece.beta, piece.kappa
    sub_n, sub_light0, sub_light2, dr_m = t.sub_n, t.sub_ln0, t.sub_ln2, t.sub_dr
    light_all = distance_table(table=sub_light0, dr_m=dr_m, r_m=r_m, row=sub_light0.shape[0] - 1)
    theta_low = np.arccos(1.0 / (beta * sub_n[0]))
    theta_high = np.arccos(1.0 / (beta * sub_n[len(sub_n) - 1]))
    # 8. bound of the pair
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
                    group_speed=t.sub_vg[k], radius_m=t.R, clock=clock)
    sums.charge[j] += total
    return 1


@njit(cache=True, nogil=True, inline="always")
def spread_pair_per_wavelength(pair, piece, cap_nodes, cap_weights, t, clock, numerics, breaks, sums):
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
    t, clock, numerics : Tables, Clock, Numerics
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
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(t.R / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha=alpha, rho=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=t.R))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.0032, kappa=100000.0,
    ...               peak_density=spread_peak_density(kappa=100000.0, sigma=0.0032, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> numerics = ring_numerics(RingConfig())
    >>> spread_pair_per_wavelength(pair=pair, piece=piece, cap_nodes=numerics.narrow_cap_nodes,
    ...                            cap_weights=numerics.narrow_cap_weights, t=t, clock=clock, numerics=numerics,
    ...                            breaks=np.empty(len(t.knots) + 6), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.008345
    """
    j, r_m, alpha, rho, prefactor = pair
    beta, sigma = piece.beta, piece.sigma_rad
    n_table, lambda0, step_nm, knots = t.n, t.lam0, t.dlam, t.knots
    last = len(n_table) - 2
    y = sigma / rho
    wide = sigma > numerics.band_sigma_rad or y >= t.band_y1
    # 4. the interval and its breaks; 8. bound of the pair
    if wide:
        lambda_a = lambda0
        lambda_b = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm, n=1.0 / beta)
        if lambda_b <= lambda_a:
            return 0
        if numerics.pair_tolerance_pe > 0.0:
            bound = (prefactor * np.pi * np.pi * rho * rho * piece.peak_density * piece.w0 * t.spec_max
                     * np.exp(-t.mu_min * r_m) * (lambda_b - lambda_a))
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
            bound = (prefactor * rho * piece.w0 * t.spec_max * np.exp(-t.mu_min * r_m)
                     / np.sin(max(alpha_low, SMALLEST_BOUND_ANGLE_RAD)) * (lambda_b - lambda_a))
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
                angular = rho * smeared_chord(table=t.band, y0=t.band_y0, log_step=t.band_dly,
                                              x_over_sigmas=t.band_xo, x=(theta - alpha) / rho, y=y) \
                    / np.sqrt(1.0 - cos_theta * cos_theta)
            if angular <= 0.0:
                continue
            light = (light_per_nm(w0=piece.w0, w2=piece.w2, n=n, lambda_nm=lambda_nm,
                                  efficiency_g=interpolate(t.eg, i, u), mu_per_m=interpolate(t.mu, i, u), r_m=r_m)
                     * angular * weight * prefactor)
            total += light
            # 6. arrival time
            add_to_bins(bins=sums.bins, j=j, light=light, t_emit_ns=piece.t_emit_ns, r_m=r_m,
                        group_speed=C_VACUUM_M_PER_NS / interpolate(t.ng, i, u), radius_m=t.R, clock=clock)
    sums.charge[j] += total
    return 1


@njit(cache=True, nogil=True, inline="always")
def spread_pair(pair, piece, t, clock, numerics, breaks, sums):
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
    t, clock, numerics : Tables, Clock, Numerics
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
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(t.R / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha=alpha, rho=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=t.R))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.05, kappa=400.0,
    ...               peak_density=spread_peak_density(kappa=400.0, sigma=0.05, theta_mid=0.735, peak_margin=1.2),
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> spread_pair(pair=pair, piece=piece, t=t, clock=clock, numerics=ring_numerics(RingConfig()),
    ...             breaks=np.empty(len(t.knots) + 6), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.0023
    """
    y = piece.sigma_rad / pair.rho
    if y >= numerics.spread_switch:
        cap_nodes, cap_weights = numerics.wide_cap_nodes, numerics.wide_cap_weights
    elif y >= numerics.cap_mid_y:
        cap_nodes, cap_weights = numerics.mid_cap_nodes, numerics.mid_cap_weights
    else:
        cap_nodes, cap_weights = numerics.narrow_cap_nodes, numerics.narrow_cap_weights
    if (piece.sigma_rad > numerics.band_sigma_rad or y >= t.band_y1) and piece.beta * t.n_min > 1.0:
        return spread_pair_in_sub_bands(pair=pair, piece=piece, cap_nodes=cap_nodes, cap_weights=cap_weights,
                                        t=t, clock=clock, numerics=numerics, sums=sums)
    return spread_pair_per_wavelength(pair=pair, piece=piece, cap_nodes=cap_nodes, cap_weights=cap_weights,
                                      t=t, clock=clock, numerics=numerics, breaks=breaks, sums=sums)


# ---------------------------------------------------------------------------
# Steps 1-9: all steps
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def ring_of_steps(first, last, s, t, clock, numerics, sums):
    """Direct ring of the steps ``first .. last - 1`` added to ``sums`` (steps 1-8).

    Parameters
    ----------
    first, last : int
        The steps.
    s, t, clock, numerics : Steps, Tables, Clock, Numerics
    sums : Sums
        Changed in place.

    Returns
    -------
    Counts
        Pairs evaluated and OMs tested.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> ring_of_steps(first=0, last=1, s=ring_steps(example_step()), t=t, clock=clock,
    ...               numerics=ring_numerics(RingConfig()), sums=sums)
    Counts(pairs=1, om_tests=1)
    >>> round(float(sums.charge[0]), 6)
    0.008456
    """
    pos, n_max, n_min, R = t.pos, t.n_max, t.n_min, t.R
    piece_m, pair_tolerance_pe = numerics.piece_m, numerics.pair_tolerance_pe
    candidates = np.empty(pos.shape[0], np.int64)
    heights = np.empty(6)
    breaks = np.empty(len(t.knots) + 6)
    point = np.empty(3)
    acc_max = t.acc.max()
    area_max = t.area.max()
    pairs = 0
    tested = 0
    for i in range(first, last):
        beta = s.beta[i]
        if beta * n_max <= 1.0:
            continue
        # 1. the band of cone angles of the step, cos(theta) = 1/(beta n)
        theta_max = np.arccos(1.0 / (beta * n_max))
        theta_min = np.arccos(min(1.0 / (beta * n_min), 1.0))
        sigma = s.sigma_rad[i]
        kappa = 0.0
        peak = 0.0
        r_cut_m = np.inf
        if sigma > 0.0:
            # 7-8. a spread direction: the peak density, a wider band, the reach of the step
            kappa = s.kappa[i]
            peak = spread_peak_density(kappa=kappa, sigma=sigma, theta_mid=0.5 * (theta_min + theta_max),
                                       peak_margin=numerics.spread_peak_margin)
            theta_min = max(theta_min - numerics.spread_sigmas * sigma, 0.0)
            theta_max = min(theta_max + numerics.spread_sigmas * sigma, np.pi)
            if pair_tolerance_pe > 0.0:
                scale = area_max * acc_max * peak * s.c0[i] / max(1, int(np.ceil(s.length_m[i] / piece_m)))
                r_cut_m = reach_of_spread_step(scale=scale, radius_m=R, sub_light=t.sub_ln0, dr_m=t.sub_dr,
                                               pair_tolerance_pe=pair_tolerance_pe)
        # 1. pieces of at most piece_m, each a point emitter at its middle
        pieces = max(1, int(np.ceil(s.length_m[i] / piece_m)))
        piece_length = s.length_m[i] / pieces
        piece_duration = (s.end_ns[i] - s.start_ns[i]) / pieces
        w0 = s.c0[i] / pieces
        w2 = s.c2[i] / pieces
        dx, dy, dz = s.direction[i, 0], s.direction[i, 1], s.direction[i, 2]
        for p in range(pieces):
            x = s.start_m[i, 0] + (p + 0.5) * piece_length * dx
            y = s.start_m[i, 1] + (p + 0.5) * piece_length * dy
            z = s.start_m[i, 2] + (p + 0.5) * piece_length * dz
            point[0], point[1], point[2] = x, y, z
            piece = Piece(beta=beta, theta_min=theta_min, sigma_rad=sigma, kappa=kappa, peak_density=peak, w0=w0,
                          w2=w2, t_emit_ns=s.start_ns[i] + (p + 0.5) * piece_duration)
            # 2. candidate OMs
            found = candidate_oms(point_m=point, direction=s.direction[i], theta_min=theta_min,
                                  theta_max=theta_max, radius_m=R, tables=t, candidates=candidates,
                                  heights=heights, r_cut_m=r_cut_m)
            tested += found
            for candidate in range(found):
                j = candidates[candidate]
                # 3. central ray: distance r, angle alpha to the step, angular radius rho of the sphere
                wx, wy, wz = pos[j, 0] - x, pos[j, 1] - y, pos[j, 2] - z
                r_m = np.sqrt(wx * wx + wy * wy + wz * wz)
                if r_m <= R * INSIDE_SPHERE_RATIO:
                    continue
                alpha = np.arccos(min(max((wx * dx + wy * dy + wz * dz) / r_m, -1.0), 1.0))
                rho = np.arcsin(R / r_m)
                if alpha + rho < theta_min or alpha - rho > theta_max:
                    continue
                # 3. acceptance at the central ray, c = cos(ray, -orientation)
                cosine = -(t.ori[j, 0] * wx + t.ori[j, 1] * wy + t.ori[j, 2] * wz) / r_m
                prefactor = pair_prefactor(area_m2=t.area[j], acceptance=acceptance_at(t.acc, cosine), r_m=r_m,
                                           rho_rad=rho, radius_m=R)
                pair = Pair(om=j, r_m=r_m, alpha=alpha, rho=rho, prefactor=prefactor)
                # 4-8. the ring of the pair
                if sigma > 0.0:
                    pairs += spread_pair(pair=pair, piece=piece, t=t, clock=clock, numerics=numerics,
                                         breaks=breaks, sums=sums)
                else:
                    pairs += sharp_pair(pair=pair, piece=piece, t=t, clock=clock, numerics=numerics, sums=sums)
    return Counts(pairs=pairs, om_tests=tested)


@njit(cache=True, nogil=True, parallel=True)
def order0(s, t, clock, numerics):
    """Direct ring of all steps ``s`` at all OMs (step 9): :class:`RingSums`.

    The steps are cut into ``numerics.chunks`` fixed parts; each part fills
    its own arrays (in parallel), and the parts are summed in their order, so
    the result does not depend on the number of threads.

    Parameters
    ----------
    s : Steps
        The steps (:func:`lighthit.direct_ring.ring_steps`).
    t : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).

    Returns
    -------
    RingSums
        Charge, bins and skipped bounds of every OM; pairs and OM tests.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> t = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = order0(s=ring_steps(example_step()), t=t, clock=clock, numerics=ring_numerics(RingConfig()))
    >>> round(float(sums.charge_pe[0]), 6), int(sums.pairs)
    (0.008456, 1)
    """
    n_om = t.pos.shape[0]
    n_steps = s.start_m.shape[0]
    n_bins = clock.bins
    chunks = max(1, min(numerics.chunks, n_steps))
    charge_of_chunk = np.zeros((chunks, n_om))
    bins_of_chunk = np.zeros((chunks, n_om, n_bins))
    skipped_of_chunk = np.zeros((chunks, n_om))
    counts = np.zeros((chunks, 2), np.int64)
    for chunk in prange(chunks):
        first = chunk * n_steps // chunks
        last = (chunk + 1) * n_steps // chunks
        sums = Sums(charge=charge_of_chunk[chunk], bins=bins_of_chunk[chunk], skipped=skipped_of_chunk[chunk])
        done = ring_of_steps(first=first, last=last, s=s, t=t, clock=clock, numerics=numerics, sums=sums)
        counts[chunk, 0] = done.pairs
        counts[chunk, 1] = done.om_tests
    charge = np.zeros(n_om)
    bins = np.zeros((n_om, n_bins))
    skipped = np.zeros(n_om)
    for chunk in range(chunks):
        charge += charge_of_chunk[chunk]
        bins += bins_of_chunk[chunk]
        skipped += skipped_of_chunk[chunk]
    return RingSums(charge_pe=charge, bins_pe=bins, skipped_bound_pe=skipped, pairs=counts[:, 0].sum(),
                    om_tests=counts[:, 1].sum())
