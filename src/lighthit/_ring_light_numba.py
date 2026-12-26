r"""Compiled functions of the direct ring for one wavelength at one OM (steps 3-6 of :mod:`lighthit.direct_ring`).

Why
---
Order 0 of an event is a sum over steps, optical modules (OMs) and
wavelengths. The three loops, :mod:`lighthit._direct_ring_numba` for sharp
steps, :mod:`lighthit._spread_cone_numba` for steps with a spread direction
and :func:`lighthit.direct_ring.ring_spectrum`, need the same light of one
wavelength and the same time bins. The functions are inlined into the loops.
The derivations are in :mod:`lighthit.direct_ring`.

Notation
--------
==============================  ================================  ==========
symbol                          name in the code                  unit
==============================  ================================  ==========
:math:`r`                       ``r_m``, from the piece of the    m
                                step to the centre of the OM
:math:`\alpha`                  ``alpha_rad``, between the step   rad
                                and the line to the centre
:math:`R,\ \rho`                ``radius_m``, ``rho_rad``:        m, rad
                                radius of the glass and its
                                angular radius
:math:`\theta(\lambda)`         ``cos_theta``, Cherenkov angle    1
:math:`\lambda_0`,              ``lambda0_nm``, ``step_nm``: the  nm
:math:`\Delta\lambda`           wavelength grid of the tables
:math:`i,\ u`                   ``cell``, ``fraction`` of a       1
                                wavelength on that grid
:math:`w_0,\ w_2`               ``w0``, ``w2``: light of the      nm
                                piece (:func:`light_per_nm`)
:math:`P`                       ``prefactor`` of a piece and an   1/sr
                                OM
:math:`v_g`                     ``group_speed``                   m/ns
==============================  ================================  ==========

Method
------
Numbered as in :mod:`lighthit.direct_ring`:

3. **Central ray and cap**: :func:`central_ray`, :func:`cap_solid_angle`,
   :func:`acceptance_at` and their product :func:`pair_prefactor`.
4. **Crossing interval**: :func:`crossing_interval`, with the inverse of the
   phase index :func:`wavelength_of_phase_index`.
5. **Spectral integral**: the integrand :func:`sharp_ring_light` from the
   tables at :func:`grid_position`, at the nodes :func:`end_piece_node` and
   :func:`inner_piece_node`.
6. **Arrival time**: :func:`add_to_bins`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from ._jit import njit

from .constants import C_VACUUM_M_PER_NS

if TYPE_CHECKING:
    from ._direct_ring_numba import Tables


# ---------------------------------------------------------------------------
# Named results
# ---------------------------------------------------------------------------

class Clock(NamedTuple):
    """Time origin of every OM and the uniform time bins."""
    origin_ns: np.ndarray   #: time origin of every OM, (J,), ns
    first_edge_ns: float    #: first bin edge relative to the origin, ns
    bin_width_ns: float     #: width of a bin, ns
    bins: int               #: number of bins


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
    alpha_rad: float         #: angle :math:`\alpha` between the step and the line to the centre, rad
    rho_rad: float           #: angular radius :math:`\rho = \arcsin(R/r)` of the sphere, rad
    prefactor: float         #: :math:`A\, a\, \Omega/(\pi R^2\, \pi^2\rho^2)` (:func:`pair_prefactor`)


class Sums(NamedTuple):
    """Arrays the pairs add to."""
    charge: np.ndarray       #: charge of every OM, (J,), pe
    bins: np.ndarray         #: charge in the time bins, (J, bins), pe
    skipped: np.ndarray      #: bounds of the skipped pairs, (J,), pe


class GridPosition(NamedTuple):
    r"""A wavelength on the grid, :math:`\lambda = \lambda_0 + (i + u)\Delta\lambda`."""
    cell: int                #: :math:`i`
    fraction: float          #: :math:`u \in [0, 1]`


class Node(NamedTuple):
    """A node of the wavelength quadrature (step 5)."""
    lambda_nm: float         #: wavelength, nm
    weight: float            #: weight, nm


class CentralRay(NamedTuple):
    """The line from a piece to an OM centre (:func:`central_ray`)."""
    r_m: float               #: distance :math:`r`, m
    alpha_rad: float         #: angle :math:`\alpha` to the step, rad
    rho_rad: float           #: angular radius :math:`\rho` of the sphere, rad
    cosine: float            #: :math:`c = \cos(\text{ray}, -\text{orientation})` of the acceptance


class Interval(NamedTuple):
    """Wavelengths whose cone crosses the cap (:func:`crossing_interval`)."""
    lambda_a_nm: float       #: shortest, nm
    lambda_b_nm: float       #: longest, nm


class NodeLight(NamedTuple):
    """The sharp ring at one wavelength (:func:`sharp_ring_light`)."""
    crosses: bool            #: the cone of this wavelength crosses the cap
    light: float             #: the integrand without the prefactor, photons per nm
    group_speed: float       #: :math:`v_g = c/n_g`, m/ns


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

#: The cone angle is kept this far below :math:`\pi/2`, rad, so that
#: :math:`n = 1/(\beta\cos\theta)` stays finite. At this margin
#: :math:`n \ge 10^9`, above every index of a medium, so the end of the
#: interval is the end of the grid, as for :math:`\pi/2` itself. Every value
#: between the resolution of a double (:math:`2\times10^{-16}`) and
#: :math:`1/n_{max}` gives the same interval.
GRAZING_MARGIN_RAD = 1e-9
#: Smallest cone angle in the bound of a pair, rad (keeps :math:`1/\sin\theta`
#: finite). A particle radiates below it only with :math:`\beta n - 1 <
#: \theta^2/2 = 5\times10^{-7}`; its light, :math:`\propto\sin^2\theta`, is
#: then below :math:`2.3\times10^{-6}` of that at :math:`\beta = 1` in water
#: (:math:`\sin^2\theta = 1 - 1/n^2 = 0.44` for :math:`n = 1.34`).
SMALLEST_BOUND_ANGLE_RAD = 1e-3


# ---------------------------------------------------------------------------
# The wavelength grid, the cap, one wavelength
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def wavelength_of_phase_index(n_table: np.ndarray, lambda0_nm: float, step_nm: float, n: float) -> float:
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
def grid_position(lambda_nm: float, lambda0_nm: float, step_nm: float, last: int) -> GridPosition:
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
def interpolate(table: np.ndarray, i: int, u: float) -> float:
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
def distance_table(table: np.ndarray, dr_m: float, r_m: float, band: int) -> float:
    r"""Column ``band`` of a table on the distances :math:`m\,\Delta r`, linear in :math:`r` (step 7).

    A pair reads every band at one distance, so the bands of a distance lie
    side by side in memory.

    Parameters
    ----------
    table : (M, K) array
        The table.
    dr_m : float
        :math:`\Delta r`, m.
    r_m : float
        :math:`r`, m.
    band : int
        The column.

    Returns
    -------
    float
        The interpolated value; 0 at and beyond the last distance.

    Example
    -------
    >>> table = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> (distance_table(table=table, dr_m=0.5, r_m=0.75, band=0),
    ...  distance_table(table=table, dr_m=0.5, r_m=1.6, band=0))
    (1.5, 0.0)
    """
    position = r_m / dr_m
    m = int(position)
    if m >= table.shape[0] - 1:
        return 0.0
    u = position - m
    return table[m, band] + u * (table[m + 1, band] - table[m, band])


@njit(cache=True, nogil=True, inline="always")
def cap_solid_angle(r_m: float, radius_m: float) -> float:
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
def acceptance_at(acceptance: np.ndarray, cosine: float) -> float:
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
def pair_prefactor(area_m2: float, acceptance: np.ndarray, r_m: float, rho_rad: float, radius_m: float) -> float:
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
    omega = cap_solid_angle(r_m=r_m, radius_m=radius_m)
    return area_m2 * acceptance * omega / (np.pi * radius_m * radius_m) / (np.pi * np.pi * rho_rad * rho_rad)


@njit(cache=True, nogil=True, inline="always")
def central_ray(centre_m: np.ndarray, point_m: np.ndarray, direction: np.ndarray, orientation: np.ndarray,
                radius_m: float) -> CentralRay:
    r"""The central ray from a piece to an OM centre (step 3).

    .. math::
        \mathbf{w} = \mathbf{y} - \mathbf{x}, \quad r = |\mathbf{w}|, \quad
        \cos\alpha = \frac{\mathbf{w}\cdot\hat d}{r}, \quad
        \rho = \arcsin\frac{R}{r}, \quad
        c = -\frac{\mathbf{w}\cdot\hat o}{r} .

    Parameters
    ----------
    centre_m, point_m : (3,) arrays
        OM centre :math:`\mathbf{y}` and emission point :math:`\mathbf{x}`, m.
    direction, orientation : (3,) arrays
        Step direction :math:`\hat d` and OM orientation :math:`\hat o`.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    CentralRay
        :math:`r` (m), :math:`\alpha`, :math:`\rho` (rad) and the cosine
        :math:`c` of the acceptance; :math:`\rho` is NaN for a point inside
        the sphere (:math:`r < R`).

    Example
    -------
    An OM 10 m away, 30 degrees off the step, looking down:

    >>> ray = central_ray(centre_m=np.array([5.0, 0.0, 10.0 * np.cos(np.pi / 6)]), point_m=np.zeros(3),
    ...                   direction=np.array([0.0, 0.0, 1.0]), orientation=np.array([0.0, 0.0, -1.0]),
    ...                   radius_m=0.2)
    >>> round(ray.r_m, 6), round(float(np.degrees(ray.alpha_rad)), 6), round(ray.rho_rad, 6), round(ray.cosine, 6)
    (10.0, 30.0, 0.020001, 0.866025)
    """
    wx, wy, wz = centre_m[0] - point_m[0], centre_m[1] - point_m[1], centre_m[2] - point_m[2]
    r_m = np.sqrt(wx * wx + wy * wy + wz * wz)
    alpha = np.arccos(min(max((wx * direction[0] + wy * direction[1] + wz * direction[2]) / r_m, -1.0), 1.0))
    rho = np.arcsin(radius_m / r_m)
    cosine = -(orientation[0] * wx + orientation[1] * wy + orientation[2] * wz) / r_m
    return CentralRay(r_m=r_m, alpha_rad=alpha, rho_rad=rho, cosine=cosine)


@njit(cache=True, nogil=True, inline="always")
def crossing_interval(n_table: np.ndarray, lambda0_nm: float, step_nm: float, alpha_rad: float, rho_rad: float,
                      beta: float) -> Interval:
    r"""The wavelengths whose cone crosses the cap (step 4).

    :math:`|\theta(\lambda) - \alpha| < \rho` with :math:`\theta` falling
    as :math:`\lambda` grows:

    .. math::
        \lambda_a = \lambda\big(n = 1/(\beta\cos(\alpha + \rho))\big), \qquad
        \lambda_b = \lambda\big(n = 1/(\beta\cos\max(\alpha - \rho, 0))\big),

    :math:`\alpha + \rho` kept ``GRAZING_MARGIN_RAD`` below :math:`\pi/2`, both
    clipped to the grid (:func:`wavelength_of_phase_index`).

    Parameters
    ----------
    n_table : array
        Phase index on the grid, decreasing.
    lambda0_nm, step_nm : float
        The grid, nm.
    alpha_rad, rho_rad : float
        :math:`\alpha`, :math:`\rho`.
    beta : float
        Velocity of the step.

    Returns
    -------
    Interval
        :math:`\lambda_a, \lambda_b` in nm; the cone misses the cap when
        :math:`\lambda_b \le \lambda_a`.

    Example
    -------
    A cap of 0.2 degree about 41.7 degrees, the cones of :math:`\beta = 1` in
    water of :math:`n` 1.35 at 350 nm to 1.33 at 610 nm (41.25 to 42.21
    degrees):

    >>> n = np.linspace(1.35, 1.33, 1041)
    >>> interval = crossing_interval(n_table=n, lambda0_nm=350.0, step_nm=0.25, alpha_rad=np.radians(41.7),
    ...                              rho_rad=np.radians(0.2), beta=1.0)
    >>> round(interval.lambda_a_nm, 1), round(interval.lambda_b_nm, 1)
    (434.2, 542.5)
    """
    alpha_high = min(alpha_rad + rho_rad, 0.5 * np.pi - GRAZING_MARGIN_RAD)
    lambda_a = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0_nm, step_nm=step_nm,
                                         n=1.0 / (beta * np.cos(alpha_high)))
    lambda_b = wavelength_of_phase_index(n_table=n_table, lambda0_nm=lambda0_nm, step_nm=step_nm,
                                         n=1.0 / (beta * np.cos(max(alpha_rad - rho_rad, 0.0))))
    return Interval(lambda_a_nm=lambda_a, lambda_b_nm=lambda_b)


@njit(cache=True, nogil=True, inline="always")
def light_per_nm(w0: float, w2: float, n: float, lambda_nm: float, efficiency_g: float, mu_per_m: float,
                 r_m: float) -> float:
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
def sharp_ring_light(lambda_nm: float, r_m: float, alpha_rad: float, rho_rad: float, beta: float, w0: float,
                     w2: float, tables: Tables) -> NodeLight:
    r"""Integrand of the sharp ring at one wavelength, without the prefactor (step 5).

    .. math::
        S\,\varepsilon g\, e^{-\mu_t r}\,
        \frac{\sqrt{\rho^2 - (\theta - \alpha)^2}}{\sin\theta},
        \qquad \cos\theta = \frac{1}{\beta n(\lambda)} .

    Parameters
    ----------
    lambda_nm : float
        :math:`\lambda`, nm.
    r_m, alpha_rad, rho_rad : float
        The pair: :math:`r` (m), :math:`\alpha`, :math:`\rho` (rad).
    beta, w0, w2 : float
        The piece: velocity and light coefficients (nm).
    tables : Tables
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
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> node = sharp_ring_light(lambda_nm=400.0, r_m=10.0, alpha_rad=np.radians(41.7), rho_rad=0.0216, beta=1.0,
    ...                         w0=1e4, w2=-1e4, tables=tables)
    >>> node.crosses, round(node.light, 6), round(node.group_speed, 4)
    (True, 0.000133, 0.2178)
    """
    i, u = grid_position(lambda_nm=lambda_nm, lambda0_nm=tables.lambda0_nm, step_nm=tables.step_nm,
                         last=len(tables.n_phase) - 2)
    n = interpolate(tables.n_phase, i, u)
    cos_theta = 1.0 / (beta * n)
    if cos_theta >= 1.0:
        return NodeLight(crosses=False, light=0.0, group_speed=0.0)
    # the chord: sqrt(rho^2 - (theta - alpha)^2)
    deviation = np.arccos(cos_theta) - alpha_rad
    chord_squared = rho_rad * rho_rad - deviation * deviation
    if chord_squared <= 0.0:
        return NodeLight(crosses=False, light=0.0, group_speed=0.0)
    light = (light_per_nm(w0=w0, w2=w2, n=n, lambda_nm=lambda_nm,
                          efficiency_g=interpolate(tables.efficiency_g, i, u),
                          mu_per_m=interpolate(tables.mu_per_m, i, u), r_m=r_m)
             * np.sqrt(chord_squared / (1.0 - cos_theta * cos_theta)))
    return NodeLight(crosses=True, light=light, group_speed=C_VACUUM_M_PER_NS / interpolate(tables.n_group, i, u))


@njit(cache=True, nogil=True, inline="always")
def end_piece_node(low_nm: float, span_nm: float, x: float, weight: float) -> Node:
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
def inner_piece_node(low_nm: float, span_nm: float, x: float, weight: float) -> Node:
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
def add_to_bins(bins: np.ndarray, j: int, light: float, t_emit_ns: float, r_m: float, group_speed: float,
                radius_m: float, clock: Clock) -> None:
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
def sort_in_place(values: np.ndarray, count: int) -> None:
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
