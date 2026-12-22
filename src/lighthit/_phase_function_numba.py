r"""Compiled access to a tabulated phase function: value, azimuth integrals, random angle.

Why
---
Order 1 and the Monte Carlo checks need the phase function millions of times
inside compiled loops. The Henyey-Greenstein (HG) function has closed
formulas for all of it (:func:`lighthit._receiver_first_numba.hg_azimuth_integrals`).
Every other function comes here as a :class:`PhaseTable`, made once by
:meth:`lighthit.phase_functions.PhaseFunction.table`. The azimuth integrals
are the expensive part: a quadrature per call costs about 20 times the
closed HG form, a cubic lookup in a table of two variables about as much as
that form (``tests/test_phase_functions.py`` checks the lookup against the
quadrature).

Notation
--------
=========================  =========================  ==========================
symbol                     name in the code           unit
=========================  =========================  ==========================
:math:`\chi`               scattering angle           rad
:math:`x`                  ``x``,                     1
                           :math:`1 - \cos\chi`
:math:`y(x)`               ``grid_coordinate``        1
:math:`x_n,\ x_f`          ``near``, ``far``: values  1
                           of :math:`x` on a cone at
                           :math:`\varphi = 0`
                           and :math:`\pi`
:math:`p`                  phase function             1/sr
:math:`J_k`                azimuth integrals,         1/sr
                           :math:`k = 0..3`
:math:`u`                  ``share``, light           1
                           scattered by more than
                           :math:`\chi`
=========================  =========================  ==========================

Method
------
1. **Grid** (:func:`grid_coordinate`). The nodes are uniform in

   .. math::
       y(x) = \ln x + a x, \qquad a = 4 ,

   logarithmic in the forward peak and nearly uniform in :math:`\cos\chi`
   at large angles, from :data:`SMALLEST_X` to 2. Below the first node the
   first value is used.
2. **Lookup** (:func:`cubic_cell`): the cubic polynomial through the four
   nodes around the point.
3. **Azimuth integrals** (:func:`azimuth_integrals`). On a cone whose
   scattering cosine is :math:`z_0 + z_1\cos\varphi`,

   .. math::
       J_k = \int_0^\pi p\,\cos^k\varphi\,d\varphi, \qquad
       x(\varphi) = x_n\cos^2\tfrac\varphi2 + x_f\sin^2\tfrac\varphi2,

   depend on :math:`x_n = 1 - z_0 - z_1` and :math:`x_f = 1 - z_0 + z_1`
   only and are read from their table over :math:`(y(x_n), y(x_f))`.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - the same functions, slowly
    def njit(*args, **kwargs):
        return lambda function: function

#: First node of the grid in :math:`x = 1 - \cos\chi`; the scattering angle
#: there is 0.001 degrees, ten times below the core of
#: :data:`lighthit.phase_functions.CORE_ANGLE_DEG`.
SMALLEST_X = 1.5e-10

#: Factor :math:`a` of the grid coordinate :math:`y = \ln x + a x`. At
#: :math:`x = 2` the step in :math:`x` is :math:`dy/(a + 1/2)`, nine times
#: finer than on a logarithmic grid.
LINEAR_FACTOR = 4.0


class PhaseTable(NamedTuple):
    r"""A phase function as the compiled loops take it.

    Attributes
    ----------
    density_per_sr : (N,) array
        :math:`p` at the nodes, 1/sr.
    azimuth_per_sr : (M, M, 4) array
        :math:`J_k(x_n, x_f)` at the nodes, 1/sr.
    share_x : (K,) array
        :math:`x` beyond which the share :math:`u` of the light is
        scattered, at :math:`K` equal steps of :math:`u` from 0 to 1.
    """
    density_per_sr: np.ndarray
    azimuth_per_sr: np.ndarray
    share_x: np.ndarray


class CubicCell(NamedTuple):
    """First of the four nodes around a point and their weights."""
    first: int
    w0: float
    w1: float
    w2: float
    w3: float


@njit(cache=True)
def grid_coordinate(x: float) -> float:
    r"""Step 1: :math:`y(x) = \ln x + a x`, with :math:`x` kept inside the grid.

    Example
    -------
    >>> round(grid_coordinate(1.0), 12)
    4.0
    """
    inside = min(2.0, max(SMALLEST_X, x))
    return math.log(inside) + LINEAR_FACTOR * inside


#: Ends of the grid in :math:`y`.
FIRST_Y = math.log(SMALLEST_X) + LINEAR_FACTOR * SMALLEST_X
LAST_Y = math.log(2.0) + LINEAR_FACTOR * 2.0


@njit(cache=True)
def cubic_cell(x: float, nodes: int) -> CubicCell:
    r"""Step 2: the four nodes around :math:`y(x)` and the weights of the cubic through them.

    With :math:`t` the distance from the second node in steps,
    :math:`w_0 = -t(t-1)(t-2)/6`, :math:`w_1 = (t+1)(t-1)(t-2)/2`,
    :math:`w_2 = -(t+1)t(t-2)/2`, :math:`w_3 = (t+1)t(t-1)/6`.

    Parameters
    ----------
    x : float
        :math:`1 - \cos\chi`.
    nodes : int
        Nodes of the grid.

    Returns
    -------
    CubicCell

    Example
    -------
    The weights add to 1:

    >>> cell = cubic_cell(0.3, 100)
    >>> round(cell.w0 + cell.w1 + cell.w2 + cell.w3, 12)
    1.0
    """
    position = (grid_coordinate(x) - FIRST_Y) / (LAST_Y - FIRST_Y) * (nodes - 1)
    first = min(nodes - 4, max(0, int(position) - 1))
    t = position - first - 1
    return CubicCell(first,
                     -t * (t - 1) * (t - 2) / 6,
                     (t + 1) * (t - 1) * (t - 2) / 2,
                     -(t + 1) * t * (t - 2) / 2,
                     (t + 1) * t * (t - 1) / 6)


@njit(cache=True)
def phase_density(x: float, table: PhaseTable) -> float:
    r"""Phase function :math:`p` at :math:`x = 1 - \cos\chi`, 1/sr.

    Example
    -------
    >>> from lighthit.phase_functions import Rayleigh
    >>> water = Rayleigh(depolarization=0.0)
    >>> round(phase_density(1.0, water.table()) * 16 * np.pi / 3, 6)
    1.0
    """
    values = table.density_per_sr
    cell = cubic_cell(x, values.shape[0])
    i = cell.first
    return cell.w0 * values[i] + cell.w1 * values[i + 1] + cell.w2 * values[i + 2] + cell.w3 * values[i + 3]


@njit(cache=True)
def azimuth_integrals(z0: float, z1: float, table: PhaseTable) -> np.ndarray:
    r"""Step 3: :math:`J_k = \int_0^\pi p(z_0 + z_1\cos\varphi)\cos^k\varphi\,d\varphi`, :math:`k = 0..3`.

    Parameters
    ----------
    z0, z1 : float
        The scattering cosine on the cone is :math:`z_0 + z_1\cos\varphi`.
    table : PhaseTable

    Returns
    -------
    (4,) array
        :math:`J_k`, 1/sr.

    Example
    -------
    An isotropic function gives :math:`J_0 = 1/4` and :math:`J_2 = 1/8`:

    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> np.abs(azimuth_integrals(0.2, 0.3, HenyeyGreenstein(0.0).table())).round(9).tolist()
    [0.25, 0.0, 0.125, 0.0]
    """
    values = table.azimuth_per_sr
    nodes = values.shape[0]
    near = cubic_cell(1 - z0 - z1, nodes)
    far = cubic_cell(1 - z0 + z1, nodes)
    near_weight = (near.w0, near.w1, near.w2, near.w3)
    far_weight = (far.w0, far.w1, far.w2, far.w3)
    result = np.zeros(4)
    for i in range(4):
        for j in range(4):
            weight = near_weight[i] * far_weight[j]
            for k in range(4):
                result[k] += weight * values[near.first + i, far.first + j, k]
    return result


class PhaseBound(NamedTuple):
    r"""Upper bounds of a phase function in steps (:meth:`lighthit.phase_functions.PhaseFunction.bound`).

    Attributes
    ----------
    density_per_sr : (N,) array
        :math:`\sup_{x' \ge x_i} p(x')` at the nodes of the grid in :math:`y`, 1/sr.
    angle_integral_per_sr : (N,) array
        Upper bound of :math:`\int_{\chi_i}^{\pi} p\,d\chi` there, 1/sr.
    """
    density_per_sr: np.ndarray
    angle_integral_per_sr: np.ndarray


@njit(cache=True)
def node_before(x: float, nodes: int) -> int:
    """A node of the grid in :math:`y` at or before ``x``: a bound taken there holds at ``x``.

    Example
    -------
    >>> node_before(0.0, 1001), node_before(2.0, 1001)
    (0, 999)
    """
    position = (grid_coordinate(x) - FIRST_Y) / (LAST_Y - FIRST_Y) * (nodes - 1)
    # one node back: the rounding of the position never takes the node after x
    return min(nodes - 1, max(0, int(position) - 1))


@njit(cache=True)
def density_upper(x: float, bound: PhaseBound) -> float:
    """Upper bound of the density at and beyond ``x``, 1/sr."""
    return bound.density_per_sr[node_before(x, bound.density_per_sr.shape[0])]


@njit(cache=True)
def angle_integral_over_sine_upper(theta: float, bound: PhaseBound) -> float:
    r"""Upper bound of :math:`H(\theta) = \frac{1}{\sin\theta}\int_\theta^\pi p\,d\chi`, 1/sr; ``inf`` at 0.

    The smaller of the stored integral and of the largest density times
    :math:`\pi - \theta`, which stays finite at :math:`\theta = \pi`.

    Example
    -------
    >>> from lighthit.phase_functions import Mixture, HenyeyGreenstein
    >>> isotropic = Mixture([HenyeyGreenstein(0.0)], [1.0]).bound()
    >>> 1.0 <= angle_integral_over_sine_upper(math.pi / 2, isotropic) / (1 / 8) < 1.06
    True
    """
    if not theta > 0.0:
        return math.inf
    half_sine = math.sin(theta / 2)
    x = 2 * half_sine * half_sine
    backward = math.pi - theta
    sine = math.sin(theta)
    # sin(b)/b >= 1 - b^2/6
    ratio = backward / sine if backward > 1e-4 else 1 + backward * backward
    integral = bound.angle_integral_per_sr[node_before(x, bound.angle_integral_per_sr.shape[0])]
    uniform = density_upper(x, bound) * ratio
    if backward <= 1e-4:
        return uniform
    return min(uniform, integral / sine)


@njit(cache=True)
def scattered_cosine(share: float, table: PhaseTable) -> float:
    r"""Scattering cosine beyond whose angle the share :math:`u` of the light goes.

    With :math:`u` uniform on [0, 1] the cosine follows the phase function.
    :math:`x` is linear in :math:`u` between the nodes of ``share_x``.

    Example
    -------
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> round(scattered_cosine(0.25, HenyeyGreenstein(0.0).table()), 9)
    -0.5
    """
    nodes = table.share_x
    position = min(1.0, max(0.0, share)) * (nodes.shape[0] - 1)
    i = min(nodes.shape[0] - 2, int(position))
    fraction = position - i
    return 1 - ((1 - fraction) * nodes[i] + fraction * nodes[i + 1])
