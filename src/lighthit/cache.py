r"""Grid, scattered orders and OM acceptance of the RTE tables.

Why
---
The directional tables (:mod:`lighthit.directional`) store the scattered light
of the RTE on a grid of distances and frequencies, keep the two scattered
orders apart, and are read by an OM through the Legendre coefficients of its
angular acceptance. These three conventions are shared by the tables, their
readers and the table builders; they live here, apart from the tables.

Notation
--------
=========================  ===========================  ==================
symbol                     name in the code             unit
=========================  ===========================  ==================
:math:`r_i`                ``CacheGrid.radii_m``        m
:math:`\omega_w`           ``CacheGrid.omega_per_ns``   rad/ns
:math:`x`                  cosine between the photon    1
                           direction of travel and the
                           OM axis :math:`\hat n`
:math:`A(x)`               ``acceptance``               1
:math:`\alpha_\lambda`     ``acceptance_coefficients``  sr
:math:`P_\lambda`          Legendre polynomial          1
=========================  ===========================  ==================

Method
------
1. **Grid** (:class:`CacheGrid`): the table holds its values at the distances
   :math:`r_i` (geometric, :meth:`CacheGrid.geometric`: the response falls
   by orders of magnitude, so it is interpolated in :math:`\ln r`) and at the
   frequencies :math:`\omega_w \ge 0`; :math:`\omega = 0` gives the charge.
2. **Orders** (:data:`MOMENT_ORDERS`): the last axis of a table holds the
   light scattered exactly once (with the HG phase function truncated at the
   degree :math:`L` of the angular system) and the light scattered two and
   more times.
3. **Acceptance** (:func:`acceptance_coefficients`): an OM counts a photon
   arriving in the direction :math:`\hat s` with the probability
   :math:`A(\hat s\cdot\hat n)`. Its Legendre coefficients

   .. math::
       \alpha_\lambda = 2\pi \int_{-1}^{1} A(x)\, P_\lambda(x)\, dx

   give back :math:`A(x) = \sum_\lambda \frac{2\lambda+1}{4\pi}\,\alpha_\lambda
   P_\lambda(x)` (:func:`lighthit.ballistic.acceptance_from_coefficients`),
   and by the addition theorem
   :math:`A(\hat s\cdot\hat n) = \sum_{\lambda\mu} \alpha_\lambda\,
   Y_{\lambda\mu}(\hat n)\, Y_{\lambda\mu}(\hat s)`: the OM weights the
   multipole :math:`(\lambda, \mu)` of the light at its centre by
   :math:`\alpha_\lambda Y_{\lambda\mu}(\hat n)`. An isotropic OM of unit
   efficiency has :math:`\alpha_0 = 4\pi` and no other coefficient; it
   counts the fluence of :class:`lighthit.green.PointGreenSolver`.

How the tables use the three: ``docs/directional-tables.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre, roots_legendre

from .angular import check_degree

#: Names of the scattered orders, in the order of the last axis of a table:
#: exactly one scattering (HG truncated at :math:`L`), two and more.
MOMENT_ORDERS = ("one_finite_L", "two_or_more")

#: Gauss-Legendre nodes of :func:`acceptance_coefficients`. The rule with
#: :math:`n` nodes integrates polynomials of degree :math:`2n - 1` exactly, so
#: for a cubic acceptance every :math:`\alpha_\lambda` with
#: :math:`\lambda \le 1020` is exact up to the rounding of the sum of 512
#: terms, below :math:`10^{-12}` (``tests/test_cache.py``).
ACCEPTANCE_QUADRATURE_ORDER = 512

#: Fewest radii of :meth:`CacheGrid.geometric`: a cubic spline through fewer
#: points is a polynomial of lower degree, and the interpolation error of
#: :mod:`lighthit.directional` is stated for cubics.
MIN_CUBIC_RADII = 4


def acceptance_coefficients(acceptance: Callable[[np.ndarray], np.ndarray], degree: int, *,
                            quadrature_order: int = ACCEPTANCE_QUADRATURE_ORDER) -> np.ndarray:
    r"""Legendre coefficients :math:`\alpha_\lambda` of an OM acceptance (step 3).

    .. math::
        \alpha_\lambda = 2\pi \int_{-1}^{1} A(x)\, P_\lambda(x)\, dx
        \approx 2\pi \sum_q w_q\, A(x_q)\, P_\lambda(x_q),

    with the Gauss-Legendre nodes :math:`x_q` and weights :math:`w_q`.

    Parameters
    ----------
    acceptance : callable
        :math:`A(x)`: maps an array of cosines between the photon direction
        of travel and the OM axis to the probability of counting the photon,
        nonnegative.
    degree : int
        Highest :math:`\lambda`.
    quadrature_order : int
        Number of Gauss-Legendre nodes.

    Returns
    -------
    (degree + 1,) array
        :math:`\alpha_\lambda`, sr.

    Example
    -------
    An isotropic OM of unit efficiency has :math:`\alpha_0 = 4\pi`; the
    acceptance :math:`(1 + x)/2` adds :math:`\alpha_1 = 2\pi/3`:

    >>> (acceptance_coefficients(isotropic_acceptance, 2) / np.pi).round(12) + 0.0
    array([4., 0., 0.])
    >>> (acceptance_coefficients(lambda x: (1 + x) / 2, 2) / np.pi).round(12) + 0.0
    array([2.        , 0.66666667, 0.        ])
    """
    degree = check_degree(degree, "degree")
    x, w = roots_legendre(int(quadrature_order))
    values = np.asarray(acceptance(x), dtype=float)
    if values.shape != x.shape or not np.isfinite(values).all():
        raise ValueError("acceptance must map an array of cosines to finite values")
    if np.any(values < 0):
        raise ValueError("acceptance must be nonnegative")
    ell = np.arange(degree + 1)
    return 2 * np.pi * (eval_legendre(ell[:, None], x[None, :]) * (w * values)).sum(axis=1)


def isotropic_acceptance(x: ArrayLike) -> np.ndarray:
    """Acceptance of an isotropic OM of unit efficiency, :math:`A(x) = 1`.

    Parameters
    ----------
    x : array
        Cosines.

    Returns
    -------
    array
        Ones of the shape of ``x``.

    Example
    -------
    >>> isotropic_acceptance([-1.0, 0.5])
    array([1., 1.])
    """
    return np.ones_like(np.asarray(x, dtype=float))


def checked_axis(values: ArrayLike, name: str, *, low: float | None = None,
                 high: float | None = None) -> np.ndarray:
    """An axis of a grid: a nonempty finite strictly increasing 1-D array within ``[low, high]``.

    Parameters
    ----------
    values : array
        The axis.
    name : str
        Its name, for the error messages.
    low, high : float, optional
        Bounds of the first and the last value.

    Returns
    -------
    (N,) array
        ``values`` as floats.

    Raises
    ------
    ValueError
        If any condition fails.

    Example
    -------
    >>> checked_axis([1, 2, 4], "radii_m", low=0.0)
    array([1., 2., 4.])
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite 1-D array")
    if len(values) > 1 and np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    if low is not None and values[0] < low:
        raise ValueError(f"{name} must not go below {low}")
    if high is not None and values[-1] > high:
        raise ValueError(f"{name} must not exceed {high}")
    return values


@dataclass(frozen=True)
class CacheGrid:
    r"""Distances and frequencies at which a table stores its values (step 1).

    Attributes
    ----------
    radii_m : (R,) array
        :math:`r_i`, positive and strictly increasing, m.
    omega_per_ns : (W,) array
        :math:`\omega_w`, nonnegative and strictly increasing, rad/ns. A
        table read for the charge needs :math:`\omega = 0`.

    Example
    -------
    >>> grid = CacheGrid.geometric(3.0, 300.0, n_radii=5, omega_per_ns=[0.0, 0.1])
    >>> grid.radii_m.round(3).tolist()
    [3.0, 9.487, 30.0, 94.868, 300.0]
    """
    radii_m: np.ndarray
    omega_per_ns: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "radii_m",
                           checked_axis(self.radii_m, "radii_m", low=np.nextafter(0, 1)))
        object.__setattr__(self, "omega_per_ns",
                           checked_axis(self.omega_per_ns, "omega_per_ns", low=0.0))

    @classmethod
    def geometric(cls, r_min_m: float, r_max_m: float, n_radii: int,
                  omega_per_ns: ArrayLike) -> "CacheGrid":
        r"""Grid with radii equally spaced in :math:`\ln r`.

        .. math::
            r_i = r_{min} \Big(\frac{r_{max}}{r_{min}}\Big)^{i/(n-1)},
            \qquad \Delta\ln r = \frac{\ln(r_{max}/r_{min})}{n - 1}.

        Parameters
        ----------
        r_min_m, r_max_m : float
            First and last radius, m, :math:`0 < r_{min} < r_{max}`.
        n_radii : int
            Number of radii :math:`n`, at least :data:`MIN_CUBIC_RADII`.
        omega_per_ns : array
            Frequencies, rad/ns.

        Returns
        -------
        CacheGrid

        Example
        -------
        >>> CacheGrid.geometric(1.0, 8.0, n_radii=4, omega_per_ns=0.0).radii_m
        array([1., 2., 4., 8.])
        """
        if not 0 < r_min_m < r_max_m:
            raise ValueError("Require 0 < r_min_m < r_max_m")
        check_degree(n_radii, "n_radii")
        if n_radii < MIN_CUBIC_RADII:
            raise ValueError(f"Cubic interpolation needs at least {MIN_CUBIC_RADII} radii")
        return cls(np.geomspace(r_min_m, r_max_m, n_radii),
                   np.atleast_1d(np.asarray(omega_per_ns, float)))
