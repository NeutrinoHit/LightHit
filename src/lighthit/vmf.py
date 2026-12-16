r"""The von Mises-Fisher distribution of a direction on the sphere.

Why
---
A Geant4 step of a charged particle is straight in the light elements, but the
particle inside it is scattered many times: its direction is spread about the
chord. In a shower, the directions of the steps of one piece of the axis are
spread about the axis. LightHit describes both spreads by the von Mises-Fisher
(vMF) distribution: :class:`lighthit.g4_source.StepSpread` gives each step its
concentration :math:`\kappa`, and :mod:`lighthit.shower_nodes` fits the
directions about the shower axis by a mixture of vMF distributions. The
direct ring (:mod:`lighthit.direct_ring`) folds the Cherenkov cone with it,
and the emission cells (:mod:`lighthit.emission_cells`) use its moments.

Notation
--------
=====================  ======================  ==========================================
symbol                 name in the code        meaning
=====================  ======================  ==========================================
:math:`\hat m`         mean direction          unit vector
:math:`\alpha`         angle to the mean       rad
:math:`x`              ``cosine``              :math:`\cos\alpha`
:math:`\kappa`         ``kappa``               concentration, :math:`\ge 0`
:math:`f`              density                 per steradian, 1/sr
:math:`r'`             ``mean_cosine``         :math:`\langle\cos\alpha\rangle`
:math:`s`              ``spread``              :math:`1 - r'`
:math:`A_\ell`         ``legendre``            :math:`\langle P_\ell(\cos\alpha)\rangle`
:math:`I_\nu`          Bessel function         modified, of the first kind
:math:`u`              ``uniform``             a number uniform on [0, 1)
=====================  ======================  ==========================================

Method
------
1. **Density** (:func:`log_density`). The density per steradian is

   .. math::
       f(\alpha) = \frac{\kappa\, e^{\kappa(\cos\alpha - 1)}}
                        {2\pi\,(1 - e^{-2\kappa})} .

   It is normalised: with :math:`d\Omega = 2\pi\, dx`,
   :math:`\int_{-1}^{1} \kappa e^{\kappa(x-1)}\, dx = 1 - e^{-2\kappa}`.
   For :math:`\kappa \to 0` it tends to the isotropic :math:`1/(4\pi)`; for
   :math:`\kappa \to \infty` it concentrates at :math:`\hat m`, with
   :math:`f \approx (\kappa/2\pi)\, e^{-\kappa\alpha^2/2}`, a Gaussian of
   variance :math:`1/\kappa` per transverse axis. ``kappa = inf`` is the
   sharp direction itself. :func:`mean_cosine`, :func:`moments`,
   :func:`legendre` and :func:`sample_cosine` accept it and return its
   limits; :func:`log_density` needs a finite :math:`\kappa`.
2. **Mean cosine** (:func:`mean_cosine`).

   .. math::
       r' = \langle\cos\alpha\rangle = \coth\kappa - \frac{1}{\kappa},

   from :math:`\frac{d}{d\kappa}\ln\int e^{\kappa x}dx
   = \frac{d}{d\kappa}\ln\frac{2\sinh\kappa}{\kappa}`.
3. **Transverse moment** (:func:`moments`). Along each of two axes
   :math:`\hat e \perp \hat m`,
   :math:`\langle(\hat d\cdot\hat e)^2\rangle = r'/\kappa`. Derivation:
   :math:`\langle\cos^2\alpha\rangle = (1 + 2A_2)/3` and
   :math:`A_2 = 1 - 3r'/\kappa` (step 5) give
   :math:`\langle\sin^2\alpha\rangle = 2r'/\kappa`, shared equally by the
   two axes.
4. **Concentration from the spread** (:func:`kappa_of_spread`). The inverse
   of step 2: :math:`\kappa` with :math:`1 - r'(\kappa) = s`, by Newton's
   method.
5. **Legendre coefficients** (:func:`legendre`). With the expansion
   :math:`e^{\kappa x} = \sum_\ell (2\ell + 1)\, i_\ell(\kappa)\, P_\ell(x)`,
   :math:`i_\ell(\kappa) = \sqrt{\pi/(2\kappa)}\, I_{\ell+1/2}(\kappa)`, and
   the orthogonality :math:`\int_{-1}^{1} P_\ell P_{\ell'}\, dx
   = 2\delta_{\ell\ell'}/(2\ell+1)`,

   .. math::
       A_\ell(\kappa) = \langle P_\ell(\cos\alpha)\rangle
           = \frac{i_\ell(\kappa)}{i_0(\kappa)}
           = \frac{I_{\ell+1/2}(\kappa)}{I_{1/2}(\kappa)} .

   :math:`A_0 = 1` and :math:`A_1 = r'`. The Bessel recurrence
   :math:`I_{\nu-1} - I_{\nu+1} = (2\nu/\kappa)\, I_\nu` at
   :math:`\nu = \ell + 1/2` gives

   .. math::
       A_{\ell+1} = A_{\ell-1} - \frac{2\ell + 1}{\kappa}\, A_\ell .

   A vMF spread multiplies the Legendre moments of a direction distribution
   by :math:`A_\ell` (the addition theorem of spherical harmonics); this is
   how a step spread enters the moments of :mod:`lighthit.shower_nodes`.
6. **Sampling** (:func:`sample_cosine`). The distribution of
   :math:`x = \cos\alpha` is :math:`\kappa e^{\kappa(x-1)}/(1 - e^{-2\kappa})`
   on :math:`[-1, 1]`, so the cumulative distribution of the angle is
   :math:`P(\alpha' \le \alpha) = (1 - e^{\kappa(x-1)})/(1 - e^{-2\kappa})`.
   Setting it to :math:`u` and solving for :math:`x` gives

   .. math::
       x = 1 + \frac{1}{\kappa}\ln\!\left(1 - u\,(1 - e^{-2\kappa})\right),

   and the azimuth about :math:`\hat m` is uniform.

The use in the direct ring: section "Order 0 of elements with a spread
direction" of ``docs/direct-ring.md``; the figures: :mod:`lighthit.figures.vmf`.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

#: The downward recurrence of :func:`legendre` starts at the degree
#: ``MILLER_START_FACTOR * L + MILLER_START_OFFSET`` = :math:`3L + 10`.
#: Starting at :math:`3L + 10` gives the same coefficients bit for bit as a
#: start at :math:`6L + 40` for :math:`L = 20, 40` and 400 values of
#: :math:`\kappa` spaced geometrically from :math:`10^{-3}` to 80
#: (``tests/test_vmf.py::test_miller_start_is_converged``), so the downward
#: recurrence has converged at :math:`3L + 10`.
MILLER_START_FACTOR = 3
MILLER_START_OFFSET = 10
#: :math:`\ln(1 - e^{-a})` is taken as ``log(-expm1(-a))`` for
#: :math:`a \le \ln 2` and as ``log1p(-exp(-a))`` above: each form is
#: accurate to a few rounding errors on its side of :math:`\ln 2`
#: (M. Mächler, "Accurately computing log(1 - exp(-\|a\|))", Rmpfr package
#: vignette, 2012). In :func:`log_density`, :math:`a = 2\kappa`.
LOG1MEXP_SWITCH = np.log(2.0)


class DirectionMoments(NamedTuple):
    r"""First two moments of a vMF direction (step 3 of the module docstring)."""

    #: :math:`r' = \langle\hat d\cdot\hat m\rangle`; 1 for :math:`\kappa = \infty`.
    mean_cosine: np.ndarray
    #: :math:`\langle(\hat d\cdot\hat e)^2\rangle = r'/\kappa` along each axis
    #: :math:`\hat e \perp \hat m`; 0 for :math:`\kappa = \infty`.
    transverse_second_moment: np.ndarray


def log_density(kappa: ArrayLike, cosine: ArrayLike) -> np.ndarray:
    r"""Logarithm of the vMF density per steradian at :math:`\cos\alpha`.

    .. math::
        \ln f = \ln\kappa - \ln 2\pi - \kappa - \ln(1 - e^{-2\kappa})
                + \kappa\cos\alpha ,

    the logarithm of step 1 of the module docstring, written so that it
    does not overflow for large :math:`\kappa`. For
    :math:`2\kappa \le \ln 2` (:data:`LOG1MEXP_SWITCH`) the first terms are
    taken together,

    .. math::
        \ln f = -\ln 2\pi - \kappa - \ln\frac{1 - e^{-2\kappa}}{\kappa}
                + \kappa\cos\alpha ,

    with ``-expm1(-2 kappa) / kappa`` (near 2 as :math:`\kappa \to 0`),
    so that :math:`\ln\kappa` cancels before rounding and :math:`\kappa
    \to 0` gives :math:`-\ln 4\pi`; above, the term
    :math:`\ln(1 - e^{-2\kappa})` is ``log1p(-exp(-2 kappa))``.

    Parameters
    ----------
    kappa : float or array
        Concentration, finite, :math:`\kappa > 0`. ``inf`` gives NaN.
    cosine : float or array
        :math:`\cos\alpha`, broadcast against ``kappa``.

    Returns
    -------
    array
        :math:`\ln f`, :math:`\ln(1/\mathrm{sr})`.

    Notes
    -----
    For :math:`10^{-300} \le \kappa \le 1` and :math:`\cos\alpha = -1,
    0.3, 1` :math:`f` differs from
    :math:`\kappa e^{\kappa(\cos\alpha - 1)}/(2\pi(1 - e^{-2\kappa}))`,
    evaluated with ``expm1``, by at most 2 rounding errors
    (``tests/test_vmf.py::test_log_density_error_for_small_kappa``).

    Example
    -------
    Nearly isotropic, :math:`f \approx 1/(4\pi)`; at :math:`\kappa =
    10^{-18}` the limit :math:`-\ln 4\pi` itself:

    >>> round(float(np.exp(log_density(1e-6, 0.3)) * 4 * np.pi), 6)
    1.0
    >>> bool(log_density(1e-18, 0.3) == -np.log(4 * np.pi))
    True
    """
    kappa = np.asarray(kappa, float)
    cosine = np.asarray(cosine, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        small = -np.log(2.0 * np.pi) - kappa - np.log(-np.expm1(-2.0 * kappa) / kappa) + kappa * cosine
        large = (np.log(kappa) - np.log(2.0 * np.pi) - kappa - np.log1p(-np.exp(-2.0 * kappa))
                 + kappa * cosine)
    return np.where(2.0 * kappa <= LOG1MEXP_SWITCH, small, large)


def mean_cosine(kappa: ArrayLike) -> np.ndarray:
    r"""Mean cosine :math:`r' = \langle\cos\alpha\rangle = \coth\kappa - 1/\kappa`.

    Parameters
    ----------
    kappa : float or array
        Concentration :math:`\kappa > 0`; ``inf`` for a sharp direction.

    Returns
    -------
    array
        :math:`r'`; 1 for :math:`\kappa = \infty`.

    Notes
    -----
    For :math:`\kappa \lesssim 10^{-4}` the difference loses digits
    (:math:`r' \approx \kappa/3`); LightHit does not need such wide spreads.

    Example
    -------
    At :math:`\kappa = 1`, :math:`\coth 1 - 1 = 1.313035 - 1 = 0.313035`:

    >>> round(float(mean_cosine(1.0)), 12), float(mean_cosine(np.inf))
    (0.313035285499, 1.0)
    """
    kappa = np.asarray(kappa, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(np.isfinite(kappa), 1.0 / np.tanh(kappa) - 1.0 / kappa, 1.0)


def moments(kappa: ArrayLike) -> DirectionMoments:
    r"""Mean cosine :math:`r'` and the transverse second moment :math:`r'/\kappa`.

    The direction :math:`\hat d` has :math:`\langle\hat d\cdot\hat m\rangle = r'`
    and :math:`\langle(\hat d\cdot\hat e)^2\rangle = r'/\kappa` along each axis
    :math:`\hat e \perp \hat m` (step 3 of the module docstring).

    Parameters
    ----------
    kappa : float or array
        Concentration :math:`\kappa > 0`; ``inf`` for a sharp direction.

    Returns
    -------
    DirectionMoments
        ``mean_cosine`` (1 for :math:`\kappa = \infty`) and
        ``transverse_second_moment`` (0 for :math:`\kappa = \infty`).

    Example
    -------
    >>> result = moments(np.array([10.0, np.inf]))
    >>> result.mean_cosine.round(6).tolist(), result.transverse_second_moment.round(6).tolist()
    ([0.9, 1.0], [0.09, 0.0])
    """
    kappa = np.asarray(kappa, float)
    r_prime = mean_cosine(kappa)
    with np.errstate(divide="ignore", invalid="ignore"):
        transverse = np.where(np.isfinite(kappa), r_prime / kappa, 0.0)
    return DirectionMoments(mean_cosine=r_prime, transverse_second_moment=transverse)


def _checked_spread(spread: ArrayLike) -> np.ndarray:
    """``spread`` as a float array; ValueError unless every value lies in [0, 1)."""
    spread = np.asarray(spread, float)
    if not np.all((spread >= 0.0) & (spread < 1.0)):
        raise ValueError(f"spread s = 1 - <cos alpha> must lie in [0, 1), got {spread}")
    return spread


def kappa_of_spread(spread: ArrayLike, *, rtol: float = 1e-13,
                    max_iterations: int = 100) -> np.ndarray:
    r"""Concentration :math:`\kappa` whose mean cosine is :math:`1 - s`.

    The equation :math:`1 - r'(\kappa) = s`, with
    :math:`\coth\kappa = 1 + 2e^{-2\kappa}/(1 - e^{-2\kappa})`, reads

    .. math::
        h(\kappa) = \frac{1}{\kappa}
                    - \frac{2e^{-2\kappa}}{1 - e^{-2\kappa}} - s = 0,
        \qquad
        h'(\kappa) = -\frac{1}{\kappa^2}
                     + \frac{4e^{-2\kappa}}{(1 - e^{-2\kappa})^2} .

    Newton's method starts at the approximation of Banerjee et al.,
    :math:`\kappa_0 = r(3 - r^2)/(1 - r^2)` with :math:`r = 1 - s`
    (A. Banerjee, I. S. Dhillon, J. Ghosh, S. Sra, J. Mach. Learn. Res. 6
    (2005) 1345, eq. 4.4 for three dimensions), written with
    :math:`1 - r^2 = s(1 + r)` to keep the digits of a small spread. A step
    never lowers :math:`\kappa` below half its value; the iteration stops
    when every step is below ``rtol`` times :math:`\kappa`.

    Parameters
    ----------
    spread : float or array
        :math:`s = 1 - \langle\cos\alpha\rangle`, :math:`0 \le s \le 0.98`
        (:math:`\kappa \gtrsim 0.05`). Above about 0.984 the round-off of
        :math:`h` exceeds ``rtol`` and the iteration raises. The step spread
        of Geant4 steps is at most ``base + slope`` = 0.65
        (:class:`lighthit.g4_source.StepSpread`).
    rtol : float
        Relative step at which the iteration stops: 450 times the double
        precision :math:`2.2\times 10^{-16}`, so that round-off cannot keep
        it from stopping. The mean cosine is then exact to :math:`10^{-15}`
        for :math:`s \le 0.65` and to :math:`5\times 10^{-15}` up to 0.98.
    max_iterations : int
        Newton steps before a ``RuntimeError``. At most 5 are needed for
        :math:`0 < s \le 0.98`; the default only guards against a loop.

    Returns
    -------
    array
        :math:`\kappa`, of the shape of ``spread``; ``inf`` where :math:`s = 0`.

    Raises
    ------
    ValueError
        If a spread is NaN, negative or at least 1 (:math:`r' \le 0`, no
        :math:`\kappa \ge 0`).
    RuntimeError
        If the iteration does not stop within ``max_iterations`` (spreads
        above about 0.984).

    Notes
    -----
    The range, the accuracy and the number of steps are checked by
    ``tests/test_vmf.py::test_kappa_of_spread_range_and_steps``.

    Example
    -------
    >>> kappa = kappa_of_spread(np.array([0.1, 0.0]))
    >>> kappa.round(6).tolist(), round(float(1 - mean_cosine(kappa[0])), 15)
    ([10.0, inf], 0.1)
    """
    spread = _checked_spread(spread)
    has_spread = spread > 0
    spread_kept = spread[has_spread]
    r = 1.0 - spread_kept

    # start: kappa_0 = r (3 - r^2) / (1 - r^2), with 1 - r^2 = s (1 + r)
    kappa = r * (3.0 - r * r) / (spread_kept * (1.0 + r))

    # Newton steps on h(kappa) = 1/kappa - 2 q / (1 - q) - s, q = e^{-2 kappa}
    for _ in range(max_iterations):
        q = np.exp(-2.0 * kappa)
        one_minus_q = -np.expm1(-2.0 * kappa)
        h = 1.0 / kappa - 2.0 * q / one_minus_q - spread_kept
        dh_dkappa = -1.0 / (kappa * kappa) + 4.0 * q / one_minus_q ** 2
        step = h / dh_dkappa
        kappa = np.maximum(kappa - step, 0.5 * kappa)
        if np.all(np.abs(step) <= rtol * kappa):
            break
    else:
        raise RuntimeError("kappa_of_spread did not converge")

    result = np.full(spread.shape, np.inf)
    result[has_spread] = kappa
    return result


def legendre(kappa: ArrayLike, degree: int) -> np.ndarray:
    r"""Legendre coefficients :math:`A_\ell(\kappa) = I_{\ell+1/2}(\kappa)/I_{1/2}(\kappa)`, :math:`\ell = 0..L`.

    :math:`A_\ell` is the mean of :math:`P_\ell(\cos\alpha)` (step 5 of the
    module docstring). Two recurrences compute it:

    * **upward**, where :math:`\kappa \ge 2L + 1`: from :math:`A_0 = 1`,
      :math:`A_1 = r'`,

      .. math::
          A_{\ell+1} = A_{\ell-1} - \frac{2\ell + 1}{\kappa}\, A_\ell .

      While :math:`(2\ell + 1)/\kappa \le 1` no step amplifies an error much.
    * **downward** below (Miller's method), for the ratios
      :math:`\rho_\ell = A_\ell/A_{\ell-1}`. Dividing the recurrence by
      :math:`A_\ell` gives

      .. math::
          \rho_\ell = \frac{\kappa}{2\ell + 1 + \kappa\,\rho_{\ell+1}},

      started at :math:`\rho = 0` at :math:`\ell = 3L + 10`
      (:data:`MILLER_START_FACTOR`, :data:`MILLER_START_OFFSET`); then
      :math:`A_\ell = \rho_1\rho_2\cdots\rho_\ell`.

    Against the Bessel ratios of ``scipy.special.ive`` the result agrees to
    :math:`10^{-14}` for :math:`L = 20` and :math:`10^{-12}` for
    :math:`L = 40`
    (``tests/test_vmf.py::test_legendre_against_bessel_ratios``).

    Parameters
    ----------
    kappa : float or array
        Concentration :math:`\kappa > 0`; ``inf`` gives :math:`A_\ell = 1`.
    degree : int
        Highest degree :math:`L`.

    Returns
    -------
    array, shape ``(degree + 1,) + kappa.shape``
        :math:`A_0, \dots, A_L`.

    Example
    -------
    At :math:`\kappa = 2`: :math:`A_1 = \coth 2 - 1/2 = 0.537315` and
    :math:`A_2 = A_0 - (3/2) A_1 = 0.194028`; for :math:`\kappa = \infty`
    every :math:`A_\ell = 1`:

    >>> legendre(np.array([2.0, np.inf]), 2).round(6).tolist()
    [[1.0, 1.0], [0.537315, 1.0], [0.194028, 1.0]]
    """
    kappa = np.asarray(kappa, float)
    coefficients = np.empty((degree + 1,) + kappa.shape)
    coefficients[0] = 1.0
    if degree == 0:
        return coefficients

    upward = kappa >= 2 * degree + 1
    coefficients[:, upward] = _legendre_upward(kappa[upward], degree)
    coefficients[:, ~upward] = _legendre_downward(kappa[~upward], degree)
    return coefficients


def _legendre_upward(kappa: np.ndarray, degree: int) -> np.ndarray:
    r""":math:`A_0..A_L` by :math:`A_{\ell+1} = A_{\ell-1} - (2\ell+1)/\kappa\, A_\ell`.

    Starts at :math:`A_0 = 1`, :math:`A_1 = r'`; ``degree`` :math:`\ge 1`.
    Shape ``(degree + 1,) + kappa.shape``.
    """
    rows = [np.ones_like(kappa), mean_cosine(kappa)]
    for ell in range(1, degree):
        rows.append(rows[ell - 1] - (2 * ell + 1) / kappa * rows[ell])
    return np.array(rows)


def _legendre_downward(kappa: np.ndarray, degree: int) -> np.ndarray:
    r""":math:`A_0..A_L` by Miller's downward recurrence of the ratios
    :math:`\rho_\ell = \kappa/(2\ell + 1 + \kappa\rho_{\ell+1})` and
    :math:`A_\ell = \rho_1\cdots\rho_\ell`; ``degree`` :math:`\ge 1`.
    Shape ``(degree + 1,) + kappa.shape``.
    """
    rho = np.zeros_like(kappa)
    ratios = np.empty((degree + 1,) + kappa.shape)
    for ell in range(MILLER_START_FACTOR * degree + MILLER_START_OFFSET, 0, -1):
        rho = kappa / (2 * ell + 1 + kappa * rho)
        if ell <= degree:
            ratios[ell] = rho
    ratios[0] = 1.0
    return np.cumprod(ratios, axis=0)


def sample_cosine(kappa: ArrayLike, uniform: ArrayLike) -> np.ndarray:
    r"""Cosine of the angle to the mean direction for uniform numbers :math:`u`.

    The inverse of the cumulative distribution of the angle,
    :math:`P(\alpha' \le \alpha) = u` (step 6 of the module docstring):

    .. math::
        x = 1 + \frac{1}{\kappa}\ln\!\left(1 - u\,(1 - e^{-2\kappa})\right).

    ``log1p`` and ``expm1`` keep the digits for small and large
    :math:`\kappa`. A direction is :math:`x\,\hat m + \sqrt{1 - x^2}\,
    (\cos\varphi\,\hat e_1 + \sin\varphi\,\hat e_2)` with a uniform azimuth
    :math:`\varphi`.

    Parameters
    ----------
    kappa : float or array
        Concentration :math:`\kappa > 0`; ``inf`` gives :math:`x = 1`.
    uniform : float or array
        :math:`u \in [0, 1)`, broadcast against ``kappa``.

    Returns
    -------
    array
        :math:`\cos\alpha \in (-1, 1]`.

    Example
    -------
    The median of :math:`\cos\alpha` for :math:`\kappa = 10`; with
    :math:`e^{-20}` negligible, :math:`x = 1 + \ln(1/2)/10 = 1 - 0.0693147
    = 0.930685`:

    >>> round(float(sample_cosine(10.0, 0.5)), 6)
    0.930685
    """
    kappa = np.asarray(kappa, float)
    u = np.asarray(uniform, float)
    return 1.0 + np.log1p(u * np.expm1(-2.0 * kappa)) / kappa
