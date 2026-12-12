r"""Upper bounds of order 1 of straight pieces at one OM, to leave out pieces safely.

Why
---
The order-1 atlas of the primary (:mod:`lighthit.muon.track_first_atlas`)
does not cover every piece at every OM: a piece outside its radii, or the
part of a piece beyond its source range, needs the direct integral of
:mod:`lighthit.muon.muon_integral`, a full spectral and angular
quadrature per piece and OM. Most of these pieces are far from the OM and bring nothing. The route
(:mod:`lighthit.muon.universal_primary`) ranks them by an upper bound of
their order-1 charge and leaves out the weakest while the sum of their
bounds stays below a budget (``tail_budget_pe`` = 1e-6 pe). Because the
values are upper bounds, the charge left out is below the budget.

The bounds hold for the wavelength nodes of the kernel (positive weights);
they do not bound the error of that spectral rule against the continuous
spectrum. A factor :math:`1 + 128\epsilon` or :math:`1 + 64\epsilon` and
``nextafter`` cover the roundoff of the formulas (:data:`BOUND_ROUNDOFF`);
this is no interval arithmetic.

Notation
--------
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`b`                  wavelength node                      1
:math:`\mu_s,\ \mu_t`      scattering, extinction at :math:`b`  1/m
:math:`g`                  HG anisotropy, :math:`0 \le g < 1`   1
:math:`p(\cos\chi)`        HG phase function                    1/sr
:math:`p_{max}`            :math:`p(1) = (1 + g)/(4\pi(1 -      1/sr
                           g)^2)`
:math:`A_{max}`            :math:`\sum_\ell |\alpha_\ell|(2\ell  1
                           + 1)/4\pi \ge \max_x |A(x)|`
:math:`A_{OM},\ a`         collection area, glass radius        m\ :sup:`2`, m
:math:`N_b`                photons of a piece at node           1
                           :math:`b`, :math:`c_0 s_{0,b} + c_2
                           s_{2,b}`
:math:`Y_b`                :math:`N_b/L`, photons per metre     1/m
:math:`\theta_c`           Cherenkov angle,                     rad
                           :math:`\cos\theta_c = 1/(\beta n_b)`
:math:`z_-,\ z_+`          coordinates of the OM centre from    m
                           the piece's end and start along it
:math:`\rho`               distance of the OM centre from the   m
                           line of the piece
:math:`r`                  distance of the glass from the       m
                           piece, :math:`|\cdot| - a`
:math:`\theta_-,\           angles between the piece and the     rad
\theta_+`                  direction to the OM centre, at its
                           start (:math:`\arctan(\rho/z_+)`) and
                           at its end (:math:`\arctan(\rho/
                           z_-)`); :math:`\theta_- \le
                           \theta_+`
:math:`\delta`             angle between the cone and the       rad
                           directions to the glass
:math:`\mu_1,\ \mu_2`      the two decay rates of the           1/m
                           convolution :math:`I`
:math:`K_0,\ I_0`          modified Bessel functions            1
=========================  ===================================  ==========

Method
------
Order 1 of one photon direction (*pencil*) :math:`\hat s_0` at distance
:math:`r` from the OM, at the angle :math:`\theta` to it, is
(:mod:`lighthit.prompt`, "Order 1 of one pencil")

.. math::
    N_1 = \frac{\mu_s}{r\sin\theta}\int_\theta^\pi d\chi\, e^{-\mu_t S}\,
          p(\cos\chi)\, A, \qquad S \ge r .

1. **Optics** of the nodes (:func:`lighthit.prompt.spectral_tables`),
   :math:`A_{max}` (:func:`acceptance_upper`) and :math:`p_{max}`.
   **The factor** :math:`4 A_{OM}`. A plane wave of fluence :math:`F` from
   the direction :math:`\hat s` gives the charge :math:`F A_{OM} A(\hat
   s\cdot\hat n)` and sends :math:`F\pi a^2` photons into the glass.
   *Assumption*: the probability that a photon entering the glass is
   detected depends on its direction only, not on where it enters. Then it
   is :math:`A_{OM} A/(\pi a^2) \le A_{OM} A_{max}/(\pi a^2)` for every
   field. The photons that cross a surface element :math:`dS` are at most
   the scalar fluence :math:`\Phi` times :math:`dS` (:math:`|\cos| \le
   1`), so at most :math:`4\pi a^2 \Phi_{max}` enter the glass, and

   .. math::
       q \le \frac{A_{OM} A_{max}}{\pi a^2}\, 4\pi a^2\, \Phi_{max}
         = 4 A_{OM} A_{max} \Phi_{max} .

   :math:`\Phi_{max}` is bounded at the distance :math:`r = r_{min} - a`
   of the nearest point of the glass, with the angles widened by the cap
   :math:`\arcsin(a/r_{min})` seen from the piece. The PMT of a real OM
   sees one hemisphere of the glass better than the other; the assumption
   then holds only for the largest probability over the entry points, and
   ``tests/test_track_first_bounds.py`` checks the bound against the
   order 1 of the glass tables, which carry that dependence.
2. **Finite-ray bound** (:func:`first_scattering_segment_bounds`). The
   directions from the piece to the glass lie within :math:`\delta` of no
   pencil of the cone:

   .. math::
       \delta = \max(0,\ \theta_- - \theta_c,\ \theta_c - \theta_+) -
       \arcsin(a/r_{min}) .

   For :math:`\delta > 0` the smaller of two bounds per pencil:

   a. :math:`S \ge r`, the angular integral in closed form
      (:func:`hg_angle_integral_over_sine_upper`, decreasing in
      :math:`\theta \ge \delta`):
      :math:`N_1 \le \mu_s e^{-\mu_t r}/r \cdot H(\delta)`;
   b. along a pencil from the point :math:`P` of the piece, scattered at
      the distance :math:`\ell` at :math:`X`, towards a point :math:`G` of
      the glass at :math:`|G - P| = r' \ge r` and at the angle
      :math:`\gamma \ge \delta` from the pencil: the second flight
      :math:`d = |G - X|` is at least the distance of :math:`G` from the
      pencil, :math:`d \ge d_{min} = r\sin\min(\delta, \pi/2)`; the
      scattering angle at :math:`X` is an exterior angle of the triangle
      :math:`PXG`, at least :math:`\gamma`, so :math:`p \le p(\cos\delta)`
      (HG decreases with the angle for :math:`g \ge 0`); and the projection
      of :math:`G - X` on :math:`G - P` gives
      :math:`d \ge r' - \ell\cos\gamma`, so
      :math:`\ell + d \ge r + (1 - \cos\delta)\ell` (projection). Then

      .. math::
          N_1 \le \mu_s\, p(\cos\delta)\,
          \frac{e^{-\mu_t r}}{\mu_t (1 - \cos\delta)\, d_{min}^2} .

   A piece whose directions to the glass cross the cone (:math:`\delta \le
   10^{-12}`, :data:`CONE_CROSSING_RAD`) gets :math:`\infty`: no finite
   bound of this kind.
3. **Infinite-line bound** (:func:`infinite_track_first_scattering_bounds`).
   The piece extended to an infinite line of the same :math:`Y_b`. Its
   direct fluence at the distance :math:`\rho_x` from the line is
   :math:`Y e^{-\mu_t\rho_x/\sin\theta_c}/(2\pi\rho_x\sin\theta_c)`. With
   :math:`p \le p_{max}` and the second flight
   :math:`\int dz\, e^{-\mu_t\sqrt{r_\perp^2 + z^2}}/(r_\perp^2 + z^2) \le
   \pi e^{-\mu_t r_\perp}/r_\perp` along the line,

   .. math::
       q_1 \le \frac{Y\mu_s p_{max}}{2\sin\theta_c}\,
       I\!\left(\rho;\ \mu_1 = \frac{\mu_t}{\sin\theta_c},\ \mu_2 = \mu_t\right),
       \qquad
       I(\rho; \mu_1, \mu_2) = \int d^2x\, \frac{e^{-\mu_1|x|}}{|x|}
       \frac{e^{-\mu_2|\rho - x|}}{|\rho - x|} = 2\pi I_0(d)K_0(c),

   :math:`c = \rho(\mu_1 + \mu_2)/2`, :math:`d = \rho(\mu_1 - \mu_2)/2`
   (elliptic coordinates), bounded by
   :func:`yukawa_convolution_elementary_upper` or
   :func:`yukawa_convolution_upper`. With :math:`\rho` the distance of the
   glass from the line, :math:`\rho_{centre} - a`, it is finite for a line
   that misses the glass, also where the cone crosses the OM.
4. **Combined** (:func:`combined_first_scattering_segment_bounds`): the
   smaller of 2 and 3 for every piece; the sum over the nodes
   :math:`\sum_b N_b \cdot (\ldots)` times :math:`4 A_{OM} A_{max}`.

``tests/test_track_first_bounds.py`` checks every bound against an
independent quadrature of the same integral, and against the order-1
charge of the glass tables on OMs. Docs: ``docs/muon-primary.md``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..sources import SpectralLightElements

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["SegmentBounds", "CONE_CROSSING_RAD", "ANTIPODAL_SERIES_RAD", "BOUND_ROUNDOFF",
           "LINE_BOUND_ROUNDOFF", "CONVOLUTION_RECTANGLES", "acceptance_upper",
           "hg_angle_integral_over_sine_upper", "yukawa_convolution_upper",
           "yukawa_convolution_elementary_upper", "first_scattering_segment_bounds",
           "infinite_track_first_scattering_bounds", "combined_first_scattering_segment_bounds"]

#: Smallest angle :math:`\delta` between the cone and the directions to the
#: glass for which the finite-ray bound is finite, rad (step 2). Error
#: balance: :math:`\delta` is a difference of angles up to :math:`\pi` from
#: ``arctan2``, ``arccos`` and ``arcsin``, each within about one ulp, so it
#: carries an absolute error :math:`f\epsilon\pi` with :math:`f` of a few
#: units, and :math:`1/(1 - \cos\delta)` a relative error
#: :math:`2f\epsilon\pi/\delta`. At :math:`\delta = 10^{-12} \approx
#: 1400\,\epsilon\pi` this is :math:`f/700`; below it the computed
#: :math:`\delta` has no correct digit. The value sets the angle where the
#: finite-ray bound is replaced by ``inf`` (and the infinite-line bound
#: takes over); near it the roundoff of :math:`\delta` exceeds the margin
#: :data:`BOUND_ROUNDOFF`, which is listed in ``docs/muon-primary.md``,
#: "Numbers to measure".
CONE_CROSSING_RAD = 1e-12

#: Angle :math:`x = \pi - \theta` below which :math:`x/\sin\theta` is taken
#: from its series :math:`1 + x^2/6 + 7x^4/360`, rad (step 2a). Error
#: balance: the series leaves out :math:`31x^6/15120`; the quotient
#: computed as ``(np.pi - theta)/sin(theta)`` has the relative error
#: :math:`|\pi - \mathrm{fl}(\pi)|/x \le \epsilon/x` (half an ulp of
#: :math:`\pi`). Both are equal at
#: :math:`x_0 = (15120\,\epsilon/31)^{1/7} = 1.4\times 10^{-2}`, where they
#: are :math:`1.6\times 10^{-14}`, below the margin :data:`BOUND_ROUNDOFF`
#: (:math:`2.8\times10^{-14}`).
ANTIPODAL_SERIES_RAD = (15120 / 31 * np.finfo(float).eps) ** (1 / 7)

#: Relative roundoff margin of a bound, :math:`1 + N\epsilon` with
#: :math:`N = 128` (steps 2-4). Derivation: every formula is a product and
#: quotient of at most about 20 factors, each with a relative error of at
#: most :math:`\epsilon/2` (an operation) or :math:`\epsilon` (``exp``,
#: ``sqrt``, ``sin``, ``arccos``), together below :math:`20\epsilon`; a sum
#: of :math:`n` positive terms adds :math:`(n - 1)\epsilon/2`. So
#: :math:`128\epsilon` covers sums of up to about 200 terms (rectangles
#: :math:`N` or wavelength nodes), and ``nextafter`` the last rounding.
#: :math:`\sin\theta_c = \sqrt{1 - \cos^2\theta_c}` has the relative error
#: :math:`\epsilon\cot^2\theta_c`, within the margin for
#: :math:`\sin^2\theta_c \gtrsim 0.02`.
BOUND_ROUNDOFF = 128 * np.finfo(float).eps

#: Relative roundoff margin of the infinite-line bound (step 3): it
#: multiplies the already padded :math:`I` by 7 factors (about
#: :math:`7\epsilon`) and sums the nodes, so half of
#: :data:`BOUND_ROUNDOFF` covers sums of up to about 100 nodes.
LINE_BOUND_ROUNDOFF = 64 * np.finfo(float).eps

#: Default number of rectangles of :func:`yukawa_convolution_upper`.
#: Any number gives a bound; more give a tighter one. Not measured: the
#: default route uses the elementary bound; the gain of more rectangles
#: needs a scan (``docs/muon-primary.md``, "Numbers to measure").
CONVOLUTION_RECTANGLES = 32


class SegmentBounds(NamedTuple):
    """Upper bounds of order 1 of every piece at one OM.

    Attributes
    ----------
    bounds_pe : (P,) array
        Upper bound of the order-1 charge of every piece, pe; ``inf`` where
        the method has no finite bound.
    metadata : dict
        The constants used (``acceptance_upper``, ``receiver_radius_m``,
        ...) and ``unsupported_pieces``, the number of infinite bounds.
    """
    bounds_pe: np.ndarray
    metadata: dict


def acceptance_upper(alpha: np.ndarray) -> float:
    r"""Upper bound :math:`A_{max}` of the acceptance on :math:`[-1, 1]` (step 1).

    .. math::
        |A(x)| = \Big|\sum_\ell \alpha_\ell \frac{2\ell + 1}{4\pi} P_\ell(x)\Big|
        \le \sum_\ell |\alpha_\ell| \frac{2\ell + 1}{4\pi} = A_{max},

    since :math:`|P_\ell(x)| \le 1`.

    Parameters
    ----------
    alpha : (L + 1,) array
        Legendre coefficients :math:`\alpha_\ell` (``kernel.acceptance()["alpha"]``), sr.

    Returns
    -------
    float
        :math:`A_{max}`.

    Example
    -------
    >>> acceptance_upper(np.array([4 * np.pi]))
    1.0
    """
    return float(np.sum(abs(alpha) * (2 * np.arange(len(alpha)) + 1)) / (4 * np.pi))


def hg_angle_integral_over_sine_upper(theta: np.ndarray, g: float) -> np.ndarray:
    r"""Upper bound :math:`H(\theta)` of :math:`\int_\theta^\pi p(\cos\chi)\, d\chi/\sin\theta` (step 2a).

    With :math:`v = \sin(\theta/2)`, :math:`d_0 = \sqrt{(1 - g)^2 + 4gv^2}`
    and :math:`d_1 = 1 + g`:

    .. math::
        H(\theta) = \frac{1 - g^2}{4\pi}\, \frac{\pi - \theta}{\sin\theta}\,
                    \frac{1 + v}{d_1 d_0 (d_0 + v d_1)} .

    Derivation: :math:`1 + g^2 - 2g\cos\chi = (1 - g)^2 + 4g\sin^2(\chi/2)`.
    On :math:`[\theta, \pi]` the concave :math:`\sin(\chi/2)` lies above its
    chord :math:`v + (1 - v)(\chi - \theta)/(\pi - \theta)`, and the
    integrand decreases with :math:`\sin(\chi/2)`; with the chord as the new
    variable :math:`s`,
    :math:`\int_v^1 ds\,((1 - g)^2 + 4gs^2)^{-3/2} = (1 - v^2)/(d_1 d_0(d_0 + v d_1))`.

    Parameters
    ----------
    theta : array
        :math:`\theta \in [0, \pi]`, rad.
    g : float
        HG anisotropy, :math:`0 \le g < 1`.

    Returns
    -------
    array
        :math:`H(\theta)`, 1/sr; ``inf`` at :math:`\theta = 0` (a pencil
        aimed at the OM).

    Notes
    -----
    Below :data:`ANTIPODAL_SERIES_RAD` from :math:`\pi`,
    :math:`(\pi - \theta)/\sin\theta` comes from its series; at :math:`\pi`
    the bound is :math:`(1 - g)/(4\pi(1 + g)^2)`, the exact limit. For
    :math:`g \ge 0` the exact integral decreases with :math:`\theta`
    (``tests/test_track_first_bounds.py``).

    Example
    -------
    At :math:`\theta = \pi` and :math:`g = 0` the exact value is :math:`1/(4\pi)`:

    >>> value = float(hg_angle_integral_over_sine_upper(np.pi, 0.0))
    >>> value >= 1 / (4 * np.pi), round(value * 4 * np.pi, 12)
    (True, 1.0)
    """
    theta = np.asarray(theta, float)
    if not np.isfinite(theta).all() or np.any(theta < 0) or np.any(theta > np.pi) or not 0 <= g < 1:
        raise ValueError("theta in [0,pi] and HG 0<=g<1 required")
    # (pi - theta)/sin(theta), by its series near pi
    backward = np.pi - theta
    ratio = np.ones_like(theta)
    regular = (theta > 0) & (backward > ANTIPODAL_SERIES_RAD)
    np.divide(backward, np.sin(theta), out=ratio, where=regular)
    small = backward <= ANTIPODAL_SERIES_RAD
    ratio[small] = 1 + backward[small] ** 2 / 6 + 7 * backward[small] ** 4 / 360
    # (1 - g^2)/(4 pi) * ratio * (1 + v)/(d1 d0 (d0 + v d1))
    v = np.sin(theta / 2)
    d0 = np.sqrt((1 - g) ** 2 + 4 * g * v * v)
    d1 = 1 + g
    norm = (1 - g * g) / (4 * np.pi)
    value = norm * ratio * (1 + v) / (d1 * d0 * (d0 + v * d1))
    value = np.nextafter(value * (1 + BOUND_ROUNDOFF), np.inf)
    return np.where(theta > 0, value, np.inf)


def yukawa_convolution_upper(impact_m: np.ndarray, first_extinction_per_m: np.ndarray,
                             extinction_per_m: np.ndarray, *, nodes: int = CONVOLUTION_RECTANGLES
                             ) -> np.ndarray:
    r"""Upper bound of :math:`I(\rho; \mu_1, \mu_2)` by left rectangles in the angle (step 3).

    For :math:`\mu_1 \ge \mu_2 > 0`

    .. math::
        I(\rho; \mu_1, \mu_2) = 4\int_0^{\pi/2} K_0\!\left(\rho\sqrt{\mu_1^2\sin^2 t +
        \mu_2^2\cos^2 t}\right) dt
        \le \frac{2\pi}{N}\sum_{k=0}^{N-1} \sqrt{\frac{\pi}{2x_k}}\, e^{-x_k},
        \qquad x_k = \rho\sqrt{\mu_1^2\sin^2 t_k + \mu_2^2\cos^2 t_k},\ t_k = \frac{\pi k}{2N} .

    The integrand decreases in :math:`t`, so the left rectangles lie above
    it, and :math:`K_0(x) = \int_0^\infty e^{-x\cosh u} du \le e^{-x}\sqrt{\pi/2x}`
    because :math:`\cosh u \ge 1 + u^2/2`.

    Parameters
    ----------
    impact_m : array
        :math:`\rho \ge 0`, m.
    first_extinction_per_m : array
        :math:`\mu_1 \ge \mu_2`, 1/m.
    extinction_per_m : array
        :math:`\mu_2 > 0`, 1/m.
    nodes : int
        :math:`N`.

    Returns
    -------
    array
        The bound, m\ :sup:`0` (:math:`I` is dimensionless); ``inf`` at
        :math:`\rho = 0`.

    Example
    -------
    >>> from scipy.special import k0
    >>> bool(yukawa_convolution_upper(10.0, 0.1, 0.1) >= 2 * np.pi * k0(1.0))
    True
    """
    if isinstance(nodes, bool) or not isinstance(nodes, (int, np.integer)) or nodes < 1:
        raise ValueError("nodes must be a positive integer")
    rho, mu_1, mu_2 = np.broadcast_arrays(np.asarray(impact_m, float), np.asarray(first_extinction_per_m, float),
                                          np.asarray(extinction_per_m, float))
    if (not all(np.isfinite(x).all() for x in (rho, mu_1, mu_2)) or np.any(rho < 0)
            or np.any(mu_2 <= 0) or np.any(mu_1 < mu_2)):
        raise ValueError("finite rho>=0 and mu_1>=mu_2>0 required")
    positive = rho > 0
    result = np.zeros_like(rho)
    safe_rho = np.where(positive, rho, 1.)
    for k in range(nodes):
        angle = (np.pi / 2) * (k / nodes)
        scale = np.hypot(mu_1 * np.sin(angle), mu_2 * np.cos(angle))
        x = safe_rho * scale
        result += np.sqrt(np.pi / (2 * x)) * np.exp(-x)
    result *= 2 * np.pi / nodes
    result = np.nextafter(result * (1 + BOUND_ROUNDOFF), np.inf)
    return np.where(positive, result, np.inf)


def yukawa_convolution_elementary_upper(impact_m: np.ndarray, first_extinction_per_m: np.ndarray,
                                        extinction_per_m: np.ndarray) -> np.ndarray:
    r"""Upper bound of :math:`I(\rho; \mu_1, \mu_2) = 2\pi I_0(d) K_0(c)` in closed form (step 3).

    .. math::
        I \le 2\pi\, e^{-\rho \mu_2}\, \sqrt{\frac{\pi}{2c}}\,
              \min\!\left(1, \sqrt{\frac{\pi}{8d}}\right),
        \qquad c = \rho\frac{\mu_1 + \mu_2}{2},\ d = \rho\frac{\mu_1 - \mu_2}{2},

    from :math:`e^{c}K_0(c) \le \sqrt{\pi/2c}` and
    :math:`e^{-d}I_0(d) = \frac1\pi\int_0^\pi e^{-2d\sin^2(t/2)}dt \le
    \min(1, \sqrt{\pi/8d})` (with :math:`\sin(t/2) \ge t/\pi` and the
    Gaussian integral extended to infinity); :math:`c - d = \rho\mu_2`.

    Parameters
    ----------
    impact_m : array
        :math:`\rho \ge 0`, m.
    first_extinction_per_m : array
        :math:`a \ge b`, 1/m.
    extinction_per_m : array
        :math:`b > 0`, 1/m.

    Returns
    -------
    array
        The bound; ``inf`` at :math:`\rho = 0`.

    Example
    -------
    For :math:`\mu_1 = \mu_2`, :math:`I = 2\pi K_0(\mu_2\rho)`:

    >>> from scipy.special import k0
    >>> bool(yukawa_convolution_elementary_upper(10.0, 0.1, 0.1) >= 2 * np.pi * k0(1.0))
    True
    """
    rho, mu_1, mu_2 = np.broadcast_arrays(np.asarray(impact_m, float), np.asarray(first_extinction_per_m, float),
                                          np.asarray(extinction_per_m, float))
    if (not all(np.isfinite(x).all() for x in (rho, mu_1, mu_2)) or np.any(rho < 0)
            or np.any(mu_2 <= 0) or np.any(mu_1 < mu_2)):
        raise ValueError("finite rho>=0 and mu_1>=mu_2>0 required")
    radius = np.where(rho > 0, rho, 1.)
    c = radius * (mu_1 + mu_2) / 2
    d = radius * (mu_1 - mu_2) / 2
    angular = np.minimum(1., np.sqrt(np.pi / (8 * np.maximum(d, np.finfo(float).tiny))))
    result = 2 * np.pi * np.exp(-radius * mu_2) * np.sqrt(np.pi / (2 * c)) * angular
    result = np.nextafter(result * (1 + BOUND_ROUNDOFF), np.inf)
    return np.where(rho > 0, result, np.inf)


def first_scattering_segment_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                    receiver_m: np.ndarray, *,
                                    effective_area_m2: float | None = None) -> SegmentBounds:
    r"""Finite-ray upper bound of order 1 of every piece at one OM (step 2).

    .. math::
        q_1 \le 4A_{OM}A_{max}\sum_b N_b\, \mu_s e^{-\mu_t r}
        \min\!\left(\frac{H(\delta)}{r},\
        \frac{p(\cos\delta)}{\mu_t(1 - \cos\delta)\, r^2\sin^2\min(\delta, \pi/2)}\right)

    for the nodes with :math:`\beta n_b > 1`;
    :math:`\delta = \max(0, \theta_- - \theta_c, \theta_c - \theta_+) - \arcsin(a/r_{min})`
    with :math:`\theta_-` at the start and :math:`\theta_+` at the end of
    the piece, :math:`r = r_{min} - a`, :math:`a` the glass radius.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Optics, acceptance, area of the first OM, glass radius.
    elements : lighthit.sources.SpectralLightElements
        The pieces, ``cone_model="spectral"``.
    receiver_m : (3,) array
        Centre of the OM, m.
    effective_area_m2 : float, optional
        :math:`A_{OM}`, m\ :sup:`2`; that of the first OM if omitted.

    Returns
    -------
    SegmentBounds
        Bounds in pe; ``inf`` where :math:`\delta \le` :data:`CONE_CROSSING_RAD`
        or :math:`r = 0` at a node with :math:`\beta n_b > 1`.

    Notes
    -----
    Needs :math:`0 \le g < 1` (step 2a).

    Example
    -------
    A muon 400 m before an OM at 30 m from its line, and one through the cone:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> far = lh.CherenkovTrack([0.0, 0.0, -400.0], [0.0, 0.0, 1.0], 100.0, cone_model="spectral")
    >>> near = lh.CherenkovTrack([0.0, 0.0, -50.0], [0.0, 0.0, 1.0], 100.0, cone_model="spectral")
    >>> pieces = lh.SpectralLightElements.joined(far.to_elements(step_m=100.0), near.to_elements(step_m=100.0))
    >>> bounds = first_scattering_segment_bounds(kernel, pieces, np.array([30.0, 0.0, 0.0])).bounds_pe
    >>> bool(np.isfinite(bounds[0])), bool(np.isinf(bounds[1]))
    (True, True)
    """
    from ..prompt import spectral_tables
    if elements.cone_model != "spectral":
        raise ValueError("bounds require a spectral cone")
    g = float(kernel.medium.g)
    if not 0 <= g < 1:
        raise ValueError("phase bound currently requires HG 0<=g<1")
    receiver = np.asarray(receiver_m, float)
    if receiver.shape != (3,) or not np.isfinite(receiver).all():
        raise ValueError("finite receiver required")

    # 1. optics, A_max, the area
    tables = spectral_tables(kernel)
    acceptance_max = acceptance_upper(np.asarray(kernel.acceptance()["alpha"]))
    area = float(kernel.detector.effective_area_m2[0] if effective_area_m2 is None else effective_area_m2)
    if not np.isfinite(area) or area < 0:
        raise ValueError("nonnegative finite detector area required")

    # 2. geometry: z_+ from the start, z_- from the end, rho, r_min; theta_- at the start, theta_+ at the end
    from_start_m = receiver - elements.start_m
    z_plus = np.sum(from_start_m * elements.direction, axis=1)
    z_minus = z_plus - elements.length_m
    rho = np.linalg.norm(from_start_m - z_plus[:, None] * elements.direction, axis=1)
    nearest = np.where(z_minus > 0, z_minus, np.where(z_plus < 0, -z_plus, 0.))
    r_min = np.hypot(rho, nearest)
    theta_minus = np.arctan2(rho, z_plus)
    theta_plus = np.arctan2(rho, z_minus)

    # angle delta between the cone and the directions to the glass, at every node
    phase = tables["phase_index"][None, :]
    emitting = elements.beta[:, None] * phase > 1
    cone = np.arccos(np.clip(1 / (elements.beta[:, None] * phase), -1., 1.))
    separation = np.maximum(0., np.maximum(theta_minus[:, None] - cone, cone - theta_plus[:, None]))
    surface_radius = kernel._receiver_contract()["radius_m"]
    cap = np.arcsin(np.minimum(1., surface_radius / np.maximum(r_min, np.finfo(float).tiny)))
    separation = np.maximum(0., separation - cap[:, None])
    # r = r_min - a, the distance of the glass
    glass_distance_m = np.maximum(0., r_min - surface_radius)
    area *= 4.     # 4 A_OM (step 1)
    distance = glass_distance_m[:, None] * np.sin(np.minimum(separation, np.pi / 2))
    known = (separation > CONE_CROSSING_RAD) & (glass_distance_m[:, None] > 0) & emitting
    response = np.full_like(distance, np.inf)
    response[~emitting] = 0.
    safe_distance = np.where(known, distance, 1.)
    safe_radius = np.maximum(glass_distance_m[:, None], np.finfo(float).tiny)
    extinction = tables["mut"][None, :]

    # 2b. mu_s p(cos delta) e^{-mu_t r} / (mu_t (1 - cos delta) d_min^2), 1 - cos delta = 2 sin^2(delta/2)
    one_minus_cos = np.where(known, 2 * np.sin(separation / 2) ** 2, 1.)
    phase_at_separation = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * np.cos(separation)) ** 1.5)
    integral = np.exp(-extinction * safe_radius) / (extinction * one_minus_cos * safe_distance ** 2)
    bounded = tables["mus"][None, :] * phase_at_separation * integral
    # 2a. mu_s e^{-mu_t r}/r H(delta); the smaller of the two
    angular = hg_angle_integral_over_sine_upper(np.where(known, separation, 1.), g)
    angle_bound = tables["mus"][None, :] * np.exp(-extinction * safe_radius) / safe_radius * angular
    bounded = np.minimum(bounded, angle_bound)
    response[known] = bounded[known]

    # 4 A_OM A_max sum_b N_b (...)
    photons = (elements.coefficient0[:, None] * tables["s0w"][None, :]
               + elements.coefficient2[:, None] * tables["s2w"][None, :])
    photons = np.maximum(photons, 0.)
    weighted = np.zeros_like(response)
    np.multiply(photons, response, out=weighted, where=photons > 0)
    bounds = area * acceptance_max * weighted.sum(axis=1)
    positive = bounds > 0
    bounds[positive] = np.nextafter(bounds[positive] * (1 + BOUND_ROUNDOFF), np.inf)
    return SegmentBounds(bounds_pe=bounds, metadata=dict(
        acceptance_upper=acceptance_max, spectral_nodes=len(tables["wavelength_nm"]),
        receiver_radius_m=surface_radius, receiver_surface_factor=4. if surface_radius else 1.,
        angular_integral_bound="HG sine-half-angle concavity chord; monotone pencil response",
        bound_scope="all-time q1 for supplied positive spectral quadrature",
        continuum_spectral_error_included=False, phase_function="HG",
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(bounds)))))


def infinite_track_first_scattering_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                           receiver_m: np.ndarray, *, effective_area_m2: float | None = None,
                                           quadrature_nodes: int = CONVOLUTION_RECTANGLES,
                                           convolution_method: str = "elementary") -> SegmentBounds:
    r"""Infinite-line upper bound of order 1 of every piece at one OM (step 3).

    .. math::
        q_1 \le 4A_{OM}A_{max}\sum_b \frac{Y_b\,\mu_s\, p_{max}}{2\sin\theta_c}\,
        I\!\left(\rho - a;\ \frac{\mu_t}{\sin\theta_c},\ \mu_t\right)

    with :math:`a` the glass radius

    over the nodes with :math:`\beta n_b > 1`, :math:`\mu_s > 0` and
    :math:`Y_b > 0`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Optics, acceptance, area of the first OM, glass radius.
    elements : lighthit.sources.SpectralLightElements
        The pieces, ``cone_model="spectral"``, of positive length.
    receiver_m : (3,) array
        Centre of the OM, m.
    effective_area_m2 : float, optional
        :math:`A_{OM}`, m\ :sup:`2`; that of the first OM if omitted.
    quadrature_nodes : int
        :math:`N` of :func:`yukawa_convolution_upper`.
    convolution_method : str
        ``"elementary"`` (:func:`yukawa_convolution_elementary_upper`) or
        ``"left-rectangle"`` (:func:`yukawa_convolution_upper`).

    Returns
    -------
    SegmentBounds
        Bounds in pe; ``inf`` for a line through the glass, 0 for a piece
        that emits nothing the OM can detect.

    Example
    -------
    The bound depends on the light per metre only; a piece twice as long
    with twice the light has the same bound:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> short = lh.CherenkovTrack([0.0, 0.0, -50.0], [0.0, 0.0, 1.0], 100.0, cone_model="spectral")
    >>> long = lh.CherenkovTrack([0.0, 0.0, -50.0], [0.0, 0.0, 1.0], 200.0, cone_model="spectral")
    >>> receiver = np.array([30.0, 0.0, 0.0])
    >>> a = infinite_track_first_scattering_bounds(kernel, short.to_elements(step_m=100.0), receiver)
    >>> b = infinite_track_first_scattering_bounds(kernel, long.to_elements(step_m=200.0), receiver)
    >>> bool(np.isclose(a.bounds_pe[0], b.bounds_pe[0], rtol=1e-14))
    True
    """
    from ..prompt import spectral_tables
    if convolution_method not in ("elementary", "left-rectangle"):
        raise ValueError("choose elementary or left-rectangle convolution bound")
    if elements.cone_model != "spectral":
        raise ValueError("bounds require wavelength-dependent Cherenkov cones")
    if not np.isfinite(elements.length_m).all() or np.any(elements.length_m <= 0):
        raise ValueError("positive finite segment lengths required")
    g = float(kernel.medium.g)
    if not np.isfinite(g) or abs(g) >= 1:
        raise ValueError("HG bound requires finite |g|<1")
    receiver = np.asarray(receiver_m, float)
    if receiver.shape != (3,) or not np.isfinite(receiver).all():
        raise ValueError("one finite receiver required")
    area = float(kernel.detector.effective_area_m2[0] if effective_area_m2 is None else effective_area_m2)
    if not np.isfinite(area) or area < 0:
        raise ValueError("finite nonnegative detector area required")

    # 1. optics, A_max, p_max
    tables = spectral_tables(kernel)
    if (np.any(tables["mus"] < 0) or np.any(tables["mut"] < tables["mus"])
            or np.any(tables["weight_nm"] < 0) or np.any(tables["efficiency"] < 0)):
        raise ValueError("nonnegative physical rates and spectral weights required")
    acceptance_max = acceptance_upper(np.asarray(kernel.acceptance()["alpha"], float))
    phase_max = (1 + abs(g)) / (4 * np.pi * (1 - abs(g)) ** 2)

    # 3. distance rho - a of the glass from the line
    from_start_m = receiver - elements.start_m
    z = np.sum(from_start_m * elements.direction, axis=1)
    rho = np.linalg.norm(from_start_m - z[:, None] * elements.direction, axis=1)
    surface_radius = kernel._receiver_contract()["radius_m"]
    rho = np.maximum(0., rho - surface_radius)
    area *= 4.     # 4 A_OM (step 1)

    # Y_b = N_b / L at the nodes that emit and scatter
    phase = tables["phase_index"][None, :]
    active = (elements.beta[:, None] * phase > 1) & (tables["mus"][None, :] > 0)
    coefficient0_per_m = elements.coefficient0[:, None] / elements.length_m[:, None]
    coefficient2_per_m = elements.coefficient2[:, None] / elements.length_m[:, None]
    photons = coefficient0_per_m * tables["s0w"][None, :] + coefficient2_per_m * tables["s2w"][None, :]
    active &= photons > 0

    # Y mu_s p_max / (2 sin theta_c) I(rho; mu_t/sin theta_c, mu_t)
    response = np.zeros_like(photons)
    if np.any(active) and area > 0 and acceptance_max > 0:
        cosine = 1 / (elements.beta[:, None] * phase)
        sine = np.sqrt(np.maximum(0., 1 - cosine * cosine))
        pieces, nodes = np.nonzero(active)
        mu_2 = tables["mut"][nodes]
        integral = (yukawa_convolution_elementary_upper(rho[pieces], mu_2 / sine[pieces, nodes], mu_2)
                    if convolution_method == "elementary" else
                    yukawa_convolution_upper(rho[pieces], mu_2 / sine[pieces, nodes], mu_2, nodes=quadrature_nodes))
        response[pieces, nodes] = (photons[pieces, nodes] * tables["mus"][nodes] * phase_max
                                   / (2 * sine[pieces, nodes]) * integral)
    bounds = area * acceptance_max * response.sum(axis=1)
    positive = bounds > 0
    bounds[positive] = np.nextafter(bounds[positive] * (1 + LINE_BOUND_ROUNDOFF), np.inf)
    return SegmentBounds(bounds_pe=bounds, metadata=dict(
        bound_scope="all-time q1 for supplied positive spectral quadrature",
        receiver_radius_m=surface_radius, receiver_surface_factor=4. if surface_radius else 1.,
        continuum_spectral_error_included=False, infinite_uniform_track_extension=True,
        convolution_method=convolution_method,
        convolution_left_rectangles=int(quadrature_nodes) if convolution_method == "left-rectangle" else None,
        K0_bound="exp(-x)*sqrt(pi/(2*x))", spectral_nodes=len(tables["wavelength_nm"]),
        acceptance_upper=acceptance_max, HG_upper=phase_max,
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(bounds)))))


def combined_first_scattering_segment_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                             receiver_m: np.ndarray, *, effective_area_m2: float | None = None,
                                             quadrature_nodes: int = CONVOLUTION_RECTANGLES,
                                             convolution_method: str = "elementary") -> SegmentBounds:
    """The smaller of the finite-ray and the infinite-line bound of every piece (step 4).

    Parameters
    ----------
    kernel, elements, receiver_m, effective_area_m2
        As :func:`first_scattering_segment_bounds`.
    quadrature_nodes, convolution_method
        As :func:`infinite_track_first_scattering_bounds`.

    Returns
    -------
    SegmentBounds
        Bounds in pe; the metadata keep those of both bounds (``ray``,
        ``infinite_line``) and ``line_tighter_pieces``.

    Notes
    -----
    In a band with :math:`\\mu_t = 0` the finite-ray formula gives 0/0; such
    a NaN is no bound and is replaced by ``inf`` before the minimum.

    Example
    -------
    A piece through the cone has no finite-ray bound, but a finite one from the line:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> near = lh.CherenkovTrack([0.0, 0.0, -50.0], [0.0, 0.0, 1.0], 100.0, cone_model="spectral")
    >>> result = combined_first_scattering_segment_bounds(kernel, near.to_elements(step_m=100.0),
    ...                                                   np.array([30.0, 0.0, 0.0]))
    >>> bool(np.isfinite(result.bounds_pe[0])), result.metadata["line_tighter_pieces"]
    (True, 1)
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        ray, ray_meta = first_scattering_segment_bounds(kernel, elements, receiver_m,
                                                        effective_area_m2=effective_area_m2)
    ray = np.where(np.isnan(ray), np.inf, ray)
    line, line_meta = infinite_track_first_scattering_bounds(
        kernel, elements, receiver_m, effective_area_m2=effective_area_m2,
        quadrature_nodes=quadrature_nodes, convolution_method=convolution_method)
    value = np.minimum(ray, line)
    return SegmentBounds(bounds_pe=value, metadata=dict(
        bound_scope=line_meta["bound_scope"], continuum_spectral_error_included=False,
        ray=ray_meta, infinite_line=line_meta, line_tighter_pieces=int(np.count_nonzero(line < ray)),
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(value)))))
