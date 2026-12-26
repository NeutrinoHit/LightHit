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
===========================  ============================  ==================================  =====
symbol                       name in the code              meaning                             unit
===========================  ============================  ==================================  =====
:math:`b`                    node index                    wavelength node of the kernel       1
:math:`\mu_s,\ \mu_t`        ``tables["mus"]``,            scattering, extinction at           1/m
                             ``tables["mut"]``             :math:`b`
                             (``mu_s``, ``mu_t`` in the
                             functions)
:math:`n_b`                  ``n_phase``                   phase refractive index at           1
                                                           :math:`b`
:math:`g`                    ``g``                         HG anisotropy,                      1
                                                           :math:`0 \le g < 1`
:math:`p(\cos\chi)`          ``phase_at_delta``            phase function; the formulas        1/sr
                                                           below are those of HG, another
                                                           function gives its bounds as
                                                           arrays (``phase.bound()``)
:math:`p_{max}`              ``phase_max``                 :math:`p(1) = (1 + g)/(4\pi(1       1/sr
                                                           - g)^2)`
:math:`A_{max}`              ``acceptance_max``            :math:`\sum_\ell |\alpha_\ell|      1
                                                           (2\ell + 1)/4\pi \ge \max_x|A(x)|`
:math:`A_{OM}`               ``area_m2``                   collection area                     m\ :sup:`2`
:math:`a`                    ``glass_radius_m``            glass radius                        m
:math:`N_b`                  ``photons``                   photons of a piece at node          1
                                                           :math:`b`, :math:`c_0 s_{0,b} +
                                                           c_2 s_{2,b}`
:math:`Y_b`                  ``photons_per_m``             :math:`N_b/L`, photons per          1/m
                                                           metre
:math:`\theta_c`             ``theta_c``                   Cherenkov angle,                    rad
                                                           :math:`\cos\theta_c = 1/(\beta
                                                           n_b)`
:math:`z_+,\ z_-`            ``z_plus_m``, ``z_minus_m``   coordinates of the OM centre        m
                                                           from the start and from the
                                                           end of the piece along it
:math:`\rho`                 ``rho_m``                     distance of the OM centre from      m
                                                           the line of the piece
:math:`r_{min}`              ``r_min_m``                   distance of the OM centre from      m
                                                           the nearest point of the piece
:math:`r`                    ``glass_distance_m``          distance of the glass from the      m
                                                           piece, :math:`r_{min} - a`
:math:`\theta_-,\ \theta_+`  ``theta_minus``,              angles between the piece and        rad
                             ``theta_plus``                the direction to the OM centre,
                                                           at its start
                                                           (:math:`\arctan(\rho/z_+)`) and
                                                           at its end
                                                           (:math:`\arctan(\rho/z_-)`);
                                                           :math:`\theta_- \le \theta_+`
:math:`\delta`               ``delta``                     angle between the cone and the      rad
                                                           directions to the glass
:math:`d_{min}`              ``d_min_m``                   :math:`r\sin\min(\delta,            m
                                                           \pi/2)`, least second flight
:math:`\mu_1,\ \mu_2`        ``mu_1``, ``mu_2``            the two decay rates of the          1/m
                                                           convolution :math:`I`
:math:`Q^{line}_b`           ``line_response``             line bound of node :math:`b`        1/m\ :sup:`2`
:math:`K_0,\ I_0`            ``scipy`` Bessel functions    modified Bessel functions           1
===========================  ============================  ==================================  =====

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

   A point OM (:math:`a = 0`) sees the fluence itself,
   :math:`q \le A_{OM} A_{max} \Phi_{max}`, and takes the factor 1
   (:func:`receiver_surface_factor`).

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
       \delta = \max\bigl(0,\ \max(0,\ \theta_- - \theta_c,\ \theta_c - \theta_+) -
       \arcsin(a/r_{min})\bigr) .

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
4. **Combined** (:func:`combined_first_scattering_segment_bounds`): for
   every piece the smaller of the two bounds, each already summed over the
   nodes,

   .. math::
       q_1 \le 4 A_{OM} A_{max}\,\min\!\left(\sum_b N_b R^{ray}_b,\
       \sum_b Q^{line}_b\right),
       \qquad Q^{line}_b = \frac{Y_b\mu_s p_{max}}{2\sin\theta_c}\,I ,

   with :math:`R^{ray}_b` the bound per photon of step 2 and
   :math:`Q^{line}_b` the bound of node :math:`b` of step 3, which has the
   photons per metre :math:`Y_b` in it already (:math:`Q^{line}_b = N_b
   R^{line}_b` with :math:`R^{line}_b = Q^{line}_b/N_b` per photon, a
   ratio the code does not form). Each sum is a bound by itself, so the
   minimum of the sums is one too; it is not the sum of per-node minima.

The step comments of the functions use these numbers: ``# 1. optics``,
``# 2. ray``, ``# 3. line``, ``# 4. combine``.

``tests/test_track_first_bounds.py`` checks every bound against an
independent quadrature of the same integral, and against the order-1
charge of the glass tables on OMs. Docs: ``docs/muon-primary.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..phase_functions import HenyeyGreenstein
from ..sources import SpectralLightElements

if TYPE_CHECKING:
    from ..phase_functions import PhaseFunction
    from ..transport import TransportKernel

__all__ = ["SegmentBounds", "PieceGeometry", "ConeSeparation", "RECEIVER_AREA_FACTOR", "CONE_CROSSING_RAD", "DELTA_ROUNDOFF_RAD", "ANTIPODAL_SERIES_RAD", "BOUND_ROUNDOFF",
           "LINE_BOUND_ROUNDOFF", "CONVOLUTION_RECTANGLES", "acceptance_upper",
           "hg_angle_integral_over_sine_upper", "yukawa_convolution_upper",
           "yukawa_convolution_elementary_upper", "first_scattering_segment_bounds",
           "infinite_track_first_scattering_bounds", "combined_first_scattering_segment_bounds",
           "receiver_surface_factor", "checked_receiver", "checked_area_m2", "piece_geometry", "photons_at_nodes", "round_up", "cone_separation",
           "ray_response", "ray_metadata", "line_response", "line_metadata", "ConvolutionArguments",
           "checked_ray_inputs", "checked_line_inputs", "BoundInputs", "BoundOptics", "bound_optics",
           "check_nonnegative_rates", "ray_bounds_pe", "line_bounds_pe"]

#: The factor 4 of :math:`4 A_{OM}` (step 1), derived in the Method: at most
#: :math:`4\pi a^2 \Phi_{max}` photons enter the glass, against :math:`\pi a^2`
#: in the probability of detection. A point OM (:math:`a = 0`) takes the
#: factor 1: its charge is :math:`A_{OM}\int A\,d\Phi \le A_{OM} A_{max}
#: \Phi_{max}` (:func:`receiver_surface_factor`).
RECEIVER_AREA_FACTOR = 4.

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
#: takes over). Near it this relative error is far above the margin
#: :data:`BOUND_ROUNDOFF`, so the bound does not rely on that margin for
#: :math:`\delta`: it is evaluated at :math:`\delta` less its absolute
#: roundoff, :data:`DELTA_ROUNDOFF_RAD`.
CONE_CROSSING_RAD = 1e-12

#: Absolute roundoff of the computed :math:`\delta`, rad (step 2):
#: :math:`8\epsilon\pi`. Error balance: :math:`\delta` comes from four
#: angles in :math:`[0, \pi]` (two ``arctan2``, ``arccos``, ``arcsin``), each
#: within one ulp, at most :math:`2\epsilon \le \epsilon\pi`, and three
#: differences, each rounded by half an ulp of a value up to :math:`\pi`,
#: at most :math:`\epsilon\pi/2`: together :math:`5.5\,\epsilon\pi`, below
#: :math:`8\epsilon\pi = 5.6\times 10^{-15}`. The finite-ray bound decreases
#: with :math:`\delta`, so evaluated at :math:`\delta -` this angle it holds
#: for every true angle the computed one may stand for. The roundoff of the
#: positions that give :math:`\rho` and :math:`z_\pm` is not included.
#: :func:`piece_geometry` subtracts the piece start :math:`\mathbf{s}` from
#: the OM centre :math:`\mathbf{p}` first, so the positions enter as the
#: difference: the angles move by about
#: :math:`\epsilon|\mathbf{p} - \mathbf{s}|/r_{min}`, below this angle while
#: :math:`|\mathbf{p} - \mathbf{s}| \le 8\pi r_{min}`. The code does not
#: check this condition; it holds for pieces whose start is within about
#: 25 :math:`r_{min}` of the OM, as for the pieces of a track at one OM.
DELTA_ROUNDOFF_RAD = 8 * np.finfo(float).eps * np.pi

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
#: :math:`\sin^2\theta_c \gtrsim 0.02`, that is :math:`\beta n_b \gtrsim
#: 1.01`. The code does not check this: a node with :math:`\beta n_b` closer
#: to 1 than that is covered by the margin only in part (``sin_theta_c`` of
#: :func:`line_response`).
BOUND_ROUNDOFF = 128 * np.finfo(float).eps

#: Relative roundoff margin of the infinite-line bound (step 3): it
#: multiplies the already padded :math:`I` by 7 factors (about
#: :math:`7\epsilon`) and sums the nodes, so half of
#: :data:`BOUND_ROUNDOFF` covers sums of up to about 100 nodes.
LINE_BOUND_ROUNDOFF = 64 * np.finfo(float).eps

#: Default number of rectangles of :func:`yukawa_convolution_upper`.
#: Any number gives a bound; more give a tighter one. At impacts of 3-300 m and
#: attenuation lengths of 10-50 m the bound with 32 is 1.01-1.50 of the
#: integral, with 8 up to 2.03, with 128 no more than 1.49; the elementary bound
#: of the default route is 1.01-1.56 (``python scripts/muon_bound_settings.py``).
CONVOLUTION_RECTANGLES = 32


class SegmentBounds(NamedTuple):
    """Upper bounds of order 1 of every piece at one OM.

    Attributes
    ----------
    bounds_pe : (P,) array
        Upper bound of the order-1 charge of every piece, pe; ``inf`` where
        the method has no finite bound.
    metadata : dict
        The constants used and ``unsupported_pieces``, the number of
        infinite bounds. Keys of the finite-ray bound (:func:`ray_metadata`):
        ``acceptance_upper``, ``spectral_nodes``, ``receiver_radius_m``,
        ``receiver_surface_factor``, ``angular_integral_bound``,
        ``bound_scope``, ``continuum_spectral_error_included``,
        ``phase_function``, ``unsupported_pieces``. Keys of the
        infinite-line bound (:func:`line_metadata`): ``bound_scope``,
        ``receiver_radius_m``, ``receiver_surface_factor``,
        ``continuum_spectral_error_included``,
        ``infinite_uniform_track_extension``, ``convolution_method``,
        ``convolution_left_rectangles``, ``K0_bound``, ``spectral_nodes``,
        ``acceptance_upper``, ``HG_upper``, ``unsupported_pieces``. Keys of
        the combined bound: ``bound_scope``,
        ``continuum_spectral_error_included``, ``ray``, ``infinite_line``
        (the two records), ``line_tighter_pieces``, ``unsupported_pieces``.

    The class stays a ``NamedTuple``: callers unpack it as
    ``bounds, metadata = ...``.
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


def round_up(value: np.ndarray, margin: float) -> np.ndarray:
    r"""The next double above :math:`\text{value}\,(1 + \text{margin})`: a bound that holds after roundoff (steps 2-4).

    Parameters
    ----------
    value : array_like
        A computed bound, nonnegative.
    margin : float
        :data:`BOUND_ROUNDOFF` or :data:`LINE_BOUND_ROUNDOFF`.

    Returns
    -------
    array

    Example
    -------
    >>> bool(round_up(1.0, 0.0) > 1.0)
    True
    """
    return np.nextafter(value * (1 + margin), np.inf)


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
    value = round_up(value, BOUND_ROUNDOFF)
    return np.where(theta > 0, value, np.inf)


@dataclass(frozen=True)
class ConvolutionArguments:
    r"""The checked arguments of :math:`I(\rho; \mu_1, \mu_2)`, broadcast to one shape.

    Attributes
    ----------
    rho_m : array
        :math:`\rho \ge 0`, m.
    mu_1_per_m, mu_2_per_m : arrays
        :math:`\mu_1 \ge \mu_2 > 0`, 1/m.
    """
    rho_m: np.ndarray
    mu_1_per_m: np.ndarray
    mu_2_per_m: np.ndarray


def checked_convolution_arguments(impact_m: np.ndarray, first_extinction_per_m: np.ndarray,
                                  extinction_per_m: np.ndarray) -> ConvolutionArguments:
    r"""Broadcast :math:`\rho, \mu_1, \mu_2` and check :math:`\rho \ge 0`, :math:`\mu_1 \ge \mu_2 > 0`, finite (step 3).

    Parameters
    ----------
    impact_m, first_extinction_per_m, extinction_per_m : array_like
        :math:`\rho` (m), :math:`\mu_1`, :math:`\mu_2` (1/m).

    Returns
    -------
    ConvolutionArguments
        Broadcast to one shape.

    Example
    -------
    >>> arguments = checked_convolution_arguments(10.0, [0.2, 0.1], 0.1)
    >>> arguments.rho_m.tolist(), arguments.mu_1_per_m.tolist(), arguments.mu_2_per_m.tolist()
    ([10.0, 10.0], [0.2, 0.1], [0.1, 0.1])
    >>> checked_convolution_arguments(10.0, 0.05, 0.1)
    Traceback (most recent call last):
    ...
    ValueError: finite rho>=0 and mu_1>=mu_2>0 required
    """
    rho, mu_1, mu_2 = np.broadcast_arrays(np.asarray(impact_m, float), np.asarray(first_extinction_per_m, float),
                                          np.asarray(extinction_per_m, float))
    if (not all(np.isfinite(x).all() for x in (rho, mu_1, mu_2)) or np.any(rho < 0)
            or np.any(mu_2 <= 0) or np.any(mu_1 < mu_2)):
        raise ValueError("finite rho>=0 and mu_1>=mu_2>0 required")
    return ConvolutionArguments(rho_m=rho, mu_1_per_m=mu_1, mu_2_per_m=mu_2)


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
    arguments = checked_convolution_arguments(impact_m, first_extinction_per_m, extinction_per_m)
    rho, mu_1, mu_2 = arguments.rho_m, arguments.mu_1_per_m, arguments.mu_2_per_m
    positive = rho > 0
    result = np.zeros_like(rho)
    safe_rho = np.where(positive, rho, 1.)
    for k in range(nodes):
        angle = (np.pi / 2) * (k / nodes)
        scale = np.hypot(mu_1 * np.sin(angle), mu_2 * np.cos(angle))
        x = safe_rho * scale
        result += np.sqrt(np.pi / (2 * x)) * np.exp(-x)
    result *= 2 * np.pi / nodes
    result = round_up(result, BOUND_ROUNDOFF)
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
        :math:`\mu_1 \ge \mu_2`, 1/m.
    extinction_per_m : array
        :math:`\mu_2 > 0`, 1/m.

    Returns
    -------
    array
        The bound (dimensionless); ``inf`` at :math:`\rho = 0`.

    Example
    -------
    For :math:`\mu_1 = \mu_2`, :math:`I = 2\pi K_0(\mu_2\rho)`:

    >>> from scipy.special import k0
    >>> bool(yukawa_convolution_elementary_upper(10.0, 0.1, 0.1) >= 2 * np.pi * k0(1.0))
    True
    """
    arguments = checked_convolution_arguments(impact_m, first_extinction_per_m, extinction_per_m)
    rho, mu_1, mu_2 = arguments.rho_m, arguments.mu_1_per_m, arguments.mu_2_per_m
    safe_rho = np.where(rho > 0, rho, 1.)
    c = safe_rho * (mu_1 + mu_2) / 2
    d = safe_rho * (mu_1 - mu_2) / 2
    angular = np.minimum(1., np.sqrt(np.pi / (8 * np.maximum(d, np.finfo(float).tiny))))
    result = 2 * np.pi * np.exp(-safe_rho * mu_2) * np.sqrt(np.pi / (2 * c)) * angular
    result = round_up(result, BOUND_ROUNDOFF)
    return np.where(rho > 0, result, np.inf)


@dataclass(frozen=True)
class PieceGeometry:
    r"""Where the OM sits relative to each straight piece (steps 2-3).

    Attributes
    ----------
    z_plus_m, z_minus_m : (P,) arrays
        :math:`z_+`, :math:`z_-`: coordinates of the OM centre along the
        piece from its start and from its end, m (:math:`z_- = z_+ - L`).
    rho_m : (P,) array
        :math:`\rho`, distance of the OM centre from the line of the piece, m.
    r_min_m : (P,) array
        :math:`r_{min}`, distance of the OM centre from the nearest point of
        the piece, m.
    theta_minus, theta_plus : (P,) arrays
        :math:`\theta_- = \arctan(\rho/z_+)`, :math:`\theta_+ =
        \arctan(\rho/z_-)`, rad.
    """
    z_plus_m: np.ndarray
    z_minus_m: np.ndarray
    rho_m: np.ndarray
    r_min_m: np.ndarray
    theta_minus: np.ndarray
    theta_plus: np.ndarray


@dataclass(frozen=True)
class ConeSeparation:
    r"""The nodes that emit and the angle :math:`\delta` between the cone and the glass (step 2).

    Attributes
    ----------
    emitting : (P, B) bool array
        :math:`\beta n_b > 1`: the node has a Cherenkov cone.
    delta : (P, B) array
        :math:`\delta \ge 0`, rad.
    """
    emitting: np.ndarray
    delta: np.ndarray


def receiver_surface_factor(glass_radius_m: float) -> float:
    r"""The factor of :math:`A_{OM}` in the bounds: :data:`RECEIVER_AREA_FACTOR` for a glass, 1 for a point OM (step 1).

    A glass of radius :math:`a > 0` takes in at most :math:`4\pi a^2
    \Phi_{max}` photons against the :math:`\pi a^2` of the detection
    probability (Method, step 1). A point OM sees the fluence directly,
    :math:`q = A_{OM}\int A\,d\Phi \le A_{OM} A_{max}\Phi_{max}`, so the
    factor 4 would make its bound 4 times looser than recorded.

    Parameters
    ----------
    glass_radius_m : float
        :math:`a`, m.

    Returns
    -------
    float

    Example
    -------
    >>> receiver_surface_factor(0.216), receiver_surface_factor(0.0)
    (4.0, 1.0)
    """
    return RECEIVER_AREA_FACTOR if glass_radius_m > 0 else 1.


def checked_receiver(receiver_m: np.ndarray, message: str) -> np.ndarray:
    """The OM centre as a float array of shape (3,), or a ``ValueError`` with ``message``.

    Parameters
    ----------
    receiver_m : array_like
        Centre of the OM, m.
    message : str
        Text of the error.

    Returns
    -------
    (3,) array

    Example
    -------
    >>> checked_receiver([30.0, 0.0, 0.0], "one finite receiver required").tolist()
    [30.0, 0.0, 0.0]
    >>> checked_receiver([30.0, 0.0], "one finite receiver required")
    Traceback (most recent call last):
    ...
    ValueError: one finite receiver required
    """
    receiver = np.asarray(receiver_m, float)
    if receiver.shape != (3,) or not np.isfinite(receiver).all():
        raise ValueError(message)
    return receiver


def checked_area_m2(kernel: TransportKernel, effective_area_m2: float | None, message: str) -> float:
    r""":math:`A_{OM}`: the given area, or that of the first OM of the kernel; a ``ValueError`` with ``message`` if negative or not finite.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its first OM gives the default.
    effective_area_m2 : float or None
        :math:`A_{OM}`, m\ :sup:`2`.
    message : str
        Text of the error.

    Returns
    -------
    float
        :math:`A_{OM}`, m\ :sup:`2`.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> checked_area_m2(kernel, 2.0, "area required")
    2.0
    >>> checked_area_m2(kernel, -1.0, "area required")
    Traceback (most recent call last):
    ...
    ValueError: area required
    """
    area = float(kernel.detector.effective_area_m2[0] if effective_area_m2 is None else effective_area_m2)
    if not np.isfinite(area) or area < 0:
        raise ValueError(message)
    return area


def piece_geometry(elements: SpectralLightElements, receiver: np.ndarray) -> PieceGeometry:
    r"""The coordinates of the OM centre relative to every piece (steps 2-3).

    With the piece start :math:`\mathbf{s}`, the unit axis :math:`\mathbf{a}`,
    the length :math:`L` and the OM centre :math:`\mathbf{p}`,

    .. math::
        z_+ = (\mathbf{p} - \mathbf{s})\cdot\mathbf{a}, \quad z_- = z_+ - L, \quad
        \rho = |\mathbf{p} - \mathbf{s} - z_+\mathbf{a}|, \quad
        r_{min} = \begin{cases} \sqrt{\rho^2 + z_-^2} & z_- > 0 \\
        \sqrt{\rho^2 + z_+^2} & z_+ < 0 \\ \rho & \text{otherwise}\end{cases}

    and :math:`\theta_- = \arctan2(\rho, z_+)`, :math:`\theta_+ =
    \arctan2(\rho, z_-)`.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The pieces.
    receiver : (3,) array
        Centre of the OM, m.

    Returns
    -------
    PieceGeometry

    Example
    -------
    A piece of 4 m along :math:`z` from the origin, the OM at
    :math:`(3, 0, 2)` beside its middle: :math:`z_+ = 2`, :math:`z_- = -2`,
    :math:`\rho = r_{min} = 3`; :math:`\theta_- = \arctan(3/2)`,
    :math:`\theta_+ = \pi - \arctan(3/2)`.

    >>> from types import SimpleNamespace
    >>> piece = SimpleNamespace(start_m=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
    ...                         length_m=np.array([4.0]))
    >>> geometry = piece_geometry(piece, np.array([3.0, 0.0, 2.0]))
    >>> geometry.z_plus_m.tolist(), geometry.z_minus_m.tolist(), geometry.rho_m.tolist(), geometry.r_min_m.tolist()
    ([2.0], [-2.0], [3.0], [3.0])
    >>> round(float(geometry.theta_minus[0] + geometry.theta_plus[0]), 12) == round(float(np.pi), 12)
    True
    """
    from_start_m = receiver - elements.start_m
    z_plus_m = np.sum(from_start_m * elements.direction, axis=1)
    z_minus_m = z_plus_m - elements.length_m
    rho_m = np.linalg.norm(from_start_m - z_plus_m[:, None] * elements.direction, axis=1)
    nearest_m = np.where(z_minus_m > 0, z_minus_m, np.where(z_plus_m < 0, -z_plus_m, 0.))
    return PieceGeometry(z_plus_m=z_plus_m, z_minus_m=z_minus_m, rho_m=rho_m, r_min_m=np.hypot(rho_m, nearest_m),
                         theta_minus=np.arctan2(rho_m, z_plus_m), theta_plus=np.arctan2(rho_m, z_minus_m))


def photons_at_nodes(coefficient0: np.ndarray, coefficient2: np.ndarray, tables: dict) -> np.ndarray:
    r""":math:`N_b = c_0 s_{0,b} + c_2 s_{2,b}`: photons of every piece at every wavelength node (steps 2-3).

    Pass :math:`c_0/L` and :math:`c_2/L` to get the photons per metre
    :math:`Y_b`.

    Parameters
    ----------
    coefficient0, coefficient2 : (P,) arrays
        :math:`c_0`, :math:`c_2`.
    tables : dict
        ``spectral_tables`` of the kernel: weights ``s0w``, ``s2w``.

    Returns
    -------
    (P, B) array

    Example
    -------
    >>> tables = dict(s0w=np.array([2.0, 3.0]), s2w=np.array([1.0, 1.0]))
    >>> photons_at_nodes(np.array([1.0]), np.array([-1.0]), tables).tolist()
    [[1.0, 2.0]]
    """
    return coefficient0[:, None] * tables["s0w"][None, :] + coefficient2[:, None] * tables["s2w"][None, :]


def cone_separation(geometry: PieceGeometry, *, beta: np.ndarray, n_phase: np.ndarray,
                    glass_radius_m: float) -> ConeSeparation:
    r"""The nodes that emit, and the angle :math:`\delta` between the cone and the directions to the glass (step 2).

    .. math::
        \cos\theta_c = \frac{1}{\beta n_b}, \qquad
        \delta = \max\bigl(0,\ \max(0,\ \theta_- - \theta_c,\ \theta_c - \theta_+)
        - \arcsin(a/r_{min})\bigr),

    for the nodes with :math:`\beta n_b > 1`.

    Parameters
    ----------
    geometry : PieceGeometry
        From :func:`piece_geometry`.
    beta : (P,) array
        :math:`\beta` of every piece.
    n_phase : (1, B) array
        :math:`n_b`, phase refractive index at the nodes.
    glass_radius_m : float
        :math:`a`, m.

    Returns
    -------
    ConeSeparation

    Example
    -------
    A piece seen at 45 degrees from both its ends (:math:`\theta_- =
    \theta_+ = \pi/4`) for a cone of :math:`\cos\theta_c = 1/1.5`
    (:math:`\theta_c = 0.841` rad) and a glass of radius 0.1 m at
    :math:`r_{min} = \sqrt{18}`: the cone is outside the piece by
    :math:`\theta_c - \theta_+ = 0.0557` rad, and the glass cap
    :math:`\arcsin(0.1/\sqrt{18}) = 0.0236` rad is taken off,
    :math:`\delta = 0.0321` rad.

    >>> geometry = PieceGeometry(z_plus_m=np.array([3.0]), z_minus_m=np.array([3.0]), rho_m=np.array([3.0]),
    ...                          r_min_m=np.array([np.sqrt(18.0)]), theta_minus=np.array([np.pi / 4]),
    ...                          theta_plus=np.array([np.pi / 4]))
    >>> result = cone_separation(geometry, beta=np.array([1.0]), n_phase=np.array([[1.5]]), glass_radius_m=0.1)
    >>> bool(result.emitting[0, 0])
    True
    >>> round(float(result.delta[0, 0]), 4)
    0.0321
    """
    emitting = beta[:, None] * n_phase > 1
    theta_c = np.arccos(np.clip(1 / (beta[:, None] * n_phase), -1., 1.))
    delta = np.maximum(0., np.maximum(geometry.theta_minus[:, None] - theta_c, theta_c - geometry.theta_plus[:, None]))
    cap = np.arcsin(np.minimum(1., glass_radius_m / np.maximum(geometry.r_min_m, np.finfo(float).tiny)))
    return ConeSeparation(emitting=emitting, delta=np.maximum(0., delta - cap[:, None]))


def density_beyond(delta: np.ndarray, phase: PhaseFunction) -> np.ndarray:
    r"""Largest density at and beyond ``delta``, 1/sr: the HG density itself, or the bound of another function.

    Example
    -------
    >>> round(float(density_beyond(np.pi / 2, HenyeyGreenstein(0.0))) * 4 * np.pi, 12)
    1.0
    """
    if isinstance(phase, HenyeyGreenstein):
        g = phase.g
        return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * np.cos(delta)) ** 1.5)
    return phase.largest_beyond(2 * np.sin(np.asarray(delta) / 2) ** 2)


def angle_integral_upper(delta: np.ndarray, phase: PhaseFunction) -> np.ndarray:
    r"""Bound of :math:`H` at and beyond ``delta``, 1/sr: the closed HG form, or the integral of the largest density.

    For a density that never increases with the angle,
    :math:`H(\theta) = \frac{\pi - \theta}{\sin\theta}\langle p\rangle_{[\theta,\pi]}`
    decreases with :math:`\theta`, as the bound needs: both factors do. Any
    other function is replaced by its largest value at and beyond every angle.

    Example
    -------
    :math:`H(\pi/2) = (\pi/2)/4\pi = 1/8` for isotropic scattering:

    >>> round(float(angle_integral_upper(np.pi / 2, HenyeyGreenstein(0.0))), 12)
    0.125
    """
    if isinstance(phase, HenyeyGreenstein):
        return hg_angle_integral_over_sine_upper(delta, phase.g)
    from .._phase_function_numba import angle_integral_over_sine_upper
    bound = phase.bound()
    return np.vectorize(lambda theta: angle_integral_over_sine_upper(theta, bound), otypes=[float])(delta)


def ray_response(separation: ConeSeparation, *, glass_distance_m: np.ndarray, tables: dict, phase: PhaseFunction) -> np.ndarray:
    r"""Finite-ray bound :math:`R^{ray}_b` per photon of every piece at every node (step 2).

    .. math::
        R^{ray}_b = \mu_s e^{-\mu_t r}\,
        \min\!\left(\frac{H(\delta)}{r},\
        \frac{p(\cos\delta)}{\mu_t(1 - \cos\delta)\, d_{min}^2}\right),
        \qquad d_{min} = r\sin\min(\delta, \pi/2),

    with :math:`1 - \cos\delta = 2\sin^2(\delta/2)` and
    :math:`p(\cos\delta) = (1 - g^2)/(4\pi(1 + g^2 - 2g\cos\delta)^{3/2})` for HG
    (:func:`density_beyond` and :func:`angle_integral_upper` for any function),
    at :math:`\delta` less its roundoff :data:`DELTA_ROUNDOFF_RAD` (the
    bound decreases with :math:`\delta`). A node that does not emit gives 0;
    one with :math:`\delta \le` :data:`CONE_CROSSING_RAD` or :math:`r = 0`
    gives ``inf``. Where :math:`\mu_t = 0` the second form is no bound
    (division by zero) and the first one alone is taken; it is 0 where
    :math:`\mu_s = 0`.

    Parameters
    ----------
    separation : ConeSeparation
        From :func:`cone_separation`.
    glass_distance_m : (P,) array
        :math:`r = \max(0, r_{min} - a)`, m.
    tables : dict
        ``spectral_tables`` of the kernel: ``mus``, ``mut``, per node, 1/m.
    phase : lighthit.phase_functions.PhaseFunction
        HG with :math:`0 \le g < 1`, or any other function.

    Returns
    -------
    (P, B) array
        :math:`R^{ray}_b`, the bound per photon of node :math:`b`.

    Example
    -------
    A node that does not emit gives 0, one with the cone through the glass ``inf``:

    >>> tables = dict(mus=np.array([0.01]), mut=np.array([0.05]))
    >>> response = ray_response(ConeSeparation(emitting=np.array([[False], [True]]),
    ...                                        delta=np.array([[0.5], [0.0]])),
    ...                         glass_distance_m=np.array([10.0, 10.0]), tables=tables,
    ...                         phase=HenyeyGreenstein(0.9))
    >>> response.tolist()
    [[0.0], [inf]]

    At :math:`g = 0`, :math:`\delta = \pi/2`, :math:`r = 10` m,
    :math:`\mu_s = 0.01`/m, :math:`\mu_t = 0.05`/m: :math:`H(\pi/2) = 1/8`, so
    :math:`H/r = 0.0125`/m against :math:`p/(\mu_t d_{min}^2) = (1/4\pi)/(0.05
    \cdot 100) = 0.0159`/m, and the first is smaller. The bound is
    :math:`\mu_s e^{-0.5}\cdot 0.0125 = 7.58\times 10^{-5}`/m\ :sup:`2`
    (:math:`\delta` is taken less :data:`DELTA_ROUNDOFF_RAD`, below the digits shown):

    >>> response = ray_response(ConeSeparation(emitting=np.array([[True]]), delta=np.array([[np.pi / 2]])),
    ...                         glass_distance_m=np.array([10.0]), tables=tables,
    ...                         phase=HenyeyGreenstein(0.0))
    >>> float(round(float(response[0, 0]) / (0.01 * np.exp(-0.5) * 0.0125), 9))
    1.0
    """
    # the smallest true angle the computed delta may stand for
    delta = np.maximum(separation.delta - DELTA_ROUNDOFF_RAD, 0.)
    emitting = separation.emitting
    r_m = glass_distance_m[:, None]
    mu_s = tables["mus"][None, :]
    mu_t = tables["mut"][None, :]
    d_min_m = r_m * np.sin(np.minimum(delta, np.pi / 2))
    known = (delta > CONE_CROSSING_RAD) & (r_m > 0) & emitting
    # no emission: 0; a cone through the glass or r = 0: no finite bound
    response = np.full_like(d_min_m, np.inf)
    response[~emitting] = 0.
    safe_d_min_m = np.where(known, d_min_m, 1.)
    safe_r_m = np.maximum(r_m, np.finfo(float).tiny)

    # 2b. mu_s p(cos delta) e^{-mu_t r} / (mu_t (1 - cos delta) d_min^2), 1 - cos delta = 2 sin^2(delta/2);
    # no bound (inf) where mu_t = 0
    one_minus_cos_delta = np.where(known, 2 * np.sin(delta / 2) ** 2, 1.)
    phase_at_delta = density_beyond(delta, phase)
    safe_mu_t = np.where(mu_t > 0, mu_t, 1.)
    path_factor = np.exp(-mu_t * safe_r_m) / (safe_mu_t * one_minus_cos_delta * safe_d_min_m ** 2)
    pencil_bound = np.where(mu_t > 0, mu_s * phase_at_delta * path_factor, np.inf)
    # 2a. mu_s e^{-mu_t r}/r H(delta); the smaller of the two
    angular = angle_integral_upper(np.where(known, delta, 1.), phase)
    angle_bound = mu_s * np.exp(-mu_t * safe_r_m) / safe_r_m * angular
    pencil_bound = np.minimum(pencil_bound, angle_bound)
    response[known] = pencil_bound[known]
    return response


def ray_metadata(*, acceptance_max: float, tables: dict, glass_radius_m: float, bounds: np.ndarray,
                 phase: PhaseFunction) -> dict:
    """The record of the constants of the finite-ray bound.

    Parameters
    ----------
    acceptance_max : float
        :math:`A_{max}`.
    tables : dict
        ``spectral_tables`` of the kernel.
    glass_radius_m : float
        :math:`a`, m.
    bounds : (P,) array
        The bounds, to count the infinite ones.
    phase : lighthit.phase_functions.PhaseFunction
        Phase function of the medium.

    Returns
    -------
    dict

    Notes
    -----
    ``receiver_surface_factor`` is the factor the bound applies to the
    area (:func:`receiver_surface_factor`): 4 for a glass of positive
    radius, 1 for a point OM.

    Example
    -------
    >>> record = ray_metadata(acceptance_max=0.5, tables=dict(wavelength_nm=np.array([400.0, 500.0])),
    ...                       glass_radius_m=0.2, bounds=np.array([1.0, np.inf]), phase=HenyeyGreenstein(0.9))
    >>> record["spectral_nodes"], record["receiver_surface_factor"], record["unsupported_pieces"]
    (2, 4.0, 1)
    """
    is_hg = isinstance(phase, HenyeyGreenstein)
    angular = "HG sine-half-angle concavity chord" if is_hg else "integral of the largest density"
    return dict(
        acceptance_upper=acceptance_max, spectral_nodes=len(tables["wavelength_nm"]),
        receiver_radius_m=glass_radius_m, receiver_surface_factor=receiver_surface_factor(glass_radius_m),
        angular_integral_bound=f"{angular}; monotone pencil response",
        bound_scope="all-time q1 for supplied positive spectral quadrature",
        continuum_spectral_error_included=False, phase_function="HG" if is_hg else repr(phase),
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(bounds))))


def line_metadata(*, acceptance_max: float, phase_max: float, tables: dict, glass_radius_m: float,
                  convolution_method: str, quadrature_nodes: int, bounds: np.ndarray) -> dict:
    """The record of the constants of the infinite-line bound.

    Parameters
    ----------
    acceptance_max : float
        :math:`A_{max}`.
    phase_max : float
        :math:`p_{max}`, 1/sr.
    tables : dict
        ``spectral_tables`` of the kernel.
    glass_radius_m : float
        :math:`a`, m.
    convolution_method : str
        ``"elementary"`` or ``"left-rectangle"``.
    quadrature_nodes : int
        :math:`N` of :func:`yukawa_convolution_upper`; recorded for
        ``"left-rectangle"`` only.
    bounds : (P,) array
        The bounds, to count the infinite ones.

    Returns
    -------
    dict

    Example
    -------
    >>> record = line_metadata(acceptance_max=0.5, phase_max=1.0, tables=dict(wavelength_nm=np.array([400.0])),
    ...                        glass_radius_m=0.2, convolution_method="elementary", quadrature_nodes=32,
    ...                        bounds=np.array([1.0, 2.0]))
    >>> record["convolution_method"], record["convolution_left_rectangles"], record["unsupported_pieces"]
    ('elementary', None, 0)
    """
    return dict(
        bound_scope="all-time q1 for supplied positive spectral quadrature",
        receiver_radius_m=glass_radius_m, receiver_surface_factor=receiver_surface_factor(glass_radius_m),
        continuum_spectral_error_included=False, infinite_uniform_track_extension=True,
        convolution_method=convolution_method,
        convolution_left_rectangles=int(quadrature_nodes) if convolution_method == "left-rectangle" else None,
        K0_bound="exp(-x)*sqrt(pi/(2*x))", spectral_nodes=len(tables["wavelength_nm"]),
        acceptance_upper=acceptance_max, HG_upper=phase_max,
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(bounds))))


@dataclass(frozen=True)
class BoundInputs:
    """The checked arguments shared by the bounds.

    Attributes
    ----------
    receiver : (3,) array
        Centre of the OM, m.
    phase : lighthit.phase_functions.PhaseFunction
        Phase function of the medium.
    area_m2 : float
        :math:`A_{OM}`, m\\ :sup:`2` (before the factor of :func:`receiver_surface_factor`).
    """
    receiver: np.ndarray
    phase: PhaseFunction
    area_m2: float


@dataclass(frozen=True)
class BoundOptics:
    r"""Step 1 of the Method: what the kernel gives to every bound.

    Attributes
    ----------
    tables : dict
        ``spectral_tables`` of the kernel: ``mus``, ``mut`` (1/m),
        ``phase_index`` (:math:`n_b`), ``s0w``, ``s2w``, ``wavelength_nm``,
        ``weight_nm``, ``efficiency``.
    acceptance_max : float
        :math:`A_{max}`.
    glass_radius_m : float
        :math:`a`, m.
    area_m2 : float
        :math:`4 A_{OM}`, or :math:`A_{OM}` for a point OM, m\ :sup:`2`.
    """
    tables: dict
    acceptance_max: float
    glass_radius_m: float
    area_m2: float


def checked_ray_inputs(kernel: TransportKernel, elements: SpectralLightElements, receiver_m: np.ndarray,
                       effective_area_m2: float | None) -> BoundInputs:
    """The checks of :func:`first_scattering_segment_bounds`: spectral cone, HG :math:`0 \\le g < 1`, receiver, area.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Gives the phase function and the default area.
    elements : lighthit.sources.SpectralLightElements
        The pieces; ``cone_model`` must be ``"spectral"``.
    receiver_m : (3,) array
        Centre of the OM, m.
    effective_area_m2 : float or None
        :math:`A_{OM}`, m\\ :sup:`2`.

    Returns
    -------
    BoundInputs

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> checked_ray_inputs(kernel, SimpleNamespace(cone_model="spectral"), [30.0, 0.0, 0.0], 2.0).area_m2
    2.0
    >>> checked_ray_inputs(kernel, SimpleNamespace(cone_model="fixed"), [30.0, 0.0, 0.0], 2.0)
    Traceback (most recent call last):
    ...
    ValueError: bounds require a spectral cone
    """
    if elements.cone_model != "spectral":
        raise ValueError("bounds require a spectral cone")
    phase = kernel.medium.phase_function
    if isinstance(phase, HenyeyGreenstein) and not 0 <= phase.g < 1:
        raise ValueError("the finite-ray bound requires 0 <= g < 1: HG must decrease with the scattering angle")
    receiver = checked_receiver(receiver_m, "finite receiver required")
    area_m2 = checked_area_m2(kernel, effective_area_m2, "nonnegative finite detector area required")
    return BoundInputs(receiver=receiver, phase=phase, area_m2=area_m2)


def checked_line_inputs(kernel: TransportKernel, elements: SpectralLightElements, receiver_m: np.ndarray,
                        effective_area_m2: float | None, convolution_method: str) -> BoundInputs:
    """The checks of :func:`infinite_track_first_scattering_bounds`: method, spectral cone, lengths, :math:`|g| < 1`, receiver, area.

    Parameters
    ----------
    kernel, elements, receiver_m, effective_area_m2
        As :func:`checked_ray_inputs`; the pieces need positive finite lengths.
    convolution_method : str
        ``"elementary"`` or ``"left-rectangle"``.

    Returns
    -------
    BoundInputs

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> pieces = SimpleNamespace(cone_model="spectral", length_m=np.array([0.0]))
    >>> checked_line_inputs(kernel, pieces, [30.0, 0.0, 0.0], None, "elementary")
    Traceback (most recent call last):
    ...
    ValueError: positive finite segment lengths required
    """
    if convolution_method not in ("elementary", "left-rectangle"):
        raise ValueError("choose elementary or left-rectangle convolution bound")
    if elements.cone_model != "spectral":
        raise ValueError("bounds require wavelength-dependent Cherenkov cones")
    if not np.isfinite(elements.length_m).all() or np.any(elements.length_m <= 0):
        raise ValueError("positive finite segment lengths required")
    phase = kernel.medium.phase_function
    receiver = checked_receiver(receiver_m, "one finite receiver required")
    area_m2 = checked_area_m2(kernel, effective_area_m2, "finite nonnegative detector area required")
    return BoundInputs(receiver=receiver, phase=phase, area_m2=area_m2)


def bound_optics(kernel: TransportKernel, area_m2: float) -> BoundOptics:
    r"""Step 1: the optics of the nodes, :math:`A_{max}`, the glass radius and the area :math:`4 A_{OM}`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Optics, acceptance, glass radius.
    area_m2 : float
        :math:`A_{OM}`, m\ :sup:`2`.

    Returns
    -------
    BoundOptics
        With ``area_m2`` multiplied by :func:`receiver_surface_factor`.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[30.0, 0.0, 0.0]])
    >>> optics = bound_optics(kernel, 2.0)
    >>> optics.area_m2 == 2.0 * receiver_surface_factor(optics.glass_radius_m)
    True
    """
    from ..prompt import spectral_tables
    tables = spectral_tables(kernel)
    glass_radius_m = kernel.receiver_contract()["radius_m"]
    return BoundOptics(tables=tables,
                       acceptance_max=acceptance_upper(np.asarray(kernel.acceptance()["alpha"], float)),
                       glass_radius_m=glass_radius_m,
                       area_m2=area_m2 * receiver_surface_factor(glass_radius_m))


def check_nonnegative_rates(tables: dict) -> None:
    """Raise a ``ValueError`` unless :math:`0 \\le \\mu_s \\le \\mu_t` and the spectral weights and efficiencies are nonnegative (step 1 of the line bound).

    Parameters
    ----------
    tables : dict
        ``spectral_tables`` of the kernel.

    Example
    -------
    >>> check_nonnegative_rates(dict(mus=np.array([0.01]), mut=np.array([0.05]),
    ...                              weight_nm=np.array([1.0]), efficiency=np.array([0.2])))
    >>> check_nonnegative_rates(dict(mus=np.array([0.1]), mut=np.array([0.05]),
    ...                              weight_nm=np.array([1.0]), efficiency=np.array([0.2])))
    Traceback (most recent call last):
    ...
    ValueError: nonnegative physical rates and spectral weights required
    """
    if (np.any(tables["mus"] < 0) or np.any(tables["mut"] < tables["mus"])
            or np.any(tables["weight_nm"] < 0) or np.any(tables["efficiency"] < 0)):
        raise ValueError("nonnegative physical rates and spectral weights required")


def ray_bounds_pe(elements: SpectralLightElements, geometry: PieceGeometry, *, optics: BoundOptics,
                  phase: PhaseFunction) -> np.ndarray:
    r"""Step 2: :math:`4A_{OM}A_{max}\sum_b N_b R^{ray}_b` of every piece, rounded up.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The pieces.
    geometry : PieceGeometry
        From :func:`piece_geometry`.
    optics : BoundOptics
        From :func:`bound_optics`.
    phase : lighthit.phase_functions.PhaseFunction
        HG with :math:`0 \le g < 1`, or any other function.

    Returns
    -------
    (P,) array
        Bounds, pe; ``inf`` where a node that emits has no finite bound.

    Example
    -------
    A piece that cannot emit (:math:`\beta n_b < 1`) has the bound 0:

    >>> from types import SimpleNamespace
    >>> tables = dict(mus=np.array([0.01]), mut=np.array([0.05]), phase_index=np.array([1.3]),
    ...               s0w=np.array([1.0]), s2w=np.array([0.0]))
    >>> optics = BoundOptics(tables=tables, acceptance_max=0.1, glass_radius_m=0.2, area_m2=0.5)
    >>> geometry = PieceGeometry(z_plus_m=np.array([3.0]), z_minus_m=np.array([3.0]), rho_m=np.array([3.0]),
    ...                          r_min_m=np.array([np.sqrt(18.0)]), theta_minus=np.array([np.pi / 4]),
    ...                          theta_plus=np.array([np.pi / 4]))
    >>> slow = SimpleNamespace(beta=np.array([0.5]), coefficient0=np.array([1.0]), coefficient2=np.array([0.0]))
    >>> ray_bounds_pe(slow, geometry, optics=optics, phase=HenyeyGreenstein(0.9)).tolist()
    [0.0]
    """
    tables = optics.tables
    # 2. delta between the cone and the glass, r = r_min - a
    separation = cone_separation(geometry, beta=elements.beta, n_phase=tables["phase_index"][None, :],
                                 glass_radius_m=optics.glass_radius_m)
    glass_distance_m = np.maximum(0., geometry.r_min_m - optics.glass_radius_m)
    # 2a, 2b. R^ray_b per photon
    response = ray_response(separation, glass_distance_m=glass_distance_m, tables=tables, phase=phase)
    # sum_b N_b R^ray_b. N_b <= 0 brings no light, and 0 photons times an infinite response is 0, not nan.
    photons = np.maximum(photons_at_nodes(elements.coefficient0, elements.coefficient2, tables), 0.)
    weighted = np.zeros_like(response)
    np.multiply(photons, response, out=weighted, where=photons > 0)
    bounds = optics.area_m2 * optics.acceptance_max * weighted.sum(axis=1)
    positive = bounds > 0
    bounds[positive] = round_up(bounds[positive], BOUND_ROUNDOFF)
    return bounds


def first_scattering_segment_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                    receiver_m: np.ndarray, *,
                                    effective_area_m2: float | None = None) -> SegmentBounds:
    r"""Finite-ray upper bound of order 1 of every piece at one OM (step 2).

    .. math::
        q_1 \le 4A_{OM}A_{max}\sum_b N_b\, \mu_s e^{-\mu_t r}
        \min\!\left(\frac{H(\delta)}{r},\
        \frac{p(\cos\delta)}{\mu_t(1 - \cos\delta)\, r^2\sin^2\min(\delta, \pi/2)}\right)

    for the nodes with :math:`\beta n_b > 1`;
    :math:`\delta = \max\bigl(0, \max(0, \theta_- - \theta_c, \theta_c - \theta_+) - \arcsin(a/r_{min})\bigr)`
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
    Needs :math:`0 \le g < 1` (step 2a). For :math:`\mu_t = 0` in a band the
    second form is no bound and the first one is taken
    (:func:`ray_response`); a band without scattering gives 0.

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
    inputs = checked_ray_inputs(kernel, elements, receiver_m, effective_area_m2)
    # 1. optics, A_max, the area 4 A_OM
    optics = bound_optics(kernel, inputs.area_m2)
    geometry = piece_geometry(elements, inputs.receiver)
    # 2. 4 A_OM A_max sum_b N_b R^ray_b
    bounds = ray_bounds_pe(elements, geometry, optics=optics, phase=inputs.phase)
    return SegmentBounds(bounds_pe=bounds, metadata=ray_metadata(
        acceptance_max=optics.acceptance_max, tables=optics.tables, glass_radius_m=optics.glass_radius_m,
        bounds=bounds, phase=inputs.phase))


def line_response(geometry: PieceGeometry, elements: SpectralLightElements, *, tables: dict, n_phase: np.ndarray,
                  glass_radius_m: float, phase_max: float, convolution_method: str,
                  quadrature_nodes: int) -> np.ndarray:
    r"""Infinite-line bound :math:`Q^{line}_b` per piece and node (step 3).

    .. math::
        Q^{line}_b = \frac{Y_b\,\mu_s\, p_{max}}{2\sin\theta_c}\,
        I\!\left(\rho - a;\ \frac{\mu_t}{\sin\theta_c},\ \mu_t\right),
        \qquad Y_b = \frac{N_b}{L},

    for the nodes with :math:`\beta n_b > 1`, :math:`\mu_s > 0` and
    :math:`Y_b > 0`; 0 elsewhere. :math:`Q^{line}_b` has the photons per
    metre :math:`Y_b` in it already.

    Parameters
    ----------
    geometry : PieceGeometry
        From :func:`piece_geometry`.
    elements : lighthit.sources.SpectralLightElements
        The pieces, of positive length.
    tables : dict
        ``spectral_tables`` of the kernel.
    n_phase : (1, B) array
        :math:`n_b`.
    glass_radius_m : float
        :math:`a`, m.
    phase_max : float
        :math:`p_{max}`, 1/sr.
    convolution_method : str
        ``"elementary"`` or ``"left-rectangle"``.
    quadrature_nodes : int
        :math:`N` of :func:`yukawa_convolution_upper`.

    Returns
    -------
    (P, B) array
        :math:`Q^{line}_b`, 1/m\ :sup:`2` (not yet multiplied by the factor
        :math:`4A_{OM}A_{max}`).

    Example
    -------
    A piece of :math:`L = 10` m with :math:`N = 100` photons (:math:`Y = 10`/m)
    at :math:`\beta = 1`, :math:`n = 1.5` (:math:`\sin\theta_c = \sqrt5/3`), the
    OM line at :math:`\rho = 20` m, a point OM (:math:`a = 0`), isotropic
    (:math:`p_{max} = 1/4\pi`), :math:`\mu_s = 0.01`, :math:`\mu_t = 0.05`:

    >>> from types import SimpleNamespace
    >>> piece = SimpleNamespace(beta=np.array([1.0]), length_m=np.array([10.0]),
    ...                         coefficient0=np.array([100.0]), coefficient2=np.array([0.0]))
    >>> geometry = PieceGeometry(z_plus_m=np.array([5.0]), z_minus_m=np.array([-5.0]), rho_m=np.array([20.0]),
    ...                          r_min_m=np.array([20.0]), theta_minus=np.array([0.0]), theta_plus=np.array([0.0]))
    >>> tables = dict(mus=np.array([0.01]), mut=np.array([0.05]), s0w=np.array([1.0]), s2w=np.array([0.0]))
    >>> response = line_response(geometry, piece, tables=tables, n_phase=np.array([[1.5]]), glass_radius_m=0.0,
    ...                          phase_max=1 / (4 * np.pi), convolution_method="elementary", quadrature_nodes=32)
    >>> sin_theta_c = np.sqrt(5) / 3
    >>> bound_I = yukawa_convolution_elementary_upper(20.0, 0.05 / sin_theta_c, 0.05)
    >>> expected = 10.0 * 0.01 / (4 * np.pi) / (2 * sin_theta_c) * bound_I
    >>> bool(np.isclose(response[0, 0], expected, rtol=1e-12))
    True
    """
    mu_s = tables["mus"][None, :]
    # 3. distance rho - a of the glass from the line
    glass_rho_m = np.maximum(0., geometry.rho_m - glass_radius_m)
    # Y_b = N_b / L at the nodes that emit and scatter
    emitting = elements.beta[:, None] * n_phase > 1
    photons_per_m = photons_at_nodes(elements.coefficient0 / elements.length_m,
                                     elements.coefficient2 / elements.length_m, tables)
    active = emitting & (mu_s > 0) & (photons_per_m > 0)
    # Q^line_b = Y_b mu_s p_max / (2 sin theta_c) I(rho - a; mu_t/sin theta_c, mu_t)
    response = np.zeros_like(photons_per_m)
    if np.any(active):
        cos_theta_c = 1 / (elements.beta[:, None] * n_phase)
        sin_theta_c = np.sqrt(np.maximum(0., 1 - cos_theta_c * cos_theta_c))
        pieces, nodes = np.nonzero(active)
        mu_2 = tables["mut"][nodes]
        mu_1 = mu_2 / sin_theta_c[pieces, nodes]
        path_integral = (yukawa_convolution_elementary_upper(glass_rho_m[pieces], mu_1, mu_2)
                         if convolution_method == "elementary" else
                         yukawa_convolution_upper(glass_rho_m[pieces], mu_1, mu_2, nodes=quadrature_nodes))
        response[pieces, nodes] = (photons_per_m[pieces, nodes] * tables["mus"][nodes] * phase_max
                                   / (2 * sin_theta_c[pieces, nodes]) * path_integral)
    return response


def line_bounds_pe(elements: SpectralLightElements, geometry: PieceGeometry, *, optics: BoundOptics, phase: PhaseFunction,
                   convolution_method: str, quadrature_nodes: int) -> np.ndarray:
    r"""Step 3: :math:`4A_{OM}A_{max}\sum_b Q^{line}_b` of every piece, rounded up.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The pieces, of positive length.
    geometry : PieceGeometry
        From :func:`piece_geometry`.
    optics : BoundOptics
        From :func:`bound_optics`.
    phase : lighthit.phase_functions.PhaseFunction
    convolution_method : str
        ``"elementary"`` or ``"left-rectangle"``.
    quadrature_nodes : int
        :math:`N` of :func:`yukawa_convolution_upper`.

    Returns
    -------
    (P,) array
        Bounds, pe; 0 where the area or the acceptance is 0.

    Example
    -------
    A zero area gives zero bounds without computing the response:

    >>> optics = BoundOptics(tables=dict(mus=np.array([0.01])), acceptance_max=0.1, glass_radius_m=0.2, area_m2=0.0)
    >>> geometry = PieceGeometry(*[np.zeros(2)] * 6)
    >>> line_bounds_pe(None, geometry, optics=optics, phase=HenyeyGreenstein(0.9), convolution_method="elementary",
    ...                quadrature_nodes=32).tolist()
    [0.0, 0.0]
    """
    tables = optics.tables
    response = np.zeros((len(geometry.rho_m), len(tables["mus"])))
    if optics.area_m2 > 0 and optics.acceptance_max > 0:
        response = line_response(
            geometry, elements, tables=tables, n_phase=tables["phase_index"][None, :],
            glass_radius_m=optics.glass_radius_m, phase_max=phase.extremes().maximum,
            convolution_method=convolution_method, quadrature_nodes=quadrature_nodes)
    bounds = optics.area_m2 * optics.acceptance_max * response.sum(axis=1)
    positive = bounds > 0
    bounds[positive] = round_up(bounds[positive], LINE_BOUND_ROUNDOFF)
    return bounds


def infinite_track_first_scattering_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                           receiver_m: np.ndarray, *, effective_area_m2: float | None = None,
                                           quadrature_nodes: int = CONVOLUTION_RECTANGLES,
                                           convolution_method: str = "elementary") -> SegmentBounds:
    r"""Infinite-line upper bound of order 1 of every piece at one OM (step 3).

    .. math::
        q_1 \le 4A_{OM}A_{max}\sum_b Q^{line}_b, \qquad
        Q^{line}_b = \frac{Y_b\,\mu_s\, p_{max}}{2\sin\theta_c}\,
        I\!\left(\rho - a;\ \frac{\mu_t}{\sin\theta_c},\ \mu_t\right)

    with :math:`a` the glass radius, over the nodes with :math:`\beta n_b >
    1`, :math:`\mu_s > 0` and :math:`Y_b > 0`.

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
    inputs = checked_line_inputs(kernel, elements, receiver_m, effective_area_m2, convolution_method)
    # 1. optics, A_max, p_max, the area 4 A_OM
    optics = bound_optics(kernel, inputs.area_m2)
    check_nonnegative_rates(optics.tables)
    geometry = piece_geometry(elements, inputs.receiver)
    # 3. 4 A_OM A_max sum_b Q^line_b
    bounds = line_bounds_pe(elements, geometry, optics=optics, phase=inputs.phase,
                            convolution_method=convolution_method, quadrature_nodes=quadrature_nodes)
    return SegmentBounds(bounds_pe=bounds, metadata=line_metadata(
        acceptance_max=optics.acceptance_max, phase_max=inputs.phase.extremes().maximum, tables=optics.tables,
        glass_radius_m=optics.glass_radius_m, convolution_method=convolution_method,
        quadrature_nodes=quadrature_nodes, bounds=bounds))


def combined_first_scattering_segment_bounds(kernel: TransportKernel, elements: SpectralLightElements,
                                             receiver_m: np.ndarray, *, effective_area_m2: float | None = None,
                                             quadrature_nodes: int = CONVOLUTION_RECTANGLES,
                                             convolution_method: str = "elementary") -> SegmentBounds:
    r"""The smaller of the finite-ray and the infinite-line bound of every piece (step 4).

    .. math::
        q_1 \le \min\!\left(\text{ray},\ \text{line}\right), \qquad
        \text{ray} = 4A_{OM}A_{max}\sum_b N_b R^{ray}_b, \quad
        \text{line} = 4A_{OM}A_{max}\sum_b Q^{line}_b .

    Each sum over the nodes is a bound by itself; the minimum is taken after
    the sums, not per node. The optics and the geometry are computed once
    for both bounds.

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
    ray_inputs = checked_ray_inputs(kernel, elements, receiver_m, effective_area_m2)
    line_inputs = checked_line_inputs(kernel, elements, receiver_m, effective_area_m2, convolution_method)
    # 1. optics, A_max, p_max, the area 4 A_OM; the geometry of the pieces
    optics = bound_optics(kernel, ray_inputs.area_m2)
    check_nonnegative_rates(optics.tables)
    geometry = piece_geometry(elements, ray_inputs.receiver)
    # 2. finite ray
    ray_pe = ray_bounds_pe(elements, geometry, optics=optics, phase=ray_inputs.phase)
    # 3. infinite line
    line_pe = line_bounds_pe(elements, geometry, optics=optics, phase=line_inputs.phase,
                             convolution_method=convolution_method, quadrature_nodes=quadrature_nodes)
    # 4. the smaller of the two sums
    bounds_pe = np.minimum(ray_pe, line_pe)
    return SegmentBounds(bounds_pe=bounds_pe, metadata=dict(
        bound_scope="all-time q1 for supplied positive spectral quadrature", continuum_spectral_error_included=False,
        ray=ray_metadata(acceptance_max=optics.acceptance_max, tables=optics.tables,
                         glass_radius_m=optics.glass_radius_m, bounds=ray_pe, phase=line_inputs.phase),
        infinite_line=line_metadata(
            acceptance_max=optics.acceptance_max, phase_max=line_inputs.phase.extremes().maximum, tables=optics.tables,
            glass_radius_m=optics.glass_radius_m, convolution_method=convolution_method,
            quadrature_nodes=quadrature_nodes, bounds=line_pe),
        line_tighter_pieces=int(np.count_nonzero(line_pe < ray_pe)),
        unsupported_pieces=int(np.count_nonzero(~np.isfinite(bounds_pe)))))
