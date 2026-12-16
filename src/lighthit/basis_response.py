r"""The order :math:`\ge 2` response of every OM to an axial-slice basis: the source contracted with the directional kernel.

Why
---
:func:`lighthit.axial_slices.compile_axial_slices` writes the light of a
shower as channels :math:`A_{p,\ell m}(\omega)` on a few hundred points
:math:`p` of its axis frame. The response of OM :math:`d` is the sum over the
points of the channels times the directional kernel of the medium
(:mod:`lighthit.directional`, equation :math:`(*)`). The shower route
evaluates this sum for all wavelength nodes of the light at once: the
geometry of a pair (point, OM), the harmonics of the OM axis and the Wigner
rotation into the frame of :math:`\hat r` do not depend on the wavelength
and are computed once per pair; only the radial spline, the attenuation and
the flight phase are evaluated per wavelength. The per-wavelength kernel
with the same arithmetic is
:meth:`lighthit._directional_numba.PreparedDirectionalKernel.apply`.

Notation
--------
As in :mod:`lighthit.directional` and :mod:`lighthit._directional_numba`;
in addition

===============================  =======================================  ============
symbol                           name in the code                         unit
===============================  =======================================  ============
:math:`b`                        wavelength band of the bundle, ``band``  1
:math:`p`                        source point of the basis, ``point``     1
:math:`d`                        OM, ``receiver``                         1
:math:`\mathbf r_{pd}`           OM centre minus source point, in the     m
                                 frame of the source axis
:math:`A^{(f)}_{p,\ell m}`       channels of field :math:`f`              photons
:math:`\sigma_{f,b}`             ``first_scale``, ``second_scale``:       1
                                 weight of field :math:`f` in band
                                 :math:`b`
:math:`o_{b,d}`                  ``out_scale``: detector scale of band    m\ :sup:`2`
                                 :math:`b` at OM :math:`d`
:math:`c^{(q)}_{b,j\ell P}`      ``coefficients[b, j, l, P, q, w]``:      1
                                 spline of :math:`t\,e^{-i\omega r/v}/s`
                                 on interval :math:`j`, pair :math:`P`,
                                 power :math:`\tau^{3-q}`
:math:`t_{ref}`                  ``reference_ns``                         ns
:math:`\varepsilon`              ``absolute_tolerance_pe``                pe
:math:`L`, :math:`M`             ``degree``, ``max_m``: degree of the     1
                                 kernel, azimuthal degree of the source
:math:`L_A`                      ``acceptance_degree``: degree of the     1
                                 OM acceptance
:math:`\alpha_\lambda`           ``alpha``: acceptance of the OM          sr
:math:`Y_{\lambda\mu}(\hat a)`   ``axis_harmonics``: real harmonics       1
                                 of the OM axis in the frame of
                                 :math:`\hat r`
:math:`\hat n_d`                 ``look_directions``, ``om_axes``: axis   1
                                 of OM :math:`d`
===============================  =======================================  ============

Method
------
Before the sum, :func:`response_two_fields` and :func:`response_per_band`
prepare its inputs; these stages are lettered, to keep them apart from the
numbered steps of the sum:

a. **Checks** of the frequency grid, the degree, the tolerance and the
   points; the layout of the channels and of the OM degrees.
b. **Frame**: the points, the OMs and their axes in the frame of the source
   axis (:func:`pair_geometry_in_source_frame`), and the radial window
   (:func:`radial_window`).
c. **Screen bounds** (:func:`two_field_screen_bounds`, :func:`band_screen_bounds`),
   empty when :math:`\varepsilon = 0`.
d. **Wigner tables** up to :math:`j_{max} = \max(M, L_A)`.

The source of band :math:`b` at point :math:`p` is
:math:`S_{b,p,\ell m} = \sigma_{1,b} A^{(1)}_{p,\ell m} - \sigma_{2,b} A^{(2)}_{p,\ell m}`
(two Cherenkov yield fields, :func:`response_two_fields`) or a separate
source per band (:func:`response_per_band`). Its response at OM :math:`d` is

.. math::
    N_d(\omega) = e^{i\omega t_{ref}} \sum_b \sum_p o_{b,d}\, s_b(r)\, e^{i\omega r/v_b}
        \sum_{\ell} \sum_{\nu} S'_{b,p,\ell\nu}(\omega)
        \sum_{\lambda \le L_A} \alpha_\lambda\, \frac{t_{b,\ell\lambda|\nu|}(r, \omega)}{s_b(r)}
        Y_{\lambda\nu}(\hat a), \qquad
    S'_{b,p,\ell\nu} = \sum_m E^\ell_{\nu m} S_{b,p,\ell m},

with :math:`r = |\mathbf r_{pd}|`, :math:`s_b(r) = e^{-\mu_{a,b} r}/(4\pi r^2)`
and :math:`\hat a` the OM axis in the frame of :math:`\hat r`. Per OM and
point (:func:`pair_setup_into` for steps 1-4):

1. **Geometry** (:func:`lighthit._directional_numba.pair_geometry`): :math:`r`,
   :math:`\theta`, :math:`\varphi` of :math:`\mathbf r_{pd}`; pairs outside the
   radial window are skipped.
2. **Screen** (:func:`lighthit.basis_screen.active_bands_into`): with
   :math:`\varepsilon > 0` a band is skipped when a bound of its term is at
   most :math:`\varepsilon / (P_{pts} N_b)` (:mod:`lighthit.basis_screen`).
3. **OM axis and Wigner d** (:func:`lighthit._directional_numba.axis_in_pair_frame`,
   :func:`lighthit._directional_numba.real_harmonics_full_into`,
   :func:`lighthit._directional_numba.wigner_d_into`):
   :math:`Y_{\lambda\mu}(\hat a)` and :math:`d^\ell_{m\nu}(\theta)`, once for all bands.
4. **Scale and phase** (:func:`band_scale_into`): :math:`o_{b,d}\, s_b(r)\, e^{i\omega r/v_b}`.

Then per degree :math:`\ell`:

5. **Rotation** (:func:`lighthit._directional_numba.real_rotation_rows_into`
   for the rows :math:`E^\ell_{\nu m}`, :func:`rotate_channels_into` for
   :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}`).
6. **Radial sum** (:func:`radial_pair_sum_into`): for each :math:`\nu`,
   :math:`\sum_\lambda \alpha_\lambda\, Y_{\lambda\nu}(\hat a)\, t/s` at :math:`r`.
7. **Contraction** (:func:`contract_degree_into`): :math:`\sum_\nu S'_{\ell\nu}`
   times step 6, summed over :math:`\ell` into :math:`R_b(\omega)`.

8. **Band sum** (:func:`band_sum_into`): :math:`R_b` times step 4, summed over
   the bands and the points.

The source time origin :math:`e^{i\omega t_{ref}}` is applied last.

Readout origin
--------------
The readout window of an OM starts at :func:`earliest_element_arrival`, the
lower bound
:math:`t_d = \min_i \bigl(t_i + (n_g/c)\, \min_s |\mathbf x_d - \mathbf x_i - s\,\hat u_i|\bigr)`
of the arrival time of the light of any chord :math:`i` of the source.

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .axial_fast import harmonic_layout
from .constants import C_VACUUM_M_PER_NS

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("basis_response requires the optional 'accelerate' extra") from exc

from .basis_screen import active_bands_into, radial_norm_bound, source_norm_bound
from ._directional_numba import (axis_in_pair_frame, pair_geometry, radial_interval,
                                 real_harmonics_full_into, real_rotation_rows_into,
                                 wigner_d_into, wigner_start_norms)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ._directional_numba import PreparedDirectionalKernel
    from .axial_source import AxialSource, AxisFrame

__all__ = ["PairGeometry", "PairSetup", "RadialWindow", "ScreenBounds", "band_scale_into",
           "band_screen_bounds", "band_sum_into", "contract_degree_into",
           "earliest_element_arrival", "kernel_bundle", "pair_geometry_in_source_frame",
           "pair_setup_into", "radial_pair_sum_into", "radial_window", "response_per_band",
           "response_two_fields", "rotate_channels_into", "two_field_screen_bounds",
           "weight_fields_into"]

#: Slack, m, when a requested radial window is compared with the radial
#: range of the table. The range is read back as :math:`e^{\ln r}`; its
#: round-off is the relative precision of ``float64``, about
#: :math:`10^{-16}`, times :math:`|\ln r| \approx 6` at the largest radius
#: (300 m), that is about :math:`2\times 10^{-13}` m. The slack is chosen
#: 4 orders of magnitude above that and 9 orders below a metre, so that a
#: window written as the table's own limits is accepted and a window that is
#: really wider is not. It is a tolerance of the comparison, not a measurement.
WINDOW_SLACK_M = 1e-9


# ---------------------------------------------------------------------------
# The readout origin of an OM
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def earliest_element_arrival(receivers: np.ndarray, starts: np.ndarray, directions: np.ndarray,
                             lengths: np.ndarray, start_ns: np.ndarray,
                             group_index: float) -> np.ndarray:
    r"""Lower bound of the arrival time at every OM of the light of any moving source segment.

    .. math::
        t_d = \min_i \Bigl( t_i + \frac{n_g}{c}\, \min_{0 \le s \le h_i}
              |\mathbf x_d - \mathbf x_i - s\,\hat u_i| \Bigr),

    the earliest start of an element plus the group delay over the shortest
    distance from the OM to its chord. The emission time on a chord is at
    least its start and the optical path at least that distance, so no light
    of the element arrives earlier. A long source gets an origin near its
    locally relevant light this way, not the first element of the whole event.

    Parameters
    ----------
    receivers : (D, 3) array
        OM centres :math:`\mathbf x_d`, m.
    starts : (N, 3) array
        Chord starts :math:`\mathbf x_i`, m.
    directions : (N, 3) array
        Unit chord directions :math:`\hat u_i`.
    lengths : (N,) array
        :math:`h_i`, m.
    start_ns : (N,) array
        :math:`t_i`, ns.
    group_index : float
        :math:`n_g`; the routes pass the smallest over the spectrum, the
        fastest light, so that the bound holds for every wavelength.

    Returns
    -------
    (D,) array
        :math:`t_d`, ns.

    Example
    -------
    A chord from the origin along :math:`\hat z` of 2 m and an OM 3 m beside
    its middle. The nearest point of the chord is its middle, :math:`s = 1` m,
    at 3 m from the OM. With ``group_index`` equal to the number
    ``C_VACUUM_M_PER_NS`` the slowness :math:`n_g/c` is 1 ns/m, the delay is
    3 ns and :math:`t_d = 5 + 3 = 8` ns:

    >>> float(earliest_element_arrival(receivers=np.array([[3.0, 0.0, 1.0]]),
    ...     starts=np.zeros((1, 3)), directions=np.array([[0.0, 0.0, 1.0]]),
    ...     lengths=np.array([2.0]), start_ns=np.array([5.0]),
    ...     group_index=C_VACUUM_M_PER_NS)[0])
    8.0
    """
    result = np.empty(len(receivers), np.float64)
    group_slowness_ns_per_m = float(group_index) / C_VACUUM_M_PER_NS
    for receiver in prange(len(receivers)):
        earliest = np.inf
        for element in range(len(lengths)):
            # the point of the chord nearest to the OM, s clipped to [0, h]
            dx = receivers[receiver, 0] - starts[element, 0]
            dy = receivers[receiver, 1] - starts[element, 1]
            dz = receivers[receiver, 2] - starts[element, 2]
            along = (dx * directions[element, 0] + dy * directions[element, 1]
                     + dz * directions[element, 2])
            along = min(max(along, 0.0), lengths[element])
            dx -= along * directions[element, 0]
            dy -= along * directions[element, 1]
            dz -= along * directions[element, 2]
            # t_i + n_g |x_d - x_i - s u_i| / c
            arrival = start_ns[element] + group_slowness_ns_per_m * np.sqrt(dx * dx + dy * dy + dz * dz)
            if arrival < earliest:
                earliest = arrival
        result[receiver] = earliest
    return result


# ---------------------------------------------------------------------------
# The sum of one pair (steps 1-8)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def band_scale_into(scale_phase: np.ndarray, out_scale: float, radius_m: float,
                    absorption_per_m: float, speed_m_per_ns: float, omega_per_ns: np.ndarray,
                    flight_phase_removed: bool) -> None:
    r"""Fill ``scale_phase[w]`` with :math:`o_{b,d}\, s_b(r)\, e^{i\omega_w r/v_b}` (step 4).

    .. math::
        o\, s(r)\, e^{i\omega r/v} = \frac{o\, e^{-\mu_a r}}{4\pi r^2}\,
        \bigl(\cos(\omega r/v) + i \sin(\omega r/v)\bigr),

    without the phase unless ``flight_phase_removed``. The product is formed in this
    order, :math:`(o\,e^{-\mu_a r})/(4\pi r^2)`;
    :func:`lighthit._directional_numba.scale_and_phase_into` (no :math:`o`)
    is the same formula for one band.

    Parameters
    ----------
    scale_phase : (W,) complex array
        Overwritten.
    out_scale : float
        :math:`o_{b,d}`.
    radius_m : float
        :math:`r`, m.
    absorption_per_m : float
        :math:`\mu_{a,b}`, 1/m.
    speed_m_per_ns : float
        :math:`v_b`, m/ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight_phase_removed : bool
        Whether the table has the flight phase :math:`e^{-i\omega r/v}`
        removed, so that it is put back here.

    Returns
    -------
    None

    Example
    -------
    At :math:`\omega r/v = \pi` the phase is :math:`-1`, and
    :math:`o/(4\pi r^2) = 2/(4\pi)`:

    >>> out = np.empty(1, complex)
    >>> band_scale_into(scale_phase=out, out_scale=2.0, radius_m=1.0, absorption_per_m=0.0,
    ...                 speed_m_per_ns=1.0, omega_per_ns=np.array([np.pi]), flight_phase_removed=True)
    >>> bool(np.isclose(out[0], -2 / (4 * np.pi)))
    True
    """
    scale = out_scale * np.exp(-absorption_per_m * radius_m) / (4 * np.pi * radius_m * radius_m)
    for w in range(len(omega_per_ns)):
        if flight_phase_removed:
            angle = omega_per_ns[w] * radius_m / speed_m_per_ns
            scale_phase[w] = scale * (np.cos(angle) + 1j * np.sin(angle))
        else:
            scale_phase[w] = scale


@njit(cache=True, nogil=True, inline="always")
def radial_pair_sum_into(channel_sum: np.ndarray, coefficients: np.ndarray, band: int,
                         interval: int, ell: int, tau: float, top_nu: int,
                         pair_lambda: np.ndarray, pair_mu: np.ndarray, alpha: np.ndarray,
                         axis_harmonics: np.ndarray, acceptance_degree: int) -> None:
    r"""Fill ``channel_sum[nu + L_A, w]`` with the kernel of degree :math:`\ell` seen by the OM (step 6).

    .. math::
        K_{\ell\nu}(r, \omega) = \sum_{\lambda \ge |\nu|} \alpha_\lambda\,
            Y_{\lambda\nu}(\hat a)\, \bigl(((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}\bigr)_{\ell\lambda|\nu|},
        \qquad |\nu| \le \min(\ell, L_A),

    the spline of :math:`t_{\ell\lambda|\nu|}(r, \omega)\,e^{-i\omega r/v}/s(r)`
    on interval :math:`j`, :math:`\tau = \ln r - \ln r_j`. The pairs
    :math:`(\lambda, |\mu|)` with :math:`|\mu| > \min(\ell, L_A)` do not couple.
    The cubic is evaluated in Horner form, which is the form written above.

    Parameters
    ----------
    channel_sum : (2 L_A + 1, W) complex array
        Overwritten.
    coefficients : (B, J, L + 1, P, 4, W) complex array
        :math:`c^{(q)}`, dimensionless.
    band, interval, ell : int
        :math:`b`, :math:`j`, :math:`\ell`.
    tau : float
        :math:`\tau`.
    top_nu : int
        :math:`\min(\ell, L_A)`.
    pair_lambda, pair_mu : (P,) int arrays
        The pairs :math:`(\lambda, |\mu|)`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    axis_harmonics : ((L_A + 1)^2,) array
        :math:`Y_{\lambda\mu}(\hat a)` at :math:`\lambda^2 + \lambda + \mu`.
    acceptance_degree : int
        :math:`L_A`.

    Returns
    -------
    None

    Example
    -------
    One pair :math:`(0, 0)`, a constant spline 2, :math:`\alpha_0 = 1` and
    :math:`Y_{00} = 1/\sqrt{4\pi}`; the sum is :math:`2/\sqrt{4\pi}`:

    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 2.0
    >>> out = np.empty((1, 1), complex)
    >>> radial_pair_sum_into(channel_sum=out, coefficients=coefficients, band=0, interval=0,
    ...     ell=0, tau=0.5, top_nu=0, pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...     alpha=np.ones(1), axis_harmonics=np.array([1 / np.sqrt(4 * np.pi)]),
    ...     acceptance_degree=0)
    >>> bool(np.isclose(out[0, 0], 2 / np.sqrt(4 * np.pi)))
    True
    """
    for a in range(channel_sum.shape[0]):
        for w in range(channel_sum.shape[1]):
            channel_sum[a, w] = 0.0
    for p in range(len(pair_lambda)):
        degree_out = pair_lambda[p]
        mu_pair = pair_mu[p]
        if mu_pair > top_nu:
            continue
        # alpha_lambda Y_(lambda, +-mu)(a)
        harmonics_centre = degree_out * degree_out + degree_out
        positive = alpha[degree_out] * axis_harmonics[harmonics_centre + mu_pair]
        negative = (alpha[degree_out] * axis_harmonics[harmonics_centre - mu_pair]
                    if mu_pair else 0.0)
        if positive == 0.0 and negative == 0.0:
            continue
        for w in range(channel_sum.shape[1]):
            c0 = coefficients[band, interval, ell, p, 0, w]
            c1 = coefficients[band, interval, ell, p, 1, w]
            c2 = coefficients[band, interval, ell, p, 2, w]
            c3 = coefficients[band, interval, ell, p, 3, w]
            radial = ((c0 * tau + c1) * tau + c2) * tau + c3
            if negative != 0.0:
                channel_sum[acceptance_degree - mu_pair, w] += negative * radial
            if positive != 0.0:
                channel_sum[acceptance_degree + mu_pair, w] += positive * radial


class PairSetup(NamedTuple):
    """Result of :func:`pair_setup_into`.

    Attributes
    ----------
    computed : bool
        False when the pair is outside the radial window or no band passes
        the screen; the pair then adds nothing.
    interval : int
        Index :math:`j` of the spline interval of :math:`r`.
    tau : float
        :math:`\\tau = \\ln r - \\ln r_j`.
    """
    computed: bool
    interval: int
    tau: float


@njit(cache=True, nogil=True, inline="always")
def pair_setup_into(point: int, receiver: int, points: np.ndarray, receivers: np.ndarray,
                    om_axes: np.ndarray, degree: int, max_m: int, acceptance_degree: int,
                    log_r: np.ndarray, radial_low_m: float, radial_high_m: float,
                    amplitude: np.ndarray, envelope: np.ndarray, absorption_per_m: np.ndarray,
                    speed_m_per_ns: np.ndarray, out_scale: np.ndarray,
                    tolerance_per_point: float, omega_per_ns: np.ndarray,
                    flight_phase_removed: bool, start_norm: np.ndarray, jmax: int,
                    active_bands: np.ndarray, cosines: np.ndarray, sines: np.ndarray,
                    axis_harmonics: np.ndarray, wigner: np.ndarray, scale_phase: np.ndarray,
                    response: np.ndarray) -> PairSetup:
    r"""Steps 1-4 for the pair (point :math:`p`, OM :math:`d`), shared by both kernels.

    1. :math:`r, \theta, \varphi` of :math:`\mathbf r_{pd}`
       (:func:`lighthit._directional_numba.pair_geometry`); a pair outside the
       radial window is skipped.
    2. The screen (:func:`lighthit.basis_screen.active_bands_into`); a pair
       with no active band is skipped.
    3. :math:`\cos m\varphi`, :math:`\sin m\varphi`; :math:`Y_{\lambda\mu}(\hat a)`
       of the OM axis in the frame of :math:`\hat r`
       (:func:`lighthit._directional_numba.axis_in_pair_frame`,
       :func:`lighthit._directional_numba.real_harmonics_full_into`) and
       :math:`d^\ell_{m\nu}(\theta)` (:func:`lighthit._directional_numba.wigner_d_into`).
    4. The interval :math:`j` and :math:`\tau` of :math:`r`
       (:func:`lighthit._directional_numba.radial_interval`), and
       :math:`o_{b,d}\, s_b(r)\, e^{i\omega r/v_b}` (:func:`band_scale_into`) of
       every active band, whose ``response`` row is set to zero.

    Parameters
    ----------
    point, receiver : int
        :math:`p` and :math:`d`.
    points : (P, 3) array
        Source points in the source frame, m.
    receivers : (D, 3) array
        OM centres in the source frame, m.
    om_axes : (D, 3) array
        OM axes :math:`\hat n_d` in the source frame.
    degree, max_m, acceptance_degree : int
        :math:`L` of the kernel, :math:`M`, :math:`L_A`.
    log_r : (R,) array
        :math:`\ln r_j` of the table.
    radial_low_m, radial_high_m : float
        Radial window, m.
    amplitude, envelope : arrays
        The bounds of the screen: ``amplitude`` :math:`(B, P)` of the source
        and ``envelope`` of the kernel (:func:`lighthit.basis_screen.radial_norm_bound`);
        both of shape ``(B, 0)`` when the screen is off.
    absorption_per_m, speed_m_per_ns : (B,) arrays
        :math:`\mu_{a,b}`, 1/m; :math:`v_b`, m/ns.
    out_scale : (B, D) array
        :math:`o_{b,d}`, m\ :sup:`2`.
    tolerance_per_point : float
        :math:`\varepsilon / P_{pts}`, pe; the factor :math:`1/N_b` of the
        Method is applied inside :func:`lighthit.basis_screen.active_bands_into`.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight_phase_removed : bool
        The table has the flight phase removed (:func:`band_scale_into`).
    start_norm, jmax
        :func:`lighthit._directional_numba.wigner_start_norms` of ``jmax``.
    active_bands : (B,) bool array
        Work array, overwritten: the bands that pass the screen.
    cosines, sines : (M + 1,) arrays
        Work arrays, overwritten: :math:`\cos m\varphi`, :math:`\sin m\varphi`.
    axis_harmonics : ((L_A + 1)^2,) array
        Work array, overwritten: :math:`Y_{\lambda\mu}(\hat a)`.
    wigner : (L + 1, 2 L_A + 1, M + 1) array
        Work array, overwritten: :math:`d^\ell_{m\nu}`.
    scale_phase, response : (B, W) complex arrays
        Work arrays, overwritten: step 4 of every active band, and zeros.

    Returns
    -------
    PairSetup
        Whether the pair is computed, :math:`j` and :math:`\tau`.

    Example
    -------
    A point at the origin and an OM 2 m above it on the axis, in a table
    with :math:`r` from 1 m to 4 m, without a screen, one frequency
    :math:`\omega = 0` and no absorption. The interval is the first,
    :math:`\tau = \ln 2 - \ln 1`, and the scale is
    :math:`1/(4\pi r^2) = 1/(16\pi)`:

    >>> scale_phase = np.empty((1, 1), complex)
    >>> setup = pair_setup_into(point=0, receiver=0, points=np.zeros((1, 3)),
    ...     receivers=np.array([[0.0, 0.0, 2.0]]), om_axes=np.array([[0.0, 0.0, 1.0]]),
    ...     degree=0, max_m=0, acceptance_degree=0, log_r=np.log([1.0, 4.0]),
    ...     radial_low_m=1.0, radial_high_m=4.0, amplitude=np.zeros((1, 0)),
    ...     envelope=np.zeros((1, 0)), absorption_per_m=np.zeros(1), speed_m_per_ns=np.ones(1),
    ...     out_scale=np.ones((1, 1)), tolerance_per_point=0.0, omega_per_ns=np.zeros(1),
    ...     flight_phase_removed=False, start_norm=wigner_start_norms(0), jmax=0,
    ...     active_bands=np.empty(1, np.bool_), cosines=np.empty(1), sines=np.empty(1),
    ...     axis_harmonics=np.empty(1), wigner=np.empty((1, 1, 1)), scale_phase=scale_phase,
    ...     response=np.empty((1, 1), complex))
    >>> setup.computed, setup.interval, bool(np.isclose(setup.tau, np.log(2.0)))
    (True, 0, True)
    >>> bool(np.isclose(scale_phase[0, 0], 1 / (16 * np.pi)))
    True
    """
    # 1. geometry of the pair and the radial window
    dx = receivers[receiver, 0] - points[point, 0]
    dy = receivers[receiver, 1] - points[point, 1]
    dz = receivers[receiver, 2] - points[point, 2]
    radius, cosine, sine, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
    if radius < radial_low_m or radius > radial_high_m:
        return PairSetup(False, 0, 0.0)
    # 2. the screen
    if not active_bands_into(radius_m=radius, point=point, receiver=receiver, log_r=log_r,
                             amplitude=amplitude, envelope=envelope,
                             absorption_per_m=absorption_per_m, out_scale=out_scale,
                             tolerance_per_point=tolerance_per_point,
                             active_bands=active_bands):
        return PairSetup(False, 0, 0.0)
    # 3. cos m phi, sin m phi; Y_(lambda mu) of the OM axis in the frame of r-hat; d^l_(m nu)(theta)
    phi = np.arctan2(dy, dx)
    for m in range(max_m + 1):
        cosines[m] = np.cos(m * phi)
        sines[m] = np.sin(m * phi)
    axis_x, axis_y, axis_z = axis_in_pair_frame(lx=om_axes[receiver, 0], ly=om_axes[receiver, 1],
                                                lz=om_axes[receiver, 2], cosine=cosine, sine=sine,
                                                cp=cos_phi, sp=sin_phi)
    real_harmonics_full_into(x=axis_x, y=axis_y, z=axis_z, degree=acceptance_degree,
                             out=axis_harmonics)
    wigner_d_into(degree=degree, max_out=acceptance_degree, max_in=max_m, cosine=cosine,
                  start_norm=start_norm, jmax=jmax, out=wigner)
    # 4. spline interval, o s(r) e^(i omega r / v) of every band
    interval, tau = radial_interval(log_r=log_r, radius=radius)
    for band in range(len(absorption_per_m)):
        if not active_bands[band]:
            continue
        band_scale_into(scale_phase=scale_phase[band], out_scale=out_scale[band, receiver],
                        radius_m=radius, absorption_per_m=absorption_per_m[band],
                        speed_m_per_ns=speed_m_per_ns[band], omega_per_ns=omega_per_ns,
                        flight_phase_removed=flight_phase_removed)
        for w in range(len(omega_per_ns)):
            response[band, w] = 0.0
    return PairSetup(True, interval, tau)


@njit(cache=True, nogil=True, inline="always")
def rotate_channels_into(rotated: np.ndarray, rotation_rows: np.ndarray,
                         channels_of_point: np.ndarray, centre: int, top_m: int, top_nu: int,
                         max_m: int, acceptance_degree: int) -> None:
    r"""Fill ``rotated[nu + L_A, w]`` with :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}` (step 5).

    The channels of degree :math:`\ell` of a point, rotated into the frame of
    :math:`\hat r`. Only :math:`|\nu| \le \min(\ell, L_A)` and
    :math:`|m| \le \min(\ell, M)` couple; the rows outside stay zero. A zero
    :math:`E^\ell_{\nu m}` is skipped.

    Parameters
    ----------
    rotated : (2 L_A + 1, W) complex array
        Overwritten, row :math:`\nu + L_A`.
    rotation_rows : (2 L_A + 1, 2 M + 1) array
        :math:`E^\ell_{\nu m}` at ``[nu + L_A, m + M]``
        (:func:`lighthit._directional_numba.real_rotation_rows_into`).
    channels_of_point : (C, W) complex array
        :math:`S_{\ell m}(\omega)` of the point, all degrees.
    centre : int
        Index of the channel :math:`(\ell, m = 0)` in ``channels_of_point``,
        ``degree_start[ell] + min(ell, M)``.
    top_m, top_nu : int
        :math:`\min(\ell, M)` and :math:`\min(\ell, L_A)`.
    max_m, acceptance_degree : int
        :math:`M` and :math:`L_A`.

    Returns
    -------
    None

    Example
    -------
    One degree, :math:`E = 2` for :math:`\nu = m = 0` and the channel 3 give
    :math:`S' = 6`:

    >>> rotated = np.full((1, 1), 9.0 + 0j)
    >>> rotate_channels_into(rotated=rotated, rotation_rows=np.array([[2.0]]),
    ...     channels_of_point=np.array([[3.0 + 0j]]), centre=0, top_m=0, top_nu=0,
    ...     max_m=0, acceptance_degree=0)
    >>> rotated.tolist()
    [[(6+0j)]]
    """
    for nu_index in range(rotated.shape[0]):
        for w in range(rotated.shape[1]):
            rotated[nu_index, w] = 0.0
    for nu_index in range(acceptance_degree - top_nu, acceptance_degree + top_nu + 1):
        for m_index in range(max_m - top_m, max_m + top_m + 1):
            factor = rotation_rows[nu_index, m_index]
            if factor == 0.0:
                continue
            column = centre + (m_index - max_m)
            for w in range(rotated.shape[1]):
                rotated[nu_index, w] += factor * channels_of_point[column, w]


@njit(cache=True, nogil=True, inline="always")
def weight_fields_into(weighted: np.ndarray, first_rotated: np.ndarray,
                       second_rotated: np.ndarray, first_weight: float, second_weight: float,
                       has_second_field: bool, top_nu: int, acceptance_degree: int) -> None:
    r"""Fill ``weighted`` with :math:`\sigma_{1,b} S'^{(1)}_{\ell\nu} - \sigma_{2,b} S'^{(2)}_{\ell\nu}` (the source of step 7).

    The second field is left out when ``has_second_field`` is false, that is
    when all :math:`\sigma_{2,b}` are zero.

    Parameters
    ----------
    weighted : (2 L_A + 1, W) complex array
        Overwritten for :math:`|\nu| \le \min(\ell, L_A)`.
    first_rotated, second_rotated : (2 L_A + 1, W) complex arrays
        :math:`S'^{(1)}`, :math:`S'^{(2)}` (:func:`rotate_channels_into`).
    first_weight, second_weight : float
        :math:`\sigma_{1,b}`, :math:`\sigma_{2,b}`.
    has_second_field : bool
        Whether :math:`\sigma_{2,b} \ne 0` for some band.
    top_nu : int
        :math:`\min(\ell, L_A)`.
    acceptance_degree : int
        :math:`L_A`.

    Returns
    -------
    None

    Example
    -------
    :math:`0.5 \cdot 4 - 2 \cdot 1 = 0`:

    >>> weighted = np.empty((1, 1), complex)
    >>> weight_fields_into(weighted=weighted, first_rotated=np.array([[4.0 + 0j]]),
    ...     second_rotated=np.array([[1.0 + 0j]]), first_weight=0.5, second_weight=2.0,
    ...     has_second_field=True, top_nu=0, acceptance_degree=0)
    >>> weighted.tolist()
    [[0j]]
    """
    for nu_index in range(acceptance_degree - top_nu, acceptance_degree + top_nu + 1):
        for w in range(weighted.shape[1]):
            value = first_weight * first_rotated[nu_index, w]
            if has_second_field:
                value -= second_weight * second_rotated[nu_index, w]
            weighted[nu_index, w] = value


@njit(cache=True, nogil=True, inline="always")
def contract_degree_into(response_of_band: np.ndarray, rotated: np.ndarray,
                         channel_sum: np.ndarray, top_nu: int, acceptance_degree: int) -> None:
    r"""Add :math:`\sum_\nu S'_{\ell\nu}\, K_{\ell\nu}` to ``response_of_band`` (step 7).

    One term of :math:`R_b(\omega) = \sum_\ell \sum_\nu S'_{b,\ell\nu} K_{b,\ell\nu}`.
    A zero :math:`S'` is skipped.

    Parameters
    ----------
    response_of_band : (W,) complex array
        :math:`R_b(\omega)`, added to.
    rotated : (2 L_A + 1, W) complex array
        :math:`S'_{\ell\nu}` of the band.
    channel_sum : (2 L_A + 1, W) complex array
        :math:`K_{\ell\nu}` (:func:`radial_pair_sum_into`).
    top_nu : int
        :math:`\min(\ell, L_A)`.
    acceptance_degree : int
        :math:`L_A`.

    Returns
    -------
    None

    Example
    -------
    :math:`2 \cdot 3 + 1 \cdot 5 = 11` over :math:`\nu = \pm 1`, with :math:`\nu = 0` of :math:`S' = 0`:

    >>> response = np.zeros(1, complex)
    >>> contract_degree_into(response_of_band=response,
    ...     rotated=np.array([[2.0], [0.0], [1.0]]) + 0j,
    ...     channel_sum=np.array([[3.0], [7.0], [5.0]]) + 0j, top_nu=1, acceptance_degree=1)
    >>> response.tolist()
    [(11+0j)]
    """
    for nu_index in range(acceptance_degree - top_nu, acceptance_degree + top_nu + 1):
        for w in range(response_of_band.shape[0]):
            value = rotated[nu_index, w]
            if value == 0.0:
                continue
            response_of_band[w] += value * channel_sum[nu_index, w]


@njit(cache=True, nogil=True, inline="always")
def band_sum_into(result: np.ndarray, response: np.ndarray, scale_phase: np.ndarray,
                  active_bands: np.ndarray) -> None:
    r"""Step 8: add :math:`\sum_b o_{b,d}\, s_b(r)\, e^{i\omega r/v_b}\, R_b(\omega)` of the active bands to ``result``.

    The scale and phase of a band do not depend on the degree, so they
    multiply the sum over the degrees :math:`R_b` once.

    Parameters
    ----------
    result : (W,) complex array
        :math:`N_d(\omega)` of the OM, added to.
    response : (B, W) complex array
        :math:`R_b(\omega)`, the sum of steps 5-7 over the degrees.
    scale_phase : (B, W) complex array
        Step 4.
    active_bands : (B,) bool array
        Step 2.

    Returns
    -------
    None

    Example
    -------
    Only the first band is active: :math:`2 \cdot 0.5 = 1`:

    >>> result = np.zeros(1, complex)
    >>> band_sum_into(result=result, response=np.array([[2.0 + 0j], [5.0 + 0j]]),
    ...     scale_phase=np.array([[0.5 + 0j], [1.0 + 0j]]), active_bands=np.array([True, False]))
    >>> result.tolist()
    [(1+0j)]
    """
    for band in range(len(active_bands)):
        if active_bands[band]:
            for w in range(result.shape[0]):
                result[w] += response[band, w] * scale_phase[band, w]


# ---------------------------------------------------------------------------
# The fused kernels (steps 1-8)
# ---------------------------------------------------------------------------

# Hot loop: 160 points, 400 OMs, 65 frequencies, kernel degree 16, one band,
# 14 threads: response_two_fields 0.06 s, response_per_band 0.07 s
# (PYTHONPATH=src python scripts/shower_basis/time_axial_slices.py, "response").
@njit(cache=True, nogil=True, parallel=True)
def _two_field_kernel(points, receivers, om_axes, first_channels, second_channels, first_scale,
                      second_scale, out_scale, degree_start, degree, max_m, acceptance_degree,
                      alpha, pair_lambda, pair_mu, log_r, coefficients, absorption_per_m,
                      speed_m_per_ns, omega_per_ns, flight_phase_removed, start_norm, jmax,
                      radial_low_m, radial_high_m, amplitude, envelope, tolerance_per_point):
    r"""Steps 1-8 for the source :math:`\sigma_{1,b} A^{(1)} - \sigma_{2,b} A^{(2)}`.

    The channels are rotated once per pair and degree for both fields; the
    band weights :math:`\sigma_{f,b}` are applied after the rotation,
    :math:`\sigma_{1,b} S'^{(1)} - \sigma_{2,b} S'^{(2)}`.

    Parameters
    ----------
    points, receivers : (P, 3), (D, 3) arrays
        Source points and OM centres in the source frame, m.
    om_axes : (D, 3) array
        OM axes in the source frame.
    first_channels, second_channels : (P, C, W) complex arrays
        :math:`A^{(1)}`, :math:`A^{(2)}`.
    first_scale, second_scale : (B,) arrays
        :math:`\sigma_{1,b}`, :math:`\sigma_{2,b}`; the second field is
        skipped when all :math:`\sigma_{2,b}` are zero.
    out_scale : (B, D) array
        :math:`o_{b,d}`.
    degree_start : (L + 2,) int array
        First channel of every degree.
    degree, max_m, acceptance_degree : int
        :math:`L` of the kernel, :math:`M`, :math:`L_A`.
    alpha, pair_lambda, pair_mu, log_r, coefficients
        As in :func:`radial_pair_sum_into`.
    absorption_per_m, speed_m_per_ns : (B,) arrays
        :math:`\mu_{a,b}`, 1/m; :math:`v_b`, m/ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight_phase_removed : bool
        The table has the flight phase removed.
    start_norm, jmax
        :func:`lighthit._directional_numba.wigner_start_norms` of ``jmax``.
    radial_low_m, radial_high_m : float
        Radial window, m.
    amplitude, envelope, tolerance_per_point
        The screen, :func:`pair_setup_into`.

    Returns
    -------
    (D, W) complex array
        Before the time origin of the source.

    Example
    -------
    Called by :func:`response_two_fields`; see its example.
    """
    frequencies = len(omega_per_ns)
    receiver_count = receivers.shape[0]
    band_count = coefficients.shape[0]
    has_second_field = np.any(second_scale != 0.0)
    width = 2 * acceptance_degree + 1
    result = np.zeros((receiver_count, frequencies), np.complex128)
    for receiver in prange(receiver_count):
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        axis_harmonics = np.empty((acceptance_degree + 1) * (acceptance_degree + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        first_rotated = np.empty((width, frequencies), np.complex128)
        second_rotated = np.empty((width, frequencies), np.complex128)
        weighted = np.empty((width, frequencies), np.complex128)
        channel_sum = np.empty((width, frequencies), np.complex128)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty((band_count, frequencies), np.complex128)
        response = np.empty((band_count, frequencies), np.complex128)
        active_bands = np.empty(band_count, np.bool_)
        for point in range(points.shape[0]):
            # 1-4. geometry, screen, OM axis and Wigner d, scale and phase of every band
            setup = pair_setup_into(
                point=point, receiver=receiver, points=points, receivers=receivers,
                om_axes=om_axes, degree=degree, max_m=max_m, acceptance_degree=acceptance_degree,
                log_r=log_r, radial_low_m=radial_low_m, radial_high_m=radial_high_m,
                amplitude=amplitude, envelope=envelope, absorption_per_m=absorption_per_m,
                speed_m_per_ns=speed_m_per_ns, out_scale=out_scale,
                tolerance_per_point=tolerance_per_point, omega_per_ns=omega_per_ns,
                flight_phase_removed=flight_phase_removed, start_norm=start_norm, jmax=jmax,
                active_bands=active_bands, cosines=cosines, sines=sines,
                axis_harmonics=axis_harmonics, wigner=wigner, scale_phase=scale_phase,
                response=response)
            if not setup.computed:
                continue
            for ell in range(degree + 1):
                top_m = min(ell, max_m)
                top_nu = min(ell, acceptance_degree)
                centre = degree_start[ell] + top_m
                # 5. rows E^l, and S'_(l nu) = sum_m E^l_(nu m) A_(l m) of both fields
                real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell,
                                        max_out=acceptance_degree, max_m=max_m, cosines=cosines,
                                        sines=sines)
                rotate_channels_into(rotated=first_rotated, rotation_rows=rotation_rows,
                                     channels_of_point=first_channels[point], centre=centre,
                                     top_m=top_m, top_nu=top_nu, max_m=max_m,
                                     acceptance_degree=acceptance_degree)
                if has_second_field:
                    rotate_channels_into(rotated=second_rotated, rotation_rows=rotation_rows,
                                         channels_of_point=second_channels[point], centre=centre,
                                         top_m=top_m, top_nu=top_nu, max_m=max_m,
                                         acceptance_degree=acceptance_degree)
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    # 6. the kernel of degree l seen by the OM
                    radial_pair_sum_into(channel_sum=channel_sum, coefficients=coefficients,
                                         band=band, interval=setup.interval, ell=ell,
                                         tau=setup.tau, top_nu=top_nu, pair_lambda=pair_lambda,
                                         pair_mu=pair_mu, alpha=alpha,
                                         axis_harmonics=axis_harmonics,
                                         acceptance_degree=acceptance_degree)
                    # 7. sum over nu of (s1 S'1 - s2 S'2) K
                    weight_fields_into(weighted=weighted, first_rotated=first_rotated,
                                       second_rotated=second_rotated,
                                       first_weight=first_scale[band],
                                       second_weight=second_scale[band],
                                       has_second_field=has_second_field, top_nu=top_nu,
                                       acceptance_degree=acceptance_degree)
                    contract_degree_into(response_of_band=response[band], rotated=weighted,
                                         channel_sum=channel_sum, top_nu=top_nu,
                                         acceptance_degree=acceptance_degree)
            # 8. the scale and phase of a band is common to all degrees: once after their sum
            band_sum_into(result=result[receiver], response=response, scale_phase=scale_phase,
                          active_bands=active_bands)
    return result


@njit(cache=True, nogil=True, parallel=True)
def _band_kernel(points, receivers, om_axes, channels, out_scale, degree_start, degree, max_m,
                 acceptance_degree, alpha, pair_lambda, pair_mu, log_r, coefficients,
                 absorption_per_m, speed_m_per_ns, omega_per_ns, flight_phase_removed,
                 start_norm, jmax, radial_low_m, radial_high_m, amplitude, envelope,
                 tolerance_per_point):
    r"""Steps 1-8 for a separate source :math:`S_b` of every band on shared points.

    Parameters
    ----------
    channels : (B, P, C, W) complex array
        :math:`S_{b,p,\ell m}(\omega)`, aligned to a common time origin.
    points, receivers, om_axes, out_scale, degree_start, degree, max_m, acceptance_degree, alpha, pair_lambda, pair_mu, log_r, coefficients, absorption_per_m, speed_m_per_ns, omega_per_ns, flight_phase_removed, start_norm, jmax, radial_low_m, radial_high_m, amplitude, envelope, tolerance_per_point
        As in :func:`_two_field_kernel`.

    Returns
    -------
    (D, W) complex array
        Before the time origin of the sources.

    Example
    -------
    Called by :func:`response_per_band`; see its example.
    """
    frequencies = len(omega_per_ns)
    receiver_count = receivers.shape[0]
    band_count = coefficients.shape[0]
    width = 2 * acceptance_degree + 1
    result = np.zeros((receiver_count, frequencies), np.complex128)
    for receiver in prange(receiver_count):
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        axis_harmonics = np.empty((acceptance_degree + 1) * (acceptance_degree + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        rotated = np.empty((band_count, width, frequencies), np.complex128)
        channel_sum = np.empty((width, frequencies), np.complex128)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty((band_count, frequencies), np.complex128)
        response = np.empty((band_count, frequencies), np.complex128)
        active_bands = np.empty(band_count, np.bool_)
        for point in range(points.shape[0]):
            # 1-4. geometry, screen, OM axis and Wigner d, scale and phase of every band
            setup = pair_setup_into(
                point=point, receiver=receiver, points=points, receivers=receivers,
                om_axes=om_axes, degree=degree, max_m=max_m, acceptance_degree=acceptance_degree,
                log_r=log_r, radial_low_m=radial_low_m, radial_high_m=radial_high_m,
                amplitude=amplitude, envelope=envelope, absorption_per_m=absorption_per_m,
                speed_m_per_ns=speed_m_per_ns, out_scale=out_scale,
                tolerance_per_point=tolerance_per_point, omega_per_ns=omega_per_ns,
                flight_phase_removed=flight_phase_removed, start_norm=start_norm, jmax=jmax,
                active_bands=active_bands, cosines=cosines, sines=sines,
                axis_harmonics=axis_harmonics, wigner=wigner, scale_phase=scale_phase,
                response=response)
            if not setup.computed:
                continue
            for ell in range(degree + 1):
                top_m = min(ell, max_m)
                top_nu = min(ell, acceptance_degree)
                centre = degree_start[ell] + top_m
                # 5. rows E^l, and S'_(b, l nu) = sum_m E^l_(nu m) S_(b, l m) of every band
                real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell,
                                        max_out=acceptance_degree, max_m=max_m, cosines=cosines,
                                        sines=sines)
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    rotate_channels_into(rotated=rotated[band], rotation_rows=rotation_rows,
                                         channels_of_point=channels[band, point], centre=centre,
                                         top_m=top_m, top_nu=top_nu, max_m=max_m,
                                         acceptance_degree=acceptance_degree)
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    # 6. the kernel of degree l seen by the OM
                    radial_pair_sum_into(channel_sum=channel_sum, coefficients=coefficients,
                                         band=band, interval=setup.interval, ell=ell,
                                         tau=setup.tau, top_nu=top_nu, pair_lambda=pair_lambda,
                                         pair_mu=pair_mu, alpha=alpha,
                                         axis_harmonics=axis_harmonics,
                                         acceptance_degree=acceptance_degree)
                    # 7. sum over nu of S'_b K
                    contract_degree_into(response_of_band=response[band], rotated=rotated[band],
                                         channel_sum=channel_sum, top_nu=top_nu,
                                         acceptance_degree=acceptance_degree)
            # 8. the scale and phase of a band is common to all degrees: once after their sum
            band_sum_into(result=result[receiver], response=response, scale_phase=scale_phase,
                          active_bands=active_bands)
    return result


# ---------------------------------------------------------------------------
# Inputs of the kernels
# ---------------------------------------------------------------------------

def kernel_bundle(kernels: Sequence[PreparedDirectionalKernel]) -> dict:
    r"""The order :math:`\ge 2` bundle of the responses from one prepared kernel per band.

    The same dictionary as :meth:`lighthit.ge2_kernel_store.Ge2KernelStore.bundle`
    builds from the kernel tables of the route,
    in double precision: the shared grid and pairs, and per band :math:`b`
    the order :math:`\ge 2` spline (order index 1 of
    :attr:`lighthit._directional_numba.PreparedDirectionalKernel.coefficients`),
    :math:`\mu_{a,b}` and :math:`v_b`.

    Parameters
    ----------
    kernels : sequence of lighthit._directional_numba.PreparedDirectionalKernel
        One per band, on the same radial grid, pairs and frequencies.

    Returns
    -------
    dict
        ``degree``, ``acceptance_degree``, ``pair_lambda``, ``pair_mu``,
        ``omega``, ``log_r``, ``phase``; ``coefficients`` of shape
        :math:`(B, J, L + 1, P, 4, W)`, ``absorption`` and ``speed`` of
        shape :math:`(B,)`; ``_norm_cache``, empty, for
        :func:`lighthit.basis_screen.radial_norm_bound`.

    Example
    -------
    >>> from lighthit._directional_numba import PreparedDirectionalKernel
    >>> kernel = PreparedDirectionalKernel(
    ...     degree=0, acceptance_degree=0, pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int),
    ...     omega_per_ns=np.zeros(1), log_r=np.log([1.0, 2.0]),
    ...     coefficients=np.zeros((1, 1, 1, 4, 2, 1), complex), absorption_per_m=0.02,
    ...     speed_m_per_ns=0.22, radial_phase="flight")
    >>> bundle = kernel_bundle([kernel, kernel])
    >>> bundle["coefficients"].shape, bundle["absorption"].tolist()
    ((2, 1, 1, 1, 4, 1), [0.02, 0.02])
    """
    first = kernels[0]
    for kernel in kernels[1:]:
        if (not np.array_equal(kernel.log_r, first.log_r)
                or kernel.radial_phase != first.radial_phase
                or not np.array_equal(kernel.omega_per_ns, first.omega_per_ns)
                or not np.array_equal(kernel.pair_lambda, first.pair_lambda)
                or not np.array_equal(kernel.pair_mu, first.pair_mu)):
            raise ValueError("the kernels of the bands differ in their grid, pairs or frequencies")
    return dict(degree=first.degree, acceptance_degree=first.acceptance_degree,
                pair_lambda=first.pair_lambda, pair_mu=first.pair_mu,
                omega=first.omega_per_ns, log_r=first.log_r, phase=first.radial_phase,
                coefficients=np.stack([kernel.coefficients[:, :, :, :, 1, :]
                                       for kernel in kernels]),
                absorption=np.array([kernel.absorption_per_m for kernel in kernels], float),
                speed=np.array([kernel.speed_m_per_ns for kernel in kernels], float),
                _norm_cache={})


@dataclass(frozen=True)
class PairGeometry:
    r"""Source points, OM centres and OM axes in the frame of the source axis.

    Attributes
    ----------
    points_m : (P, 3) array
        :math:`\hat{\mathbf R}(\mathbf x_p - \bar{\mathbf x})`, m.
    receivers_m : (D, 3) array
        :math:`\hat{\mathbf R}(\mathbf x_d - \bar{\mathbf x})`, m.
    om_axes : (D, 3) array
        :math:`\hat{\mathbf R}\hat n_d`.
    """
    points_m: np.ndarray
    receivers_m: np.ndarray
    om_axes: np.ndarray


def pair_geometry_in_source_frame(frame: AxisFrame, points_m: np.ndarray, receivers_m: ArrayLike,
                                  look_directions: ArrayLike) -> PairGeometry:
    r"""Rotate the points, the OMs and their axes into the frame :math:`(\hat e_1, \hat e_2, \hat a)` about the centre :math:`\bar{\mathbf x}`.

    Parameters
    ----------
    frame : lighthit.axial_source.AxisFrame
        The source frame.
    points_m : (P, 3) array
        Source points in detector coordinates, m.
    receivers_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes :math:`\hat n_d`.

    Returns
    -------
    PairGeometry

    Example
    -------
    >>> from lighthit.axial_source import AxisFrame
    >>> frame = AxisFrame(centre_m=np.array([1.0, 0.0, 0.0]), axis=np.array([1.0, 0.0, 0.0]),
    ...                   first=np.array([0.0, 1.0, 0.0]), second=np.array([0.0, 0.0, 1.0]))
    >>> pair_geometry_in_source_frame(frame, points_m=np.array([[3.0, 0.0, 0.0]]),
    ...     receivers_m=[[1.0, 2.0, 0.0]], look_directions=[[0.0, 0.0, 1.0]]).points_m.tolist()
    [[0.0, 0.0, 2.0]]
    """
    centre = np.asarray(frame.centre_m, float)
    points = np.ascontiguousarray(frame.rotate(points_m - centre))
    receivers = np.atleast_2d(np.asarray(receivers_m, float))
    return PairGeometry(points_m=points,
                        receivers_m=np.ascontiguousarray(frame.rotate(receivers - centre)),
                        om_axes=np.ascontiguousarray(frame.rotate(
                            np.atleast_2d(np.asarray(look_directions, float)))))


@dataclass(frozen=True)
class RadialWindow:
    """Distances of a pair (point, OM) that enter the sum.

    Attributes
    ----------
    low_m, high_m : float
        Pairs with :math:`r` outside :math:`[r_{low}, r_{high}]` are skipped, m.
    """
    low_m: float
    high_m: float


def radial_window(log_r: np.ndarray, geometry: PairGeometry,
                  window_m: tuple[float, float] | None) -> RadialWindow:
    r"""The radial window of the sum: the range of the table, or a window inside it.

    Without a window every pair must lie inside the table,
    :math:`r_0 \le r \le r_{R-1}`; with one, pairs outside it are skipped and
    the caller accounts for their light (the near field,
    :mod:`lighthit.near_field`, and the radial tail, :mod:`lighthit.radial_tail`).

    Parameters
    ----------
    log_r : (R,) array
        :math:`\ln r_j` of the table.
    geometry : PairGeometry
        The pairs.
    window_m : (low, high) or None
        Requested window, m; inside the table up to :data:`WINDOW_SLACK_M`.

    Returns
    -------
    RadialWindow

    Raises
    ------
    ValueError
        A pair outside the table without a window, or a window outside the table.

    Example
    -------
    >>> geometry = PairGeometry(points_m=np.zeros((1, 3)), receivers_m=np.array([[0.0, 0.0, 5.0]]),
    ...                         om_axes=np.array([[0.0, 0.0, 1.0]]))
    >>> radial_window(np.log([2.0, 10.0]), geometry, (3.0, 8.0))
    RadialWindow(low_m=3.0, high_m=8.0)
    """
    low = float(np.exp(log_r[0]))
    high = float(np.exp(log_r[-1]))
    if window_m is None:
        for receiver in geometry.receivers_m:
            radius = np.linalg.norm(geometry.points_m - receiver, axis=1)
            if np.any(radius < low) or np.any(radius > high):
                raise ValueError(
                    f"distance between a source point and an OM outside the table range "
                    f"[{low:.3g}, {high:.3g}] m")
        return RadialWindow(low_m=low, high_m=high)
    window_low, window_high = map(float, window_m)
    if (not np.isfinite(window_low) or not np.isfinite(window_high)
            or window_low < low - WINDOW_SLACK_M or window_high > high + WINDOW_SLACK_M
            or window_low >= window_high):
        raise ValueError(
            f"radial window ({window_low:.3g}, {window_high:.3g}) m must lie inside the "
            f"table range [{low:.3g}, {high:.3g}] m")
    return RadialWindow(low_m=window_low, high_m=window_high)


def _check_tolerance(absolute_tolerance_pe: float) -> None:
    """Refuse a negative or infinite screen tolerance."""
    if not np.isfinite(absolute_tolerance_pe) or absolute_tolerance_pe < 0:
        raise ValueError("absolute_tolerance_pe must be finite and nonnegative")


def _check_two_field_inputs(bundle: dict, first_source: AxialSource, second_source: AxialSource,
                            omega: np.ndarray, absolute_tolerance_pe: float) -> np.ndarray:
    """Stage a of :func:`response_two_fields`: refuse inconsistent inputs; return the shared points, m."""
    if first_source.channels.shape[2] != len(omega):
        raise ValueError("source and kernel frequency grids differ")
    if bundle["degree"] > first_source.degree:
        raise ValueError("source degree is insufficient")
    _check_tolerance(absolute_tolerance_pe)
    points = np.asarray(first_source.points_m(), float)
    if not np.array_equal(points, np.asarray(second_source.points_m(), float)):
        raise ValueError("the two fields must share their points")
    return points


def _check_band_sources(bundle: dict, sources: list[AxialSource],
                        absolute_tolerance_pe: float) -> np.ndarray:
    """Stage a of :func:`response_per_band`: refuse inconsistent inputs; return the shared points, m."""
    if not sources or len(sources) != len(bundle["absorption"]):
        raise ValueError("one spectral source is needed for each bundled wavelength")
    first = sources[0]
    points = np.asarray(first.points_m(), float)
    for item in sources:
        if (not np.array_equal(item.points_m(), points)
                or item.channels.shape != first.channels.shape
                or item.azimuthal_degree != first.azimuthal_degree
                or not np.array_equal(item.frame.axis, first.frame.axis)):
            raise ValueError("fused spectral sources must share points and angular layout")
    _check_tolerance(absolute_tolerance_pe)
    return points


def _channels_on_common_origin(sources: list[AxialSource], omega: np.ndarray,
                               channel_dtype: type) -> tuple[np.ndarray, float]:
    r"""The channels :math:`S_b e^{i\omega (t_{ref,b} - t_{ref})}` of every band, and :math:`t_{ref} = \min_b t_{ref,b}`."""
    reference_ns = min(float(item.reference_ns) for item in sources)
    channels = np.empty((len(sources),) + sources[0].channels.shape, channel_dtype)
    for index, item in enumerate(sources):
        phase = np.exp(1j * omega * (item.reference_ns - reference_ns))
        channels[index] = item.channels * phase[None, None, :]
    return channels, reference_ns


@dataclass(frozen=True)
class ScreenBounds:
    r"""The bounds of the screen (step 2) that the kernels read.

    Attributes
    ----------
    amplitude : (B, P) array
        :math:`B_{b,p}`, bound of the source (:func:`lighthit.basis_screen.source_norm_bound`),
        or shape ``(B, 0)`` when the screen is off.
    envelope : (B, J) array
        :math:`E_{b,j}`, bound of the kernel (:func:`lighthit.basis_screen.radial_norm_bound`),
        or shape ``(B, 0)`` when the screen is off.
    tolerance_per_point_pe : float
        :math:`\varepsilon / P_{pts}`, pe; 0 when the screen is off. The
        kernel divides it further by the number of bands.
    """
    amplitude: np.ndarray
    envelope: np.ndarray
    tolerance_per_point_pe: float

    @classmethod
    def off(cls, band_count: int) -> ScreenBounds:
        """The screen that keeps every pair: empty bounds and tolerance 0."""
        return cls(amplitude=np.zeros((band_count, 0)), envelope=np.zeros((band_count, 0)),
                   tolerance_per_point_pe=0.0)


def two_field_screen_bounds(bundle: dict, coefficients: np.ndarray, alpha: np.ndarray,
                            first_source: AxialSource, second_source: AxialSource,
                            first_scale: np.ndarray, second_scale: np.ndarray,
                            absolute_tolerance_pe: float) -> ScreenBounds:
    r"""Stage c of :func:`response_two_fields`: :math:`B_{b,p} = |\sigma_{1,b}| B^{(1)}_p + |\sigma_{2,b}| B^{(2)}_p` and :math:`E_{b,j}`.

    The second field enters only when some :math:`\sigma_{2,b}` is not zero.
    With ``absolute_tolerance_pe = 0`` the screen is off.

    Parameters
    ----------
    bundle : dict
        As in :func:`response_two_fields`.
    coefficients : (B, J, L + 1, P, 4, W) complex array
        The bundle's spline, restricted to the frequencies in use.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    first_source, second_source : lighthit.axial_source.AxialSource
        :math:`A^{(1)}`, :math:`A^{(2)}`.
    first_scale, second_scale : (B,) arrays
        :math:`\sigma_{1,b}`, :math:`\sigma_{2,b}`.
    absolute_tolerance_pe : float
        :math:`\varepsilon`, pe.

    Returns
    -------
    ScreenBounds

    Example
    -------
    The screen is off at zero tolerance, whatever the sources are; the
    bounds are empty (here 3 bands):

    >>> bounds = two_field_screen_bounds(None, None, None, None, None,
    ...     np.ones(3), np.zeros(3), absolute_tolerance_pe=0.0)
    >>> bounds.amplitude.shape, bounds.tolerance_per_point_pe
    ((3, 0), 0.0)
    """
    if not absolute_tolerance_pe:
        return ScreenBounds.off(len(first_scale))
    amplitude = np.abs(first_scale)[:, None] * source_norm_bound(first_source)
    if np.any(np.asarray(second_scale) != 0.0):
        amplitude += np.abs(second_scale)[:, None] * source_norm_bound(second_source)
    return ScreenBounds(
        amplitude=np.ascontiguousarray(amplitude),
        envelope=radial_norm_bound(bundle, coefficients, alpha),
        tolerance_per_point_pe=float(absolute_tolerance_pe) / max(len(first_source.points_m()), 1))


def band_screen_bounds(bundle: dict, alpha: np.ndarray, sources: list[AxialSource],
                       channels: np.ndarray, absolute_tolerance_pe: float) -> ScreenBounds:
    r"""Stage c of :func:`response_per_band`: :math:`B_{b,p}` of the rounded channels that the kernel reads, and :math:`E_{b,j}`.

    With ``absolute_tolerance_pe = 0`` the screen is off.

    Parameters
    ----------
    bundle : dict
        As in :func:`response_two_fields`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    sources : list of lighthit.axial_source.AxialSource
        :math:`S_b`.
    channels : (B, P, C, W) complex array
        The channels of the sources on the common time origin, in the
        precision of the kernel.
    absolute_tolerance_pe : float
        :math:`\varepsilon`, pe.

    Returns
    -------
    ScreenBounds

    Example
    -------
    >>> band_screen_bounds(None, None, [None, None], None, 0.0).amplitude.shape
    (2, 0)
    """
    if not absolute_tolerance_pe:
        return ScreenBounds.off(len(sources))
    amplitude = np.stack([source_norm_bound(replace(source, channels=channels[index]))
                          for index, source in enumerate(sources)])
    return ScreenBounds(
        amplitude=np.ascontiguousarray(amplitude),
        envelope=radial_norm_bound(bundle, bundle["coefficients"], alpha),
        tolerance_per_point_pe=(float(absolute_tolerance_pe)
                                / max(len(sources[0].points_m()), 1)))


# ---------------------------------------------------------------------------
# The responses
# ---------------------------------------------------------------------------

def response_two_fields(bundle: dict, first_source: AxialSource, second_source: AxialSource,
                        receivers_m: ArrayLike, look_directions: ArrayLike, alpha: ArrayLike,
                        first_scale: ArrayLike, second_scale: ArrayLike, out_scale: ArrayLike, *,
                        frequencies: slice | np.ndarray | None = None,
                        radial_window_m: tuple[float, float] | None = None,
                        absolute_tolerance_pe: float = 0.0) -> np.ndarray:
    r"""Order :math:`\ge 2` response of every OM to two Cherenkov yield fields, summed over the bands of a bundle.

    .. math::
        N_d(\omega) = e^{i\omega t_{ref}} \sum_b o_{b,d} \sum_p
            K_{b,pd}(\omega) \cdot \bigl(\sigma_{1,b} A^{(1)}_p - \sigma_{2,b} A^{(2)}_p\bigr)(\omega),

    with :math:`K` the kernel of the module docstring (steps 1-8). The two
    fields share their points; the light of an element in band :math:`b` is
    :math:`\sigma_{1,b} c_0 - \sigma_{2,b} c_2`
    (:meth:`lighthit.g4_source.SpectralLightElements.field`).

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle: ``coefficients``
        (B, J, L + 1, P, 4, W), ``log_r``, ``omega``, ``absorption``, ``speed``,
        ``phase``, ``degree``, ``acceptance_degree``, ``pair_lambda``, ``pair_mu``.
    first_source, second_source : lighthit.axial_source.AxialSource
        :math:`A^{(1)}`, :math:`A^{(2)}` on the same points, degree at least
        that of the bundle.
    receivers_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes.
    alpha : array
        :math:`\alpha_\lambda`, sr; the first :math:`L_A + 1` are used.
    first_scale, second_scale : (B,) arrays
        :math:`\sigma_{1,b}`, :math:`\sigma_{2,b}`.
    out_scale : (B, D) array
        :math:`o_{b,d}`, m\ :sup:`2`.
    frequencies : slice or int array, optional
        Subset of the bundle's frequencies; the sources hold only these.
    radial_window_m : (low, high), optional
        Skip pairs outside this window (:func:`radial_window`); the caller
        accounts for their light.
    absolute_tolerance_pe : float
        :math:`\varepsilon` of the screen (step 2); 0 (the default) computes
        every pair.

    Returns
    -------
    (W, D) complex array
        :math:`N_d(\omega)`, pe.

    Example
    -------
    One band, one point, a kernel :math:`t/s = 1` of degree 0 and
    :math:`\alpha_0 Y_{00}(\hat a) = 1`: the channel :math:`A_{00} = 1` gives
    :math:`s(r) = 1/(4\pi r^2)` at 2 m:

    >>> from lighthit.axial_source import AxialSource, AxisFrame
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> source = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
    ...     channels=np.ones((1, 1, 1), complex), kept=np.zeros(1, int),
    ...     channel_degree=np.zeros(1, int), degree=0, azimuthal_degree=0, reference_ns=0.0,
    ...     summary={})
    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(coefficients=coefficients, log_r=np.log([1.0, 4.0]), omega=np.zeros(1),
    ...     absorption=np.zeros(1), speed=np.ones(1), phase="flight", degree=0,
    ...     acceptance_degree=0, pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int))
    >>> response = response_two_fields(bundle, source, source,
    ...     receivers_m=[[0.0, 0.0, 2.0]], look_directions=[[0.0, 0.0, 1.0]],
    ...     alpha=np.sqrt([4 * np.pi]), first_scale=np.ones(1), second_scale=np.zeros(1),
    ...     out_scale=np.ones((1, 1)))
    >>> bool(np.isclose(response[0, 0], 1 / (4 * np.pi * 2.0 ** 2)))
    True
    """
    coefficients = bundle["coefficients"]
    omega = bundle["omega"]
    if frequencies is not None:
        coefficients = coefficients[..., frequencies]
        omega = omega[frequencies]

    # a. checks
    points = _check_two_field_inputs(bundle, first_source, second_source, omega,
                                     absolute_tolerance_pe)
    acceptance_degree = int(bundle["acceptance_degree"])
    alpha = np.ascontiguousarray(np.asarray(alpha, float)[:acceptance_degree + 1])
    max_m = min(int(first_source.azimuthal_degree), int(bundle["degree"]))
    degree_start = harmonic_layout(first_source.degree, first_source.azimuthal_degree).degree_start

    # b. the pairs in the source frame, the radial window
    geometry = pair_geometry_in_source_frame(first_source.frame, points_m=points,
                                             receivers_m=receivers_m,
                                             look_directions=look_directions)
    window = radial_window(bundle["log_r"], geometry, radial_window_m)

    # c. the bounds of the screen
    screen = two_field_screen_bounds(
        bundle, coefficients, alpha, first_source=first_source, second_source=second_source,
        first_scale=first_scale, second_scale=second_scale,
        absolute_tolerance_pe=absolute_tolerance_pe)

    # d. the Wigner tables up to max(M, L_A)
    jmax = max(max_m, acceptance_degree)

    # 1-8. the fused sum over the pairs, then the time origin of the source
    result = _two_field_kernel(
        points=geometry.points_m, receivers=geometry.receivers_m, om_axes=geometry.om_axes,
        first_channels=np.ascontiguousarray(first_source.channels),
        second_channels=np.ascontiguousarray(second_source.channels),
        first_scale=np.asarray(first_scale, float), second_scale=np.asarray(second_scale, float),
        out_scale=np.ascontiguousarray(out_scale, dtype=float), degree_start=degree_start,
        degree=int(bundle["degree"]), max_m=int(max_m), acceptance_degree=acceptance_degree,
        alpha=alpha, pair_lambda=bundle["pair_lambda"], pair_mu=bundle["pair_mu"],
        log_r=bundle["log_r"], coefficients=coefficients, absorption_per_m=bundle["absorption"],
        speed_m_per_ns=bundle["speed"], omega_per_ns=omega,
        flight_phase_removed=bundle["phase"] == "flight", start_norm=wigner_start_norms(jmax),
        jmax=int(jmax), radial_low_m=window.low_m, radial_high_m=window.high_m,
        amplitude=screen.amplitude, envelope=screen.envelope,
        tolerance_per_point=screen.tolerance_per_point_pe)
    carrier = np.exp(1j * omega * first_source.reference_ns)
    return result.T * carrier[:, None]


def response_per_band(bundle: dict, sources: list[AxialSource], receivers_m: ArrayLike,
                      look_directions: ArrayLike, alpha: ArrayLike, out_scale: ArrayLike, *,
                      radial_window_m: tuple[float, float] | None = None,
                      channel_dtype: type = np.complex64,
                      absolute_tolerance_pe: float = 0.0) -> np.ndarray:
    r"""Order :math:`\ge 2` response of every OM to a separate source of every band, on shared points.

    .. math::
        N_d(\omega) = e^{i\omega t_{ref}} \sum_b o_{b,d} \sum_p K_{b,pd}(\omega) \cdot
            S_{b,p}(\omega)\, e^{i\omega (t_{ref,b} - t_{ref})},
        \qquad t_{ref} = \min_b t_{ref,b}.

    The sources may have their own time origins :math:`t_{ref,b}`; their
    channels are moved to the common origin before the sum and stored in
    ``channel_dtype``.

    Parameters
    ----------
    bundle : dict
        As in :func:`response_two_fields`, one band per source.
    sources : list of lighthit.axial_source.AxialSource
        :math:`S_b` on the same points, with the same channels and frame axis.
    receivers_m, look_directions, alpha, out_scale, radial_window_m, absolute_tolerance_pe
        As in :func:`response_two_fields`.
    channel_dtype : numpy dtype
        Precision of the aligned channels. ``complex64`` by default, the
        precision of the spectral fusion of the shower route
        (``ShowerBasis.spectral_fusion``): half the memory of the stacked
        sources; the sum itself runs in double precision.

    Returns
    -------
    (W, D) complex array
        :math:`N_d(\omega)`, pe.

    Example
    -------
    The source of the example of :func:`response_two_fields` as one band:

    >>> from lighthit.axial_source import AxialSource, AxisFrame
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> source = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
    ...     channels=np.ones((1, 1, 1), complex), kept=np.zeros(1, int),
    ...     channel_degree=np.zeros(1, int), degree=0, azimuthal_degree=0, reference_ns=0.0,
    ...     summary={})
    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(coefficients=coefficients, log_r=np.log([1.0, 4.0]), omega=np.zeros(1),
    ...     absorption=np.zeros(1), speed=np.ones(1), phase="flight", degree=0,
    ...     acceptance_degree=0, pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int))
    >>> response = response_per_band(bundle, [source], receivers_m=[[0.0, 0.0, 2.0]],
    ...     look_directions=[[0.0, 0.0, 1.0]], alpha=np.sqrt([4 * np.pi]),
    ...     out_scale=np.ones((1, 1)), channel_dtype=np.complex128)
    >>> bool(np.isclose(response[0, 0], 1 / (4 * np.pi * 2.0 ** 2)))
    True
    """
    sources = list(sources)
    omega = np.asarray(bundle["omega"])

    # a. checks
    points = _check_band_sources(bundle, sources, absolute_tolerance_pe)
    first = sources[0]
    channels, reference_ns = _channels_on_common_origin(sources, omega, channel_dtype)
    degree_start = harmonic_layout(first.degree, first.azimuthal_degree).degree_start
    acceptance_degree = int(bundle["acceptance_degree"])
    alpha = np.ascontiguousarray(np.asarray(alpha, float)[:acceptance_degree + 1])
    max_m = min(int(first.azimuthal_degree), int(bundle["degree"]))

    # b. the pairs in the source frame, the radial window
    geometry = pair_geometry_in_source_frame(first.frame, points_m=points,
                                             receivers_m=receivers_m,
                                             look_directions=look_directions)
    window = radial_window(bundle["log_r"], geometry, radial_window_m)

    # c. the bounds of the screen, of the rounded channels that the kernel reads
    screen = band_screen_bounds(bundle, alpha, sources=sources, channels=channels,
                                absolute_tolerance_pe=absolute_tolerance_pe)

    # d. the Wigner tables up to max(M, L_A)
    jmax = max(max_m, acceptance_degree)

    # 1-8. the fused sum over the pairs, then the common time origin
    result = _band_kernel(
        points=geometry.points_m, receivers=geometry.receivers_m, om_axes=geometry.om_axes,
        channels=np.ascontiguousarray(channels), out_scale=np.ascontiguousarray(out_scale, float),
        degree_start=degree_start, degree=int(bundle["degree"]), max_m=int(max_m),
        acceptance_degree=acceptance_degree, alpha=alpha, pair_lambda=bundle["pair_lambda"],
        pair_mu=bundle["pair_mu"], log_r=bundle["log_r"], coefficients=bundle["coefficients"],
        absorption_per_m=bundle["absorption"], speed_m_per_ns=bundle["speed"],
        omega_per_ns=omega, flight_phase_removed=bundle["phase"] == "flight",
        start_norm=wigner_start_norms(jmax), jmax=int(jmax), radial_low_m=window.low_m,
        radial_high_m=window.high_m, amplitude=screen.amplitude, envelope=screen.envelope,
        tolerance_per_point=screen.tolerance_per_point_pe)
    return result.T * np.exp(1j * omega * reference_ns)[:, None]
