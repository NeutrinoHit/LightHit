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

===============================  ======================================  ============
symbol                           name in the code                        unit
===============================  ======================================  ============
:math:`b`                        wavelength band of the bundle, ``band``  1
:math:`p`                        source point of the basis, ``point``    1
:math:`d`                        OM, ``receiver``                        1
:math:`\mathbf r_{pd}`           OM centre minus source point, in the    m
                                 frame of the source axis
:math:`A^{(f)}_{p,\ell m}`       channels of field :math:`f`             photons
:math:`\sigma_{f,b}`             ``first_scale``, ``second_scale``:      1
                                 weight of field :math:`f` in band
                                 :math:`b`
:math:`o_{b,d}`                  ``out_scale``: detector scale of band   m\ :sup:`2`
                                 :math:`b` at OM :math:`d`
:math:`c^{(q)}_{b,j\ell P}`      ``coefficients[b, j, l, P, q, w]``:     m\ :sup:`-2`
                                 spline of :math:`t\,e^{-i\omega r/v}/s`
                                 on interval :math:`j`, pair :math:`P`,
                                 power :math:`\tau^{3-q}`
:math:`t_{ref}`                  ``reference_ns``                        ns
:math:`\varepsilon`              ``absolute_tolerance_pe``               pe
===============================  ======================================  ============

Method
------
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
and :math:`\hat a` the OM axis in the frame of :math:`\hat r`. Per OM and point:

1. **Geometry** (:func:`lighthit._directional_numba.pair_geometry`): :math:`r`,
   :math:`\theta`, :math:`\varphi` of :math:`\mathbf r_{pd}`; pairs outside the
   radial window, or below the tolerance (step 2), are skipped.
2. **Screen** (:func:`active_bands_into`): with :math:`\varepsilon > 0` a band is
   skipped when its bound :math:`B_{b,p}\,E_{b,j}\,|o_{b,d}|\,s_b(r)` is at most
   :math:`\varepsilon / (P_{pts} N_b)`; :math:`B` is :func:`source_norm_bound`,
   :math:`E` is :func:`radial_norm_bound`.
3. **OM axis and rotation** (:func:`lighthit._directional_numba.axis_in_pair_frame`,
   :func:`lighthit._directional_numba.real_harmonics_full_into`,
   :func:`lighthit._directional_numba.wigner_d_into`,
   :func:`lighthit._directional_numba.real_rotation_rows_into`):
   :math:`Y_{\lambda\mu}(\hat a)`, :math:`d^\ell_{m\nu}(\theta)` and the rows
   :math:`E^\ell_{\nu m}`, once for all bands.
4. **Scale and phase** (:func:`band_scale_into`): :math:`o_{b,d}\, s_b(r)\, e^{i\omega r/v_b}`.
5. **Radial sum** (:func:`radial_pair_sum_into`): for each :math:`\nu`,
   :math:`\sum_\lambda \alpha_\lambda\, Y_{\lambda\nu}(\hat a)\, t/s` at :math:`r`.
6. **Contraction**: :math:`\sum_\nu S'_{\ell\nu}` times step 5, summed over
   :math:`\ell`, then multiplied by step 4 and summed over the bands and the
   points.

The source time origin :math:`e^{i\omega t_{ref}}` is applied last.

The screen of step 2 is a bound of the numerical sum of this module: a real
harmonic is bounded by :math:`|Y_{\lambda\mu}| \le \sqrt{(2\lambda+1)/(4\pi)}`,
the rotation is orthogonal, and the cubic is bounded on its interval by the
sum of the absolute values of its powers. It bounds what is left out, against
the same table and source; it says nothing of the error of the table against
the radiative transfer. ``tests/test_pair_bounds.py`` checks the bound and
that the omitted light stays below :math:`\varepsilon`.

The readout window of an OM starts at :func:`earliest_element_arrival`.

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .axial_fast import harmonic_layout
from .constants import C_VACUUM_M_PER_NS

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("basis_response requires the optional 'accelerate' extra") from exc

from ._directional_numba import (axis_in_pair_frame, pair_geometry, radial_interval,
                                 real_harmonics_full_into, real_rotation_rows_into,
                                 wigner_d_into, wigner_start_norms)

if TYPE_CHECKING:
    from .axial_source import AxialSource, AxisFrame

__all__ = ["PairGeometry", "RadialWindow", "active_bands_into", "band_scale_into",
           "earliest_element_arrival", "pair_geometry_in_source_frame", "radial_norm_bound",
           "radial_pair_sum_into", "radial_window", "response_per_band", "response_two_fields",
           "source_norm_bound"]

#: Relative margin on the bound of :func:`radial_norm_bound`. It covers the
#: round-off of the floating-point evaluation of the norm, the harmonic
#: recurrence and the cubic (each about :math:`10^{-16}` relative per
#: operation, a few hundred operations), with a wide margin.
BOUND_ROUNDOFF = 1e-10

#: Slack, m, when a requested radial window is compared with the radial
#: range of the table: the range is read back as :math:`e^{\ln r}`, whose
#: round-off at 300 m is about :math:`6\times 10^{-14}` m.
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
        :math:`n_g`; the routes pass the largest over the spectrum, so that
        the bound holds for every wavelength.

    Returns
    -------
    (D,) array
        :math:`t_d`, ns.

    Example
    -------
    A chord from the origin along :math:`\hat z` of 2 m and an OM 3 m beside
    its middle, :math:`n_g = c` in m/ns:

    >>> float(earliest_element_arrival(receivers=np.array([[3.0, 0.0, 1.0]]),
    ...     starts=np.zeros((1, 3)), directions=np.array([[0.0, 0.0, 1.0]]),
    ...     lengths=np.array([2.0]), start_ns=np.array([5.0]),
    ...     group_index=C_VACUUM_M_PER_NS)[0])
    8.0
    """
    result = np.empty(len(receivers), np.float64)
    flight = float(group_index) / C_VACUUM_M_PER_NS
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
            arrival = start_ns[element] + flight * np.sqrt(dx * dx + dy * dy + dz * dz)
            if arrival < earliest:
                earliest = arrival
        result[receiver] = earliest
    return result


# ---------------------------------------------------------------------------
# The screen (step 2)
# ---------------------------------------------------------------------------

def source_norm_bound(source: AxialSource) -> np.ndarray:
    r"""Bound :math:`B_p` of the source channels of every point, summed over degrees, largest over frequencies.

    .. math::
        B_p = \sum_\ell \max_\omega \Bigl(\sum_{m} |A_{p,\ell m}(\omega)|^2\Bigr)^{1/2}.

    The rotation :math:`E^\ell` is orthogonal, so the rotated channels
    :math:`S'_{p,\ell\nu}` of degree :math:`\ell` have the same norm.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The channels :math:`A_{p,\ell m}(\omega)`.

    Returns
    -------
    (P,) array
        :math:`B_p`, photons.

    Example
    -------
    >>> from lighthit.axial_source import AxialSource, AxisFrame
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> channels = np.array([[[1.0], [3.0], [0.0], [4.0]]], complex)
    >>> source = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
    ...     channels=channels, kept=np.arange(4), channel_degree=np.array([0, 1, 1, 1]),
    ...     degree=1, azimuthal_degree=1, reference_ns=0.0, summary={})
    >>> source_norm_bound(source).tolist()
    [6.0]
    """
    result = np.zeros(len(source.z_m))
    for ell in range(source.degree + 1):
        channels = np.asarray(source.channels[:, source.channel_degree == ell], np.complex128)
        result += np.sqrt(np.sum(np.abs(channels) ** 2, axis=1)).max(axis=1)
    return result


def radial_norm_bound(bundle: dict, coefficients: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    r"""Bound :math:`E_{b,j}` of the radial and angular part of the kernel on every interval, largest over degree and frequency.

    On interval :math:`j` of width :math:`\Delta_j` the cubic
    :math:`\sum_q c^{(q)} \tau^{3-q}`, :math:`0 \le \tau \le \Delta_j`, is at
    most :math:`\sum_q |c^{(q)}|\, \Delta_j^{3-q}`; a real harmonic is at most
    :math:`\sqrt{(2\lambda+1)/(4\pi)}`, and a pair :math:`(\lambda, |\mu|)`
    with :math:`\mu \ne 0` enters with :math:`\pm\mu`:

    .. math::
        E_{b,j} = (1 + 10^{-10}) \max_{\ell, \omega} \sum_P |\alpha_\lambda|
            \sqrt{\frac{2\lambda+1}{4\pi}}\, (2 - \delta_{\mu 0})
            \sum_{q=0}^{3} |c^{(q)}_{b,j\ell P}(\omega)|\, \Delta_j^{3-q}.

    The factor :math:`1 + 10^{-10}` is :data:`BOUND_ROUNDOFF`. A read-only
    (memory-mapped) coefficient array keeps its bound in
    ``bundle["_norm_cache"]`` when the bundle has that dictionary.

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.shower_basis.Ge2KernelStore` bundle: ``log_r``,
        ``pair_lambda``, ``pair_mu`` and optionally ``_norm_cache``.
    coefficients : (B, J, L + 1, P, 4, W) complex array
        :math:`c^{(q)}`, possibly a frequency subset of the bundle's.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.

    Returns
    -------
    (B, J) array
        :math:`E_{b,j}`, m\ :sup:`-2`.

    Example
    -------
    A constant cubic 1 on one interval, one pair :math:`(0, 0)`, :math:`\alpha_0 = 1`:

    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(log_r=np.log([1.0, 2.0]), pair_lambda=np.array([0]), pair_mu=np.array([0]))
    >>> bool(np.isclose(radial_norm_bound(bundle, coefficients, np.ones(1))[0, 0],
    ...                 1 / np.sqrt(4 * np.pi)))
    True
    """
    cache = bundle.get("_norm_cache") if not coefficients.flags.writeable else None
    key = None
    if cache is not None:
        key = (coefficients.__array_interface__["data"][0], coefficients.shape, coefficients.strides,
               np.asarray(alpha).tobytes(), bundle["log_r"].tobytes(),
               bundle["pair_lambda"].tobytes(), bundle["pair_mu"].tobytes())
        if key in cache:
            return cache[key]
    widths = np.diff(bundle["log_r"])
    detector_degree = np.asarray(bundle["pair_lambda"])
    pair_factor = (np.abs(alpha[detector_degree])
                   * np.sqrt((2 * detector_degree + 1) / (4 * np.pi))
                   * np.where(np.asarray(bundle["pair_mu"]) == 0, 1., 2.))
    out = np.empty(coefficients.shape[:2])
    for band in range(len(coefficients)):
        # sum_q |c^(q)| Delta^(3-q), one power at a time to bound the temporary memory
        bound = np.zeros(coefficients[band, :, :, :, 0, :].shape)
        for power in range(4):
            bound += (np.abs(np.asarray(coefficients[band, :, :, :, power, :], np.complex128))
                      * widths[:, None, None, None] ** (3 - power))
        out[band] = np.sum(bound * pair_factor[None, None, :, None], axis=2).max(axis=(1, 2))
    out = np.ascontiguousarray(out * (1.0 + BOUND_ROUNDOFF))
    if cache is not None:
        cache[key] = out
    return out


@njit(cache=True, inline="always")
def active_bands_into(radius_m: float, point: int, receiver: int, log_r: np.ndarray,
                      amplitude: np.ndarray, envelope: np.ndarray, absorption_per_m: np.ndarray,
                      out_scale: np.ndarray, tolerance_per_point: float,
                      active_bands: np.ndarray) -> bool:
    r"""Mark the bands whose bound at this pair exceeds the tolerance (step 2); True if any does.

    .. math::
        B_{b,p}\, E_{b,j}\, |o_{b,d}|\, \frac{e^{-\mu_{a,b} r}}{4\pi r^2}
        > \frac{\varepsilon}{P_{pts}\, N_b},

    with :math:`j` the interval of :math:`r`. A zero tolerance marks every band.

    Parameters
    ----------
    radius_m : float
        :math:`r`, m.
    point, receiver : int
        :math:`p` and :math:`d`.
    log_r : (R,) array
        :math:`\ln r_j` of the grid.
    amplitude : (B, P) array
        :math:`B_{b,p}` (:func:`source_norm_bound` times the field weights).
    envelope : (B, J) array
        :math:`E_{b,j}` (:func:`radial_norm_bound`).
    absorption_per_m : (B,) array
        :math:`\mu_{a,b}`, 1/m.
    out_scale : (B, D) array
        :math:`o_{b,d}`.
    tolerance_per_point : float
        :math:`\varepsilon / P_{pts}`, pe.
    active_bands : (B,) bool array
        Overwritten.

    Returns
    -------
    bool

    Example
    -------
    >>> active = np.empty(1, np.bool_)
    >>> active_bands_into(radius_m=2.0, point=0, receiver=0, log_r=np.log([1.0, 4.0]),
    ...     amplitude=np.ones((1, 1)), envelope=np.ones((1, 1)), absorption_per_m=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), tolerance_per_point=0.1, active_bands=active)
    False
    """
    if tolerance_per_point == 0.0:
        active_bands[:] = True
        return True
    j = min(max(np.searchsorted(log_r, np.log(radius_m), side="right") - 1, 0), len(log_r) - 2)
    any_active = False
    for band in range(len(absorption_per_m)):
        bound = (amplitude[band, point] * envelope[band, j]
                 * abs(out_scale[band, receiver]) * np.exp(-absorption_per_m[band] * radius_m)
                 / (4 * np.pi * radius_m * radius_m))
        active_bands[band] = bound > tolerance_per_point / len(absorption_per_m)
        any_active |= active_bands[band]
    return any_active


# ---------------------------------------------------------------------------
# The sum of one pair (steps 4-5)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def band_scale_into(scale_phase: np.ndarray, out_scale: float, radius_m: float,
                    absorption_per_m: float, speed_m_per_ns: float, omega_per_ns: np.ndarray,
                    flight: bool) -> None:
    r"""Fill ``scale_phase[w]`` with :math:`o_{b,d}\, s_b(r)\, e^{i\omega_w r/v_b}` (step 4).

    .. math::
        o\, s(r)\, e^{i\omega r/v} = \frac{o\, e^{-\mu_a r}}{4\pi r^2}\,
        \bigl(\cos(\omega r/v) + i \sin(\omega r/v)\bigr),

    without the phase unless ``flight``. The product is formed in this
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
    flight : bool
        Whether the table has the flight phase removed.

    Returns
    -------
    None

    Example
    -------
    >>> out = np.empty(1, complex)
    >>> band_scale_into(scale_phase=out, out_scale=2.0, radius_m=1.0, absorption_per_m=0.0,
    ...                 speed_m_per_ns=1.0, omega_per_ns=np.array([np.pi]), flight=True)
    >>> bool(np.isclose(out[0], -2 / (4 * np.pi)))
    True
    """
    scale = out_scale * np.exp(-absorption_per_m * radius_m) / (4 * np.pi * radius_m * radius_m)
    for w in range(len(omega_per_ns)):
        if flight:
            angle = omega_per_ns[w] * radius_m / speed_m_per_ns
            scale_phase[w] = scale * (np.cos(angle) + 1j * np.sin(angle))
        else:
            scale_phase[w] = scale


@njit(cache=True, nogil=True, inline="always")
def radial_pair_sum_into(channel_sum: np.ndarray, coefficients: np.ndarray, band: int,
                         interval: int, ell: int, tau: float, top_nu: int,
                         pair_lambda: np.ndarray, pair_mu: np.ndarray, alpha: np.ndarray,
                         detector: np.ndarray, max_out: int) -> None:
    r"""Fill ``channel_sum[nu + max_out, w]`` with the kernel of degree :math:`\ell` seen by the OM (step 5).

    .. math::
        K_{\ell\nu}(r, \omega) = \sum_{\lambda \ge |\nu|} \alpha_\lambda\,
            Y_{\lambda\nu}(\hat a)\, \bigl(((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}\bigr)_{\ell\lambda|\nu|},
        \qquad |\nu| \le \min(\ell, L_A),

    the spline of :math:`t_{\ell\lambda|\nu|}(r, \omega)\,e^{-i\omega r/v}/s(r)`
    on interval :math:`j`, :math:`\tau = \ln r - \ln r_j`. The pairs
    :math:`(\lambda, |\mu|)` with :math:`|\mu| > \min(\ell, L_A)` do not couple.

    Parameters
    ----------
    channel_sum : (2 L_A + 1, W) complex array
        Overwritten.
    coefficients : (B, J, L + 1, P, 4, W) complex array
        :math:`c^{(q)}`.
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
    detector : ((L_A + 1)^2,) array
        :math:`Y_{\lambda\mu}(\hat a)` at :math:`\lambda^2 + \lambda + \mu`.
    max_out : int
        :math:`L_A`.

    Returns
    -------
    None

    Example
    -------
    One pair :math:`(0, 0)`, a constant spline 2, :math:`\alpha_0 = 1` and
    :math:`Y_{00} = 1/\sqrt{4\pi}`:

    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 2.0
    >>> out = np.empty((1, 1), complex)
    >>> radial_pair_sum_into(channel_sum=out, coefficients=coefficients, band=0, interval=0,
    ...     ell=0, tau=0.5, top_nu=0, pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...     alpha=np.ones(1), detector=np.array([1 / np.sqrt(4 * np.pi)]), max_out=0)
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
        detector_centre = degree_out * degree_out + degree_out
        positive = alpha[degree_out] * detector[detector_centre + mu_pair]
        negative = (alpha[degree_out] * detector[detector_centre - mu_pair]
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
                channel_sum[max_out - mu_pair, w] += negative * radial
            if positive != 0.0:
                channel_sum[max_out + mu_pair, w] += positive * radial


# ---------------------------------------------------------------------------
# The fused kernels (steps 1-6)
# ---------------------------------------------------------------------------

# Hot loop: 160 points, 400 OMs, 65 frequencies, kernel degree 16, one band,
# 14 threads: response_two_fields 0.06 s, response_per_band 0.07 s
# (PYTHONPATH=src python scripts/shower_basis/time_axial_slices.py, "response").
@njit(cache=True, nogil=True, parallel=True)
def _two_field_kernel(points, receivers, looks, first_channels, second_channels, first_scale,
                      second_scale, out_scale, starts, degree, max_m, max_out, alpha,
                      pair_lambda, pair_mu, log_r, coefficients, absorption_per_m,
                      speed_m_per_ns, omega_per_ns, flight, start_norm, jmax, radial_low_m,
                      radial_high_m, amplitude, envelope, tolerance_per_point):
    r"""Steps 1-6 for the source :math:`\sigma_{1,b} A^{(1)} - \sigma_{2,b} A^{(2)}`.

    The channels are rotated once per pair and degree for both fields; the
    band weights :math:`\sigma_{f,b}` are applied after the rotation,
    :math:`\sigma_{1,b} S'^{(1)} - \sigma_{2,b} S'^{(2)}`.

    Parameters
    ----------
    points, receivers : (P, 3), (D, 3) arrays
        Source points and OM centres in the source frame, m.
    looks : (D, 3) array
        OM axes in the source frame.
    first_channels, second_channels : (P, C, W) complex arrays
        :math:`A^{(1)}`, :math:`A^{(2)}`.
    first_scale, second_scale : (B,) arrays
        :math:`\sigma_{1,b}`, :math:`\sigma_{2,b}`; the second field is
        skipped when all :math:`\sigma_{2,b}` are zero.
    out_scale : (B, D) array
        :math:`o_{b,d}`.
    starts : (L + 2,) int array
        First channel of every degree.
    degree, max_m, max_out : int
        :math:`L` of the kernel, :math:`M`, :math:`L_A`.
    alpha, pair_lambda, pair_mu, log_r, coefficients
        As in :func:`radial_pair_sum_into`.
    absorption_per_m, speed_m_per_ns : (B,) arrays
        :math:`\mu_{a,b}`, 1/m; :math:`v_b`, m/ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight : bool
        The table has the flight phase removed.
    start_norm, jmax
        :func:`lighthit._directional_numba.wigner_start_norms` of ``jmax``.
    radial_low_m, radial_high_m : float
        Radial window, m.
    amplitude, envelope, tolerance_per_point
        The screen, :func:`active_bands_into`.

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
    width = 2 * max_out + 1
    result = np.zeros((receiver_count, frequencies), np.complex128)
    for receiver in prange(receiver_count):
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        first_rotated = np.empty((width, frequencies), np.complex128)
        second_rotated = np.empty((width, frequencies), np.complex128)
        channel_sum = np.empty((width, frequencies), np.complex128)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty((band_count, frequencies), np.complex128)
        response = np.empty((band_count, frequencies), np.complex128)
        active_bands = np.empty(band_count, np.bool_)
        for point in range(points.shape[0]):
            # 1. geometry of the pair and the radial window
            dx = receivers[receiver, 0] - points[point, 0]
            dy = receivers[receiver, 1] - points[point, 1]
            dz = receivers[receiver, 2] - points[point, 2]
            radius, cosine, sine, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
            if radius < radial_low_m or radius > radial_high_m:
                continue
            # 2. the screen
            if not active_bands_into(radius_m=radius, point=point, receiver=receiver, log_r=log_r,
                                     amplitude=amplitude, envelope=envelope,
                                     absorption_per_m=absorption_per_m, out_scale=out_scale,
                                     tolerance_per_point=tolerance_per_point,
                                     active_bands=active_bands):
                continue
            phi = np.arctan2(dy, dx)
            for n in range(max_m + 1):
                cosines[n] = np.cos(n * phi)
                sines[n] = np.sin(n * phi)
            # 3. Y_(lambda mu) of the OM axis in the frame of r-hat, d^l_(m nu)(theta)
            axis_x, axis_y, axis_z = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                            lz=looks[receiver, 2], cosine=cosine, sine=sine,
                                            cp=cos_phi, sp=sin_phi)
            real_harmonics_full_into(x=axis_x, y=axis_y, z=axis_z, degree=max_out, out=detector)
            wigner_d_into(degree=degree, max_out=max_out, max_in=max_m, cosine=cosine,
                          start_norm=start_norm, jmax=jmax, out=wigner)
            # 4. spline interval, o s(r) e^(i omega r / v) of every band
            interval, tau = radial_interval(log_r=log_r, radius=radius)
            for band in range(band_count):
                if not active_bands[band]:
                    continue
                band_scale_into(scale_phase=scale_phase[band], out_scale=out_scale[band, receiver],
                                radius_m=radius, absorption_per_m=absorption_per_m[band],
                                speed_m_per_ns=speed_m_per_ns[band], omega_per_ns=omega_per_ns,
                                flight=flight)
                for w in range(frequencies):
                    response[band, w] = 0.0
            for ell in range(degree + 1):
                # 3. rows E^l, and S'_(l nu) = sum_m E^l_(nu m) A_(l m) of both fields
                real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell, max_out=max_out,
                                        max_m=max_m, cosines=cosines, sines=sines)
                top_m = min(ell, max_m)
                top_nu = min(ell, max_out)
                centre = starts[ell] + top_m
                for a in range(width):
                    for w in range(frequencies):
                        first_rotated[a, w] = 0.0
                        if has_second_field:
                            second_rotated[a, w] = 0.0
                for a in range(max_out - top_nu, max_out + top_nu + 1):
                    for b in range(max_m - top_m, max_m + top_m + 1):
                        factor = rotation_rows[a, b]
                        if factor == 0.0:
                            continue
                        column = centre + (b - max_m)
                        for w in range(frequencies):
                            first_rotated[a, w] += factor * first_channels[point, column, w]
                            if has_second_field:
                                second_rotated[a, w] += factor * second_channels[point, column, w]
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    # 5. the kernel of degree l seen by the OM
                    radial_pair_sum_into(channel_sum=channel_sum, coefficients=coefficients,
                                         band=band, interval=interval, ell=ell, tau=tau,
                                         top_nu=top_nu, pair_lambda=pair_lambda,
                                         pair_mu=pair_mu, alpha=alpha, detector=detector,
                                         max_out=max_out)
                    # 6. sum over nu of (s1 S'1 - s2 S'2) K
                    first_weight = first_scale[band]
                    second_weight = second_scale[band]
                    for a in range(max_out - top_nu, max_out + top_nu + 1):
                        for w in range(frequencies):
                            value = first_weight * first_rotated[a, w]
                            if has_second_field:
                                value -= second_weight * second_rotated[a, w]
                            if value == 0.0:
                                continue
                            response[band, w] += value * channel_sum[a, w]
            # 6. the scale and phase of a band is common to all degrees: once after their sum
            for band in range(band_count):
                if active_bands[band]:
                    for w in range(frequencies):
                        result[receiver, w] += response[band, w] * scale_phase[band, w]
    return result


@njit(cache=True, nogil=True, parallel=True)
def _band_kernel(points, receivers, looks, channels, out_scale, starts, degree, max_m, max_out,
                 alpha, pair_lambda, pair_mu, log_r, coefficients, absorption_per_m,
                 speed_m_per_ns, omega_per_ns, flight, start_norm, jmax, radial_low_m,
                 radial_high_m, amplitude, envelope, tolerance_per_point):
    r"""Steps 1-6 for a separate source :math:`S_b` of every band on shared points.

    Parameters
    ----------
    channels : (B, P, C, W) complex array
        :math:`S_{b,p,\ell m}(\omega)`, aligned to a common time origin.
    points, receivers, looks, out_scale, starts, degree, max_m, max_out, alpha, pair_lambda, pair_mu, log_r, coefficients, absorption_per_m, speed_m_per_ns, omega_per_ns, flight, start_norm, jmax, radial_low_m, radial_high_m, amplitude, envelope, tolerance_per_point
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
    width = 2 * max_out + 1
    result = np.zeros((receiver_count, frequencies), np.complex128)
    for receiver in prange(receiver_count):
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        rotated = np.empty((band_count, width, frequencies), np.complex128)
        channel_sum = np.empty((width, frequencies), np.complex128)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty((band_count, frequencies), np.complex128)
        response = np.empty((band_count, frequencies), np.complex128)
        active_bands = np.empty(band_count, np.bool_)
        for point in range(points.shape[0]):
            # 1. geometry of the pair and the radial window
            dx = receivers[receiver, 0] - points[point, 0]
            dy = receivers[receiver, 1] - points[point, 1]
            dz = receivers[receiver, 2] - points[point, 2]
            radius, cosine, sine, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
            if radius < radial_low_m or radius > radial_high_m:
                continue
            # 2. the screen
            if not active_bands_into(radius_m=radius, point=point, receiver=receiver, log_r=log_r,
                                     amplitude=amplitude, envelope=envelope,
                                     absorption_per_m=absorption_per_m, out_scale=out_scale,
                                     tolerance_per_point=tolerance_per_point,
                                     active_bands=active_bands):
                continue
            phi = np.arctan2(dy, dx)
            for n in range(max_m + 1):
                cosines[n] = np.cos(n * phi)
                sines[n] = np.sin(n * phi)
            # 3. Y_(lambda mu) of the OM axis in the frame of r-hat, d^l_(m nu)(theta)
            axis_x, axis_y, axis_z = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                            lz=looks[receiver, 2], cosine=cosine, sine=sine,
                                            cp=cos_phi, sp=sin_phi)
            real_harmonics_full_into(x=axis_x, y=axis_y, z=axis_z, degree=max_out, out=detector)
            wigner_d_into(degree=degree, max_out=max_out, max_in=max_m, cosine=cosine,
                          start_norm=start_norm, jmax=jmax, out=wigner)
            # 4. spline interval, o s(r) e^(i omega r / v) of every band
            interval, tau = radial_interval(log_r=log_r, radius=radius)
            for band in range(band_count):
                if not active_bands[band]:
                    continue
                band_scale_into(scale_phase=scale_phase[band], out_scale=out_scale[band, receiver],
                                radius_m=radius, absorption_per_m=absorption_per_m[band],
                                speed_m_per_ns=speed_m_per_ns[band], omega_per_ns=omega_per_ns,
                                flight=flight)
                for w in range(frequencies):
                    response[band, w] = 0.0
            for ell in range(degree + 1):
                # 3. rows E^l, and S'_(b, l nu) = sum_m E^l_(nu m) S_(b, l m) of every band
                real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell, max_out=max_out,
                                        max_m=max_m, cosines=cosines, sines=sines)
                top_m = min(ell, max_m)
                top_nu = min(ell, max_out)
                centre = starts[ell] + top_m
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    for a in range(width):
                        for w in range(frequencies):
                            rotated[band, a, w] = 0.0
                for a in range(max_out - top_nu, max_out + top_nu + 1):
                    for b in range(max_m - top_m, max_m + top_m + 1):
                        factor = rotation_rows[a, b]
                        if factor == 0.0:
                            continue
                        column = centre + (b - max_m)
                        for band in range(band_count):
                            if not active_bands[band]:
                                continue
                            for w in range(frequencies):
                                rotated[band, a, w] += factor * channels[band, point, column, w]
                for band in range(band_count):
                    if not active_bands[band]:
                        continue
                    # 5. the kernel of degree l seen by the OM
                    radial_pair_sum_into(channel_sum=channel_sum, coefficients=coefficients,
                                         band=band, interval=interval, ell=ell, tau=tau,
                                         top_nu=top_nu, pair_lambda=pair_lambda,
                                         pair_mu=pair_mu, alpha=alpha, detector=detector,
                                         max_out=max_out)
                    # 6. sum over nu of S'_b K
                    for a in range(max_out - top_nu, max_out + top_nu + 1):
                        for w in range(frequencies):
                            value = rotated[band, a, w]
                            if value == 0.0:
                                continue
                            response[band, w] += value * channel_sum[a, w]
            # 6. the scale and phase of a band is common to all degrees: once after their sum
            for band in range(band_count):
                if active_bands[band]:
                    for w in range(frequencies):
                        result[receiver, w] += response[band, w] * scale_phase[band, w]
    return result


# ---------------------------------------------------------------------------
# Inputs of the kernels
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PairGeometry:
    r"""Source points, OM centres and OM axes in the frame of the source axis.

    Attributes
    ----------
    points_m : (P, 3) array
        :math:`\hat{\mathbf R}(\mathbf x_p - \bar{\mathbf x})`, m.
    receivers_m : (D, 3) array
        :math:`\hat{\mathbf R}(\mathbf x_d - \bar{\mathbf x})`, m.
    looks : (D, 3) array
        :math:`\hat{\mathbf R}\hat n_d`.
    """
    points_m: np.ndarray
    receivers_m: np.ndarray
    looks: np.ndarray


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
                        looks=np.ascontiguousarray(frame.rotate(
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
    the caller accounts for their light (the near field and the radial tail
    of :mod:`lighthit.shower_basis`).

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
    ...                         looks=np.array([[0.0, 0.0, 1.0]]))
    >>> radial_window(np.log([2.0, 10.0]), geometry, (3.0, 8.0))
    RadialWindow(low_m=3.0, high_m=8.0)
    """
    low = float(np.exp(log_r[0]))
    high = float(np.exp(log_r[-1]))
    if window_m is None:
        for receiver in geometry.receivers_m:
            radius = np.linalg.norm(geometry.points_m - receiver, axis=1)
            if np.any(radius < low) or np.any(radius > high):
                raise ValueError("Source/receiver distances outside the cache")
        return RadialWindow(low_m=low, high_m=high)
    window_low, window_high = map(float, window_m)
    if (not np.isfinite(window_low) or not np.isfinite(window_high)
            or window_low < low - WINDOW_SLACK_M or window_high > high + WINDOW_SLACK_M
            or window_low >= window_high):
        raise ValueError("radial window must lie inside the kernel cache")
    return RadialWindow(low_m=window_low, high_m=window_high)


def _check_tolerance(absolute_tolerance_pe: float) -> None:
    """Refuse a negative or infinite screen tolerance."""
    if not np.isfinite(absolute_tolerance_pe) or absolute_tolerance_pe < 0:
        raise ValueError("absolute_tolerance_pe must be finite and nonnegative")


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

    with :math:`K` the kernel of the module docstring (steps 1-6). The two
    fields share their points; the light of an element in band :math:`b` is
    :math:`\sigma_{1,b} c_0 - \sigma_{2,b} c_2`
    (:meth:`lighthit.g4_source.SpectralLightElements.field`).

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.shower_basis.Ge2KernelStore` bundle: ``coefficients``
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
    if first_source.channels.shape[2] != len(omega):
        raise ValueError("source and kernel frequency grids differ")
    if bundle["degree"] > first_source.degree:
        raise ValueError("source degree is insufficient")
    _check_tolerance(absolute_tolerance_pe)
    points = np.asarray(first_source.points_m(), float)
    if not np.array_equal(points, np.asarray(second_source.points_m(), float)):
        raise ValueError("the two fields must share their points")

    # 1. the pairs in the source frame, the radial window
    geometry = pair_geometry_in_source_frame(first_source.frame, points_m=points,
                                             receivers_m=receivers_m,
                                             look_directions=look_directions)
    window = radial_window(bundle["log_r"], geometry, radial_window_m)

    # 3. the rotation tables up to max(M, L_A)
    max_m = min(int(first_source.azimuthal_degree), int(bundle["degree"]))
    starts = harmonic_layout(first_source.degree, first_source.azimuthal_degree).degree_start
    acceptance_degree = int(bundle["acceptance_degree"])
    alpha = np.ascontiguousarray(np.asarray(alpha, float)[:acceptance_degree + 1])
    jmax = max(max_m, acceptance_degree)

    # 2. the bounds of the screen
    amplitude = np.zeros((len(first_scale), 0))
    envelope = np.zeros((len(first_scale), 0))
    if absolute_tolerance_pe:
        amplitude = np.abs(first_scale)[:, None] * source_norm_bound(first_source)
        if np.any(np.asarray(second_scale) != 0.0):
            amplitude += np.abs(second_scale)[:, None] * source_norm_bound(second_source)
        amplitude = np.ascontiguousarray(amplitude)
        envelope = radial_norm_bound(bundle, coefficients, alpha)

    # 4-6. the fused sum, then the time origin of the source
    result = _two_field_kernel(
        points=geometry.points_m, receivers=geometry.receivers_m, looks=geometry.looks,
        first_channels=np.ascontiguousarray(first_source.channels),
        second_channels=np.ascontiguousarray(second_source.channels),
        first_scale=np.asarray(first_scale, float), second_scale=np.asarray(second_scale, float),
        out_scale=np.ascontiguousarray(out_scale, dtype=float), starts=starts,
        degree=int(bundle["degree"]), max_m=int(max_m), max_out=acceptance_degree, alpha=alpha,
        pair_lambda=bundle["pair_lambda"], pair_mu=bundle["pair_mu"], log_r=bundle["log_r"],
        coefficients=coefficients, absorption_per_m=bundle["absorption"],
        speed_m_per_ns=bundle["speed"], omega_per_ns=omega, flight=bundle["phase"] == "flight",
        start_norm=wigner_start_norms(jmax), jmax=int(jmax), radial_low_m=window.low_m,
        radial_high_m=window.high_m, amplitude=amplitude, envelope=envelope,
        tolerance_per_point=float(absolute_tolerance_pe) / max(len(points), 1))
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
    if not sources or len(sources) != len(bundle["absorption"]):
        raise ValueError("one spectral source is needed for each bundled wavelength")
    first = sources[0]
    omega = np.asarray(bundle["omega"])
    points = np.asarray(first.points_m(), float)
    for item in sources:
        if (not np.array_equal(item.points_m(), points)
                or item.channels.shape != first.channels.shape
                or item.azimuthal_degree != first.azimuthal_degree
                or not np.array_equal(item.frame.axis, first.frame.axis)):
            raise ValueError("fused spectral sources must share points and angular layout")
    _check_tolerance(absolute_tolerance_pe)

    # the channels of every band on the common time origin
    reference = min(float(item.reference_ns) for item in sources)
    channels = np.empty((len(sources),) + first.channels.shape, channel_dtype)
    for index, item in enumerate(sources):
        phase = np.exp(1j * omega * (item.reference_ns - reference))
        channels[index] = item.channels * phase[None, None, :]

    # 1. the pairs in the source frame, the radial window
    geometry = pair_geometry_in_source_frame(first.frame, points_m=points,
                                             receivers_m=receivers_m,
                                             look_directions=look_directions)
    window = radial_window(bundle["log_r"], geometry, radial_window_m)

    # 3. the rotation tables up to max(M, L_A)
    starts = harmonic_layout(first.degree, first.azimuthal_degree).degree_start
    acceptance_degree = int(bundle["acceptance_degree"])
    alpha = np.ascontiguousarray(np.asarray(alpha, float)[:acceptance_degree + 1])
    max_m = min(int(first.azimuthal_degree), int(bundle["degree"]))
    jmax = max(max_m, acceptance_degree)

    # 2. the bounds of the screen, of the rounded channels that the kernel reads
    amplitude = np.zeros((len(sources), 0))
    envelope = np.zeros((len(sources), 0))
    if absolute_tolerance_pe:
        amplitude = np.ascontiguousarray(np.stack([
            source_norm_bound(replace(source, channels=channels[index]))
            for index, source in enumerate(sources)]))
        envelope = radial_norm_bound(bundle, bundle["coefficients"], alpha)

    # 4-6. the fused sum, then the common time origin
    result = _band_kernel(
        points=geometry.points_m, receivers=geometry.receivers_m, looks=geometry.looks,
        channels=np.ascontiguousarray(channels), out_scale=np.ascontiguousarray(out_scale, float),
        starts=starts, degree=int(bundle["degree"]), max_m=int(max_m),
        max_out=acceptance_degree, alpha=alpha, pair_lambda=bundle["pair_lambda"],
        pair_mu=bundle["pair_mu"], log_r=bundle["log_r"], coefficients=bundle["coefficients"],
        absorption_per_m=bundle["absorption"], speed_m_per_ns=bundle["speed"],
        omega_per_ns=omega, flight=bundle["phase"] == "flight",
        start_norm=wigner_start_norms(jmax), jmax=int(jmax), radial_low_m=window.low_m,
        radial_high_m=window.high_m, amplitude=amplitude, envelope=envelope,
        tolerance_per_point=float(absolute_tolerance_pe) / max(len(points), 1))
    return result.T * np.exp(1j * omega * reference)[:, None]
