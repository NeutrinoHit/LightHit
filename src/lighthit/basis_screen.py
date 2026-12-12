r"""The screen of the order :math:`\ge 2` response: a bound of the light of a (point, OM, band) that decides whether it is computed.

Why
---
:mod:`lighthit.basis_response` sums the kernel over every source point,
OM and wavelength band. Most of these terms are tiny: a far OM, a point of
little light, a band of little weight. With a tolerance
:math:`\varepsilon > 0` (``ShowerBasis.apply_tolerance_pe``) a term is
skipped when a bound of its absolute value is below its share of
:math:`\varepsilon`, so that the light left out is at most
:math:`\varepsilon` in total. The bound is one of the numerical sum of
:mod:`lighthit.basis_response`, against the same table and source; it says
nothing of the error of the table against the radiative transfer.

Notation
--------
As in :mod:`lighthit.basis_response`, and

===============================  ======================================  ============
symbol                           name in the code                        unit
===============================  ======================================  ============
:math:`B_{b,p}`                  ``amplitude``: bound of the channels of  photons
                                 point :math:`p` in band :math:`b`
:math:`E_{b,j}`                  ``envelope``: bound of the kernel on    1
                                 interval :math:`j`
:math:`\Delta_j`                 width of interval :math:`j` in          1
                                 :math:`\ln r`
:math:`P_{pts},\ N_b`            numbers of points and bands             1
===============================  ======================================  ============

Method
------
The term of band :math:`b`, point :math:`p` and OM :math:`d` in equation
(*) of :mod:`lighthit.basis_response` is a sum over :math:`\ell, \nu` of
rotated channels times the kernel. Each factor is bounded:

1. **Channels** (:func:`source_norm_bound`): the rotation :math:`E^\ell` is
   orthogonal, so :math:`\sum_\nu |S'_{\ell\nu}|^2 = \sum_m |A_{\ell m}|^2`;
   by Cauchy-Schwarz the sum over :math:`\nu` is at most the norm of the
   channels of degree :math:`\ell` times that of the kernel.
2. **Kernel** (:func:`radial_norm_bound`): a real harmonic is bounded by
   :math:`|Y_{\lambda\mu}| \le \sqrt{(2\lambda+1)/(4\pi)}` and the cubic on
   its interval by the sum of the absolute values of its powers.
3. **Screen** (:func:`active_bands_into`): the product with
   :math:`|o_{b,d}|\, s_b(r)` against :math:`\varepsilon/(P_{pts} N_b)`.

``tests/test_basis_screen.py`` checks the bound term by term and that the
light left out stays below :math:`\varepsilon`.

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

try:
    from numba import njit
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("basis_screen requires the optional 'accelerate' extra") from exc

if TYPE_CHECKING:
    from .axial_source import AxialSource

__all__ = ["BOUND_ROUNDOFF", "active_bands_into", "radial_norm_bound", "source_norm_bound"]

#: Relative margin on the bound of :func:`radial_norm_bound`. It covers the
#: round-off of the floating-point evaluation of the norm, the harmonic
#: recurrence and the cubic (each about :math:`10^{-16}` relative per
#: operation, a few hundred operations), with a wide margin.
BOUND_ROUNDOFF = 1e-10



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
        A :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle: ``log_r``,
        ``pair_lambda``, ``pair_mu`` and optionally ``_norm_cache``.
    coefficients : (B, J, L + 1, P, 4, W) complex array
        :math:`c^{(q)}`, possibly a frequency subset of the bundle's.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.

    Returns
    -------
    (B, J) array
        :math:`E_{b,j}`, dimensionless (:math:`c^{(q)}` is a spline of
        :math:`t/s`; :math:`\alpha_\lambda` is in sr).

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
    r"""Mark the bands whose bound at this pair exceeds the tolerance (step 3); True if any does.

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
