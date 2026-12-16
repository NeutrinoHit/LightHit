r"""The screen of the order :math:`\ge 2` response: a bound of the light of a (point, OM, band) that decides whether it is computed.

Why
---
:mod:`lighthit.basis_response` sums the kernel over every source point,
OM and wavelength band. Most of these terms are tiny: a far OM, a point of
little light, a band of little weight. With a tolerance
:math:`\varepsilon > 0` (``ShowerBasis.apply_tolerance_pe``) each of the
:math:`P_{pts} N_b` terms of one OM is skipped only if a bound of its absolute
value is below :math:`\varepsilon/(P_{pts} N_b)`, so that the light left out
at each OM is at most :math:`\varepsilon` photoelectrons (per frequency, and
per time bin after the readout). The bound refers to the numerical sum of
:mod:`lighthit.basis_response` with the same table and source; it says
nothing of the error of the table against the radiative transfer equation.

Notation
--------
As in :mod:`lighthit.basis_response`, and

===============================  ============================================  ============
symbol                           name in the code                              unit
===============================  ============================================  ============
:math:`B_p`                      ``source_norm_bound(source)[p]``: bound       photons
                                 of the channels of point :math:`p`
:math:`B_{b,p}`                  ``amplitude``: :math:`\sum_f                  photons
                                 |\sigma_{f,b}|\, B^{(f)}_p`, the bound
                                 of the channels of point :math:`p` in
                                 band :math:`b` (field weights
                                 :math:`\sigma_{f,b}` of
                                 :mod:`lighthit.basis_response`)
:math:`E_{b,j}`                  ``envelope``: bound of the kernel on          1
                                 interval :math:`j`
:math:`\Delta_j`                 ``widths``: width of interval                 1
                                 :math:`j` in :math:`\ln r`
:math:`(\lambda, |\mu|)`         harmonic pair ``k`` of the kernel,            1
                                 ``pair_lambda[k]``, ``pair_mu[k]``
:math:`o_{b,d}`                  ``out_scale``: detector scale of band         m\ :sup:`2`
                                 :math:`b` at OM :math:`d`
:math:`\mu_{a,b}`                ``absorption_per_m``: absorption              1/m
                                 coefficient of band :math:`b`
:math:`s_b(r)`                   :math:`e^{-\mu_{a,b} r}/(4\pi r^2)`           1/m\ :sup:`2`
:math:`\varepsilon`              ``apply_tolerance_pe``                        pe
:math:`P_{pts},\ N_b`            number of points (rows of                     1
                                 ``amplitude``) and bands
                                 (``len(absorption_per_m)``)
===============================  ============================================  ============

Method
------
The term of band :math:`b`, point :math:`p` and OM :math:`d` in the sum of
:mod:`lighthit.basis_response` is

.. math::
    T_{b,p,d}(\omega) = o_{b,d}\, s_b(r) \sum_\ell \sum_\nu S'_{b,p,\ell\nu}(\omega)\,
        K_{b,\ell\nu}(r, \omega), \qquad
    K_{b,\ell\nu} = \sum_{\lambda} \alpha_\lambda\, Y_{\lambda\nu}(\hat a)\,
        \frac{t_{b,\ell\lambda|\nu|}(r, \omega)}{s_b(r)},

and the screen rests on the chain

.. math::
    |T_{b,p,d}| \le |o_{b,d}|\, s_b(r) \sum_\ell \|S'_{b,p,\ell}\|_2\, \|K_{b,\ell}\|_2
    \le |o_{b,d}|\, s_b(r)\,
        \Bigl(\sum_\ell \max_\omega \|A_{b,p,\ell}\|_2\Bigr)
        \Bigl(\max_{\ell,\omega} \|K_{b,\ell}\|_1\Bigr)
    = B_{b,p}\, E_{b,j}\, |o_{b,d}|\, s_b(r).

The steps, in the order of the functions:

1. **Channels** (:func:`source_norm_bound`): Cauchy-Schwarz over :math:`\nu`
   gives the first inequality; the rotation :math:`E^\ell` is orthogonal, so
   :math:`\|S'_{\ell}\|_2 = \|S_{\ell}\|_2`, the norm of the channels
   :math:`A_{\ell m}` of degree :math:`\ell`; the weights :math:`|\sigma_{f,b}|`
   turn :math:`B_p` into :math:`B_{b,p}`.
2. **Kernel** (:func:`radial_norm_bound`): :math:`\|\cdot\|_2 \le
   \|\cdot\|_1`. A real harmonic is bounded by
   :math:`|Y_{\lambda\mu}| \le \sqrt{(2\lambda+1)/(4\pi)}`, the cubic on its
   interval by the sum of the absolute values of its powers, and a pair
   :math:`(\lambda, |\mu|)` with :math:`\mu \ne 0` serves :math:`\nu = \pm\mu`,
   which gives the factor :math:`2 - \delta_{\mu 0}` in
   :math:`\sum_\nu |K_{b,\ell\nu}|`. The kernel table is stored divided by
   :math:`s_b(r)`, so :math:`E_{b,j}` does not contain the attenuation.
3. **Screen** (:func:`active_bands_into`): the product
   :math:`B_{b,p} E_{b,j} |o_{b,d}|\, s_b(r)` against
   :math:`\varepsilon/(P_{pts} N_b)`. The interval :math:`j` of
   :math:`r` is clamped to the grid: :mod:`lighthit.basis_response` skips the
   pairs outside the radial window of :mod:`lighthit.radial_tail`, so the
   clamp acts only at the end intervals.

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
#: recurrence and the cubic. Each entry is a sum of about
#: :math:`n_{ops} \approx 4 (L + 1) K \lesssim 10^3` terms (four powers, degrees
#: :math:`\ell \le L`, :math:`K` pairs; :math:`L \le 30`), each rounded to
#: :math:`2^{-53} \approx 10^{-16}`: the relative error is at most
#: :math:`10^3 \cdot 2^{-53} \approx 10^{-13}`. The margin :math:`10^{-10}` keeps
#: a factor :math:`10^3` above it.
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
        E_{b,j} = (1 + 10^{-10}) \max_{\ell, \omega} \sum_{k} |\alpha_{\lambda_k}|
            \sqrt{\frac{2\lambda_k+1}{4\pi}}\, (2 - \delta_{\mu_k 0})
            \sum_{q=0}^{3} |c^{(q)}_{b,j\ell k}(\omega)|\, \Delta_j^{3-q},

    where :math:`k` runs over the harmonic pairs :math:`(\lambda_k, |\mu_k|)`
    of the bundle. The factor :math:`1 + 10^{-10}` is :data:`BOUND_ROUNDOFF`. A
    read-only (memory-mapped) coefficient array keeps its bound in
    ``bundle["_norm_cache"]`` when the bundle has that dictionary.

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle: ``log_r``,
        ``pair_lambda``, ``pair_mu`` and optionally ``_norm_cache``.
    coefficients : (B, J, L + 1, K, 4, W) complex array
        :math:`c^{(q)}`, possibly a frequency subset of the bundle's.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.

    Returns
    -------
    (B, J) array
        :math:`E_{b,j}`, dimensionless: :math:`c^{(q)}` is the spline of the
        kernel table divided by :math:`s_b(r)`, and the product of the units of
        :math:`\alpha_\lambda` (sr) and of the table gives 1, as in
        :mod:`lighthit.basis_response`.

    Example
    -------
    A constant cubic 1 on one interval, one pair :math:`(0, 0)`, :math:`\alpha_0 = 1`;
    the bound is :math:`\sqrt{1/(4\pi)}` times :math:`1 + 10^{-10}`:

    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(log_r=np.log([1.0, 2.0]), pair_lambda=np.array([0]), pair_mu=np.array([0]))
    >>> bool(np.isclose(radial_norm_bound(bundle, coefficients, np.ones(1))[0, 0],
    ...                 1 / np.sqrt(4 * np.pi)))
    True
    """
    cache = _norm_cache_of(bundle, coefficients)
    if cache is None:
        return _kernel_envelope(bundle, coefficients, alpha)
    key = _norm_cache_key(bundle, coefficients, alpha)
    if key not in cache:
        cache[key] = _kernel_envelope(bundle, coefficients, alpha)
    return cache[key]


def _norm_cache_of(bundle: dict, coefficients: np.ndarray) -> dict | None:
    """The cache dictionary of the bundle, only for a read-only coefficient array (its content cannot change)."""
    if coefficients.flags.writeable:
        return None
    return bundle.get("_norm_cache")


def _norm_cache_key(bundle: dict, coefficients: np.ndarray, alpha: np.ndarray) -> tuple:
    """Key of one bound: the memory of the coefficients and the content of everything else the bound reads."""
    return (coefficients.__array_interface__["data"][0], coefficients.shape, coefficients.strides,
            np.asarray(alpha).tobytes(), bundle["log_r"].tobytes(),
            bundle["pair_lambda"].tobytes(), bundle["pair_mu"].tobytes())


def _kernel_envelope(bundle: dict, coefficients: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """:math:`E_{b,j}` of :func:`radial_norm_bound`, without the cache."""
    widths = np.diff(bundle["log_r"])
    pair_degree = np.asarray(bundle["pair_lambda"])
    pair_factor = (np.abs(alpha[pair_degree])
                   * np.sqrt((2 * pair_degree + 1) / (4 * np.pi))
                   * np.where(np.asarray(bundle["pair_mu"]) == 0, 1., 2.))
    envelope = np.empty(coefficients.shape[:2])
    for band in range(len(coefficients)):
        # sum_q |c^(q)| Delta^(3-q), one power at a time to bound the temporary memory
        cubic_bound = np.zeros(coefficients[band, :, :, :, 0, :].shape)
        for power in range(4):
            cubic_bound += (np.abs(np.asarray(coefficients[band, :, :, :, power, :], np.complex128))
                            * widths[:, None, None, None] ** (3 - power))
        envelope[band] = np.sum(cubic_bound * pair_factor[None, None, :, None], axis=2).max(axis=(1, 2))
    return np.ascontiguousarray(envelope * (1.0 + BOUND_ROUNDOFF))


@njit(cache=True, inline="always")
def _interval_of(log_r: np.ndarray, log_radius: float) -> int:
    r"""Index :math:`j` of the interval :math:`\ln r_j \le \ln r < \ln r_{j+1}`, clamped to ``0 .. len(log_r) - 2``."""
    j = np.searchsorted(log_r, log_radius, side="right") - 1
    return min(max(j, 0), len(log_r) - 2)


@njit(cache=True, inline="always")
def active_bands_into(radius_m: float, point: int, receiver: int, log_r: np.ndarray,
                      amplitude: np.ndarray, envelope: np.ndarray, absorption_per_m: np.ndarray,
                      out_scale: np.ndarray, tolerance_per_point: float,
                      active_bands: np.ndarray) -> bool:
    r"""Mark the bands whose bound at this pair exceeds the tolerance (step 3); True if any does.

    .. math::
        B_{b,p}\, E_{b,j}\, |o_{b,d}|\, \frac{e^{-\mu_{a,b} r}}{4\pi r^2}
        > \frac{\varepsilon}{P_{pts}\, N_b},

    with :math:`j` the interval of :math:`r` (clamped to the grid, so for
    :math:`r` outside it the envelope of the first or last interval is used;
    the radial window of :mod:`lighthit.basis_response` keeps :math:`r`
    inside). The right side is ``tolerance_per_point / N_b``. A zero tolerance
    marks every band.

    Parameters
    ----------
    radius_m : float
        :math:`r`, m.
    point, receiver : int
        :math:`p` and :math:`d`.
    log_r : (R,) array
        :math:`\ln r_j` of the grid.
    amplitude : (B, P) array
        :math:`B_{b,p}`, photons (:func:`source_norm_bound` times the field weights
        :math:`|\sigma_{f,b}|`, summed over the fields).
    envelope : (B, J) array
        :math:`E_{b,j}` (:func:`radial_norm_bound`).
    absorption_per_m : (B,) array
        :math:`\mu_{a,b}`, 1/m.
    out_scale : (B, D) array
        :math:`o_{b,d}`, m\ :sup:`2`: detector scale of band :math:`b` at OM :math:`d`.
    tolerance_per_point : float
        :math:`\varepsilon / P_{pts}`, pe.
    active_bands : (B,) bool array
        Overwritten: True for the bands whose bound exceeds
        :math:`\varepsilon/(P_{pts} N_b)`.

    Returns
    -------
    bool
        True if at least one band of this (point, OM) pair has to be computed.

    Example
    -------
    At :math:`r = 2` m with unit factors and no absorption the bound is
    :math:`1/(4\pi \cdot 4) \approx 0.020`, below the tolerance 0.1 of the single
    band, so no band is active:

    >>> active = np.empty(1, np.bool_)
    >>> active_bands_into(radius_m=2.0, point=0, receiver=0, log_r=np.log([1.0, 4.0]),
    ...     amplitude=np.ones((1, 1)), envelope=np.ones((1, 1)), absorption_per_m=np.zeros(1),
    ...     out_scale=np.ones((1, 1)), tolerance_per_point=0.1, active_bands=active)
    False
    """
    if tolerance_per_point == 0.0:
        active_bands[:] = True
        return True
    j = _interval_of(log_r, np.log(radius_m))
    any_active = False
    for band in range(len(absorption_per_m)):
        bound = (amplitude[band, point] * envelope[band, j]
                 * abs(out_scale[band, receiver]) * np.exp(-absorption_per_m[band] * radius_m)
                 / (4 * np.pi * radius_m * radius_m))
        active_bands[band] = bound > tolerance_per_point / len(absorption_per_m)
        any_active |= active_bands[band]
    return any_active
