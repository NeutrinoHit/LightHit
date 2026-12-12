r"""Attenuation and clock window of a cumulative geometry profile that is cubic in the path.

Why
---
The order 1 of one band is the geometry profile :math:`D(S)` of the glass
(:class:`lighthit.receiver_geometry.ReceiverGeometry`) weighted with the
attenuation :math:`e^{-\mu_t S}` along the photon path :math:`S`. With
:math:`D` a cubic on every path panel (PCHIP), the weighted integral of a
panel is a closed form in three exponential moments: no quadrature over the
path and no ray trace. A uniform emission clock makes the cumulative charge
a running mean; on a panel that is a linear ramp times the same density.

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`S_i`                ``path[i]``, panel ends              m
:math:`D_m(S)`             cumulative profile of moment         1/m
                           :math:`m`, cubic on a panel
:math:`c_{0..3}`           ``coeff[:, i, m]``, scipy PCHIP      1/m\ :sup:`4..1`
                           layout :math:`D = c_0 s^3 + c_1 s^2
                           + c_2 s + c_3`, :math:`s = S - S_i`
:math:`\mu_t,\ \mu_s`      ``extinction_per_m``,                1/m
                           ``scattering_per_m``
:math:`v`                  ``speed_m_per_ns``                   m/ns
:math:`W`                  ``clock_width``, uniform clock       ns
:math:`\varphi_n(z)`       :func:`exponential_moments`          1
=========================  ===================================  ==================

Method
------
1. **Exponential moments** (:func:`exponential_moments`):
   :math:`\varphi_n(z) = \int_0^1 x^n e^{-zx}\,dx`, :math:`n = 0..3`; by
   the series :math:`\sum_k (-z)^k/(k!\,(n + k + 1))` for :math:`z < 1`,
   where the recursion loses digits, and otherwise by
   :math:`\varphi_0 = (1 - e^{-z})/z`,
   :math:`\varphi_n = (n\varphi_{n-1} - e^{-z})/z`.
2. **Panel** (:func:`panel_integral`): the density
   :math:`dD/dS = a y^2 + b y + c` on the piece
   :math:`[S_i + o, S_i + o + h]`, :math:`y = S - S_i - o`, gives

   .. math::
       \int_0^h e^{-\mu_t(S_i + o + y)}\,(a y^2 + b y + c)\,dy
       = e^{-\mu_t(S_i + o)}\,h\,\big(c\,\varphi_0 + b h\,\varphi_1
       + a h^2\varphi_2\big)(\mu_t h),

   and with the ramp :math:`(T - y)/L` the same with
   :math:`T\cdot(\ldots) - h^2(c\varphi_1 + bh\varphi_2 + ah^2\varphi_3)`,
   divided by :math:`L`.
3. **Fold** (:func:`fold_coefficients`): the charge
   :math:`q_m = \mu_s\int e^{-\mu_t S}\,dD_m` and at every time edge
   :math:`t`

   .. math::
       F_m(t) = \mu_s\int e^{-\mu_t S}\,
       \min\Big(1, \max\Big(0, \frac{vt + vW/2 - S}{vW}\Big)\Big)\,dD_m ,

   the mean over the clock window of the light with a path :math:`S \le vt'`
   (the step :math:`S \le vt` for :math:`W = 0`). The full panels before
   the window come from a prefix sum; the ramp covers the window.

Positive ramps avoid differences of large primitives. The fold is exact for
the cubic profile; the error is that of the profile (``docs/order1-tables.md``).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit

#: Exponential moments :math:`\varphi_0 .. \varphi_3` of a quadratic density times a ramp.
MOMENT_COUNT = 4

#: Below this :math:`z` the series replaces the recursion, whose
#: :math:`n\varphi_{n-1} - e^{-z}` cancels as :math:`z \to 0`.
SERIES_LIMIT = 1.

#: The series stops when a term adds less than this relative amount: the
#: double round-off. For :math:`z < 1` a term is below :math:`1/k!`, so about
#: 20 terms are used (:func:`exponential_moments`).
SERIES_RELATIVE_STEP = 2e-16

#: Cap of the series terms, never reached for :math:`z < 1`.
SERIES_TERMS = 32


class FoldedPath(NamedTuple):
    """Charge and cumulative charge of an attenuated profile (:func:`fold_coefficients`).

    Attributes
    ----------
    charge : (M,) array
        :math:`q_m`, in the units of :math:`\\mu_s D`.
    cdf : (T, M) array
        :math:`F_m(t)` at the time edges.
    """
    charge: np.ndarray
    cdf: np.ndarray


@njit(cache=True)
def exponential_moments(z: float) -> np.ndarray:
    r"""Step 1: :math:`\varphi_n(z) = \int_0^1 x^n e^{-zx}\,dx` for :math:`n = 0..3`.

    Parameters
    ----------
    z : float
        :math:`\mu_t h`, nonnegative.

    Returns
    -------
    (4,) array

    Example
    -------
    :math:`\varphi_n(0) = 1/(n + 1)`; on both sides of :math:`z = 1` the
    series and the recursion agree:

    >>> exponential_moments(0.0).tolist()
    [1.0, 0.5, 0.3333333333333333, 0.25]
    >>> bool(np.allclose(exponential_moments(1.0 - 1e-12), exponential_moments(1.0), rtol=1e-11))
    True
    """
    result = np.empty(MOMENT_COUNT)
    if z < SERIES_LIMIT:
        for n in range(MOMENT_COUNT):
            term = 1.
            value = 1. / (n + 1)
            for k in range(1, SERIES_TERMS):
                term *= -z / k
                increment = term / (n + k + 1)
                value += increment
                if abs(increment) < SERIES_RELATIVE_STEP * abs(value):
                    break
            result[n] = value
    else:
        decay = np.exp(-z)
        result[0] = -np.expm1(-z) / z
        for n in range(1, MOMENT_COUNT):
            result[n] = (n * result[n - 1] - decay) / z
    return result


@njit(cache=True)
def panel_integral(coeff: np.ndarray, index: int, offset: float, width: float, extinction_per_m: float,
                   path_start: float, ramp_top: float, ramp_width: float) -> np.ndarray:
    r"""Step 2: :math:`\int e^{-\mu_t S}\,dD_m` over a piece of panel ``index``, times the ramp if ``ramp_width > 0``.

    Parameters
    ----------
    coeff : (4, P - 1, M) array
        PCHIP coefficients of :math:`D_m`.
    index : int
        Panel :math:`i`.
    offset, width : float
        :math:`o` and :math:`h`: the piece :math:`[S_i + o, S_i + o + h]`, m.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    path_start : float
        :math:`S_i`, m.
    ramp_top, ramp_width : float
        :math:`T` and :math:`L` of the ramp :math:`(T - y)/L`, m; no ramp
        for :math:`L = 0`.

    Returns
    -------
    (M,) array

    Example
    -------
    A linear profile :math:`D = S` without attenuation gains the length of
    the piece, half of it under a ramp from 1 to 0:

    >>> coeff = np.zeros((4, 1, 1))
    >>> coeff[2, 0, 0] = 1.0
    >>> panel_integral(coeff=coeff, index=0, offset=0.0, width=2.0, extinction_per_m=0.0, path_start=0.0, ramp_top=0.0,
    ...     ramp_width=0.0).tolist()
    [2.0]
    >>> panel_integral(coeff=coeff, index=0, offset=0.0, width=2.0, extinction_per_m=0.0, path_start=0.0, ramp_top=2.0,
    ...     ramp_width=2.0).tolist()
    [1.0]
    """
    p = exponential_moments(extinction_per_m * width)
    scale = np.exp(-extinction_per_m * (path_start + offset))
    out = np.empty(coeff.shape[2])
    for m in range(len(out)):
        a = 3 * coeff[0, index, m]
        b = 2 * coeff[1, index, m]
        c = coeff[2, index, m]
        # the density about the start of the piece
        c += b * offset + a * offset * offset
        b += 2 * a * offset
        value = width * (c * p[0] + b * width * p[1] + a * width * width * p[2])
        if ramp_width > 0:
            first = width * width * (c * p[1] + b * width * p[2] + a * width * width * p[3])
            value = (ramp_top * value - first) / ramp_width
        out[m] = scale * value
    return out


@njit(cache=True)
def fold_coefficients(path: np.ndarray, coeff: np.ndarray, extinction_per_m: float, scattering_per_m: float,
                      speed_m_per_ns: float, edges: np.ndarray, clock_width: float) -> FoldedPath:
    r"""Step 3: charge and window-averaged cumulative charge of the attenuated cubic profile.

    Parameters
    ----------
    path : (P,) array
        :math:`S_i`, increasing, m.
    coeff : (4, P - 1, M) array
        PCHIP coefficients of :math:`D_m` (scipy layout).
    extinction_per_m, scattering_per_m : float
        :math:`\mu_t` and :math:`\mu_s`, 1/m.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    edges : (T,) array
        Time edges :math:`t`, ns, from the emission.
    clock_width : float
        :math:`W`, ns; 0 for a point clock.

    Returns
    -------
    FoldedPath

    Example
    -------
    :math:`D = S` on [0, 1] without attenuation: the charge is
    :math:`\mu_s`, and half of it has arrived when :math:`vt = 0.5`:

    >>> coeff = np.zeros((4, 1, 1))
    >>> coeff[2, 0, 0] = 1.0
    >>> folded = fold_coefficients(path=np.array([0.0, 1.0]), coeff=coeff, extinction_per_m=0.0,
    ...     scattering_per_m=0.02, speed_m_per_ns=0.25, edges=np.array([2.0, 8.0]), clock_width=0.0)
    >>> folded.charge.tolist(), folded.cdf[:, 0].tolist()
    ([0.02], [0.01, 0.02])
    """
    prefix = np.zeros((len(path), coeff.shape[2]))
    for i in range(len(path) - 1):
        prefix[i + 1] = prefix[i] + panel_integral(coeff=coeff, index=i, offset=0., width=path[i + 1] - path[i],
                                                   extinction_per_m=extinction_per_m, path_start=path[i], ramp_top=0.,
                                                   ramp_width=0.)
    cdf = np.zeros((len(edges), coeff.shape[2]))
    window = clock_width * speed_m_per_ns
    for it in range(len(edges)):
        high = edges[it] * speed_m_per_ns + window / 2
        low = high - window
        # the full weight below the window
        stop = min(max(low, path[0]), path[-1])
        index = min(np.searchsorted(path, stop, side='right') - 1, len(path) - 2)
        cdf[it] = prefix[index] + panel_integral(coeff=coeff, index=index, offset=0., width=stop - path[index],
                                                 extinction_per_m=extinction_per_m, path_start=path[index], ramp_top=0.,
                                                 ramp_width=0.)
        # the ramp inside the window
        if window > 0 and high > path[0] and low < path[-1]:
            start = max(low, path[0])
            end = min(high, path[-1])
            index = min(max(np.searchsorted(path, start, side='right') - 1, 0), len(path) - 2)
            while index < len(path) - 1 and start < end:
                finish = min(end, path[index + 1])
                cdf[it] += panel_integral(coeff=coeff, index=index, offset=start - path[index], width=finish - start,
                                          extinction_per_m=extinction_per_m, path_start=path[index],
                                          ramp_top=high - start, ramp_width=window)
                start = finish
                index += 1
    return FoldedPath(charge=scattering_per_m * prefix[-1], cdf=scattering_per_m * cdf)
