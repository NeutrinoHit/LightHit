r"""Fused Numba kernel of equation (*) of :mod:`lighthit.directional`: the light of a source at directional OMs.

Why
---
:func:`lighthit.directional.directional_response` evaluates equation
:math:`(*)` in numpy with arrays over (cell, degree, channel, frequency) for
every OM. The fused kernel keeps the running sum of one (OM, cell) pair in a
few small buffers and never forms such arrays; it reads the radial spline of
the table directly. On a source of 64 cells, 8 OMs, :math:`L_s = 8`,
:math:`L_A = 3`, 2 frequencies, the numpy definition takes 20 ms and the
fused kernel 0.9 ms (``PYTHONPATH=src python
scripts/time_directional.py``, on a loaded 14-core Mac, 2026-12-12).
Numba is required by this module; no ``fastmath`` is used, so every sum is
the one written here, in this order.

Notation
--------
As in :mod:`lighthit.directional`; in addition

===========================  =====================================  ============
symbol                       name in the code                       unit
===========================  =====================================  ============
:math:`(\theta, \varphi)`    polar angles of :math:`\hat r` in the  rad
                             source frame
:math:`j,\ \tau`             interval of the grid and offset        1
                             :math:`\tau = \ln r - \ln r_j`
:math:`c^{(p)}`              spline coefficient of                  1
                             :math:`\tau^{3-p}`, :math:`p = 0..3`
:math:`E^\ell_{\nu m}`       real rotation rows (``erow``)          1
:math:`\hat a`               OM axis in the frame of                1
                             :math:`\hat r` (``a1, a2, a3``)
===========================  =====================================  ============

Method
------
:meth:`PreparedDirectionalKernel.from_cache` once:

1. **Spline** (:meth:`PreparedDirectionalKernel.from_cache`): the cubic
   spline of :meth:`lighthit.directional.DirectionalCache.coefficients_at`,
   its coefficients :math:`c^{(p)}` stored per interval of :math:`\ln r`.

:meth:`PreparedDirectionalKernel.apply`, for every OM and every cell:

2. **Geometry** (:func:`pair_geometry`): :math:`r`, :math:`\cos\theta`,
   :math:`\sin\theta`, :math:`\cos\varphi`, :math:`\sin\varphi` of
   :math:`\mathbf r` in the source frame.
3. **OM axis** (:func:`axis_in_pair_frame`, :func:`real_harmonics_full_into`):
   :math:`\hat a = (\hat n\cdot\hat e_1, \hat n\cdot\hat e_2, \hat n\cdot\hat e_3)`
   and :math:`Y_{\lambda\mu}(\hat a)`.
4. **Rotation** (:func:`wigner_d_into`, :func:`real_rotation_rows_into`):
   :math:`d^\ell_{m\nu}(\theta)` and the rows :math:`E^\ell_{\nu m}` of
   :func:`lighthit.rotation.rotation_rows_explicit`; the source channels
   in the frame of :math:`\hat r` are
   :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}`.
5. **Table at** :math:`r` (:func:`radial_interval`): in the interval
   :math:`[\ln r_j, \ln r_{j+1}]` with :math:`\tau = \ln r - \ln r_j`,
   :math:`t\,e^{-i\omega r/v}/s = ((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}`,
   multiplied back by :math:`s(r)\, e^{i\omega r/v}`
   (:func:`scale_and_phase_into`).
6. **Sum** :math:`(*)`: :math:`\sum_{\nu}\big(\sum_\lambda \alpha_\lambda
   t_{\ell\lambda|\nu|} Y_{\lambda\nu}(\hat a)\big) S'_{\ell\nu}`, summed
   over :math:`\ell`.

The source time origin :math:`e^{i\omega t_{ref}}` is applied last. A source
of azimuthal degree 0 (axisymmetric about its axis) needs only the column
:math:`m = 0` of the rows; it has its own kernel.

``tests/test_directional_numba.py`` checks the kernel against
:func:`lighthit.directional.directional_response` and the helpers against
their numpy twins (:func:`lighthit.rotation.wigner_small_d`,
:func:`lighthit.axial_source.real_spherical_harmonics`).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline

from .directional import UNIT_TOLERANCE, flight_phase, reference_amplitude

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("_directional_numba requires the optional 'accelerate' extra") from exc

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .directional import DirectionalCache

__all__ = ["PreparedDirectionalKernel", "parity", "wigner_start_norms", "wigner_d_into",
           "legendre_recurrence_coefficients", "recurrence_tables", "real_harmonics_full_into",
           "real_harmonics_kept_into", "real_rotation_rows_into",
           "pair_geometry", "axis_in_pair_frame", "radial_interval", "scale_and_phase_into"]

#: OMs per parallel task of :meth:`PreparedDirectionalKernel.apply` by default,
#: the value of the code before the rewrite. The choice is not timing-critical:
#: at 64 OMs and 64 cells three runs gave 1.84-2.29 ms for 1 OM per task,
#: 1.83-1.95 ms for 2, 1.81-1.88 ms for 4 and 1.84-2.13 ms for 8
#: (``scripts/time_directional.py`` step 3, loaded 14-core Mac, 2026-12-12).
RECEIVER_BLOCK = 4


# ---------------------------------------------------------------------------
# Rotations and harmonics (steps 3-4)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def parity(n: int) -> float:
    """The sign :math:`(-1)^n`.

    Parameters
    ----------
    n : int

    Returns
    -------
    float

    Example
    -------
    >>> parity(3), parity(-2)
    (-1.0, 1.0)
    """
    return 1.0 if n % 2 == 0 else -1.0


def wigner_start_norms(jmax: int) -> np.ndarray:
    r"""The norms :math:`\sqrt{\binom{2j}{j+\nu}}` of the start values of the Wigner recurrence.

    Taken through :math:`\ln\Gamma`, as in
    :func:`lighthit.rotation.wigner_start_value`.

    Parameters
    ----------
    jmax : int
        Largest :math:`j`.

    Returns
    -------
    (jmax + 1, 2 jmax + 1) array
        At ``[j, nu + jmax]`` for :math:`|\nu| \le j`, zero elsewhere.

    Example
    -------
    >>> wigner_start_norms(1) ** 2
    array([[0., 1., 0.],
           [1., 2., 1.]])
    """
    table = np.zeros((jmax + 1, 2 * jmax + 1))
    for j in range(jmax + 1):
        for nu in range(-j, j + 1):
            table[j, nu + jmax] = exp(0.5 * (lgamma(2 * j + 1) - lgamma(j + nu + 1)
                                             - lgamma(j - nu + 1)))
    return table


@njit(cache=True, nogil=True)
def _start_value(j, mu, nu, half_cos, half_sin, start_norm, jmax):
    """The start value of :func:`lighthit.rotation.wigner_start_value`, with the norm from a table."""
    sign = 1.0
    if abs(nu) == j and abs(mu) != j:
        mu, nu = nu, mu
        sign *= parity(mu - nu)
    if mu == -j:
        mu = j
        nu = -nu
        sign *= parity(j + nu)
    return (sign * start_norm[j, nu + jmax]
            * half_cos ** (j + nu) * (-half_sin) ** (j - nu))


@njit(cache=True, nogil=True)
def wigner_d_into(degree: int, max_out: int, max_in: int, cosine: float, start_norm: np.ndarray,
                  jmax: int, out: np.ndarray) -> None:
    r"""Fill ``out[l, nu + max_out, m]`` with :math:`d^\ell_{m\nu}(\theta)`, :math:`0 \le m \le` ``max_in`` (step 4).

    The recurrence in :math:`\ell` of :func:`lighthit.rotation.wigner_small_d`;
    only :math:`m \ge 0` is needed by :func:`real_rotation_rows_into`.

    Parameters
    ----------
    degree, max_out, max_in : int
        Highest :math:`\ell`, largest :math:`|\nu|`, largest :math:`m`.
    cosine : float
        :math:`\cos\theta`.
    start_norm : 2-D array
        :func:`wigner_start_norms` of ``jmax``.
    jmax : int
        At least ``max(max_out, max_in)``.
    out : (degree + 1, 2 max_out + 1, max_in + 1) array
        Overwritten.

    Returns
    -------
    None

    Example
    -------
    >>> out = np.empty((3, 1, 1))
    >>> wigner_d_into(degree=2, max_out=0, max_in=0, cosine=0.5, start_norm=wigner_start_norms(0),
    ...               jmax=0, out=out)
    >>> out[:, 0, 0]
    array([ 1.   ,  0.5  , -0.125])
    """
    for a in range(out.shape[0]):
        for b in range(out.shape[1]):
            for c in range(out.shape[2]):
                out[a, b, c] = 0.0
    half_cos = np.sqrt((1.0 + cosine) / 2.0)
    half_sin = np.sqrt((1.0 - cosine) / 2.0)
    for nu in range(-max_out, max_out + 1):
        for mu in range(max_in + 1):
            start = max(abs(nu), mu)
            if start > degree:
                continue
            previous = 0.0
            current = _start_value(j=start, mu=mu, nu=nu, half_cos=half_cos, half_sin=half_sin,
                                   start_norm=start_norm, jmax=jmax)
            out[start, nu + max_out, mu] = current
            for ell in range(start, degree):
                if ell == 0:
                    value = cosine * current
                else:
                    lower = (ell * ell - mu * mu) * (ell * ell - nu * nu)
                    lower = np.sqrt(lower) if lower > 0.0 else 0.0
                    upper = np.sqrt(((ell + 1) ** 2 - mu * mu) * ((ell + 1) ** 2 - nu * nu))
                    value = (((2 * ell + 1) * (ell * (ell + 1) * cosine - mu * nu) * current
                              - (ell + 1) * lower * previous) / (ell * upper))
                previous = current
                current = value
                out[ell + 1, nu + max_out, mu] = current


@njit(cache=True, nogil=True, inline="always")
def legendre_recurrence_coefficients(ell: int, m: int) -> tuple[float, float]:
    r"""The coefficients of the recurrence in :math:`\ell` of :math:`\bar P_{\ell m}`, :math:`\ell \ge m + 2`.

    .. math::
        a_{\ell m} = \sqrt{\frac{4\ell^2-1}{\ell^2-m^2}}, \qquad
        b_{\ell m} = \sqrt{\frac{(2\ell+1)((\ell-1)^2-m^2)}{(2\ell-3)(\ell^2-m^2)}}.

    Parameters
    ----------
    ell, m : int
        :math:`\ell \ge m + 2`, :math:`m \ge 0`.

    Returns
    -------
    a_lm, b_lm : float

    Example
    -------
    :math:`a_{20} = \sqrt{15/4}`, :math:`b_{20} = \sqrt{5/4}`, so that
    :math:`\bar P_{20} = \sqrt{5/(4\pi)}\,(3\cos^2\theta - 1)/2`:

    >>> legendre_recurrence_coefficients(2, 0) == (np.sqrt(15 / 4), np.sqrt(5 / 4))
    True
    """
    a_lm = np.sqrt((4.0 * ell * ell - 1) / (ell * ell - m * m))
    b_lm = np.sqrt(((2.0 * ell + 1) * ((ell - 1) ** 2 - m * m))
                   / ((2.0 * ell - 3) * (ell * ell - m * m)))
    return a_lm, b_lm


@njit(cache=True, nogil=True)
def recurrence_tables(degree: int, max_m: int) -> tuple[np.ndarray, np.ndarray]:
    r""":math:`a_{\ell m}, b_{\ell m}` of :func:`legendre_recurrence_coefficients` for :math:`m \le M`, :math:`m + 2 \le \ell \le L`.

    Parameters
    ----------
    degree, max_m : int
        :math:`L` and :math:`M \le L`.

    Returns
    -------
    recurrence_a, recurrence_b : (L + 1, M + 1) arrays
        Zero for :math:`\ell < m + 2`.

    Example
    -------
    >>> recurrence_a, recurrence_b = recurrence_tables(2, 0)
    >>> bool(recurrence_b[2, 0] == np.sqrt(5 / 4))
    True
    """
    recurrence_a = np.zeros((degree + 1, max_m + 1))
    recurrence_b = np.zeros((degree + 1, max_m + 1))
    for m in range(max_m + 1):
        for ell in range(m + 2, degree + 1):
            recurrence_a[ell, m], recurrence_b[ell, m] = legendre_recurrence_coefficients(ell, m)
    return recurrence_a, recurrence_b


# Hot loop: called once per direction. In a Numba loop over 20000 directions
# at L = 32, M = 4 it takes 3.7 ms with the tables of recurrence_tables and
# 6.0 ms with the coefficients computed on the way; the outputs are equal to
# the bit (on a loaded 14-core Mac, 2026-12-12).
@njit(cache=True, nogil=True, inline="always")
def real_harmonics_kept_into(x: float, y: float, z: float, degree: int, max_m: int,
                             out: np.ndarray, recurrence_a: np.ndarray | None = None,
                             recurrence_b: np.ndarray | None = None) -> float:
    r"""Real orthonormal harmonics :math:`Y_{\ell m}`, :math:`|m| \le M`, of the direction :math:`(x, y, z)`, in the kept layout (step 3).

    With :math:`\cos\theta = z/|v|` and :math:`\sin\theta = \sqrt{x^2+y^2}/|v|`
    (from :math:`x, y`, so that there is no cancellation near the poles) and
    :math:`\varphi` the azimuth of :math:`(x, y)`, the normalised associated
    Legendre functions without the Condon-Shortley phase start from

    .. math::
        \bar P_{mm} = \frac{\sin^m\theta}{\sqrt{4\pi}} \prod_{i=1}^{m}
        \sqrt{\frac{2i+1}{2i}}, \qquad
        \bar P_{m+1,m} = \sqrt{2m+3}\,\cos\theta\,\bar P_{mm},

    and go up in :math:`\ell` by

    .. math::
        \bar P_{\ell m} = a_{\ell m} \cos\theta\, \bar P_{\ell-1,m} - b_{\ell m} \bar P_{\ell-2,m}

    with :math:`a_{\ell m}, b_{\ell m}` of
    :func:`legendre_recurrence_coefficients`; :math:`\cos m\varphi`,
    :math:`\sin m\varphi` by the angle-sum rule;
    :math:`Y_{\ell 0} = \bar P_{\ell 0}`,
    :math:`Y_{\ell,\pm m} = \sqrt2\,\bar P_{\ell m}\,\{\cos m\varphi, \sin m\varphi\}`,
    the convention of :func:`lighthit.axial_source.real_spherical_harmonics`.

    The kept layout is that of :func:`lighthit.axial_source.channel_index`:
    channel :math:`(\ell, m)` at :math:`s_\ell + \min(\ell, M) + m` with the
    first channel of degree :math:`\ell`

    .. math::
        s_\ell = \sum_{\ell' < \ell} \bigl(2\min(\ell', M) + 1\bigr)
               = \begin{cases} \ell^2, & \ell \le M + 1,\\
                 (M+1)^2 + (\ell - M - 1)(2M + 1), & \ell > M + 1; \end{cases}

    for :math:`M = L` it is the full layout :math:`\ell^2 + \ell + m`
    (:func:`real_harmonics_full_into`).

    Parameters
    ----------
    x, y, z : float
        The direction; need not be a unit vector.
    degree, max_m : int
        :math:`L` and :math:`M \le L`.
    out : (C,) array
        Overwritten in the kept layout, :math:`C = s_{L+1}`.
    recurrence_a, recurrence_b : (L + 1, M + 1) arrays, optional
        :func:`recurrence_tables` of ``(degree, max_m)``, for a loop over many
        directions; without them the coefficients are computed on the way.
        Both give the same bits.

    Returns
    -------
    float
        :math:`|v|`.

    Example
    -------
    At :math:`\theta = \pi/4`, :math:`\varphi = \pi/2`: :math:`Y_{00}`, then
    :math:`Y_{1,-1} = Y_{10} = \sqrt{3/(4\pi)}/\sqrt2` and :math:`Y_{11} = 0`:

    >>> out = np.empty(4)
    >>> real_harmonics_kept_into(x=0.0, y=1.0, z=1.0, degree=1, max_m=1, out=out)
    1.4142135623730951
    >>> out.round(6).tolist()
    [0.282095, 0.345494, 0.345494, 0.0]
    """
    radius = np.sqrt(x * x + y * y + z * z)
    cos_theta = z / radius
    transverse = np.sqrt(x * x + y * y)
    sin_theta = transverse / radius
    cos_phi = 1.0 if transverse == 0.0 else x / transverse
    sin_phi = 0.0 if transverse == 0.0 else y / transverse
    cos_m_phi = 1.0
    sin_m_phi = 0.0
    p_mm = 1.0 / np.sqrt(4 * np.pi)
    p_l_minus_2 = 0.0
    p_l_minus_1 = 0.0
    for m in range(max_m + 1):
        if m:
            # P_mm = P_(m-1,m-1) sqrt((2m+1)/2m) sin(theta); cos, sin of m phi by the angle sum
            p_mm *= np.sqrt((2.0 * m + 1) / (2.0 * m)) * sin_theta
            cos_m_phi, sin_m_phi = (cos_m_phi * cos_phi - sin_m_phi * sin_phi,
                                    sin_m_phi * cos_phi + cos_m_phi * sin_phi)
        p_l_minus_2 = p_mm
        for ell in range(m, degree + 1):
            if ell == m:
                value = p_l_minus_2
            elif ell == m + 1:
                value = np.sqrt(2 * m + 3) * cos_theta * p_l_minus_2
                p_l_minus_1 = value
            else:
                if recurrence_a is None or recurrence_b is None:
                    a_lm, b_lm = legendre_recurrence_coefficients(ell, m)
                else:
                    a_lm, b_lm = recurrence_a[ell, m], recurrence_b[ell, m]
                value = a_lm * cos_theta * p_l_minus_1 - b_lm * p_l_minus_2
                p_l_minus_2 = p_l_minus_1
                p_l_minus_1 = value
            # the centre s_l + min(l, M) of degree l in the kept layout
            if ell <= max_m + 1:
                centre = ell * ell + min(ell, max_m)
            else:
                centre = (max_m + 1) ** 2 + (ell - max_m - 1) * (2 * max_m + 1) + max_m
            if m == 0:
                out[centre] = value
            else:
                out[centre - m] = np.sqrt(2) * value * sin_m_phi
                out[centre + m] = np.sqrt(2) * value * cos_m_phi
    return radius


@njit(cache=True, nogil=True)
def real_harmonics_full_into(x: float, y: float, z: float, degree: int, out: np.ndarray) -> float:
    r"""Real orthonormal harmonics :math:`Y_{\ell m}` of all :math:`m` of the direction :math:`(x, y, z)`, at ``out[l*l + l + m]`` (step 3).

    :func:`real_harmonics_kept_into` with :math:`M = L`, whose kept layout is
    then the full layout :math:`\ell^2 + \ell + m`.

    Parameters
    ----------
    x, y, z : float
        The direction; need not be a unit vector.
    degree : int
        Highest :math:`\ell`.
    out : ((degree + 1)^2,) array
        Overwritten.

    Returns
    -------
    float
        :math:`|v|`.

    Example
    -------
    >>> out = np.empty(4)
    >>> real_harmonics_full_into(x=0.0, y=0.0, z=2.0, degree=1, out=out)
    2.0
    >>> bool(np.allclose(out, [1, 0, np.sqrt(3), 0] / np.sqrt(4 * np.pi)))
    True
    """
    return real_harmonics_kept_into(x, y, z, degree, degree, out)


@njit(cache=True, nogil=True, inline="always")
def real_rotation_rows_into(erow: np.ndarray, wigner: np.ndarray, ell: int, max_out: int, max_m: int,
                            cosines: np.ndarray, sines: np.ndarray) -> None:
    r"""The rows :math:`E^\ell_{\nu m}` of one degree in real arithmetic, into ``erow[nu + max_out, m + max_m]`` (step 4).

    The formulas of :func:`lighthit.rotation.rotation_rows_explicit`, from
    the Wigner table of :func:`wigner_d_into` and
    :math:`\cos n\varphi`, :math:`\sin n\varphi`.

    Parameters
    ----------
    erow : (2 max_out + 1, 2 max_m + 1) array
        Overwritten.
    wigner : (L + 1, 2 max_out + 1, max_m + 1) array
        :func:`wigner_d_into`.
    ell : int
        :math:`\ell`.
    max_out, max_m : int
        Largest :math:`|\nu|` and :math:`|m|`.
    cosines, sines : (max_m + 1,) arrays
        :math:`\cos n\varphi`, :math:`\sin n\varphi`.

    Returns
    -------
    None

    Example
    -------
    At :math:`\theta = 0`, :math:`\varphi = 0` the rows are the identity:

    >>> wigner = np.empty((2, 3, 2))
    >>> wigner_d_into(degree=1, max_out=1, max_in=1, cosine=1.0, start_norm=wigner_start_norms(1),
    ...               jmax=1, out=wigner)
    >>> erow = np.empty((3, 3))
    >>> real_rotation_rows_into(erow=erow, wigner=wigner, ell=1, max_out=1, max_m=1,
    ...                         cosines=np.ones(2), sines=np.zeros(2))
    >>> erow.round(12) + 0.0
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    """
    root2 = np.sqrt(2.0)
    for a in range(erow.shape[0]):
        for b in range(erow.shape[1]):
            erow[a, b] = 0.0
    erow[max_out, max_m] = wigner[ell, max_out, 0]
    top_n = min(ell, max_m)
    top_p = min(ell, max_out)
    for n in range(1, top_n + 1):
        base = root2 * parity(n) * wigner[ell, max_out, n]
        erow[max_out, max_m + n] = base * cosines[n]
        erow[max_out, max_m - n] = base * sines[n]
    for p in range(1, top_p + 1):
        erow[max_out + p, max_m] = root2 * parity(p) * wigner[ell, max_out + p, 0]
        for n in range(1, top_n + 1):
            cross = parity(p) * wigner[ell, max_out + p, n]
            straight = wigner[ell, max_out - p, n]
            c_pn = parity(n) * (cross + straight)
            s_pn = parity(n) * (cross - straight)
            erow[max_out + p, max_m + n] = c_pn * cosines[n]
            erow[max_out + p, max_m - n] = c_pn * sines[n]
            erow[max_out - p, max_m + n] = -s_pn * sines[n]
            erow[max_out - p, max_m - n] = s_pn * cosines[n]


# ---------------------------------------------------------------------------
# Geometry and the radial spline (steps 2, 3, 5)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def pair_geometry(dx: float, dy: float, dz: float) -> tuple[float, float, float, float, float]:
    r""":math:`r`, :math:`\cos\theta`, :math:`\sin\theta`, :math:`\cos\varphi`, :math:`\sin\varphi` of :math:`\mathbf r = (d_x, d_y, d_z)` (step 2).

    On the polar axis :math:`\varphi = 0`.

    Parameters
    ----------
    dx, dy, dz : float
        :math:`\mathbf r` in the source frame, m.

    Returns
    -------
    (radius_m, cos_theta, sin_theta, cos_phi, sin_phi) : floats

    Example
    -------
    >>> pair_geometry(0.0, 3.0, 4.0)
    (5.0, 0.8, 0.6, 0.0, 1.0)
    """
    radius = np.sqrt(dx * dx + dy * dy + dz * dz)
    cosine = dz / radius
    if cosine > 1.0:
        cosine = 1.0
    elif cosine < -1.0:
        cosine = -1.0
    transverse = np.sqrt(dx * dx + dy * dy)
    sine = transverse / radius
    cp = 1.0 if transverse == 0.0 else dx / transverse
    sp = 0.0 if transverse == 0.0 else dy / transverse
    return radius, cosine, sine, cp, sp


@njit(cache=True, nogil=True, inline="always")
def axis_in_pair_frame(lx: float, ly: float, lz: float, cosine: float, sine: float, cp: float,
                       sp: float) -> tuple[float, float, float]:
    r"""The OM axis :math:`\hat n` in the frame of :math:`\hat r` (step 3).

    :math:`\hat e_1 = (\cos\theta\cos\varphi, \cos\theta\sin\varphi, -\sin\theta)`,
    :math:`\hat e_2 = (-\sin\varphi, \cos\varphi, 0)`,
    :math:`\hat e_3 = \hat r`, as
    :func:`lighthit.rotation.components_in_frame`.

    Parameters
    ----------
    lx, ly, lz : float
        :math:`\hat n` in the source frame.
    cosine, sine, cp, sp : float
        :math:`\cos\theta`, :math:`\sin\theta`, :math:`\cos\varphi`,
        :math:`\sin\varphi` of :func:`pair_geometry`.

    Returns
    -------
    (a1, a2, a3) : floats

    Example
    -------
    >>> axis_in_pair_frame(lx=1.0, ly=0.0, lz=0.0, cosine=0.0, sine=1.0, cp=1.0, sp=0.0)
    (0.0, 0.0, 1.0)
    """
    a1 = cosine * cp * lx + cosine * sp * ly - sine * lz
    a2 = -sp * lx + cp * ly
    a3 = sine * cp * lx + sine * sp * ly + cosine * lz
    return a1, a2, a3


@njit(cache=True, nogil=True, inline="always")
def radial_interval(log_r: np.ndarray, radius: float) -> tuple[int, float]:
    r"""Interval :math:`j` of the spline that holds :math:`r`, and the offset :math:`\tau = \ln r - \ln r_j` (step 5).

    Radii outside the grid take the first or the last interval; the caller
    refuses them before.

    Parameters
    ----------
    log_r : (R,) array
        :math:`\ln r_i` of the grid.
    radius : float
        :math:`r`, m.

    Returns
    -------
    (interval, offset) : int, float

    Example
    -------
    >>> interval, offset = radial_interval(np.log(np.array([1.0, 2.0, 4.0])), 3.0)
    >>> interval, round(offset, 12)
    (1, 0.405465108108)
    """
    logr = np.log(radius)
    j = np.searchsorted(log_r, logr, side="right") - 1
    if j < 0:
        j = 0
    if j > len(log_r) - 2:
        j = len(log_r) - 2
    return j, logr - log_r[j]


@njit(cache=True, nogil=True, inline="always")
def scale_and_phase_into(scale_phase: np.ndarray, radius_m: float, absorption_per_m: float,
                         speed_m_per_ns: float, omega_per_ns: np.ndarray, flight: bool) -> None:
    r"""Fill ``scale_phase[w]`` with :math:`s(r)\,e^{i\omega_w r/v}` (without the phase unless ``flight``) (step 5).

    Parameters
    ----------
    scale_phase : (W,) complex array
        Overwritten.
    radius_m : float
        :math:`r`, m.
    absorption_per_m : float
        :math:`\mu_a`, 1/m.
    speed_m_per_ns : float
        :math:`v`, m/ns.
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
    >>> scale_and_phase_into(scale_phase=out, radius_m=1.0, absorption_per_m=0.0,
    ...                      speed_m_per_ns=1.0, omega_per_ns=np.array([np.pi]), flight=True)
    >>> bool(np.isclose(out[0], -1 / (4 * np.pi)))
    True
    """
    scale = np.exp(-absorption_per_m * radius_m) / (4 * np.pi * radius_m * radius_m)
    for w in range(len(omega_per_ns)):
        if flight:
            angle = omega_per_ns[w] * radius_m / speed_m_per_ns
            scale_phase[w] = scale * (np.cos(angle) + 1j * np.sin(angle))
        else:
            scale_phase[w] = scale


# ---------------------------------------------------------------------------
# The fused kernels (step 6)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def _fused_response_axisymmetric(points, receivers, looks, channels, second_channels,
                                 first_scale, second_scale, starts, degree, max_out,
                                 alpha, pair_lambda, pair_mu, log_r, coefficients,
                                 absorption_per_m, speed_m_per_ns, omega_per_ns, flight,
                                 start_norm, jmax, receiver_block, cell_begin, cell_end,
                                 ge2_only):
    r"""Equation :math:`(*)` for a source axisymmetric about its axis (channels :math:`m = 0` only), steps 2-6.

    With :math:`m = 0` only the column :math:`E^\ell_{\nu 0}` of the rotation
    rows is needed: :math:`E^\ell_{00} = d^\ell_{00}`,
    :math:`E^\ell_{+p,0} = \sqrt2\,(-1)^p d^\ell_{0p}`, :math:`E^\ell_{-p,0} = 0`,
    so the sum of step 6 is

    .. math::
        R = \sum_\ell S_{\ell 0}\, s(r)\, e^{i\omega r/v} \sum_{(\lambda, \mu)}
        \alpha_\lambda Y_{\lambda\mu}(\hat a)\, E^\ell_{\mu 0}\,
        t_{\ell\lambda\mu}(r) / s(r) .

    Parameters
    ----------
    points, receivers : (C, 3), (D, 3) arrays
        Cells and OM centres in the source frame, m.
    looks : (D, 3) array
        OM axes :math:`\hat n` in the source frame, unit vectors.
    channels, second_channels : (C, kept, W) complex arrays
        Source channels :math:`S_{\ell m}` packed as in
        :class:`lighthit.axial_source.AxialSource`; the second field is used
        only when ``second_scale`` is nonzero.
    first_scale, second_scale : float
        The source is ``first_scale`` :math:`S_1 -` ``second_scale`` :math:`S_2`.
    starts : (L_s + 2,) int array
        First packed channel of every degree.
    degree : int
        :math:`L_s`.
    max_out : int
        :math:`L_A`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    pair_lambda, pair_mu : (P,) int arrays
        The pairs :math:`(\lambda, |\mu|)`.
    log_r : (R,) array
        :math:`\ln r_j` of the grid.
    coefficients : (R - 1, L_s + 1, P, 4, 2, W) complex array
        :math:`c^{(p)}` of :meth:`PreparedDirectionalKernel.from_cache`.
    absorption_per_m, speed_m_per_ns : float
        :math:`\mu_a`, 1/m; :math:`v`, m/ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight : bool
        The table has the flight phase removed.
    start_norm : 2-D array
        :func:`wigner_start_norms` of ``jmax``.
    jmax : int
        Largest :math:`j` of ``start_norm``.
    receiver_block : int
        OMs per parallel task.
    cell_begin, cell_end : (D,) int arrays
        Window of cells of every OM.
    ge2_only : bool
        Compute only order :math:`\ge 2`.

    Returns
    -------
    (D, W, 2) complex array
        Both scattered orders, photons per m\ :sup:`2`, before the time
        origin of the source.

    Example
    -------
    Called by :meth:`PreparedDirectionalKernel.apply`; see its example.
    """
    nfreq = len(omega_per_ns)
    nrec = receivers.shape[0]
    npair = len(pair_lambda)
    result = np.zeros((nrec, nfreq, 2), np.complex128)
    groups = (nrec + receiver_block - 1) // receiver_block
    width = 2 * max_out + 1
    root2 = np.sqrt(2.0)
    for group in prange(groups):
        group_begin = group * receiver_block
        count = min(receiver_block, nrec - group_begin)
        wigner = np.empty((degree + 1, width, 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        scale_phase = np.empty(nfreq, np.complex128)
        radial_sum = np.empty((nfreq, 2), np.complex128)
        for d in range(count):
            index = group_begin + d
            for cell in range(cell_begin[index], cell_end[index]):
                # 2. geometry of the pair
                radius, cosine, sine, cp, sp = pair_geometry(
                    receivers[index, 0] - points[cell, 0], receivers[index, 1] - points[cell, 1],
                    receivers[index, 2] - points[cell, 2])
                # 3. Y_(lam mu) of the OM axis in the frame of r-hat
                a1, a2, a3 = axis_in_pair_frame(lx=looks[index, 0], ly=looks[index, 1],
                                                lz=looks[index, 2], cosine=cosine, sine=sine,
                                                cp=cp, sp=sp)
                real_harmonics_full_into(x=a1, y=a2, z=a3, degree=max_out, out=detector)
                # 4. d^l_(0 nu)(theta)
                wigner_d_into(degree=degree, max_out=max_out, max_in=0, cosine=cosine,
                              start_norm=start_norm, jmax=jmax, out=wigner)
                # 5. spline interval, s(r) and the flight phase
                j, tau = radial_interval(log_r=log_r, radius=radius)
                scale_and_phase_into(scale_phase=scale_phase, radius_m=radius,
                                     absorption_per_m=absorption_per_m,
                                     speed_m_per_ns=speed_m_per_ns, omega_per_ns=omega_per_ns,
                                     flight=flight)

                # 6. sum over l of S_l0 sum_(lam, mu) E^l_(mu 0) alpha_lam t_(l lam |mu|) Y_(lam mu)
                for ell in range(degree + 1):
                    source_column = starts[ell]
                    for w in range(nfreq):
                        radial_sum[w, 0] = 0.0
                        radial_sum[w, 1] = 0.0
                    for p in range(npair):
                        lam = pair_lambda[p]
                        mu = pair_mu[p]
                        if mu > min(ell, max_out):
                            continue
                        if mu == 0:
                            rotation = wigner[ell, max_out, 0]
                        else:
                            rotation = root2 * parity(mu) * wigner[ell, max_out + mu, 0]
                        if rotation == 0.0:
                            continue
                        detector_column = lam * lam + lam + mu
                        weight = alpha[lam] * detector[detector_column] * rotation
                        if weight == 0.0:
                            continue
                        for order in range(1 if ge2_only else 0, 2):
                            for w in range(nfreq):
                                c0 = coefficients[j, ell, p, 0, order, w]
                                c1 = coefficients[j, ell, p, 1, order, w]
                                c2 = coefficients[j, ell, p, 2, order, w]
                                c3 = coefficients[j, ell, p, 3, order, w]
                                radial = ((c0 * tau + c1) * tau + c2) * tau + c3
                                radial_sum[w, order] += weight * radial
                    for w in range(nfreq):
                        if second_scale == 0.0:
                            value = first_scale * channels[cell, source_column, w]
                        else:
                            value = (first_scale * channels[cell, source_column, w]
                                     - second_scale * second_channels[cell, source_column, w])
                        value *= scale_phase[w]
                        if not ge2_only:
                            result[index, w, 0] += value * radial_sum[w, 0]
                        result[index, w, 1] += value * radial_sum[w, 1]
    return result


@njit(cache=True, nogil=True, parallel=True)
def _fused_response(points, receivers, looks, channels, second_channels,
                    first_scale, second_scale, starts, degree, max_m, max_out,
                    alpha, pair_lambda, pair_mu, log_r, coefficients,
                    absorption_per_m, speed_m_per_ns, omega_per_ns, flight, start_norm, jmax,
                    receiver_block, cell_begin, cell_end, ge2_only):
    r"""Equation :math:`(*)` for every OM and the cells of its window, steps 2-6.

    .. math::
        R = \sum_\ell \sum_\nu S'_{\ell\nu}\, s(r)\, e^{i\omega r/v}
        \sum_\lambda \alpha_\lambda Y_{\lambda\nu}(\hat a)\,
        t_{\ell\lambda|\nu|}(r) / s(r), \qquad
        S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m} .

    Parameters
    ----------
    points, receivers : (C, 3), (D, 3) arrays
        Cells and OM centres in the source frame, m.
    looks : (D, 3) array
        OM axes :math:`\hat n` in the source frame, unit vectors.
    channels, second_channels : (C, kept, W) complex arrays
        Source channels :math:`S_{\ell m}` packed as in
        :class:`lighthit.axial_source.AxialSource`; the second field is used
        only when ``second_scale`` is nonzero.
    first_scale, second_scale : float
        The source is ``first_scale`` :math:`S_1 -` ``second_scale`` :math:`S_2`.
    starts : (L_s + 2,) int array
        First packed channel of every degree.
    degree : int
        :math:`L_s`.
    max_m : int
        Azimuthal degree :math:`M` of the source, at most :math:`L_s`.
    max_out : int
        :math:`L_A`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    pair_lambda, pair_mu : (P,) int arrays
        The pairs :math:`(\lambda, |\mu|)`.
    log_r : (R,) array
        :math:`\ln r_j` of the grid.
    coefficients : (R - 1, L_s + 1, P, 4, 2, W) complex array
        :math:`c^{(p)}` of :meth:`PreparedDirectionalKernel.from_cache`.
    absorption_per_m, speed_m_per_ns : float
        :math:`\mu_a`, 1/m; :math:`v`, m/ns.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    flight : bool
        The table has the flight phase removed.
    start_norm : 2-D array
        :func:`wigner_start_norms` of ``jmax``.
    jmax : int
        Largest :math:`j` of ``start_norm``.
    receiver_block : int
        OMs per parallel task.
    cell_begin, cell_end : (D,) int arrays
        Window of cells of every OM.
    ge2_only : bool
        Compute only order :math:`\ge 2`.

    Returns
    -------
    (D, W, 2) complex array
        Both scattered orders, photons per m\ :sup:`2`, before the time
        origin of the source.

    Example
    -------
    Called by :meth:`PreparedDirectionalKernel.apply`; see its example.
    """
    nfreq = len(omega_per_ns)
    nrec = receivers.shape[0]
    npair = len(pair_lambda)
    width = 2 * max_out + 1
    result = np.zeros((nrec, nfreq, 2), np.complex128)
    groups = (nrec + receiver_block - 1) // receiver_block
    for group in prange(groups):
        begin = group * receiver_block
        count = min(receiver_block, nrec - begin)
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        erow = np.empty((width, 2 * max_m + 1), np.float64)
        rotated = np.empty((width, nfreq), np.complex128)
        channel_sum = np.empty((width, nfreq, 2), np.complex128)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty(nfreq, np.complex128)
        for d in range(count):
            index = begin + d
            for cell in range(cell_begin[index], cell_end[index]):
                # 2. geometry of the pair
                dx = receivers[index, 0] - points[cell, 0]
                dy = receivers[index, 1] - points[cell, 1]
                dz = receivers[index, 2] - points[cell, 2]
                radius, cosine, sine, cp, sp = pair_geometry(dx, dy, dz)
                phi = np.arctan2(dy, dx)
                for n in range(max_m + 1):
                    cosines[n] = np.cos(n * phi)
                    sines[n] = np.sin(n * phi)
                # 3. Y_(lam mu) of the OM axis in the frame of r-hat
                a1, a2, a3 = axis_in_pair_frame(lx=looks[index, 0], ly=looks[index, 1],
                                                lz=looks[index, 2], cosine=cosine, sine=sine,
                                                cp=cp, sp=sp)
                real_harmonics_full_into(x=a1, y=a2, z=a3, degree=max_out, out=detector)
                # 4. d^l_(m nu)(theta)
                wigner_d_into(degree=degree, max_out=max_out, max_in=max_m, cosine=cosine,
                              start_norm=start_norm, jmax=jmax, out=wigner)
                # 5. spline interval, s(r) and the flight phase
                j, tau = radial_interval(log_r=log_r, radius=radius)
                scale_and_phase_into(scale_phase=scale_phase, radius_m=radius,
                                     absorption_per_m=absorption_per_m,
                                     speed_m_per_ns=speed_m_per_ns, omega_per_ns=omega_per_ns,
                                     flight=flight)
                for ell in range(degree + 1):
                    # 4. rows E^l and the channels S'_(l nu) = sum_m E^l_(nu m) S_(l m)
                    real_rotation_rows_into(erow=erow, wigner=wigner, ell=ell, max_out=max_out,
                                            max_m=max_m, cosines=cosines, sines=sines)
                    keep = min(ell, max_m)
                    centre = starts[ell] + min(ell, max_m)
                    for a in range(width):
                        for w in range(nfreq):
                            rotated[a, w] = 0.0
                    for a in range(max_out - min(ell, max_out), max_out + min(ell, max_out) + 1):
                        for b in range(max_m - keep, max_m + keep + 1):
                            factor = erow[a, b]
                            if factor == 0.0:
                                continue
                            column = centre + (b - max_m)
                            for w in range(nfreq):
                                if second_scale == 0.0:
                                    value = first_scale * channels[cell, column, w]
                                else:
                                    value = (first_scale * channels[cell, column, w]
                                             - second_scale * second_channels[cell, column, w])
                                rotated[a, w] += factor * value
                    # 5-6. sum over lam of alpha_lam t_(l lam |nu|)(r) Y_(lam nu)
                    for a in range(width):
                        for w in range(nfreq):
                            channel_sum[a, w, 0] = 0.0
                            channel_sum[a, w, 1] = 0.0
                    for p in range(npair):
                        lam = pair_lambda[p]
                        mu_pair = pair_mu[p]
                        if mu_pair > min(ell, max_out):
                            continue
                        detector_centre = lam * lam + lam
                        positive = alpha[lam] * detector[detector_centre + mu_pair]
                        negative = (alpha[lam] * detector[detector_centre - mu_pair]
                                    if mu_pair else 0.0)
                        if positive == 0.0 and negative == 0.0:
                            continue
                        for order in range(1 if ge2_only else 0, 2):
                            for w in range(nfreq):
                                c0 = coefficients[j, ell, p, 0, order, w]
                                c1 = coefficients[j, ell, p, 1, order, w]
                                c2 = coefficients[j, ell, p, 2, order, w]
                                c3 = coefficients[j, ell, p, 3, order, w]
                                radial = ((c0 * tau + c1) * tau + c2) * tau + c3
                                if negative != 0.0:
                                    channel_sum[max_out - mu_pair, w, order] += negative * radial
                                if positive != 0.0:
                                    channel_sum[max_out + mu_pair, w, order] += positive * radial
                    # 6. contract over nu
                    for a in range(width):
                        for w in range(nfreq):
                            value = rotated[a, w]
                            if value == 0.0:
                                continue
                            phase = scale_phase[w]
                            for order in range(1 if ge2_only else 0, 2):
                                result[index, w, order] += value * channel_sum[a, w, order] * phase
    return result


# ---------------------------------------------------------------------------
# The prepared kernel
# ---------------------------------------------------------------------------

@dataclass
class PreparedDirectionalKernel:
    r"""The radial spline of a :class:`lighthit.directional.DirectionalCache`, laid out for the fused kernel.

    Built once per table and source degree; a later change of the table is
    not seen here.

    Attributes
    ----------
    degree : int
        :math:`L_s` kept.
    acceptance_degree : int
        :math:`L_A`.
    pair_lambda, pair_mu : (P,) int arrays
        The pairs of :class:`lighthit.directional.CouplingTable`.
    omega_per_ns : (W,) array
        Frequencies kept, rad/ns.
    log_r : (R,) array
        :math:`\ln r_i` of the grid.
    coefficients : (R - 1, L_s + 1, P, 4, 2, W) complex array
        Spline coefficients :math:`c^{(p)}` per interval, degree, pair,
        power (highest first), order and frequency; dimensionless (a spline
        of :math:`t\,e^{-i\omega r/v}/s`).
    absorption_per_m : float
        :math:`\mu_a`.
    speed_m_per_ns : float
        :math:`v`.
    radial_phase : {"none", "flight"}
        As the table.
    """
    degree: int
    acceptance_degree: int
    pair_lambda: np.ndarray
    pair_mu: np.ndarray
    omega_per_ns: np.ndarray
    log_r: np.ndarray
    coefficients: np.ndarray
    absorption_per_m: float
    speed_m_per_ns: float
    radial_phase: str

    @classmethod
    def from_cache(cls, cache: "DirectionalCache", degree: int | None = None,
                   frequency_indices: ArrayLike | None = None) -> "PreparedDirectionalKernel":
        r"""The spline of :meth:`lighthit.directional.DirectionalCache.coefficients_at`, per interval (step 1).

        Parameters
        ----------
        cache : DirectionalCache
        degree : int, optional
            :math:`L_s` kept; that of the table by default.
        frequency_indices : (W,) int array, optional
            Frequencies of the table kept; all by default.

        Returns
        -------
        PreparedDirectionalKernel

        Example
        -------
        >>> from lighthit.cache import CacheGrid
        >>> from lighthit.directional import DirectionalCache
        >>> from lighthit.green import SolverSettings
        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> cache = DirectionalCache.build(synthetic_medium(), settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6,
        ...                                                    omega_per_ns=[0.0, 0.1]),
        ...                                acceptance_degree=1)
        >>> PreparedDirectionalKernel.from_cache(cache, degree=2).coefficients.shape
        (5, 3, 3, 4, 2, 2)
        """
        degree = cache.degree if degree is None else int(degree)
        if not 0 <= degree <= cache.degree:
            raise ValueError("degree must be an integer within the cache")
        axis = np.asarray(cache.grid.omega_per_ns, float)
        if frequency_indices is None:
            index = np.arange(len(axis))
        else:
            index = np.asarray(frequency_indices)
            if index.ndim != 1 or not len(index) or index.dtype.kind not in "iu":
                raise ValueError("frequency_indices must be a nonempty integer vector")
            if np.any(index < 0) or np.any(index >= len(axis)):
                raise ValueError("frequency index out of range")
        omega = axis[index].copy()
        radii = np.asarray(cache.grid.radii_m, float)
        scale = reference_amplitude(radii, cache.medium.absorption_per_m)
        if np.any(scale == 0) or not np.isfinite(scale).all():
            raise ValueError("Radial scale underflow/nonfinite")
        values = cache.coefficients[index][:, :, :degree + 1] / scale[None, :, None, None, None]
        phase = cache.radial_phase
        if phase not in ("none", "flight"):
            raise ValueError("Unknown radial_phase")
        if phase == "flight":
            values = values * flight_phase(omega, radii, cache.medium.speed_m_per_ns,
                                           inverse=True)[:, :, None, None, None]
        spline = CubicSpline(np.log(radii), values, axis=1)
        # spline.c: (power, interval, frequency, degree, pair, order)
        coefficients = np.ascontiguousarray(np.transpose(spline.c, (1, 3, 4, 0, 5, 2)))
        return cls(degree=int(degree), acceptance_degree=cache.table.acceptance_degree,
                   pair_lambda=np.ascontiguousarray(cache.table.pair_lambda),
                   pair_mu=np.ascontiguousarray(cache.table.pair_mu),
                   omega_per_ns=omega, log_r=np.log(radii), coefficients=coefficients,
                   absorption_per_m=cache.medium.absorption_per_m,
                   speed_m_per_ns=cache.medium.speed_m_per_ns, radial_phase=phase)

    def apply(self, source: "AxialSource", receivers_m: ArrayLike, look_directions: ArrayLike,
              alpha: ArrayLike, *, source_omega_per_ns: ArrayLike,
              receiver_block: int = RECEIVER_BLOCK, cell_begin: ArrayLike | None = None,
              cell_end: ArrayLike | None = None, second_source: "AxialSource | None" = None,
              first_scale: float = 1.0, second_scale: float = 0.0,
              ge2_only: bool = False) -> np.ndarray:
        r"""Light counted by directional OMs from a source, by the fused kernel (steps 2-6).

        The result equals :func:`lighthit.directional.directional_response`
        up to the order of the sums. Two source fields of the same cells can
        be applied at once as ``first_scale`` :math:`S_1 -`
        ``second_scale`` :math:`S_2`.

        Parameters
        ----------
        source : AxialSource
            Channels of degree at least :attr:`degree`, frequencies
            :attr:`omega_per_ns`.
        receivers_m : (D, 3) array
            OM centres, m.
        look_directions : (D, 3) array
            OM axes, unit vectors.
        alpha : (L_A + 1,) array
            :math:`\alpha_\lambda`, sr.
        source_omega_per_ns : (W,) array
            Must equal :attr:`omega_per_ns`.
        receiver_block : int
            OMs per parallel task.
        cell_begin, cell_end : (D,) int arrays, optional
            One window of cells per OM; all cells by default.
        second_source : AxialSource, optional
            A second field on the same cells, channels and time origin.
        first_scale, second_scale : float
            Weights of the two fields.
        ge2_only : bool
            Compute only order :math:`\ge 2`; order 1 stays zero.

        Returns
        -------
        (W, D, 2) complex array
            Both scattered orders, photons per m\ :sup:`2` of effective
            area.

        Example
        -------
        ``tests/test_directional_numba.py`` checks it against the numpy
        definition; the isotropic case of
        :func:`lighthit.directional.directional_response`:

        >>> from lighthit.axial_source import AxialSource, AxisFrame, channel_index
        >>> from lighthit.cache import CacheGrid
        >>> from lighthit.directional import DirectionalCache
        >>> from lighthit.green import SolverSettings
        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=2, spatial_degree=2, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> cache = DirectionalCache.build(synthetic_medium(), settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6,
        ...                                                    omega_per_ns=[0.0]),
        ...                                acceptance_degree=0)
        >>> angular_channels = channel_index(2, 0)
        >>> kept, channel_degree = angular_channels.flat_index, angular_channels.degree
        >>> channels = np.zeros((1, len(kept), 1), complex)
        >>> channels[0, 0, 0] = 1 / np.sqrt(4 * np.pi)
        >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
        ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
        >>> flash = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
        ...                     channels=channels, kept=kept, channel_degree=channel_degree,
        ...                     degree=2, azimuthal_degree=0, reference_ns=0.0, summary={})
        >>> response = PreparedDirectionalKernel.from_cache(cache).apply(
        ...     flash, receivers_m=[[5.0, 0.0, 0.0]], look_directions=[[0.0, 0.0, 1.0]],
        ...     alpha=[4 * np.pi], source_omega_per_ns=[0.0])
        >>> bool(np.allclose(response[0, 0], cache.coefficients_at([5.0])[0, 0, 0, 0], rtol=1e-12))
        True
        """
        axis = np.asarray(source_omega_per_ns, float)
        if axis.shape != self.omega_per_ns.shape or not np.array_equal(axis, self.omega_per_ns):
            raise ValueError("Source and kernel frequency grids differ")
        if self.degree > source.degree:
            raise ValueError("Source degree is insufficient")
        if not isinstance(receiver_block, (int, np.integer)) or receiver_block < 1:
            raise ValueError("receiver_block must be a positive integer")
        receivers = np.atleast_2d(np.asarray(receivers_m, float))
        looks = np.atleast_2d(np.asarray(look_directions, float))
        if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
            raise ValueError("receivers must be a nonempty (D,3) array")
        if looks.shape != receivers.shape:
            raise ValueError("look_directions must match receivers")
        if not np.allclose(np.linalg.norm(looks, axis=1), 1.0, rtol=0, atol=UNIT_TOLERANCE):
            raise ValueError("look_directions must be unit vectors")
        alpha = np.asarray(alpha, float)
        if len(alpha) < self.acceptance_degree + 1:
            raise ValueError("alpha must cover the acceptance degree of the cache")
        alpha = np.ascontiguousarray(alpha[:self.acceptance_degree + 1])
        max_m = min(int(source.azimuthal_degree), self.degree)

        # first channel of every degree in the packed channels of the source
        starts = [0]
        for ell in range(source.degree + 1):
            starts.append(starts[-1] + 2 * min(ell, source.azimuthal_degree) + 1)
        starts = np.asarray(starts, np.int64)
        data = np.ascontiguousarray(source.channels)
        if data.dtype != np.complex128 or data.ndim != 3 or data.shape[2] != len(axis):
            raise ValueError("Expected complex128 (cell,channel,frequency) source")
        if second_source is None:
            second_data = data
            if second_scale != 0.0 or first_scale != 1.0:
                raise ValueError("field scales require a second source")
        else:
            second_data = np.ascontiguousarray(second_source.channels)
            if (second_data.shape != data.shape
                    or second_source.reference_ns != source.reference_ns
                    or not np.array_equal(second_source.kept, source.kept)
                    or not np.array_equal(second_source.points_m(), source.points_m())):
                raise ValueError("two source fields must share cells, channels and time origin")
            if not np.isfinite(first_scale) or not np.isfinite(second_scale):
                raise ValueError("source field scales must be finite")

        # cells, OMs and axes in the source frame
        points = np.asarray(source.points_m(), float)
        centre = np.asarray(source.frame.centre_m, float)
        local_points = np.ascontiguousarray(source.frame.rotate(points - centre))
        local_receivers = np.ascontiguousarray(source.frame.rotate(receivers - centre))
        local_looks = np.ascontiguousarray(source.frame.rotate(looks))

        if (cell_begin is None) != (cell_end is None):
            raise ValueError("cell_begin and cell_end must be provided together")
        if cell_begin is None:
            begin = np.zeros(len(receivers), dtype=np.int64)
            end = np.full(len(receivers), len(local_points), dtype=np.int64)
        else:
            begin = np.ascontiguousarray(cell_begin, dtype=np.int64)
            end = np.ascontiguousarray(cell_end, dtype=np.int64)
            if begin.shape != (len(receivers),) or end.shape != (len(receivers),):
                raise ValueError("cell windows must contain one pair per receiver")
            if np.any(begin < 0) or np.any(end < begin) or np.any(end > len(local_points)):
                raise ValueError("invalid source-cell window")

        # no extrapolation of the spline
        radial_low = np.exp(self.log_r[0])
        radial_high = np.exp(self.log_r[-1])
        for index, receiver in enumerate(local_receivers):
            subset = local_points[begin[index]:end[index]]
            if not len(subset):
                continue
            radius = np.linalg.norm(subset - receiver, axis=1)
            if np.any(radius < radial_low) or np.any(radius > radial_high):
                raise ValueError("Source/receiver distances outside the cache")

        jmax = max(max_m, self.acceptance_degree)
        common = dict(points=local_points, receivers=local_receivers, looks=local_looks,
                      channels=data, second_channels=second_data,
                      first_scale=float(first_scale), second_scale=float(second_scale),
                      starts=starts, degree=int(self.degree),
                      max_out=int(self.acceptance_degree), alpha=alpha,
                      pair_lambda=self.pair_lambda, pair_mu=self.pair_mu, log_r=self.log_r,
                      coefficients=self.coefficients, absorption_per_m=self.absorption_per_m,
                      speed_m_per_ns=self.speed_m_per_ns, omega_per_ns=self.omega_per_ns,
                      flight=self.radial_phase == "flight", start_norm=wigner_start_norms(jmax),
                      jmax=int(jmax), receiver_block=int(receiver_block), cell_begin=begin,
                      cell_end=end, ge2_only=bool(ge2_only))
        if max_m == 0:
            result = _fused_response_axisymmetric(**common)
        else:
            result = _fused_response(max_m=int(max_m), **common)
        # the time origin of the source
        carrier = np.exp(1j * self.omega_per_ns * source.reference_ns)
        return np.transpose(result, (1, 0, 2)) * carrier[:, None, None]
