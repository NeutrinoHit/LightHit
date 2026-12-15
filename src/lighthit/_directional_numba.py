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

===========================  ================================================  =============
symbol                       name in the code                                  unit
===========================  ================================================  =============
:math:`(\theta, \varphi)`    polar angles of :math:`\hat r` in the             rad
                             source frame
:math:`j,\ \tau`             interval of the grid and offset                   1
                             :math:`\tau = \ln r - \ln r_j`
:math:`c^{(p)}`              spline coefficient of                             1
                             :math:`\tau^{3-p}`, :math:`p = 0..3`
:math:`E^\ell_{\nu m}`       real rotation rows                                1
                             (``rotation_rows``; ``erow`` in
                             :func:`real_rotation_rows_into`)
:math:`\hat a`               OM axis in the frame of                           1
                             :math:`\hat r` (``a1, a2, a3``)
:math:`s(r)`                 :math:`e^{-\mu_a r}/(4\pi r^2)`,                  1/m\ :sup:`2`
                             spreading and absorption
                             (``scale_phase`` without the phase);
                             equal to
                             :func:`lighthit.directional.reference_amplitude`
:math:`L_s`                  source degree (``source_degree``)                 1
:math:`L_A`                  acceptance degree                                 1
                             (``acceptance_degree``)
:math:`M`                    azimuthal degree of the source                    1
                             (``azimuthal_degree``)
order index                  last axis of the result: 0 is order 1             1
                             (:data:`ORDER_1`), 1 is order
                             :math:`\ge 2` (:data:`ORDER_GE2`)
===========================  ================================================  =============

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
4. **Rotation**: (4a) :func:`wigner_d_into` fills
   :math:`d^\ell_{m\nu}(\theta)` for all :math:`\ell` before the loop over
   :math:`\ell`; (4b) inside the loop :func:`real_rotation_rows_into` forms
   the rows :math:`E^\ell_{\nu m}` of
   :func:`lighthit.rotation.rotation_rows_explicit`, and the source channels
   in the frame of :math:`\hat r` are
   :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}`
   (:func:`source_channel` reads :math:`S_{\ell m}`).
5. **Table at** :math:`r` (:func:`radial_interval`): in the interval
   :math:`[\ln r_j, \ln r_{j+1}]` with :math:`\tau = \ln r - \ln r_j`,
   :math:`t\,e^{-i\omega r/v}/s = ((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}`
   (:func:`radial_table_value`), multiplied back by
   :math:`s(r)\, e^{i\omega r/v}` (:func:`scale_and_phase_into`). For a
   table with ``radial_phase = "none"`` the spline is of :math:`t/s` and only
   :math:`s(r)` is multiplied back.
6. **Sum** :math:`(*)`: (6a) for every :math:`\ell`,
   :math:`\sum_\lambda \alpha_\lambda t_{\ell\lambda|\nu|} Y_{\lambda\nu}(\hat a)`
   for every :math:`\nu`; (6b) its contraction with :math:`S'_{\ell\nu}`,
   summed over :math:`\ell`.

The source time origin :math:`e^{i\omega t_{ref}}` is applied last
(:func:`with_time_origin`). A source of azimuthal degree 0 (axisymmetric about
its axis) needs only the column :math:`m = 0` of the rows; it has its own
kernel.

:meth:`PreparedDirectionalKernel.apply` is the table of contents of the whole
call: it checks the frequency grid and the receivers
(:meth:`~PreparedDirectionalKernel.check_arguments`), reads the source fields
(:func:`source_fields`), moves cells and OMs into the source frame
(:func:`to_source_frame`), fixes the window of cells of every OM
(:func:`cell_windows`), refuses radii outside the table
(:meth:`~PreparedDirectionalKernel.check_radii`), runs steps 2-6 in the fused
kernel and applies the time origin.

The scattered orders are the last axis of the result: index
:data:`ORDER_1` is order 1, index :data:`ORDER_GE2` is order :math:`\ge 2`.

``tests/test_directional_numba.py`` checks the kernel against
:func:`lighthit.directional.directional_response` and the helpers against
their numpy twins (:func:`lighthit.rotation.wigner_small_d`,
:func:`lighthit.axial_source.real_spherical_harmonics`).
"""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma
from typing import TYPE_CHECKING, NamedTuple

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
           "pair_geometry", "axis_in_pair_frame", "radial_interval", "scale_and_phase_into",
           "radial_table_value", "source_channel", "packed_degree_starts", "source_fields",
           "to_source_frame", "cell_windows", "with_time_origin", "first_order_index",
           "PairGeometry", "AxisInPairFrame", "RadialInterval", "LegendreRecurrence",
           "RecurrenceTables", "SourceFields", "SourceFrameGeometry", "CellWindows",
           "ORDER_1", "ORDER_GE2", "N_ORDERS", "RECEIVER_BLOCK"]

#: Index of scattering order 1 on the last axis of the result and of the
#: spline coefficients.
ORDER_1 = 0
#: Index of scattering order :math:`\ge 2` on that axis.
ORDER_GE2 = 1
#: Number of scattering orders kept on that axis.
N_ORDERS = 2

#: OMs per parallel task of :meth:`PreparedDirectionalKernel.apply`. The
#: choice is not timing-critical: at 64 OMs and 64 cells three runs gave
#: 1.84-2.29 ms for 1 OM per task, 1.83-1.95 ms for 2, 1.81-1.88 ms for 4
#: and 1.84-2.13 ms for 8 (``scripts/time_directional.py`` step 3, loaded
#: 14-core Mac, 2026-12-12).
RECEIVER_BLOCK = 4


class PairGeometry(NamedTuple):
    """Geometry of one (cell, OM) pair: :math:`r` and the polar angles of :math:`\\hat r`."""
    radius_m: float
    cos_theta: float
    sin_theta: float
    cos_phi: float
    sin_phi: float


class AxisInPairFrame(NamedTuple):
    """Components :math:`(a_1, a_2, a_3)` of the OM axis along :math:`\\hat e_1, \\hat e_2, \\hat e_3 = \\hat r`."""
    a1: float
    a2: float
    a3: float


class RadialInterval(NamedTuple):
    """Interval :math:`j` of the radial spline and the offset :math:`\\tau = \\ln r - \\ln r_j`."""
    interval: int
    offset: float


class LegendreRecurrence(NamedTuple):
    """The coefficients :math:`a_{\\ell m}, b_{\\ell m}` of the recurrence of :math:`\\bar P_{\\ell m}` in :math:`\\ell`."""
    a_lm: float
    b_lm: float


class RecurrenceTables(NamedTuple):
    """Tables of :math:`a_{\\ell m}` and :math:`b_{\\ell m}`, both of shape :math:`(L + 1, M + 1)`."""
    recurrence_a: np.ndarray
    recurrence_b: np.ndarray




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
def _start_value(j, m, nu, half_cos, half_sin, start_norm, jmax):
    r""":math:`d^j_{m\nu}(\theta)` at :math:`j = \max(|m|, |\nu|)`, the start of the recurrence in :math:`\ell`.

    The value in closed form is that of
    :func:`lighthit.rotation.wigner_start_value`, with the norm read from the
    table of :func:`wigner_start_norms`:

    .. math::
        d^j_{j\nu}(\theta) = \sqrt{\binom{2j}{j+\nu}}\,
        \cos^{j+\nu}\tfrac\theta2\, \big(-\sin\tfrac\theta2\big)^{j-\nu}.

    A pair :math:`(m, \nu)` with :math:`\max(|m|, |\nu|) = j` is brought to
    the form :math:`m = j` by two symmetries of :math:`d`, each with its sign:

    1. if :math:`|\nu| = j` and :math:`|m| \ne j`, swap the indices,
       :math:`d^j_{m\nu} = (-1)^{m-\nu} d^j_{\nu m}`;
    2. if :math:`m = -j`, reflect both,
       :math:`d^j_{-j,\nu} = (-1)^{j+\nu} d^j_{j,-\nu}`.
    """
    sign = 1.0
    if abs(nu) == j and abs(m) != j:
        m, nu = nu, m
        sign *= parity(m - nu)
    if m == -j:
        m = j
        nu = -nu
        sign *= parity(j + nu)
    return (sign * start_norm[j, nu + jmax]
            * half_cos ** (j + nu) * (-half_sin) ** (j - nu))


@njit(cache=True, nogil=True)
def wigner_d_into(degree: int, max_out: int, max_in: int, cosine: float, start_norm: np.ndarray,
                  jmax: int, out: np.ndarray) -> None:
    r"""Fill ``out[l, nu + max_out, m]`` with :math:`d^\ell_{m\nu}(\theta)`, :math:`0 \le m \le` ``max_in`` (step 4a).

    The recurrence in :math:`\ell` of :func:`lighthit.rotation.wigner_small_d`,
    from the start value :math:`d^j_{m\nu}` at :math:`j = \max(|m|, |\nu|)`
    (:func:`_start_value`):

    .. math::
        \ell\sqrt{((\ell+1)^2 - m^2)((\ell+1)^2 - \nu^2)}\; d^{\ell+1}_{m\nu}
        = (2\ell+1)\big(\ell(\ell+1)\cos\theta - m\nu\big)\, d^\ell_{m\nu}
        - (\ell+1)\sqrt{(\ell^2 - m^2)(\ell^2 - \nu^2)}\; d^{\ell-1}_{m\nu} .

    At :math:`\ell = 0` (only :math:`m = \nu = 0`) the left side has the
    factor :math:`\ell = 0`; the formula is replaced by
    :math:`d^1_{00} = \cos\theta\, d^0_{00}`. The root of the lower term is
    taken as 0 where its argument is not positive. Only :math:`m \ge 0` is
    needed by :func:`real_rotation_rows_into`.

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
    For :math:`m = \nu = 0`, :math:`d^\ell_{00} = P_\ell(\cos\theta)`, so at
    :math:`\cos\theta = 1/2`: :math:`P_0 = 1`, :math:`P_1 = 1/2`,
    :math:`P_2 = (3/4 - 1)/2 = -1/8`:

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
        for m in range(max_in + 1):
            start = max(abs(nu), m)
            if start > degree:
                continue
            previous = 0.0
            current = _start_value(j=start, m=m, nu=nu, half_cos=half_cos, half_sin=half_sin,
                                   start_norm=start_norm, jmax=jmax)
            out[start, nu + max_out, m] = current
            for ell in range(start, degree):
                if ell == 0:
                    value = cosine * current
                else:
                    lower = (ell * ell - m * m) * (ell * ell - nu * nu)
                    lower = np.sqrt(lower) if lower > 0.0 else 0.0
                    upper = np.sqrt(((ell + 1) ** 2 - m * m) * ((ell + 1) ** 2 - nu * nu))
                    value = (((2 * ell + 1) * (ell * (ell + 1) * cosine - m * nu) * current
                              - (ell + 1) * lower * previous) / (ell * upper))
                previous = current
                current = value
                out[ell + 1, nu + max_out, m] = current


@njit(cache=True, nogil=True, inline="always")
def legendre_recurrence_coefficients(ell: int, m: int) -> LegendreRecurrence:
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
    LegendreRecurrence
        ``a_lm``, ``b_lm``.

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
    return LegendreRecurrence(a_lm, b_lm)


@njit(cache=True, nogil=True)
def recurrence_tables(degree: int, max_m: int) -> RecurrenceTables:
    r""":math:`a_{\ell m}, b_{\ell m}` of :func:`legendre_recurrence_coefficients` for :math:`m \le M`, :math:`m + 2 \le \ell \le L`.

    Parameters
    ----------
    degree, max_m : int
        :math:`L` and :math:`M \le L`.

    Returns
    -------
    RecurrenceTables
        ``recurrence_a``, ``recurrence_b``: (L + 1, M + 1) arrays, zero for
        :math:`\ell < m + 2`.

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
    return RecurrenceTables(recurrence_a, recurrence_b)


# Hot loop: called once per direction. In a Numba loop over 20000 directions
# at L = 32, M = 4 it takes 3.7 ms with the tables of recurrence_tables and
# 6.0 ms with the coefficients computed on the way; the outputs are equal to
# the bit (on a loaded 14-core Mac, 2026-12-12; the loop was timed by hand, no
# script in ``scripts/`` reproduces it).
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
    return real_harmonics_kept_into(x=x, y=y, z=z, degree=degree, max_m=degree, out=out)


@njit(cache=True, nogil=True, inline="always")
def real_rotation_rows_into(erow: np.ndarray, wigner: np.ndarray, ell: int, max_out: int, max_m: int,
                            cosines: np.ndarray, sines: np.ndarray) -> None:
    r"""The rows :math:`E^\ell_{\nu m}` of one degree in real arithmetic, into ``erow[nu + max_out, m + max_m]`` (step 4b).

    The formulas of :func:`lighthit.rotation.rotation_rows_explicit`, from
    the Wigner table of :func:`wigner_d_into` and
    :math:`\cos n\varphi`, :math:`\sin n\varphi`. With
    :math:`d_{ab} = d^\ell_{ab}(\theta)` and :math:`p, n > 0`:

    .. math::
        E_{0,0} = d_{00}, \quad
        E_{0,\pm n} = \sqrt2\,(-1)^n d_{n0}\,\{\cos n\varphi,\ \sin n\varphi\}, \quad
        E_{+p,0} = \sqrt2\,(-1)^p d_{0p}, \quad E_{-p,0} = 0,

    with the combinations of the two Wigner entries that pair :math:`\pm p`

    .. math::
        C_{pn} = (-1)^n \big((-1)^p d_{np} + d_{n,-p}\big), \qquad
        S_{pn} = (-1)^n \big((-1)^p d_{np} - d_{n,-p}\big),

    named ``even_combination`` and ``odd_combination`` in the code, and

    .. math::
        E_{+p,+n} = C_{pn}\cos n\varphi, \quad E_{+p,-n} = C_{pn}\sin n\varphi, \quad
        E_{-p,+n} = -S_{pn}\sin n\varphi, \quad E_{-p,-n} = S_{pn}\cos n\varphi .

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
    n_largest = min(ell, max_m)
    p_largest = min(ell, max_out)
    for n in range(1, n_largest + 1):
        base = root2 * parity(n) * wigner[ell, max_out, n]
        erow[max_out, max_m + n] = base * cosines[n]
        erow[max_out, max_m - n] = base * sines[n]
    for p in range(1, p_largest + 1):
        erow[max_out + p, max_m] = root2 * parity(p) * wigner[ell, max_out + p, 0]
        for n in range(1, n_largest + 1):
            cross = parity(p) * wigner[ell, max_out + p, n]
            straight = wigner[ell, max_out - p, n]
            even_combination = parity(n) * (cross + straight)
            odd_combination = parity(n) * (cross - straight)
            erow[max_out + p, max_m + n] = even_combination * cosines[n]
            erow[max_out + p, max_m - n] = even_combination * sines[n]
            erow[max_out - p, max_m + n] = -odd_combination * sines[n]
            erow[max_out - p, max_m - n] = odd_combination * cosines[n]


# ---------------------------------------------------------------------------
# Geometry and the radial spline (steps 2, 3, 5)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def pair_geometry(dx: float, dy: float, dz: float) -> PairGeometry:
    r""":math:`r`, :math:`\cos\theta`, :math:`\sin\theta`, :math:`\cos\varphi`, :math:`\sin\varphi` of :math:`\mathbf r = (d_x, d_y, d_z)` (step 2).

    On the polar axis :math:`\varphi = 0`. :math:`\cos\theta = d_z/r` is
    clipped to :math:`[-1, 1]` against rounding. The zero vector has no
    direction: it raises ``ZeroDivisionError``; the callers keep :math:`r`
    inside the radial grid of the table.

    Parameters
    ----------
    dx, dy, dz : float
        :math:`\mathbf r` in the source frame, m.

    Returns
    -------
    PairGeometry
        ``(radius_m, cos_theta, sin_theta, cos_phi, sin_phi)``.

    Example
    -------
    The vector :math:`(0, 3, 4)` has :math:`r = 5`, :math:`\cos\theta = 4/5`,
    :math:`\sin\theta = 3/5` and points along :math:`+y`:

    >>> pair_geometry(0.0, 3.0, 4.0)
    PairGeometry(radius_m=5.0, cos_theta=0.8, sin_theta=0.6, cos_phi=0.0, sin_phi=1.0)
    """
    radius = np.sqrt(dx * dx + dy * dy + dz * dz)
    cos_theta = dz / radius
    if cos_theta > 1.0:
        cos_theta = 1.0
    elif cos_theta < -1.0:
        cos_theta = -1.0
    transverse = np.sqrt(dx * dx + dy * dy)
    sin_theta = transverse / radius
    cos_phi = 1.0 if transverse == 0.0 else dx / transverse
    sin_phi = 0.0 if transverse == 0.0 else dy / transverse
    return PairGeometry(radius, cos_theta, sin_theta, cos_phi, sin_phi)


@njit(cache=True, nogil=True, inline="always")
def axis_in_pair_frame(lx: float, ly: float, lz: float, cosine: float, sine: float, cp: float,
                       sp: float) -> AxisInPairFrame:
    r"""The OM axis :math:`\hat n` in the frame of :math:`\hat r` (step 3).

    :math:`\hat e_1 = (\cos\theta\cos\varphi, \cos\theta\sin\varphi, -\sin\theta)`,
    :math:`\hat e_2 = (-\sin\varphi, \cos\varphi, 0)`,
    :math:`\hat e_3 = \hat r`, as
    :func:`lighthit.rotation.components_in_frame`; the result is
    :math:`a_i = \hat n\cdot\hat e_i`.

    Parameters
    ----------
    lx, ly, lz : float
        :math:`\hat n` in the source frame.
    cosine, sine, cp, sp : float
        :math:`\cos\theta`, :math:`\sin\theta`, :math:`\cos\varphi`,
        :math:`\sin\varphi` of :func:`pair_geometry`. The names are those of
        the callers that pass them by keyword.

    Returns
    -------
    AxisInPairFrame
        ``(a1, a2, a3)``.

    Example
    -------
    For :math:`\hat r = \hat x` (:math:`\theta = \pi/2`, :math:`\varphi = 0`)
    the axis :math:`\hat n = \hat x` is :math:`\hat e_3`:

    >>> axis_in_pair_frame(lx=1.0, ly=0.0, lz=0.0, cosine=0.0, sine=1.0, cp=1.0, sp=0.0)
    AxisInPairFrame(a1=0.0, a2=0.0, a3=1.0)
    """
    a1 = cosine * cp * lx + cosine * sp * ly - sine * lz
    a2 = -sp * lx + cp * ly
    a3 = sine * cp * lx + sine * sp * ly + cosine * lz
    return AxisInPairFrame(a1, a2, a3)


@njit(cache=True, nogil=True, inline="always")
def radial_interval(log_r: np.ndarray, radius: float) -> RadialInterval:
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
    RadialInterval
        ``interval``, ``offset``.

    Example
    -------
    The radius 3 m lies in the interval :math:`[2, 4]` m, with
    :math:`\tau = \ln 3 - \ln 2 = \ln 1.5 = 0.405465\ldots`:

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
    return RadialInterval(j, logr - log_r[j])


@njit(cache=True, nogil=True, inline="always")
def radial_table_value(coefficients: np.ndarray, interval: int, ell: int, pair: int, order: int,
                       w: int, tau: float) -> complex:
    r"""The spline of :math:`t\,e^{-i\omega r/v}/s` at the offset :math:`\tau` in its interval (step 5).

    .. math::
        ((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}
        = c^{(0)}\tau^3 + c^{(1)}\tau^2 + c^{(2)}\tau + c^{(3)} ,

    with :math:`c^{(p)}` read at ``coefficients[interval, ell, pair, p, order, w]``.

    Parameters
    ----------
    coefficients : (R - 1, L_s + 1, P, 4, 2, W) complex array
        :math:`c^{(p)}` of :meth:`PreparedDirectionalKernel.from_cache`.
    interval, ell, pair, order, w : int
        Interval :math:`j`, degree :math:`\ell`, pair index, scattering order
        index (:data:`ORDER_1`, :data:`ORDER_GE2`) and frequency index.
    tau : float
        :math:`\tau = \ln r - \ln r_j`.

    Returns
    -------
    complex
        The value of the spline.

    Example
    -------
    The coefficients :math:`(1, 2, 3, 4)` at :math:`\tau = 2` give
    :math:`8 + 8 + 6 + 4 = 26`:

    >>> table = np.zeros((1, 1, 1, 4, 2, 1), complex)
    >>> table[0, 0, 0, :, ORDER_1, 0] = [1, 2, 3, 4]
    >>> radial_table_value(table, 0, 0, 0, ORDER_1, 0, 2.0)
    (26+0j)
    """
    c0 = coefficients[interval, ell, pair, 0, order, w]
    c1 = coefficients[interval, ell, pair, 1, order, w]
    c2 = coefficients[interval, ell, pair, 2, order, w]
    c3 = coefficients[interval, ell, pair, 3, order, w]
    return ((c0 * tau + c1) * tau + c2) * tau + c3


@njit(cache=True, nogil=True, inline="always")
def scale_and_phase_into(scale_phase: np.ndarray, radius_m: float, absorption_per_m: float,
                         speed_m_per_ns: float, omega_per_ns: np.ndarray, flight: bool) -> None:
    r"""Fill ``scale_phase[w]`` with :math:`s(r)\,e^{i\omega_w r/v}` (without the phase unless ``flight``) (step 5).

    .. math::
        s(r) = \frac{e^{-\mu_a r}}{4\pi r^2} ,

    the spreading and absorption that
    :func:`lighthit.directional.reference_amplitude` divides out of the table
    before the spline is fitted (``from_cache``). This function multiplies it
    back, so the two must stay the same formula; a test compares them.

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
    At :math:`r = 1` m without absorption, :math:`s = 1/(4\pi)`; with
    :math:`\omega r/v = \pi` the phase is :math:`-1`:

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


@njit(cache=True, nogil=True, inline="always")
def source_channel(channels: np.ndarray, second_channels: np.ndarray, first_scale: float,
                   second_scale: float, cell: int, column: int, w: int) -> complex:
    r"""The source channel :math:`S_{\ell m}` of one cell and frequency, of one or of two fields (steps 4b, 6).

    The source is ``first_scale`` :math:`S_1 -` ``second_scale`` :math:`S_2`;
    for ``second_scale == 0`` the second field is not read.

    Parameters
    ----------
    channels, second_channels : (C, kept, W) complex arrays
        The packed channels of the two fields.
    first_scale, second_scale : float
        The weights of the two fields.
    cell, column, w : int
        Cell, packed channel and frequency index.

    Returns
    -------
    complex
        :math:`S_{\ell m}` of the combined source.

    Example
    -------
    :math:`2 \cdot 3 - 0.5 \cdot 4 = 4`:

    >>> one, two = np.full((1, 1, 1), 3 + 0j), np.full((1, 1, 1), 4 + 0j)
    >>> source_channel(one, two, 2.0, 0.5, 0, 0, 0), source_channel(one, two, 2.0, 0.0, 0, 0, 0)
    ((4+0j), (6+0j))
    """
    if second_scale == 0.0:
        return first_scale * channels[cell, column, w]
    return (first_scale * channels[cell, column, w]
            - second_scale * second_channels[cell, column, w])


@njit(cache=True, nogil=True, inline="always")
def first_order_index(ge2_only: bool) -> int:
    """The first scattering order to compute: :data:`ORDER_GE2` if ``ge2_only``, else :data:`ORDER_1`.

    Parameters
    ----------
    ge2_only : bool
        Compute only order :math:`\\ge 2`.

    Returns
    -------
    int
        Index of the first order on the last axis of the result.

    Example
    -------
    >>> first_order_index(True), first_order_index(False)
    (1, 0)
    """
    return ORDER_GE2 if ge2_only else ORDER_1


# ---------------------------------------------------------------------------
# The fused kernels (steps 2-6)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def _fused_response_axisymmetric(points, receivers, looks, channels, second_channels,
                                 first_scale, second_scale, starts, source_degree,
                                 acceptance_degree, alpha, pair_lambda, pair_mu, log_r,
                                 coefficients, absorption_per_m, speed_m_per_ns, omega_per_ns,
                                 flight, start_norm, jmax, receiver_block, cell_begin, cell_end,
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
    source_degree : int
        :math:`L_s`.
    acceptance_degree : int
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
        Both scattered orders (last axis: :data:`ORDER_1`, :data:`ORDER_GE2`),
        photons per m\ :sup:`2`, before the time origin of the source.

    Example
    -------
    Called by :meth:`PreparedDirectionalKernel.apply`; see its example.
    """
    n_frequencies = len(omega_per_ns)
    n_receivers = receivers.shape[0]
    n_pairs = len(pair_lambda)
    first_order = first_order_index(ge2_only)
    result = np.zeros((n_receivers, n_frequencies, N_ORDERS), np.complex128)
    n_groups = (n_receivers + receiver_block - 1) // receiver_block
    width = 2 * acceptance_degree + 1
    root2 = np.sqrt(2.0)
    for group in prange(n_groups):
        group_begin = group * receiver_block
        group_size = min(receiver_block, n_receivers - group_begin)
        wigner = np.empty((source_degree + 1, width, 1), np.float64)
        detector = np.empty((acceptance_degree + 1) * (acceptance_degree + 1), np.float64)
        scale_phase = np.empty(n_frequencies, np.complex128)
        radial_sum = np.empty((n_frequencies, N_ORDERS), np.complex128)
        for offset in range(group_size):
            receiver = group_begin + offset
            for cell in range(cell_begin[receiver], cell_end[receiver]):
                # 2. geometry of the pair
                pair = pair_geometry(
                    receivers[receiver, 0] - points[cell, 0],
                    receivers[receiver, 1] - points[cell, 1],
                    receivers[receiver, 2] - points[cell, 2])
                # 3. Y_(lam mu) of the OM axis in the frame of r-hat
                axis = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                          lz=looks[receiver, 2], cosine=pair.cos_theta,
                                          sine=pair.sin_theta, cp=pair.cos_phi, sp=pair.sin_phi)
                real_harmonics_full_into(x=axis.a1, y=axis.a2, z=axis.a3,
                                         degree=acceptance_degree, out=detector)
                # 4a. d^l_(0 nu)(theta)
                wigner_d_into(degree=source_degree, max_out=acceptance_degree, max_in=0,
                              cosine=pair.cos_theta, start_norm=start_norm, jmax=jmax, out=wigner)
                # 5. spline interval, s(r) and the flight phase
                spline = radial_interval(log_r=log_r, radius=pair.radius_m)
                scale_and_phase_into(scale_phase=scale_phase, radius_m=pair.radius_m,
                                     absorption_per_m=absorption_per_m,
                                     speed_m_per_ns=speed_m_per_ns, omega_per_ns=omega_per_ns,
                                     flight=flight)

                # 6. sum over l of S_l0 sum_(lam, mu) E^l_(mu 0) alpha_lam t_(l lam |mu|) Y_(lam mu)
                for ell in range(source_degree + 1):
                    source_column = starts[ell]
                    for w in range(n_frequencies):
                        radial_sum[w, ORDER_1] = 0.0
                        radial_sum[w, ORDER_GE2] = 0.0
                    # 6a. sum over (lam, mu) of the table values
                    for p in range(n_pairs):
                        lam = pair_lambda[p]
                        mu = pair_mu[p]
                        if mu > min(ell, acceptance_degree):
                            continue
                        if mu == 0:
                            rotation = wigner[ell, acceptance_degree, 0]
                        else:
                            rotation = (root2 * parity(mu)
                                        * wigner[ell, acceptance_degree + mu, 0])
                        if rotation == 0.0:
                            continue
                        detector_column = lam * lam + lam + mu
                        weight = alpha[lam] * detector[detector_column] * rotation
                        if weight == 0.0:
                            continue
                        for order in range(first_order, N_ORDERS):
                            for w in range(n_frequencies):
                                radial = radial_table_value(coefficients, spline.interval, ell,
                                                            p, order, w, spline.offset)
                                radial_sum[w, order] += weight * radial
                    # 6b. times S_l0 s(r) e^(i omega r / v), summed over l
                    for w in range(n_frequencies):
                        value = source_channel(channels, second_channels, first_scale,
                                               second_scale, cell, source_column, w)
                        value *= scale_phase[w]
                        for order in range(first_order, N_ORDERS):
                            result[receiver, w, order] += value * radial_sum[w, order]
    return result


@njit(cache=True, nogil=True, parallel=True)
def _fused_response(points, receivers, looks, channels, second_channels,
                    first_scale, second_scale, starts, source_degree, azimuthal_degree,
                    acceptance_degree, alpha, pair_lambda, pair_mu, log_r, coefficients,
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
    source_degree : int
        :math:`L_s`.
    azimuthal_degree : int
        Azimuthal degree :math:`M` of the source, at most :math:`L_s`.
    acceptance_degree : int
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
        Both scattered orders (last axis: :data:`ORDER_1`, :data:`ORDER_GE2`),
        photons per m\ :sup:`2`, before the time origin of the source.

    Example
    -------
    Called by :meth:`PreparedDirectionalKernel.apply`; see its example.
    """
    n_frequencies = len(omega_per_ns)
    n_receivers = receivers.shape[0]
    n_pairs = len(pair_lambda)
    first_order = first_order_index(ge2_only)
    width = 2 * acceptance_degree + 1
    result = np.zeros((n_receivers, n_frequencies, N_ORDERS), np.complex128)
    n_groups = (n_receivers + receiver_block - 1) // receiver_block
    for group in prange(n_groups):
        group_begin = group * receiver_block
        group_size = min(receiver_block, n_receivers - group_begin)
        wigner = np.empty((source_degree + 1, width, azimuthal_degree + 1), np.float64)
        detector = np.empty((acceptance_degree + 1) * (acceptance_degree + 1), np.float64)
        rotation_rows = np.empty((width, 2 * azimuthal_degree + 1), np.float64)
        rotated = np.empty((width, n_frequencies), np.complex128)
        channel_sum = np.empty((width, n_frequencies, N_ORDERS), np.complex128)
        cosines = np.empty(azimuthal_degree + 1, np.float64)
        sines = np.empty(azimuthal_degree + 1, np.float64)
        scale_phase = np.empty(n_frequencies, np.complex128)
        for offset in range(group_size):
            receiver = group_begin + offset
            for cell in range(cell_begin[receiver], cell_end[receiver]):
                # 2. geometry of the pair; cos n phi, sin n phi for the rows
                dx = receivers[receiver, 0] - points[cell, 0]
                dy = receivers[receiver, 1] - points[cell, 1]
                dz = receivers[receiver, 2] - points[cell, 2]
                pair = pair_geometry(dx, dy, dz)
                phi = np.arctan2(dy, dx)
                for n in range(azimuthal_degree + 1):
                    cosines[n] = np.cos(n * phi)
                    sines[n] = np.sin(n * phi)
                # 3. Y_(lam mu) of the OM axis in the frame of r-hat
                axis = axis_in_pair_frame(lx=looks[receiver, 0], ly=looks[receiver, 1],
                                          lz=looks[receiver, 2], cosine=pair.cos_theta,
                                          sine=pair.sin_theta, cp=pair.cos_phi, sp=pair.sin_phi)
                real_harmonics_full_into(x=axis.a1, y=axis.a2, z=axis.a3,
                                         degree=acceptance_degree, out=detector)
                # 4a. d^l_(m nu)(theta)
                wigner_d_into(degree=source_degree, max_out=acceptance_degree,
                              max_in=azimuthal_degree, cosine=pair.cos_theta,
                              start_norm=start_norm, jmax=jmax, out=wigner)
                # 5. spline interval, s(r) and the flight phase
                spline = radial_interval(log_r=log_r, radius=pair.radius_m)
                scale_and_phase_into(scale_phase=scale_phase, radius_m=pair.radius_m,
                                     absorption_per_m=absorption_per_m,
                                     speed_m_per_ns=speed_m_per_ns, omega_per_ns=omega_per_ns,
                                     flight=flight)
                for ell in range(source_degree + 1):
                    # 4b. rows E^l and the channels S'_(l nu) = sum_m E^l_(nu m) S_(l m)
                    real_rotation_rows_into(erow=rotation_rows, wigner=wigner, ell=ell,
                                            max_out=acceptance_degree, max_m=azimuthal_degree,
                                            cosines=cosines, sines=sines)
                    m_kept = min(ell, azimuthal_degree)
                    centre = starts[ell] + min(ell, azimuthal_degree)
                    for a in range(width):
                        for w in range(n_frequencies):
                            rotated[a, w] = 0.0
                    for a in range(acceptance_degree - min(ell, acceptance_degree),
                                   acceptance_degree + min(ell, acceptance_degree) + 1):
                        for b in range(azimuthal_degree - m_kept, azimuthal_degree + m_kept + 1):
                            factor = rotation_rows[a, b]
                            if factor == 0.0:
                                continue
                            column = centre + (b - azimuthal_degree)
                            for w in range(n_frequencies):
                                value = source_channel(channels, second_channels, first_scale,
                                                       second_scale, cell, column, w)
                                rotated[a, w] += factor * value
                    # 6a. sum over lam of alpha_lam t_(l lam |nu|)(r) Y_(lam nu)
                    for a in range(width):
                        for w in range(n_frequencies):
                            channel_sum[a, w, ORDER_1] = 0.0
                            channel_sum[a, w, ORDER_GE2] = 0.0
                    for p in range(n_pairs):
                        lam = pair_lambda[p]
                        mu_pair = pair_mu[p]
                        if mu_pair > min(ell, acceptance_degree):
                            continue
                        detector_centre = lam * lam + lam
                        positive = alpha[lam] * detector[detector_centre + mu_pair]
                        negative = (alpha[lam] * detector[detector_centre - mu_pair]
                                    if mu_pair else 0.0)
                        if positive == 0.0 and negative == 0.0:
                            continue
                        for order in range(first_order, N_ORDERS):
                            for w in range(n_frequencies):
                                radial = radial_table_value(coefficients, spline.interval, ell,
                                                            p, order, w, spline.offset)
                                if negative != 0.0:
                                    channel_sum[acceptance_degree - mu_pair, w, order] += (
                                        negative * radial)
                                if positive != 0.0:
                                    channel_sum[acceptance_degree + mu_pair, w, order] += (
                                        positive * radial)
                    # 6b. contract over nu, times s(r) e^(i omega r / v)
                    for a in range(width):
                        for w in range(n_frequencies):
                            value = rotated[a, w]
                            if value == 0.0:
                                continue
                            phase = scale_phase[w]
                            for order in range(first_order, N_ORDERS):
                                result[receiver, w, order] += value * channel_sum[a, w, order] * phase
    return result


# ---------------------------------------------------------------------------
# The arguments of apply: named helpers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SourceFields:
    """The packed channels of the source, and of an optional second field, with their weights.

    Attributes
    ----------
    channels : (C, kept, W) complex128 array
        :math:`S_{\\ell m}` of the first field.
    second_channels : (C, kept, W) complex128 array
        The second field; the first one again when there is none.
    first_scale, second_scale : float
        The source is ``first_scale`` :math:`S_1 -` ``second_scale`` :math:`S_2`.
    """
    channels: np.ndarray
    second_channels: np.ndarray
    first_scale: float
    second_scale: float


@dataclass(frozen=True)
class SourceFrameGeometry:
    """Cells, OM centres and OM axes in the frame of the source.

    Attributes
    ----------
    points : (C, 3) array
        Cell centres, m.
    receivers : (D, 3) array
        OM centres, m.
    looks : (D, 3) array
        OM axes, unit vectors.
    """
    points: np.ndarray
    receivers: np.ndarray
    looks: np.ndarray


@dataclass(frozen=True)
class CellWindows:
    """The cells ``begin[i]:end[i]`` that the OM ``i`` counts light from.

    Attributes
    ----------
    begin, end : (D,) int64 arrays
        First cell and one past the last cell of every OM.
    """
    begin: np.ndarray
    end: np.ndarray


def packed_degree_starts(degree: int, azimuthal_degree: int) -> np.ndarray:
    r"""The first packed channel of every degree, :math:`s_\ell = \sum_{\ell' < \ell} (2\min(\ell', M) + 1)`.

    Parameters
    ----------
    degree : int
        :math:`L_s` of the source.
    azimuthal_degree : int
        :math:`M` of the source.

    Returns
    -------
    (degree + 2,) int64 array
        :math:`s_0, \ldots, s_{L_s+1}`; the last one is the number of channels.

    Example
    -------
    With :math:`M = 1` the degrees 0, 1, 2 have 1, 3, 3 channels:

    >>> packed_degree_starts(degree=2, azimuthal_degree=1).tolist()
    [0, 1, 4, 7]
    """
    starts = [0]
    for ell in range(degree + 1):
        starts.append(starts[-1] + 2 * min(ell, azimuthal_degree) + 1)
    return np.asarray(starts, np.int64)


def source_fields(source: "AxialSource", second_source: "AxialSource | None",
                  first_scale: float, second_scale: float, n_frequencies: int) -> SourceFields:
    """The channels of one source, or of two fields of the same cells, with their weights.

    Parameters
    ----------
    source : AxialSource
        The first field.
    second_source : AxialSource, optional
        A second field on the same cells, channels and time origin.
    first_scale, second_scale : float
        Weights of the two fields; without ``second_source`` they must be 1
        and 0.
    n_frequencies : int
        Number of frequencies :math:`W` of the kernel.

    Returns
    -------
    SourceFields

    Raises
    ------
    ValueError
        If the channels are not complex128 ``(cell, channel, frequency)`` with
        ``n_frequencies`` frequencies, if scales are given without a second
        source, if the two fields differ in cells, channels or time origin,
        or if a scale is not finite.
    """
    data = np.ascontiguousarray(source.channels)
    if data.dtype != np.complex128 or data.ndim != 3 or data.shape[2] != n_frequencies:
        raise ValueError(
            f"source channels must be complex128 (cell, channel, frequency) with "
            f"{n_frequencies} frequencies, got dtype {data.dtype} and shape {data.shape}")
    if second_source is None:
        if second_scale != 0.0 or first_scale != 1.0:
            raise ValueError(f"field scales (first {first_scale}, second {second_scale}) "
                             f"require a second source")
        second_data = data
    else:
        second_data = np.ascontiguousarray(second_source.channels)
        if (second_data.shape != data.shape
                or second_source.reference_ns != source.reference_ns
                or not np.array_equal(second_source.kept, source.kept)
                or not np.array_equal(second_source.points_m(), source.points_m())):
            raise ValueError("two source fields must share cells, channels and time origin")
        if not np.isfinite(first_scale) or not np.isfinite(second_scale):
            raise ValueError(f"source field scales must be finite, got {first_scale} "
                             f"and {second_scale}")
    return SourceFields(channels=data, second_channels=second_data,
                        first_scale=float(first_scale), second_scale=float(second_scale))


def to_source_frame(source: "AxialSource", receivers_m: np.ndarray,
                    look_directions: np.ndarray) -> SourceFrameGeometry:
    """Cells, OM centres and OM axes rotated into the frame of the source.

    Parameters
    ----------
    source : AxialSource
        Provides the cells and the frame (centre and axes).
    receivers_m : (D, 3) array
        OM centres, m, in the frame of the detector.
    look_directions : (D, 3) array
        OM axes, unit vectors, in the frame of the detector.

    Returns
    -------
    SourceFrameGeometry
        C-contiguous arrays; points and centres are measured from the centre
        of the source, axes are only rotated.
    """
    points = np.asarray(source.points_m(), float)
    centre = np.asarray(source.frame.centre_m, float)
    return SourceFrameGeometry(
        points=np.ascontiguousarray(source.frame.rotate(points - centre)),
        receivers=np.ascontiguousarray(source.frame.rotate(receivers_m - centre)),
        looks=np.ascontiguousarray(source.frame.rotate(look_directions)))


def cell_windows(cell_begin: ArrayLike | None, cell_end: ArrayLike | None, n_receivers: int,
                 n_cells: int) -> CellWindows:
    """The window of cells of every OM; all cells by default.

    Parameters
    ----------
    cell_begin, cell_end : (D,) int arrays, optional
        Window of cells ``begin[i]:end[i]`` of the OM ``i``; both or neither.
    n_receivers : int
        :math:`D`.
    n_cells : int
        :math:`C`, the number of cells of the source.

    Returns
    -------
    CellWindows

    Raises
    ------
    ValueError
        If only one of the two is given, if the shapes are not
        ``(n_receivers,)``, or if a window is not inside ``0 <= begin <= end <= n_cells``.

    Example
    -------
    >>> windows = cell_windows(None, None, n_receivers=2, n_cells=5)
    >>> windows.begin.tolist(), windows.end.tolist()
    ([0, 0], [5, 5])
    """
    if (cell_begin is None) != (cell_end is None):
        raise ValueError("cell_begin and cell_end must be provided together")
    if cell_begin is None:
        return CellWindows(begin=np.zeros(n_receivers, dtype=np.int64),
                           end=np.full(n_receivers, n_cells, dtype=np.int64))
    begin = np.ascontiguousarray(cell_begin, dtype=np.int64)
    end = np.ascontiguousarray(cell_end, dtype=np.int64)
    if begin.shape != (n_receivers,) or end.shape != (n_receivers,):
        raise ValueError(f"cell windows must contain one pair per receiver ({n_receivers}), "
                         f"got shapes {begin.shape} and {end.shape}")
    if np.any(begin < 0) or np.any(end < begin) or np.any(end > n_cells):
        raise ValueError(f"source-cell windows must satisfy 0 <= begin <= end <= {n_cells}")
    return CellWindows(begin=begin, end=end)


def with_time_origin(result: np.ndarray, omega_per_ns: np.ndarray, reference_ns: float) -> np.ndarray:
    r"""Move the response to the time origin of the source, :math:`e^{i\omega t_{ref}}`, and put frequency first.

    Parameters
    ----------
    result : (D, W, 2) complex array
        Output of the fused kernel.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    reference_ns : float
        :math:`t_{ref}`, ns, the time origin of the source.

    Returns
    -------
    (W, D, 2) complex array
        ``result`` transposed, times :math:`e^{i\omega t_{ref}}`.

    Example
    -------
    A quarter period of delay, :math:`\omega t_{ref} = \pi/2`, turns 1 into
    :math:`i`:

    >>> out = with_time_origin(np.ones((1, 1, 2), complex), np.array([np.pi / 2]), 1.0)
    >>> out.shape, out[0, 0].round(12).tolist()
    ((1, 1, 2), [1j, 1j])
    """
    carrier = np.exp(1j * omega_per_ns * reference_ns)
    return np.transpose(result, (1, 0, 2)) * carrier[:, None, None]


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

        The table :math:`t_{\ell\lambda|\nu|}(r)` is divided by :math:`s(r)`
        (:func:`lighthit.directional.reference_amplitude`) and, for a table
        with ``radial_phase = "flight"``, by :math:`e^{i\omega r/v}`; a cubic
        spline in :math:`\ln r` of the result gives the coefficients
        :math:`c^{(p)}` of :func:`radial_table_value`.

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
            raise ValueError(f"degree must be an integer in 0..{cache.degree} (the cache), "
                             f"got {degree}")
        phase = cache.radial_phase
        if phase not in ("none", "flight"):
            raise ValueError(f"radial_phase must be 'none' or 'flight', got {phase!r}")
        omega_grid_per_ns = np.asarray(cache.grid.omega_per_ns, float)
        frequency_index = _frequency_selection(omega_grid_per_ns, frequency_indices)
        omega = omega_grid_per_ns[frequency_index].copy()
        radii = np.asarray(cache.grid.radii_m, float)
        values = _scaled_table_values(cache, frequency_index, omega, radii, degree)
        spline = CubicSpline(np.log(radii), values, axis=1)
        # spline.c: (power, interval, frequency, degree, pair, order)
        coefficients = np.ascontiguousarray(np.transpose(spline.c, (1, 3, 4, 0, 5, 2)))
        return cls(degree=int(degree), acceptance_degree=cache.table.acceptance_degree,
                   pair_lambda=np.ascontiguousarray(cache.table.pair_lambda),
                   pair_mu=np.ascontiguousarray(cache.table.pair_mu),
                   omega_per_ns=omega, log_r=np.log(radii), coefficients=coefficients,
                   absorption_per_m=cache.medium.absorption_per_m,
                   speed_m_per_ns=cache.medium.speed_m_per_ns, radial_phase=phase)

    def check_arguments(self, source: "AxialSource", source_omega_per_ns: ArrayLike,
                        receiver_block: int) -> np.ndarray:
        """Refuse a source or a block size that does not fit the kernel.

        Parameters
        ----------
        source : AxialSource
            Its degree must be at least :attr:`degree`.
        source_omega_per_ns : (W,) array
            Must equal :attr:`omega_per_ns`.
        receiver_block : int
            OMs per parallel task, a positive integer.

        Returns
        -------
        (W,) array
            The frequencies of the source, rad/ns.

        Raises
        ------
        ValueError
            If a condition above fails.
        """
        omega = np.asarray(source_omega_per_ns, float)
        if omega.shape != self.omega_per_ns.shape or not np.array_equal(omega, self.omega_per_ns):
            raise ValueError(
                f"source and kernel frequency grids differ: "
                f"{np.array2string(omega, threshold=6)} against "
                f"{np.array2string(self.omega_per_ns, threshold=6)} rad/ns")
        if self.degree > source.degree:
            raise ValueError(f"source degree {source.degree} is below the kernel degree "
                             f"{self.degree}")
        if not isinstance(receiver_block, (int, np.integer)) or receiver_block < 1:
            raise ValueError(f"receiver_block must be a positive integer, got {receiver_block!r}")
        return omega

    def acceptance_weights(self, alpha: ArrayLike) -> np.ndarray:
        r"""The weights :math:`\alpha_\lambda` of degrees :math:`0..L_A`, as a contiguous array.

        Parameters
        ----------
        alpha : array
            :math:`\alpha_\lambda`, sr, at least :math:`L_A + 1` of them.

        Returns
        -------
        (L_A + 1,) array

        Raises
        ------
        ValueError
            If fewer than :math:`L_A + 1` weights are given.
        """
        alpha = np.asarray(alpha, float)
        if len(alpha) < self.acceptance_degree + 1:
            raise ValueError(f"alpha must cover the acceptance degree {self.acceptance_degree} "
                             f"of the cache, got {len(alpha)} weights")
        return np.ascontiguousarray(alpha[:self.acceptance_degree + 1])

    def check_radii(self, geometry: SourceFrameGeometry, windows: CellWindows) -> None:
        """Refuse a pair whose distance lies outside the radial grid of the table (no extrapolation).

        Parameters
        ----------
        geometry : SourceFrameGeometry
            Cells and OMs in the source frame.
        windows : CellWindows
            The cells of every OM.

        Raises
        ------
        ValueError
            If a distance between an OM and a cell of its window is below the
            first or above the last radius of the grid.
        """
        radial_low = np.exp(self.log_r[0])
        radial_high = np.exp(self.log_r[-1])
        for index, receiver in enumerate(geometry.receivers):
            subset = geometry.points[windows.begin[index]:windows.end[index]]
            if not len(subset):
                continue
            radius = np.linalg.norm(subset - receiver, axis=1)
            if np.any(radius < radial_low) or np.any(radius > radial_high):
                raise ValueError(
                    f"source-receiver distances {radius.min():.3g}-{radius.max():.3g} m "
                    f"are outside the table {radial_low:.3g}-{radial_high:.3g} m")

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
            Photons per m\ :sup:`2` of effective area. The last axis is the
            scattering order: ``[..., 0]`` is order 1 (:data:`ORDER_1`),
            ``[..., 1]`` is order :math:`\ge 2` (:data:`ORDER_GE2`).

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
        # arguments that fit the kernel
        omega = self.check_arguments(source, source_omega_per_ns, receiver_block)
        receivers, looks = _check_receivers(receivers_m, look_directions)
        alpha = self.acceptance_weights(alpha)
        azimuthal_degree = min(int(source.azimuthal_degree), self.degree)
        starts = packed_degree_starts(degree=source.degree,
                                      azimuthal_degree=source.azimuthal_degree)
        fields = source_fields(source, second_source, first_scale, second_scale,
                               n_frequencies=len(omega))
        # cells, OMs and axes in the source frame, and the cells of every OM
        geometry = to_source_frame(source, receivers, looks)
        windows = cell_windows(cell_begin, cell_end, n_receivers=len(receivers),
                               n_cells=len(geometry.points))
        self.check_radii(geometry, windows)
        # steps 2-6 in the fused kernel
        jmax = max(azimuthal_degree, self.acceptance_degree)
        common = dict(points=geometry.points, receivers=geometry.receivers, looks=geometry.looks,
                      channels=fields.channels, second_channels=fields.second_channels,
                      first_scale=fields.first_scale, second_scale=fields.second_scale,
                      starts=starts, source_degree=int(self.degree),
                      acceptance_degree=int(self.acceptance_degree), alpha=alpha,
                      pair_lambda=self.pair_lambda, pair_mu=self.pair_mu, log_r=self.log_r,
                      coefficients=self.coefficients, absorption_per_m=self.absorption_per_m,
                      speed_m_per_ns=self.speed_m_per_ns, omega_per_ns=self.omega_per_ns,
                      flight=self.radial_phase == "flight", start_norm=wigner_start_norms(jmax),
                      jmax=int(jmax), receiver_block=int(receiver_block),
                      cell_begin=windows.begin, cell_end=windows.end, ge2_only=bool(ge2_only))
        if azimuthal_degree == 0:
            result = _fused_response_axisymmetric(**common)
        else:
            result = _fused_response(azimuthal_degree=int(azimuthal_degree), **common)
        # the time origin of the source
        return with_time_origin(result, self.omega_per_ns, source.reference_ns)


def _frequency_selection(omega_grid_per_ns: np.ndarray,
                         frequency_indices: ArrayLike | None) -> np.ndarray:
    """Indices of the frequencies of the table kept: all, or the checked ``frequency_indices``."""
    if frequency_indices is None:
        return np.arange(len(omega_grid_per_ns))
    index = np.asarray(frequency_indices)
    if index.ndim != 1 or not len(index) or index.dtype.kind not in "iu":
        raise ValueError(f"frequency_indices must be a nonempty integer vector, got "
                         f"dtype {index.dtype} and shape {index.shape}")
    if np.any(index < 0) or np.any(index >= len(omega_grid_per_ns)):
        raise ValueError(f"frequency index out of range 0..{len(omega_grid_per_ns) - 1}")
    return index


def _scaled_table_values(cache: "DirectionalCache", frequency_index: np.ndarray,
                         omega_per_ns: np.ndarray, radii_m: np.ndarray, degree: int) -> np.ndarray:
    r"""The table :math:`t` divided by :math:`s(r)`, and by :math:`e^{i\omega r/v}` for a flight-phase table.

    Returns
    -------
    array
        :math:`t\,e^{-i\omega r/v}/s` (or :math:`t/s`) on the radial grid, the
        axis of the radii being axis 1.
    """
    scale = reference_amplitude(radii_m, cache.medium.absorption_per_m)
    if np.any(scale == 0) or not np.isfinite(scale).all():
        raise ValueError(
            f"the radial scale s(r) underflows or is not finite on {radii_m.min():.3g}-"
            f"{radii_m.max():.3g} m with absorption {cache.medium.absorption_per_m:.3g} 1/m")
    values = cache.coefficients[frequency_index][:, :, :degree + 1] / scale[None, :, None, None, None]
    if cache.radial_phase == "flight":
        values = values * flight_phase(omega_per_ns, radii_m, cache.medium.speed_m_per_ns,
                                       inverse=True)[:, :, None, None, None]
    return values


def _check_receivers(receivers_m: ArrayLike, look_directions: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """OM centres and axes as ``(D, 3)`` arrays; the axes must be unit vectors."""
    receivers = np.atleast_2d(np.asarray(receivers_m, float))
    looks = np.atleast_2d(np.asarray(look_directions, float))
    if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
        raise ValueError(f"receivers must be a nonempty (D, 3) array, got shape {receivers.shape}")
    if looks.shape != receivers.shape:
        raise ValueError(f"look_directions {looks.shape} must match receivers {receivers.shape}")
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.0, rtol=0, atol=UNIT_TOLERANCE):
        raise ValueError(f"look_directions must be unit vectors to {UNIT_TOLERANCE}")
    return receivers, looks
