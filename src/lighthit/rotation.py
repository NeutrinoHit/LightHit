r"""Rotations of real spherical harmonics: Clebsch-Gordan coefficients, Wigner :math:`d`, real rotation rows, frames.

Why
---
The directional tables (:mod:`lighthit.directional`) are built in the frame
whose polar axis is the line :math:`\hat r` from a source cell to an OM, and
the source and the OM are described in their own frames. The algebra that
couples angular momenta and turns real harmonics from one frame to another
lives here, in exact or closed form, so that both the numpy definition of the
response and the fused kernel (:mod:`lighthit._directional_numba`) test
against one formula.

Notation
--------
=============================================  =============================  ====
symbol                                         name in the code               unit
=============================================  =============================  ====
:math:`\langle j_1 m_1; j_2 m_2 | J M\rangle`  :func:`clebsch_gordan`         1
:math:`d^\ell_{\mu\nu}(\theta)`                :func:`wigner_small_d`         1
:math:`U`                                      :func:`real_basis_matrix`      1
:math:`E^\ell_{\nu\mu}`                        :func:`real_rotation_rows`     1
:math:`(\theta, \varphi)`                      ``cos_theta``, ``phi``         rad
:math:`\hat e_1, \hat e_2, \hat e_3`           :func:`components_in_frame`    1
=============================================  =============================  ====

Method
------
1. **Coupling** (:func:`clebsch_gordan`): the Racah sum in exact rational
   arithmetic.
2. **Wigner** :math:`d` (:func:`wigner_start_value`, :func:`wigner_small_d`):
   the closed form at :math:`\ell = \max(|\mu|, |\nu|)` and the three-term
   recurrence in :math:`\ell`.
3. **Real rotation rows** (:func:`real_basis_matrix`,
   :func:`real_rotation_rows`, :func:`rotation_rows_explicit`):
   :math:`E^\ell = U D^\ell(\varphi, \theta, 0)^T U^\dagger`, real.
4. **Frames** (:func:`pair_frame`, :func:`components_in_frame`): the angles
   of :math:`\mathbf r` and the components of a vector in the frame
   :math:`R_z(\varphi) R_y(\theta)`.

Conventions: real orthonormal harmonics of
:func:`lighthit.axial_source.real_spherical_harmonics`; the rows are checked
against those harmonics evaluated in both frames, and the couplings against
known values and their orthogonality (``tests/test_rotation.py``). The page
``docs/directional-tables.md`` describes where they enter.
"""
from __future__ import annotations

from fractions import Fraction
from math import exp, factorial, lgamma, log, sqrt
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .angular import check_degree

__all__ = ["clebsch_gordan", "wigner_start_value", "wigner_small_d", "real_basis_matrix",
           "real_rotation_rows", "rotation_rows_explicit", "PairFrame", "pair_frame",
           "components_in_frame"]

#: The real rotation rows of :func:`real_rotation_rows` are refused when their
#: imaginary part exceeds this fraction of the real one. With the right basis
#: matrices it is rounding, a few times :math:`10^{-16}` per term; a wrong
#: sign or index in :math:`U` gives an imaginary part of order 1. The bound
#: lies far from both.
IMAGINARY_TOLERANCE = 1e-9

#: Cosines up to :math:`1 + 10^{-12}` in magnitude are accepted and clipped:
#: :math:`z/|\mathbf v|` exceeds 1 by rounding only, a few times
#: :math:`10^{-16}`; anything larger is an error of the caller.
COSINE_TOLERANCE = 1e-12


# ---------------------------------------------------------------------------
# 1. Coupling
# ---------------------------------------------------------------------------

def clebsch_gordan(j1: int, m1: int, j2: int, m2: int, J: int, M: int) -> float:
    r"""Clebsch-Gordan coefficient :math:`\langle j_1 m_1;\ j_2 m_2 \,|\, J M\rangle` of integer momenta.

    The Racah formula

    .. math::
        \langle j_1 m_1; j_2 m_2 | J M\rangle = \delta_{M, m_1+m_2}
        \sqrt{\frac{(2J+1)(J+j_1-j_2)!(J-j_1+j_2)!(j_1+j_2-J)!}{(j_1+j_2+J+1)!}}
        \sqrt{(J+M)!(J-M)!(j_1\pm m_1)!(j_2\pm m_2)!}
        \sum_s \frac{(-1)^s}{s!\,(j_1+j_2-J-s)!\,(j_1-m_1-s)!\,(j_2+m_2-s)!
        \,(J-j_2+m_1+s)!\,(J-j_1-m_2+s)!}

    is summed in exact rational arithmetic and turned into a float only at the
    end, through logarithms. The product of the factorials overflows a double
    near :math:`j = 60`; a coefficient forbidden by a selection rule is
    exactly 0.0, because the exact sum is zero.

    Parameters
    ----------
    j1, m1, j2, m2, J, M : int
        The momenta and their projections.

    Returns
    -------
    float

    Example
    -------
    >>> round(clebsch_gordan(j1=1, m1=0, j2=1, m2=0, J=0, M=0), 12)
    -0.57735026919
    >>> clebsch_gordan(j1=2, m1=0, j2=2, m2=0, J=1, M=0)
    0.0
    """
    j1, m1, j2, m2, J, M = (int(x) for x in (j1, m1, j2, m2, J, M))
    if M != m1 + m2 or not abs(j1 - j2) <= J <= j1 + j2:
        return 0.0
    if abs(m1) > j1 or abs(m2) > j2 or abs(M) > J:
        return 0.0
    squared = Fraction(
        (2 * J + 1) * factorial(J + j1 - j2) * factorial(J - j1 + j2)
        * factorial(j1 + j2 - J) * factorial(J + M) * factorial(J - M)
        * factorial(j1 - m1) * factorial(j1 + m1) * factorial(j2 - m2)
        * factorial(j2 + m2),
        factorial(j1 + j2 + J + 1))
    total = Fraction(0)
    for s in range(j1 + j2 + J + 2):
        terms = (j1 + j2 - J - s, j1 - m1 - s, j2 + m2 - s,
                 J - j2 + m1 + s, J - j1 - m2 + s)
        if min(terms) < 0:
            continue
        denominator = factorial(s)
        for term in terms:
            denominator *= factorial(term)
        total += Fraction((-1) ** s, denominator)
    if total == 0:
        return 0.0
    sign = 1.0 if total > 0 else -1.0
    total = abs(total)
    logarithm = (0.5 * (log(squared.numerator) - log(squared.denominator))
                 + log(total.numerator) - log(total.denominator))
    return sign * exp(logarithm)


# ---------------------------------------------------------------------------
# 2-3. Wigner d and real rotation rows
# ---------------------------------------------------------------------------

def wigner_start_value(j: int, mu: int, nu: int, half_cos: float, half_sin: float) -> float:
    r"""Wigner :math:`d^j_{\mu\nu}(\theta)` at :math:`j = \max(|\mu|, |\nu|)`, in closed form.

    The symmetries :math:`d^j_{\mu\nu} = (-1)^{\mu-\nu} d^j_{\nu\mu}` and
    :math:`d^j_{-j,\nu} = (-1)^{j+\nu} d^j_{j,-\nu}` bring it to
    :math:`\mu = j`, where

    .. math::
        d^j_{j\nu}(\theta) = \sqrt{\binom{2j}{j+\nu}}\,
        \cos^{j+\nu}\tfrac\theta2\, \big(-\sin\tfrac\theta2\big)^{j-\nu}.

    The binomial is taken through :math:`\ln\Gamma`: :math:`(2j)!` alone
    overflows a double above :math:`2j = 170`.

    Parameters
    ----------
    j, mu, nu : int
        :math:`j = \max(|\mu|, |\nu|)`.
    half_cos, half_sin : float
        :math:`\cos(\theta/2)`, :math:`\sin(\theta/2)`.

    Returns
    -------
    float

    Example
    -------
    :math:`d^1_{10}(\theta) = -\sin\theta/\sqrt2`, at :math:`\theta = \pi/2`:

    >>> round(wigner_start_value(j=1, mu=1, nu=0, half_cos=0.5 ** 0.5, half_sin=0.5 ** 0.5), 12)
    -0.707106781187
    """
    if j == 0:
        return 1.0
    sign = 1.0
    if abs(nu) == j and abs(mu) != j:
        mu, nu = nu, mu
        sign *= (-1.0) ** (mu - nu)
    if mu == -j:
        mu, nu = j, -nu
        sign *= (-1.0) ** (j + nu)
    binomial = exp(0.5 * (lgamma(2 * j + 1) - lgamma(j + nu + 1) - lgamma(j - nu + 1)))
    return sign * binomial * half_cos ** (j + nu) * (-half_sin) ** (j - nu)


def wigner_small_d(degree: int, max_out: int, max_in: int, cos_theta: ArrayLike) -> np.ndarray:
    r"""Wigner :math:`d^\ell_{\mu\nu}(\theta)` for :math:`\ell \le` ``degree``, :math:`|\nu| \le` ``max_out``, :math:`|\mu| \le` ``max_in``.

    The recurrence in :math:`\ell` at fixed :math:`(\mu, \nu)`, the stable
    direction, from the start :math:`\ell_0 = \max(|\mu|, |\nu|)`
    (:func:`wigner_start_value`):

    .. math::
        \ell\, \sqrt{((\ell+1)^2 - \mu^2)((\ell+1)^2 - \nu^2)}\; d^{\ell+1}
        = (2\ell+1)\big(\ell(\ell+1)\cos\theta - \mu\nu\big)\, d^\ell
        - (\ell+1)\sqrt{(\ell^2-\mu^2)(\ell^2-\nu^2)}\; d^{\ell-1},

    and :math:`d^1_{00} = \cos\theta\, d^0_{00}`.

    Parameters
    ----------
    degree : int
        Highest :math:`\ell`.
    max_out, max_in : int
        Largest :math:`|\nu|` and :math:`|\mu|`.
    cos_theta : (N,) array
        :math:`\cos\theta`, within :math:`[-1, 1]` up to
        :data:`COSINE_TOLERANCE`.

    Returns
    -------
    (N, degree + 1, 2 max_out + 1, 2 max_in + 1) array
        :math:`d^\ell_{\mu\nu}` at ``[:, l, nu + max_out, mu + max_in]``;
        zero for :math:`\ell < \max(|\mu|, |\nu|)`.

    Example
    -------
    :math:`d^1_{00} = \cos\theta`, :math:`d^2_{00} = P_2(\cos\theta)`:

    >>> d = wigner_small_d(2, max_out=0, max_in=0, cos_theta=[0.5])
    >>> d[0, :, 0, 0]
    array([ 1.   ,  0.5  , -0.125])
    """
    degree = check_degree(degree, "degree")
    max_out = check_degree(max_out, "max_out")
    max_in = check_degree(max_in, "max_in")
    x = np.atleast_1d(np.asarray(cos_theta, float))
    if x.ndim != 1 or not np.isfinite(x).all() or np.any(np.abs(x) > 1 + COSINE_TOLERANCE):
        raise ValueError("cos_theta must be a finite 1-D array in [-1, 1]")
    x = np.clip(x, -1.0, 1.0)
    half_cos = np.sqrt((1 + x) / 2)
    half_sin = np.sqrt((1 - x) / 2)
    out = np.zeros((len(x), degree + 1, 2 * max_out + 1, 2 * max_in + 1))
    for nu in range(-max_out, max_out + 1):
        for mu in range(-max_in, max_in + 1):
            start = max(abs(mu), abs(nu))
            if start > degree:
                continue
            previous = np.zeros(len(x))
            current = np.array([wigner_start_value(j=start, mu=mu, nu=nu, half_cos=c, half_sin=s)
                                for c, s in zip(half_cos, half_sin)])
            out[:, start, nu + max_out, mu + max_in] = current
            for l in range(start, degree):
                if l == 0:
                    value = x * current
                else:
                    lower = sqrt(max((l * l - mu * mu) * (l * l - nu * nu), 0.0))
                    upper = sqrt(((l + 1) ** 2 - mu * mu) * ((l + 1) ** 2 - nu * nu))
                    value = (((2 * l + 1) * (l * (l + 1) * x - mu * nu) * current
                              - (l + 1) * lower * previous) / (l * upper))
                previous, current = current, value
                out[:, l + 1, nu + max_out, mu + max_in] = current
    return out


def real_basis_matrix(order: int) -> np.ndarray:
    r"""Real harmonics in terms of the complex ones, :math:`Y^{real}_{m} = \sum_{m'} U_{mm'} Y_{m'}`, :math:`|m| \le` ``order``.

    For :math:`m > 0`:
    :math:`Y^{real}_{m} = \big((-1)^m Y_m + Y_{-m}\big)/\sqrt2` and
    :math:`Y^{real}_{-m} = i\big(Y_{-m} - (-1)^m Y_m\big)/\sqrt2`;
    :math:`Y^{real}_0 = Y_0`.

    Parameters
    ----------
    order : int
        Largest :math:`|m|`.

    Returns
    -------
    (2 order + 1, 2 order + 1) complex array
        :math:`U`, indices offset by ``order``.

    Example
    -------
    >>> np.round(real_basis_matrix(1) * np.sqrt(2), 12)
    array([[ 0.        +1.j,  0.        +0.j,  0.        +1.j],
           [ 0.        +0.j,  1.41421356+0.j,  0.        +0.j],
           [ 1.        +0.j,  0.        +0.j, -1.        +0.j]])
    """
    size = 2 * order + 1
    matrix = np.zeros((size, size), dtype=complex)
    matrix[order, order] = 1.0
    for m in range(1, order + 1):
        sign = (-1.0) ** m
        matrix[order + m, order + m] = sign / sqrt(2)
        matrix[order + m, order - m] = 1 / sqrt(2)
        matrix[order - m, order + m] = -1j * sign / sqrt(2)
        matrix[order - m, order - m] = 1j / sqrt(2)
    return matrix


def real_rotation_rows(degree: int, max_out: int, max_in: int, cos_theta: ArrayLike,
                       phi: ArrayLike) -> np.ndarray:
    r"""Rows :math:`E^\ell_{\nu\mu}` that turn real harmonics into the frame whose polar axis has the angles :math:`(\theta, \varphi)`.

    .. math::
        Y^{real}_{\ell\nu}(R^T \hat v) = \sum_\mu E^\ell_{\nu\mu}\, Y^{real}_{\ell\mu}(\hat v),
        \qquad R = R_z(\varphi)\, R_y(\theta),
        \qquad E^\ell = U\, D^\ell(\varphi, \theta, 0)^T\, U^\dagger,

    with :math:`D^\ell_{\mu\nu} = e^{-i\mu\varphi} d^\ell_{\mu\nu}(\theta)`
    and :math:`U` of :func:`real_basis_matrix`. The same rows carry the
    source channels from the source frame into the frame of :math:`\hat r`.
    :func:`rotation_rows_explicit` is the same in real arithmetic.

    Parameters
    ----------
    degree : int
        Highest :math:`\ell`.
    max_out, max_in : int
        Largest :math:`|\nu|` (rows) and :math:`|\mu|` (columns).
    cos_theta, phi : (N,) arrays
        Polar angle cosine and azimuth of the new axis, rad.

    Returns
    -------
    (N, degree + 1, 2 max_out + 1, 2 max_in + 1) array

    Example
    -------
    Turning the axis to :math:`\hat x` (:math:`\theta = \pi/2`,
    :math:`\varphi = 0`) makes the old :math:`Y_{1,1} \propto x` the new
    :math:`Y_{1,0} \propto z`:

    >>> rows = real_rotation_rows(1, max_out=1, max_in=1, cos_theta=[0.0], phi=[0.0])
    >>> np.round(rows[0, 1], 12) + 0.0
    array([[ 1.,  0.,  0.],
           [ 0.,  0.,  1.],
           [ 0., -1.,  0.]])
    """
    d = wigner_small_d(degree, max_out=max_out, max_in=max_in, cos_theta=cos_theta)
    phi = np.atleast_1d(np.asarray(phi, float))
    if phi.shape != (d.shape[0],) or not np.isfinite(phi).all():
        raise ValueError("phi must match cos_theta in shape and be finite")
    mu = np.arange(-max_in, max_in + 1)
    carrier = np.exp(-1j * mu[None, :] * phi[:, None])         # (N, 2 max_in + 1)
    # D^l_(mu nu)(phi, theta, 0) = exp(-i mu phi) d^l_(mu nu); d is stored as [nu, mu]
    complex_rows = d * carrier[:, None, None, :]
    out_basis = real_basis_matrix(max_out)
    in_basis = real_basis_matrix(max_in)
    rows = np.einsum("ab,plbc,dc->plad", out_basis, complex_rows,
                     np.conjugate(in_basis), optimize=True)
    if np.max(np.abs(rows.imag)) > IMAGINARY_TOLERANCE * max(np.max(np.abs(rows.real)), 1.0):
        raise FloatingPointError("real rotation rows acquired an imaginary part")
    return np.ascontiguousarray(rows.real)


def rotation_rows_explicit(degree: int, max_out: int, max_in: int, cos_theta: ArrayLike,
                           phi: ArrayLike) -> np.ndarray:
    r"""The rows :math:`E^\ell_{\nu\mu}` of :func:`real_rotation_rows`, in real arithmetic.

    This is the arithmetic of the fused kernel
    (:func:`lighthit._directional_numba.real_rotation_rows_into`), written in
    numpy so that it is tested against the complex definition. With
    :math:`d_{ab} = d^\ell_{ab}(\theta)` and :math:`p, n > 0`:

    .. math::
        E_{0,0} &= d_{00}, \quad
        E_{0,\pm n} = \sqrt2\,(-1)^n d_{n0}\,\{\cos n\varphi,\ \sin n\varphi\},
        \quad E_{+p,0} = \sqrt2\,(-1)^p d_{0p}, \quad E_{-p,0} = 0, \\
        C_{pn} &= (-1)^p d_{np} + d_{n,-p}, \qquad S_{pn} = (-1)^p d_{np} - d_{n,-p}, \\
        E_{+p,+n} &= (-1)^n C_{pn}\cos n\varphi, \quad
        E_{+p,-n} = (-1)^n C_{pn}\sin n\varphi, \\
        E_{-p,+n} &= -(-1)^n S_{pn}\sin n\varphi, \quad
        E_{-p,-n} = (-1)^n S_{pn}\cos n\varphi .

    Only :math:`d^\ell_{\mu\nu}` with :math:`0 \le \mu \le` ``max_in`` is
    needed, so the fused kernel keeps a small Wigner table.

    Parameters
    ----------
    degree, max_out, max_in : int
        As in :func:`real_rotation_rows`.
    cos_theta, phi : (N,) arrays
        As in :func:`real_rotation_rows`.

    Returns
    -------
    (N, degree + 1, 2 max_out + 1, 2 max_in + 1) array

    Example
    -------
    >>> angles = dict(max_out=2, max_in=3, cos_theta=[0.3], phi=[1.1])
    >>> bool(np.allclose(rotation_rows_explicit(4, **angles), real_rotation_rows(4, **angles),
    ...                  atol=1e-14))
    True
    """
    degree = check_degree(degree, "degree")
    max_out = check_degree(max_out, "max_out")
    max_in = check_degree(max_in, "max_in")
    d = wigner_small_d(degree, max_out=max_out, max_in=max_in, cos_theta=cos_theta)  # [point, l, nu, mu]
    phi = np.atleast_1d(np.asarray(phi, float))
    out = np.zeros((d.shape[0], degree + 1, 2 * max_out + 1, 2 * max_in + 1))
    root2 = np.sqrt(2.0)
    cosines = [np.cos(n * phi) for n in range(max_in + 1)]
    sines = [np.sin(n * phi) for n in range(max_in + 1)]

    def d_value(l, mu, nu):
        return d[:, l, nu + max_out, mu + max_in]

    for l in range(degree + 1):
        out[:, l, max_out, max_in] = d_value(l, 0, 0)
        for n in range(1, min(l, max_in) + 1):
            base = root2 * (-1.0) ** n * d_value(l, n, 0)
            out[:, l, max_out, max_in + n] = base * cosines[n]
            out[:, l, max_out, max_in - n] = base * sines[n]
        for p in range(1, min(l, max_out) + 1):
            out[:, l, max_out + p, max_in] = root2 * (-1.0) ** p * d_value(l, 0, p)
            for n in range(1, min(l, max_in) + 1):
                cross = (-1.0) ** p * d_value(l, n, p)
                straight = d_value(l, n, -p)
                c_pn = (-1.0) ** n * (cross + straight)
                s_pn = (-1.0) ** n * (cross - straight)
                out[:, l, max_out + p, max_in + n] = c_pn * cosines[n]
                out[:, l, max_out + p, max_in - n] = c_pn * sines[n]
                out[:, l, max_out - p, max_in + n] = -s_pn * sines[n]
                out[:, l, max_out - p, max_in - n] = s_pn * cosines[n]
    return out


# ---------------------------------------------------------------------------
# 4. Frames
# ---------------------------------------------------------------------------

class PairFrame(NamedTuple):
    r"""Distance and direction of OMs from source points, in the source frame.

    Attributes
    ----------
    radius_m : (N,) array
        :math:`r`, m.
    cos_theta, phi : (N,) arrays
        Polar angle cosine and azimuth of :math:`\hat r`, rad.
    """
    radius_m: np.ndarray
    cos_theta: np.ndarray
    phi: np.ndarray


def pair_frame(vectors: np.ndarray) -> PairFrame:
    r"""Distance and angles of :math:`\mathbf r` given in the source frame.

    Parameters
    ----------
    vectors : (N, 3) array
        :math:`\mathbf r`, m.

    Returns
    -------
    PairFrame

    Example
    -------
    >>> pair_frame(np.array([[0.0, 2.0, 0.0]]))
    PairFrame(radius_m=array([2.]), cos_theta=array([0.]), phi=array([1.57079633]))
    """
    radius = np.linalg.norm(vectors, axis=-1)
    cosine = np.clip(vectors[..., 2] / radius, -1.0, 1.0)
    phi = np.arctan2(vectors[..., 1], vectors[..., 0])
    return PairFrame(radius, cosine, phi)


def components_in_frame(vectors: np.ndarray, cos_theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
    r"""Components of vectors in the frame whose polar axis has the angles :math:`(\theta, \varphi)`.

    The frame :math:`\hat e_1 = (\cos\theta\cos\varphi, \cos\theta\sin\varphi, -\sin\theta)`,
    :math:`\hat e_2 = (-\sin\varphi, \cos\varphi, 0)`,
    :math:`\hat e_3 = (\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta)`
    is :math:`R_z(\varphi) R_y(\theta)` of :func:`real_rotation_rows`.

    Parameters
    ----------
    vectors : (N, 3) array
    cos_theta, phi : (N,) arrays

    Returns
    -------
    (N, 3) array
        :math:`(\mathbf v\cdot\hat e_1, \mathbf v\cdot\hat e_2, \mathbf v\cdot\hat e_3)`.

    Example
    -------
    The axis itself becomes :math:`\hat z`:

    >>> np.round(components_in_frame(np.array([[1.0, 0.0, 0.0]]), np.array([0.0]),
    ...                              np.array([0.0])), 12) + 0.0
    array([[0., 0., 1.]])
    """
    sin = np.sqrt(np.clip(1 - cos_theta ** 2, 0.0, None))
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    e1 = np.stack((cos_theta * cos_phi, cos_theta * sin_phi, -sin), axis=-1)
    e2 = np.stack((-sin_phi, cos_phi, np.zeros_like(sin)), axis=-1)
    e3 = np.stack((sin * cos_phi, sin * sin_phi, cos_theta), axis=-1)
    return np.stack(((vectors * e1).sum(axis=-1), (vectors * e2).sum(axis=-1),
                     (vectors * e3).sum(axis=-1)), axis=-1)
