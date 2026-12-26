r"""Proof that the charge of an optical module is not negative for any of its orientations.

Why
---
The preview tables store, for a cell of a muon track, ten moments of the
arrival direction of the light. The charge of an optical module (OM) is the
contraction of these moments with its angular acceptance and depends on the
orientation of the OM. A charge is not negative. Moments that come from a
truncated spectral solution can violate this for some orientations, and a
check at a few sampled orientations can miss a narrow negative pocket between
them. This module decides the question for *all* orientations at once: the
charge is a cubic polynomial of two components of the OM axis, and a
polynomial in the Bernstein basis lies between its smallest and largest
coefficient.

A cell that is not proven positive is recomputed by the caller
(``tools/tables/build_surface_preview.py``) with the positive Monte Carlo
reference of :mod:`lighthit.muon._surface_preview_mc`. Values are never
clipped.

Notation
--------
======================  ====================  ===================================================
symbol                  code                  meaning
======================  ====================  ===================================================
:math:`\hat\ell`        look                  unit axis of the OM, :math:`(x, y, z)`
:math:`x,\ z`           ``x``, ``z``          its components in the track meridian;
                                              :math:`y^2 = 1 - x^2 - z^2`, so every orientation
                                              is a point of the unit disk :math:`x^2 + z^2 \le 1`
:math:`\hat u`          arrival direction     unit direction of the arriving light
:math:`c`               cosine                :math:`\hat\ell\cdot\hat u = x u_x + y u_y + z u_z`
:math:`A(c)`            ``polynomial``        acceptance, :math:`a_0 + a_1 c + a_2 c^2 + a_3 c^3`
:math:`m`               ``moments``           ten arrival moments :math:`\langle 1\rangle,
                                              \langle u_x\rangle, \langle u_z\rangle,
                                              \langle u_x^2\rangle, \langle u_x u_z\rangle,
                                              \langle u_z^2\rangle, \langle u_x^3\rangle,
                                              \langle u_x^2 u_z\rangle, \langle u_x u_z^2\rangle,
                                              \langle u_z^3\rangle`
:math:`c_{ij}`          ``response``          coefficient of :math:`x^i z^j` of the charge, in
                                              the same order :math:`1, x, z, x^2, xz, z^2, x^3,
                                              x^2 z, x z^2, z^3`
:math:`u,\ v`           square coordinates    :math:`x = 2u - 1`, :math:`z = 2v - 1`,
                                              :math:`u, v \in [0, 1]`
:math:`B_k(u)`          Bernstein basis       :math:`\binom 3k u^k (1 - u)^{3-k}`
:math:`b_{kl}`          ``coefficients``      Bernstein coefficients of the charge, index
                                              :math:`4k + l`
======================  ====================  ===================================================

Method
------
1. **Charge as a polynomial of the look** (:func:`look_polynomial`). The
   charge is :math:`Q(\hat\ell) = \langle A(\hat\ell\cdot\hat u)\rangle`. The
   light is symmetric under the reflection :math:`u_y \to -u_y` in the track
   meridian, so the averages of odd powers of :math:`u_y` vanish, and
   :math:`u_y^2 = 1 - u_x^2 - u_z^2`:

   .. math::
       \langle u_y^2\rangle = \langle 1\rangle - \langle u_x^2\rangle - \langle u_z^2\rangle,\quad
       P \equiv \langle u_x u_y^2\rangle = \langle u_x\rangle - \langle u_x^3\rangle - \langle u_x u_z^2\rangle,\quad
       S \equiv \langle u_z u_y^2\rangle = \langle u_z\rangle - \langle u_x^2 u_z\rangle - \langle u_z^3\rangle .

   The powers of the cosine, with the odd terms dropped:

   .. math::
       \langle c^2\rangle &= x^2\langle u_x^2\rangle + y^2\langle u_y^2\rangle
           + z^2\langle u_z^2\rangle + 2xz\langle u_x u_z\rangle,\\
       \langle c^3\rangle &= x^3\langle u_x^3\rangle + 3x^2 z\langle u_x^2 u_z\rangle
           + 3x z^2\langle u_x u_z^2\rangle + z^3\langle u_z^3\rangle
           + 3y^2\,(xP + zS) .

   With :math:`y^2 = 1 - x^2 - z^2` the charge is
   :math:`Q(x, z) = \sum_{i+j\le 3} c_{ij}\,x^i z^j`:

   .. math::
       c_{00} &= a_0\langle 1\rangle + a_2\langle u_y^2\rangle, &
       c_{10} &= a_1\langle u_x\rangle + 3a_3 P, &
       c_{01} &= a_1\langle u_z\rangle + 3a_3 S,\\
       c_{20} &= a_2(\langle u_x^2\rangle - \langle u_y^2\rangle), &
       c_{11} &= 2a_2\langle u_x u_z\rangle, &
       c_{02} &= a_2(\langle u_z^2\rangle - \langle u_y^2\rangle),\\
       c_{30} &= a_3(\langle u_x^3\rangle - 3P), &
       c_{21} &= 3a_3(\langle u_x^2 u_z\rangle - S), &
       c_{12} &= 3a_3(\langle u_x u_z^2\rangle - P),\\
       c_{03} &= a_3(\langle u_z^3\rangle - 3S) .

   This is a linear map of the ten moments, a 10 by 10 matrix
   (:func:`look_response_matrix`).

2. **Bernstein basis on the square** (:func:`monomial_to_bernstein`). The
   disk lies in the square :math:`x, z \in [-1, 1]`. With :math:`x = 2u - 1`,
   :math:`z = 2v - 1`,

   .. math::
       x^i z^j = \sum_{p \le i}\sum_{q \le j} \binom ip\binom jq\,
                 2^{p+q}\,(-1)^{i+j-p-q}\,u^p v^q,
       \qquad
       u^p = \sum_{k \ge p} \frac{\binom kp}{\binom 3p}\,B_k(u),

   which gives the 16 coefficients :math:`b_{kl}` of
   :math:`Q = \sum_{kl} b_{kl} B_k(u) B_l(v)` as a 16 by 10 matrix applied
   to :math:`c_{ij}`.

3. **Bounds and subdivision** (:func:`positive_on_disk`). The Bernstein
   polynomials are not negative and sum to one, so on a patch
   :math:`\min b \le Q \le \max b`. A patch with :math:`\min b > 0` is
   positive; a patch outside the disk is irrelevant; a patch whose centre
   lies in the disk and has a negative value disproves positivity; any other
   patch is cut in two halves (:func:`split_at_half`, de Casteljau) and each
   half is examined. A patch still undecided after 26 bisections of each
   axis (its side is then :math:`2\cdot 2^{-26} = 2\sqrt\epsilon`) counts as
   not proven.

The drawing of the certificate: :mod:`lighthit.figures.table_builders`;
the tables: ``docs/muon-preview.md``.
"""
import math
from typing import NamedTuple

import numpy as np
from .._jit import njit

#: Monomials of two variables up to degree 3: 1 + 2 + 3 + 4.
N_MONOMIALS = 10

#: Powers :math:`(i, j)` of :math:`x^i z^j`, in the order of the moments and
#: of the coefficients :math:`c_{ij}`.
POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))

#: Bernstein coefficients of a cubic on one axis.
N_BERNSTEIN = 4

#: Machine epsilon of float64.
EPS = float(np.finfo(np.float64).eps)

#: A Bernstein coefficient, after scaling the largest to 1, counts as
#: positive above this value and as negative below minus this value; between
#: them the sign is taken as not resolved by the arithmetic.
ROUNDOFF = 512 * EPS

#: A patch is outside the disk when its nearest point to the origin has
#: :math:`x^2 + z^2` above :math:`1` plus this allowance for rounding.
DISK_ROUNDOFF = 64 * EPS

#: Largest number of bisections of a patch: each axis down to the square root
#: of the machine precision, :math:`2\lceil -\log_2\sqrt\epsilon\,\rceil = 2 \cdot 26`.
DEPTH_LIMIT = 2 * int(math.ceil(-math.log2(math.sqrt(EPS))))


class ObserverBernsteinMap(NamedTuple):
    """Matrices that give the Bernstein coefficients of the charge (:func:`observer_bernstein_map`).

    A tuple, so that it unpacks as ``moments, monomials``.

    Attributes
    ----------
    moments : (16, 10) array
        From the ten arrival moments :math:`m` to :math:`b_{kl}` (steps 1
        and 2).
    monomials : (16, 10) array
        From the ten coefficients :math:`c_{ij}` of a polynomial of the look
        to :math:`b_{kl}` (step 2 alone).
    """

    moments: np.ndarray
    monomials: np.ndarray


def observer_bernstein_map(polynomial: np.ndarray | list[float]) -> ObserverBernsteinMap:
    r"""Matrices from arrival moments, and from look monomials, to Bernstein coefficients on the look square.

    .. math::
        b = T\,c, \qquad c = C(a)\,m, \qquad b = (T\,C)\,m ,

    with :math:`C` of :func:`look_response_matrix` (step 1) and :math:`T` of
    :func:`monomial_to_bernstein` (step 2).

    Parameters
    ----------
    polynomial : array-like
        Up to four coefficients :math:`a_0 \dots a_3` of the acceptance in
        increasing powers of the cosine between arrival direction and
        receiver look.

    Returns
    -------
    ObserverBernsteinMap
        Two 16 by 10 matrices, for arrival moments and monomials in the order
        1, x, z, x², xz, z², x³, x²z, xz², z³.

    Raises
    ------
    ValueError
        More than four coefficients.

    Examples
    --------
    A unit acceptance has constant response for any look.

    >>> maps = observer_bernstein_map([1.])
    >>> bool(np.all(maps.moments[:, 0] == 1.))
    True
    """
    # 1. coefficients c_ij of the charge as a polynomial of the look
    response = look_response_matrix(polynomial)
    # 2. monomials x^i z^j in the Bernstein basis of the square
    transform = monomial_to_bernstein()
    return ObserverBernsteinMap(moments=np.ascontiguousarray(transform @ response),
                                monomials=np.ascontiguousarray(transform))


# ---------------------------------------------------------------------------
# Step 1: the charge as a polynomial of the look
# ---------------------------------------------------------------------------

def look_polynomial(polynomial: np.ndarray | list[float], moments: np.ndarray) -> list[float]:
    r"""Coefficients :math:`c_{ij}` of the charge :math:`Q(x, z)` for given arrival moments (step 1).

    The ten formulas of step 1 of the module docstring, written with the
    moments expanded: for example
    :math:`c_{20} = a_2(\langle u_x^2\rangle - \langle u_y^2\rangle)
    = a_2(2\langle u_x^2\rangle + \langle u_z^2\rangle - \langle 1\rangle)`
    and :math:`c_{30} = a_3(\langle u_x^3\rangle - 3P)
    = a_3(4\langle u_x^3\rangle + 3\langle u_x u_z^2\rangle - 3\langle u_x\rangle)`.

    Parameters
    ----------
    polynomial : array-like
        Up to four coefficients :math:`a_0 \dots a_3` of the acceptance.
    moments : (10,) array
        Arrival moments in the order 1, x, z, xx, xz, zz, xxx, xxz, xzz, zzz.

    Returns
    -------
    list of 10 floats
        :math:`c_{00}, c_{10}, c_{01}, c_{20}, c_{11}, c_{02}, c_{30},
        c_{21}, c_{12}, c_{03}`.

    Example
    -------
    Light that arrives along :math:`\hat z` (:math:`u_z = 1`) on an OM with
    :math:`A(c) = c^2`: the charge is :math:`(\hat\ell\cdot\hat z)^2 = z^2`,
    only :math:`c_{02} = 1`.

    >>> along_z = np.array([1., 0., 1., 0., 0., 1., 0., 0., 0., 1.])
    >>> [float(c) + 0.0 for c in look_polynomial([0., 0., 1.], along_z)]
    [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
    """
    if len(polynomial) > N_BERNSTEIN:
        raise ValueError(f'the acceptance must be at most cubic, got {len(polynomial)} coefficients')
    a0, a1, a2, a3 = np.pad(np.asarray(polynomial, float), (0, N_BERNSTEIN - len(polynomial)))
    u_1, u_x, u_z, u_xx, u_xz, u_zz, u_xxx, u_xxz, u_xzz, u_zzz = moments
    return [
        a0 * u_1 + a2 * (u_1 - u_xx - u_zz),             # 1:   a0 <1> + a2 <u_y^2>
        a1 * u_x + 3 * a3 * (u_x - u_xxx - u_xzz),       # x:   a1 <u_x> + 3 a3 P
        a1 * u_z + 3 * a3 * (u_z - u_xxz - u_zzz),       # z:   a1 <u_z> + 3 a3 S
        a2 * (2 * u_xx + u_zz - u_1),                    # xx:  a2 (<u_x^2> - <u_y^2>)
        2 * a2 * u_xz,                                   # xz:  2 a2 <u_x u_z>
        a2 * (u_xx + 2 * u_zz - u_1),                    # zz:  a2 (<u_z^2> - <u_y^2>)
        a3 * (4 * u_xxx + 3 * u_xzz - 3 * u_x),          # xxx: a3 (<u_x^3> - 3 P)
        3 * a3 * (2 * u_xxz + u_zzz - u_z),              # xxz: 3 a3 (<u_x^2 u_z> - S)
        3 * a3 * (u_xxx + 2 * u_xzz - u_x),              # xzz: 3 a3 (<u_x u_z^2> - P)
        a3 * (3 * u_xxz + 4 * u_zzz - 3 * u_z),          # zzz: a3 (<u_z^3> - 3 S)
    ]


def look_response_matrix(polynomial: np.ndarray | list[float]) -> np.ndarray:
    r"""The 10 by 10 matrix :math:`C` with :math:`c = C\,m` (step 1).

    Column :math:`j` is :func:`look_polynomial` of the :math:`j`-th unit
    vector of moments: row = monomial of the look, column = arrival moment.

    Parameters
    ----------
    polynomial : array-like
        Up to four coefficients :math:`a_0 \dots a_3` of the acceptance.

    Returns
    -------
    (10, 10) array

    Example
    -------
    For :math:`A(c) = c` the charge is
    :math:`x\langle u_x\rangle + z\langle u_z\rangle`: the matrix has two
    ones, at (x, :math:`\langle u_x\rangle`) and (z, :math:`\langle u_z\rangle`).

    >>> C = look_response_matrix([0., 1.])
    >>> float(C[1, 1]), float(C[2, 2]), float(np.abs(C).sum())
    (1.0, 1.0, 2.0)
    """
    response = np.zeros((N_MONOMIALS, N_MONOMIALS))
    for j in range(N_MONOMIALS):
        unit_moment = np.eye(N_MONOMIALS)[j]
        response[:, j] = look_polynomial(polynomial, unit_moment)
    return response


# ---------------------------------------------------------------------------
# Step 2: the Bernstein basis of the square
# ---------------------------------------------------------------------------

def monomial_to_bernstein() -> np.ndarray:
    r"""The 16 by 10 matrix :math:`T` from the coefficients of :math:`x^i z^j` to :math:`b_{kl}` (step 2).

    With :math:`x = 2u - 1`, :math:`z = 2v - 1`:

    .. math::
        x^i z^j = \sum_{p \le i}\sum_{q \le j} w_{pq}\,u^p v^q,
        \qquad w_{pq} = \binom ip\binom jq\,2^{p+q}\,(-1)^{i+j-p-q},

    and :math:`u^p = \sum_{k\ge p}\binom kp/\binom 3p\,B_k(u)`, so

    .. math::
        T_{4k+l,\,(i,j)} = \sum_{p \le k}\sum_{q \le l} w_{pq}\,
        \frac{\binom kp}{\binom 3p}\,\frac{\binom lq}{\binom 3q} .

    Returns
    -------
    (16, 10) array
        Rows :math:`4k + l` (:math:`k` along :math:`x`, :math:`l` along
        :math:`z`), columns in the order of :data:`POWERS`.

    Example
    -------
    The constant 1 has all Bernstein coefficients 1; the coefficients of
    :math:`x` are its values :math:`-1, -1/3, 1/3, 1` at :math:`u = k/3`:

    >>> T = monomial_to_bernstein()
    >>> bool(np.all(T[:, 0] == 1.0)), T[::4, 1].round(12)
    (True, array([-1.        , -0.33333333,  0.33333333,  1.        ]))
    """
    transform = np.zeros((N_BERNSTEIN * N_BERNSTEIN, N_MONOMIALS))
    for column, (i, j) in enumerate(POWERS):
        # x^i z^j = sum_pq w[p, q] u^p v^q
        w = np.zeros((N_BERNSTEIN, N_BERNSTEIN))
        for p in range(i + 1):
            for q in range(j + 1):
                w[p, q] = math.comb(i, p) * math.comb(j, q) * 2**(p + q) * (-1)**(i + j - p - q)
        # u^p v^q in the Bernstein basis B_k(u) B_l(v)
        for k in range(N_BERNSTEIN):
            for l in range(N_BERNSTEIN):
                transform[N_BERNSTEIN * k + l, column] = sum(
                    w[p, q] * math.comb(k, p) / math.comb(3, p) * math.comb(l, q) / math.comb(3, q)
                    for p in range(k + 1) for q in range(l + 1))
    return transform


# ---------------------------------------------------------------------------
# Step 3: bounds and subdivision
# ---------------------------------------------------------------------------

@njit(cache=True)
def split_at_half(b: np.ndarray, axis: int) -> tuple:
    r"""The two halves of a bicubic Bernstein patch cut at the middle of one axis (de Casteljau).

    For the four coefficients :math:`v_0 \dots v_3` of a line along the axis,
    with :math:`v^{(r)}_i = (v^{(r-1)}_i + v^{(r-1)}_{i+1})/2`:

    .. math::
        \text{low} = \big[v_0,\ v^{(1)}_0,\ v^{(2)}_0,\ v^{(3)}_0\big],
        \qquad
        \text{high} = \big[v^{(3)}_0,\ v^{(2)}_1,\ v^{(1)}_2,\ v_3\big],

    where :math:`v^{(3)}_0` is the value at the middle.

    Parameters
    ----------
    b : (4, 4) array
        Coefficients :math:`b_{kl}` of the patch.
    axis : int
        0 cuts along :math:`x` (index :math:`k`), 1 along :math:`z`.

    Returns
    -------
    low, high : (4, 4) arrays
        Coefficients of the two halves.

    Example
    -------
    The patch of the function :math:`u` (coefficients :math:`k/3`): the
    halves are :math:`u/2` and :math:`(1 + u)/2`.

    >>> b = np.repeat(np.arange(4.0)[:, None] / 3, 4, axis=1)
    >>> low, high = split_at_half(b, 0)
    >>> (6 * low[:, 0]).round(12), (6 * high[:, 0]).round(12)
    (array([0., 1., 2., 3.]), array([3., 4., 5., 6.]))
    """
    low = np.empty((N_BERNSTEIN, N_BERNSTEIN))
    high = np.empty((N_BERNSTEIN, N_BERNSTEIN))
    for j in range(N_BERNSTEIN):
        v = b[:, j] if axis == 0 else b[j, :]
        first_0 = (v[0] + v[1]) / 2
        first_1 = (v[1] + v[2]) / 2
        first_2 = (v[2] + v[3]) / 2
        second_0 = (first_0 + first_1) / 2
        second_1 = (first_1 + first_2) / 2
        middle = (second_0 + second_1) / 2
        if axis == 0:
            low[:, j] = np.array([v[0], first_0, second_0, middle])
            high[:, j] = np.array([middle, second_1, first_2, v[3]])
        else:
            low[j, :] = np.array([v[0], first_0, second_0, middle])
            high[j, :] = np.array([middle, second_1, first_2, v[3]])
    return low, high


@njit(cache=True, inline='always')
def box_misses_disk(x0: float, x1: float, z0: float, z1: float) -> bool:
    r"""Whether the box :math:`[x_0, x_1]\times[z_0, z_1]` lies outside the unit disk.

    It does when its point nearest to the origin does:
    :math:`x_n^2 + z_n^2 > 1` (plus :data:`DISK_ROUNDOFF`), with
    :math:`x_n = 0` if the box spans :math:`x = 0` and
    :math:`\min(|x_0|, |x_1|)` otherwise, the same for :math:`z`.

    Example
    -------
    The corner box :math:`[0.8, 1]^2` (nearest point at distance
    :math:`0.8\sqrt 2 = 1.13`) is outside; :math:`[0.6, 1]^2`
    (:math:`0.6\sqrt 2 = 0.85`) is not.

    >>> box_misses_disk(0.8, 1.0, 0.8, 1.0), box_misses_disk(0.6, 1.0, 0.6, 1.0)
    (True, False)
    """
    nearest_x = 0. if x0 <= 0 <= x1 else min(abs(x0), abs(x1))
    nearest_z = 0. if z0 <= 0 <= z1 else min(abs(z0), abs(z1))
    return nearest_x * nearest_x + nearest_z * nearest_z > 1 + DISK_ROUNDOFF


@njit(cache=True, inline='always')
def value_at_centre(b: np.ndarray) -> float:
    r"""Value of a bicubic Bernstein patch at its centre.

    .. math::
        Q(\tfrac12, \tfrac12) = \sum_{kl} B_k(\tfrac12)\,B_l(\tfrac12)\,b_{kl},
        \qquad B_k(\tfrac12) = \binom 3k\Big/2^3 = \tfrac18(1, 3, 3, 1) .

    Example
    -------
    >>> value_at_centre(np.full((4, 4), 2.0))
    2.0
    """
    bernstein_at_half = np.array([1., 3., 3., 1.]) / 8
    value = 0.
    for i in range(N_BERNSTEIN):
        for j in range(N_BERNSTEIN):
            value += bernstein_at_half[i] * bernstein_at_half[j] * b[i, j]
    return value


@njit(cache=True, nogil=True)
def positive_on_disk(coefficients: np.ndarray) -> bool:
    r"""Whether the cubic :math:`Q(x, z)` is proven non-negative on the whole unit disk (step 3).

    The coefficients are divided by the largest of their absolute values.
    Patches of the square are taken from a stack, starting with the whole
    square :math:`[-1, 1]^2`:

    1. a patch outside the disk is dropped (:func:`box_misses_disk`);
    2. a patch with :math:`\min b >` :data:`ROUNDOFF` is positive and is
       dropped;
    3. a patch with :math:`\max b < -` :data:`ROUNDOFF` is negative
       everywhere: the answer is ``False``;
    4. a patch whose centre lies in the disk and has a value below
       :math:`-` :data:`ROUNDOFF` (:func:`value_at_centre`): ``False``;
    5. a patch bisected :data:`DEPTH_LIMIT` times and still undecided:
       ``False``;
    6. any other patch is cut in two across its longer side
       (:func:`split_at_half`), and both halves go to the stack.

    An empty stack proves positivity.

    Parameters
    ----------
    coefficients : (16,) array
        Bernstein coefficients :math:`b_{kl}` of :math:`Q` on
        :math:`x, z \in [-1, 1]`, index :math:`4k + l`
        (:func:`observer_bernstein_map`).

    Returns
    -------
    bool
        True for the identically zero polynomial or a positive certificate.
        ``False`` means "not proven": the polynomial is negative somewhere on
        the disk, or its sign there is not resolved (a zero inside the disk,
        for example).

    Examples
    --------
    >>> positive_on_disk(np.ones(16))
    True
    >>> positive_on_disk(-np.ones(16))
    False

    :math:`Q = 1.5 - x^2 - z^2` is :math:`-0.5` at the corners of the square,
    which are outside the disk, and at least 0.5 on the disk:

    >>> to_bernstein = observer_bernstein_map([1.]).monomials
    >>> positive_on_disk(to_bernstein @ np.array([1.5, 0, 0, -1, 0, -1, 0, 0, 0, 0]))
    True

    :math:`Q = x^2 + z^2 - 0.5` is negative at the centre of the disk:

    >>> positive_on_disk(to_bernstein @ np.array([-0.5, 0, 0, 1, 0, 1, 0, 0, 0, 0]))
    False
    """
    scale = np.max(np.abs(coefficients))
    if scale == 0:
        return True

    # the stack of patches: coefficients, box (x0, x1, z0, z1) and number of bisections
    stack = np.empty((DEPTH_LIMIT + 2, N_BERNSTEIN, N_BERNSTEIN))
    boxes = np.empty((DEPTH_LIMIT + 2, 4))
    depth = np.empty(DEPTH_LIMIT + 2, np.int64)
    stack[0] = coefficients.reshape(N_BERNSTEIN, N_BERNSTEIN) / scale
    boxes[0] = np.array([-1., 1., -1., 1.])
    depth[0] = 0
    used = 1
    while used:
        used -= 1
        b = stack[used].copy()
        x0, x1, z0, z1 = boxes[used]
        level = depth[used]

        # 1. outside the disk
        if box_misses_disk(x0, x1, z0, z1):
            continue
        # 2. positive on the whole patch
        if np.min(b) > ROUNDOFF:
            continue
        # 3. negative on the whole patch
        if np.max(b) < -ROUNDOFF:
            return False
        # 4. negative at a point of the disk
        x = (x0 + x1) / 2
        z = (z0 + z1) / 2
        if x * x + z * z <= 1 and value_at_centre(b) < -ROUNDOFF:
            return False
        # 5. not resolved
        if level >= DEPTH_LIMIT:
            return False
        # 6. bisect the longer side
        axis = 0 if x1 - x0 >= z1 - z0 else 1
        left, right = split_at_half(b, axis)
        stack[used] = left
        stack[used + 1] = right
        depth[used:used + 2] = level + 1
        if axis == 0:
            boxes[used] = np.array([x0, x, z0, z1])
            boxes[used + 1] = np.array([x, x1, z0, z1])
        else:
            boxes[used] = np.array([x0, x1, z0, z])
            boxes[used + 1] = np.array([x0, x1, z, z1])
        used += 2
    return True


@njit(cache=True, nogil=True)
def certified_moments(moments: np.ndarray, transform: np.ndarray) -> np.ndarray:
    r"""For each cell, whether its charge is proven non-negative for every orientation of the OM.

    :math:`b = (T C)\,m` for the moments :math:`m` of each cell, then
    :func:`positive_on_disk`.

    Parameters
    ----------
    moments : (N, 10) array
        Arrival moments of :math:`N` cells, in the order of
        :func:`observer_bernstein_map`.
    transform : (16, 10) array
        ``observer_bernstein_map(polynomial).moments``.

    Returns
    -------
    ndarray
        Boolean result per cell in input order.

    Examples
    --------
    >>> transform = observer_bernstein_map([1.]).moments
    >>> certified_moments(np.zeros((1, 10)), transform).tolist()
    [True]

    Light along :math:`+\hat z` on an OM with :math:`A(c) = c`: the charge
    :math:`z` is negative for an OM that looks along :math:`-\hat z`.

    >>> along_z = np.array([[1., 0., 1., 0., 0., 1., 0., 0., 0., 1.]])
    >>> certified_moments(along_z, observer_bernstein_map([0., 1.]).moments).tolist()
    [False]
    """
    result = np.empty(len(moments), np.bool_)
    for i in range(len(moments)):
        result[i] = positive_on_disk(transform @ moments[i])
    return result
