r"""Arrival moments weighted by the OM acceptance, for any orientation of the OM.

Why
---
The order-1 tables of the glass (:mod:`lighthit.receiver_first_atlas`) give,
for a pencil along :math:`\hat z` and the OM centre in the :math:`xz` plane,
the ten moments :math:`M_m` of the arrival direction :math:`\hat u` of the
light that first enters the glass. The charge an OM counts weights the light
with its acceptance :math:`A(\hat\ell\cdot\hat u)`, a cubic in the cosine to
its axis :math:`\hat\ell`. This module turns the axis and the acceptance into
the ten coefficients :math:`v_m` that contract the moments, for one pencil
(:func:`add_narrow_moments`) and for the directions of the width rule of a
group (:func:`rotate_weights_into`, from the sums of :func:`add_look_monomials`).

Notation
--------
=====================  ================================  ================
symbol                 name in the code                  unit
=====================  ================================  ================
:math:`\hat\ell`       OM axis (unit)                    1
:math:`l_x,l_y,l_z`    its components in the frame of    1
                       a pencil, :math:`\hat z` = the
                       pencil direction
:math:`a_0..a_3`       ``polynomial``, OM acceptance     1
                       :math:`A(c) = \sum_k a_k c^k`
:math:`M_m`            the ten arrival moments           1
                       1, x, z, xx, xz, zz, xxx, xxz,
                       xzz, zzz of the tables
:math:`v_m`            their coefficients                1
:math:`w_0,\ w_2`      light of the two Cherenkov        photons
                       fields
=====================  ================================  ================

Method
------
1. **Coefficients** (:func:`add_narrow_moments`). The counted charge is
   :math:`\int A(\hat\ell\cdot\hat u)\,dN = \sum_m v_m M_m`. Expanding
   :math:`(l_x u_x + l_y u_y + l_z u_z)^k`, odd powers of :math:`u_y` vanish
   by the mirror symmetry of the tables in :math:`y = 0`, and
   :math:`u_y^2 = 1 - u_x^2 - u_z^2`, so (with :math:`y^2 = l_y^2 =
   1 - l_x^2 - l_z^2`)

   .. math::
       \begin{aligned}
       v_1 &= a_0 + a_2 y^2, &
       v_x &= a_1 l_x + 3a_3 l_x y^2, &
       v_z &= a_1 l_z + 3a_3 l_z y^2,\\
       v_{xx} &= a_2(l_x^2 - y^2), & v_{xz} &= 2a_2 l_x l_z, &
       v_{zz} &= a_2(l_z^2 - y^2),\\
       v_{xxx} &= a_3(l_x^3 - 3l_x y^2), & v_{xxz} &= 3a_3 l_z(l_x^2 - y^2), &
       v_{xzz} &= 3a_3 l_x(l_z^2 - y^2),\\ v_{zzz} &= a_3(l_z^3 - 3l_z y^2) .
       \end{aligned}

   The :math:`v_m` are linear in the products of up to three components of
   :math:`\hat\ell`.
2. **Monomials** (:func:`add_look_monomials`): a group whose directions
   are spread keeps the light-weighted sums of the 20 monomials
   :math:`l_x^i l_y^j l_z^k`, :math:`i + j + k \le 3` (``EXPONENTS``), in
   the frame of its mean direction.
3. **Turned frame** (:func:`rotate_weights_into`): in a frame with axes
   :math:`\hat x', \hat y', \hat z'` the sums of :math:`l_{x'}`,
   :math:`l_{x'} l_{z'}`, ... are contractions of the monomials with the
   new axes (:func:`second_moment`, :func:`third_moment`), and step 1 gives
   the :math:`v_m` with :math:`y^2 \to l_{y'}^2`. The sums are exact: no
   approximation enters between the pencils and the turned frame.

``tests/test_order1.py`` checks step 1 against the mean acceptance of
mirror-symmetric arrivals; ``tests/test_receiver_group_rotation.py`` checks
step 3 against step 1 for single directions.
"""
from __future__ import annotations

import numpy as np
from ._jit import njit

#: Exponents :math:`(i, j, k)` of the monomials :math:`l_x^i l_y^j l_z^k` of
#: the OM axis, degree 0 to 3: index 0 is 1; 1-3 x, y, z; 4-9 xx, xy, xz,
#: yy, yz, zz; 10-19 xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
EXPONENTS = np.array([(i, j, n - i - j) for n in range(4) for i in range(n, -1, -1)
                      for j in range(n - i, -1, -1)], np.int64)


@njit(cache=True, inline='always')
def add_narrow_moments(row: np.ndarray, fields: tuple, w0: float, w2: float, x: float, z: float,
                       polynomial: np.ndarray) -> None:
    r"""Add :math:`w\,v_m` of both fields for an OM axis with :math:`l_x = x`, :math:`l_z = z`.

    :math:`v_m` are the ten coefficients of step 1 of the module docstring
    with :math:`y^2 = \max(0, 1 - x^2 - z^2)`.

    Parameters
    ----------
    row : array
        Sums of a group, changed in place.
    fields : tuple of int
        First column of field 0 and of field 2; each field takes ten.
    w0, w2 : float
        Light of the two fields.
    x, z : float
        :math:`l_x`, :math:`l_z`.
    polynomial : (4,) array
        :math:`a_0..a_3`.

    Returns
    -------
    None
        ``row`` is changed in place.

    Example
    -------
    An acceptance :math:`A = c` and the OM axis along the pencil count
    :math:`\langle u_z\rangle`:

    >>> row = np.zeros(20)
    >>> add_narrow_moments(row=row, fields=(0, 10), w0=1.0, w2=0.0, x=0.0, z=1.0,
    ...     polynomial=np.array([0.0, 1.0, 0.0, 0.0]))
    >>> row[:10].tolist()
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    a0, a1, a2, a3 = polynomial
    y2 = max(0., 1 - x * x - z * z)
    v0 = a0 + a2 * y2
    v1 = a1 * x + 3 * a3 * x * y2
    v2 = a1 * z + 3 * a3 * z * y2
    v3 = a2 * (x * x - y2)
    v4 = 2 * a2 * x * z
    v5 = a2 * (z * z - y2)
    v6 = a3 * (x * x * x - 3 * x * y2)
    v7 = 3 * a3 * z * (x * x - y2)
    v8 = 3 * a3 * x * (z * z - y2)
    v9 = a3 * (z * z * z - 3 * z * y2)
    for first, light in ((fields[0], w0), (fields[1], w2)):
        row[first] += light * v0
        row[first + 1] += light * v1
        row[first + 2] += light * v2
        row[first + 3] += light * v3
        row[first + 4] += light * v4
        row[first + 5] += light * v5
        row[first + 6] += light * v6
        row[first + 7] += light * v7
        row[first + 8] += light * v8
        row[first + 9] += light * v9


@njit(cache=True, inline='always')
def second_moment(raw: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    r""":math:`\langle(\hat a\cdot\hat\ell)(\hat b\cdot\hat\ell)\rangle` from the monomials ``raw`` (``EXPONENTS``).

    Parameters
    ----------
    raw : (20,) array
        Light-weighted monomials :math:`l_x^i l_y^j l_z^k` of one field.
    a, b : (3,) arrays
        The two axes.

    Returns
    -------
    float

    Example
    -------
    For one OM axis :math:`\hat\ell = (0.6, 0, 0.8)`:

    >>> raw = np.prod(np.array([0.6, 0.0, 0.8]) ** EXPONENTS, axis=1)
    >>> round(second_moment(raw=raw, a=np.array([1.0, 0.0, 0.0]), b=np.array([0.0, 0.0, 1.0])), 12)
    0.48
    """
    return (raw[4] * a[0] * b[0] + raw[7] * a[1] * b[1] + raw[9] * a[2] * b[2]
            + raw[5] * (a[0] * b[1] + a[1] * b[0]) + raw[6] * (a[0] * b[2] + a[2] * b[0])
            + raw[8] * (a[1] * b[2] + a[2] * b[1]))


@njit(cache=True, inline='always')
def third_moment(raw: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    r"""Third moment :math:`\langle(\hat a\cdot\hat\ell)(\hat b\cdot\hat\ell)(\hat c\cdot\hat\ell)\rangle` from ``raw``.

    Parameters
    ----------
    raw : (20,) array
        Light-weighted monomials :math:`l_x^i l_y^j l_z^k` of one field.
    a, b, c : (3,) arrays
        The three axes.

    Returns
    -------
    float

    Example
    -------
    >>> raw = np.prod(np.array([0.6, 0.0, 0.8]) ** EXPONENTS, axis=1)
    >>> z = np.array([0.0, 0.0, 1.0])
    >>> round(third_moment(raw=raw, a=z, b=z, c=z), 12)
    0.512
    """
    return (raw[10] * a[0] * b[0] * c[0] + raw[16] * a[1] * b[1] * c[1] + raw[19] * a[2] * b[2] * c[2]
            + raw[11] * (a[0] * b[0] * c[1] + a[0] * b[1] * c[0] + a[1] * b[0] * c[0])
            + raw[12] * (a[0] * b[0] * c[2] + a[0] * b[2] * c[0] + a[2] * b[0] * c[0])
            + raw[13] * (a[0] * b[1] * c[1] + a[1] * b[0] * c[1] + a[1] * b[1] * c[0])
            + raw[15] * (a[0] * b[2] * c[2] + a[2] * b[0] * c[2] + a[2] * b[2] * c[0])
            + raw[17] * (a[1] * b[1] * c[2] + a[1] * b[2] * c[1] + a[2] * b[1] * c[1])
            + raw[18] * (a[1] * b[2] * c[2] + a[2] * b[1] * c[2] + a[2] * b[2] * c[1])
            + raw[14] * (a[0] * b[1] * c[2] + a[0] * b[2] * c[1] + a[1] * b[0] * c[2]
                         + a[1] * b[2] * c[0] + a[2] * b[0] * c[1] + a[2] * b[1] * c[0]))


@njit(cache=True)
def rotate_weights_into(out: np.ndarray, raw: np.ndarray, rotation: np.ndarray, polynomial: np.ndarray,
                        weight: float) -> None:
    r"""The ten :math:`v_m` of both fields in a turned frame, times ``weight``.

    ``raw[f]`` holds the light-weighted monomials of the OM axis in the old
    frame; the columns :math:`\hat x', \hat y', \hat z'` of ``rotation`` are
    the new axes there. The new components are
    :math:`l_{x'} = \hat x'\cdot\hat\ell` etc., so the sums of
    :math:`l_{x'}`, :math:`l_{x'}^2`, ... are contractions of the monomials
    (:func:`second_moment`, :func:`third_moment`), and :math:`v_m` follows as
    in :func:`add_narrow_moments` with :math:`y^2 \to l_{y'}^2`.

    Parameters
    ----------
    out : (2, 10) array
        Written in place.
    raw : (2, 20) array
        Monomials of both fields (``EXPONENTS``).
    rotation : (3, 3) array
        New axes as columns.
    polynomial : (4,) array
        :math:`a_0..a_3`.
    weight : float
        Factor of all moments.

    Returns
    -------
    None

    Example
    -------
    An OM axis along :math:`\hat z` in an unturned frame with the acceptance
    :math:`A(c) = c`: only :math:`v_z = 1`.

    >>> raw = np.zeros((2, 20))
    >>> raw[0] = np.prod(np.array([0.0, 0.0, 1.0]) ** EXPONENTS, axis=1)
    >>> out = np.empty((2, 10))
    >>> rotate_weights_into(out=out, raw=raw, rotation=np.eye(3),
    ...     polynomial=np.array([0.0, 1.0, 0.0, 0.0]), weight=1.0)
    >>> out[0].tolist()
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    a0, a1, a2, a3 = polynomial
    x = rotation[:, 0]
    y = rotation[:, 1]
    z = rotation[:, 2]
    for field in range(2):
        sums = raw[field]
        vx = x[0] * sums[1] + x[1] * sums[2] + x[2] * sums[3]
        vz = z[0] * sums[1] + z[1] * sums[2] + z[2] * sums[3]
        yy = second_moment(sums, y, y)
        xx = second_moment(sums, x, x)
        xz = second_moment(sums, x, z)
        zz = second_moment(sums, z, z)
        xyy = 0.
        zyy = 0.
        xxx = 0.
        xxz = 0.
        xzz = 0.
        zzz = 0.
        if a3 != 0.:
            xyy = third_moment(sums, x, y, y)
            zyy = third_moment(sums, z, y, y)
            xxx = third_moment(sums, x, x, x)
            xxz = third_moment(sums, x, x, z)
            xzz = third_moment(sums, x, z, z)
            zzz = third_moment(sums, z, z, z)
        out[field, 0] = weight * (a0 * sums[0] + a2 * yy)
        out[field, 1] = weight * (a1 * vx + 3 * a3 * xyy)
        out[field, 2] = weight * (a1 * vz + 3 * a3 * zyy)
        out[field, 3] = weight * (a2 * (xx - yy))
        out[field, 4] = weight * (2 * a2 * xz)
        out[field, 5] = weight * (a2 * (zz - yy))
        out[field, 6] = weight * (a3 * (xxx - 3 * xyy))
        out[field, 7] = weight * (3 * a3 * (xxz - zyy))
        out[field, 8] = weight * (3 * a3 * (xzz - xyy))
        out[field, 9] = weight * (a3 * (zzz - 3 * zyy))


@njit(cache=True, inline='always')
def add_look_monomials(row: np.ndarray, fields: tuple, w0: float, w2: float, lx: float, ly: float, lz: float,
                       powers: np.ndarray, monomials: int) -> None:
    r"""Add :math:`w\,l_x^i l_y^j l_z^k` of both fields to the sums of a group (step 2).

    Parameters
    ----------
    row : array
        Sums of a group, changed in place.
    fields : tuple of int
        First column of field 0 and of field 2; each field takes ``monomials``.
    w0, w2 : float
        Light of the two fields.
    lx, ly, lz : float
        OM axis in the frame of the pencil.
    powers : (3, 4) array
        Work space for the powers 0-3 of the three components.
    monomials : int
        Monomials to add: 10 (degree 2, a cubic term :math:`a_3 = 0`) or 20.

    Returns
    -------
    None

    Example
    -------
    >>> row = np.zeros(20)
    >>> add_look_monomials(row=row, fields=(0, 10), w0=2.0, w2=0.0, lx=0.6, ly=0.0, lz=0.8, powers=np.empty((3, 4)),
    ...     monomials=10)
    >>> row[:4].round(6).tolist()
    [2.0, 1.2, 0.0, 1.6]
    """
    for a in range(3):
        powers[a, 0] = 1.
    for k in range(1, 4):
        powers[0, k] = powers[0, k - 1] * lx
        powers[1, k] = powers[1, k - 1] * ly
        powers[2, k] = powers[2, k - 1] * lz
    for m in range(monomials):
        exponent = EXPONENTS[m]
        factor = powers[0, exponent[0]] * powers[1, exponent[1]] * powers[2, exponent[2]]
        row[fields[0] + m] += w0 * factor
        row[fields[1] + m] += w2 * factor
