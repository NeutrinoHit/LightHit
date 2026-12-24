r"""Compiled reading and folding of the glass geometry for partial spectra and the primary-track tables.

Why
---
:meth:`lighthit.receiver_geometry.ReceiverGeometry.fold` reads one pencil in
numpy. A source that radiates in part of the spectrum has thousands of
pencil groups per OM, and the tables of the primary track
(:mod:`lighthit.receiver_segment`) fold millions of pencils. These compiled
functions read the geometry rows of many groups and fold them band by band
with the same formulas.

Notation
--------
=========================  =============================================  ==================
symbol                     name in the code                               unit
=========================  =============================================  ==================
:math:`r,\ \theta`         ``r``, ``theta``: distance and                 m, rad
                           angle of a pencil
:math:`R`                  ``R``, glass radius                            m
:math:`\rho`               ``rho``, :math:`r/R`                           1
:math:`D_m(S)`             the m-th moment of the arrival                 1
                           direction of the first entries into
                           the unit glass sphere of the light
                           scattered up to the path :math:`S`,
                           times :math:`\rho` (``*_cdf``,
                           ``*_total``, ``hit_entry`` of the
                           geometry); :math:`m = 0 \ldots 9`
                           in the order of
                           :data:`lighthit.receiver_first.MOMENT_POWERS`
:math:`u_k`                :math:`u_{max} k/(K - 1)`,                     1
                           :math:`k = 0 \ldots K - 1`
:math:`u_{max}`            ``maximum`` (``u_max`` in the                  1
                           internal helpers)
:math:`\epsilon_{max}`     ``max_excess``, longest excess                 glass radii
                           path of a missing pencil
:math:`S_k`                :math:`\rho - 1 + w\sinh u_k`,                 glass radii
                           path grid
:math:`w`                  :func:`unit_path_width`                        glass radii
:math:`S_e`                path to the glass entry of a                   glass radii
                           hitting pencil
:math:`S_{end}`            ``path_end``:                                  glass radii
                           :math:`\sqrt{\rho^2 - 1}` (hit),
                           :math:`\rho + \epsilon_{max}` (miss)
:math:`R S_{end}`          the path in metres, as passed                  m
                           to the folds
:math:`c_m`                weights of the moments of a group:             1
                           acceptance times the field
                           weights of the band,
                           :math:`c_m = M_{0m} s_0 + M_{2m} s_2`
                           (``weight_field0``, ``weight_field2``
                           are :math:`s_0, s_2` of the band)
=========================  =============================================  ==================

The paths of the geometry rows are in glass radii; the folds read metres.
With the profile of the unit sphere :math:`F = D/\rho` in 1/(glass radius),
the profile in 1/m is :math:`F/R = D/(\rho R)`; this is the factor
``scale`` of the code.

Method
------
1. **Cell** (:func:`lighthit._receiver_first_lookup.atlas_cell` with
   :math:`v = 1`, only the cell is used; :func:`pencil_path` adds
   :math:`\rho`, :math:`S_{end}`, :math:`w` and the rows of the branch).
2. **Profile** (:func:`moment_profile`, :func:`contracted_profile`): the bilinear rows at the path nodes
   :math:`S_k` below :math:`S_{end}`, then the total at :math:`S_{end}`, in
   metres, over :math:`\rho R`
   (:meth:`lighthit.receiver_geometry.ReceiverGeometry.profile` in numpy);
   :func:`contracted_profile` first contracts the ten moments with
   :math:`c_m`, and :func:`fold_weighted_pencil` does so for the linear fold. Nodes that coincide in metres keep the last
   value, except the first node of the profile, which keeps its own value.
3. **Fold of the cubic profile** (:func:`sum_geometry_groups`): the PCHIP of
   the contracted profile (:func:`pchip_coefficients`; with the entry path
   :math:`S_e` inserted for a hitting pencil) folded analytically
   (:func:`lighthit._receiver_geometry_fold.fold_coefficients`) at the
   edges shifted by the group clock, with the clock window of the group;
   a missing pencil adds the bound of its tail beyond :math:`S_{end}`,

   .. math::
       \sum_m |c_m|\,\mu_s\,2\pi p_{max}\,e^{-\mu_t R S_{end}}/R .
4. **Fold of the linear profile** (:func:`fold_linear_moments`): the
   profile linear between the nodes; the density of a panel is constant,
   so

   .. math::
       \int_{S_i}^{S_{i+1}} e^{-\mu_t S}\,dD
       = e^{-\mu_t S_i}\,\frac{1 - e^{-z}}{z}\,(D_{i+1} - D_i),
       \qquad z = \mu_t (S_{i+1} - S_i).

   A linear profile stays positive in every bin; it is used for the tables
   of the primary track (:func:`sum_linear_pencils`), whose cubic
   acceptance enters through the ten moments, linear in the profile
   (:func:`look_weights`). Several looks share one profile and one fold;
   each look contracts the folded moments with its own weights.

The end of the profile, :math:`S_{end}`, of a hitting pencil is the tangent
length :math:`\sqrt{\rho^2 - 1}`. It is the largest entry path
:math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}` over all
hitting angles: the pencil at the tangent angle
(:math:`\rho\sin\theta = 1`) touches the sphere after
:math:`\rho\cos\theta = \sqrt{\rho^2 - 1}`, and for smaller
:math:`\theta` the entry is nearer. One end therefore serves every hitting
pencil of the row. The profile :math:`D_m(S)` of a given hitting pencil has
its kink at its own :math:`S_e \le S_{end}`; between :math:`S_e` and
:math:`S_{end}` it keeps accumulating the light of the rest of the path.

The PCHIP of step 3 is the scipy ``PchipInterpolator`` on a scalar profile;
``tests/test_receiver_geometry.py`` compares the two.

See ``docs/order1-tables.md`` for the place of these kernels in the tables
of the primary track.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ._receiver_first_lookup import MOMENTS, atlas_cell, bilinear
from ._receiver_geometry_fold import fold_coefficients

#: Speed passed to :func:`lighthit._receiver_first_lookup.atlas_cell`; only
#: the cell is used, not its time map.
UNIT_SPEED = 1.

#: Value of :attr:`PencilPath.entry` of a missing pencil, which has no entry.
NO_ENTRY = -1.


class GeometryBins(NamedTuple):
    """Charge, time bins and tail bound of the groups of one OM (:func:`sum_geometry_groups`).

    Attributes
    ----------
    charge : float
        Charge, before the collection area.
    bins : (E - 1,) array
        Charge per time bin.
    tail_bound : float
        Bound of the light of the missing groups beyond :math:`S_{end}`.
    """
    charge: float
    bins: np.ndarray
    tail_bound: float


class PencilPath(NamedTuple):
    """Cell, path scales and rows of one pencil (:func:`pencil_path`).

    Attributes
    ----------
    hit : bool
        Whether the pencil hits the glass (the hit branch of the rows).
    i, j : int
        Lower corner of the cell: radial row and angular row.
    radial_fraction, angular_fraction : float
        Fractions towards rows ``i + 1`` and ``j + 1``.
    rho : float
        :math:`\\rho = r/R`.
    path_end : float
        :math:`S_{end}`, glass radii.
    width : float
        :math:`w`, glass radii.
    entry : float
        :math:`S_e`, glass radii; ``NO_ENTRY`` for a missing pencil.
    scale : float
        :math:`1/(\\rho R)`, 1/m: turns :math:`D_m` into the profile in 1/m.
    cdf : (I, J, K, 10) array
        Rows :math:`D_m(S_k)` of the branch.
    total : (I, J, 10) array
        Rows :math:`D_m(S_{end})` of the branch.
    """
    hit: bool
    i: int
    j: int
    radial_fraction: float
    angular_fraction: float
    rho: float
    path_end: float
    width: float
    entry: float
    scale: float
    cdf: np.ndarray
    total: np.ndarray


class PathMoments(NamedTuple):
    """Ten cumulative moments on the path nodes of a pencil (:func:`moment_profile`).

    Attributes
    ----------
    path_m : (P,) array
        Path nodes, m.
    moments : (P, 10) array
        :math:`D_m/(\\rho R)`, 1/m.
    hit : bool
        Whether the pencil hits the glass.
    """
    path_m: np.ndarray
    moments: np.ndarray
    hit: bool


class ContractedProfile(NamedTuple):
    """Contracted cumulative profile with the entry node (:func:`contracted_profile`).

    Attributes
    ----------
    path_m : (P,) array
        Path nodes, m, increasing.
    values : (P,) array
        :math:`\\sum_m c_m D_m/(\\rho R)`, 1/m.
    """
    path_m: np.ndarray
    values: np.ndarray


class LinearFold(NamedTuple):
    """Charge and cumulative charge of a linear profile (:func:`fold_linear_moments`).

    Attributes
    ----------
    charge : (M,) array
        :math:`\\mu_s\\int e^{-\\mu_t S}\\,dD_m`.
    cdf : (T, M) array
        The same up to :math:`S = vt` at every edge.
    """
    charge: np.ndarray
    cdf: np.ndarray


class LookCharges(NamedTuple):
    """Charge and time bins of every look at one receiver, per segment (:func:`sum_linear_pencils`).

    Attributes
    ----------
    charge : (S, L) array
        Charge per segment and look, before the collection area.
    bins : (S, L, E - 1) array
        Charge per segment, look and time bin.
    """
    charge: np.ndarray
    bins: np.ndarray


@njit(cache=True, inline='always')
def end_slope(h_near: float, h_far: float, delta_near: float, delta_far: float) -> float:
    r"""Slope of the PCHIP at an end node, from the two nearest panels.

    With the widths :math:`h_0, h_1` and the secants :math:`\delta_0,
    \delta_1` of the two panels next to the end (``near`` is the panel that
    touches the end):

    .. math:: d = \frac{(2h_0 + h_1)\,\delta_0 - h_0\,\delta_1}{h_0 + h_1} .

    It is set to 0 when it points against :math:`\delta_0`, and limited to
    :math:`3\delta_0` when the two secants change sign and :math:`|d|`
    exceeds :math:`3|\delta_0|` (Fritsch and Butland 1984, as in scipy
    ``PchipInterpolator``).

    Parameters
    ----------
    h_near, h_far : float
        :math:`h_0, h_1`, widths of the end panel and of the next one.
    delta_near, delta_far : float
        :math:`\\delta_0, \\delta_1`, their secants.

    Returns
    -------
    float

    Example
    -------
    On a straight line the slope is the secant:

    >>> end_slope(h_near=1.0, h_far=2.0, delta_near=2.0, delta_far=2.0)
    2.0
    """
    slope = ((2 * h_near + h_far) * delta_near - h_near * delta_far) / (h_near + h_far)
    if slope * delta_near <= 0:
        slope = 0.
    elif delta_near * delta_far <= 0 and abs(slope) > 3 * abs(delta_near):
        slope = 3 * delta_near
    return slope


@njit(cache=True)
def pchip_coefficients(path: np.ndarray, values: np.ndarray) -> np.ndarray:
    r"""Step 3: coefficients of the monotone cubic (PCHIP) of a scalar profile on a nonuniform grid.

    The slopes of Fritsch and Butland (1984, SIAM J. Sci. Stat. Comput. 5,
    300), as in scipy ``PchipInterpolator``. With the panel widths
    :math:`h_i = S_{i+1} - S_i` and the secants
    :math:`\delta_i = (D_{i+1} - D_i)/h_i`:

    .. math::
        d_i = \frac{w_1 + w_2}{w_1/\delta_{i-1} + w_2/\delta_i}, \qquad
        w_1 = 2h_i + h_{i-1}, \quad w_2 = h_i + 2h_{i-1}

    at an interior node (0 where :math:`\delta_{i-1}\delta_i \le 0`), and
    :func:`end_slope` at the two ends. On the panel :math:`i`, with
    :math:`s = S - S_i`, the cubic is
    :math:`c_0 s^3 + c_1 s^2 + c_2 s + c_3` with

    .. math::
        c_0 = \frac{d_i + d_{i+1} - 2\delta_i}{h_i^2}, \quad
        c_1 = \frac{3\delta_i - 2d_i - d_{i+1}}{h_i}, \quad
        c_2 = d_i, \quad c_3 = D_i .

    Parameters
    ----------
    path : (P,) array
        Increasing nodes.
    values : (P,) array
        Profile at the nodes.

    Returns
    -------
    (4, P - 1, 1) array
        scipy layout, :math:`c_0 \ldots c_3` on the first axis.

    Example
    -------
    A straight line stays a straight line:

    >>> pchip_coefficients(np.array([0.0, 1.0, 3.0]), np.array([0.0, 2.0, 6.0]))[:, :, 0].tolist()
    [[0.0, 0.0], [0.0, 0.0], [2.0, 2.0], [0.0, 2.0]]
    """
    h = np.diff(path)
    delta = np.diff(values) / h
    n = len(values)
    slope = np.zeros(n)
    for i in range(1, n - 1):
        if delta[i - 1] * delta[i] > 0:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            slope[i] = (w1 + w2) / (w1 / delta[i - 1] + w2 / delta[i])
    if n == 2:
        slope[:] = delta[0]
    else:
        slope[0] = end_slope(h_near=h[0], h_far=h[1], delta_near=delta[0], delta_far=delta[1])
        slope[n - 1] = end_slope(h_near=h[n - 2], h_far=h[n - 3], delta_near=delta[n - 2],
                                 delta_far=delta[n - 3])
    coeff = np.empty((4, n - 1, 1))
    for i in range(n - 1):
        coeff[0, i, 0] = (slope[i] + slope[i + 1] - 2 * delta[i]) / (h[i] * h[i])
        coeff[1, i, 0] = (3 * delta[i] - 2 * slope[i] - slope[i + 1]) / h[i]
        coeff[2, i, 0] = slope[i]
        coeff[3, i, 0] = values[i]
    return coeff


@njit(cache=True, inline='always')
def unit_path_width(rho: float, theta: float, g: float) -> float:
    r"""Path scale :math:`w` of a geometry row, in glass radii.

    .. math:: w = 1 + \frac\rho2|\sin\theta|\frac{1 - |g|}{1 + |g|} + \frac\rho4(1 - \cos\theta),

    :func:`lighthit._receiver_first_lookup.path_width` with :math:`R = 1`,
    in the order of operations the geometry was built with
    (:meth:`lighthit.receiver_geometry.ReceiverGeometry.build`). The first
    term is the crossing of the glass (it keeps :math:`w \ge 1`, which the
    path grid needs); the second is the path beside the straight line that
    a scattering adds at the broadside, with the typical angle
    :math:`(1 - |g|)/(1 + |g|)` (small for forward scattering, 1 for
    isotropic);
    the third is the detour of a pencil turned away from the OM. The
    coefficients 1/2 and 1/4 set a scale of the path grid, not a result;
    the folds are meant not to depend on them beyond the interpolation error
    of the grid (no test varies them; the coefficients are fixed by the
    geometry that was built with them).

    Parameters
    ----------
    rho : float
        :math:`\rho`.
    theta : float
        Angle, rad.
    g : float
        HG asymmetry.

    Returns
    -------
    float
        :math:`w`, glass radii.

    Example
    -------
    A pencil at :math:`\rho = 10` pointing away from the OM
    (:math:`\theta = \pi`, :math:`\sin\theta = 0`, :math:`\cos\theta = -1`):
    :math:`w = 1 + 10/4 \cdot 2 = 6`:

    >>> unit_path_width(10.0, math.pi, 0.9)
    6.0
    """
    return 1 + .5 * rho * abs(math.sin(theta)) * (1 - abs(g)) / (1 + abs(g)) + .25 * rho * (1 - math.cos(theta))


@njit(cache=True, inline='always')
def unit_entry_path(rho: float, theta: float) -> float:
    r"""Step 3: the path :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}` to the glass entry, glass radii.

    The pencil from the distance :math:`\rho` crosses the unit sphere
    first at the distance :math:`S_e` along the pencil: the near root of
    :math:`|{\rm pencil}(S)|^2 = 1`.

    The compiled twin of :func:`lighthit.receiver_geometry.entry_path`
    (numpy): the two stay apart because ``np.sin`` and ``math.sin`` may
    differ in the last bit, and each keeps the numbers of its caller.

    Parameters
    ----------
    rho : float
        :math:`\rho`.
    theta : float
        Angle of a hitting pencil, rad.

    Returns
    -------
    float

    Example
    -------
    A pencil aimed at the centre from :math:`\rho = 3` enters after
    :math:`3 - 1 = 2` glass radii:

    >>> unit_entry_path(3.0, 0.0)
    2.0
    """
    impact = rho * math.sin(theta)
    return rho * math.cos(theta) - math.sqrt(max(0., 1 - impact * impact))


@njit(cache=True, inline='always')
def unit_tail_bound(weight: float, g: float, R: float, scattering_per_m: float, extinction_per_m: float,
                    path_end_m: float, phase_max: float | None = None) -> float:
    r"""Step 3: the bound of the light of a missing pencil beyond :math:`S_{end}`.

    .. math::
        \sum_m |c_m|\,\mu_s\,2\pi p_{max}\,e^{-\mu_t R S_{end}}/R, \qquad
        p_{max} = \frac{1 + |g|}{4\pi(1 - |g|)^2} .

    The exponent uses the path in metres, :math:`R S_{end}`, because
    :math:`\mu_t` is in 1/m; ``path_end_m`` is that path.

    Derivation. For every moment :math:`|d_x^i d_z^j| \le 1`, so the light
    of the moment :math:`m` scattered beyond :math:`S_{end}` is at most
    :math:`|c_m|\,\mu_s e^{-\mu_t R S_{end}}` times the total
    :math:`F_{00}(\infty)` of the unit profile: the exponential is largest at
    the start of the tail and the integral over the path beyond it is
    bounded by the whole profile, so no factor :math:`1/\mu_t` appears. The
    HG phase function is at most :math:`p_{max}`, and the solid angle of
    the azimuth around the pencil is :math:`2\pi`. The sphere seen from a
    distance :math:`D` covers the solid angle
    :math:`2\pi(1 - \sqrt{1 - R^2/D^2}) \le 2\pi R^2/D^2`, so per
    collection area :math:`\pi R^2` at most :math:`2/D^2`, and along the
    pencil up to its entry :math:`\int d\ell/D^2 \le \pi/R`; this gives
    :math:`F_{00}(\infty) \le 2\pi p_{max}/R` (the same bound as
    :func:`lighthit.receiver_geometry.tail_bound`). Summing the moments
    gives :math:`\sum_m |c_m|` (``weight``).

    The compiled twin of :func:`lighthit.receiver_geometry.tail_bound`
    (numpy): numba and numpy may round :math:`(1 - |g|)^2` differently, so
    each keeps the numbers of its caller.

    Parameters
    ----------
    weight : float
        :math:`\sum_m |c_m|`.
    g : float
        HG asymmetry.
    R : float
        Glass radius, m.
    scattering_per_m, extinction_per_m : float
        :math:`\mu_s` and :math:`\mu_t`, 1/m.
    path_end_m : float
        :math:`R S_{end}`, m.
    phase_max : float, optional
        :math:`p_{max}` of a function other than HG
        (:attr:`lighthit.receiver_geometry.ReceiverGeometry.tail_phase_max`), 1/sr.

    Returns
    -------
    float
        In the unit of :math:`c_m` times 1/m\ :sup:`2`.

    Example
    -------
    For :math:`g = 0`, :math:`p_{max} = 1/(4\pi)`, so :math:`2\pi p_{max} = 1/2`
    and the bound is :math:`\mu_s e^{-\mu_t R S_{end}}/2` for :math:`R = 1`:

    >>> round(unit_tail_bound(weight=1.0, g=0.0, R=1.0, scattering_per_m=1.0, extinction_per_m=0.0, path_end_m=0.0), 12)
    0.5
    >>> bound = unit_tail_bound(weight=1.0, g=0.0, R=1.0, scattering_per_m=1.0, extinction_per_m=0.1, path_end_m=10.0)
    >>> bool(abs(bound - 0.5 * math.exp(-1.0)) < 1e-15)
    True
    """
    largest = (1 + abs(g)) / (4 * math.pi * (1 - abs(g)) ** 2) if phase_max is None else phase_max
    return weight * scattering_per_m * 2 * math.pi * largest / R * math.exp(-extinction_per_m * path_end_m)


@njit(cache=True, inline='always')
def pencil_in_atlas(r: float, R: float, log_radii: np.ndarray) -> bool:
    r"""Whether a pencil at the distance :math:`r` lies inside the radial rows of the geometry.

    The pencil must be outside the glass, :math:`r > R`, and
    :math:`\ln r` must lie between the first and the last row of
    ``log_radii``.

    Parameters
    ----------
    r : float
        Distance, m.
    R : float
        Glass radius, m.
    log_radii : (I,) array
        :math:`\ln(\rho_i R)` of the rows.

    Returns
    -------
    bool

    Example
    -------
    >>> rows = np.log(np.array([2.0, 4.0]))
    >>> pencil_in_atlas(3.0, 1.0, rows), pencil_in_atlas(5.0, 1.0, rows)
    (True, False)
    """
    return not (r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1])


@njit(cache=True, inline='always')
def path_node(rho: float, width: float, u_max: float, k: int, node_count: int) -> float:
    r"""Node :math:`S_k = \rho - 1 + w\sinh u_k` of the path grid, glass radii.

    With :math:`u_k = u_{max} k/(K - 1)`: uniform in :math:`u`, so dense
    near the pencil start and geometric far from it.

    Parameters
    ----------
    rho : float
        :math:`\rho`.
    width : float
        :math:`w`.
    u_max : float
        :math:`u_{max}`.
    k : int
        Node, :math:`0 \ldots K - 1`.
    node_count : int
        :math:`K`.

    Returns
    -------
    float

    Example
    -------
    The first node is the near edge of the glass, :math:`\rho - 1`, and the
    last is :math:`\rho - 1 + w\sinh u_{max}`:

    >>> path_node(rho=10.0, width=2.0, u_max=1.0, k=0, node_count=5)
    9.0
    >>> bool(abs(path_node(rho=10.0, width=2.0, u_max=1.0, k=4, node_count=5) - (9.0 + 2.0 * math.sinh(1.0))) < 1e-15)
    True
    """
    return rho - 1 + width * math.sinh(u_max * k / (node_count - 1))


@njit(cache=True)
def grid_node_count(pencil: PencilPath, u_max: float) -> int:
    r"""Number of the grid nodes :math:`S_k` of a pencil that lie below :math:`S_{end}`.

    The nodes increase with :math:`k`, so these are the first ones. The
    profile of a pencil is read at them, then at :math:`S_{end}`.

    Parameters
    ----------
    pencil : PencilPath
        From :func:`pencil_path`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    int
        Between 0 and :math:`K`.

    Example
    -------
    A missing pencil at :math:`\rho = 11` has its end at
    :math:`\rho + \epsilon_{max} = 61`. Its scale is :math:`w = 9.9`
    (:func:`unit_path_width`). With :math:`u_{max} = \operatorname{arcsinh} 62`
    and :math:`K = 5` the nodes are :math:`S_0 = 10`, :math:`S_1 \approx 25`,
    :math:`S_2 \approx 64 > 61`; with :math:`u_{max} = 0` all five nodes sit at
    :math:`\rho - 1 = 10`:

    >>> pencil = pencil_path(r=11.0, theta=2.0, R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])),
    ...     max_excess=50.0, hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)))
    >>> grid_node_count(pencil, float(np.arcsinh(62.0))), grid_node_count(pencil, 0.0)
    (2, 5)
    """
    node_count = pencil.cdf.shape[2]
    below_end = 0
    for k in range(node_count):
        if path_node(rho=pencil.rho, width=pencil.width, u_max=u_max, k=k, node_count=node_count) >= pencil.path_end:
            break
        below_end += 1
    return below_end


@njit(cache=True)
def pencil_path(r: float, theta: float, R: float, g: float, log_radii: np.ndarray, max_excess: float,
                hit_cdf: np.ndarray, hit_total: np.ndarray, miss_cdf: np.ndarray,
                miss_total: np.ndarray) -> PencilPath:
    r"""Step 1: the cell of a pencil, its path scales and the rows of its branch.

    .. math::
        S_{end} = \sqrt{(\rho - 1)(\rho + 1)} \ (\text{hit}), \qquad
        S_{end} = \rho + \epsilon_{max} \ (\text{miss}),

    with :math:`w` from :func:`unit_path_width` and :math:`S_e` from
    :func:`unit_entry_path` for a hitting pencil. The hit end is the tangent
    length, the largest entry path of all hitting angles (see the module
    docstring), so every hitting pencil of a row ends at or beyond its
    entry; the miss end is the longest path :math:`\epsilon_{max}` beyond
    the near edge of the glass that the geometry rows hold.

    Parameters
    ----------
    r, theta : float
        Distance (m) and angle (rad) of the pencil.
    R, g, log_radii, max_excess, hit_cdf, hit_total, miss_cdf, miss_total
        As in :func:`sum_geometry_groups`.

    Returns
    -------
    PencilPath

    Example
    -------
    A pencil 11 m from a glass of 1 m, aimed at the centre, hits it. It
    enters after :math:`\rho - 1 = 10` radii, and the path ends at the
    tangent, :math:`\sqrt{\rho^2 - 1} = \sqrt{120}`:

    >>> pencil = pencil_path(r=11.0, theta=0.0, R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])),
    ...     max_excess=50.0, hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.zeros((2, 3, 10)))
    >>> pencil.hit, pencil.entry, bool(abs(pencil.path_end - 120.0 ** .5) < 1e-12)
    (True, 10.0, True)
    """
    cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_total.shape[1],
                      miss_nodes=miss_total.shape[1], g=g, speed_max=UNIT_SPEED)
    hit = cell.hit
    rho = r / R
    path_end = math.sqrt((rho - 1) * (rho + 1)) if hit else rho + max_excess
    entry = unit_entry_path(rho, theta) if hit else NO_ENTRY
    cdf = hit_cdf if hit else miss_cdf
    total = hit_total if hit else miss_total
    return PencilPath(hit=hit, i=cell.i, j=cell.j, radial_fraction=cell.radial_fraction,
                      angular_fraction=cell.angular_fraction, rho=rho, path_end=path_end,
                      width=unit_path_width(rho, theta, g), entry=entry, scale=1 / (rho * R),
                      cdf=cdf, total=total)


@njit(cache=True, inline='always')
def contracted_row(data: np.ndarray, i: int, j: int, radial_fraction: float, angular_fraction: float,
                   weights: np.ndarray, factor: float) -> float:
    r"""Step 2: :math:`\text{factor}\cdot\sum_m c_m D_m` of the bilinear cell.

    Parameters
    ----------
    data : (I, J, 10) array
        One node of the rows.
    i, j : int
        Lower corner.
    radial_fraction, angular_fraction : float
        Fractions towards ``i + 1`` and ``j + 1``.
    weights : (10,) array
        :math:`c_m`.
    factor : float
        :math:`1/(\rho R)`.

    Returns
    -------
    float

    Example
    -------
    Rows equal to 1 everywhere interpolate to 1; the ten weights 0.5 sum
    to 5, and the factor 2 makes 10:

    >>> contracted_row(data=np.ones((2, 2, 10)), i=0, j=0, radial_fraction=0.5, angular_fraction=0.5,
    ...     weights=np.full(10, 0.5), factor=2.0)
    10.0
    """
    value = 0.
    for m in range(MOMENTS):
        value += weights[m] * bilinear(table=data, i=i, j=j, tail=(m,), radial_fraction=radial_fraction,
                                       angular_fraction=angular_fraction)
    return value * factor


@njit(cache=True)
def merge_coincident_nodes(path_m: np.ndarray, values: np.ndarray, used: int) -> int:
    r"""Drop the nodes that do not advance in metres, in place; returns the number of nodes kept.

    A node that coincides with the previous kept node (it is not larger)
    gives its value to that node, so the last value of a group of equal
    nodes survives. The first node keeps its own value: it is the start of
    the profile.

    Parameters
    ----------
    path_m : (P,) array
        Nodes, m, non-decreasing; the first ``used`` are read.
    values : (P,) or (P, M) array
        Profile at the nodes; compacted together with ``path_m``.
    used : int
        Number of nodes.

    Returns
    -------
    int
        Number of distinct nodes, at the front of both arrays.

    Example
    -------
    The nodes 0, 1, 1, 2 with values 0, 1, 5, 7 become 0, 1, 2 with values
    0, 5, 7:

    >>> path_m = np.array([0.0, 1.0, 1.0, 2.0])
    >>> values = np.array([0.0, 1.0, 5.0, 7.0])
    >>> keep = merge_coincident_nodes(path_m, values, 4)
    >>> keep, path_m[:keep].tolist(), values[:keep].tolist()
    (3, [0.0, 1.0, 2.0], [0.0, 5.0, 7.0])

    Rows of several columns are moved as a whole:

    >>> path_m = np.array([0.0, 1.0, 1.0])
    >>> values = np.array([[0.0, 0.0], [1.0, 2.0], [5.0, 6.0]])
    >>> keep = merge_coincident_nodes(path_m, values, 3)
    >>> keep, values[:keep].tolist()
    (2, [[0.0, 0.0], [5.0, 6.0]])
    """
    keep = 1
    for k in range(1, used):
        if path_m[k] > path_m[keep - 1]:
            path_m[keep] = path_m[k]
            values[keep] = values[k]
            keep += 1
        elif keep > 1:
            values[keep - 1] = values[k]
    return keep


@njit(cache=True)
def contracted_profile(pencil: PencilPath, hit_entry: np.ndarray, weights: np.ndarray, R: float,
                       u_max: float) -> ContractedProfile:
    r"""Step 2: the profile of a pencil contracted with :math:`c_m`, with the entry node, in metres.

    The nodes are :math:`R S_k` below :math:`S_{end}`, then
    :math:`R S_{end}`; the values are :math:`\sum_m c_m D_m/(\rho R)`. For a
    hitting pencil the node :math:`S_e` is inserted in order, where the
    profile has a kink, just before the first grid node that lies beyond it.
    If :math:`S_e` lies beyond the last grid node below :math:`S_{end}`
    (a grazing pencil, :math:`S_e \to S_{end}`), no grid node follows it and
    the kink is not inserted; the last panel is then interpolated across it.
    Nodes that coincide in metres keep the last value, except the first
    node, which keeps its own value.

    Parameters
    ----------
    pencil : PencilPath
        From :func:`pencil_path`.
    hit_entry : (I, J, 10) array
        Rows :math:`D_m(S_e)` of the hit branch.
    weights : (10,) array
        :math:`c_m`.
    R, u_max : float
        Glass radius (m) and :math:`u_{max}`.

    Returns
    -------
    ContractedProfile

    Example
    -------
    A missing pencil with all-zero rows below the end and total 1: the
    profile is 0 up to :math:`S_{end}` and :math:`c_0/(\rho R)` there
    (here :math:`\rho R = 11`):

    >>> rows = dict(hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)))
    >>> pencil = pencil_path(r=11.0, theta=2.0, R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])),
    ...     max_excess=50.0, **rows)
    >>> profile = contracted_profile(pencil, hit_entry=np.zeros((2, 3, 10)),
    ...     weights=np.eye(10)[0], R=1.0, u_max=float(np.arcsinh(62.0)))
    >>> float(profile.path_m[0]), float(profile.path_m[-1]), bool(abs(profile.values[-1] * 11 - 1.0) < 1e-15)
    (10.0, 61.0, True)
    """
    node_count = pencil.cdf.shape[2]
    below_end = grid_node_count(pencil, u_max)
    path_m = np.empty(below_end + 2)
    values = np.empty(below_end + 2)
    used = 0
    inserted = False
    for k in range(below_end):
        path = path_node(rho=pencil.rho, width=pencil.width, u_max=u_max, k=k, node_count=node_count)
        if pencil.hit and not inserted and path > pencil.entry > pencil.rho - 1:
            path_m[used] = pencil.entry * R
            values[used] = contracted_row(data=hit_entry, i=pencil.i, j=pencil.j,
                                          radial_fraction=pencil.radial_fraction,
                                          angular_fraction=pencil.angular_fraction, weights=weights,
                                          factor=pencil.scale)
            used += 1
            inserted = True
        path_m[used] = path * R
        values[used] = contracted_row(data=pencil.cdf[:, :, k, :], i=pencil.i, j=pencil.j,
                                      radial_fraction=pencil.radial_fraction,
                                      angular_fraction=pencil.angular_fraction, weights=weights,
                                      factor=pencil.scale)
        used += 1
    path_m[used] = pencil.path_end * R
    values[used] = contracted_row(data=pencil.total, i=pencil.i, j=pencil.j,
                                  radial_fraction=pencil.radial_fraction,
                                  angular_fraction=pencil.angular_fraction, weights=weights,
                                  factor=pencil.scale)
    used += 1
    keep = merge_coincident_nodes(path_m=path_m, values=values, used=used)
    return ContractedProfile(path_m=path_m[:keep], values=values[:keep])


@njit(cache=True, inline='always')
def add_bin_charges(bins: np.ndarray, cdf: np.ndarray, column: int) -> None:
    r"""Add the charge per time bin, the difference of the cumulative charge at the edges, in place.

    Parameters
    ----------
    bins : (E - 1,) array
        Charge per time bin; incremented.
    cdf : (E, M) array
        Cumulative charge at the :math:`E` edges.
    column : int
        Moment :math:`m` of ``cdf`` to read.

    Returns
    -------
    None

    Example
    -------
    >>> bins = np.zeros(2)
    >>> add_bin_charges(bins, np.array([[0.0], [1.0], [3.0]]), 0)
    >>> bins.tolist()
    [1.0, 2.0]
    """
    for edge in range(len(bins)):
        bins[edge] += cdf[edge + 1, column] - cdf[edge, column]


@njit(cache=True)
def sum_geometry_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                        moments: np.ndarray, edges: np.ndarray, R: float, g: float, log_radii: np.ndarray,
                        maximum: float, max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray,
                        hit_entry: np.ndarray, miss_cdf: np.ndarray, miss_total: np.ndarray,
                        extinction_per_m: np.ndarray, scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray,
                        weight_field0: np.ndarray, weight_field2: np.ndarray,
                        phase_max: float | None = None) -> GeometryBins:
    r"""Steps 1-3 for the groups of one OM and every band: charge, time bins and tail bound.

    For each group and band the weights are
    :math:`c_m = M_{0m}\,s_0 + M_{2m}\,s_2`, with :math:`M_{0m}, M_{2m}`
    the arrival moments of the two Cherenkov fields (with the acceptance)
    and :math:`s_0, s_2` the band weights of the fields.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        Distance (m), angle (rad), clock (ns) and uniform clock width (ns)
        of the groups.
    moments : (G, 2, 10) array
        Arrival moments :math:`M_{0m}, M_{2m}` of the two Cherenkov fields
        with the acceptance.
    edges : (E,) array
        Time edges, ns; empty for the charge only.
    R, g : float
        Glass radius (m) and HG asymmetry.
    log_radii : (I,) array
        :math:`\ln(\rho_i R)` of the geometry rows.
    maximum, max_excess : float
        :math:`u_{max}` and :math:`\epsilon_{max}` of the geometry.
    hit_cdf, miss_cdf : (I, J, K, 10) arrays
        Rows :math:`D_m(S_k)` of the hit and of the miss branch.
    hit_total, miss_total : (I, J, 10) arrays
        Rows :math:`D_m(S_{end})` of the two branches.
    hit_entry : (I, J, 10) array
        Rows :math:`D_m(S_e)` of the hit branch.
    extinction_per_m, scattering_per_m, speed_m_per_ns : (B,) arrays
        :math:`\mu_t`, :math:`\mu_s` (1/m) and :math:`v` (m/ns) of the bands.
    weight_field0, weight_field2 : (B,) arrays
        :math:`s_0` and :math:`s_2`: weights of the two fields in each band.
    phase_max : float, optional
        As in :func:`unit_tail_bound`.

    Returns
    -------
    GeometryBins

    Notes
    -----
    A pencil outside the radial rows raises ``ValueError``.

    Example
    -------
    One missing pencil with no attenuation, rows that are 0 below the end
    and 1 at :math:`S_{end}`, :math:`c = (1, 0, \ldots)`: the charge is
    :math:`\mu_s c_0/(\rho R) = 0.02/11`, and the tail bound for
    :math:`g = 0` is :math:`\mu_s/2 = 0.01`:

    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> result = sum_geometry_groups(radii=np.array([11.0]), angles=np.array([2.0]), clocks=np.zeros(1),
    ...     spreads=np.zeros(1), moments=moments, edges=np.zeros(0), R=1.0, g=0.0,
    ...     log_radii=np.log(np.array([10.0, 12.0])), maximum=float(np.arcsinh(62.0)), max_excess=50.0,
    ...     hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)), hit_entry=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)), extinction_per_m=np.zeros(1),
    ...     scattering_per_m=np.array([0.02]), speed_m_per_ns=np.array([0.22]), weight_field0=np.ones(1),
    ...     weight_field2=np.zeros(1))
    >>> round(result.charge * 11 / 0.02, 12), round(result.tail_bound, 12)
    (1.0, 0.01)
    """
    charge = 0.
    bins = np.zeros(max(0, len(edges) - 1))
    tail = 0.
    for group in range(len(radii)):
        r = radii[group]
        theta = angles[group]
        if not pencil_in_atlas(r, R, log_radii):
            raise ValueError('pencil outside receiver geometry atlas')

        # 1. the cell
        pencil = pencil_path(r=r, theta=theta, R=R, g=g, log_radii=log_radii, max_excess=max_excess,
                             hit_cdf=hit_cdf, hit_total=hit_total, miss_cdf=miss_cdf, miss_total=miss_total)
        for band in range(len(extinction_per_m)):
            weights = moments[group, 0] * weight_field0[band] + moments[group, 1] * weight_field2[band]

            # 2. the contracted profile, the entry inserted
            profile = contracted_profile(pencil=pencil, hit_entry=hit_entry, weights=weights, R=R,
                                         u_max=maximum)

            # 3. the fold of the cubic profile and the tail bound
            folded = fold_coefficients(path=profile.path_m,
                                       coeff=pchip_coefficients(profile.path_m, profile.values),
                                       extinction_per_m=extinction_per_m[band], scattering_per_m=scattering_per_m[band],
                                       speed_m_per_ns=speed_m_per_ns[band], edges=edges - clocks[group],
                                       clock_width=spreads[group])
            charge += folded.charge[0]
            add_bin_charges(bins, folded.cdf, 0)
            if not pencil.hit:
                tail += unit_tail_bound(weight=np.sum(np.abs(weights)), g=g, R=R, scattering_per_m=scattering_per_m[band],
                                        extinction_per_m=extinction_per_m[band],
                                        path_end_m=profile.path_m[-1], phase_max=phase_max)
    return GeometryBins(charge=charge, bins=bins, tail_bound=tail)


@njit(cache=True, inline='always')
def fill_moments(out: np.ndarray, rows: np.ndarray, pencil: PencilPath) -> None:
    r"""Step 2: write the ten moments :math:`D_m/(\rho R)` of the bilinear cell into ``out``.

    Parameters
    ----------
    out : (10,) array
        Written.
    rows : (I, J, 10) array
        One node of the rows.
    pencil : PencilPath
        From :func:`pencil_path`: the cell and the factor :math:`1/(\rho R)`.

    Returns
    -------
    None

    Example
    -------
    Rows equal to 1 interpolate to 1; with :math:`1/(\rho R) = 1/11`:

    >>> pencil = pencil_path(r=11.0, theta=2.0, R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])),
    ...     max_excess=50.0, hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)))
    >>> out = np.zeros(10)
    >>> fill_moments(out, np.ones((2, 3, 10)), pencil)
    >>> bool(abs(out[0] * 11 - 1.0) < 1e-15), out.shape
    (True, (10,))
    """
    for m in range(MOMENTS):
        out[m] = pencil.scale * bilinear(table=rows, i=pencil.i, j=pencil.j, tail=(m,),
                                         radial_fraction=pencil.radial_fraction,
                                         angular_fraction=pencil.angular_fraction)


@njit(cache=True)
def moment_profile(r: float, theta: float, R: float, g: float, log_radii: np.ndarray, u_max: float,
                   max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray, miss_cdf: np.ndarray,
                   miss_total: np.ndarray) -> PathMoments:
    r"""Steps 1-2: the ten interpolated cumulative moments of one pencil on its path nodes.

    The nodes are :math:`R S_k` below :math:`S_{end}` and :math:`R S_{end}`;
    the moments are :math:`D_m/(\rho R)`. Nodes that coincide in metres keep
    the last value, except the first node, which keeps its own value.

    Parameters
    ----------
    r, theta : float
        Distance (m) and angle (rad) of the pencil.
    R, g, log_radii, u_max, max_excess, hit_cdf, hit_total, miss_cdf, miss_total
        As in :func:`sum_geometry_groups` (``u_max`` is its ``maximum``).

    Returns
    -------
    PathMoments

    Example
    -------
    A missing pencil with all-zero rows below the end and total 1: the
    moments are 0 at the first node and :math:`1/(\rho R) = 1/11` at
    :math:`R S_{end} = 61` m:

    >>> profile = moment_profile(r=11.0, theta=2.0, R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])),
    ...     u_max=float(np.arcsinh(62.0)), max_excess=50.0, hit_cdf=np.zeros((2, 3, 5, 10)),
    ...     hit_total=np.zeros((2, 3, 10)), miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)))
    >>> profile.hit, float(profile.path_m[0]), float(profile.path_m[-1]), bool(abs(profile.moments[-1, 0] * 11 - 1) < 1e-15)
    (False, 10.0, 61.0, True)
    """
    # 1. the cell
    pencil = pencil_path(r=r, theta=theta, R=R, g=g, log_radii=log_radii, max_excess=max_excess,
                         hit_cdf=hit_cdf, hit_total=hit_total, miss_cdf=miss_cdf, miss_total=miss_total)
    # 2. the moments on the path nodes below S_end, then at S_end
    node_count = pencil.cdf.shape[2]
    below_end = grid_node_count(pencil, u_max)
    path_m = np.empty(below_end + 1)
    moments = np.empty((below_end + 1, MOMENTS))
    for k in range(below_end):
        path_m[k] = path_node(rho=pencil.rho, width=pencil.width, u_max=u_max, k=k, node_count=node_count) * R
        fill_moments(moments[k], rows=pencil.cdf[:, :, k, :], pencil=pencil)
    path_m[below_end] = pencil.path_end * R
    fill_moments(moments[below_end], rows=pencil.total, pencil=pencil)
    keep = merge_coincident_nodes(path_m=path_m, values=moments, used=below_end + 1)
    return PathMoments(path_m=path_m[:keep], moments=moments[:keep], hit=pencil.hit)


@njit(cache=True, nogil=True)
def fold_linear_moments(path_m: np.ndarray, moments: np.ndarray, extinction_per_m: float, scattering_per_m: float,
                        speed_m_per_ns: float, edges: np.ndarray) -> LinearFold:
    r"""Step 4: exact attenuation of a cumulative profile linear between its nodes.

    On the panel :math:`[S_i, S_{i+1}]` the density :math:`dD/dS` is
    constant, so with :math:`z_i = \mu_t (S_{i+1} - S_i)` the charge of
    the moment :math:`m` is

    .. math::
        \mu_s \sum_i e^{-\mu_t S_i}\,\frac{1 - e^{-z_i}}{z_i}\,(D_{m,i+1} - D_{m,i}) .

    Up to the front :math:`S = vt` that lies in the panel :math:`i`, the
    last panel is cut at :math:`S`:

    .. math::
        \mu_s \Big[\sum_{i' < i} (\ldots)
        + e^{-\mu_t S_i}\,\frac{1 - e^{-\mu_t (S - S_i)}}{\mu_t}\,
          \frac{D_{m,i+1} - D_{m,i}}{S_{i+1} - S_i}\Big] .

    Limits: :math:`z \to 0` (also :math:`\mu_t = 0`) gives the weight 1,
    and the cut panel :math:`\mu_t \to 0` gives its width :math:`S - S_i`.
    The cumulative charge is 0 for :math:`S \le S_0` and the full charge for
    :math:`S \ge S_{P-1}`.

    Parameters
    ----------
    path_m : (P,) array
        Increasing path nodes, m.
    moments : (P, M) array
        Profile at the nodes, 1/m.
    extinction_per_m, scattering_per_m : float
        :math:`\mu_t` and :math:`\mu_s`, 1/m.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    edges : (T,) array
        Time edges from the emission, ns.

    Returns
    -------
    LinearFold

    Example
    -------
    :math:`D = S` on [0, 1] without attenuation:

    >>> folded = fold_linear_moments(path_m=np.array([0.0, 1.0]), moments=np.array([[0.0], [1.0]]), extinction_per_m=0.0,
    ...     scattering_per_m=0.02, speed_m_per_ns=0.25, edges=np.array([2.0, 8.0]))
    >>> folded.charge.tolist(), folded.cdf[:, 0].tolist()
    ([0.02], [0.01, 0.02])
    """
    prefix = np.zeros_like(moments)
    for i in range(len(path_m) - 1):
        width = path_m[i + 1] - path_m[i]
        z = extinction_per_m * width
        weight = math.exp(-extinction_per_m * path_m[i]) * (-math.expm1(-z) / z if z > 0 else 1.)
        for m in range(moments.shape[1]):
            prefix[i + 1, m] = prefix[i, m] + weight * (moments[i + 1, m] - moments[i, m])
    cdf = np.empty((len(edges), moments.shape[1]))
    for j in range(len(edges)):
        stop = edges[j] * speed_m_per_ns
        if stop <= path_m[0]:
            cdf[j, :] = 0.
            continue
        if stop >= path_m[-1]:
            cdf[j, :] = scattering_per_m * prefix[-1]
            continue
        i = min(np.searchsorted(path_m, stop, side='right') - 1, len(path_m) - 2)
        width = stop - path_m[i]
        z = extinction_per_m * width
        weight = (math.exp(-extinction_per_m * path_m[i])
                  * (-math.expm1(-z) / extinction_per_m if extinction_per_m > 0 else width) / (path_m[i + 1] - path_m[i]))
        for m in range(moments.shape[1]):
            cdf[j, m] = scattering_per_m * (prefix[i, m] + weight * (moments[i + 1, m] - moments[i, m]))
    return LinearFold(charge=scattering_per_m * prefix[-1], cdf=cdf)


@njit(cache=True, inline='always')
def look_weights(look: np.ndarray, basis_x: np.ndarray, direction: np.ndarray, polynomial: np.ndarray,
                 weight: float) -> np.ndarray:
    r"""The ten moment weights of a cubic acceptance :math:`a_0 + a_1\eta + a_2\eta^2 + a_3\eta^3` for one look.

    Derivation. In the frame of the pencil (:math:`x` = ``basis_x``, the
    pencil direction as :math:`z`) the look has the components
    :math:`(x, y, z)`, :math:`y^2 = 1 - x^2 - z^2`, and the arrival
    direction :math:`(d_x, d_y, d_z)`; :math:`\eta = x d_x + y d_y + z d_z`.
    The moments are taken over the azimuth of the pencil, so the terms odd
    in :math:`d_y` vanish, and :math:`d_y^2 = 1 - d_x^2 - d_z^2`. With
    :math:`u = x d_x + z d_z`:

    .. math::
        \eta^2 \to y^2 + (x^2 - y^2)\,d_x^2 + 2xz\,d_x d_z + (z^2 - y^2)\,d_z^2,
        \qquad
        \eta^3 \to u^3 + 3\,u\,y^2\,(1 - d_x^2 - d_z^2) .

    The weight of each monomial :math:`d_x^i d_z^j` is its coefficient in
    :math:`\sum_n a_n \eta^n`, in the order of
    :data:`lighthit.receiver_first.MOMENT_POWERS`:

    ===  ===================  ========================================
    m    :math:`d_x^i d_z^j`  weight (times ``weight``)
    ===  ===================  ========================================
    0    1                    :math:`a_0 + a_2 y^2`
    1    :math:`d_x`          :math:`a_1 x + 3 a_3 x y^2`
    2    :math:`d_z`          :math:`a_1 z + 3 a_3 z y^2`
    3    :math:`d_x^2`        :math:`a_2 (x^2 - y^2)`
    4    :math:`d_x d_z`      :math:`2 a_2 x z`
    5    :math:`d_z^2`        :math:`a_2 (z^2 - y^2)`
    6    :math:`d_x^3`        :math:`a_3 (x^3 - 3 x y^2)`
    7    :math:`d_x^2 d_z`    :math:`3 a_3 z (x^2 - y^2)`
    8    :math:`d_x d_z^2`    :math:`3 a_3 x (z^2 - y^2)`
    9    :math:`d_z^3`        :math:`a_3 (z^3 - 3 z y^2)`
    ===  ===================  ========================================

    Parameters
    ----------
    look : (3,) array
        Unit look of the OM.
    basis_x, direction : (3,) arrays
        Frame of the pencil.
    polynomial : (4,) array
        :math:`a_0 .. a_3`.
    weight : float
        Weight of the pencil.

    Returns
    -------
    (10,) array

    Example
    -------
    A flat acceptance weighs only the zeroth moment:

    >>> look_weights(look=np.array([0.0, 0.0, 1.0]), basis_x=np.array([1.0, 0.0, 0.0]),
    ...     direction=np.array([0.0, 0.0, 1.0]), polynomial=np.array([1.0, 0.0, 0.0, 0.0]), weight=2.0).tolist()
    [2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    A look along the frame axis :math:`x` and a linear acceptance
    :math:`a_1 \eta` weigh only :math:`d_x` (:math:`\eta = d_x`):

    >>> look_weights(look=np.array([1.0, 0.0, 0.0]), basis_x=np.array([1.0, 0.0, 0.0]),
    ...     direction=np.array([0.0, 0.0, 1.0]), polynomial=np.array([0.0, 3.0, 0.0, 0.0]), weight=1.0).tolist()
    [0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    a0, a1, a2, a3 = polynomial
    x = np.dot(look, basis_x)
    z = np.dot(look, direction)
    y2 = max(0., 1 - x * x - z * z)
    return np.array([a0 + a2 * y2,
                     a1 * x + 3 * a3 * x * y2,
                     a1 * z + 3 * a3 * z * y2,
                     a2 * (x * x - y2),
                     2 * a2 * x * z,
                     a2 * (z * z - y2),
                     a3 * (x * x * x - 3 * x * y2),
                     3 * a3 * z * (x * x - y2),
                     3 * a3 * x * (z * z - y2),
                     a3 * (z * z * z - 3 * z * y2)]) * weight


@njit(cache=True, nogil=True)
def add_look_charges(charge: np.ndarray, bins: np.ndarray, look_moment_weights: np.ndarray,
                     folded: LinearFold) -> None:
    r"""Step 4: add the charge of every look, :math:`\sum_m c_{jm} Q_m`, and its time bins, in place.

    With the folded charge :math:`Q_m` and the folded cumulative charge
    :math:`Q_m(t_e)` of the moment :math:`m`, the look :math:`j` gets
    :math:`\sum_m c_{jm} Q_m` and, in the time bin between the edges
    :math:`t, t+1`, :math:`\sum_m c_{jm}\,(Q_m(t_{t+1}) - Q_m(t_t))`.

    Parameters
    ----------
    charge : (L,) array
        Charge per look; incremented.
    bins : (L, E - 1) array
        Charge per look and time bin; incremented.
    look_moment_weights : (L, 10) array
        :math:`c_{jm}` of every look (:func:`look_weights`).
    folded : LinearFold
        From :func:`fold_linear_moments` for the ten moments.

    Returns
    -------
    None

    Example
    -------
    Two looks weigh the moment 0 by 1 and by 2; the charge 3 goes into one bin:

    >>> charge, bins = np.zeros(2), np.zeros((2, 1))
    >>> weights = np.zeros((2, 10))
    >>> weights[:, 0] = [1.0, 2.0]
    >>> folded = LinearFold(charge=np.r_[3.0, np.zeros(9)], cdf=np.zeros((2, 10)))
    >>> folded.cdf[1, 0] = 3.0
    >>> add_look_charges(charge, bins, weights, folded)
    >>> charge.tolist(), bins.tolist()
    ([3.0, 6.0], [[3.0], [6.0]])
    """
    for j in range(len(charge)):
        for m in range(MOMENTS):
            charge[j] += look_moment_weights[j, m] * folded.charge[m]
        for t in range(bins.shape[1]):
            for m in range(MOMENTS):
                bins[j, t] += look_moment_weights[j, m] * (folded.cdf[t + 1, m] - folded.cdf[t, m])


@njit(cache=True, inline='always')
def panel_weight(near: float, far: float, z: float) -> float:
    r"""Mean of :math:`e^{-\mu_t S}` over a panel: :math:`(E_{near} - E_{far})/z`, with its series at small z.

    ``near`` and ``far`` are :math:`e^{-\mu_t S}` at the ends and
    :math:`z = \mu_t\,\Delta S`. Below :math:`z = 0.01` the difference would
    lose digits; the series to :math:`z^5` has the relative error
    :math:`z^6/5040 < 2\cdot10^{-16}` there.

    Example
    -------
    >>> round(panel_weight(near=1.0, far=math.exp(-1.0), z=1.0), 6), panel_weight(near=1.0, far=1.0, z=0.0)
    (0.632121, 1.0)
    """
    if z > 0.01:
        return (near - far) / z
    return near * (1 - z / 2 * (1 - z / 3 * (1 - z / 4 * (1 - z / 5 * (1 - z / 6)))))


@njit(cache=True, nogil=True, fastmath={'reassoc', 'contract'})
def fold_weighted_pencil(pencil: PencilPath, weights: np.ndarray, sinh_nodes: np.ndarray, R: float,
                         extinction_per_m: float, scattering_per_m: float, stops_m: np.ndarray,
                         stop_decay: np.ndarray, shift_m: float, cdf: np.ndarray) -> float:
    r"""Steps 1-4 of one pencil and one look, in one pass over the path nodes.

    The result is that of :func:`moment_profile` contracted with the weights
    and folded by :func:`fold_linear_moments`. The four corner rows of the cell are
    contracted with the ten weights together, the attenuation
    :math:`E_i = e^{-\mu_t S_i}` is taken once per node, and the increasing
    edges are met while the nodes pass, so no search is needed.

    Parameters
    ----------
    pencil : PencilPath
    weights : (10,) array
        :math:`c_m`.
    sinh_nodes : (K,) array
        :math:`\sinh u_k` of :func:`path_node`, common to all pencils.
    R : float
        Glass radius, m.
    extinction_per_m, scattering_per_m : float
    stops_m : (T,) array
        :math:`v t` of the increasing time edges, m, before the pencil clock.
    stop_decay : (T,) array
        :math:`e^{-\mu_t v t}` of the same edges.
    shift_m : float
        :math:`v` times the clock of the pencil, m.
    cdf : (T,) array
        Cumulative charge at the edges; written.

    Returns
    -------
    float
        The charge of the pencil, pe per m\ :sup:`2`.

    Example
    -------
    ``tests/test_receiver_linear_fold.py`` compares it with those two functions.
    """
    # 1. the 40 coefficients of the cell
    i, j, fr, fa = pencil.i, pencil.j, pencil.radial_fraction, pencil.angular_fraction
    c00, c01 = np.empty(MOMENTS), np.empty(MOMENTS)
    c10, c11 = np.empty(MOMENTS), np.empty(MOMENTS)
    for m in range(MOMENTS):
        c = weights[m] * pencil.scale
        c00[m] = c * (1 - fr) * (1 - fa)
        c01[m] = c * (1 - fr) * fa
        c10[m] = c * fr * (1 - fa)
        c11[m] = c * fr * fa
    data, total = pencil.cdf, pencil.total
    shift_decay = math.exp(extinction_per_m * shift_m)
    edges, node_count = len(stops_m), data.shape[2]

    # 2. nodes in increasing path. A is the last closed node and B the next
    #    one; a node at the path of B replaces its value (merge_coincident_nodes).
    path_a = value_a = path_b = value_b = decay = charge = 0.
    state = edge = 0
    for k in range(node_count + 1):
        last = k == node_count
        unit = pencil.path_end if last else pencil.rho - 1 + pencil.width * sinh_nodes[k]
        if unit >= pencil.path_end:
            last, unit = True, pencil.path_end
        path, value = unit * R, 0.
        if last:
            for m in range(MOMENTS):
                value += (c00[m] * total[i, j, m] + c01[m] * total[i, j + 1, m]
                          + c10[m] * total[i + 1, j, m] + c11[m] * total[i + 1, j + 1, m])
        else:
            for m in range(MOMENTS):
                value += (c00[m] * data[i, j, k, m] + c01[m] * data[i, j + 1, k, m]
                          + c10[m] * data[i + 1, j, k, m] + c11[m] * data[i + 1, j + 1, k, m])
        if state == 0:
            path_a, value_a, state = path, value, 1
            decay = math.exp(-extinction_per_m * path)
            while edge < edges and stops_m[edge] - shift_m <= path:
                cdf[edge] = 0.
                edge += 1
        elif state == 1:
            if path > path_a:
                path_b, value_b, state = path, value, 2
        elif path <= path_b:
            value_b = value
        if state == 2 and (last or path > path_b):
            # close A-B, and at the last node B-end
            for _ in range(2 if path > path_b else 1):
                width = path_b - path_a
                slope = (value_b - value_a) / width
                next_decay = math.exp(-extinction_per_m * path_b)
                while edge < edges and stops_m[edge] - shift_m < path_b:
                    part = stops_m[edge] - shift_m - path_a
                    weight = panel_weight(decay, stop_decay[edge] * shift_decay, extinction_per_m * part)
                    cdf[edge] = scattering_per_m * (charge + weight * part * slope)
                    edge += 1
                charge += panel_weight(decay, next_decay, extinction_per_m * width) * (value_b - value_a)
                path_a, value_a, decay = path_b, value_b, next_decay
                path_b, value_b = path, value
                if not last:
                    break
        if last:
            break
    charge *= scattering_per_m
    while edge < edges:
        cdf[edge] = charge
        edge += 1
    return charge


@njit(cache=True, nogil=True)
def _fold_single(ray, radii, angles, clocks, source_weight, direction, basis_x, looks, polynomial, R, g,
                 log_radii, max_excess, hit_cdf, hit_total, miss_cdf, miss_total, extinction_per_m,
                 scattering_per_m, speed_m_per_ns, sinh_nodes, stops_m, stop_decay, cdf):
    """One pencil for one look: its cell, its weights and :func:`fold_weighted_pencil`."""
    pencil = pencil_path(r=radii[ray], theta=angles[ray], R=R, g=g, log_radii=log_radii, max_excess=max_excess,
                         hit_cdf=hit_cdf, hit_total=hit_total, miss_cdf=miss_cdf, miss_total=miss_total)
    weights = look_weights(looks[0], basis_x[ray], direction[ray], polynomial, source_weight[ray])
    return fold_weighted_pencil(pencil, weights, sinh_nodes, R, extinction_per_m, scattering_per_m, stops_m,
                                stop_decay, speed_m_per_ns * clocks[ray], cdf)


@njit(cache=True)
def _fold_ray(ray, weights, radii, angles, clocks, source_weight, direction, basis_x, looks, polynomial,
              edges, R, g, log_radii, maximum, max_excess, hit_cdf, hit_total, miss_cdf, miss_total,
              extinction_per_m, scattering_per_m, speed_m_per_ns):
    """Fold one pencil at times edges minus the emission clock in ns.

    The distances are in metres and the angle in radians. The weights
    receive the moment coefficients of each look. See sum_linear_pencils
    for the formula and an example.
    """
    for j in range(len(looks)):
        weights[j] = look_weights(looks[j], basis_x[ray], direction[ray], polynomial, source_weight[ray])
    profile = moment_profile(radii[ray], angles[ray], R, g, log_radii, maximum, max_excess,
                             hit_cdf, hit_total, miss_cdf, miss_total)
    return fold_linear_moments(profile.path_m, profile.moments, extinction_per_m, scattering_per_m, speed_m_per_ns,
                                 edges - clocks[ray])


@njit(cache=True)
def _sum_segment(charge, bins, first, last, radii, angles, clocks, source_weight, direction, basis_x, looks,
                 polynomial, edges, R, g, log_radii, maximum, max_excess, hit_cdf, hit_total, miss_cdf,
                 miss_total, extinction_per_m, scattering_per_m, speed_m_per_ns, sinh_nodes):
    """Add the pencils ``first`` to ``last - 1`` of one segment and band, in their order.

    ``charge`` (L,) and ``bins`` (L, E - 1) are incremented. See
    sum_linear_pencils for the formula and an example.
    """
    single = len(looks) == 1
    weights = np.empty((len(looks), MOMENTS))
    cumulative = np.empty((len(edges), 1))
    stops_m = edges * speed_m_per_ns
    stop_decay = np.exp(-extinction_per_m * stops_m)
    for ray in range(first, last):
        if single:
            charge[0] += _fold_single(ray, radii, angles, clocks, source_weight, direction, basis_x, looks,
                                      polynomial, R, g, log_radii, max_excess, hit_cdf, hit_total, miss_cdf,
                                      miss_total, extinction_per_m, scattering_per_m, speed_m_per_ns,
                                      sinh_nodes, stops_m, stop_decay, cumulative[:, 0])
            add_bin_charges(bins[0], cumulative, 0)
            continue
        folded = _fold_ray(ray, weights, radii, angles, clocks, source_weight, direction, basis_x, looks,
                           polynomial, edges, R, g, log_radii, maximum, max_excess, hit_cdf, hit_total,
                           miss_cdf, miss_total, extinction_per_m, scattering_per_m, speed_m_per_ns)
        add_look_charges(charge, bins, weights, folded)


@njit(cache=True, nogil=True)
def _checked_path_nodes(radii, edges, R, log_radii, maximum, node_count):
    """Path nodes ``sinh(maximum k / (node_count - 1))`` of :func:`sum_linear_pencils`, after the check of its input."""
    for r in radii:
        if not pencil_in_atlas(r, R, log_radii):
            raise ValueError('quadrature pencil outside receiver geometry atlas')
    if np.any(np.diff(edges) < 0):
        raise ValueError('time edges must not decrease')
    return np.array([math.sinh(maximum * k / (node_count - 1)) for k in range(node_count)])


@njit(cache=True, nogil=True, parallel={'prange': True, 'numpy': False, 'setitem': False})
def sum_linear_pencils(offsets: np.ndarray, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray,
                       source_weight: np.ndarray, direction: np.ndarray, basis_x: np.ndarray, looks: np.ndarray,
                       polynomial: np.ndarray, edges: np.ndarray, R: float, g: float, log_radii: np.ndarray,
                       maximum: float, max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray,
                       miss_cdf: np.ndarray, miss_total: np.ndarray, extinction_per_m: np.ndarray,
                       scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray) -> LookCharges:
    r"""Step 4 for the pencils of the track segments at one receiver, every look at once.

    A segment here is one segment in one band: the pencils ``offsets[s]`` to
    ``offsets[s + 1] - 1`` with the optics ``s``. All looks share the position
    and the clock of the receiver; the profile of each pencil is read once,
    folded linearly and contracted with the weights of every look
    (:func:`look_weights`). With one look :func:`fold_weighted_pencil`
    contracts and folds in one pass. The segments run in parallel, the
    pencils of one segment are added in input order, so the answer does not
    depend on the number of threads.

    Parameters
    ----------
    offsets : (S + 1,) int array
        First pencil of every segment, then N.
    radii, angles, clocks, source_weight : (N,) arrays
        Distance (m), angle (rad), clock (ns) and weight of the pencils.
    direction, basis_x : (N, 3) arrays
        Frame of every pencil.
    looks : (L, 3) array
        Unit looks of the OMs.
    polynomial : (4,) array
        Cubic acceptance.
    edges : (E,) array
        Time edges, ns.
    R, g, log_radii, maximum, max_excess, hit_cdf, hit_total, miss_cdf, miss_total
        As in :func:`sum_geometry_groups`; the entry rows ``hit_entry`` are
        not read: a linear profile has no inserted entry node.
    extinction_per_m, scattering_per_m, speed_m_per_ns : (S,) arrays
        Optics of the band of every segment.

    Returns
    -------
    LookCharges

    Notes
    -----
    A pencil outside the radial rows raises ``ValueError``.

    Example
    -------
    One missing pencil with no attenuation, rows 0 below the end and 1 at
    :math:`S_{end}`, a flat acceptance :math:`a_0 = 1` and :math:`\mu_s = 0.02`:
    the charge is :math:`\mu_s/(\rho R) = 0.02/11`. The second segment has the
    same pencil and twice the scattering:

    >>> result = sum_linear_pencils(offsets=np.array([0, 1, 2]), radii=np.full(2, 11.0), angles=np.full(2, 2.0),
    ...     clocks=np.zeros(2), source_weight=np.ones(2), direction=np.tile([0.0, 0.0, 1.0], (2, 1)),
    ...     basis_x=np.tile([1.0, 0.0, 0.0], (2, 1)),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), polynomial=np.array([1.0, 0.0, 0.0, 0.0]), edges=np.zeros(0),
    ...     R=1.0, g=0.0, log_radii=np.log(np.array([10.0, 12.0])), maximum=float(np.arcsinh(62.0)),
    ...     max_excess=50.0, hit_cdf=np.zeros((2, 3, 5, 10)), hit_total=np.zeros((2, 3, 10)),
    ...     miss_cdf=np.zeros((2, 3, 5, 10)), miss_total=np.ones((2, 3, 10)), extinction_per_m=np.zeros(2),
    ...     scattering_per_m=np.array([0.02, 0.04]), speed_m_per_ns=np.full(2, 0.22))
    >>> (result.charge[:, 0] * 11 / 0.02).round(12).tolist()
    [1.0, 2.0]
    """
    sinh_nodes = _checked_path_nodes(radii, edges, R, log_radii, maximum, hit_cdf.shape[2])
    segments = len(offsets) - 1
    charge = np.zeros((segments, len(looks)))
    bins = np.zeros((segments, len(looks), max(0, len(edges) - 1)))
    for s in prange(segments):
        _sum_segment(charge[s], bins[s], offsets[s], offsets[s + 1], radii, angles, clocks, source_weight,
                     direction, basis_x, looks, polynomial, edges, R, g, log_radii, maximum, max_excess, hit_cdf,
                     hit_total, miss_cdf, miss_total, extinction_per_m[s], scattering_per_m[s],
                     speed_m_per_ns[s], sinh_nodes)
    return LookCharges(charge=charge, bins=bins)


@njit(cache=True, nogil=True)
def sum_linear_pencils_in_turn(offsets: np.ndarray, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray,
                               source_weight: np.ndarray, direction: np.ndarray, basis_x: np.ndarray, looks: np.ndarray,
                               polynomial: np.ndarray, edges: np.ndarray, R: float, g: float, log_radii: np.ndarray,
                               maximum: float, max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray,
                               miss_cdf: np.ndarray, miss_total: np.ndarray, extinction_per_m: np.ndarray,
                               scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray) -> LookCharges:
    """:func:`sum_linear_pencils` on the calling thread, for a Numba thread count of 1.

    The table builders sum the segments of many track cells in Python threads. A
    loop compiled with ``parallel`` and entered by two of them stops the process
    with the thread layer that Numba has on macOS, even with one Numba thread.
    """
    sinh_nodes = _checked_path_nodes(radii, edges, R, log_radii, maximum, hit_cdf.shape[2])
    segments = len(offsets) - 1
    charge = np.zeros((segments, len(looks)))
    bins = np.zeros((segments, len(looks), max(0, len(edges) - 1)))
    for s in range(segments):
        _sum_segment(charge[s], bins[s], offsets[s], offsets[s + 1], radii, angles, clocks, source_weight,
                     direction, basis_x, looks, polynomial, edges, R, g, log_radii, maximum, max_excess, hit_cdf,
                     hit_total, miss_cdf, miss_total, extinction_per_m[s], scattering_per_m[s],
                     speed_m_per_ns[s], sinh_nodes)
    return LookCharges(charge=charge, bins=bins)
