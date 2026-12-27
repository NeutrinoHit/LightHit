r"""Charge and time bins of pencil groups read from the order-1 tables of the glass.

Why
---
Order 1 of a group of pencils (:mod:`lighthit._receiver_first_groups`) is a
lookup: the tables of :class:`lighthit.receiver_first_atlas.FirstEntryAtlas`
hold, on a grid of the distance :math:`r` and the angle :math:`\theta`, the
charge and the cumulative arrival profile of a unit pencil, folded once over
the spectrum. No ray is traced when an event is computed.

Notation
--------
======================  ==============================================  ==================
symbol                  name in the code                                unit
======================  ==============================================  ==================
:math:`r,\ \theta`      ``radii``, ``angles`` of a                      m, rad
                        group
:math:`R`               glass radius                                    m
:math:`\alpha`          :math:`\arcsin(R/r)`                            rad
:math:`v`               ``speed_max``, fastest group                    m/ns
                        speed of the spectrum
:math:`g`               HG asymmetry                                    1
:math:`t_f,\ w`         ``front``, ``width``                            ns
:math:`u`               time coordinate,                                1
                        :math:`\operatorname{asinh}((t
                        - t_e - t_f)/w)`
:math:`u_{max}`         ``maximum``, the last node of                   1
                        the uniform grid in :math:`u`
:math:`F(u)`            cumulative arrival profile                      charge
:math:`I(u)/w`          ``integral``, the primitive                     charge
                        :math:`\int_0^u F\cosh u'\,du'`
                        (the time integral of
                        :math:`F` is :math:`w` times it)
:math:`t_e,\ \Delta t`  ``clock``, ``spread``: emission                 ns
                        clock of a group and the width
                        of its uniform clock window
:math:`\mu_t,\ \mu_s`   ``mu``, ``mus`` per band                        1/m
:math:`s_0,\ s_2`       ``s0w``, ``s2w``, weights of                    1
                        the two Cherenkov fields
                        (array index 0 is field 0,
                        index 1 is field 2)
:math:`M_m`             moment :math:`m = 0..9` of the                  1
                        arrival direction, ``MOMENTS``
                        of them: 1, x, z, xx, xz, zz,
                        xxx, xxz, xzz, zzz
                        (:mod:`lighthit._receiver_acceptance_moments`)
:math:`c_{fm}`          ``coefficients[f, m]``:                         1/m^2
                        moment :math:`m` of field
                        :math:`f` times its scale
:math:`q_{fm}`          table value of moment :math:`m`                 charge
                        of field :math:`f` at the group
======================  ==============================================  ==================

Method
------
1. **Cell** (:func:`atlas_cell`): the radial row by
   :math:`\ln r`; the angular row by

   .. math::
       x = \frac{2}{\pi}\arcsin\frac{r\sin\theta}{R}\ \ (\theta \le \alpha),
       \qquad
       x = \frac{\operatorname{asinh}(r(\theta - \alpha)/R)}
                {\operatorname{asinh}(r(\pi - \alpha)/R)}\ \ (\theta > \alpha),

   on the grids of the hit (the pencil enters the glass) and miss branches;
   the fractions for a bilinear interpolation (:func:`bilinear`); the time
   map of the row,

   .. math::
       t_f = \frac{r - R}{v}, \qquad
       w = \frac{1}{v}\Big(R + \frac r2\,|\sin\theta|\,\frac{1 - |g|}{1 + |g|}
           + \frac r4\,(1 - \cos\theta)\Big)

   (:func:`path_width`), the earliest arrival (straight to the glass at the
   fastest speed) and a time scale of the profile. The grid is uniform in
   :math:`u` up to :math:`u_{max}`; :math:`w` places its nodes, it is no
   approximation.
2. **Scale** (:func:`_spectral_scale`): the tables store the charge divided
   by :math:`\sum_b s_b\,\mu_{s,b}\,e^{-\mu_{t,b}(r - R)}/r` at their node
   radii; it is restored at the radius of the group.
3. **Charge** (:func:`charge_groups`, :func:`_coefficients`,
   :func:`_group_charge`):
   :math:`\sum_{f,m} c_{fm}\,q_{fm}`, :math:`c_{fm}` = moment :math:`m` of
   field :math:`f` of the group times the scale of the field, :math:`q` the
   interpolated table.
4. **Time** (:func:`sum_groups`): the coefficients :math:`c_{fm}` contract
   the interpolated profiles into one profile :math:`F_k` per group
   (:func:`_group_profile`); a bin receives :math:`\bar F(e_{b+1}) -
   \bar F(e_b)` (:func:`add_profile_to_bins`, :func:`cdf_at_edge`),
   :math:`\bar F` the profile averaged over the clock window, or the
   quadratic panels of :mod:`lighthit.receiver_time` when their bound
   allows (:func:`_deposit_quadratic`, step 4a); a group whose panels fail
   the bound is read edge by edge (step 4b).
5. **Bounds** (:func:`charge_and_time_bounds`): the bound of the bins of a
   group on the coarse time grid, :math:`\sum |c_{fm}|\,e_{fm}`, with the
   stored total variation :math:`e` of the coarse grid against the fine one.

The clock window of a group is uniform: :math:`\bar F(t) =
\frac{1}{\Delta t}\int_{t-\Delta t/2}^{t+\Delta t/2} F(t' - t_e)\,dt'`.
With :math:`F` linear in :math:`u` on a panel and :math:`dt = w\cosh u\,du`,
the integral over a panel from :math:`u_k` to :math:`U` is

.. math::
    \int F\,dt = w\Big[F_k(\sinh U - \sinh u_k)
    + \frac{F_{k+1} - F_k}{\Delta u}\big((U - u_k)\sinh U - \cosh U + \cosh u_k\big)\Big].

The tables and their errors: ``docs/order1.md`` and
``docs/receiver-first-entry.md``.
"""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from ._jit import njit

from .receiver_time import deposit_cdf

if TYPE_CHECKING:
    from ._receiver_band_first import GroupColumns
    from ._receiver_prompt_numba import SpectrumCharge

#: Number of moments of the arrival direction per Cherenkov field in the tables:
#: 1, x, z, xx, xz, zz, xxx, xxz, xzz, zzz (:mod:`lighthit._receiver_acceptance_moments`).
MOMENTS = 10

#: Below this panel piece :math:`\delta` in :math:`u` the integrals
#: :math:`\delta\sinh\delta - \cosh\delta + 1` and
#: :math:`\delta\cosh\delta - \sinh\delta` are summed as series to
#: :math:`\delta^{10}` and :math:`\delta^{11}`; the first omitted terms,
#: :math:`11\delta^{12}/12!` and :math:`12\delta^{13}/13!`, are below
#: :math:`10^{-16}` of the sums at 0.125, while the closed forms lose
#: :math:`\epsilon/\delta^2` to cancellation.
SERIES_DELTA = .125


class AtlasCell(NamedTuple):
    """Cell of a group in the tables (:func:`atlas_cell`).

    Attributes
    ----------
    hit : bool
        :math:`\\theta \\le \\alpha`: the hit branch.
    i, j : int
        Radial row and angular row (the lower corner).
    radial_fraction, angular_fraction : float
        Fractions towards rows ``i + 1`` and ``j + 1``.
    front, width : float
        :math:`t_f` and :math:`w` of the time map, ns.
    """
    hit: bool
    i: int
    j: int
    radial_fraction: float
    angular_fraction: float
    front: float
    width: float


class FieldScales(NamedTuple):
    """Scale of the two Cherenkov fields at one distance (:func:`_spectral_scale`).

    Attributes
    ----------
    field0, field2 : float
        :math:`\\sum_b s_{f,b}\\,\\mu_{s,b}\\,e^{-\\mu_{t,b}(r - R)}/r` for the
        fields 0 and 2, 1/m^2.
    """
    field0: float
    field2: float


class GroupCharge(NamedTuple):
    """Running charge of a sum and the charge of one group (:func:`_group_charge`).

    Attributes
    ----------
    total : float
        The running total, with the group added.
    group : float
        The charge of the group alone.
    """
    total: float
    group: float


class ScaledCell(NamedTuple):
    """Cell and field scales of one group (:func:`_scaled_cell`).

    Attributes
    ----------
    cell : AtlasCell
        The cell.
    scales : FieldScales
        Scales of the fields 0 and 2, 1/m^2.
    """
    cell: AtlasCell
    scales: FieldScales


class GroupCells(NamedTuple):
    """Cells and scales of many groups (:func:`charge_and_time_bounds`), read again by :func:`sum_groups`.

    Attributes
    ----------
    hit : (G,) bool array
        Branch.
    i, j : (G,) int64 arrays
        Lower corner.
    radial_fraction, angular_fraction : (G,) arrays
        Interpolation fractions.
    front, width : (G,) arrays
        :math:`t_f` and :math:`w`, ns.
    scale_field0, scale_field2 : (G,) arrays
        Scales of fields 0 and 2, 1/m^2.
    """
    hit: np.ndarray
    i: np.ndarray
    j: np.ndarray
    radial_fraction: np.ndarray
    angular_fraction: np.ndarray
    front: np.ndarray
    width: np.ndarray
    scale_field0: np.ndarray
    scale_field2: np.ndarray

    def select(self, mask: np.ndarray) -> GroupCells:
        """The cells of the groups chosen by ``mask``."""
        return GroupCells(*(column[mask] for column in self))


class GroupSum(NamedTuple):
    """Charge and time bins of the groups of one OM (:func:`sum_groups`).

    Attributes
    ----------
    charge : float
        Total charge, without the OM area.
    bins : (E - 1,) array
        Charge per time bin.
    guards : int
        Groups whose quadratic panels failed their bound and were read
        exactly.
    """
    charge: float
    bins: np.ndarray
    guards: int


class ChargeBounds(NamedTuple):
    """Charges and time-grid bounds per group (:func:`charge_and_time_bounds`).

    Attributes
    ----------
    charges : (G,) array
        Charge of every group.
    bounds : (G,) array
        Bound of the bins' L1 error of every group on the coarse grid.
    cells : GroupCells
        Cells and scales of the groups.
    """
    charges: np.ndarray
    bounds: np.ndarray
    cells: GroupCells


# ---------------------------------------------------------------------------
# 1-2. Cell and scale
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def path_width(r: float, theta: float, R: float, g: float) -> float:
    r"""The path scale of a row, m.

    .. math:: vw = R + \frac r2|\sin\theta|\frac{1 - |g|}{1 + |g|} + \frac r4(1 - \cos\theta)

    The time scale :math:`w` of step 1 is this over the speed. The first
    term is the crossing of the glass; the second the path beside the
    straight line that a scattering of the typical angle :math:`1 - |g|`
    adds at the broadside; the third the detour of a pencil turned away
    from the OM. The weights 1/2 and 1/4 and the ratio
    :math:`(1 - |g|)/(1 + |g|)` (``forward_ratio``) only place the nodes; the
    light is exact at every node for any :math:`w`. In water with :math:`g = 0.9`
    the median excess path of the light is 0.14-1.4 of :math:`w` for pencils
    at 3-100 m and 0.1-3 rad. Read linearly in :math:`u` between 513 nodes the
    cumulative light is off by at most 0.8e-3 of the charge up to 30 m and
    1.5 rad and by 3.4e-3 for a pencil that points away from an OM at 100 m,
    where :math:`w` is 7 times too long. A quarter of :math:`w` gives 1.0e-3 there
    and no more than 0.2e-3 up to 30 m; the tables in use hold the nodes of the
    present :math:`w` (``python scripts/order1_path_scale.py``).

    Parameters
    ----------
    r : float
        Distance to the OM centre, m.
    theta : float
        Angle to the OM direction, rad.
    R : float
        Glass radius, m.
    g : float
        HG asymmetry.

    Returns
    -------
    float

    Example
    -------
    >>> path_width(r=3.0, theta=math.pi, R=0.216, g=0.9)
    1.716
    """
    forward_ratio = (1 - abs(g)) / (1 + abs(g))
    return R + .5 * r * abs(math.sin(theta)) * forward_ratio + .25 * r * (1 - math.cos(theta))


@njit(cache=True)
def atlas_cell(r: float, theta: float, R: float, log_radii: np.ndarray, hit_nodes: int, miss_nodes: int,
               g: float, speed_max: float) -> AtlasCell:
    r"""Cell, interpolation fractions and time map of the direction ``theta`` at the distance ``r`` (step 1).

    Parameters
    ----------
    r : float
        Distance to the OM centre, m.
    theta : float
        Angle to the OM direction, rad.
    R : float
        Glass radius, m.
    log_radii : (I,) array
        :math:`\ln r` of the radial rows.
    hit_nodes, miss_nodes : int
        Nodes of the angular grids of the two branches.
    g : float
        HG asymmetry.
    speed_max : float
        Fastest group speed :math:`v`, m/ns.

    Returns
    -------
    AtlasCell

    Example
    -------
    A pencil 3 m away aimed at the centre of a glass of 0.216 m:

    >>> cell = atlas_cell(r=3.0, theta=0.0, R=0.216, log_radii=np.log(np.array([2.0, 4.0])),
    ...     hit_nodes=9, miss_nodes=33, g=0.9, speed_max=0.22)
    >>> bool(cell.hit), cell.j, round(cell.radial_fraction, 6), round(cell.front, 4)
    (True, 0, 0.584963, 12.6545)
    """
    log_r = math.log(r)
    i = np.searchsorted(log_radii, log_r, side='right') - 1
    i = min(max(i, 0), len(log_radii) - 2)
    radial_fraction = (log_r - log_radii[i]) / (log_radii[i + 1] - log_radii[i])
    radial_fraction = min(1., max(0., radial_fraction))
    cap = math.asin(R / r)
    hit = theta <= cap
    if hit:
        x = 2 / math.pi * math.asin(min(1., max(0., r * math.sin(theta) / R)))
        coordinate = x * (hit_nodes - 1)
        size = hit_nodes
    else:
        x = math.asinh(r / R * (theta - cap)) / math.asinh(r / R * (math.pi - cap))
        coordinate = x * (miss_nodes - 1)
        size = miss_nodes
    j = min(max(int(coordinate), 0), size - 2)
    angular_fraction = coordinate - j
    angular_fraction = min(1., max(0., angular_fraction))
    front = (r - R) / speed_max
    width = path_width(r=r, theta=theta, R=R, g=g) / speed_max
    return AtlasCell(hit, i, j, radial_fraction, angular_fraction, front, width)


@njit(cache=True, inline='always')
def bilinear(table: np.ndarray, i: int, j: int, tail: tuple, radial_fraction: float,
             angular_fraction: float) -> float:
    """Bilinear interpolation of ``table[i:i+2, j:j+2]`` at the index ``tail`` of the remaining axes.

    Parameters
    ----------
    table : array
        Radial rows first, angular rows second.
    i, j : int
        Lower corner.
    tail : tuple of int
        Indices of the remaining axes (time node, field, moment).
    radial_fraction, angular_fraction : float
        Fractions towards rows ``i + 1`` and ``j + 1``.

    Returns
    -------
    float

    Example
    -------
    >>> table = np.arange(8.0).reshape(2, 2, 2)
    >>> bilinear(table=table, i=0, j=0, tail=(1,), radial_fraction=0.5, angular_fraction=0.25)
    3.5
    """
    return ((1 - radial_fraction) * ((1 - angular_fraction) * table[(i, j) + tail]
                                     + angular_fraction * table[(i, j + 1) + tail])
            + radial_fraction * ((1 - angular_fraction) * table[(i + 1, j) + tail]
                                 + angular_fraction * table[(i + 1, j + 1) + tail]))


@njit(cache=True, inline='always')
def _spectral_scale(r, R, mu, mus, s0w, s2w) -> FieldScales:
    r"""The scale :math:`\sum_b s_{f,b}\,\mu_{s,b}\,e^{-\mu_{t,b}(r - R)}/r` of both fields (step 2).

    Returns
    -------
    FieldScales
        Scales of fields 0 and 2, 1/m^2.
    """
    scale_field0 = 0.
    scale_field2 = 0.
    for band in range(len(mu)):
        band_factor = mus[band] * math.exp(-mu[band] * (r - R)) / r
        scale_field0 += s0w[band] * band_factor
        scale_field2 += s2w[band] * band_factor
    return FieldScales(scale_field0, scale_field2)


@njit(cache=True, inline='always')
def _scaled_cell(r, theta, R, log_radii, hit_nodes, miss_nodes, g, speed_max, mu, mus, s0w, s2w):
    """Steps 1-2 of one group: its cell in the tables and the scales of its fields."""
    cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_nodes, miss_nodes=miss_nodes, g=g,
                      speed_max=speed_max)
    scales = _spectral_scale(r=r, R=R, mu=mu, mus=mus, s0w=s0w, s2w=s2w)
    return ScaledCell(cell, scales)


@njit(cache=True, inline='always')
def _prepared_cell(cells, group):
    """Steps 1-2 of group ``group`` from :class:`GroupCells`."""
    cell = AtlasCell(cells.hit[group], cells.i[group], cells.j[group], cells.radial_fraction[group],
                     cells.angular_fraction[group], cells.front[group], cells.width[group])
    return ScaledCell(cell, FieldScales(cells.scale_field0[group], cells.scale_field2[group]))


@njit(cache=True, inline='always')
def _check_group_geometry(r, theta, R, log_radii, rows_known):
    """The check of :func:`sum_groups`: finite ``r > R``, ``0 <= theta <= pi``, ``r`` within the radial rows.

    The radial rows are not checked when the cells are ``rows_known`` (they
    were checked by :func:`charge_and_time_bounds`).
    """
    if not math.isfinite(r) or r <= R or not 0 <= theta <= math.pi:
        raise ValueError('pencil geometry outside the order-1 tables: need finite r > R and 0 <= theta <= pi')
    if not rows_known and (math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]):
        raise ValueError('pencil geometry outside the order-1 tables: need R < r within the radial rows')


# ---------------------------------------------------------------------------
# 3-4. Charge and profile of one group
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def _field_scale(scales: FieldScales, field: int) -> float:
    """The scale of field 0 or 2 (array index ``field`` = 0 or 1)."""
    return scales.field0 if field == 0 else scales.field2


@njit(cache=True, inline='always')
def _in_cell(table, cell, tail):
    """Bilinear reading of ``table`` in the cell of a group at the remaining indices ``tail``."""
    return bilinear(table=table, i=cell.i, j=cell.j, tail=tail, radial_fraction=cell.radial_fraction,
                    angular_fraction=cell.angular_fraction)


@njit(cache=True, inline='always')
def _coefficients(coefficients, moments, scales) -> None:
    r"""Step 3: :math:`c_{fm}` = ``moments[f, m]`` times the scale of field :math:`f`, written into ``coefficients``."""
    for field in range(2):
        scale = _field_scale(scales, field)
        for m in range(MOMENTS):
            coefficients[field, m] = moments[field, m] * scale


@njit(cache=True, inline='always')
def _group_charge(total, coefficients, cell, table) -> GroupCharge:
    r"""Step 3: the charge :math:`\sum_{f,m} c_{fm}\,q_{fm}` of a group.

    Every term :math:`c_{fm}\,q_{fm}` is added to the running ``total`` and
    to the group's own charge in the same order: adding the finished charge
    of the group to ``total`` instead rounds differently and would change
    the recorded sums in the last bits. Terms with :math:`c_{fm} = 0` are
    skipped. Returns both.
    """
    group = 0.
    for field in range(2):
        for m in range(MOMENTS):
            coefficient = coefficients[field, m]
            if coefficient == 0.:
                continue
            term = coefficient * _in_cell(table, cell, (field, m))
            total += term
            group += term
    return GroupCharge(total, group)


@njit(cache=True, inline='always')
def _contract_fields(table, cell, moments, scales, absolute):
    r"""Step 3: :math:`\sum_{f,m} c_{fm}\,q_{fm}` of a table over the fields and moments of a group.

    :math:`c_{fm}` = ``moments[f, m]`` times the scale of the field,
    :math:`q` the table interpolated in the cell. With ``absolute`` the
    sum is :math:`\sum |c_{fm}|\,e_{fm}` (the bound of step 5, :math:`e`
    the table of errors).
    """
    total = 0.
    for field in range(2):
        scale = _field_scale(scales, field)
        for m in range(MOMENTS):
            coefficient = moments[field, m] * scale
            value = _in_cell(table, cell, (field, m))
            total += (abs(coefficient) if absolute else coefficient) * value
    return total


@njit(cache=True, inline='always')
def _store_cell(cells, group, scaled):
    """Write the cell and scales of group ``group`` into :class:`GroupCells` (read again by :func:`sum_groups`)."""
    cell = scaled.cell
    cells.hit[group] = cell.hit
    cells.i[group] = cell.i
    cells.j[group] = cell.j
    cells.radial_fraction[group] = cell.radial_fraction
    cells.angular_fraction[group] = cell.angular_fraction
    cells.front[group] = cell.front
    cells.width[group] = cell.width
    cells.scale_field0[group] = scaled.scales.field0
    cells.scale_field2[group] = scaled.scales.field2


@njit(cache=True, inline='always')
def _profile_time_major(profile, primitive, coefficients, cell, cdf, integral, need_integral):
    r"""Step 4 for the time-contiguous layout ``(I, J, 2, 10, K)`` of the profiles.

    The nodes are independent lanes of the inner loop; the sum over
    :math:`(f, m)` keeps its order.
    """
    nodes = len(profile)
    for field in range(2):
        for m in range(MOMENTS):
            coefficient = coefficients[field, m]
            if coefficient == 0.:
                continue
            for k in range(nodes):
                profile[k] += coefficient * _in_cell(cdf, cell, (field, m, k))
    if not need_integral:
        return
    for k in range(nodes):
        value = 0.
        for field in range(2):
            for m in range(MOMENTS):
                coefficient = coefficients[field, m]
                if coefficient != 0.:
                    value += coefficient * _in_cell(integral, cell, (k, field, m))
        primitive[k] = value


@njit(cache=True, inline='always')
def _profile_node_major(profile, primitive, coefficients, cell, cdf, integral, need_integral):
    r"""Step 4 for the layout ``(I, J, K, 2, 10)`` of the profiles: one node at a time."""
    for k in range(len(profile)):
        value = 0.
        antiderivative = 0.
        for field in range(2):
            for m in range(MOMENTS):
                coefficient = coefficients[field, m]
                if coefficient != 0.:
                    value += coefficient * _in_cell(cdf, cell, (k, field, m))
                    if need_integral:
                        antiderivative += coefficient * _in_cell(integral, cell, (k, field, m))
        profile[k] = value
        primitive[k] = antiderivative


@njit(cache=True, inline='always')
def _group_profile(profile, primitive, coefficients, cell, cdf, integral, time_major, need_integral):
    r"""Step 4: :math:`F_k = \sum_{f,m} c_{fm} F_{fm,k}` and, if needed, the primitive, from the four corners."""
    profile[:] = 0.
    primitive[:] = 0.
    if time_major:
        _profile_time_major(profile, primitive, coefficients, cell, cdf, integral, need_integral)
    else:
        _profile_node_major(profile, primitive, coefficients, cell, cdf, integral, need_integral)


@njit(cache=True, inline='always')
def _group_primitive(primitive, coefficients, cell, integral):
    """Step 4: the primitive of the profile, for a group read exactly after its quadratic panels failed."""
    for k in range(len(primitive)):
        value = 0.
        for field in range(2):
            for m in range(MOMENTS):
                value += coefficients[field, m] * _in_cell(integral, cell, (k, field, m))
        primitive[k] = value


@njit(cache=True, inline='always')
def quadratic_bound_holds(cdf: np.ndarray, total_variation: np.ndarray, charge: float) -> bool:
    r"""Whether the quadratic panels may take a profile: :math:`\sum_k |F_{k+1} - F_k|\,V_k \le \max_k V_k\,|q|`.

    For a profile that only rises the left side is at most the right one;
    a profile of fields or moments of opposite sign varies more than its
    charge :math:`q` and is read exactly.

    Parameters
    ----------
    cdf : (K,) array
        :math:`F_k`.
    total_variation : (K - 1,) array
        :math:`V_k` of the panels (:func:`lighthit.receiver_time.quadratic_rule`).
    charge : float
        :math:`q`.

    Returns
    -------
    bool

    Example
    -------
    >>> quadratic_bound_holds(cdf=np.array([0.0, 1.0, 0.5]), total_variation=np.full(2, 0.1), charge=0.5)
    False
    """
    error = 0.
    for k in range(len(cdf) - 1):
        error += abs(cdf[k + 1] - cdf[k]) * total_variation[k]
    return error <= np.max(total_variation) * abs(charge)


# ---------------------------------------------------------------------------
# 4. Time: the profile at a bin edge
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def profile_at(u: float, step: float, cdf: np.ndarray) -> float:
    r"""The profile :math:`F` at :math:`u`, linear between the nodes :math:`u_k = k\,\Delta u`.

    ``u`` must lie in :math:`[0, u_{max}]`; the caller clips it. At the last
    node the last panel is read, so the value is :math:`F_{last}`.

    Parameters
    ----------
    u : float
        Time coordinate, :math:`0 \le u \le u_{max}`.
    step : float
        :math:`\Delta u = u_{max}/(K - 1)`.
    cdf : (K,) array
        :math:`F_k`.

    Returns
    -------
    float

    Example
    -------
    Halfway between the nodes 1 and 2 of a profile rising by 0.25 per node:

    >>> profile_at(u=0.75, step=0.5, cdf=np.linspace(0.0, 1.0, 5))
    0.375
    """
    k = min(int(u / step), len(cdf) - 2)
    fraction = u / step - k
    return (1 - fraction) * cdf[k] + fraction * cdf[k + 1]


@njit(cache=True, inline='always')
def outside_time_window(clock: float, spread: float, front: float, width: float, maximum: float,
                        edges: np.ndarray) -> bool:
    r"""Whether the profile, shifted by the clock and widened by its window, misses all bins.

    The profile is zero before :math:`t_e + t_f - \Delta t/2` and constant
    after :math:`t_e + t_f + w\sinh u_{max} + \Delta t/2`.

    Parameters
    ----------
    clock, spread : float
        :math:`t_e` and :math:`\Delta t`, ns.
    front, width : float
        :math:`t_f` and :math:`w`, ns.
    maximum : float
        :math:`u_{max}`.
    edges : (E,) array
        Bin edges, ns.

    Returns
    -------
    bool

    Example
    -------
    A front at 20 ns misses bins that end at 10 ns:

    >>> outside_time_window(clock=0.0, spread=0.0, front=20.0, width=1.0, maximum=3.0,
    ...     edges=np.array([0.0, 10.0]))
    True
    """
    return (clock + front - spread / 2 >= edges[-1]
            or clock + front + width * math.sinh(maximum) + spread / 2 <= edges[0])


@njit(cache=True, inline='always')
def local_cdf_average(lo: float, hi: float, front: float, width: float, maximum: float,
                      cdf: np.ndarray) -> float:
    r"""Mean of the profile over :math:`[t_{lo}, t_{hi}]`, summed over the few panels it covers.

    The difference of two values of the primitive :math:`I` loses precision
    when the window is short. Here the mean is taken about the value
    :math:`F_0` at the lower end, panel piece by panel piece: a piece of
    :math:`\delta` in :math:`u` from :math:`u` adds

    .. math::
        (F(u) - F_0)\,\Delta t
        + F'\,w\,\big[\cosh u\,(\delta\sinh\delta - \cosh\delta + 1)
        + \sinh u\,(\delta\cosh\delta - \sinh\delta)\big],

    :math:`\Delta t = 2w\sinh(\delta/2)\cosh(u + \delta/2)` and :math:`F'`
    the slope in :math:`u`; the brackets are summed as series below
    ``SERIES_DELTA``. A constant profile gives its value exactly.

    The series come from :math:`\sinh\delta = \sum \delta^{2n-1}/(2n-1)!`
    and :math:`\cosh\delta = \sum \delta^{2n}/(2n)!`:

    .. math::
        \delta\sinh\delta - \cosh\delta + 1
        = \sum_{n \ge 1} \frac{2n - 1}{(2n)!}\,\delta^{2n},
        \qquad
        \delta\cosh\delta - \sinh\delta
        = \sum_{n \ge 1} \frac{2n}{(2n + 1)!}\,\delta^{2n+1},

    with the coefficients :math:`1/2, 1/8, 1/144, 1/5760, 1/403200` and
    :math:`1/3, 1/30, 1/840, 1/45360, 1/3991680` of the code
    (``bracket_cosh``, ``bracket_sinh``).

    Parameters
    ----------
    lo, hi : float
        The window in the time of the profile (after the clock), ns.
    front, width : float
        :math:`t_f` and :math:`w`, ns.
    maximum : float
        :math:`u_{max}`.
    cdf : (K,) array
        :math:`F_k` on the uniform grid in :math:`u`.

    Returns
    -------
    float
        The mean of :math:`F`.

    Example
    -------
    >>> local_cdf_average(lo=10.0, hi=12.0, front=5.0, width=1.0, maximum=4.0, cdf=np.ones(5))
    1.0
    """
    step = maximum / (len(cdf) - 1)
    if hi == lo:
        u_point = min(math.asinh(max(0., lo - front) / width), maximum)
        return profile_at(u=u_point, step=step, cdf=cdf)
    length = hi - lo
    if hi <= front:
        return 0.
    start = max(lo, front)
    u = math.asinh((start - front) / width)
    if u >= maximum:
        return cdf[-1]

    # the value at the lower end, and the part of the window before the front
    baseline = profile_at(u=u, step=step, cdf=cdf)
    total = baseline * length
    if lo < front:
        total -= baseline * (min(hi, front) - lo)

    # the panel pieces up to the upper end
    end_u = math.asinh((hi - front) / width)
    while u < min(end_u, maximum):
        k = min(int(u / step), len(cdf) - 2)
        # round-off at a node must move on to the next panel
        if (k + 1) * step <= u and k < len(cdf) - 2:
            k += 1
        stop = min((k + 1) * step, end_u, maximum)
        delta = stop - u
        if delta <= 0:
            break
        dt = width * 2 * math.sinh(delta / 2) * math.cosh(u + delta / 2)
        slope = (cdf[k + 1] - cdf[k]) / step
        first = cdf[k] + slope * (u - k * step)
        if delta < SERIES_DELTA:
            delta2 = delta * delta
            bracket_cosh = delta2 * (.5 + delta2 * (.125 + delta2 * (1 / 144 + delta2 * (1 / 5760
                                                                                           + delta2 / 403200))))
            bracket_sinh = delta * delta2 * (1 / 3 + delta2 * (1 / 30 + delta2 * (1 / 840 + delta2 * (
                1 / 45360 + delta2 / 3991680))))
        else:
            bracket_cosh = delta * math.sinh(delta) - math.cosh(delta) + 1
            bracket_sinh = delta * math.cosh(delta) - math.sinh(delta)
        total += ((first - baseline) * dt
                  + slope * width * (math.cosh(u) * bracket_cosh + math.sinh(u) * bracket_sinh))
        u = stop

    # after the last node the profile is constant
    if end_u > maximum:
        total += (cdf[-1] - baseline) * (hi - (front + width * math.sinh(maximum)))
    return total / length


@njit(cache=True)
def cdf_at_edge(time: float, clock: float, spread: float, front: float, width: float, maximum: float,
                cdf: np.ndarray, integral: np.ndarray) -> float:
    r"""The profile of one group at a bin edge, averaged over its clock window.

    Without a window, :math:`F` at :math:`u = \operatorname{asinh}((t - t_e - t_f)/w)`,
    clipped at :math:`u_{max}`. With a window,

    .. math::
        \bar F(t) = \frac{w}{\Delta t}\,\big[G(t + \Delta t/2) - G(t - \Delta t/2)\big],
        \qquad
        G = I_k/w + (\text{first} - \text{second})\,F_k + \text{second}\,F_{k+1}
            + F_{last}\,(z - \sinh u_{clip}),

    :math:`z = (t - t_e - t_f)/w`, first :math:`= \sinh U - \sinh u_k`,
    second :math:`= ((U - u_k)\sinh U - \cosh U + \cosh u_k)/\Delta u`
    (module docstring) and the last term the constant profile after
    :math:`u_{max}`; ``integral`` stores :math:`I_k/w`. A window that covers at
    most three panels is averaged directly (:func:`local_cdf_average`). A
    window whose nodes all carry the same value gives that value. Every node
    of the window is compared, not only the two ends: a profile of fields or
    moments of opposite sign can leave its end value and return to it inside
    the window, and its mean there differs from the end value.

    Parameters
    ----------
    time : float
        Bin edge, ns.
    clock, spread : float
        :math:`t_e` and :math:`\Delta t`, ns.
    front, width, maximum : float
        :math:`t_f`, :math:`w` (ns) and :math:`u_{max}`.
    cdf : (K,) array
        :math:`F_k` on the uniform grid in :math:`u`.
    integral : (K,) array
        :math:`I_k / w`, the primitive at the nodes (read only with a wide
        window).

    Returns
    -------
    float

    Example
    -------
    >>> cdf = np.linspace(0.0, 1.0, 5)
    >>> value = cdf_at_edge(time=1.0 + math.sinh(1.0), clock=0.0, spread=0.0, front=1.0, width=1.0,
    ...     maximum=2.0, cdf=cdf, integral=cdf)
    >>> round(value, 12)
    0.5
    """
    t = time - clock
    step = maximum / (len(cdf) - 1)
    if spread == 0.:
        u_edge = min(math.asinh(max(0., t - front) / width), maximum)
        return profile_at(u=u_edge, step=step, cdf=cdf)
    lo = t - spread / 2
    hi = t + spread / 2
    lower = math.asinh(max(0., lo - front) / width)
    upper = math.asinh(max(0., hi - front) / width)
    k_lo = min(int(min(lower, maximum) / step), len(cdf) - 2)
    k_hi = min(int(min(upper, maximum) / step), len(cdf) - 2)
    # a profile equal at every node of the window is constant there; comparing
    # only the two end nodes would read a profile that leaves and returns to
    # its value inside the window as constant
    constant = True
    for k in range(k_lo + 1, k_hi + 2):
        if cdf[k] != cdf[k_lo]:
            constant = False
            break
    if constant:
        return cdf[k_lo]
    if k_hi - k_lo <= 2:
        return local_cdf_average(lo=lo, hi=hi, front=front, width=width, maximum=maximum, cdf=cdf)
    answer = 0.
    for sign in (-1., 1.):
        offset = t + sign * spread / 2
        z = max(0., offset - front) / width
        u = math.asinh(z)
        clipped = min(u, maximum)
        k = min(int(clipped / step), len(cdf) - 2)
        u_k = k * step
        sinh_clip = z if u <= maximum else math.sinh(maximum)
        cosh_clip = math.sqrt(1 + z * z) if u <= maximum else math.cosh(maximum)
        second = ((clipped - u_k) * sinh_clip - cosh_clip + math.cosh(u_k)) / step
        first = sinh_clip - math.sinh(u_k)
        value = integral[k] + (first - second) * cdf[k] + second * cdf[k + 1]
        value += cdf[-1] * (z - sinh_clip)
        answer += sign * value
    return width / spread * answer


@njit(cache=True, inline='always')
def add_profile_to_bins(bins: np.ndarray, edges: np.ndarray, clock: float, spread: float, front: float,
                        width: float, maximum: float, cdf: np.ndarray, integral: np.ndarray) -> None:
    r"""Add :math:`\bar F(e_{b+1}) - \bar F(e_b)` of one group to every bin (:func:`cdf_at_edge`).

    Parameters
    ----------
    bins : (E - 1,) array
        Added to in place.
    edges : (E,) array
        Bin edges, ns.
    clock, spread, front, width, maximum, cdf, integral
        As in :func:`cdf_at_edge`.

    Returns
    -------
    None

    Example
    -------
    >>> bins = np.zeros(2)
    >>> add_profile_to_bins(bins=bins, edges=np.array([0.0, 2.0, 100.0]), clock=0.0, spread=0.0, front=1.0,
    ...     width=1.0, maximum=2.0, cdf=np.linspace(0.0, 1.0, 5), integral=np.zeros(5))
    >>> bins.round(6).tolist()
    [0.440687, 0.559313]
    """
    previous = cdf_at_edge(time=edges[0], clock=clock, spread=spread, front=front, width=width, maximum=maximum,
                           cdf=cdf, integral=integral)
    for b in range(len(bins)):
        value = cdf_at_edge(time=edges[b + 1], clock=clock, spread=spread, front=front, width=width,
                            maximum=maximum, cdf=cdf, integral=integral)
        bins[b] += value - previous
        previous = value


@njit(cache=True, nogil=True)
def time_cdf_rows(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                  log_radii: np.ndarray, R: float, g: float, speed: float, maximum: float, edges: np.ndarray,
                  prepared: GroupCells | None = None) -> np.ndarray:
    """Branch and radial rows of the profile tables that the groups will read.

    The cells of :func:`atlas_cell` and the window test of
    :func:`sum_groups`; the table can then copy only these rows into a
    time-contiguous layout. A group with a non-finite or inner ``r`` or an
    ``theta`` outside :math:`[0, \\pi]` is skipped here, while
    :func:`sum_groups` raises for it.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        Groups, as in :func:`sum_groups`.
    log_radii : (I,) array
        :math:`\\ln r` of the radial rows.
    R, g : float
        Glass radius (m) and HG asymmetry.
    speed : float
        Fastest group speed, m/ns.
    maximum : float
        :math:`u_{max}`.
    edges : (E,) array
        Bin edges, ns.
    prepared : GroupCells, optional
        Cells of :func:`charge_and_time_bounds`.

    Returns
    -------
    (2, I) bool array
        Rows of the hit (0) and miss (1) branch.

    Example
    -------
    A pencil 3 m away aimed at the glass reads the two hit rows:

    >>> time_cdf_rows(radii=np.array([3.0]), angles=np.zeros(1), clocks=np.zeros(1), spreads=np.zeros(1),
    ...     log_radii=np.log(np.array([2.0, 4.0])), R=0.216, g=0.9, speed=0.22, maximum=4.0,
    ...     edges=np.array([0.0, 100.0])).tolist()
    [[True, True], [False, False]]
    """
    needed = np.zeros((2, len(log_radii)), np.bool_)
    for group in range(len(radii)):
        if prepared is not None:
            if outside_time_window(clock=clocks[group], spread=spreads[group], front=prepared.front[group],
                                   width=prepared.width[group], maximum=maximum, edges=edges):
                continue
            branch = 0 if prepared.hit[group] else 1
            i = prepared.i[group]
            needed[branch, i] = True
            needed[branch, i + 1] = True
            continue
        r = radii[group]
        theta = angles[group]
        if not math.isfinite(r) or r <= R or not 0 <= theta <= math.pi:
            continue
        # the nodes of the angular grids do not matter here: only the branch, the radial row, t_f and w are read
        cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=2, miss_nodes=2, g=g,
                          speed_max=speed)
        if outside_time_window(clock=clocks[group], spread=spreads[group], front=cell.front, width=cell.width,
                               maximum=maximum, edges=edges):
            continue
        branch = 0 if cell.hit else 1
        needed[branch, cell.i] = True
        needed[branch, cell.i + 1] = True
    return needed


# ---------------------------------------------------------------------------
# 3-5. Charge, bins and bounds of the groups of one OM
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def _deposit_quadratic(bins, edges, clock, spread, cell, profile, charge, rule_sinh_u, rule_a, rule_b,
                       rule_total_variation) -> bool:
    r"""Step 4a: deposit the quadratic panels of the profile when :func:`quadratic_bound_holds`.

    Returns
    -------
    bool
        ``True`` if the panels were deposited into ``bins``; ``False`` if the
        profile varies more than its ``charge`` allows and nothing was added,
        so the group must be read edge by edge (step 4b).
    """
    if not quadratic_bound_holds(cdf=profile, total_variation=rule_total_variation, charge=charge):
        return False
    deposit_cdf(cdf=profile, clock=clock, spread=spread, front=cell.front, width=cell.width, edges=edges,
                sinh_u=rule_sinh_u, A=rule_a, B=rule_b, bins=bins)
    return True


# 13.9 ms for the 2,178 groups and 79 bins of notebooks/order1.ipynb, with the checks of
# FirstEntryAtlas.sum_groups (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def sum_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
               moments: np.ndarray, edges: np.ndarray, log_radii: np.ndarray, R: float, g: float,
               mu: np.ndarray, mus: np.ndarray, s0w: np.ndarray, s2w: np.ndarray, speed_max: float,
               maximum: float, hit_charge: np.ndarray, hit_cdf: np.ndarray, hit_integral: np.ndarray,
               miss_charge: np.ndarray, miss_cdf: np.ndarray, miss_integral: np.ndarray,
               quadratic_time: bool, sinh_u: np.ndarray, quadratic_a: np.ndarray, quadratic_b: np.ndarray,
               quadratic_tv: np.ndarray, time_major: bool = False,
               prepared: GroupCells | None = None, levels: np.ndarray | None = None,
               level: int = 0, charges: np.ndarray | None = None) -> GroupSum:
    r"""Charge and time bins of the groups of one OM (steps 1-4).

    With ``levels``, read only groups at ``level`` in their original order.
    With precomputed group ``charges`` per unit area the pass only computes
    bins and guard counts. The caller already has the total charge.
    The coefficients :math:`c_{fm}` of a group contract its four corner
    profiles once into one profile :math:`F_k`; every bin edge then reads one
    number. With ``quadratic_time`` the panels of :math:`F` are deposited
    (:func:`lighthit.receiver_time.deposit_cdf`) when
    :func:`quadratic_bound_holds`; a group whose profile varies more (fields
    or moments of opposite sign) is read exactly and counted in ``guards``.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        Groups: :math:`r` (m), :math:`\theta` (rad), :math:`t_e` and
        :math:`\Delta t` (ns).
    moments : (G, 2, 10) array
        Arrival moments of the groups with the OM acceptance.
    edges : (E,) array
        Bin edges, ns; empty for the charge only.
    log_radii : (I,) array
        :math:`\ln r` of the radial rows.
    R, g : float
        Glass radius (m) and HG asymmetry.
    mu, mus, s0w, s2w : (B,) arrays
        :math:`\mu_t`, :math:`\mu_s` (1/m) of the bands and the weights of
        the two fields.
    speed_max : float
        Fastest group speed, m/ns.
    maximum : float
        :math:`u_{max}` of the time grid.
    hit_charge, miss_charge : (I, J, 2, 10) arrays
        Charge tables of the two branches.
    hit_cdf, miss_cdf : arrays
        Profiles, ``(I, J, K, 2, 10)``, or ``(I, J, 2, 10, K)`` with
        ``time_major``.
    hit_integral, miss_integral : (I, J, K, 2, 10) arrays
        Primitives :math:`I/w` of the profiles.
    quadratic_time : bool
        Deposit the quadratic panels when their bound allows.
    sinh_u, quadratic_a, quadratic_b, quadratic_tv : (K,) or (K - 1,) arrays
        The panels (:func:`lighthit.receiver_time.quadratic_rule`).
    time_major : bool
        Layout of the profiles; the time-contiguous one lets the inner
        loop run over the nodes without changing the order of the sums.
    prepared : GroupCells, optional
        Cells and scales from :func:`charge_and_time_bounds`.

    Returns
    -------
    GroupSum

    Example
    -------
    Tables of ones and a profile rising linearly in :math:`u`: the charge
    is the scale :math:`\mu_s e^{-\mu_t(r - R)}/r` of one band,
    :math:`0.02\,e^{-0.1\,(3 - 0.216)}/3 = 0.02 \cdot 0.75697 / 3 = 0.0050466`.
    The profile reaches 1 before the last edge at 1000 ns, so the bins hold
    the whole charge:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> profile = np.broadcast_to(np.linspace(0.0, 1.0, 5)[:, None, None], (2, 33, 5, 2, 10))
    >>> result = sum_groups(radii=np.array([3.0]), angles=np.array([0.5]), clocks=np.zeros(1),
    ...     spreads=np.zeros(1), moments=moments, edges=np.array([0.0, 20.0, 40.0, 1000.0]),
    ...     log_radii=log_radii, R=0.216, g=0.9, mu=np.array([0.1]), mus=np.array([0.02]),
    ...     s0w=np.ones(1), s2w=np.zeros(1), speed_max=0.22, maximum=4.0, hit_charge=np.ones((2, 9, 2, 10)),
    ...     hit_cdf=np.ones((2, 9, 5, 2, 10)), hit_integral=np.zeros((2, 9, 5, 2, 10)),
    ...     miss_charge=np.ones((2, 33, 2, 10)), miss_cdf=np.ascontiguousarray(profile),
    ...     miss_integral=np.zeros((2, 33, 5, 2, 10)), quadratic_time=False, sinh_u=np.zeros(5),
    ...     quadratic_a=np.zeros(4), quadratic_b=np.zeros(4), quadratic_tv=np.zeros(4))
    >>> round(result.charge, 9), round(float(result.bins.sum()), 9)
    (0.005046626, 0.005046626)
    """
    charge = 0.
    bins = np.zeros(max(0, len(edges) - 1))
    guards = 0
    nodes = hit_cdf.shape[-1] if time_major else hit_cdf.shape[2]
    profile = np.empty(nodes)
    primitive = np.empty(nodes)
    coefficients = np.empty((2, MOMENTS))
    for group in range(len(radii)):
        if levels is not None and levels[group] != level:
            continue
        r = radii[group]
        theta = angles[group]
        _check_group_geometry(r=r, theta=theta, R=R, log_radii=log_radii, rows_known=prepared is not None)

        # 1-2. cell and scale
        if prepared is None:
            scaled = _scaled_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_charge.shape[1],
                                  miss_nodes=miss_charge.shape[1], g=g, speed_max=speed_max, mu=mu, mus=mus,
                                  s0w=s0w, s2w=s2w)
        else:
            scaled = _prepared_cell(cells=prepared, group=group)
        cell = scaled.cell

        # 3. coefficients and charge
        if charges is None:
            _coefficients(coefficients=coefficients, moments=moments[group], scales=scaled.scales)
            added = _group_charge(total=charge, coefficients=coefficients, cell=cell,
                                  table=hit_charge if cell.hit else miss_charge)
            charge = added.total
            group_charge = added.group
            if not len(edges):
                continue
        else:
            group_charge = charges[group]
        clock = clocks[group]
        spread = spreads[group]
        if outside_time_window(clock=clock, spread=spread, front=cell.front, width=cell.width, maximum=maximum,
                               edges=edges):
            continue

        if charges is not None:
            _coefficients(coefficients=coefficients, moments=moments[group], scales=scaled.scales)

        # 4. one profile per group; the primitive only for a window wider
        # than the shortest panel, w du
        integral = hit_integral if cell.hit else miss_integral
        need_integral = not quadratic_time and spread > cell.width * maximum / (len(profile) - 1)
        _group_profile(profile=profile, primitive=primitive, coefficients=coefficients, cell=cell,
                       cdf=hit_cdf if cell.hit else miss_cdf, integral=integral, time_major=time_major,
                       need_integral=need_integral)

        # 4a. quadratic panels when their bound allows
        if quadratic_time:
            if _deposit_quadratic(bins=bins, edges=edges, clock=clock, spread=spread, cell=cell, profile=profile,
                                  charge=group_charge, rule_sinh_u=sinh_u, rule_a=quadratic_a, rule_b=quadratic_b,
                                  rule_total_variation=quadratic_tv):
                continue
            guards += 1
            _group_primitive(primitive=primitive, coefficients=coefficients, cell=cell, integral=integral)

        # 4b. the profile at every edge
        add_profile_to_bins(bins=bins, edges=edges, clock=clock, spread=spread, front=cell.front, width=cell.width,
                            maximum=maximum, cdf=profile, integral=primitive)
    return GroupSum(charge, bins, guards)


@njit(cache=True, nogil=True)
def charge_groups(groups: GroupColumns, charge: SpectrumCharge) -> np.ndarray:
    r"""Charge of every group, without the time tables (step 3; for screening).

    Parameters
    ----------
    groups : lighthit._receiver_band_first.GroupColumns
        Radii, angles and moments are read.
    charge : lighthit._receiver_prompt_numba.SpectrumCharge
        The errors are not read.

    Returns
    -------
    (G,) array
        Charges, without the OM area.

    Example
    -------
    Tables of ones give the scale :math:`\mu_s e^{-\mu_t(r - R)}/r`,
    :math:`0.02\,e^{-0.1\,(3 - 0.216)}/3 = 0.02 \cdot 0.75697 / 3 = 0.0050466`:

    >>> from lighthit._receiver_band_first import GroupColumns
    >>> from lighthit._receiver_prompt_numba import SpectrumCharge
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> groups = GroupColumns(radii=np.array([3.0]), angles=np.array([0.5]), clocks=np.zeros(1),
    ...     spreads=np.zeros(1), moments=moments)
    >>> hit, miss = np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10))
    >>> charge = SpectrumCharge(log_radii=np.log(np.array([2.0, 4.0])), R=0.216, g=0.9, mu=np.array([0.1]),
    ...     mus=np.array([0.02]), s0w=np.ones(1), s2w=np.zeros(1), speed_max=0.22, hit_charge=hit,
    ...     miss_charge=miss, hit_error=hit, miss_error=miss)
    >>> charge_groups(groups, charge).round(9).tolist()
    [0.005046626]
    """
    charges = np.zeros(len(groups.radii))
    for group in range(len(charges)):
        r, theta = groups.radii[group], groups.angles[group]
        _check_group_geometry(r=r, theta=theta, R=charge.R, log_radii=charge.log_radii, rows_known=False)
        scaled = _scaled_cell(r=r, theta=theta, R=charge.R, log_radii=charge.log_radii,
                              hit_nodes=charge.hit_charge.shape[1], miss_nodes=charge.miss_charge.shape[1],
                              g=charge.g, speed_max=charge.speed_max, mu=charge.mu, mus=charge.mus, s0w=charge.s0w,
                              s2w=charge.s2w)
        charges[group] = _contract_fields(table=charge.hit_charge if scaled.cell.hit else charge.miss_charge,
                                          cell=scaled.cell, moments=groups.moments[group], scales=scaled.scales,
                                          absolute=False)
    return charges


@njit(cache=True, nogil=True)
def charge_and_time_bounds(radii: np.ndarray, angles: np.ndarray, moments: np.ndarray,
                           log_radii: np.ndarray, R: float, g: float, mu: np.ndarray, mus: np.ndarray,
                           s0w: np.ndarray, s2w: np.ndarray, speed_max: float, hit_charge: np.ndarray,
                           miss_charge: np.ndarray, hit_error: np.ndarray,
                           miss_error: np.ndarray) -> ChargeBounds:
    r"""Charge and the bound of the coarse time grid of every group (steps 3, 5).

    The bound is :math:`\sum_{f,m} |c_{fm}|\,e_{fm}`, :math:`e` the stored
    total variation of the difference between the coarse and the fine
    profile (:class:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry`),
    interpolated like the charge. A positive clock window cannot raise it:
    the averaged profile is a mean of shifted copies of the profile, and the
    total variation of a mean of functions is at most the mean of their
    total variations.

    Parameters
    ----------
    radii, angles, moments, log_radii, R, g, mu, mus, s0w, s2w, speed_max
        As in :func:`sum_groups`.
    hit_charge, miss_charge, hit_error, miss_error : (I, J, 2, 10) arrays
        Charge tables and their time-grid errors.

    Returns
    -------
    ChargeBounds

    Example
    -------
    A negative coefficient gives a negative charge and a positive bound;
    with tables of ones both have the magnitude of the scale
    :math:`0.02\,e^{-0.1\,(3 - 0.216)}/3 = 0.0050466`:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> result = charge_and_time_bounds(radii=np.array([3.0]), angles=np.array([0.5]), moments=-moments,
    ...     log_radii=log_radii, R=0.216, g=0.9, mu=np.array([0.1]), mus=np.array([0.02]), s0w=np.ones(1),
    ...     s2w=np.zeros(1), speed_max=0.22, hit_charge=np.ones((2, 9, 2, 10)),
    ...     miss_charge=np.ones((2, 33, 2, 10)), hit_error=np.ones((2, 9, 2, 10)),
    ...     miss_error=np.ones((2, 33, 2, 10)))
    >>> result.charges.round(9).tolist(), result.bounds.round(9).tolist()
    ([-0.005046626], [0.005046626])
    """
    count = len(radii)
    charges = np.zeros(count)
    bounds = np.zeros(count)
    cells = GroupCells(hit=np.empty(count, np.bool_), i=np.empty(count, np.int64), j=np.empty(count, np.int64),
                       radial_fraction=np.empty(count), angular_fraction=np.empty(count), front=np.empty(count),
                       width=np.empty(count), scale_field0=np.empty(count), scale_field2=np.empty(count))
    for group in range(count):
        r = radii[group]
        _check_group_geometry(r=r, theta=angles[group], R=R, log_radii=log_radii, rows_known=False)
        scaled = _scaled_cell(r=r, theta=angles[group], R=R, log_radii=log_radii, hit_nodes=hit_charge.shape[1],
                              miss_nodes=miss_charge.shape[1], g=g, speed_max=speed_max, mu=mu, mus=mus,
                              s0w=s0w, s2w=s2w)
        cell = scaled.cell
        _store_cell(cells=cells, group=group, scaled=scaled)
        charges[group] = _contract_fields(table=hit_charge if cell.hit else miss_charge, cell=cell,
                                          moments=moments[group], scales=scaled.scales, absolute=False)
        bounds[group] = _contract_fields(table=hit_error if cell.hit else miss_error, cell=cell,
                                         moments=moments[group], scales=scaled.scales, absolute=True)
    return ChargeBounds(charges, bounds, cells)
