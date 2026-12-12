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
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`r,\ \theta`         distance and angle of a pencil       m, rad
:math:`R`                  ``R``, glass radius                  m
:math:`\rho`               ``rho``, :math:`r/R`                 1
:math:`D_m(S)`             geometry profile in glass radii      1
                           (``*_cdf``, ``*_total``,
                           ``hit_entry`` of the geometry)
:math:`S_k`                :math:`\rho - 1 + w\sinh u_k`,       1
                           path grid in glass radii
:math:`w`                  :func:`unit_path_width`              1
:math:`S_e`                path to the glass entry of a         1
                           hitting pencil
:math:`S_{end}`            :math:`\sqrt{\rho^2 - 1}` (hit),     1
                           :math:`\rho + \epsilon_{max}` (miss)
:math:`c_m`                weights of the moments of a group    1
                           (acceptance times the field
                           weights of the band)
=========================  ===================================  ==================

Method
------
1. **Cell** (:func:`lighthit._receiver_first_lookup.atlas_cell` with
   :math:`v = 1`, only the cell is used).
2. **Profile** (:func:`moment_profile`, :func:`weighted_profile`): the
   bilinear rows at the path nodes below :math:`S_{end}`, then the total
   at :math:`S_{end}`, in metres, over :math:`\rho R`
   (:meth:`lighthit.receiver_geometry.ReceiverGeometry.profile` in numpy);
   :func:`weighted_profile` first contracts the ten moments with
   :math:`c_m`. Nodes that coincide in metres keep the last value.
3. **Fold of the cubic profile** (:func:`sum_geometry_groups`): the PCHIP of
   the contracted profile (:func:`pchip_coefficients`; with the entry path
   :math:`S_e` inserted for a hitting pencil) folded analytically
   (:func:`lighthit._receiver_geometry_fold.fold_coefficients`) at the
   edges shifted by the group clock, with the clock window of the group;
   a missing pencil adds the bound of its tail beyond :math:`S_{end}`,
   :math:`\sum_m |c_m|\,\mu_s\,2\pi p_{max} e^{-\mu_t S_{end}}/R`.
4. **Fold of the linear profile** (:func:`fold_linear_moments`): the
   profile linear between the nodes; the density of a panel is constant,
   so

   .. math::
       \int_{S_i}^{S_{i+1}} e^{-\mu_t S}\,dD
       = e^{-\mu_t S_i}\,\frac{1 - e^{-z}}{z}\,(D_{i+1} - D_i),
       \qquad z = \mu_t (S_{i+1} - S_i).

   A linear profile stays positive in every bin; it is used for the tables
   of the primary track (:func:`sum_linear_pencils`), whose cubic
   acceptance enters through the ten moments, linear in the profile.

The PCHIP of step 3 is the scipy ``PchipInterpolator`` on a scalar profile;
``tests/test_receiver_geometry.py`` compares the two.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from ._receiver_first_lookup import MOMENTS, atlas_cell, bilinear
from ._receiver_geometry_fold import fold_coefficients

#: Speed passed to :func:`lighthit._receiver_first_lookup.atlas_cell`; only
#: the cell is used, not its time map.
UNIT_SPEED = 1.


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


class WeightedPath(NamedTuple):
    """Contracted cumulative profile on the path nodes of a pencil (:func:`weighted_profile`).

    Attributes
    ----------
    path_m : (P,) array
        Path nodes, m.
    values : (P, 1) array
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
    """Charge and time bins of every look at one receiver (:func:`sum_linear_pencils`).

    Attributes
    ----------
    charge : (L,) array
        Charge per look, before the collection area.
    bins : (L, E - 1) array
        Charge per look and time bin.
    """
    charge: np.ndarray
    bins: np.ndarray


@njit(cache=True)
def pchip_coefficients(path: np.ndarray, values: np.ndarray) -> np.ndarray:
    r"""Step 3: coefficients of the monotone cubic (PCHIP) of a scalar profile on a nonuniform grid.

    The slopes of Fritsch and Butland, as in scipy ``PchipInterpolator``:
    at an interior node the weighted harmonic mean of the neighbouring
    secants :math:`\delta`, with weights :math:`2h_i + h_{i-1}` and
    :math:`h_i + 2h_{i-1}`, or 0 where the secants change sign; at the ends
    the three-point formula, set to 0 against the secant and limited to
    :math:`3\delta`.

    Parameters
    ----------
    path : (P,) array
        Increasing nodes.
    values : (P,) array
        Profile at the nodes.

    Returns
    -------
    (4, P - 1, 1) array
        scipy layout: :math:`c_0 s^3 + c_1 s^2 + c_2 s + c_3`.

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
        for first, second, k in [(0, 1, 0), (n - 2, n - 3, n - 1)]:
            d = ((2 * h[first] + h[second]) * delta[first] - h[first] * delta[second]) / (h[first] + h[second])
            if d * delta[first] <= 0:
                d = 0.
            elif delta[first] * delta[second] <= 0 and abs(d) > 3 * abs(delta[first]):
                d = 3 * delta[first]
            slope[k] = d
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
    (:meth:`lighthit.receiver_geometry.ReceiverGeometry.build`).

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

    Example
    -------
    >>> unit_path_width(10.0, math.pi, 0.9)
    6.0
    """
    return 1 + .5 * rho * abs(math.sin(theta)) * (1 - abs(g)) / (1 + abs(g)) + .25 * rho * (1 - math.cos(theta))


@njit(cache=True, inline='always')
def unit_entry_path(rho: float, theta: float) -> float:
    r"""Step 3: the path :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}` to the glass entry, glass radii.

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
    >>> unit_entry_path(3.0, 0.0)
    2.0
    """
    impact = rho * math.sin(theta)
    return rho * math.cos(theta) - math.sqrt(max(0., 1 - impact * impact))


@njit(cache=True, inline='always')
def unit_tail_bound(weight: float, g: float, R: float, scattering: float, extinction: float,
                    path_end: float) -> float:
    r"""Step 3: the bound of the light of a missing pencil beyond :math:`S_{end}`.

    .. math::
        \sum_m |c_m|\,\mu_s\,2\pi p_{max}\,e^{-\mu_t S_{end}}/R, \qquad
        p_{max} = \frac{1 + |g|}{4\pi(1 - |g|)^2} .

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
    scattering, extinction : float
        :math:`\mu_s` and :math:`\mu_t`, 1/m.
    path_end : float
        :math:`S_{end}`, m.

    Returns
    -------
    float
        In the unit of :math:`c_m` times 1/m\ :sup:`2`.

    Example
    -------
    >>> round(unit_tail_bound(weight=1.0, g=0.0, R=1.0, scattering=1.0, extinction=0.0, path_end=0.0), 12)
    0.5
    """
    phase_max = (1 + abs(g)) / (4 * math.pi * (1 - abs(g)) ** 2)
    return weight * scattering * 2 * math.pi * phase_max / R * math.exp(-extinction * path_end)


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
def sum_geometry_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                        moments: np.ndarray, edges: np.ndarray, R: float, g: float, log_radii: np.ndarray,
                        maximum: float, max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray,
                        hit_entry: np.ndarray, miss_cdf: np.ndarray, miss_total: np.ndarray,
                        extinction_per_m: np.ndarray, scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray,
                        s0w: np.ndarray, s2w: np.ndarray) -> GeometryBins:
    r"""Steps 1-3 for the groups of one OM and every band: charge, time bins and tail bound.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        Distance (m), angle (rad), clock (ns) and uniform clock width (ns)
        of the groups.
    moments : (G, 2, 10) array
        Arrival moments of the two Cherenkov fields with the acceptance.
    edges : (E,) array
        Time edges, ns; empty for the charge only.
    R, g : float
        Glass radius (m) and HG asymmetry.
    log_radii : (I,) array
        :math:`\ln(\rho_i R)` of the geometry rows.
    maximum, max_excess : float
        :math:`u_{max}` and :math:`\epsilon_{max}` of the geometry.
    hit_cdf, hit_total, hit_entry, miss_cdf, miss_total : arrays
        Rows of the geometry.
    extinction_per_m, scattering_per_m, speed_m_per_ns, s0w, s2w : (B,) arrays
        Optics of the bands.

    Returns
    -------
    GeometryBins

    Example
    -------
    ``tests/test_receiver_geometry.py`` compares it with
    :meth:`lighthit.receiver_geometry.ReceiverGeometry.fold` group by
    group.
    """
    charge = 0.
    bins = np.zeros(max(0, len(edges) - 1))
    tail = 0.
    nodes = hit_cdf.shape[2]
    storage = np.empty(nodes + 2)
    values = np.empty(nodes + 2)
    for group in range(len(radii)):
        r = radii[group]
        theta = angles[group]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('pencil outside receiver geometry atlas')

        # 1. the cell
        cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_total.shape[1],
                          miss_nodes=miss_total.shape[1], g=g, speed_max=UNIT_SPEED)
        hit = cell.hit
        i = cell.i
        j = cell.j
        radial_fraction = cell.radial_fraction
        angular_fraction = cell.angular_fraction
        rho = r / R
        extent = math.sqrt((rho - 1) * (rho + 1)) if hit else rho + max_excess
        width = unit_path_width(rho, theta, g)
        cdf = hit_cdf if hit else miss_cdf
        total = hit_total if hit else miss_total
        entry = unit_entry_path(rho, theta) if hit else -1.
        for band in range(len(extinction_per_m)):
            weights = moments[group, 0] * s0w[band] + moments[group, 1] * s2w[band]
            scale = 1 / (rho * R)

            # 2. the contracted profile, the entry inserted
            used = 0
            inserted = False
            for k in range(nodes):
                path = rho - 1 + width * math.sinh(maximum * k / (nodes - 1))
                if path >= extent:
                    break
                if hit and not inserted and path > entry > rho - 1:
                    storage[used] = entry * R
                    values[used] = contracted_row(data=hit_entry, i=i, j=j, radial_fraction=radial_fraction,
                                                  angular_fraction=angular_fraction, weights=weights, factor=scale)
                    used += 1
                    inserted = True
                storage[used] = path * R
                values[used] = contracted_row(data=cdf[:, :, k, :], i=i, j=j, radial_fraction=radial_fraction,
                                              angular_fraction=angular_fraction, weights=weights, factor=scale)
                used += 1
            storage[used] = extent * R
            values[used] = contracted_row(data=total, i=i, j=j, radial_fraction=radial_fraction,
                                          angular_fraction=angular_fraction, weights=weights, factor=scale)
            used += 1
            # nodes that coincide in metres keep the last value
            keep = 1
            for k in range(1, used):
                if storage[k] > storage[keep - 1]:
                    storage[keep] = storage[k]
                    values[keep] = values[k]
                    keep += 1
                elif keep > 1:
                    values[keep - 1] = values[k]
            path = storage[:keep]
            curve = values[:keep]

            # 3. the fold of the cubic profile and the tail bound
            folded = fold_coefficients(path=path, coeff=pchip_coefficients(path, curve),
                                       extinction_per_m=extinction_per_m[band], scattering_per_m=scattering_per_m[band],
                                       speed_m_per_ns=speed_m_per_ns[band], edges=edges - clocks[group],
                                       clock_width=spreads[group])
            charge += folded.charge[0]
            for edge in range(len(bins)):
                bins[edge] += folded.cdf[edge + 1, 0] - folded.cdf[edge, 0]
            if not hit:
                tail += unit_tail_bound(weight=np.sum(np.abs(weights)), g=g, R=R, scattering=scattering_per_m[band],
                                        extinction=extinction_per_m[band], path_end=path[-1])
    return GeometryBins(charge=charge, bins=bins, tail_bound=tail)


@njit(cache=True)
def moment_profile(r: float, theta: float, R: float, g: float, log_radii: np.ndarray, maximum: float,
                   max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray, miss_cdf: np.ndarray,
                   miss_total: np.ndarray) -> PathMoments:
    r"""Steps 1-2: the ten interpolated cumulative moments of one pencil on its path nodes.

    Parameters
    ----------
    r, theta : float
        Distance (m) and angle (rad) of the pencil.
    R, g, log_radii, maximum, max_excess, hit_cdf, hit_total, miss_cdf, miss_total
        As in :func:`sum_geometry_groups`.

    Returns
    -------
    PathMoments

    Example
    -------
    ``tests/test_receiver_geometry.py`` reads a geometry row through
    :func:`sum_linear_pencils`.
    """
    cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_total.shape[1],
                      miss_nodes=miss_total.shape[1], g=g, speed_max=UNIT_SPEED)
    hit = cell.hit
    i = cell.i
    j = cell.j
    radial_fraction = cell.radial_fraction
    angular_fraction = cell.angular_fraction
    rho = r / R
    extent = math.sqrt((rho - 1) * (rho + 1)) if hit else rho + max_excess
    width = unit_path_width(rho, theta, g)
    cdf = hit_cdf if hit else miss_cdf
    total = hit_total if hit else miss_total
    nodes = cdf.shape[2]
    paths = np.empty(nodes + 1)
    moments = np.empty((nodes + 1, MOMENTS))
    used = 0
    scale = 1 / (rho * R)
    for k in range(nodes + 1):
        path = rho - 1 + width * math.sinh(maximum * k / (nodes - 1)) if k < nodes else extent
        final = path >= extent
        if final:
            path = extent
        paths[used] = path * R
        a = total if final else cdf[:, :, k, :]
        for m in range(MOMENTS):
            moments[used, m] = scale * bilinear(table=a, i=i, j=j, tail=(m,), radial_fraction=radial_fraction,
                                                angular_fraction=angular_fraction)
        if used > 0 and paths[used] == paths[used - 1]:
            if used > 1:
                moments[used - 1] = moments[used]
        else:
            used += 1
        if final:
            break
    return PathMoments(path_m=paths[:used], moments=moments[:used], hit=hit)


@njit(cache=True)
def weighted_profile(r: float, theta: float, R: float, g: float, log_radii: np.ndarray, maximum: float,
                     max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray, miss_cdf: np.ndarray,
                     miss_total: np.ndarray, weights: np.ndarray) -> WeightedPath:
    r"""Steps 1-2: the profile of one pencil contracted with the moment weights :math:`c_m`.

    Parameters
    ----------
    r, theta, R, g, log_radii, maximum, max_excess, hit_cdf, hit_total, miss_cdf, miss_total
        As in :func:`moment_profile`.
    weights : (10,) array
        :math:`c_m`.

    Returns
    -------
    WeightedPath

    Example
    -------
    ``tests/test_receiver_geometry.py`` compares it with the contraction of
    :func:`moment_profile`.
    """
    cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=hit_total.shape[1],
                      miss_nodes=miss_total.shape[1], g=g, speed_max=UNIT_SPEED)
    hit = cell.hit
    i = cell.i
    j = cell.j
    radial_fraction = cell.radial_fraction
    angular_fraction = cell.angular_fraction
    rho = r / R
    extent = math.sqrt((rho - 1) * (rho + 1)) if hit else rho + max_excess
    width = unit_path_width(rho, theta, g)
    cdf = hit_cdf if hit else miss_cdf
    total = hit_total if hit else miss_total
    nodes = cdf.shape[2]
    paths = np.empty(nodes + 1)
    values = np.empty((nodes + 1, 1))
    used = 0
    scale = 1 / (rho * R)
    for k in range(nodes + 1):
        path = rho - 1 + width * math.sinh(maximum * k / (nodes - 1)) if k < nodes else extent
        final = path >= extent
        if final:
            path = extent
        paths[used] = path * R
        value = 0.
        for m in range(MOMENTS):
            if final:
                row = bilinear(table=total, i=i, j=j, tail=(m,), radial_fraction=radial_fraction,
                               angular_fraction=angular_fraction)
            else:
                row = bilinear(table=cdf, i=i, j=j, tail=(k, m), radial_fraction=radial_fraction,
                               angular_fraction=angular_fraction)
            value += weights[m] * scale * row
        values[used, 0] = value
        if used > 0 and paths[used] == paths[used - 1]:
            if used > 1:
                values[used - 1, 0] = value
        else:
            used += 1
        if final:
            break
    return WeightedPath(path_m=paths[:used], values=values[:used])


@njit(cache=True, nogil=True)
def fold_linear_moments(path: np.ndarray, moments: np.ndarray, extinction_per_m: float, scattering_per_m: float,
                        speed_m_per_ns: float, edges: np.ndarray) -> LinearFold:
    r"""Step 4: exact attenuation of a cumulative profile linear between its nodes.

    Parameters
    ----------
    path : (P,) array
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

    >>> folded = fold_linear_moments(path=np.array([0.0, 1.0]), moments=np.array([[0.0], [1.0]]), extinction_per_m=0.0,
    ...     scattering_per_m=0.02, speed_m_per_ns=0.25, edges=np.array([2.0, 8.0]))
    >>> folded.charge.tolist(), folded.cdf[:, 0].tolist()
    ([0.02], [0.01, 0.02])
    """
    prefix = np.zeros_like(moments)
    for i in range(len(path) - 1):
        width = path[i + 1] - path[i]
        z = extinction_per_m * width
        weight = math.exp(-extinction_per_m * path[i]) * (-math.expm1(-z) / z if z > 0 else 1.)
        for m in range(moments.shape[1]):
            prefix[i + 1, m] = prefix[i, m] + weight * (moments[i + 1, m] - moments[i, m])
    cdf = np.empty((len(edges), moments.shape[1]))
    for j in range(len(edges)):
        stop = edges[j] * speed_m_per_ns
        if stop <= path[0]:
            cdf[j, :] = 0.
            continue
        if stop >= path[-1]:
            cdf[j, :] = scattering_per_m * prefix[-1]
            continue
        i = min(np.searchsorted(path, stop, side='right') - 1, len(path) - 2)
        width = stop - path[i]
        z = extinction_per_m * width
        weight = (math.exp(-extinction_per_m * path[i])
                  * (-math.expm1(-z) / extinction_per_m if extinction_per_m > 0 else width) / (path[i + 1] - path[i]))
        for m in range(moments.shape[1]):
            cdf[j, m] = scattering_per_m * (prefix[i, m] + weight * (moments[i + 1, m] - moments[i, m]))
    return LinearFold(charge=scattering_per_m * prefix[-1], cdf=cdf)


@njit(cache=True, inline='always')
def look_weights(look: np.ndarray, basis_x: np.ndarray, direction: np.ndarray, polynomial: np.ndarray,
                 weight: float) -> np.ndarray:
    r"""The ten moment weights of a cubic acceptance :math:`a_0 + a_1\eta + a_2\eta^2 + a_3\eta^3` for one look.

    With the look :math:`(x, y, z)` in the frame of the pencil (``basis_x``,
    the pencil direction as :math:`z`), :math:`y^2 = 1 - x^2 - z^2`, the
    monomials of the arrival direction contract with the moments in the
    order of :data:`lighthit.receiver_first.MOMENT_POWERS`.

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
    """
    a0, a1, a2, a3 = polynomial
    x = np.dot(look, basis_x)
    z = np.dot(look, direction)
    y2 = max(0., 1 - x * x - z * z)
    return np.array([a0 + a2 * y2, a1 * x + 3 * a3 * x * y2, a1 * z + 3 * a3 * z * y2,
                     a2 * (x * x - y2), 2 * a2 * x * z, a2 * (z * z - y2), a3 * (x * x * x - 3 * x * y2),
                     3 * a3 * z * (x * x - y2), 3 * a3 * x * (z * z - y2), a3 * (z * z * z - 3 * z * y2)]) * weight


@njit(cache=True, nogil=True)
def sum_linear_pencils(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, source_weight: np.ndarray,
                       direction: np.ndarray, basis_x: np.ndarray, looks: np.ndarray, polynomial: np.ndarray,
                       edges: np.ndarray, R: float, g: float, log_radii: np.ndarray, maximum: float,
                       max_excess: float, hit_cdf: np.ndarray, hit_total: np.ndarray, miss_cdf: np.ndarray,
                       miss_total: np.ndarray, extinction_per_m: float, scattering_per_m: float,
                       speed_m_per_ns: float) -> LookCharges:
    r"""Step 4 for the pencils of a track segment at one receiver, every look at once.

    All looks share the position and the clock of the receiver; the
    profile of each pencil is read once, folded linearly and contracted
    with the weights of every look (:func:`look_weights`). With one look
    the profile is contracted before the fold.

    Parameters
    ----------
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
        As in :func:`sum_geometry_groups`.
    extinction_per_m, scattering_per_m, speed_m_per_ns : float
        Optics of one band.

    Returns
    -------
    LookCharges

    Example
    -------
    ``tests/test_receiver_geometry.py`` compares one pencil with
    :meth:`lighthit.receiver_geometry.ReceiverGeometry.fold`.
    """
    from_weights = np.empty((len(looks), MOMENTS))
    charge = np.zeros(len(looks))
    bins = np.zeros((len(looks), max(0, len(edges) - 1)))
    for ray in range(len(radii)):
        r = radii[ray]
        theta = angles[ray]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('quadrature pencil outside receiver geometry atlas')
        for j in range(len(looks)):
            from_weights[j] = look_weights(look=looks[j], basis_x=basis_x[ray], direction=direction[ray],
                                           polynomial=polynomial, weight=source_weight[ray])
        if len(looks) == 1:
            # one OM: contract before the fold
            profile = weighted_profile(r=r, theta=theta, R=R, g=g, log_radii=log_radii, maximum=maximum,
                                       max_excess=max_excess, hit_cdf=hit_cdf, hit_total=hit_total,
                                       miss_cdf=miss_cdf, miss_total=miss_total, weights=from_weights[0])
            folded = fold_linear_moments(path=profile.path_m, moments=profile.values, extinction_per_m=extinction_per_m,
                                         scattering_per_m=scattering_per_m, speed_m_per_ns=speed_m_per_ns,
                                         edges=edges - clocks[ray])
            charge[0] += folded.charge[0]
            for t in range(len(edges) - 1):
                bins[0, t] += folded.cdf[t + 1, 0] - folded.cdf[t, 0]
            continue
        profile = moment_profile(r=r, theta=theta, R=R, g=g, log_radii=log_radii, maximum=maximum,
                                 max_excess=max_excess, hit_cdf=hit_cdf, hit_total=hit_total, miss_cdf=miss_cdf,
                                 miss_total=miss_total)
        folded = fold_linear_moments(path=profile.path_m, moments=profile.moments, extinction_per_m=extinction_per_m,
                                     scattering_per_m=scattering_per_m, speed_m_per_ns=speed_m_per_ns,
                                     edges=edges - clocks[ray])
        for j in range(len(looks)):
            for m in range(MOMENTS):
                charge[j] += from_weights[j, m] * folded.charge[m]
            for t in range(len(edges) - 1):
                for m in range(MOMENTS):
                    bins[j, t] += from_weights[j, m] * (folded.cdf[t + 1, m] - folded.cdf[t, m])
    return LookCharges(charge=charge, bins=bins)
