r"""Order 1 of pencil groups in one wavelength band, from the path profiles of the glass.

Why
---
The tables of :mod:`lighthit._receiver_first_lookup` are folded over the
whole detected spectrum. A source that radiates in part of the spectrum (a
slow particle below the threshold of the blue, a fused band of the shower
route) needs order 1 band by band. The geometry of the glass does not depend
on the band: :class:`lighthit.receiver_geometry.ReceiverGeometry` stores, for a
unit pencil, the cumulative arrival moments against the total optical path
:math:`S`. A band only adds its attenuation, which is folded here
(:class:`lighthit.receiver_first_spectral.SpectralFirstEntry` stores the folds
of the prepared bands on a coarse grid).

Notation
--------
=====================  ===============================  ==================
symbol                 name in the code                 unit
=====================  ===============================  ==================
:math:`S`              total optical path               m
:math:`S_f`            ``front``, :math:`r - R`         m
:math:`S_{max}`        ``extent``, largest path         m
:math:`D_m(S)`         ``raw``: cumulative arrival      1
                       moment :math:`m` of the
                       geometry, unattenuated, over
                       the scale
                       :math:`\mu_s e^{-\mu_t(r -
                       R)}/r` (1/m^2) of the charge
:math:`\mu_t,\ \mu_s`  ``mu``, ``mus`` of the band      1/m
:math:`v`              ``speed`` of the band            m/ns
:math:`s_0,\ s_2`      weights of the two Cherenkov     1
                       fields in the band
=====================  ===============================  ==================

Method
------
1. **Path grid** (:func:`node_paths`): for the geometry row of
   :math:`(r, \theta)` the paths
   :math:`S_k = \min(S_{max},\ S_f + w\sinh(u_{max} k/(K-1)))`, with the path
   scale :math:`w` of :func:`lighthit._receiver_first_lookup.path_width`.
   A pencil that enters the glass has no order 1 after the tangent length,
   :math:`S_{max} = \sqrt{r^2 - R^2}`; the others are cut at
   :math:`r + R\,\epsilon_{max}` (``max_excess_unit`` of the geometry).
2. **Fold** (:func:`fold_row`): the attenuation of the band over each panel,
   the increments of :math:`D` taken uniform in :math:`S` inside it:

   .. math::
       F_{m,k} = \sum_{k' \le k} e^{-\mu_t (S_{k'-1} - S_f)}\,
       \frac{1 - e^{-z}}{z}\,\big(D_m(S_{k'}) - D_m(S_{k'-1})\big),
       \qquad z = \mu_t (S_{k'} - S_{k'-1}),

   relative to the front; the factor :math:`\mu_s e^{-\mu_t(r - R)}/r` is
   applied with the moments.
3. **Charge** (:func:`charge_only`, :func:`charge_bounds`):
   :math:`\sum_m (s_0 M_{0m} + s_2 M_{2m})\,\mu_s e^{-\mu_t(r - R)}/r\ q_m`
   with :math:`q` the interpolated last value of :math:`F`, and the bound of
   the coarse time grid as in
   :func:`lighthit._receiver_first_lookup.charge_and_time_bounds`.
4. **Time bins** (:func:`sum_band_groups`): the profile of a group from the
   coarse folds, or, for the groups the error budget selects, folded on the
   full path grid of the geometry; its last value is set to the charge of
   step 3 (computed on the full grid); then the quadratic panels or the exact
   profile at every edge, as in :func:`lighthit._receiver_first_lookup.sum_groups`
   (:func:`lighthit._receiver_first_lookup.quadratic_bound_holds`,
   :func:`lighthit._receiver_first_lookup.add_profile_to_bins`).

Measurements of the band tables: ``docs/order1.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from ._receiver_first_lookup import (MOMENTS, add_profile_to_bins, atlas_cell, bilinear, outside_time_window,
                                     path_width, quadratic_bound_holds)
from .receiver_time import deposit_cdf


class BandCharges(NamedTuple):
    """Charge and time-grid bound of every group in one band (:func:`charge_bounds`).

    Attributes
    ----------
    charges : (G,) array
        Charges, without the OM area.
    bounds : (G,) array
        Bounds of the bins' L1 error on the coarse time grid.
    """
    charges: np.ndarray
    bounds: np.ndarray


class BandBins(NamedTuple):
    """Time bins of the groups of one OM in one band (:func:`sum_band_groups`).

    Attributes
    ----------
    bins : (E - 1,) array
        Charge per bin.
    guards : int
        Groups read exactly after their quadratic panels failed the bound.
    """
    bins: np.ndarray
    guards: int


@njit(cache=True)
def node_paths(r: float, R: float, hit: bool, j: int, count: int, g: float, maximum: float, nodes: int,
               excess: float) -> np.ndarray:
    r"""Path grid :math:`S_k` of the angular row ``j`` at the distance ``r`` (step 1).

    The angle of row ``j`` inverts the coordinate of
    :func:`lighthit._receiver_first_lookup.atlas_cell`, :math:`x = j/(J-1)`:
    :math:`\theta = \arcsin(\tfrac Rr\sin\tfrac{\pi x}{2})` (hit) or
    :math:`\theta = \alpha + \tfrac Rr\sinh(x\operatorname{asinh}(\tfrac rR(\pi - \alpha)))`
    (miss).

    Parameters
    ----------
    r, R : float
        Distance and glass radius, m.
    hit : bool
        Branch.
    j, count : int
        Angular row and number of rows of the branch.
    g : float
        HG asymmetry.
    maximum : float
        :math:`u_{max}`.
    nodes : int
        Nodes :math:`K` of the path grid.
    excess : float
        :math:`\epsilon_{max}`, largest path beyond :math:`r` in glass radii.

    Returns
    -------
    (K,) array
        :math:`S_k`, m.

    Example
    -------
    A pencil aimed along the OM direction (hit, row 0) ends at the tangent
    length :math:`\sqrt{r^2 - R^2} = 2.9922` m; one just beside the glass
    (miss, row 0) goes on:

    >>> node_paths(r=3.0, R=0.216, hit=True, j=0, count=9, g=0.9, maximum=6.0, nodes=4,
    ...     excess=10.0).round(4).tolist()
    [2.784, 2.9922, 2.9922, 2.9922]
    >>> node_paths(r=3.0, R=0.216, hit=False, j=0, count=33, g=0.9, maximum=3.0, nodes=4,
    ...     excess=10.0).round(4).tolist()
    [2.784, 3.0468, 3.5951, 5.0243]
    """
    x = j / (count - 1)
    cap = math.asin(R / r)
    theta = (math.asin(R / r * math.sin(math.pi * x / 2)) if hit else
             cap + R / r * math.sinh(x * math.asinh(r / R * (math.pi - cap))))
    width = path_width(r=r, theta=theta, R=R, g=g)
    extent = math.sqrt((r - R) * (r + R)) if hit else r + R * excess
    paths = np.empty(nodes)
    for k in range(nodes):
        paths[k] = min(extent, r - R + width * math.sinh(maximum * k / (nodes - 1)))
    return paths


@njit(cache=True, nogil=True)
def fold_row(raw: np.ndarray, paths: np.ndarray, mu: np.ndarray, front: float) -> np.ndarray:
    r"""Attenuated cumulative moments of one geometry row in every band (step 2).

    Parameters
    ----------
    raw : (K, 10) array
        :math:`D_m(S_k)`.
    paths : (K,) array
        :math:`S_k`, m.
    mu : (B,) array
        :math:`\mu_t` of the bands, 1/m.
    front : float
        :math:`S_f = r - R`, m.

    Returns
    -------
    (B, K, 10) array
        :math:`F_{m,k}` of every band.

    Example
    -------
    No attenuation leaves the moments as they are:

    >>> raw = np.outer(np.linspace(0.0, 1.0, 3), np.ones(10))
    >>> fold_row(raw=raw, paths=np.array([1.0, 2.0, 3.0]), mu=np.zeros(1), front=1.0)[0, :, 0].tolist()
    [0.0, 0.5, 1.0]
    """
    result = np.zeros((len(mu), len(paths), MOMENTS))
    for band in range(len(mu)):
        for k in range(1, len(paths)):
            step = paths[k] - paths[k - 1]
            z = mu[band] * step
            factor = math.exp(-mu[band] * (paths[k - 1] - front)) * (-math.expm1(-z) / z if z > 0 else 1.)
            for m in range(MOMENTS):
                result[band, k, m] = result[band, k - 1, m] + factor * (raw[k, m] - raw[k - 1, m])
    return result


@njit(cache=True, nogil=True)
def charge_only(radii: np.ndarray, angles: np.ndarray, moments: np.ndarray, R: float, g: float,
                log_radii: np.ndarray, mu: float, mus: float, speed: float, s0: float, s2: float,
                hit_charge: np.ndarray, miss_charge: np.ndarray) -> np.ndarray:
    r"""Charge of every group in one band (step 3; for screening).

    Parameters
    ----------
    radii, angles : (G,) arrays
        :math:`r` (m) and :math:`\theta` (rad) of the groups.
    moments : (G, 2, 10) array
        Arrival moments of the groups with the OM acceptance.
    R, g : float
        Glass radius (m) and HG asymmetry.
    log_radii : (I,) array
        :math:`\ln r` of the radial rows.
    mu, mus, speed : float
        :math:`\mu_t`, :math:`\mu_s` (1/m) and :math:`v` (m/ns) of the band.
    s0, s2 : float
        Weights of the two fields.
    hit_charge, miss_charge : (I, J, 10) arrays
        Charges of the band.

    Returns
    -------
    (G,) array

    Example
    -------
    Tables of ones give the scale :math:`\mu_s e^{-\mu_t(r - R)}/r`:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> charge_only(radii=np.array([3.0]), angles=np.array([0.5]), moments=moments, R=0.216, g=0.9,
    ...     log_radii=log_radii, mu=0.1, mus=0.02, speed=0.22, s0=1.0, s2=0.0,
    ...     hit_charge=np.ones((2, 9, 10)), miss_charge=np.ones((2, 33, 10))).round(9).tolist()
    [0.005046626]
    """
    charges = np.zeros(len(radii))
    for group in range(len(radii)):
        r = radii[group]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('pencil outside spectral Q1 atlas')
        cell = atlas_cell(r=r, theta=angles[group], R=R, log_radii=log_radii, hit_nodes=hit_charge.shape[1],
                          miss_nodes=miss_charge.shape[1], g=g, speed_max=speed)
        table = hit_charge if cell.hit else miss_charge
        scale = mus * math.exp(-mu * (r - R)) / r
        for m in range(MOMENTS):
            weight = (s0 * moments[group, 0, m] + s2 * moments[group, 1, m]) * scale
            value = bilinear(table, cell.i, cell.j, (m,), cell.radial_fraction, cell.angular_fraction)
            charges[group] += weight * value
    return charges


@njit(cache=True, nogil=True)
def charge_bounds(radii: np.ndarray, angles: np.ndarray, moments: np.ndarray, R: float, g: float,
                  log_radii: np.ndarray, mu: float, mus: float, speed: float, s0: float, s2: float,
                  hit_charge: np.ndarray, miss_charge: np.ndarray, hit_error: np.ndarray,
                  miss_error: np.ndarray) -> BandCharges:
    r"""Charge and coarse time-grid bound of every group in one band (step 3).

    Parameters
    ----------
    radii, angles, moments, R, g, log_radii, mu, mus, speed, s0, s2, hit_charge, miss_charge
        As in :func:`charge_only`.
    hit_error, miss_error : (I, J, 10) arrays
        Total variation of the coarse profiles against the full path grid.

    Returns
    -------
    BandCharges

    Example
    -------
    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> result = charge_bounds(radii=np.array([3.0]), angles=np.array([0.5]), moments=-moments, R=0.216,
    ...     g=0.9, log_radii=log_radii, mu=0.1, mus=0.02, speed=0.22, s0=1.0, s2=0.0,
    ...     hit_charge=np.ones((2, 9, 10)), miss_charge=np.ones((2, 33, 10)), hit_error=np.ones((2, 9, 10)),
    ...     miss_error=np.ones((2, 33, 10)))
    >>> result.charges.round(9).tolist(), result.bounds.round(9).tolist()
    ([-0.005046626], [0.005046626])
    """
    charges = np.zeros(len(radii))
    bounds = np.zeros(len(radii))
    for group in range(len(radii)):
        r = radii[group]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('pencil outside spectral Q1 atlas')
        cell = atlas_cell(r=r, theta=angles[group], R=R, log_radii=log_radii, hit_nodes=hit_charge.shape[1],
                          miss_nodes=miss_charge.shape[1], g=g, speed_max=speed)
        table = hit_charge if cell.hit else miss_charge
        errors = hit_error if cell.hit else miss_error
        scale = mus * math.exp(-mu * (r - R)) / r
        for m in range(MOMENTS):
            weight = (s0 * moments[group, 0, m] + s2 * moments[group, 1, m]) * scale
            value = bilinear(table, cell.i, cell.j, (m,), cell.radial_fraction, cell.angular_fraction)
            error = bilinear(errors, cell.i, cell.j, (m,), cell.radial_fraction, cell.angular_fraction)
            charges[group] += weight * value
            bounds[group] += abs(weight) * error
    return BandCharges(charges, bounds)


@njit(cache=True, inline='always')
def _band_profile(profile, nodes, weights, cell, fine_grid, coarse, raw, geometry_indices, raw_radii, raw_excess,
                  R, g, mu, maximum):
    r"""Step 4: :math:`\sum_m w_m F_{m,k}` of a group from its four corners, coarse or folded on the full path grid."""
    profile[:nodes] = 0.
    for radial_row, radial_weight in ((cell.i, 1 - cell.radial_fraction), (cell.i + 1, cell.radial_fraction)):
        for angular_row, angular_weight in ((cell.j, 1 - cell.angular_fraction),
                                            (cell.j + 1, cell.angular_fraction)):
            if radial_weight * angular_weight == 0:
                continue
            if fine_grid:
                original = geometry_indices[radial_row]
                physical_r = raw_radii[original] * R
                paths = node_paths(r=physical_r, R=R, hit=cell.hit, j=angular_row, count=coarse.shape[1], g=g,
                                   maximum=maximum, nodes=nodes, excess=raw_excess)
                folded = fold_row(raw=raw[original, angular_row], paths=paths, mu=np.array([mu]),
                                  front=physical_r - R)[0]
            else:
                folded = coarse[radial_row, angular_row]
            for k in range(nodes):
                for m in range(MOMENTS):
                    profile[k] += radial_weight * angular_weight * weights[m] * folded[k, m]


# SpectralFirstEntry.sum_groups (charge_bounds, then this kernel on the full path grid for every
# group) takes 24-28 ms for the 2,178 groups and 79 bins of notebooks/order1.ipynb (one thread,
# 2026-12-12, loaded machine): NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def sum_band_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                    moments: np.ndarray, edges: np.ndarray, fine: np.ndarray, charges: np.ndarray, R: float,
                    g: float, log_radii: np.ndarray, mu: float, mus: float, speed: float, s0: float, s2: float,
                    maximum: float, hit_cdf: np.ndarray, miss_cdf: np.ndarray, geometry_indices: np.ndarray,
                    raw_hit: np.ndarray, raw_miss: np.ndarray, raw_radii: np.ndarray, raw_excess: float,
                    coarse_sinh: np.ndarray, coarse_linear: np.ndarray, fine_sinh: np.ndarray,
                    fine_linear: np.ndarray, quadratic: np.ndarray, coarse_u: np.ndarray, coarse_a: np.ndarray,
                    coarse_b: np.ndarray, fine_u: np.ndarray, fine_a: np.ndarray, fine_b: np.ndarray,
                    coarse_tv: np.ndarray, fine_tv: np.ndarray) -> BandBins:
    r"""Time bins of the groups of one OM in one band (step 4).

    Parameters
    ----------
    radii, angles, clocks, spreads, moments : arrays
        Groups, as in :func:`lighthit._receiver_first_lookup.sum_groups`.
    edges : (E,) array
        Bin edges, ns.
    fine : (G,) bool array
        Groups folded on the full path grid.
    charges : (G,) array
        Their charges from :func:`charge_bounds`, the last profile value.
    R, g, log_radii, mu, mus, speed, s0, s2
        As in :func:`charge_only`.
    maximum : float
        :math:`u_{max}`.
    hit_cdf, miss_cdf : (I, J, K, 10) arrays
        Coarse folds of the band.
    geometry_indices : (I,) int64 array
        Row of the geometry for every radial row.
    raw_hit, raw_miss : arrays
        :math:`D_m` of the geometry on the full path grid.
    raw_radii : array
        Radii of the geometry rows in glass radii.
    raw_excess : float
        :math:`\epsilon_{max}` of the geometry.
    coarse_sinh, coarse_linear, fine_sinh, fine_linear : arrays
        Panel weights of the primitive: :math:`\sinh u_{k+1} - \sinh u_k` and
        :math:`(\Delta u\sinh u_{k+1} - \cosh u_{k+1} + \cosh u_k)/\Delta u`.
    quadratic : (G,) bool array
        Groups that may use the quadratic panels.
    coarse_u, coarse_a, coarse_b, fine_u, fine_a, fine_b, coarse_tv, fine_tv : arrays
        Quadratic panels of the two grids
        (:func:`lighthit.receiver_time.quadratic_rule`).

    Returns
    -------
    BandBins

    Example
    -------
    Without groups the bins stay empty:

    >>> empty = np.empty(0)
    >>> no_groups = np.empty((0, 2, 10))
    >>> rows = np.zeros((2, 3, 5, 10))
    >>> panels = np.zeros(4)
    >>> result = sum_band_groups(radii=empty, angles=empty, clocks=empty, spreads=empty, moments=no_groups,
    ...     edges=np.array([0.0, 10.0, 20.0]), fine=np.zeros(0, np.bool_), charges=empty, R=0.216, g=0.9,
    ...     log_radii=np.log(np.array([2.0, 4.0])), mu=0.1, mus=0.02, speed=0.22, s0=1.0, s2=0.0,
    ...     maximum=4.0, hit_cdf=rows, miss_cdf=rows, geometry_indices=np.zeros(2, np.int64),
    ...     raw_hit=np.zeros((1, 3, 8, 10)), raw_miss=np.zeros((1, 3, 8, 10)), raw_radii=np.array([10.0]),
    ...     raw_excess=10.0, coarse_sinh=panels, coarse_linear=panels, fine_sinh=panels,
    ...     fine_linear=panels, quadratic=np.zeros(0, np.bool_), coarse_u=np.zeros(5), coarse_a=panels,
    ...     coarse_b=panels, fine_u=np.zeros(5), fine_a=panels, fine_b=panels, coarse_tv=panels,
    ...     fine_tv=panels)
    >>> result.bins.tolist(), result.guards
    ([0.0, 0.0], 0)
    """
    bins = np.zeros(max(0, len(edges) - 1))
    coarse_nodes = hit_cdf.shape[2]
    raw_nodes = raw_hit.shape[2]
    guards = 0
    profile = np.empty(raw_nodes)
    primitive = np.empty(raw_nodes)
    for group in range(len(radii)):
        r = radii[group]
        cell = atlas_cell(r=r, theta=angles[group], R=R, log_radii=log_radii, hit_nodes=hit_cdf.shape[1],
                          miss_nodes=miss_cdf.shape[1], g=g, speed_max=speed)
        clock = clocks[group]
        spread = spreads[group]
        if outside_time_window(clock=clock, spread=spread, front=cell.front, width=cell.width, maximum=maximum,
                               edges=edges):
            continue
        fine_grid = fine[group]
        scale = mus * math.exp(-mu * (r - R)) / r
        weights = (moments[group, 0] * s0 + moments[group, 1] * s2) * scale

        # the profile from the four corners, coarse or folded on the full grid
        nodes = raw_nodes if fine_grid else coarse_nodes
        _band_profile(profile, nodes, weights, cell, fine_grid, hit_cdf if cell.hit else miss_cdf,
                      raw_hit if cell.hit else raw_miss, geometry_indices, raw_radii, raw_excess, R, g, mu,
                      maximum)
        # the last value is the charge, stored on the full path grid
        profile[0] = 0.
        profile[nodes - 1] = charges[group]

        # quadratic panels when their bound allows
        if quadratic[group]:
            total_variation = fine_tv if fine_grid else coarse_tv
            if quadratic_bound_holds(cdf=profile[:nodes], total_variation=total_variation, charge=charges[group]):
                deposit_cdf(cdf=profile[:nodes], clock=clock, spread=spread, front=cell.front, width=cell.width,
                            edges=edges, sinh_u=fine_u if fine_grid else coarse_u,
                            A=fine_a if fine_grid else coarse_a, B=fine_b if fine_grid else coarse_b, bins=bins)
                continue
            guards += 1

        # the exact profile at every edge, with its primitive
        sinh_step = fine_sinh if fine_grid else coarse_sinh
        linear_step = fine_linear if fine_grid else coarse_linear
        primitive[0] = 0.
        for k in range(nodes - 1):
            primitive[k + 1] = (primitive[k] + profile[k] * sinh_step[k]
                                + (profile[k + 1] - profile[k]) * linear_step[k])
        add_profile_to_bins(bins=bins, edges=edges, clock=clock, spread=spread, front=cell.front, width=cell.width,
                            maximum=maximum, cdf=profile[:nodes], integral=primitive[:nodes])
    return BandBins(bins, guards)
