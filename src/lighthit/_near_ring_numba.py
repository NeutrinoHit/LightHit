r"""Numba kernel of the direct light of a step close to an OM: the first entry, ray by ray.

Why
---
The ring of :mod:`lighthit._direct_ring_numba` takes the sphere of an OM as a
small flat cap: one ray stands for the acceptance, one distance for the
attenuation. Close to the sphere the cap covers up to half of the sky, the
rays enter it at depths from :math:`r - R` to :math:`\sqrt{r^2 - R^2}` and
meet the acceptance at different angles. Here every ray of the cone is
followed to its own entry point. ``scripts/direct_ring_near_field.py``
measures where the ring needs this (``RingConfig.near_radii``).

Notation
--------
===============================  ================================  ==================================================
symbol                           code                              meaning and unit
===============================  ================================  ==================================================
:math:`\hat d`                   ``direction``                     direction of the step
:math:`r,\ \alpha,\ \rho,\ R`    ``pair``, ``radius_m``            as in :mod:`lighthit.direct_ring`
:math:`\hat e_1,\ \hat e_2`      ``e1``, ``e2``                    unit vectors across :math:`\hat d`, :math:`\hat e_1` towards the OM
:math:`\psi,\ \varphi`           ``psi_rad``, ``phi_rad``          polar angle and azimuth of a ray about :math:`\hat d`, rad
:math:`\varphi_0(\psi)`          ``arc_half_angle``                half of the arc of the cone :math:`\psi` inside the sphere, rad
:math:`\gamma`                   ``cos_gamma``                     angle between a ray and the line to the centre
:math:`s(\psi, \varphi)`         ``path_m``                        path of a ray to its entry point, m
:math:`a`                        ``response``                      acceptance of the ray, :math:`a(-\hat u\cdot\hat o)`
:math:`\varepsilon`              ``efficiency_g / entry_factor``   spectral efficiency without the entry factor of the ring
===============================  ================================  ==================================================

Method
------
A ray :math:`\hat u = \cos\psi\,\hat d + \sin\psi\,(\cos\varphi\,\hat e_1 +
\sin\varphi\,\hat e_2)` has :math:`\cos\gamma = \cos\psi\cos\alpha +
\sin\psi\sin\alpha\cos\varphi`.

1. **Arc** (:func:`arc_half_angle`). The ray enters the sphere when
   :math:`\cos\gamma \ge \cos\rho`, that is for :math:`|\varphi| \le \varphi_0`,

   .. math::
       \cos\varphi_0 = \frac{\cos\rho - \cos\psi\cos\alpha}{\sin\psi\sin\alpha},

   :math:`\varphi_0 = \pi` when the whole cone enters, 0 when it misses.
2. **Entry** (:func:`ray_of_arc`). The ray meets the sphere after

   .. math::
       s = r\cos\gamma - \sqrt{R^2 - r^2\sin^2\gamma} .

   The arc is integrated in :math:`x`, :math:`\varphi = \varphi_0\sin(\pi x/2)`,
   Gauss-Legendre on :math:`[-1, 1]`: the square root of :math:`s` at the ends
   of the arc, where the ray is tangent to the sphere, becomes linear.
3. **Sharp cone** (:func:`near_sharp`). All light of one wavelength has
   :math:`\psi = \theta(\lambda)`:

   .. math::
       Q = \frac{A}{\pi R^2}\int d\lambda\; \frac{w_0 + w_2/n^2}{\lambda^2}\,\varepsilon
           \int_{-\varphi_0}^{\varphi_0}\frac{d\varphi}{2\pi}\; a\, e^{-\mu_t s} .

   The wavelengths are those of the ring: the interval of
   :func:`~lighthit._ring_light_numba.crossing_interval` cut at the knots.
4. **Narrow spread** (:math:`\sigma \le` ``band_sigma_rad``). Across the cone
   the light is a Gaussian of width :math:`\sigma`; three sharp cones at
   :math:`\theta` and :math:`\theta \pm \sqrt3\,\sigma` with the weights 2/3,
   1/6 and 1/6 (Gauss-Hermite) carry it.
5. **Wide spread** (:func:`near_spread`). With the density :math:`p(\psi)` of
   the photon directions (:func:`~lighthit._spread_cone_numba.spread_cone_density`),

   .. math::
       Q = \frac{A}{\pi R^2}\sum_k \int d\psi\; 2\pi\sin\psi\, p_k(\psi)
           \int\frac{d\varphi}{2\pi}\; a\,\big(w_0 L_{0k}(s + \tfrac23R) + w_2 L_{2k}(s + \tfrac23R)\big),

   over the sub-bands :math:`k` of the ring. The tables :math:`L_k` hold the
   factor :math:`g(\mu_t R) = 1 + \tfrac23\mu_t R + \tfrac14(\mu_t R)^2 + \dots`,
   taken off by the shift :math:`\tfrac23R`,
   :math:`e^{-2\mu_t R/3}\,g = 1 + (\mu_t R)^2/36 + \dots` (3e-6 at
   :math:`\mu_t R` = 0.01). A step that radiates in a part of the band only
   (:math:`\beta n_{min} \le 1`) is summed over wavelengths in place of the
   sub-bands.
6. **Time**. Each ray arrives at :math:`t_e + s/v_g`.

The C++ light sink of lighthit-g4 holds the same formulas (``near_pair`` in
``cpp/light_sink.cpp``). ``tests/test_near_ring.py`` compares the sharp cone
with a numpy version of step 3 on 400 x 64 nodes and the spread one with sharp
steps of sampled directions.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from ._jit import njit

from .constants import C_VACUUM_M_PER_NS
from ._ring_light_numba import (Clock, Pair, Piece, Sums, acceptance_at, crossing_interval, distance_table,
                                end_piece_node, grid_position, inner_piece_node, interpolate)
from ._spread_cone_numba import spread_cone_density


class ArcFrame(NamedTuple):
    r"""The geometry of one pair in the axes :math:`\hat d, \hat e_1, \hat e_2`."""
    r_m: float               #: distance :math:`r` to the centre, m
    radius_m: float          #: radius :math:`R` of the sphere, m
    cos_alpha: float         #: :math:`\cos\alpha`
    sin_alpha: float         #: :math:`\sin\alpha`
    cos_rho: float           #: :math:`\cos\rho = \sqrt{1 - R^2/r^2}`
    facing_d: float          #: :math:`-\hat o\cdot\hat d`, :math:`\hat o` the orientation of the OM
    facing_1: float          #: :math:`-\hat o\cdot\hat e_1`
    facing_2: float          #: :math:`-\hat o\cdot\hat e_2`


class Ray(NamedTuple):
    """One ray of an arc (:func:`ray_of_arc`)."""
    path_m: float            #: path :math:`s` to the entry point, m
    response: float          #: acceptance times the share :math:`d\\varphi/2\\pi` of the cone


@njit(cache=True, nogil=True)
def arc_frame(centre_m: np.ndarray, point_m: np.ndarray, direction: np.ndarray, orientation: np.ndarray,
              r_m: float, radius_m: float) -> ArcFrame:
    r"""The axes of a pair, :math:`\hat e_1` across the step towards the OM.

    An OM on the line of the step has no such direction; any vector across
    :math:`\hat d` serves then, as the whole cone enters or misses the sphere.

    Example
    -------
    >>> frame = arc_frame(np.array([3.0, 0.0, 4.0]), np.zeros(3), np.array([0.0, 0.0, 1.0]),
    ...                   np.array([-1.0, 0.0, 0.0]), 5.0, 3.0)
    >>> frame.cos_alpha, round(frame.sin_alpha, 12), frame.cos_rho, frame.facing_1
    (0.8, 0.6, 0.8, 1.0)
    """
    d = direction
    wx = (centre_m[0] - point_m[0]) / r_m
    wy = (centre_m[1] - point_m[1]) / r_m
    wz = (centre_m[2] - point_m[2]) / r_m
    cos_alpha = min(max(wx * d[0] + wy * d[1] + wz * d[2], -1.0), 1.0)
    ax, ay, az = wx - cos_alpha * d[0], wy - cos_alpha * d[1], wz - cos_alpha * d[2]
    sin_alpha = np.sqrt(ax * ax + ay * ay + az * az)
    norm = sin_alpha
    if norm == 0.0:
        # the axis of the smallest component of d, made orthogonal to d
        k = 0
        for i in range(1, 3):
            if abs(d[i]) < abs(d[k]):
                k = i
        ax, ay, az = -d[k] * d[0], -d[k] * d[1], -d[k] * d[2]
        if k == 0:
            ax += 1.0
        elif k == 1:
            ay += 1.0
        else:
            az += 1.0
        norm = np.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / norm, ay / norm, az / norm
    bx, by, bz = d[1] * az - d[2] * ay, d[2] * ax - d[0] * az, d[0] * ay - d[1] * ax
    o = orientation
    return ArcFrame(r_m=r_m, radius_m=radius_m, cos_alpha=cos_alpha, sin_alpha=sin_alpha,
                    cos_rho=np.sqrt(max(1.0 - (radius_m / r_m) ** 2, 0.0)),
                    facing_d=-(o[0] * d[0] + o[1] * d[1] + o[2] * d[2]),
                    facing_1=-(o[0] * ax + o[1] * ay + o[2] * az),
                    facing_2=-(o[0] * bx + o[1] * by + o[2] * bz))


@njit(cache=True, nogil=True)
def arc_half_angle(cos_psi: float, sin_psi: float, frame: ArcFrame) -> float:
    r"""Half of the arc of the cone :math:`\psi` that enters the sphere, rad (step 1).

    Example
    -------
    A cap of 0.1 rad about the angle 0.7: the cone 0.7 crosses it in an arc
    of nearly :math:`2\rho/\sin\psi`, the cone 0.9 misses it.

    >>> frame = ArcFrame(1.0, np.sin(0.1), np.cos(0.7), np.sin(0.7), np.cos(0.1), 1.0, 0.0, 0.0)
    >>> [round(arc_half_angle(np.cos(psi), np.sin(psi), frame), 4) for psi in (0.7, 0.9)]
    [0.1553, 0.0]
    """
    across = sin_psi * frame.sin_alpha
    rest = frame.cos_rho - cos_psi * frame.cos_alpha
    if rest <= -across:
        return np.pi
    if rest >= across:
        return 0.0
    return np.arccos(rest / across)


@njit(cache=True, nogil=True, inline="always")
def ray_of_arc(cos_psi: float, sin_psi: float, half_angle: float, x: float, weight: float, frame: ArcFrame,
               acceptance: np.ndarray) -> Ray:
    r"""The ray :math:`\varphi = \varphi_0\sin(\pi x/2)` of an arc: its path and its response (step 2).

    Example
    -------
    The ray through the centre, from 1 m to a sphere of 0.2 m, and an
    acceptance of 1; one node of weight 2 at the middle carries
    :math:`\varphi_0\,\pi/2` of :math:`2\pi`:

    >>> frame = ArcFrame(1.0, 0.2, np.cos(0.7), np.sin(0.7), np.sqrt(0.96), 1.0, 0.0, 0.0)
    >>> ray = ray_of_arc(np.cos(0.7), np.sin(0.7), 0.4, 0.0, 2.0, frame, np.ones(3))
    >>> round(ray.path_m, 12), round(ray.response, 12)
    (0.8, 0.2)
    """
    phi_rad = half_angle * np.sin(0.5 * np.pi * x)
    share = half_angle * 0.5 * np.pi * np.cos(0.5 * np.pi * x) * weight / (2.0 * np.pi)
    cos_phi, sin_phi = np.cos(phi_rad), np.sin(phi_rad)
    cos_gamma = cos_psi * frame.cos_alpha + sin_psi * frame.sin_alpha * cos_phi
    along_m = frame.r_m * cos_gamma
    under_root = frame.radius_m ** 2 - (frame.r_m ** 2 - along_m * along_m)
    path_m = along_m - np.sqrt(max(under_root, 0.0))
    facing = cos_psi * frame.facing_d + sin_psi * (cos_phi * frame.facing_1 + sin_phi * frame.facing_2)
    return Ray(path_m=path_m, response=share * acceptance_at(acceptance, min(max(facing, -1.0), 1.0)))


@njit(cache=True, nogil=True, inline="always")
def add_ray(bins: np.ndarray, j: int, light: float, arrival_ns: float, clock: Clock) -> None:
    """Add the light of one ray to its time bin (step 6).

    Example
    -------
    >>> bins = np.zeros((1, 2))
    >>> add_ray(bins, 0, 2.0, 11.5, Clock(origin_ns=np.array([10.0]), first_edge_ns=0.0, bin_width_ns=1.0, bins=2))
    >>> bins.tolist()
    [[0.0, 2.0]]
    """
    b = int(np.floor((arrival_ns - clock.origin_ns[j] - clock.first_edge_ns) / clock.bin_width_ns))
    if 0 <= b < clock.bins:
        bins[j, b] += light


@njit(cache=True, nogil=True, inline="always")
def entry_gain(x: float) -> float:
    r"""The entry factor :math:`g(x) = 2\,((x - 1)e^x + 1)/x^2` of the ring tables, one value.

    :func:`lighthit.direct_ring.entry_factor` is the array version with the derivation.

    Example
    -------
    >>> entry_gain(1.0)
    2.0
    """
    return 2.0 / (x * x) * ((x - 1.0) * np.exp(x) + 1.0)


@njit(cache=True, nogil=True)
def near_sharp(pair: Pair, piece: Piece, frame: ArcFrame, shift_rad: float, share: float, tables, clock: Clock,
               numerics, sums: Sums) -> None:
    r"""Light of a sharp cone, displaced by ``shift_rad`` and weighted by ``share`` (steps 3 and 4).

    The cone :math:`\theta(\lambda) + \delta` crosses the cap about
    :math:`\alpha` where :math:`\theta(\lambda)` crosses the one about
    :math:`\alpha - \delta`.

    Parameters
    ----------
    pair, piece : Pair, Piece
        The OM and the point emitter.
    frame : ArcFrame
        Axes of the pair (:func:`arc_frame`).
    shift_rad, share : float
        Displacement :math:`\delta` of the cone, rad, and its weight.
    tables, clock, numerics, sums
        As for :func:`lighthit._direct_ring_numba.sharp_pair`.
    """
    interval = crossing_interval(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm, step_nm=tables.step_nm,
                                 alpha_rad=pair.alpha_rad - shift_rad, rho_rad=pair.rho_rad, beta=piece.beta)
    if interval.lambda_b_nm <= interval.lambda_a_nm:
        return
    radius_m = tables.radius_m
    prefactor = share * tables.area_m2[pair.om] / (np.pi * radius_m * radius_m)
    last = len(tables.n_phase) - 2
    knots_nm = tables.knots_nm
    next_knot = 0
    while next_knot < len(knots_nm) and knots_nm[next_knot] <= interval.lambda_a_nm:
        next_knot += 1
    low_nm = interval.lambda_a_nm
    total_pe = 0.0
    while low_nm < interval.lambda_b_nm:
        high_nm = interval.lambda_b_nm
        if next_knot < len(knots_nm) and knots_nm[next_knot] < interval.lambda_b_nm:
            high_nm = knots_nm[next_knot]
            next_knot += 1
        end_piece = low_nm == interval.lambda_a_nm or high_nm == interval.lambda_b_nm
        for k in range(len(numerics.end_nodes) if end_piece else len(numerics.inner_nodes)):
            if end_piece:
                node = end_piece_node(low_nm=low_nm, span_nm=high_nm - low_nm, x=numerics.end_nodes[k],
                                      weight=numerics.end_weights[k])
            else:
                node = inner_piece_node(low_nm=low_nm, span_nm=high_nm - low_nm, x=numerics.inner_nodes[k],
                                        weight=numerics.inner_weights[k])
            at = grid_position(node.lambda_nm, tables.lambda0_nm, tables.step_nm, last)
            n = interpolate(tables.n_phase, at.cell, at.fraction)
            cos_theta = 1.0 / (piece.beta * n)
            if cos_theta >= 1.0:
                continue
            psi_rad = np.arccos(cos_theta) + shift_rad
            cos_psi, sin_psi = np.cos(psi_rad), np.sin(psi_rad)
            half_angle = arc_half_angle(cos_psi, sin_psi, frame)
            if half_angle <= 0.0:
                continue
            mu = interpolate(tables.mu_per_m, at.cell, at.fraction)
            efficiency = interpolate(tables.efficiency_g, at.cell, at.fraction) / entry_gain(mu * radius_m)
            speed = C_VACUUM_M_PER_NS / interpolate(tables.n_group, at.cell, at.fraction)
            light = (prefactor * node.weight * (piece.w0 + piece.w2 / (n * n)) / (node.lambda_nm * node.lambda_nm)
                     * efficiency)
            for m in range(len(numerics.near_nodes)):
                ray = ray_of_arc(cos_psi, sin_psi, half_angle, numerics.near_nodes[m], numerics.near_weights[m],
                                 frame, tables.acceptance)
                charge_pe = light * ray.response * np.exp(-mu * ray.path_m)
                total_pe += charge_pe
                add_ray(sums.bins, pair.om, charge_pe, piece.t_emit_ns + ray.path_m / speed, clock)
        low_nm = high_nm
    sums.charge[pair.om] += total_pe


@njit(cache=True, nogil=True)
def near_spread(pair: Pair, piece: Piece, frame: ArcFrame, tables, clock: Clock, numerics, sums: Sums) -> None:
    r"""Light of a widely spread cone (step 5).

    The polar angle runs over the part of the cap within ``spread_sigmas``
    :math:`\sigma` of the cones of the band, in :math:`x` with
    :math:`\psi = \psi_m + \Delta\sin(\pi x/2)`, which takes the square-root
    ends of the arc.

    Parameters
    ----------
    pair, piece : Pair, Piece
        The OM and the point emitter with its spread.
    frame : ArcFrame
        Axes of the pair (:func:`arc_frame`).
    tables, clock, numerics, sums
        As for :func:`lighthit._spread_cone_numba.spread_pair`.
    """
    n_max, n_min = tables.n_phase_max, tables.n_phase_min
    reach_rad = numerics.spread_sigmas * piece.sigma_rad
    theta_high = np.arccos(1.0 / (piece.beta * n_max))
    theta_low = np.arccos(min(1.0 / (piece.beta * n_min), 1.0))
    low = max(pair.alpha_rad - pair.rho_rad, theta_low - reach_rad, 0.0)
    high = min(pair.alpha_rad + pair.rho_rad, theta_high + reach_rad, np.pi)
    if high <= low:
        return
    radius_m = tables.radius_m
    prefactor = tables.area_m2[pair.om] / (np.pi * radius_m * radius_m)
    whole_band = piece.beta * n_min > 1.0
    shift_m = 2.0 / 3.0 * radius_m
    last = len(tables.n_phase) - 2
    total_pe = 0.0
    rays = len(numerics.near_nodes)
    path_m, response = np.empty(rays), np.empty(rays)
    for i in range(len(numerics.near_polar_nodes)):
        x = numerics.near_polar_nodes[i]
        psi_rad = 0.5 * (low + high) + 0.5 * (high - low) * np.sin(0.5 * np.pi * x)
        d_psi = 0.5 * (high - low) * 0.5 * np.pi * np.cos(0.5 * np.pi * x) * numerics.near_polar_weights[i]
        cos_psi, sin_psi = np.cos(psi_rad), np.sin(psi_rad)
        half_angle = arc_half_angle(cos_psi, sin_psi, frame)
        if half_angle <= 0.0:
            continue
        for m in range(rays):
            ray = ray_of_arc(cos_psi, sin_psi, half_angle, numerics.near_nodes[m], numerics.near_weights[m], frame,
                             tables.acceptance)
            path_m[m], response[m] = ray.path_m, ray.response
        ring = prefactor * 2.0 * np.pi * sin_psi * d_psi
        if whole_band:
            for k in range(len(tables.sub_band_n_phase)):
                theta = np.arccos(1.0 / (piece.beta * tables.sub_band_n_phase[k]))
                density = ring * spread_cone_density(kappa=piece.kappa, alpha=psi_rad, theta=theta)
                for m in range(rays):
                    at_m = path_m[m] + shift_m
                    light = (piece.w0 * distance_table(tables.sub_band_light0, tables.sub_band_dr_m, at_m, k)
                             + piece.w2 * distance_table(tables.sub_band_light2, tables.sub_band_dr_m, at_m, k))
                    charge_pe = density * response[m] * light
                    total_pe += charge_pe
                    add_ray(sums.bins, pair.om, charge_pe,
                            piece.t_emit_ns + path_m[m] / tables.sub_band_group_speed[k], clock)
            continue
        # the part of the band where the step radiates, between the knots
        end_nm = crossing_interval(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm, step_nm=tables.step_nm,
                                   alpha_rad=0.0, rho_rad=0.5 * np.pi, beta=piece.beta).lambda_b_nm
        low_nm, next_knot = tables.lambda0_nm, 0
        while low_nm < end_nm:
            high_nm = end_nm
            if next_knot < len(tables.knots_nm) and tables.knots_nm[next_knot] < end_nm:
                high_nm = tables.knots_nm[next_knot]
                next_knot += 1
            for k in range(len(numerics.spread_nodes)):
                node = inner_piece_node(low_nm=low_nm, span_nm=high_nm - low_nm, x=numerics.spread_nodes[k],
                                        weight=numerics.spread_weights[k])
                at = grid_position(node.lambda_nm, tables.lambda0_nm, tables.step_nm, last)
                n = interpolate(tables.n_phase, at.cell, at.fraction)
                cos_theta = 1.0 / (piece.beta * n)
                if cos_theta >= 1.0:
                    continue
                mu = interpolate(tables.mu_per_m, at.cell, at.fraction)
                efficiency = interpolate(tables.efficiency_g, at.cell, at.fraction) / entry_gain(mu * radius_m)
                speed = C_VACUUM_M_PER_NS / interpolate(tables.n_group, at.cell, at.fraction)
                density = (ring * spread_cone_density(kappa=piece.kappa, alpha=psi_rad, theta=np.arccos(cos_theta))
                           * node.weight * (piece.w0 + piece.w2 / (n * n)) / (node.lambda_nm * node.lambda_nm)
                           * efficiency)
                for m in range(rays):
                    charge_pe = density * response[m] * np.exp(-mu * path_m[m])
                    total_pe += charge_pe
                    add_ray(sums.bins, pair.om, charge_pe, piece.t_emit_ns + path_m[m] / speed, clock)
            low_nm = high_nm
    sums.charge[pair.om] += total_pe


@njit(cache=True, nogil=True)
def near_pair(pair: Pair, piece: Piece, point_m: np.ndarray, direction: np.ndarray, tables, clock: Clock, numerics,
              sums: Sums) -> int:
    r"""Direct light of one piece at one OM closer than ``near_radii`` sphere radii (steps 1-6).

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho`.
    piece : Piece
        The point emitter; sharp when ``sigma_rad`` is 0.
    point_m, direction : (3,) arrays
        Emission point, m, and direction of the step.
    tables, clock, numerics : Tables, Clock, Numerics
        As for :func:`lighthit._direct_ring_numba.sharp_pair`.
    sums : Sums
        Charge and bins, changed in place.

    Returns
    -------
    int
        1, the number of pairs evaluated.

    Example
    -------
    An OM that accepts all directions alike, its centre 0.5 m away on the cone
    of the step:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> from lighthit._ring_light_numba import central_ray
    >>> centre, along = 0.5 * np.array([np.sin(0.73), 0.0, np.cos(0.73)]), np.array([0.0, 0.0, 1.0])
    >>> tables = ring_tables(example_kernel([centre]), RingConfig())
    >>> ray = central_ray(centre, np.zeros(3), along, tables.orientation[0], tables.radius_m)
    >>> pair = Pair(om=0, r_m=ray.r_m, alpha_rad=ray.alpha_rad, rho_rad=ray.rho_rad, prefactor=0.0)
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.0, kappa=0.0, peak_density=0.0,
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> near_pair(pair, piece, np.zeros(3), along, tables, clock, ring_numerics(RingConfig()), sums)
    1
    >>> bool(np.isclose(sums.charge[0], sums.bins.sum(), rtol=1e-12))
    True
    """
    frame = arc_frame(centre_m=tables.position_m[pair.om], point_m=point_m, direction=direction,
                      orientation=tables.orientation[pair.om], r_m=pair.r_m, radius_m=tables.radius_m)
    if piece.sigma_rad > numerics.band_sigma_rad:
        near_spread(pair, piece, frame, tables, clock, numerics, sums)
    elif piece.sigma_rad > 0.0:
        displaced = np.sqrt(3.0) * piece.sigma_rad
        near_sharp(pair, piece, frame, 0.0, 2.0 / 3.0, tables, clock, numerics, sums)
        near_sharp(pair, piece, frame, displaced, 1.0 / 6.0, tables, clock, numerics, sums)
        near_sharp(pair, piece, frame, -displaced, 1.0 / 6.0, tables, clock, numerics, sums)
    else:
        near_sharp(pair, piece, frame, 0.0, 1.0, tables, clock, numerics, sums)
    return 1
