r"""Order 1 of a straight Cherenkov segment: point pencils along it and around its cone.

Why
---
A pencil group (:mod:`lighthit._receiver_first_groups`) stands for many
emission points; its grouping has an error. For the primary track of a muon
and for checks of the grouping, order 1 of a straight segment is integrated
directly: along the segment and around its Cherenkov cone, with quadrature
nodes placed where the integrand changes fast. Every node is a point pencil
that :func:`lighthit._receiver_geometry_lookup.sum_linear_pencils` reads from
the path profiles of the glass.

Notation
--------
=====================  ==============================  ===================
symbol                 name in the code                unit
=====================  ==============================  ===================
:math:`\mathbf x_0`    ``start`` of the segment        m
:math:`\hat a`         ``axis`` (unit)                 1
:math:`L`              ``length``                      m
:math:`a`              coordinate along the segment    m
:math:`n_\gamma`       ``density``: photons per metre  1/m
:math:`\theta_c`       Cherenkov angle, ``cone`` =     rad
                       :math:`\cos\theta_c`
:math:`\varphi`        azimuth on the cone             rad
:math:`z_r,\ b`        OM centre along and across      m
                       the axis from
                       :math:`\mathbf x_0`
:math:`a_*`            cone root, :math:`z_r -         m
                       b\cot\theta_c`
:math:`\gamma`         angle of the OM direction to    rad
                       the axis at :math:`a`
:math:`\alpha`         :math:`\arcsin(R/r)`            rad
:math:`t_0,\ dt/da`    clock of the start and its      ns, ns/m
                       change along the segment
=====================  ==============================  ===================

Method
------
The charge of the segment is

.. math::
    Q = \int_0^L da\, n_\gamma \int_{-\pi}^{\pi}\frac{d\varphi}{2\pi}\,
    K\big(r(a),\ \theta(a, \varphi),\ t_0 + a\,dt/da\big),

with :math:`K` the order 1 of a unit pencil from the point :math:`a` in the
direction :math:`\hat s = \cos\theta_c\,\hat a + \sin\theta_c(\cos\varphi\,\hat e_1
+ \sin\varphi\,\hat e_2)`, :math:`\hat e_1` towards the OM.

1. **Panels along the segment** (:func:`segment_panel_edges`). The cone
   passes through the OM centre from :math:`a_*`; there the azimuth integral
   has a logarithmic peak. The panels shrink geometrically towards
   :math:`a_*` (ratio ``grade_ratio``), starting from a step that turns the
   OM direction by about ``CONE_GRADING_ANGLE`` rad
   (:math:`d\gamma/da = b/r^2`), down to ``grade_min`` of that step. Then
   every panel is cut so that the front time
   :math:`t_0 + a\,dt/da + r(a)/v` changes by at most ``front_width`` ns and
   its length is at most ``max_relative`` of the distance to the OM. The
   points :math:`a_* \pm R/\sin\theta_c`, where the forward edge of the cone
   starts and stops crossing the glass, are added.
2. **Azimuth** at every Gauss-Legendre node :math:`a`: near the cone the angle
   to the OM direction is
   :math:`\theta^2 \approx \theta_{min}^2 + k^2\varphi^2`,
   :math:`\theta_{min} = |\gamma - \theta_c|`, :math:`k^2 = \sin\gamma\sin\theta_c`.
   With :math:`\varphi = \sigma\sinh v`, :math:`\sigma = \sqrt{\theta_{min}^2 +
   \alpha^2}/k`, equal panels in :math:`v` follow the integrand; the
   azimuth where the cone crosses the edge of the glass,
   :math:`\cos\varphi_\times = (\cos\alpha - \cos\gamma\cos\theta_c)/k^2`, is a
   panel edge. Far from the cone (:math:`\theta_{min} >` ``FAR_FROM_CONE``
   without a crossing) a uniform midpoint rule with ``phi_uniform`` nodes
   is used.
3. **Point pencils**: every node :math:`(a, \varphi)` gives :math:`r`,
   :math:`\theta`, the clock :math:`t_0 + a\,dt/da - t_{origin}`, the weight
   :math:`n_\gamma w_a w_\varphi`, the direction :math:`\hat s` and the axis
   :math:`\hat x` (the part of the OM direction normal to :math:`\hat s`).

``tests/test_order1.py`` checks that the weights of a unit density add up
to the segment length and that every node lies on the cone;
``tests/test_receiver_geometry.py`` that the nodes reach both branches of
the tables at glass grazing. Settings: ``PromptConfig`` in
:mod:`lighthit.prompt`; the method in full: ``docs/order1.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

#: The first graded panel turns the OM direction by about this angle, rad:
#: the step is ``CONE_GRADING_ANGLE * r**2 / b`` (:math:`d\gamma/da = b/r^2`).
CONE_GRADING_ANGLE = 0.3

#: Smallest graded step, as a fraction of the distance from the cone root to
#: the segment when the root lies outside it.
ROOT_OUTSIDE_STEP = 0.25

#: Transverse distance (m) below which the OM is taken on the axis: no cone
#: root and no grading.
ON_AXIS_M = 1e-12

#: Relative spacing (of ``max(L, 1 m)``) below which two panel edges merge.
EDGE_MERGE = 1e-12

#: Angle of the nearest cone direction to the OM direction (rad) beyond which
#: the azimuth needs no grading.
FAR_FROM_CONE = 0.5

#: Azimuth scale :math:`k` below which the cone is taken as a point.
FLAT_CONE = 1e-9

#: Extra azimuth panels in the estimate of the storage.
SPARE_PANELS = 8

#: Sine of the angle to the OM direction below which a node points at the OM.
PARALLEL_SINE = 1e-300


class SegmentPencils(NamedTuple):
    """Point pencils of one segment (:func:`segment_pencils`).

    Attributes
    ----------
    radii : (N,) array
        Distance :math:`r` to the OM centre, m.
    angles : (N,) array
        Angle :math:`\\theta` of the direction to the OM direction, rad.
    clocks : (N,) array
        Emission clock from the OM origin, ns (0 without bins).
    weights : (N,) array
        Photons of the node.
    directions : (N, 3) array
        Direction :math:`\\hat s`.
    basis_x : (N, 3) array
        Axis :math:`\\hat x`, normal to :math:`\\hat s`, towards the OM.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    weights: np.ndarray
    directions: np.ndarray
    basis_x: np.ndarray


@njit(cache=True, nogil=True)
def segment_panel_edges(b: float, z_r: float, length: float, cone_cos: float, cone_sin: float, dtda: float,
                        inv_v_lo: float, inv_v_hi: float, w_front: float, grade_ratio: float,
                        grade_min: float, max_rel: float, out: np.ndarray) -> int:
    r"""Panel edges along a segment (step 1).

    The steps :math:`\delta, \delta q, \delta q^2, \dots` (:math:`q` =
    ``grade_ratio``) on both sides of :math:`a_c` = :math:`a_*` clipped to
    :math:`[0, L]`, with :math:`\delta = 0.3\,r_*^2/b` and
    :math:`r_*` the distance of :math:`a_c` to the OM, stop at
    :math:`\max(\delta\,` ``grade_min`` :math:`,\ |a_* - a_c|/4)`. Each panel
    :math:`[a_i, a_{i+1}]` is then cut into

    .. math::
        \max\Big(1,\ \Big\lceil\frac{\Delta a\,\max|dt_f/da|}{w_{front}}\Big\rceil,\
        \Big\lceil\frac{\Delta a}{\epsilon\, r_{min}}\Big\rceil\Big)

    equal pieces, :math:`dt_f/da = dt/da - \cos\gamma/v` for both speeds and
    :math:`r_{min}` taken at the ends and the middle of the panel.

    Parameters
    ----------
    b, z_r : float
        OM centre across and along the axis, m.
    length : float
        :math:`L`, m.
    cone_cos, cone_sin : float
        :math:`\cos\theta_c`, :math:`\sin\theta_c`.
    dtda : float
        Clock change along the segment, ns/m.
    inv_v_lo, inv_v_hi : float
        :math:`1/v` of the slowest and fastest speed, ns/m.
    w_front : float
        Largest front-time change of a panel, ns.
    grade_ratio, grade_min : float
        Grading ratio and the smallest step as a fraction of the first.
    max_rel : float
        :math:`\epsilon`, longest panel relative to the distance to the OM.
    out : (C,) array
        Storage, written in place.

    Returns
    -------
    int
        Number of edges in ``out``.

    Example
    -------
    An OM 3 m from a 2 m segment, its cone root inside the segment:

    >>> out = np.empty(64)
    >>> count = segment_panel_edges(b=3.0, z_r=3.0, length=2.0, cone_cos=0.74, cone_sin=0.67, dtda=0.0,
    ...     inv_v_lo=0.0, inv_v_hi=0.0, w_front=1.0, grade_ratio=0.5, grade_min=0.01, max_rel=10.0,
    ...     out=out)
    >>> float(out[0]), float(out[count - 1])
    (0.0, 2.0)
    """
    capacity = out.shape[0]
    root = z_r - b * cone_cos / cone_sin
    centre = min(max(root, 0.0), length)
    r_star = math.sqrt(b * b + (z_r - centre) ** 2)
    # on the extension of the axis there is no cone root and no peak in the
    # azimuth; the subdivision below is enough
    delta = CONE_GRADING_ANGLE * r_star * r_star / b if b > ON_AXIS_M else length
    delta_min = (max(delta * grade_min, ROOT_OUTSIDE_STEP * abs(root - centre))
                 if b > ON_AXIS_M else delta)

    # geometric grading towards the cone root
    raw = np.empty(capacity)
    n = 0
    raw[n] = 0.0
    n += 1
    raw[n] = length
    n += 1
    raw[n] = centre
    n += 1
    step = delta
    while step > delta_min and n < capacity - 2:
        raw[n] = centre - step
        n += 1
        raw[n] = centre + step
        n += 1
        step *= grade_ratio

    # clip, sort and merge equal edges
    for i in range(n):
        raw[i] = min(max(raw[i], 0.0), length)
    raw[:n] = np.sort(raw[:n])
    count = 0
    for i in range(n):
        if count == 0 or raw[i] > out[count - 1] + EDGE_MERGE * max(length, 1.0):
            if count >= capacity:
                break
            out[count] = raw[i]
            count += 1

    # cut for the front time and for the distance
    final = np.empty(capacity)
    m = 0
    for i in range(count - 1):
        lo = out[i]
        hi = out[i + 1]
        slope = 0.0
        r_min = 1e300
        for k in range(3):
            a = lo + 0.5 * k * (hi - lo)
            dz = z_r - a
            r = math.sqrt(b * b + dz * dz)
            cos_g = dz / r
            slope = max(slope, abs(dtda - cos_g * inv_v_lo), abs(dtda - cos_g * inv_v_hi))
            r_min = min(r_min, r)
        pieces = max(1, int(math.ceil((hi - lo) * slope / w_front)),
                     int(math.ceil((hi - lo) / (max_rel * r_min))))
        for k in range(pieces):
            if m >= capacity - 1:
                break
            final[m] = lo + (hi - lo) * k / pieces
            m += 1
    final[m] = out[count - 1]
    m += 1
    out[:m] = final[:m]
    return m


@njit(cache=True, nogil=True)
def segment_pencils(receiver: np.ndarray, start: np.ndarray, axis: np.ndarray, length: float, density: float,
                    cone: float, t0: float, dtda: float, origin: float, R: float, speed: float,
                    front_width: float, grade_ratio: float, grade_min: float, max_relative: float,
                    phi_panel: float, phi_uniform: int, max_breaks: int, ax: np.ndarray, aw: np.ndarray,
                    gx: np.ndarray, gw: np.ndarray, compute_bins: bool = True) -> SegmentPencils:
    r"""Point pencils of one segment for one OM (steps 1-3).

    Parameters
    ----------
    receiver : (3,) array
        OM centre, m.
    start, axis : (3,) arrays
        Segment start (m) and unit direction.
    length : float
        :math:`L`, m.
    density : float
        :math:`n_\gamma`, photons per metre in the band.
    cone : float
        :math:`\cos\theta_c`; the segment must radiate (:math:`\sin\theta_c > 0`).
    t0, dtda : float
        Clock at the start (ns) and its change along the segment (ns/m).
    origin : float
        Clock origin of the OM, ns.
    R : float
        Glass radius, m.
    speed : float
        Group speed of the band, m/ns.
    front_width, grade_ratio, grade_min, max_relative : float
        Panel settings (:func:`segment_panel_edges`).
    phi_panel : float
        Largest azimuth panel in :math:`v`.
    phi_uniform : int
        Nodes of the uniform azimuth rule.
    max_breaks : int
        Storage for panel edges.
    ax, aw : arrays
        Gauss-Legendre nodes and weights on [-1, 1] along the segment.
    gx, gw : arrays
        Gauss-Legendre nodes and weights on [-1, 1] in :math:`v`.
    compute_bins : bool
        Without bins the panels are not cut for the front time and the
        clocks are 0.

    Returns
    -------
    SegmentPencils

    Example
    -------
    The weights of a unit density add to the length:

    >>> ax, aw = np.polynomial.legendre.leggauss(3)
    >>> gx, gw = np.polynomial.legendre.leggauss(4)
    >>> pencils = segment_pencils(receiver=np.array([3.2, 0.0, 0.0]), start=np.array([0.0, 0.0, -4.0]),
    ...     axis=np.array([0.0, 0.0, 1.0]), length=1.0, density=1.0, cone=1 / 1.35, t0=0.0, dtda=3.4,
    ...     origin=0.0, R=0.216, speed=0.22, front_width=2.5, grade_ratio=0.3, grade_min=0.0001,
    ...     max_relative=0.5, phi_panel=1.0, phi_uniform=16, max_breaks=20000, ax=ax, aw=aw, gx=gx,
    ...     gw=gw)
    >>> float(round(pencils.weights.sum(), 6))
    1.0
    """
    # frame of the axis: e1 towards the OM, e2 = a x e1
    displacement = receiver - start
    z_r = np.dot(displacement, axis)
    perp = displacement - z_r * axis
    impact = np.sqrt(np.dot(perp, perp))
    cos_c = cone
    sin_c = np.sqrt(max(0., 1 - cos_c * cos_c))
    if sin_c == 0:
        raise ValueError('segment must be above Cherenkov threshold')
    # on the axis any normal will do: a x (1, 0, 0), or a x (0, 1, 0) when
    # a is within about 6 degrees of x (|a x (1, 0, 0)|^2 < 0.01)
    first = perp / impact if impact > 0 else np.array([0., axis[2], -axis[1]])
    if np.dot(first, first) < .01:
        first = np.array([-axis[2], 0., axis[0]])
    first /= np.sqrt(np.dot(first, first))
    second = np.cross(axis, first)

    # 1. panels along the segment, and the points where the cone edge meets the glass
    breaks = np.empty(max_breaks)
    inverse_speed = 1 / speed if compute_bins else 0.
    count = segment_panel_edges(impact, z_r, length, cos_c, sin_c, dtda if compute_bins else 0., inverse_speed,
                                inverse_speed, front_width, grade_ratio, grade_min, max_relative, breaks)
    if count >= max_breaks:
        raise ValueError('increase numerical max_a_breaks')
    root = z_r - impact * cos_c / sin_c
    cuts = np.unique(np.concatenate((breaks[:count], np.array([max(0., min(length, root - R / sin_c)),
                                                                max(0., min(length, root + R / sin_c))]))))
    r_max = max(np.linalg.norm(displacement), np.linalg.norm(displacement - length * axis))
    if r_max <= R:
        raise ValueError('source lies inside glass')
    max_phi = max(phi_uniform,
                  (int(math.ceil(2 * math.asinh(math.pi * r_max / R) / phi_panel)) + SPARE_PANELS) * len(gx))
    capacity = (len(cuts) - 1) * len(ax) * max_phi
    radii = np.empty(capacity)
    angles = np.empty(capacity)
    clocks = np.empty(capacity)
    weights = np.empty(capacity)
    directions = np.empty((capacity, 3))
    basis_x = np.empty((capacity, 3))
    used = 0
    for panel in range(len(cuts) - 1):
        lo, hi = cuts[panel], cuts[panel + 1]
        for ia in range(len(ax)):
            a = (lo + hi) / 2 + (hi - lo) / 2 * ax[ia]
            weight_a = (hi - lo) / 2 * aw[ia]
            delta = displacement - a * axis
            r = np.linalg.norm(delta)
            if r <= R:
                raise ValueError('emission quadrature enters receiver glass')

            # 2. azimuth rule: the scale sigma, the crossing of the glass edge
            ray_to_om = delta / r
            gamma = math.atan2(impact, z_r - a)
            theta_min = abs(gamma - math.acos(cos_c))
            cap = math.asin(R / r)
            kphi = math.sqrt(max(0., math.sin(gamma) * sin_c))
            crossing = -1.
            if kphi > 0:
                cosine = (math.cos(cap) - math.cos(gamma) * cos_c) / (kphi * kphi)
                if -1 < cosine < 1:
                    crossing = math.acos(cosine)
            uniform = kphi < FLAT_CONE or (theta_min > FAR_FROM_CONE and crossing < 0)
            if uniform:
                intervals = np.array([-math.pi, math.pi])
                scale = 1.
            else:
                scale = math.sqrt(theta_min * theta_min + cap * cap) / kphi
                high = math.asinh(math.pi / scale)
                edge = math.asinh(crossing / scale) if crossing > 0 else 0.
                intervals = np.unique(np.array([-high, -edge, 0., edge, high]))

            # 3. the point pencils of the nodes
            for interval in range(len(intervals) - 1):
                l, h = intervals[interval], intervals[interval + 1]
                pieces = phi_uniform if uniform else max(1, int(math.ceil((h - l) / phi_panel)))
                nodes = 1 if uniform else len(gx)
                for piece in range(pieces):
                    left = l + (h - l) * piece / pieces
                    right = l + (h - l) * (piece + 1) / pieces
                    for node in range(nodes):
                        v = (left + right) / 2 if uniform else (left + right) / 2 + (right - left) / 2 * gx[node]
                        phi = v if uniform else scale * math.sinh(v)
                        weight_phi = (1. / phi_uniform if uniform else
                              scale * math.cosh(v) * (right - left) / 2 * gw[node] / (2 * math.pi))
                        direction = cos_c * axis + sin_c * (math.cos(phi) * first + math.sin(phi) * second)
                        cosine = min(1., max(-1., np.dot(direction, ray_to_om)))
                        x = ray_to_om - cosine * direction
                        sine = np.linalg.norm(x)
                        if sine > PARALLEL_SINE:
                            x /= sine
                        else:
                            # along the OM direction: any normal, from the axis least parallel
                            e = np.array([1., 0., 0.]) if abs(direction[0]) < .9 else np.array([0., 1., 0.])
                            x = e - np.dot(e, direction) * direction
                            x /= np.linalg.norm(x)
                        if used >= capacity:
                            raise ValueError('segment angular storage estimate exhausted')
                        radii[used] = r
                        angles[used] = math.atan2(sine, cosine)
                        clocks[used] = t0 + a * dtda - origin if compute_bins else 0.
                        weights[used] = density * weight_a * weight_phi
                        directions[used] = direction
                        basis_x[used] = x
                        used += 1
    return SegmentPencils(radii[:used], angles[:used], clocks[:used], weights[:used],
                          directions[:used], basis_x[:used])
