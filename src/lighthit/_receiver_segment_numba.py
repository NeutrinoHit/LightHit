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
The table gives the symbol, the name in :class:`Segment`, in
:class:`SegmentQuadrature` or of the local variable, and the unit.

===========================  =======================================  ===================
symbol                       name in the code                         unit
===========================  =======================================  ===================
:math:`\mathbf x_0`          ``start`` of the segment                 m
:math:`\hat a`               ``axis`` (unit)                          1
:math:`L`                    ``length``                               m
:math:`a`                    coordinate along the segment             m
:math:`n_\gamma`             ``density``: photons per metre           1/m
:math:`\theta_c`             Cherenkov angle; the argument            rad
                             ``cone`` is :math:`\cos\theta_c`
                             (``cos_c``, ``sin_c``)
:math:`\varphi`              azimuth on the cone, ``phi``             rad
:math:`z_r,\ b`              OM centre along and across               m
                             the axis from :math:`\mathbf x_0`
                             (``along``, ``across`` of
                             :class:`AxisFrame`)
:math:`\hat e_1,\ \hat e_2`  unit vectors of the axis frame: 1
                             :math:`\hat e_1` towards the OM,
                             :math:`\hat e_2 = \hat a\times\hat e_1`
:math:`a_*`                  cone root, :math:`z_r -                  m
                             b\cot\theta_c` (``root``)
:math:`a_c`                  :math:`a_*` clipped to                   m
                             :math:`[0, L]` (``centre``)
:math:`r`                    distance from the point                  m
                             :math:`a` to the OM centre
:math:`R`                    ``R``: glass radius                      m
:math:`\gamma`               angle of the OM direction to             rad
                             the axis at :math:`a`
:math:`\alpha`               :math:`\arcsin(R/r)`, angular            rad
                             radius of the glass
:math:`\theta`               angle between the pencil                 rad
                             direction and the direction
                             to the OM
:math:`\theta_{min}`         :math:`|\gamma - \theta_c|`              rad
:math:`k`                    :math:`\sqrt{\sin\gamma\,                1
                             \sin\theta_c}`
:math:`\sigma`               azimuth scale, :math:`\sqrt              1
                             {\theta_{min}^2 + \alpha^2}/k`
:math:`v`                    :math:`\varphi = \sigma\sinh v` 1
:math:`\varphi_\times`       azimuth where the cone crosses           rad
                             the edge of the glass
                             (``phi_cross``)
:math:`v_{light}`            ``speed``: group speed                   m/ns
:math:`t_0,\ dt/da`          ``t0``, ``dtda``: clock of the           ns, ns/m
                             start and its change along
                             the segment
:math:`t_{origin}`           ``origin``: clock origin of              ns
                             the OM
===========================  =======================================  ===================

Method
------
The charge of the segment is

.. math::
    Q = \int_0^L da\, n_\gamma \int_{-\pi}^{\pi}\frac{d\varphi}{2\pi}\,
    K\big(r(a),\ \theta(a, \varphi),\ t_0 + a\,dt/da\big),

with :math:`K` the order 1 of a unit pencil from the point :math:`a` in the
direction :math:`\hat s = \cos\theta_c\,\hat a + \sin\theta_c(\cos\varphi\,\hat e_1
+ \sin\varphi\,\hat e_2)`, :math:`\hat e_1` towards the OM.

0. **Frame of the axis** (:func:`axis_frame`): :math:`z_r`, :math:`b`,
   :math:`\hat e_1`, :math:`\hat e_2`.
1. **Panels along the segment** (:func:`segment_panel_edges`,
   :func:`add_glass_edge_cuts`). The cone
   passes through the OM centre from :math:`a_*`; there the azimuth integral
   has a logarithmic peak. The panels shrink geometrically towards
   :math:`a_*` (ratio ``grade_ratio``), starting from a step that turns the
   OM direction by about ``CONE_GRADING_ANGLE`` rad
   (:math:`d\gamma/da = b/r^2`), down to ``grade_min`` of that step. Then
   every panel is cut so that the front time
   :math:`t_0 + a\,dt/da + r(a)/v_{light}` changes by at most ``front_width`` ns and
   its length is at most ``max_relative`` of the distance to the OM. The
   points :math:`a_* \pm R/\sin\theta_c`, where the forward edge of the cone
   starts and stops crossing the glass, are added.
2. **Azimuth** at every Gauss-Legendre node :math:`a`
   (:func:`azimuth_rule`, :func:`azimuth_nodes`): near the cone the angle
   to the OM direction is
   :math:`\theta^2 \approx \theta_{min}^2 + k^2\varphi^2`.
   With :math:`\varphi = \sigma\sinh v`, :math:`\sigma = \sqrt{\theta_{min}^2 +
   \alpha^2}/k`, equal panels in :math:`v` follow the integrand; the
   azimuth where the cone crosses the edge of the glass,
   :math:`\cos\varphi_\times = (\cos\alpha - \cos\gamma\cos\theta_c)/k^2`, is a
   panel edge. Far from the cone (:math:`\theta_{min} >` ``FAR_FROM_CONE``
   without a crossing) a uniform midpoint rule with ``phi_uniform`` nodes
   is used. In :math:`v` the weight of a node is
   :math:`\sigma\cosh v\,\Delta v\,w/(2\pi)` (:math:`d\varphi = \sigma\cosh v\,dv`,
   :math:`\Delta v` the half width of the panel, :math:`w` the Gauss weight);
   with the edges :math:`\pm\mathrm{asinh}(\pi/\sigma)` the weights add up to 1.
3. **Point pencils** (:func:`emit_point_pencils`): every node :math:`(a, \varphi)` gives :math:`r`,
   :math:`\theta`, the clock :math:`t_0 + a\,dt/da - t_{origin}`, the weight
   :math:`n_\gamma w_a w_\varphi`, the direction :math:`\hat s` and the axis
   :math:`\hat x` (the part of the OM direction normal to :math:`\hat s`,
   see :func:`normal_towards`).

The storage of the nodes is sized by :func:`node_capacity`.

``tests/test_order1.py`` checks that the weights of a unit density add up
to the segment length and that every node lies on the cone;
``tests/test_receiver_geometry.py`` that the nodes reach both branches of
the tables at glass grazing; ``tests/test_receiver_segment_numba.py`` the
helpers and their limits. Settings: ``PromptConfig`` in
:mod:`lighthit.prompt`; the method in full: ``docs/order1.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ._jit import njit

from .sources import PARALLEL_COSINE

# Measured constants. The three below were checked on a 6 m segment and OMs
# 0.5-3 m from it, with the cone root inside the segment and before it:
# halved or doubled, each changes the order 1 by at most 4.2e-4 in the charge
# and 1.3e-3 in the bins (L1) (python scripts/order1_accuracy.py, section 5).
# That script replaces them in this module and compiles the two kernels
# again, so ``segment_pencils`` must call ``segment_panel_edges`` itself and
# pass ``FAR_FROM_CONE`` to ``azimuth_rule`` as an argument.

#: The first graded panel turns the OM direction by about this angle, rad:
#: the step is ``CONE_GRADING_ANGLE * r**2 / b`` (:math:`d\gamma/da = b/r^2`).
#: Halved: charge +3.2e-4 at most; doubled: -9.3e-5 at most.
CONE_GRADING_ANGLE = 0.3

#: Smallest graded step, as a fraction of the distance from the cone root to
#: the segment when the root lies outside it (otherwise it has no effect).
#: Halved: charge -1.8e-5, bins 9.6e-4; doubled: no change.
ROOT_OUTSIDE_STEP = 0.25

#: Angle of the nearest cone direction to the OM direction (rad) beyond which
#: the azimuth needs no grading. Halved: charge -4.2e-4 for the OM 0.5 m from
#: the segment; doubled: 3.2e-7 at most, so the uniform rule beyond 0.5 rad
#: loses nothing.
FAR_FROM_CONE = 0.5

# Round-off tolerances and storage margins.

#: Transverse distance (m) below which the OM is taken on the axis: no cone
#: root and no grading. Coordinates up to 1 km carry a round-off of
#: :math:`10^3\epsilon = 2.2\cdot10^{-13}` m, so an OM on the axis comes out
#: within a few of these.
ON_AXIS_M = 1e-12

#: Relative spacing (of ``max(L, 1 m)``) below which two panel edges merge.
#: Equal edges found in two ways differ by a few :math:`\epsilon L`. The panel
#: between merged edges joins its neighbour, so no light is lost.
EDGE_MERGE = 1e-12

#: Azimuth scale :math:`k = \sqrt{\sin\gamma\sin\theta_c}` below which the cone
#: is taken as a point. :math:`k = 0` exactly for an OM on the axis or on its
#: extension (:math:`\gamma = 0, \pi`); then :math:`\sigma = \sqrt{\theta_{min}^2 +
#: \alpha^2}/k` is infinite and the uniform rule is the only one that works.
#: The size of the threshold does not matter: where :math:`\sigma \gg \pi` the
#: graded rule is the uniform one to :math:`(\pi/\sigma)^2/6`, and on the axis
#: :math:`\theta_{min} = \theta_c \approx 0.7`, so at :math:`k = 10^{-9}` the
#: difference is :math:`3\cdot10^{-18}`.
FLAT_CONE = 1e-9

#: Extra azimuth panels in the estimate of the storage (:func:`node_capacity`).
#: The panels of one node number at most :math:`2\,\mathrm{asinh}(\pi r_{max}/R)/
#: \Delta v_{max} + 4`: the four intervals between the edges
#: :math:`-\mathrm{asinh}(\pi/\sigma), -v_\times, 0, v_\times, \mathrm{asinh}(\pi/\sigma)`
#: each round up by less than one panel. Eight is twice that need.
SPARE_PANELS = 8

#: A sine of the angle to the OM direction at or below this (zero, or a
#: subnormal float) has no direction to normalise; the node then takes
#: another normal as :math:`\hat x`. Every larger sine is normalised: at
#: :math:`\theta = 0` the tables are symmetric about the node direction, so
#: the choice of :math:`\hat x` does not change the charge.
PARALLEL_SINE = 1e-300

#: Squared length of :math:`\hat a\times(1, 0, 0)` below which the axis is
#: within about 5.7 degrees (:math:`|a_x| > 0.995`) of the x axis and the
#: normal for an OM on the axis is taken from :math:`(0, 1, 0)` instead. Any
#: value well above round-off works: the normal is normalised afterwards.
AXIS_NORMAL_MIN_SQUARED = 0.01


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


class Segment(NamedTuple):
    r"""One straight Cherenkov segment.

    Attributes
    ----------
    start, axis : (3,) arrays
        :math:`\mathbf x_0` (m) and the unit direction :math:`\hat a`.
    length : float
        :math:`L`, m.
    density : float
        :math:`n_\gamma`, photons per metre in the band.
    cone : float
        :math:`\cos\theta_c`; the segment must radiate (:math:`\sin\theta_c > 0`).
    t0, dtda : float
        Clock at the start (ns) and its change along the segment (ns/m).
    """
    start: np.ndarray
    axis: np.ndarray
    length: float
    density: float
    cone: float
    t0: float
    dtda: float


class SegmentQuadrature(NamedTuple):
    r"""Settings of the quadrature (``PromptConfig``; :func:`lighthit.receiver_segment.segment_quadrature`).

    Attributes
    ----------
    front_width, grade_ratio, grade_min, max_relative : float
        Panel settings (:func:`segment_panel_edges`); the first in ns.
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
    """
    front_width: float
    grade_ratio: float
    grade_min: float
    max_relative: float
    phi_panel: float
    phi_uniform: int
    max_breaks: int
    ax: np.ndarray
    aw: np.ndarray
    gx: np.ndarray
    gw: np.ndarray


class FrontClock(NamedTuple):
    r"""How the front time changes along the segment (step 1); zeros without time bins.

    Attributes
    ----------
    dtda : float
        Clock change along the segment, ns/m.
    inv_v_lo, inv_v_hi : float
        :math:`1/v` of the slowest and fastest speed, ns/m.
    """
    dtda: float
    inv_v_lo: float
    inv_v_hi: float


class AxisFrame(NamedTuple):
    r"""Frame of the segment axis seen from an OM (step 0).

    Attributes
    ----------
    along : float
        :math:`z_r`, OM centre along the axis from the start, m.
    across : float
        :math:`b`, distance of the OM centre from the axis, m.
    e1 : (3,) array
        Unit vector across the axis towards the OM.
    e2 : (3,) array
        :math:`\hat a\times\hat e_1`.
    """
    along: float
    across: float
    e1: np.ndarray
    e2: np.ndarray


class EmissionPoint(NamedTuple):
    r"""One Gauss-Legendre point :math:`a` of the segment, seen from the OM.

    Attributes
    ----------
    a : float
        Coordinate along the segment, m.
    weight : float
        Gauss weight of the point in :math:`da`, m.
    radius : float
        :math:`r`, distance to the OM centre, m.
    ray_to_om : (3,) array
        Unit vector from the point to the OM centre.
    gamma : float
        :math:`\gamma = \mathrm{atan2}(b, z_r - a)`, rad.
    clock_ns : float
        :math:`t_0 + a\,dt/da - t_{origin}`, ns (0 without bins).
    """
    a: float
    weight: float
    radius: float
    ray_to_om: np.ndarray
    gamma: float
    clock_ns: float


class AzimuthRule(NamedTuple):
    r"""Azimuth quadrature of one point (step 2).

    Attributes
    ----------
    uniform : bool
        True: midpoint rule in :math:`\varphi` on ``intervals``; False: Gauss
        rule in :math:`v` with :math:`\varphi = \sigma\sinh v`.
    sigma : float
        :math:`\sigma` (1 for the uniform rule).
    intervals : (M,) array
        Increasing edges of the panels: in :math:`\varphi` (the uniform rule,
        :math:`[-\pi, \pi]`) or in :math:`v`
        (:math:`\pm\mathrm{asinh}(\pi/\sigma),\ \pm v_\times,\ 0`).
    """
    uniform: bool
    sigma: float
    intervals: np.ndarray


class AzimuthNodes(NamedTuple):
    r"""Nodes of the azimuth rule of one point.

    Attributes
    ----------
    phi : (N,) array
        Azimuths :math:`\varphi`, rad.
    weight : (N,) array
        :math:`w_\varphi`: weights of :math:`d\varphi/2\pi`, adding up to 1.
    """
    phi: np.ndarray
    weight: np.ndarray


class NodeNormal(NamedTuple):
    r"""Direction of the OM seen from a pencil, in the frame of the pencil.

    Attributes
    ----------
    x_hat : (3,) array
        Unit vector normal to the pencil direction, towards the OM.
    cos_theta, sin_theta : float
        :math:`\cos\theta`, :math:`\sin\theta` of the angle between the pencil
        direction and the direction to the OM.
    """
    x_hat: np.ndarray
    cos_theta: float
    sin_theta: float


@njit(cache=True, nogil=True)
def cone_sine(cos_theta_c: float) -> float:
    r""":math:`\sin\theta_c` from :math:`\cos\theta_c`; 0 at the Cherenkov threshold.

    >>> round(cone_sine(0.6), 12)
    0.8
    """
    return np.sqrt(max(0., 1 - cos_theta_c * cos_theta_c))


@njit(cache=True, nogil=True)
def cone_root(b: float, z_r: float, cos_theta_c: float, sin_theta_c: float) -> float:
    r"""Cone root :math:`a_* = z_r - b\cot\theta_c`: where the cone passes through the OM centre.

    Parameters
    ----------
    b, z_r : float
        OM centre across and along the axis, m.
    cos_theta_c, sin_theta_c : float
        :math:`\cos\theta_c`, :math:`\sin\theta_c > 0`.

    Returns
    -------
    float
        :math:`a_*`, m; it may lie outside :math:`[0, L]`.

    Example
    -------
    For :math:`\cot\theta_c = 0.6/0.8 = 3/4`, an OM 4 m across and 5 m along
    the axis: :math:`a_* = 5 - 4\cdot 3/4 = 2`:

    >>> round(cone_root(4.0, 5.0, 0.6, 0.8), 12)
    2.0
    """
    return z_r - b * cos_theta_c / sin_theta_c


@njit(cache=True, nogil=True)
def segment_panel_edges(frame: AxisFrame, segment: Segment, clock: FrontClock,
                        quadrature: SegmentQuadrature) -> np.ndarray:
    r"""Panel edges along a segment (step 1).

    The steps :math:`\delta, \delta q, \delta q^2, \dots` (:math:`q` =
    ``grade_ratio``) on both sides of :math:`a_c` = :math:`a_*` clipped to
    :math:`[0, L]`, with :math:`\delta =` ``CONE_GRADING_ANGLE`` :math:`r_*^2/b` and
    :math:`r_*` the distance of :math:`a_c` to the OM, stop at
    :math:`\max(\delta\,` ``grade_min`` :math:`,` ``ROOT_OUTSIDE_STEP`` :math:`|a_* - a_c|)`
    (:func:`graded_edges`). Each panel
    :math:`[a_i, a_{i+1}]` is then cut (:func:`cut_panels`) into

    .. math::
        \max\Big(1,\ \Big\lceil\frac{\Delta a\,\max|dt_f/da|}{w_{front}}\Big\rceil,\
        \Big\lceil\frac{\Delta a}{\epsilon\, r_{min}}\Big\rceil\Big)

    equal pieces, :math:`dt_f/da = dt/da - \cos\gamma/v` for both speeds and
    :math:`r_{min}` taken at the ends and the middle of the panel.

    For an OM on the axis (:math:`b \le` ``ON_AXIS_M``) there is no cone root and no
    peak in the azimuth: :math:`\delta = L` and the cutting alone divides the
    segment.

    Parameters
    ----------
    frame : AxisFrame
        The OM from the axis: :math:`b` and :math:`z_r` are read.
    segment : Segment
        Its length and cone are read.
    clock : FrontClock
    quadrature : SegmentQuadrature
        The panel settings and ``max_breaks``, the storage.

    Returns
    -------
    (N,) array
        Increasing edges from 0 to :math:`L`. ``max_breaks`` of them or more
        mean that the storage may have been too small and the edges are
        incomplete (the caller raises).

    Example
    -------
    An OM 3 m from a 2 m segment, its cone root inside the segment:

    >>> axis, nothing = np.array([0.0, 0.0, 1.0]), np.empty(0)
    >>> frame = axis_frame(np.array([3.0, 0.0, 3.0]), axis)
    >>> segment = Segment(start=np.zeros(3), axis=axis, length=2.0, density=1.0, cone=0.74, t0=0.0, dtda=0.0)
    >>> quadrature = SegmentQuadrature(front_width=1.0, grade_ratio=0.5, grade_min=0.01, max_relative=10.0,
    ...     phi_panel=1.0, phi_uniform=16, max_breaks=64, ax=nothing, aw=nothing, gx=nothing, gw=nothing)
    >>> edges = segment_panel_edges(frame, segment, FrontClock(0.0, 0.0, 0.0), quadrature)
    >>> float(edges[0]), float(edges[-1])
    (0.0, 2.0)
    """
    b, z_r, length = frame.across, frame.along, segment.length
    root = cone_root(b, z_r, segment.cone, cone_sine(segment.cone))
    centre = min(max(root, 0.0), length)
    r_star = math.sqrt(b * b + (z_r - centre) ** 2)
    on_axis = b <= ON_AXIS_M
    delta = length if on_axis else CONE_GRADING_ANGLE * r_star * r_star / b
    delta_min = delta if on_axis else max(delta * quadrature.grade_min, ROOT_OUTSIDE_STEP * abs(root - centre))

    edges = graded_edges(length=length, centre=centre, delta=delta, delta_min=delta_min,
                         grade_ratio=quadrature.grade_ratio, capacity=quadrature.max_breaks)
    return cut_panels(edges, frame, clock, quadrature)


@njit(cache=True, nogil=True)
def graded_edges(length: float, centre: float, delta: float, delta_min: float, grade_ratio: float,
                 capacity: int) -> np.ndarray:
    r"""Edges :math:`a_c \pm \delta q^i` of the geometric grading, clipped to :math:`[0, L]`, sorted, merged.

    The edges :math:`0`, :math:`L` and :math:`a_c` are always present. The
    steps :math:`\delta, \delta q, \dots` are taken while they exceed
    ``delta_min`` and fewer than ``capacity - 2`` edges are stored. Edges
    closer than ``EDGE_MERGE`` :math:`\max(L, 1\ \mathrm{m})` merge into the first.

    Parameters
    ----------
    length : float
        :math:`L`, m.
    centre : float
        :math:`a_c`, m, in :math:`[0, L]`.
    delta, delta_min : float
        First and smallest step, m.
    grade_ratio : float
        :math:`q`, the ratio of consecutive steps.
    capacity : int
        Storage of the caller (bounds the number of edges).

    Returns
    -------
    (M,) array
        Increasing edges from 0 to :math:`L`; :math:`M \le` ``capacity - 1``.

    Example
    -------
    Steps 1, 1/2, 1/4 of an 8 m segment around :math:`a_c = 4`, stopped
    at 0.2 (the next step 1/8 is below it; the edges :math:`4 \pm 1` clipped as given):

    >>> graded_edges(8.0, 4.0, 1.0, 0.2, 0.5, 64).tolist()
    [0.0, 3.0, 3.5, 3.75, 4.0, 4.25, 4.5, 5.0, 8.0]
    """
    raw = np.empty(capacity)
    raw[0] = 0.0
    raw[1] = length
    raw[2] = centre
    raw_count = 3
    step = delta
    while step > delta_min and raw_count < capacity - 2:
        raw[raw_count] = centre - step
        raw[raw_count + 1] = centre + step
        raw_count += 2
        step *= grade_ratio

    for i in range(raw_count):
        raw[i] = min(max(raw[i], 0.0), length)
    raw[:raw_count] = np.sort(raw[:raw_count])
    merged = np.empty(raw_count)
    count = 0
    for i in range(raw_count):
        if count == 0 or raw[i] > merged[count - 1] + EDGE_MERGE * max(length, 1.0):
            merged[count] = raw[i]
            count += 1
    return merged[:count].copy()


@njit(cache=True, nogil=True)
def cut_panels(edges: np.ndarray, frame: AxisFrame, clock: FrontClock,
               quadrature: SegmentQuadrature) -> np.ndarray:
    r"""Cut every panel into equal pieces so that the front time and the distance change little.

    A panel :math:`[a_i, a_{i+1}]` gets

    .. math::
        \max\Big(1,\ \Big\lceil\frac{\Delta a\,\max|dt_f/da|}{w_{front}}\Big\rceil,\
        \Big\lceil\frac{\Delta a}{\epsilon\, r_{min}}\Big\rceil\Big)

    pieces, with :math:`dt_f/da = dt/da - \cos\gamma/v` for both speeds
    (:math:`\cos\gamma = (z_r - a)/r`) and :math:`r_{min}` the smallest
    distance :math:`r = \sqrt{b^2 + (z_r - a)^2}` at the ends and the middle
    of the panel. Pieces are dropped once ``max_breaks - 1`` edges are stored; the
    last edge is always kept.

    Parameters
    ----------
    edges : (M,) array
        Increasing edges of the panels, m.
    frame : AxisFrame
        The OM from the axis: :math:`b` and :math:`z_r` are read.
    clock : FrontClock
    quadrature : SegmentQuadrature
        ``front_width`` (:math:`w_{front}`), ``max_relative``
        (:math:`\epsilon`) and ``max_breaks``, the capacity.

    Returns
    -------
    (N,) array
        Increasing edges, :math:`N \le` ``max_breaks``.

    Example
    -------
    An OM 1 m from the middle of a 2 m panel; the distance changes from
    :math:`\sqrt2` to 1, so with :math:`\epsilon = 1` and no clock the
    panel needs :math:`\lceil 2/(1\cdot 1)\rceil = 2` pieces:

    >>> frame, nothing = axis_frame(np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])), np.empty(0)
    >>> quadrature = SegmentQuadrature(front_width=1.0, grade_ratio=0.5, grade_min=0.01, max_relative=1.0,
    ...     phi_panel=1.0, phi_uniform=16, max_breaks=16, ax=nothing, aw=nothing, gx=nothing, gw=nothing)
    >>> cut_panels(np.array([0.0, 2.0]), frame, FrontClock(0.0, 0.0, 0.0), quadrature).tolist()
    [0.0, 1.0, 2.0]
    """
    b, z_r, capacity = frame.across, frame.along, quadrature.max_breaks
    cut = np.empty(capacity)
    count = 0
    for i in range(len(edges) - 1):
        lo = edges[i]
        hi = edges[i + 1]
        slope = 0.0
        r_min = math.inf
        for k in range(3):
            a = lo + 0.5 * k * (hi - lo)
            dz = z_r - a
            r = math.sqrt(b * b + dz * dz)
            cos_gamma = dz / r
            slope = max(slope, abs(clock.dtda - cos_gamma * clock.inv_v_lo),
                        abs(clock.dtda - cos_gamma * clock.inv_v_hi))
            r_min = min(r_min, r)
        pieces = max(1, int(math.ceil((hi - lo) * slope / quadrature.front_width)),
                     int(math.ceil((hi - lo) / (quadrature.max_relative * r_min))))
        for k in range(pieces):
            if count >= capacity - 1:
                break
            cut[count] = lo + (hi - lo) * k / pieces
            count += 1
    cut[count] = edges[len(edges) - 1]
    count += 1
    return cut[:count].copy()


@njit(cache=True, nogil=True)
def add_glass_edge_cuts(edges: np.ndarray, root: float, length: float, radius_m: float,
                        sin_theta_c: float) -> np.ndarray:
    r"""Add the points :math:`a_* \pm R/\sin\theta_c` where the cone edge starts and stops crossing the glass (step 1).

    The generatrix of the cone through the OM centre (angle :math:`\theta_c`
    to the axis) meets the glass sphere of radius :math:`R` while its
    distance from the OM is below :math:`R`, that is for
    :math:`|a - a_*| \le R/\sin\theta_c`. The two ends are clipped to
    :math:`[0, L]` and merged with the edges (exactly equal edges only).

    Parameters
    ----------
    edges : (M,) array
        Panel edges, m.
    root : float
        :math:`a_*`, m.
    length : float
        :math:`L`, m.
    radius_m : float
        :math:`R`, m.
    sin_theta_c : float
        :math:`\sin\theta_c > 0`.

    Returns
    -------
    (N,) array
        Sorted unique edges, :math:`N \le M + 2`.

    Example
    -------
    For :math:`R/\sin\theta_c = 0.25/0.5 = 0.5` and the root at 1 m:

    >>> add_glass_edge_cuts(np.array([0.0, 2.0]), 1.0, 2.0, 0.25, 0.5).tolist()
    [0.0, 0.5, 1.5, 2.0]
    """
    reach = radius_m / sin_theta_c
    ends = np.array([max(0., min(length, root - reach)), max(0., min(length, root + reach))])
    return np.unique(np.concatenate((edges, ends)))


@njit(cache=True, nogil=True)
def axis_frame(displacement: np.ndarray, axis: np.ndarray) -> AxisFrame:
    r"""Frame of the axis for an OM at ``displacement`` from the segment start (step 0).

    :math:`z_r = \mathbf d\cdot\hat a`, :math:`\mathbf d_\perp = \mathbf d - z_r\hat a`,
    :math:`b = |\mathbf d_\perp|`, :math:`\hat e_1 = \mathbf d_\perp/b`,
    :math:`\hat e_2 = \hat a\times\hat e_1`.

    For an OM on the axis (:math:`b = 0`) any normal will do:
    :math:`\hat a\times(1, 0, 0)`, or :math:`\hat a\times(0, 1, 0)` when
    :math:`|\hat a\times(1, 0, 0)|^2 <` ``AXIS_NORMAL_MIN_SQUARED``.

    Parameters
    ----------
    displacement : (3,) array
        OM centre minus segment start, m.
    axis : (3,) array
        Unit direction of the segment.

    Returns
    -------
    AxisFrame

    Example
    -------
    An OM 3 m across the axis :math:`\hat z` and 4 m along it:

    >>> frame = axis_frame(np.array([3.0, 0.0, 4.0]), np.array([0.0, 0.0, 1.0]))
    >>> frame.along, frame.across, frame.e1.tolist(), frame.e2.tolist()
    (4.0, 3.0, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    """
    along = np.dot(displacement, axis)
    perp = displacement - along * axis
    across = np.sqrt(np.dot(perp, perp))
    e1 = perp / across if across > 0 else np.array([0., axis[2], -axis[1]])
    if np.dot(e1, e1) < AXIS_NORMAL_MIN_SQUARED:
        e1 = np.array([-axis[2], 0., axis[0]])
    e1 /= np.sqrt(np.dot(e1, e1))
    e2 = np.cross(axis, e1)
    return AxisFrame(along, across, e1, e2)


@njit(cache=True, nogil=True)
def node_capacity(n_cuts: int, n_a_nodes: int, n_v_nodes: int, r_max_m: float, radius_m: float,
                  phi_panel: float, phi_uniform: int) -> int:
    r"""Upper bound of the number of point pencils of a segment.

    A point has :math:`\max(\texttt{phi\_uniform},\ (P + \texttt{SPARE\_PANELS})\,n_v)`
    azimuth nodes at most, with :math:`n_v` Gauss nodes per panel and
    :math:`P = \lceil 2\,\mathrm{asinh}(\pi r_{max}/R)/\Delta v_{max}\rceil`
    panels of :math:`v`. The bound follows from
    :math:`\sigma \ge \alpha/k \ge R/r_{max}` (:math:`k \le 1`,
    :math:`\alpha = \arcsin(R/r) \ge R/r \ge R/r_{max}`): the edge
    :math:`\mathrm{asinh}(\pi/\sigma) \le \mathrm{asinh}(\pi r_{max}/R)`, and the
    :math:`v` range is twice that. The bound multiplies by the points
    :math:`(n_{cuts} - 1)\,n_a`.

    Parameters
    ----------
    n_cuts : int
        Number of panel edges.
    n_a_nodes : int
        Gauss nodes along a panel of the segment.
    n_v_nodes : int
        Gauss nodes per panel of :math:`v`.
    r_max_m : float
        Largest distance from the segment to the OM centre (the ends), m.
    radius_m : float
        :math:`R`, m.
    phi_panel : float
        :math:`\Delta v_{max}`, largest panel in :math:`v`.
    phi_uniform : int
        Nodes of the uniform azimuth rule.

    Returns
    -------
    int

    Example
    -------
    Two panels, 2 nodes each, 4 nodes in :math:`v`, :math:`r_{max}/R = 2`:
    :math:`\lceil 2\,\mathrm{asinh}(2\pi)/1\rceil = 6`, so
    :math:`2\cdot2\cdot(6 + 8)\cdot4 = 224`:

    >>> node_capacity(3, 2, 4, 1.0, 0.5, 1.0, 16)
    224
    """
    panels = int(math.ceil(2 * math.asinh(math.pi * r_max_m / radius_m) / phi_panel)) + SPARE_PANELS
    per_point = max(phi_uniform, panels * n_v_nodes)
    return (n_cuts - 1) * n_a_nodes * per_point


@njit(cache=True, nogil=True)
def azimuth_rule(gamma: float, cos_theta_c: float, sin_theta_c: float, alpha: float,
                 far_from_cone: float) -> AzimuthRule:
    r"""Azimuth quadrature of one point of the segment (step 2).

    Near the cone the angle to the OM direction follows
    :math:`\theta^2 \approx \theta_{min}^2 + k^2\varphi^2`, so with
    :math:`\varphi = \sigma\sinh v` and :math:`\sigma =
    \sqrt{\theta_{min}^2 + \alpha^2}/k` equal panels in :math:`v` follow the
    integrand. The cone crosses the edge of the glass (angular radius
    :math:`\alpha`) where :math:`\theta = \alpha`:

    .. math::
        \cos\varphi_\times = \frac{\cos\alpha - \cos\gamma\cos\theta_c}{k^2},

    which exists for :math:`|\cos\varphi_\times| < 1`; its :math:`v_\times = \mathrm{asinh}(\varphi_\times/\sigma)`
    is an edge of the panels. Edges: :math:`-v_{high}, -v_\times, 0, v_\times, v_{high}`
    with :math:`v_{high} = \mathrm{asinh}(\pi/\sigma)`, so that
    :math:`\varphi` spans :math:`[-\pi, \pi]`.

    Limits: for :math:`k <` ``FLAT_CONE`` (the OM on the axis) or for
    :math:`\theta_{min} >` ``far_from_cone`` with no crossing, the rule is
    uniform in :math:`\varphi` on :math:`[-\pi, \pi]` (:math:`\sigma = 1`).

    Parameters
    ----------
    gamma : float
        Angle of the OM direction to the axis at the point, rad.
    cos_theta_c, sin_theta_c : float
        :math:`\cos\theta_c`, :math:`\sin\theta_c`.
    alpha : float
        :math:`\arcsin(R/r)`, rad.
    far_from_cone : float
        Angle (rad) beyond which the azimuth needs no grading;
        pass ``FAR_FROM_CONE``.

    Returns
    -------
    AzimuthRule

    Example
    -------
    An OM seen on the cone (:math:`\gamma = \theta_c = 60^\circ`) through the
    glass of angular radius 0.1: :math:`\theta_{min} \approx 0`,
    :math:`k = \sqrt{3/4}`, :math:`\sigma = 0.1/k = 0.11547`, and the rule
    has the five edges of the graded rule. Far from the cone, with no
    crossing, it is uniform:

    >>> import math
    >>> on_cone = azimuth_rule(math.pi / 3, 0.5, math.sqrt(0.75), 0.1, 0.5)
    >>> on_cone.uniform, len(on_cone.intervals), round(on_cone.sigma, 5)
    (False, 5, 0.11547)
    >>> far = azimuth_rule(2.0, 0.5, math.sqrt(0.75), 0.01, 0.5)
    >>> far.uniform, far.sigma, far.intervals.tolist() == [-math.pi, math.pi]
    (True, 1.0, True)
    """
    theta_min = abs(gamma - math.acos(cos_theta_c))
    k = math.sqrt(max(0., math.sin(gamma) * sin_theta_c))
    phi_cross = -1.
    if k > 0:
        cos_phi_cross = (math.cos(alpha) - math.cos(gamma) * cos_theta_c) / (k * k)
        if -1 < cos_phi_cross < 1:
            phi_cross = math.acos(cos_phi_cross)
    uniform = k < FLAT_CONE or (theta_min > far_from_cone and phi_cross < 0)
    if uniform:
        return AzimuthRule(True, 1., np.array([-math.pi, math.pi]))
    sigma = math.sqrt(theta_min * theta_min + alpha * alpha) / k
    v_high = math.asinh(math.pi / sigma)
    v_cross = math.asinh(phi_cross / sigma) if phi_cross > 0 else 0.
    return AzimuthRule(False, sigma, np.unique(np.array([-v_high, -v_cross, 0., v_cross, v_high])))


@njit(cache=True, nogil=True)
def azimuth_nodes(rule: AzimuthRule, v_nodes: np.ndarray, v_weights: np.ndarray, phi_panel: float,
                  phi_uniform: int) -> AzimuthNodes:
    r"""Azimuths and weights of the rule (step 2).

    Uniform rule: ``phi_uniform`` midpoints of equal pieces of
    :math:`[-\pi, \pi]`, each of weight :math:`1/\texttt{phi\_uniform}`.

    Graded rule: every interval of :math:`v` is cut into
    :math:`\lceil\Delta v/\Delta v_{max}\rceil` equal panels
    (at least 1), and every panel gets the Gauss nodes
    :math:`v_i` with :math:`\varphi_i = \sigma\sinh v_i` and the weight

    .. math::
        w_\varphi = \frac{\sigma\cosh v_i\,\Delta v}{2\pi}\,w_i ,

    where :math:`\Delta v` is the half width of the panel and :math:`w_i`
    the Gauss weight on :math:`[-1, 1]`. Since
    :math:`d\varphi = \sigma\cosh v\,dv`, these add up to
    :math:`\sigma(\sinh v_{high} - \sinh(-v_{high}))/2\pi = 1`.

    Parameters
    ----------
    rule : AzimuthRule
    v_nodes, v_weights : arrays
        Gauss-Legendre nodes and weights on :math:`[-1, 1]`.
    phi_panel : float
        :math:`\Delta v_{max}`, largest panel in :math:`v`.
    phi_uniform : int
        Nodes of the uniform rule.

    Returns
    -------
    AzimuthNodes

    Example
    -------
    Four uniform nodes sit at :math:`\pm\pi/4` and :math:`\pm3\pi/4`, each
    of weight 1/4:

    >>> nodes = azimuth_nodes(AzimuthRule(True, 1.0, np.array([-np.pi, np.pi])),
    ...                       *np.polynomial.legendre.leggauss(2), 1.0, 4)
    >>> (nodes.phi / np.pi).round(6).tolist(), nodes.weight.tolist()
    ([-0.75, -0.25, 0.25, 0.75], [0.25, 0.25, 0.25, 0.25])
    """
    n_intervals = len(rule.intervals) - 1
    n_per_panel = 1 if rule.uniform else len(v_nodes)
    count = 0
    for interval in range(n_intervals):
        width = rule.intervals[interval + 1] - rule.intervals[interval]
        count += n_per_panel * (phi_uniform if rule.uniform else max(1, int(math.ceil(width / phi_panel))))
    phi = np.empty(count)
    weight = np.empty(count)
    used = 0
    for interval in range(n_intervals):
        v_low = rule.intervals[interval]
        v_high = rule.intervals[interval + 1]
        pieces = phi_uniform if rule.uniform else max(1, int(math.ceil((v_high - v_low) / phi_panel)))
        for piece in range(pieces):
            left = v_low + (v_high - v_low) * piece / pieces
            right = v_low + (v_high - v_low) * (piece + 1) / pieces
            for node in range(n_per_panel):
                if rule.uniform:
                    phi[used] = (left + right) / 2
                    weight[used] = 1. / phi_uniform
                else:
                    v = (left + right) / 2 + (right - left) / 2 * v_nodes[node]
                    phi[used] = rule.sigma * math.sinh(v)
                    weight[used] = (rule.sigma * math.cosh(v) * (right - left) / 2 * v_weights[node]
                                    / (2 * math.pi))
                used += 1
    return AzimuthNodes(phi, weight)


@njit(cache=True, nogil=True)
def normal_towards(ray_to_om: np.ndarray, direction: np.ndarray) -> NodeNormal:
    r"""Unit vector :math:`\hat x \perp \hat s` towards the OM, and the angle :math:`\theta` (step 3).

    With :math:`\cos\theta = \hat s\cdot\hat\rho` (clipped to :math:`[-1, 1]`
    against round-off), :math:`\hat\rho` the unit vector to the OM:

    .. math::
        \hat x = \frac{\hat\rho - \cos\theta\,\hat s}{\sin\theta}, \qquad
        \sin\theta = |\hat\rho - \cos\theta\,\hat s| .

    For :math:`\sin\theta \le` ``PARALLEL_SINE`` the OM lies along
    :math:`\hat s` and there is no direction to normalise: :math:`\hat x` is the
    part of :math:`\hat e_x` (or of :math:`\hat e_y` when :math:`|s_x| \ge`
    ``PARALLEL_COSINE``) normal to :math:`\hat s`, normalised.

    Parameters
    ----------
    ray_to_om : (3,) array
        :math:`\hat\rho`, unit vector to the OM centre.
    direction : (3,) array
        :math:`\hat s`, unit direction of the pencil.

    Returns
    -------
    NodeNormal

    Example
    -------
    A pencil along :math:`\hat z` and an OM along :math:`\hat x`: :math:`\theta = 90^\circ`.
    An OM along the pencil gives the fallback :math:`\hat e_x`:

    >>> across = normal_towards(np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]))
    >>> across.x_hat.tolist(), across.cos_theta, across.sin_theta
    ([1.0, 0.0, 0.0], 0.0, 1.0)
    >>> normal_towards(np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0])).x_hat.tolist()
    [1.0, 0.0, 0.0]
    """
    cos_theta = min(1., max(-1., np.dot(direction, ray_to_om)))
    x_hat = ray_to_om - cos_theta * direction
    sin_theta = np.linalg.norm(x_hat)
    if sin_theta > PARALLEL_SINE:
        x_hat /= sin_theta
    else:
        helper = np.array([1., 0., 0.]) if abs(direction[0]) < PARALLEL_COSINE else np.array([0., 1., 0.])
        x_hat = helper - np.dot(helper, direction) * direction
        x_hat /= np.linalg.norm(x_hat)
    return NodeNormal(x_hat, cos_theta, sin_theta)


@njit(cache=True, nogil=True)
def emission_point(a: float, weight: float, displacement: np.ndarray, axis: np.ndarray, across: float,
                   along: float, clock_ns: float, radius_m: float) -> EmissionPoint:
    r"""The point :math:`a` of the segment as seen from the OM (step 2).

    :math:`r = |\mathbf d - a\hat a|`, :math:`\hat\rho = (\mathbf d - a\hat a)/r`,
    :math:`\gamma = \mathrm{atan2}(b, z_r - a)`.

    Parameters
    ----------
    a, weight : float
        Gauss point along the segment and its weight, m.
    displacement : (3,) array
        OM centre minus segment start, m.
    axis : (3,) array
        Unit direction of the segment.
    across, along : float
        :math:`b`, :math:`z_r`, m.
    clock_ns : float
        Emission clock of the point, ns.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    EmissionPoint

    Raises
    ------
    ValueError
        If the point is within the glass, :math:`r \le R`.

    Example
    -------
    The point 1 m along the axis, for an OM 3 m across and 5 m along:
    :math:`r = \sqrt{3^2 + 4^2} = 5`, :math:`\gamma = \mathrm{atan2}(3, 4)`:

    >>> point = emission_point(1.0, 0.5, np.array([3.0, 0.0, 5.0]), np.array([0.0, 0.0, 1.0]),
    ...                        3.0, 5.0, 0.0, 0.2)
    >>> point.radius, point.ray_to_om.tolist(), round(point.gamma, 6)
    (5.0, [0.6, 0.0, 0.8], 0.643501)
    """
    delta = displacement - a * axis
    r = np.linalg.norm(delta)
    if r <= radius_m:
        raise ValueError('emission quadrature enters receiver glass')
    return EmissionPoint(a, weight, r, delta / r, math.atan2(across, along - a), clock_ns)


@njit(cache=True, nogil=True)
def emit_point_pencils(store: SegmentPencils, used: int, point: EmissionPoint, azimuth: AzimuthNodes,
                       cos_theta_c: float, sin_theta_c: float, axis: np.ndarray, e1: np.ndarray,
                       e2: np.ndarray, density: float) -> int:
    r"""Write the point pencils of the azimuth nodes of one point into ``store`` (step 3).

    For every :math:`\varphi`:
    :math:`\hat s = \cos\theta_c\,\hat a + \sin\theta_c(\cos\varphi\,\hat e_1 + \sin\varphi\,\hat e_2)`,
    :math:`\hat x`, :math:`\theta` from :func:`normal_towards`, the clock of
    the point and the weight :math:`n_\gamma w_a w_\varphi`.

    Parameters
    ----------
    store : SegmentPencils
        Arrays of the full storage, written in place.
    used : int
        Number of nodes already written.
    point : EmissionPoint
    azimuth : AzimuthNodes
    cos_theta_c, sin_theta_c : float
        :math:`\cos\theta_c`, :math:`\sin\theta_c`.
    axis, e1, e2 : (3,) arrays
        Frame of the axis.
    density : float
        :math:`n_\gamma`, photons per metre.

    Returns
    -------
    int
        ``used`` plus the number of nodes written.

    Raises
    ------
    ValueError
        If the storage is exhausted.

    Example
    -------
    One node on the axis frame, the direction at the azimuth 0 is
    :math:`\cos\theta_c\,\hat a + \sin\theta_c\,\hat e_1`; its angle to an OM
    along :math:`\hat e_1` is :math:`90^\circ - \theta_c`:

    >>> store = SegmentPencils(np.empty(4), np.empty(4), np.empty(4), np.empty(4),
    ...                        np.empty((4, 3)), np.empty((4, 3)))
    >>> point = EmissionPoint(0.0, 1.0, 2.0, np.array([1.0, 0.0, 0.0]), 1.5707963267948966, 0.0)
    >>> used = emit_point_pencils(store, 0, point, AzimuthNodes(np.array([0.0]), np.array([1.0])),
    ...     0.6, 0.8, np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), 2.0)
    >>> used, store.directions[0].tolist(), round(float(store.angles[0]), 6), float(store.weights[0])
    (1, [0.8, 0.0, 0.6], 0.643501, 2.0)
    """
    capacity = len(store.radii)
    for node in range(len(azimuth.phi)):
        phi = azimuth.phi[node]
        direction = cos_theta_c * axis + sin_theta_c * (math.cos(phi) * e1 + math.sin(phi) * e2)
        normal = normal_towards(point.ray_to_om, direction)
        if used >= capacity:
            raise ValueError('segment angular storage estimate exhausted')
        store.radii[used] = point.radius
        store.angles[used] = math.atan2(normal.sin_theta, normal.cos_theta)
        store.clocks[used] = point.clock_ns
        store.weights[used] = density * point.weight * azimuth.weight[node]
        store.directions[used] = direction
        store.basis_x[used] = normal.x_hat
        used += 1
    return used


# 0.56-0.57 ms for the 2,464 point pencils of a 6 m segment at an OM 3 m from it (one thread,
# 2026-12-12, loaded machine): NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
@njit(cache=True, nogil=True)
def segment_pencils(receiver: np.ndarray, origin: float, R: float, speed: float, segment: Segment,
                    quadrature: SegmentQuadrature, compute_bins: bool = True) -> SegmentPencils:
    r"""Point pencils of one segment for one OM (steps 0-3).

    Parameters
    ----------
    receiver : (3,) array
        OM centre, m.
    origin : float
        Clock origin of the OM, ns.
    R : float
        Glass radius, m.
    speed : float
        Group speed of the band, m/ns.
    segment : Segment
    quadrature : SegmentQuadrature
    compute_bins : bool
        Without bins the panels are not cut for the front time and the
        clocks are 0.

    Returns
    -------
    SegmentPencils

    Raises
    ------
    ValueError
        Below the Cherenkov threshold (:math:`\sin\theta_c = 0`); if the panel
        edges fill ``max_breaks``; if the segment starts or ends inside the
        glass; if a node falls inside the glass; if the storage estimate of
        :func:`node_capacity` is exhausted.

    Example
    -------
    The weights of a unit density add to the length, and every direction
    makes the angle :math:`\theta_c` with the axis:

    >>> ax, aw = np.polynomial.legendre.leggauss(3)
    >>> gx, gw = np.polynomial.legendre.leggauss(4)
    >>> segment = Segment(start=np.array([0.0, 0.0, -4.0]), axis=np.array([0.0, 0.0, 1.0]), length=1.0,
    ...     density=1.0, cone=1 / 1.35, t0=0.0, dtda=3.4)
    >>> quadrature = SegmentQuadrature(front_width=2.5, grade_ratio=0.3, grade_min=0.0001, max_relative=0.5,
    ...     phi_panel=1.0, phi_uniform=16, max_breaks=20000, ax=ax, aw=aw, gx=gx, gw=gw)
    >>> pencils = segment_pencils(receiver=np.array([3.2, 0.0, 0.0]), origin=0.0, R=0.216, speed=0.22,
    ...     segment=segment, quadrature=quadrature)
    >>> float(round(pencils.weights.sum(), 6))
    1.0
    >>> bool(np.allclose(pencils.directions[:, 2], 1 / 1.35, rtol=1e-12))
    True
    """
    axis, length = segment.axis, segment.length
    cos_c = segment.cone
    sin_c = cone_sine(cos_c)
    if sin_c == 0:
        raise ValueError('segment must be above Cherenkov threshold')

    # 0. frame of the axis
    displacement = receiver - segment.start
    frame = axis_frame(displacement, axis)

    # 1. panels along the segment, and the points where the cone edge meets the glass
    clock = FrontClock(segment.dtda, 1 / speed, 1 / speed) if compute_bins else FrontClock(0., 0., 0.)
    edges = segment_panel_edges(frame, segment, clock, quadrature)
    if len(edges) >= quadrature.max_breaks:
        raise ValueError('increase numerical max_a_breaks')
    root = cone_root(frame.across, frame.along, cos_c, sin_c)
    cuts = add_glass_edge_cuts(edges, root, length, R, sin_c)
    r_max = max(np.linalg.norm(displacement), np.linalg.norm(displacement - length * axis))
    if r_max <= R:
        raise ValueError('source lies inside glass')
    capacity = node_capacity(n_cuts=len(cuts), n_a_nodes=len(quadrature.ax), n_v_nodes=len(quadrature.gx),
                             r_max_m=r_max, radius_m=R, phi_panel=quadrature.phi_panel,
                             phi_uniform=quadrature.phi_uniform)
    store = SegmentPencils(np.empty(capacity), np.empty(capacity), np.empty(capacity), np.empty(capacity),
                           np.empty((capacity, 3)), np.empty((capacity, 3)))
    used = 0
    for panel in range(len(cuts) - 1):
        lo, hi = cuts[panel], cuts[panel + 1]
        for i in range(len(quadrature.ax)):
            a = (lo + hi) / 2 + (hi - lo) / 2 * quadrature.ax[i]
            clock_ns = segment.t0 + a * segment.dtda - origin if compute_bins else 0.
            point = emission_point(a=a, weight=(hi - lo) / 2 * quadrature.aw[i], displacement=displacement, axis=axis,
                                   across=frame.across, along=frame.along, clock_ns=clock_ns, radius_m=R)

            # 2. azimuth rule of the point
            alpha = math.asin(R / point.radius)
            rule = azimuth_rule(point.gamma, cos_c, sin_c, alpha, FAR_FROM_CONE)
            azimuth = azimuth_nodes(rule=rule, v_nodes=quadrature.gx, v_weights=quadrature.gw,
                                    phi_panel=quadrature.phi_panel, phi_uniform=quadrature.phi_uniform)

            # 3. the point pencils of the nodes
            used = emit_point_pencils(store=store, used=used, point=point, azimuth=azimuth, cos_theta_c=cos_c,
                                      sin_theta_c=sin_c, axis=axis, e1=frame.e1, e2=frame.e2,
                                      density=segment.density)
    return SegmentPencils(store.radii[:used], store.angles[:used], store.clocks[:used], store.weights[:used],
                          store.directions[:used], store.basis_x[:used])
