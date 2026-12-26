r"""Compiled loops of the halo line: the rings of its steps and the sum over the line.

Why
---
The halo of one muon has some :math:`10^5` steps, and its line is integrated
at every optical module (OM) over four variables.

Notation
--------
The symbols are those of :mod:`lighthit.muon.halo_line`. In the code:

===============================  =============================  ==========
symbol                           name in the code               unit
===============================  =============================  ==========
:math:`W(\mu)`                   ``angular``                    1
:math:`\Lambda(z)`               ``light`` at ``light_z_m``     1
:math:`z_{OM},\ \rho_\perp`      ``closest_m``, ``across_m``    m
:math:`\eta`                     from ``low`` to ``high``       1
:math:`\chi,\ 2\delta/\chi`      ``chi_rad``, ``x``             rad, 1
:math:`\mu_{s,b} N_b`            ``scattered_per_m``            1/m
===============================  =============================  ==========

Method
------
Numbered as in :mod:`lighthit.muon.halo_line`:

2. **Line**: :func:`ring_histogram` gives the angular distribution
   :math:`W(\mu)` of the light of all steps.
3. **Order 1** (:func:`halo_order1`), for every OM on its own thread: the part
   of the line in reach (``_line_at_om``), and for every cell of it the light
   that the cell emits and its point as the OM sees it (``_source_at``).
4. **Quadrature** (``_add_source``): the sum over :math:`\chi` and
   :math:`2\delta/\chi`, with the mean over :math:`\varphi` in ``_ring_sum``;
   every band goes to the time bin of its own path.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from .._jit import njit, prange

from .line_light import (LineOrder1, LineReceivers, glass_solid_angle, hidden_by_glass, path_in_water,
                         polynomial_acceptance, triangle_sides)

if TYPE_CHECKING:
    from .._ring_light_numba import Clock
    from .halo_line import HaloLine

#: An axis closer to :math:`\pm z` than this cosine takes x for its first
#: perpendicular, any other axis takes z.
ALONG_Z = .9


class HaloBands(NamedTuple):
    """Light and optics of the wavelength bands."""

    scattered_per_m: np.ndarray    #: photons of the halo times mu_s, (B,), 1/m
    mut_per_m: np.ndarray          #: extinction, (B,), 1/m
    speed_m_per_ns: np.ndarray     #: group speed, (B,), m/ns


class HaloNodes(NamedTuple):
    """Nodes of the four integrals (step 4)."""

    chi_rad: np.ndarray    #: scattering angles, (P,), rad
    x: np.ndarray          #: 2 delta / chi between -1 and 1, (X,)
    weight: np.ndarray     #: weight of chi and x, with the mean over phi, (P, X)
    cos_phi: np.ndarray    #: azimuths of the triangle, (F,)
    sin_phi: np.ndarray    #: (F,)
    cell_eta: float        #: largest cell of the line in eta


class _LineAtOM(NamedTuple):
    """The part of the line that one OM sees, in eta."""

    closest_m: float    #: coordinate z of the point of the axis closest to the OM, m
    across_m: float     #: distance of the OM from the axis there, not below the glass radius, m
    low: float          #: eta of the first point in reach
    high: float         #: eta of the last point in reach


class _Source(NamedTuple):
    """A point of the line and the frame (to the OM, two perpendiculars)."""

    r_m: float             #: distance to the OM, m
    axis: np.ndarray       #: axis of the muon in the frame, (3,)
    look: np.ndarray       #: look of the OM in the frame, (3,)
    elapsed_ns: float      #: time of the muon there from the first bin edge of the OM, ns


class _Triangle(NamedTuple):
    """The angles of one node, their cosines and sines."""

    cos_gamma: float
    sin_gamma: float
    cos_alpha: float
    sin_alpha: float


# ---------------------------------------------------------------------------
# Angular distribution (step 2)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def ring_histogram(cos_psi: np.ndarray, cos_cone: np.ndarray, light: np.ndarray, cos_phi: np.ndarray,
                   nodes: int) -> np.ndarray:
    r"""Light of the Cherenkov rings of all steps on equidistant nodes of :math:`\mu`.

    A ring node at :math:`\mu = \cos\psi\cos\theta_C + \sin\psi\sin\theta_C\cos\phi`
    is shared linearly between the two neighbouring nodes.

    Parameters
    ----------
    cos_psi, cos_cone, light : (K,) arrays
        Cosine of the step to the muon, :math:`\cos\theta_C`, light of the step.
    cos_phi : (N,) array
        Cosines of the ring nodes.
    nodes : int
        Nodes of :math:`\mu` from -1 to 1.

    Returns
    -------
    (nodes,) array
        Light at every node.

    Example
    -------
    A step along the muon with :math:`\cos\theta_C = 0.5` puts all its light on the node :math:`\mu = 0.5`:

    >>> ring_histogram(np.ones(1), np.array([.5]), light=np.ones(1), cos_phi=np.zeros(1), nodes=5).tolist()
    [0.0, 0.0, 0.0, 1.0, 0.0]
    """
    histogram = np.zeros(nodes)
    for i in range(len(cos_psi)):
        along = cos_psi[i] * cos_cone[i]
        across = np.sqrt((1. - cos_psi[i]**2) * (1. - cos_cone[i]**2))
        for k in range(len(cos_phi)):
            mu = along + across * cos_phi[k]
            position = min(max(.5 * (mu + 1.), 0.), 1.) * (nodes - 1)
            node = min(int(position), nodes - 2)
            histogram[node] += light[i] * (node + 1 - position)
            histogram[node + 1] += light[i] * (position - node)
    return histogram


# ---------------------------------------------------------------------------
# Order 1 at the OMs (steps 3 and 4)
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, parallel=True)
def halo_order1(line: HaloLine, receivers: LineReceivers, bands: HaloBands, clock: Clock, nodes: HaloNodes,
                reach_m: float) -> LineOrder1:
    """Charge and time bins of every OM, one OM per thread.

    Parameters
    ----------
    line : HaloLine
        The halo.
    receivers, bands, clock, nodes
        The OMs, the bands, the time bins and the quadrature.
    reach_m : float
        Points of the line farther from the OM along the axis are left out, m.

    Returns
    -------
    lighthit.muon.line_light.LineOrder1

    Example
    -------
    :func:`lighthit.muon.halo_line.line_order1` prepares the arguments and shows a call.
    """
    count = len(receivers.position_m)
    charge_pe = np.zeros(count)
    bins_pe = np.zeros((count, clock.bins))
    for j in prange(count):
        seen = _line_at_om(line, receivers.position_m[j], radius_m=receivers.radius_m, reach_m=reach_m)
        if seen.high < seen.low:
            continue
        cells = max(1, int(np.ceil((seen.high - seen.low) / nodes.cell_eta)))

        share_low = np.interp(_z_at(seen, 0, cells), line.light_z_m, line.light)
        for cell in range(cells):
            # the light of the cell, all of it emitted at the middle of the cell
            share_high = np.interp(_z_at(seen, cell + 1, cells), line.light_z_m, line.light)
            emitted = share_high - share_low
            share_low = share_high
            if emitted <= 0.:
                continue
            source = _source_at(line, receivers, clock, j=j, z_m=_z_at(seen, cell + .5, cells))
            if source.r_m > receivers.radius_m:
                _add_source(charge_pe, bins_pe, j=j, source=source, emitted=emitted, angular=line.angular,
                            receivers=receivers, bands=bands, clock=clock, nodes=nodes)
    return LineOrder1(charge_pe, bins_pe)


@njit(cache=True, nogil=True, inline="always")
def _line_at_om(line, position_m, radius_m, reach_m):
    """The closest point of the axis and the range of the line that shines on the OM."""
    closest_m = line.z_m[0] + (position_m - line.points_m[0]) @ line.axis

    # distance from the track at its point nearest to the closest point of the axis
    nearest_m = min(max(closest_m, line.z_m[0]), line.z_m[-1])
    distance2 = 0.
    for k in range(3):
        distance2 += (position_m[k] - np.interp(nearest_m, line.z_m, line.points_m[:, k]))**2
    across_m = max(np.sqrt(max(distance2 - (closest_m - nearest_m)**2, 0.)), radius_m)

    first_m = max(line.light_z_m[0], closest_m - reach_m)
    last_m = min(line.light_z_m[-1], closest_m + reach_m)
    return _LineAtOM(closest_m=closest_m, across_m=across_m, low=np.arcsinh((first_m - closest_m) / across_m),
                     high=np.arcsinh((last_m - closest_m) / across_m))


@njit(cache=True, nogil=True, inline="always")
def _z_at(seen, cell, cells):
    """Coordinate z after ``cell`` of the ``cells`` equal cells in eta, m."""
    return seen.closest_m + seen.across_m * np.sinh(seen.low + (seen.high - seen.low) * cell / cells)


@njit(cache=True, nogil=True, inline="always")
def _source_at(line, receivers, clock, j, z_m):
    """The point of the muon at ``z_m`` as OM ``j`` sees it."""
    to_om = np.empty(3)
    for k in range(3):
        to_om[k] = receivers.position_m[j, k] - np.interp(z_m, line.z_m, line.points_m[:, k])
    r_m = np.sqrt(_dot(to_om, to_om))
    if r_m > 0.:
        to_om /= r_m
    elapsed_ns = np.interp(z_m, line.z_m, line.times_ns) - clock.origin_ns[j] - clock.first_edge_ns
    return _Source(r_m=r_m, axis=_in_frame(to_om, line.axis), look=_in_frame(to_om, receivers.look[j]),
                   elapsed_ns=elapsed_ns)


@njit(cache=True, nogil=True, inline="always")
def _dot(a, b):
    """Scalar product of two vectors."""
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(cache=True, nogil=True, inline="always")
def _in_frame(e, vector):
    """Components of ``vector`` along ``e`` and along two unit vectors that complete it to a frame."""
    if abs(e[2]) < ALONG_Z:
        first = np.array([e[1], -e[0], 0.])
    else:
        first = np.array([0., e[2], -e[1]])
    first /= np.sqrt(_dot(first, first))
    second = np.array([e[1] * first[2] - e[2] * first[1], e[2] * first[0] - e[0] * first[2],
                       e[0] * first[1] - e[1] * first[0]])
    return np.array([_dot(e, vector), _dot(first, vector), _dot(second, vector)])


@njit(cache=True, nogil=True, inline="always")
def _add_source(charge_pe, bins_pe, j, source, emitted, angular, receivers, bands, clock, nodes):
    """Add the light of one cell at OM ``j``: the integrals over chi, x and phi."""
    for i in range(len(nodes.chi_rad)):
        half = .5 * nodes.chi_rad[i]
        sin_chi = np.sin(nodes.chi_rad[i])
        for k in range(len(nodes.x)):
            # the triangle
            gamma = half * (1. + nodes.x[k])
            alpha = half * (1. - nodes.x[k])
            angles = _Triangle(np.cos(gamma), np.sin(gamma), np.cos(alpha), np.sin(alpha))
            sides = triangle_sides(r_m=source.r_m, sin_gamma=angles.sin_gamma, sin_alpha=angles.sin_alpha,
                                   sin_chi=sin_chi)
            if hidden_by_glass(r_m=source.r_m, s_m=sides.before_m, rho_m=sides.after_m, cos_gamma=angles.cos_gamma,
                               sin_gamma=angles.sin_gamma, radius_m=receivers.radius_m):
                continue

            # the light of all bands along one path
            path_m = path_in_water(sides.before_m, sides.after_m, receivers.radius_m)
            ring = _ring_sum(source, angles, angular, acceptance=receivers.acceptance, nodes=nodes)
            light = (receivers.area_m2[j] * emitted / source.r_m * nodes.weight[i, k] * ring
                     * glass_solid_angle(sides.after_m, receivers.radius_m))
            for b in range(len(bands.mut_per_m)):
                value_pe = light * bands.scattered_per_m[b] * np.exp(-bands.mut_per_m[b] * path_m)
                charge_pe[j] += value_pe
                time_ns = source.elapsed_ns + path_m / bands.speed_m_per_ns[b]
                column = int(np.floor(time_ns / clock.bin_width_ns))
                if 0 <= column < clock.bins:
                    bins_pe[j, column] += value_pe


@njit(cache=True, nogil=True, inline="always")
def _ring_sum(source, angles, angular, acceptance, nodes):
    r"""Sum over :math:`\varphi` of :math:`W(\mu)\,a(c)`."""
    total = 0.
    last = len(angular) - 1
    for f in range(len(nodes.cos_phi)):
        # W at the angle of the photon to the muon, linear between the nodes
        side = nodes.cos_phi[f] * source.axis[1] + nodes.sin_phi[f] * source.axis[2]
        mu = angles.cos_gamma * source.axis[0] + angles.sin_gamma * side
        position = min(max(.5 * (mu + 1.), 0.), 1.) * last
        node = min(int(position), last - 1)
        density = angular[node] + (position - node) * (angular[node + 1] - angular[node])

        # the photon arrives at the OM from the other side of the triangle
        side = nodes.cos_phi[f] * source.look[1] + nodes.sin_phi[f] * source.look[2]
        cosine = angles.cos_alpha * source.look[0] - angles.sin_alpha * side
        total += density * polynomial_acceptance(acceptance, cosine)
    return total
