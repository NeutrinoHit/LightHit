r"""Compiled loops of the light that a directed point flash sends into an OM after one scattering.

Why
---
Order 1 of a point source is an integral over three angles at every optical
module (OM), with a forward peak of the phase function, the edges of the
emission law and the shadow of the glass.

Notation
--------
The symbols are those of :mod:`lighthit.directed_flash`. In the code:

============================  =================================  ==========
symbol                        name in the code                   unit
============================  =================================  ==========
:math:`\gamma,\ \chi`         ``gamma``, ``chi``: emission and   rad
                              scattering angle
:math:`r,\ \theta_0`          ``distance_m``,                    m, rad
                              ``axis_angle_rad``
:math:`M_k(\gamma)`           ``moments`` of the emission law    1/sr
:math:`s,\ \rho`              ``before_m``, ``after_m``: path    m
                              before and after the scattering
:math:`P = s + \rho`          ``path_m`` of                      m
                              :func:`turn_at_path`
:math:`v = \ln\tan(\chi/2)`   ``first``, ``cell`` of ``_Ray``    1
============================  =================================  ==========

Method
------
:func:`flash_order1` does steps 4-6 of :mod:`lighthit.directed_flash` for
every OM on its own thread:

4. **Azimuth**: panels in :math:`\gamma` (:func:`emission_panels`), at each
   node the moments of the law over the ring (:func:`azimuth_moments`,
   :func:`ring_nodes`), later joined with the acceptance (:func:`accepted_ring`).
5. **Scattering angle and time**: the integrand :func:`turn_light` up to
   :func:`largest_turn`, and :func:`turn_at_path`, the angle of an arrival time.
6. **Quadrature**: equal cells of :math:`v` (``_scattered_along_ray``); a cell
   that crosses the edge of a time bin is cut there (``_share_cell``).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit, prange

from ._phase_function_numba import phase_density
from .muon.line_light import glass_solid_angle, path_in_water, triangle_sides

if TYPE_CHECKING:
    from ._phase_function_numba import PhaseTable
    from ._ring_light_numba import Clock
    from .emission import EmissionNodes

#: Edges of panels closer than this are one edge, rad.
SAME_EDGE_RAD = 1e-9

#: Panels inside the cone of the glass end at its angle over 4, 16, ...
#: Without them the default nodes lose 1.6 % of order 1 on the axis of a
#: 5 degree beam in water of Fournier--Forand, OM at 20 m.
FORWARD_PANELS = 4

#: Optical depth :math:`\mu_t(L - r)` at which the integral over the scattering
#: angle ends: :math:`e^{-16} = 1.1\cdot10^{-7}` of the light survives it.
LAST_DEPTH = 16.


class FlashReceivers(NamedTuple):
    """The OMs as the source sees them, one entry per OM (J OMs).

    The polar axis is the line from the source to the OM, and azimuths are
    counted from the plane of the axis of the source.
    """

    distance_m: np.ndarray        #: r, (J,), m
    axis_angle_rad: np.ndarray    #: theta_0 between the axis of the source and the line, (J,), rad
    look_along: np.ndarray        #: component of the look of the OM along the line, (J,)
    look_across: np.ndarray       #: component across the line, not negative, (J,)
    look_azimuth_rad: np.ndarray  #: azimuth phi_n of the look, (J,), rad
    acceptance: np.ndarray        #: coefficients of 1, c, c^2, ... in a(c), (K,)
    radius_m: float               #: radius of the glass R, m


class FlashWater(NamedTuple):
    """Water at the wavelength of the flash."""

    scattering_per_m: float    #: mu_s, 1/m
    extinction_per_m: float    #: mu_t, 1/m
    speed_m_per_ns: float      #: group speed v, m/ns


class FlashNodes(NamedTuple):
    """Quadrature of the three angles (step 6)."""

    panel_x: np.ndarray         #: Gauss-Legendre nodes of a panel of gamma on [0, 1], (G,)
    panel_weight: np.ndarray    #: their weights, (G,)
    cell_x: np.ndarray          #: Gauss-Legendre nodes of a cell of the scattering angle on [0, 1], (C,)
    cell_weight: np.ndarray     #: their weights, (C,)
    turn_cells: int             #: cells of the scattering angle
    fewest_azimuths: int        #: azimuths for a broad law
    azimuths_per_width: float   #: azimuths per half-light angle of a narrow law


class RingNodes(NamedTuple):
    """Azimuths of one ring of photon directions (N azimuths)."""

    azimuth_rad: np.ndarray    #: phi_i, (N,), rad
    step_rad: np.ndarray       #: steps with the sum 2 pi, (N,), rad


class FlashOrder1(NamedTuple):
    """Order 1 per emitted photon and per unit of effective area."""

    charge_per_m2: np.ndarray    #: (J,), 1/m^2
    bins_per_m2: np.ndarray      #: in the time bins, (J, B), 1/m^2


@njit(cache=True, nogil=True, parallel=True)
def flash_order1(receivers: FlashReceivers, law: EmissionNodes, water: FlashWater, phase: PhaseTable,
                 clock: Clock, nodes: FlashNodes) -> FlashOrder1:
    """Charge and time bins of every OM, one OM per thread (steps 4-6).

    Parameters
    ----------
    receivers, law, water, phase, clock, nodes
        See the classes; the clock runs from the emission of the flash.

    Returns
    -------
    FlashOrder1

    Example
    -------
    :func:`lighthit.directed_flash.order1_light` prepares the arguments and shows a call.
    """
    count = len(receivers.distance_m)
    charge = np.zeros(count)
    bins = np.zeros((count, clock.bins))
    for j in prange(count):
        # panels of the emission angle gamma
        edges = emission_panels(distance_m=receivers.distance_m[j], axis_angle_rad=receivers.axis_angle_rad[j],
                                law=law, radius_m=receivers.radius_m)
        for panel in range(len(edges) - 1):
            width = edges[panel + 1] - edges[panel]
            for g in range(len(nodes.panel_x)):
                gamma = edges[panel] + width * nodes.panel_x[g]
                moments = azimuth_moments(gamma, receivers, j=j, law=law, nodes=nodes)
                if moments[0] <= 0.:
                    continue
                charge[j] += _scattered_along_ray(bins[j], gamma, moments, j=j, receivers=receivers, water=water,
                                                  phase=phase, clock=clock, nodes=nodes,
                                                  weight=width * nodes.panel_weight[g])
    return FlashOrder1(charge, bins)


@njit(cache=True, nogil=True)
def emission_panels(distance_m: float, axis_angle_rad: float, law: EmissionNodes, radius_m: float) -> np.ndarray:
    r"""Edges of the panels in :math:`\gamma` (step 6), rad.

    They stand at 0 and :math:`\pi`, at the edge of the glass
    :math:`\gamma_R = \arcsin(R/r)`, at its doublings, at its
    :data:`FORWARD_PANELS` divisions by four (the light of a sharp forward
    peak grows as a power of :math:`1/\gamma` there), at the cone
    :math:`\gamma = \theta_0` through the axis of the law with one, two and
    four half-light angles on both sides, and where the ring of azimuths
    touches an edge :math:`\theta_b` of the law, :math:`|\theta_0 \pm \theta_b|`.

    Parameters
    ----------
    distance_m : float
        :math:`r`, m.
    axis_angle_rad : float
        :math:`\theta_0`, rad.
    law : EmissionNodes
        The emission law.
    radius_m : float
        :math:`R < r`, m.

    Returns
    -------
    (E,) array
        Increasing edges from 0 to :math:`\pi`.

    Example
    -------
    An OM on the axis of an isotropic source, :math:`\gamma_R = 30^\circ`,
    half of the light inside 90 degrees:

    >>> from lighthit.emission import emission_nodes
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> law = emission_nodes(HenyeyGreenstein(0.0))
    >>> edges = emission_panels(distance_m=2.0, axis_angle_rad=0.0, law=law, radius_m=1.0)
    >>> np.degrees(edges).round(6).tolist()
    [0.0, 0.117187, 0.46875, 1.875, 7.5, 30.0, 60.0, 90.0, 120.0, 180.0]
    """
    glass = np.arcsin(radius_m / distance_m)
    edges = [0., np.pi, glass]
    doubled = 2. * glass
    while doubled < np.pi:
        edges.append(doubled)
        doubled *= 2.
    for k in range(1, FORWARD_PANELS + 1):
        edges.append(glass / 4.**k)

    # the core of the law
    edges.append(axis_angle_rad)
    for widths in (1., 2., 4.):
        edges.append(abs(axis_angle_rad - widths * law.half_light_rad))
        edges.append(axis_angle_rad + widths * law.half_light_rad)

    # its edges; an angle beyond pi comes back on the other side of the axis
    for k in range(len(law.breaks_rad)):
        edges.append(abs(axis_angle_rad - law.breaks_rad[k]))
        sum_rad = axis_angle_rad + law.breaks_rad[k]
        edges.append(min(sum_rad, 2. * np.pi - sum_rad))

    ordered = np.sort(np.array(edges))
    kept = [0.]
    for k in range(len(ordered)):
        if ordered[k] <= np.pi and ordered[k] - kept[-1] > SAME_EDGE_RAD:
            kept.append(ordered[k])
    return np.array(kept)


@njit(cache=True, nogil=True, inline="always")
def law_density(angle_rad: float, density_per_sr: np.ndarray) -> float:
    """The law between two of its nodes, 1/sr.

    Example
    -------
    >>> round(law_density(0.75 * np.pi, np.array([0.0, 2.0, 1.0])), 12)
    1.5
    """
    last = len(density_per_sr) - 1
    position = angle_rad / np.pi * last
    node = min(int(position), last - 1)
    return density_per_sr[node] + (position - node) * (density_per_sr[node + 1] - density_per_sr[node])


@njit(cache=True, nogil=True)
def azimuth_moments(gamma: float, receivers: FlashReceivers, j: int, law: EmissionNodes,
                    nodes: FlashNodes) -> np.ndarray:
    r"""Moments :math:`M_k(\gamma) = \int_0^{2\pi} f(\theta)\cos^k(\varphi - \varphi_n)\,d\varphi` (step 4).

    :math:`\cos\theta = \cos\gamma\cos\theta_0 + \sin\gamma\sin\theta_0\cos\varphi`.
    Equal steps in :math:`\varphi` integrate a smooth periodic function with an
    error below any power of the step. A ring that crosses an edge
    :math:`\theta_b` of the law is cut there, at
    :math:`\cos\varphi_b = (\cos\theta_b - \cos\gamma\cos\theta_0)/(\sin\gamma\sin\theta_0)`,
    and each arc has its own Gauss nodes (:func:`ring_nodes`).

    Parameters
    ----------
    gamma : float
        Angle of the photons to the line from the source to the OM, rad.
    receivers, j, law, nodes
        The OMs, the index of the OM, the law and the quadrature.

    Returns
    -------
    (K,) array
        :math:`M_k`, 1/sr, :math:`k` up to the degree of the acceptance.

    Example
    -------
    The isotropic law, :math:`f = 1/4\pi`: :math:`M_0 = 1/2`, :math:`M_1 = 0`, :math:`M_2 = 1/4`.

    >>> from lighthit.directed_flash import flash_nodes
    >>> from lighthit.emission import emission_nodes
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> one = np.ones(1)
    >>> om = FlashReceivers(distance_m=one, axis_angle_rad=one, look_along=one, look_across=one,
    ...                     look_azimuth_rad=one, acceptance=np.ones(3), radius_m=0.2)
    >>> azimuth_moments(0.7, om, j=0, law=emission_nodes(HenyeyGreenstein(0.0)),
    ...                 nodes=flash_nodes()).round(12) + 0.0
    array([0.5 , 0.  , 0.25])
    """
    moments = np.zeros(len(receivers.acceptance))
    along = np.cos(gamma) * np.cos(receivers.axis_angle_rad[j])
    across = np.sin(gamma) * np.sin(receivers.axis_angle_rad[j])

    ring = ring_nodes(along, across, law=law, nodes=nodes)
    for i in range(len(ring.azimuth_rad)):
        cosine = min(1., max(-1., along + across * np.cos(ring.azimuth_rad[i])))
        value = law_density(np.arccos(cosine), law.density_per_sr) * ring.step_rad[i]
        to_look = np.cos(ring.azimuth_rad[i] - receivers.look_azimuth_rad[j])
        for k in range(len(moments)):
            moments[k] += value
            value *= to_look
    return moments


@njit(cache=True, nogil=True)
def ring_nodes(along: float, across: float, law: EmissionNodes, nodes: FlashNodes) -> RingNodes:
    r"""Azimuths of one ring of photon directions and their steps (step 4).

    Parameters
    ----------
    along, across : float
        :math:`\cos\gamma\cos\theta_0` and :math:`\sin\gamma\sin\theta_0`.
    law, nodes
        The law and the quadrature.

    Returns
    -------
    RingNodes

    Example
    -------
    The matte diffuser seen from the side, :math:`\theta_0 = \gamma = 90^\circ`,
    lights the half :math:`|\varphi| < 90^\circ` of the ring:

    >>> from lighthit.directed_flash import flash_nodes
    >>> from lighthit.emission import LambertianEmission, emission_nodes
    >>> ring = ring_nodes(0.0, 1.0, law=emission_nodes(LambertianEmission()), nodes=flash_nodes())
    >>> cosine = np.cos(ring.azimuth_rad)
    >>> lit = cosine > 0
    >>> round(float(ring.step_rad[lit].sum() / np.pi), 12), round(float((ring.step_rad * cosine)[lit].sum()), 12)
    (1.0, 2.0)
    """
    # a narrow law needs steps shorter than its width on the ring
    ring_width = np.sqrt(abs(across)) / law.half_light_rad
    azimuths = max(nodes.fewest_azimuths, int(np.ceil(2. * np.pi * nodes.azimuths_per_width * ring_width)))

    crossings = []
    for k in range(len(law.breaks_rad)):
        above = np.cos(law.breaks_rad[k]) - along
        if abs(above) < abs(across):
            crossings.append(np.arccos(above / across))
            crossings.append(2. * np.pi - np.arccos(above / across))
    if len(crossings) == 0:
        step = 2. * np.pi / azimuths
        return RingNodes(azimuth_rad=(np.arange(azimuths) + .5) * step, step_rad=np.full(azimuths, step))

    # arcs from one crossing to the next, the last one through 2 pi
    ordered = np.sort(np.array(crossings))
    order = len(nodes.panel_x)
    azimuth_rad = []
    step_rad = []
    for k in range(len(ordered)):
        start = ordered[k]
        end = ordered[k + 1] if k + 1 < len(ordered) else ordered[0] + 2. * np.pi
        panels = int(np.ceil((end - start) / (2. * np.pi) * azimuths / order))
        width = (end - start) / max(panels, 1)
        for panel in range(panels):
            for i in range(order):
                azimuth_rad.append(start + (panel + nodes.panel_x[i]) * width)
                step_rad.append(nodes.panel_weight[i] * width)
    return RingNodes(azimuth_rad=np.array(azimuth_rad), step_rad=np.array(step_rad))


@njit(cache=True, nogil=True, inline="always")
def accepted_ring(moments: np.ndarray, acceptance: np.ndarray, along: float, across: float) -> float:
    r"""Ring of azimuths weighted with the acceptance (step 4).

    .. math::
        \int f\,a(u - w\cos(\varphi - \varphi_n))\,d\varphi
        = \sum_k a_k \sum_{i \le k} \binom{k}{i} u^{k - i} (-w)^i M_i .

    Parameters
    ----------
    moments : (K,) array
        :math:`M_i`, 1/sr.
    acceptance : (K,) array
        :math:`a_k`.
    along, across : float
        :math:`u = \cos\alpha\,n_\parallel` and :math:`w = \sin\alpha\,n_\perp`.

    Returns
    -------
    float
        1/sr.

    Example
    -------
    :math:`a = c^2`, :math:`M = (1, 0, 1/2)`: :math:`u^2 + w^2/2`.

    >>> accepted_ring(np.array([1., 0., .5]), np.array([0., 0., 1.]), along=.5, across=1.)
    0.75
    """
    total = 0.
    for k in range(len(acceptance)):
        binomial = 1.
        power = 0.
        for i in range(k + 1):
            power += binomial * along**(k - i) * (-across)**i * moments[i]
            binomial *= (k - i) / (i + 1)
        total += acceptance[k] * power
    return total


@njit(cache=True, nogil=True)
def turn_at_path(gamma: float, distance_m: float, path_m: float) -> float:
    r"""Scattering angle of a ray after which the whole path is :math:`P` (step 5), rad.

    The two sides with the sum :math:`P` follow from the cosine rule,

    .. math::
        s = \frac{P^2 - r^2}{2(P - r\cos\gamma)}, \qquad
        \tan\chi = \frac{r\sin\gamma}{r\cos\gamma - s} .

    Parameters
    ----------
    gamma : float
        Angle of the ray to the line from the source to the OM, rad.
    distance_m, path_m : float
        :math:`r` and :math:`P = s + \rho \ge r`, m.

    Returns
    -------
    float
        :math:`\chi`, from :math:`\gamma` at :math:`P = r` to :math:`\pi`.

    Example
    -------
    A ray across the line with :math:`P = 2r`: the sides are :math:`3r/4` and :math:`5r/4`:

    >>> chi = turn_at_path(np.pi / 2, distance_m=2.0, path_m=4.0)
    >>> round(float(np.sin(chi)), 12), round(float(np.cos(chi)), 12)
    (0.8, -0.6)
    """
    before_m = .5 * (path_m**2 - distance_m**2) / (path_m - distance_m * np.cos(gamma))
    return np.arctan2(distance_m * np.sin(gamma), distance_m * np.cos(gamma) - before_m)


@njit(cache=True, nogil=True)
def largest_turn(gamma: float, distance_m: float, radius_m: float, extinction_per_m: float) -> float:
    r"""Largest scattering angle of a ray (step 5), rad.

    A ray inside the cone of the glass can scatter only before it enters:
    :math:`\sin\chi_{max} = (r/R)\sin\gamma`. Every other ray is followed to
    the path :math:`P = r +` :data:`LAST_DEPTH` :math:`/\mu_t`.

    Parameters
    ----------
    gamma : float
        Angle of the ray to the line from the source to the OM, rad.
    distance_m, radius_m : float
        :math:`r` and :math:`R`, m.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.

    Returns
    -------
    float
        :math:`\chi_{max}`.

    Example
    -------
    A ray that meets the glass at 45 degrees to its normal:

    >>> gamma = np.arcsin(0.1 * np.sin(np.pi / 4))
    >>> chi = largest_turn(gamma, distance_m=2.0, radius_m=0.2, extinction_per_m=0.05)
    >>> round(float(np.degrees(chi)), 9)
    45.0
    """
    impact = distance_m * np.sin(gamma) / radius_m
    if gamma < .5 * np.pi and impact < 1.:
        return np.arcsin(impact)
    return turn_at_path(gamma, distance_m=distance_m, path_m=distance_m + LAST_DEPTH / extinction_per_m)


@njit(cache=True, nogil=True, inline="always")
def turn_light(chi: float, gamma: float, moments: np.ndarray, j: int, receivers: FlashReceivers,
               water: FlashWater, phase: PhaseTable) -> float:
    r"""The integrand :math:`p\,e^{-\mu_t L}\kappa\int f a\,d\varphi` of step 5 at the angle :math:`\chi`, 1/sr^2.

    Example
    -------
    :func:`lighthit.directed_flash.order1_light` shows a call.
    """
    alpha = chi - gamma
    sides = triangle_sides(r_m=receivers.distance_m[j], sin_gamma=np.sin(gamma), sin_alpha=np.sin(alpha),
                           sin_chi=np.sin(chi))
    # at the end of a ray that meets the glass rounding can put the point inside
    after_m = max(receivers.radius_m, sides.after_m)
    path_m = path_in_water(sides.before_m, after_m, receivers.radius_m)
    ring = accepted_ring(moments, receivers.acceptance, along=np.cos(alpha) * receivers.look_along[j],
                         across=np.sin(alpha) * receivers.look_across[j])
    return (phase_density(2. * np.sin(.5 * chi)**2, phase) * np.exp(-water.extinction_per_m * path_m)
            * glass_solid_angle(after_m, receivers.radius_m) * ring)


class _Ray(NamedTuple):
    """The rays at one gamma: their cells in v and the clock of one OM."""

    gamma: float          #: rad
    distance_m: float     #: r, m
    first: float          #: v of the first cell
    cell: float           #: length of a cell in v
    shift_m: float        #: path in the water minus s + rho, -2R/3, m
    speed_m_per_ns: float
    zero_ns: float        #: first bin edge from the emission of the flash, ns


@njit(cache=True, nogil=True)
def _scattered_along_ray(bins, gamma, moments, j, receivers, water, phase, clock, nodes, weight):
    r"""Add the light of the rays at one :math:`\gamma`; returns their charge.

    The variable is :math:`v = \ln\tan(\chi/2)`, :math:`d\chi = \sin\chi\,dv`:
    logarithmic in the forward peak and, near :math:`\chi = \pi`, in the path.
    """
    distance_m = receivers.distance_m[j]
    turn = largest_turn(gamma, distance_m=distance_m, radius_m=receivers.radius_m,
                        extinction_per_m=water.extinction_per_m)
    first = np.log(np.tan(.5 * gamma))
    cell = (np.log(np.tan(.5 * turn)) - first) / nodes.turn_cells
    scale = weight * water.scattering_per_m / distance_m * cell
    ray = _Ray(gamma=gamma, distance_m=distance_m, first=first, cell=cell,
               shift_m=path_in_water(0., 0., receivers.radius_m), speed_m_per_ns=water.speed_m_per_ns,
               zero_ns=clock.origin_ns[j] + clock.first_edge_ns)

    charge = 0.
    start_ns = _arrival_ns(ray, 0)
    for i in range(nodes.turn_cells):
        # the integral over the cell, and the slope of the integrand from its outer nodes
        light = 0.
        for c in range(len(nodes.cell_x)):
            chi = 2. * np.arctan(np.exp(first + (i + nodes.cell_x[c]) * cell))
            density = np.sin(chi) * turn_light(chi, gamma, moments, j=j, receivers=receivers, water=water, phase=phase)
            light += nodes.cell_weight[c] * density
            if c == 0:
                first_density = density
        if light == 0.:
            start_ns = _arrival_ns(ray, i + 1)
            continue
        slope = (density - first_density) / (nodes.cell_x[-1] - nodes.cell_x[0]) / light

        # its light in the bins
        end_ns = _arrival_ns(ray, i + 1)
        _share_cell(bins, scale * light, slope, ray, i=i, start_ns=start_ns, end_ns=end_ns,
                    bin_width_ns=clock.bin_width_ns)
        charge += scale * light
        start_ns = end_ns
    return charge


@njit(cache=True, nogil=True, inline="always")
def _arrival_ns(ray, i):
    """Arrival of the light at the start of cell ``i``, from the first bin edge, ns."""
    chi = 2. * np.arctan(np.exp(ray.first + i * ray.cell))
    sides = triangle_sides(r_m=ray.distance_m, sin_gamma=np.sin(ray.gamma), sin_alpha=np.sin(chi - ray.gamma),
                           sin_chi=np.sin(chi))
    return (sides.before_m + sides.after_m + ray.shift_m) / ray.speed_m_per_ns - ray.zero_ns


@njit(cache=True, nogil=True, inline="always")
def _share_cell(bins, light, slope, ray, i, start_ns, end_ns, bin_width_ns):
    r"""Share the light of cell ``i`` over the bins between its two ends.

    The density in the cell is linear, :math:`1 + b(x - 1/2)` at the fraction
    :math:`x` of its length, so the share before :math:`x` is
    :math:`x - b\,x(1 - x)/2`.
    """
    first_bin = int(np.floor(start_ns / bin_width_ns))
    last_bin = int(np.floor(end_ns / bin_width_ns))
    shared = 0.
    for column in range(first_bin, min(last_bin, len(bins) - 1) + 1):
        # share of the cell that arrives before the end of the bin
        before = 1.
        if column < last_bin:
            path_m = ((column + 1) * bin_width_ns + ray.zero_ns) * ray.speed_m_per_ns - ray.shift_m
            chi = turn_at_path(ray.gamma, distance_m=ray.distance_m, path_m=max(path_m, ray.distance_m))
            x = min(1., max(0., (np.log(np.tan(.5 * chi)) - ray.first) / ray.cell - i))
            before = x - .5 * slope * x * (1. - x)
        if column >= 0:
            bins[column] += light * (before - shared)
        shared = before
