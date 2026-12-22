r"""Order 1 of a muon's own Cherenkov light as a luminous line.

Why
---
The atlas of order 1 (:mod:`lighthit.muon.track_first_atlas`) begins at an
impact of 3 m and ends at a finite distance along the track. Ray by ray
through the glass tables, the passes closer than 3 m take half a second per
optical module (OM), most of the time of a muon along a string. The muon is a uniform straight line whose
photons leave at one angle. For such a source order 1 is a smooth integral
over three angles and needs no tables. The line of the delta electrons
(:mod:`lighthit.muon.halo_line`) is the same integral over a broad angular
distribution; here the distribution is a sharp cone, and the variables follow
the cone.

Notation
--------
=============================  =============================================  =========
symbol                         name in the code                               unit
=============================  =============================================  =========
:math:`\hat a`                 ``axis``, direction of the track               1
:math:`\rho_\perp`             ``across_m``, from the track to the OM         m
:math:`z_{OM}`                 coordinate of the OM along the track           m
:math:`\hat e,\ \theta`        direction from a point of the track to the     1, rad
                               OM and its angle to :math:`\hat a`
:math:`r`                      distance from the point to the OM,             m
                               :math:`\rho_\perp/\sin\theta`
:math:`\hat v,\ \theta_C`      direction of the photon, its angle to          1, rad
                               :math:`\hat a`
:math:`\psi`                   azimuth of :math:`\hat v` around               rad
                               :math:`\hat a` from the OM
:math:`\gamma`                 angle between :math:`\hat v` and               rad
                               :math:`\hat e` at the source
:math:`\alpha`                 angle at the OM between the source and the     rad
                               scattering point
:math:`\chi`                   scattering angle, :math:`\gamma + \alpha`      rad
:math:`\varphi`                azimuth of :math:`\hat e` around               rad
                               :math:`\hat v`
:math:`s,\ \rho`               path before and after the scattering           m
:math:`N'_b(z)`                ``photons_per_m``, photons per metre in band   1/m
                               :math:`b` times the spectral efficiency of
                               the OM
:math:`\mu_{s,b},\ \mu_{t,b}`  ``mus``, ``mut``, scattering and extinction    1/m
:math:`v_b`                    ``speed``, group speed                         m/ns
:math:`A,\ a(c)`               ``area_m2``, ``acceptance``: area and          m\ :sup:`2`, 1
                               angular acceptance of the OM
:math:`R`                      radius of the glass                            m
:math:`g`                      asymmetry of the Henyey-Greenstein phase       1
                               function :math:`p`
=============================  =============================================  =========

Method
------
1. **Rays.** In the triangle source - scattering point - OM

   .. math::
       s = r\frac{\sin\alpha}{\sin\chi}, \qquad
       \rho = r\frac{\sin\gamma}{\sin\chi}, \qquad
       \frac{ds}{\rho^2} = \frac{d\alpha}{r\sin\gamma}.

   With :math:`dz/r = d\eta`,
   :math:`\eta = \operatorname{arsinh}((z - z_{OM})/\rho_\perp)`, the order 1
   of the track is

   .. math::
       Q_1 = A\sum_b \mu_{s,b}\int d\eta \int_0^{2\pi}\frac{d\psi}{2\pi}\,
             \frac{N'_b(z)}{\sin\gamma}
             \int_0^{\pi-\gamma} d\alpha\; p(\cos\chi)\,
             e^{-\mu_{t,b}L}\,\kappa(\rho)\,a(c) ,

   read at the time :math:`t = t(z) + L/v_b`, :math:`t(z)` the clock of the
   muon. The path :math:`L` and the glass factor :math:`\kappa` are those of
   :mod:`lighthit.muon.line_light`. The photon that flies straight at the OM,
   :math:`\gamma = 0`, makes it singular.
2. **Angles around the photon.** At a fixed photon the direction
   :math:`\hat e` covers the sphere once, and

   .. math::
       d\eta\,d\psi = \frac{d\theta\,d\psi}{\sin\theta}
       = \frac{\sin\gamma\,d\gamma\,d\varphi}{\sin^2\theta} .

   The factor :math:`\sin\gamma` cancels the singularity. The new pole,
   :math:`\theta = 0` or :math:`\pi`, is the far track seen along itself.
3. **Two charts.** The weight
   :math:`w = \sin^2\theta/(\sin^2\theta + \sin^2\gamma)` splits the integral:
   :math:`w` goes to the angles of step 2, :math:`1 - w` to
   :math:`(\eta, \psi)` of step 1. Both integrands stay bounded
   (:func:`cone_nodes`).
4. **Quadrature.** :math:`p(\cos\chi)\sin\chi\,d\chi = du/2\pi` with the
   cumulative phase function :math:`u` removes the forward peak, as in
   :meth:`lighthit.phase_functions.PhaseFunction.angle_of_share`. Gauss-Legendre
   nodes in :math:`u` and :math:`(\gamma - \alpha)/\chi`, equal steps in
   :math:`\varphi`, :math:`\eta` and :math:`\psi`, the rows of :math:`\varphi` and
   :math:`\eta` shifted against each other, so that the end of a piece cuts
   them one by one. The nodes of a band depend
   on :math:`\theta_C` only and serve all OMs: a node is a point of the track
   at :math:`z = z_{OM} - \rho_\perp\cot\theta`, and it counts if a piece of
   the track shines there.

Approximations
--------------
The pieces seen by one OM lie on one straight line, the nearest piece
prolonged (:func:`tracks_at_oms`), and share the cone of :math:`\beta = 1`.
:func:`on_line` refuses the pieces for which this is not good enough. The
measured error is in ``docs/muon-primary-transport.md``, "The cone as a line".
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np

from ._cone_line_numba import ConeBand, ConeNodes, TracksAtOMs, add_band
from .line_light import LineOptics, LineOrder1, triangle_sides

if TYPE_CHECKING:
    from ..phase_functions import PhaseFunction
    from ..sources import SpectralLightElements
    from .secondary_first import SecondaryReceivers

__all__ = ["ConeNodes", "TracksAtOMs", "on_line", "cone_line_order1", "cone_nodes", "nodes_around_the_photon",
           "nodes_along_the_line", "tracks_at_oms"]

# Nodes around the photon (step 2). With these nodes the line agrees with the
# rays through the glass tables within 2 % at 6-50 m from the track
# (docs/muon-primary-transport.md, "The cone as a line"); half of every step
# changes the light at 0.5-30 m by at most 1.1 %.

#: Nodes in the cumulative phase function :math:`u`.
PHASE_NODES = 40

#: Nodes in :math:`(\gamma - \alpha)/\chi`.
PATH_NODES = 32

#: Azimuths :math:`\varphi` of the OM around the photon.
AZIMUTH_NODES = 24

# Nodes along the line (step 1). In the synthetic water this chart holds 20 % of
# the light at 1 m from the track and 6 % at 30 m; half of every step changes the
# light by less than 0.03 %.

#: Step of :math:`\eta`.
LINE_STEP = .125

#: The nodes along the line end at this :math:`|\eta|`, a distance of
#: :math:`\rho_\perp\cosh 8 = 1490\,\rho_\perp`.
LINE_END = 8.

#: Azimuths :math:`\psi` of the photon around the track.
RING_NODES = 32

#: Nodes in the part of :math:`u` that leads to the OM.
LINE_PHASE_NODES = 16

# Pieces that the line may answer (:func:`on_line`)

#: Smallest distance of an OM from the line, m; closer the glass is not small:
#: at 0.25-0.3 m the line is 4 to 12 % below the rays.
MIN_DISTANCE_M = .5

#: Largest change of the Cherenkov angle from that of a muon with the speed of
#: light, rad; it changes the light by at most 1.3 %.
MAX_CONE_SHIFT_RAD = 1e-2

#: Largest angle between a piece and the nearest one, degrees. A muon bends where
#: it stops, and there the line points past the track: with a limit of 60 degrees
#: order 1 of muons of 13-20 GeV was off by -11 to +6 %, by 0.18 of the Poisson
#: error of an OM; with 1 degree the line adds no error to that of the rays
#: (docs/muon-primary-transport.md, "The cone as a line").
MAX_BEND_DEG = 1.


class _UnitGauss(NamedTuple):
    """Gauss-Legendre nodes on (0, 1)."""

    nodes: np.ndarray
    weights: np.ndarray


class _Triangles(NamedTuple):
    """Nodes of one chart before they are brought to the columns of :class:`ConeNodes`, arrays of one shape."""

    sin_theta: np.ndarray    #: of the angle between the track and the direction to the OM
    cos_theta: np.ndarray
    photon: np.ndarray       #: direction of the photon, components first, (3, ...)
    gamma: np.ndarray        #: rad
    chi: np.ndarray          #: rad
    weight: np.ndarray       #: weight of the node


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def cone_line_order1(tracks: Sequence[SpectralLightElements], receivers: SecondaryReceivers, optics: LineOptics,
                     *, refine: int = 1) -> LineOrder1:
    r"""Order 1 of a track at every OM (steps 1-4).

    Parameters
    ----------
    tracks : sequence of lighthit.sources.SpectralLightElements
        Per OM the pieces that shine on it (:func:`on_line`).
    receivers : lighthit.muon.secondary_first.SecondaryReceivers
        The J OMs, one per entry of ``tracks``.
    optics : lighthit.muon.line_light.LineOptics
        Water, spectrum, acceptance and time bins.
    refine : int
        Divides the steps of all integrals (convergence check).

    Returns
    -------
    lighthit.muon.line_light.LineOrder1

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.secondary_first import secondary_receivers
    >>> from lighthit.muon.universal_primary import _example_inputs
    >>> muon = _example_inputs()[1]
    >>> kernel = example_kernel([[2., 0., 25.], [20., 0., 25.]])
    >>> receivers = secondary_receivers(kernel, np.arange(2), np.zeros(2))
    >>> light = cone_line_order1([muon, muon], receivers, LineOptics.of(kernel))
    >>> bool(light.charge_pe[0] > light.charge_pe[1] > 0.), light.bins_pe.shape
    (True, (2, 99))
    """
    light = LineOrder1(charge_pe=np.zeros(len(tracks)), bins_pe=np.zeros((len(tracks), len(optics.edges_ns) - 1)))
    if len(tracks) == 0:
        return light

    # the pieces of every OM on one straight line
    lines = tracks_at_oms(tracks, receivers)

    # steps 1-4 band by band: one set of nodes serves all OMs
    tables = optics.tables
    for b, phase_index in enumerate(tables["phase_index"]):
        if phase_index <= 1.:
            continue
        nodes = cone_nodes(np.arccos(1. / phase_index), optics.phase_function, refine)
        band = ConeBand(s0w=float(tables["s0w"][b]), s2w=float(tables["s2w"][b]), mus_per_m=float(tables["mus"][b]),
                        mut_per_m=float(tables["mut"][b]), speed_m_per_ns=float(tables["speed"][b]))
        add_band(light, tracks=lines, nodes=nodes, receivers=optics.receivers(receivers), band=band,
                 clock=optics.clock(receivers))
    return light


def on_line(pieces: SpectralLightElements, position_m: np.ndarray, phase_index: np.ndarray) -> np.ndarray:
    r"""Pieces of the track that the line may answer at one OM.

    No piece if the OM is closer than ``MIN_DISTANCE_M`` to the nearest piece
    or to its prolongation: there the glass is not small. Otherwise the pieces
    whose cone differs from that of :math:`\beta = 1` by at most
    ``MAX_CONE_SHIFT_RAD`` at every wavelength and whose direction is within
    ``MAX_BEND_DEG`` of the nearest piece.

    Parameters
    ----------
    pieces : lighthit.sources.SpectralLightElements
        The N straight pieces of the track.
    position_m : (3,) array
        The OM, m.
    phase_index : (B,) array
        Phase index of the bands.

    Returns
    -------
    (N,) bool array

    Example
    -------
    The OM at 2 m, the OM at 0.3 m, a slow muon:

    >>> from dataclasses import replace
    >>> from lighthit.muon.universal_primary import _example_inputs
    >>> muon = _example_inputs()[1]
    >>> index = np.array([1.35])
    >>> on_line(muon, np.array([2., 0., 25.]), index).tolist()
    [True]
    >>> on_line(muon, np.array([.3, 0., 25.]), index).tolist()
    [False]
    >>> on_line(replace(muon, beta=np.array([.95])), np.array([2., 0., 25.]), index).tolist()
    [False]
    """
    # distance of the OM from the line of the nearest piece
    nearest = _nearest(pieces, position_m)
    axis = pieces.direction[nearest]
    offset = position_m - pieces.start_m[nearest]
    if np.linalg.norm(offset - (offset @ axis) * axis) < MIN_DISTANCE_M:
        return np.zeros(len(pieces), bool)

    # the cone of every piece against the cone of beta = 1; a closed cone counts as angle 0
    cosine = np.minimum(1. / (pieces.beta[:, None] * phase_index), 1.)
    shift_rad = np.abs(np.arccos(cosine) - np.arccos(1. / phase_index)).max(axis=1)
    straight = pieces.direction @ axis >= np.cos(np.radians(MAX_BEND_DEG))
    return (shift_rad <= MAX_CONE_SHIFT_RAD) & straight


def _nearest(pieces, position_m):
    """Index of the piece nearest to the OM."""
    along_m = np.einsum("ij,ij->i", position_m - pieces.start_m, pieces.direction)
    inside_m = np.clip(along_m, 0., pieces.length_m)
    points_m = pieces.start_m + inside_m[:, None] * pieces.direction
    return int(np.argmin(np.linalg.norm(points_m - position_m, axis=1)))


# ---------------------------------------------------------------------------
# The pieces on the line of an OM
# ---------------------------------------------------------------------------

def tracks_at_oms(tracks: Sequence[SpectralLightElements], receivers: SecondaryReceivers) -> TracksAtOMs:
    r"""The nearest piece of every OM prolonged to a line, and all its pieces projected on it.

    The frame of an OM is :math:`(\hat s, \hat a\times\hat s, \hat a)` with
    :math:`\hat a` along the nearest piece and :math:`\hat s` from the line to
    the OM.

    Parameters
    ----------
    tracks : sequence of lighthit.sources.SpectralLightElements
        Per OM its pieces.
    receivers : lighthit.muon.secondary_first.SecondaryReceivers
        The OMs.

    Returns
    -------
    TracksAtOMs

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.secondary_first import secondary_receivers
    >>> from lighthit.muon.universal_primary import _example_inputs
    >>> muon = _example_inputs()[1]
    >>> receivers = secondary_receivers(example_kernel([[2., 0., 25.]]), np.arange(1), np.zeros(1))
    >>> lines = tracks_at_oms([muon], receivers)
    >>> lines.across_m.tolist(), lines.first.tolist(), bool(np.isclose(lines.high_m - lines.low_m, muon.length_m)[0])
    ([2.0], [0, 1], True)
    """
    across_m = []
    looks = []
    columns = []
    for j, pieces in enumerate(tracks):
        # the line and the frame of the OM
        position_m = receivers.positions_m[j]
        nearest = _nearest(pieces, position_m)
        axis = pieces.direction[nearest]
        offset = position_m - pieces.start_m[nearest]
        side = offset - (offset @ axis) * axis
        distance_m = np.linalg.norm(side)
        side = side / distance_m
        frame = np.stack((side, np.cross(axis, side), axis))
        across_m.append(distance_m)
        looks.append(frame @ receivers.looks[j])

        # the pieces projected on the line, in its order
        low_m = (pieces.start_m - position_m) @ axis
        length_m = pieces.length_m * (pieces.direction @ axis)
        piece = np.stack((low_m, low_m + length_m, pieces.coefficient0 / length_m, pieces.coefficient2 / length_m,
                          pieces.start_ns - receivers.origins_ns[j], (pieces.end_ns - pieces.start_ns) / length_m))
        columns.append(piece[:, np.argsort(low_m, kind="stable")])

    first = np.cumsum([0, *(len(pieces) for pieces in tracks)])
    low_m, high_m, c0_per_m, c2_per_m, start_ns, pace_ns_per_m = np.concatenate(columns, axis=1)
    return TracksAtOMs(across_m=np.array(across_m), look=np.array(looks), first=first, low_m=low_m, high_m=high_m,
                       c0_per_m=c0_per_m, c2_per_m=c2_per_m, start_ns=start_ns, pace_ns_per_m=pace_ns_per_m)


# ---------------------------------------------------------------------------
# The nodes (steps 1-4)
# ---------------------------------------------------------------------------

def cone_nodes(cone_rad: float, phase: PhaseFunction, refine: int = 1) -> ConeNodes:
    r"""Nodes and weights of the two charts together (steps 1-4).

    Parameters
    ----------
    cone_rad : float
        :math:`\theta_C`, rad.
    phase : lighthit.phase_functions.PhaseFunction
    refine : int
        Divides the steps of all integrals (convergence check).

    Returns
    -------
    ConeNodes

    Example
    -------
    Isotropic scattering of a track without extinction, the OM at 1 m: the
    rays give :math:`\int d\eta\,d\psi\,(\pi - \gamma)/\sin\gamma/(8\pi^2)`,

    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> nodes = cone_nodes(np.arccos(.75), HenyeyGreenstein(0.))
    >>> near = nodes.distance < 20.
    >>> end = np.arccosh(20.)
    >>> middles = (np.arange(4000) + .5) / 4000
    >>> eta, psi = np.meshgrid(end * (2. * middles - 1.), np.pi * middles, indexing="ij")
    >>> cos_gamma = .75 * -np.tanh(eta) + np.sqrt(1. - .75**2) / np.cosh(eta) * np.cos(psi)
    >>> gamma = np.arccos(np.clip(cos_gamma, -1., 1.))
    >>> rays = 2. * end * 2. * np.pi * np.mean((np.pi - gamma) / np.sin(gamma)) / (8. * np.pi**2)
    >>> bool(abs(nodes.weight[near].sum() / rays - 1.) < .02)
    True
    """
    around = nodes_around_the_photon(cone_rad, phase, refine)
    along = nodes_along_the_line(cone_rad, phase, refine)
    columns = {name: np.concatenate((getattr(around, name), getattr(along, name))) for name in ConeNodes._fields}
    return ConeNodes(**columns)


def nodes_around_the_photon(cone_rad: float, phase: PhaseFunction, refine: int = 1) -> ConeNodes:
    r"""Nodes in :math:`u, x = (\gamma - \alpha)/\chi, \varphi`: the part :math:`w` of the integral (step 2).

    With :math:`p\sin\chi\,d\chi = du/2\pi` and
    :math:`d\gamma\,d\alpha = \tfrac{\chi}{2}\,d\chi\,dx` the weight of a node is

    .. math::
        \frac{w_u w_x}{N_\varphi}\,\frac{\chi}{4\pi\sin\chi}\,
        \frac{1}{\sin^2\theta + \sin^2\gamma} .

    Parameters
    ----------
    cone_rad, phase, refine
        As in :func:`cone_nodes`.

    Returns
    -------
    ConeNodes

    Example
    -------
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> bool(np.all(nodes_around_the_photon(np.arccos(.75), HenyeyGreenstein(.9)).weight > 0.))
    True
    """
    # nodes of the three integrals, the rows of phi shifted against each other
    u, u_weight = _unit_gauss(PHASE_NODES * refine)
    x, x_weight = np.polynomial.legendre.leggauss(PATH_NODES * refine)
    phi = equal_azimuths(AZIMUTH_NODES * refine)
    shift = row_shifts(len(u), len(x)) * (phi[1] - phi[0])
    chi, x, phi = np.meshgrid(phase.angle_of_share(u), x, phi, indexing="ij")
    phi = phi + shift[:, :, None]
    gamma = .5 * chi * (1. + x)

    # direction to the OM: at gamma from the photon (sin, 0, cos), at the azimuth phi around it
    sin_cone = np.sin(cone_rad)
    cos_cone = np.cos(cone_rad)
    sideways = np.sin(gamma) * np.cos(phi)
    to_om_x = sin_cone * np.cos(gamma) + cos_cone * sideways
    to_om_y = np.sin(gamma) * np.sin(phi)
    cos_theta = cos_cone * np.cos(gamma) - sin_cone * sideways
    sin_theta = np.hypot(to_om_x, to_om_y)

    # the same photon in the frame where the OM has the azimuth zero
    photon = np.stack((sin_cone * to_om_x / sin_theta, -sin_cone * to_om_y / sin_theta,
                       np.full_like(sin_theta, cos_cone)))

    measure = u_weight[:, None, None] * x_weight[:, None] / phi.shape[2] * .5 * chi / (2. * np.pi * np.sin(chi))
    weight = measure / (sin_theta**2 + np.sin(gamma)**2)
    return _columns(_Triangles(sin_theta=sin_theta, cos_theta=cos_theta, photon=photon, gamma=gamma, chi=chi,
                               weight=weight))


def nodes_along_the_line(cone_rad: float, phase: PhaseFunction, refine: int = 1) -> ConeNodes:
    r"""Nodes in :math:`\eta, \psi, u`: the part :math:`1 - w` of the integral (step 1).

    Only scattering angles above :math:`\gamma` lead to the OM, that is the
    shares :math:`u < u(\gamma)`. The weight of a node is

    .. math::
        \frac{\Delta\eta\, w_u\, u(\gamma)}{N_\psi}\,\frac{1}{2\pi\sin\chi}\,
        \frac{\sin\gamma}{\sin^2\theta + \sin^2\gamma} .

    Parameters
    ----------
    cone_rad, phase, refine
        As in :func:`cone_nodes`.

    Returns
    -------
    ConeNodes

    Example
    -------
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> bool(np.all(nodes_along_the_line(np.arccos(.75), HenyeyGreenstein(.9)).weight >= 0.))
    True
    """
    # nodes of the three integrals, the rows of eta shifted against each other
    cells = int(np.ceil(2. * LINE_END / LINE_STEP)) * refine
    eta = LINE_END * (2. * (np.arange(cells) + .5) / cells - 1.)
    psi = equal_azimuths(RING_NODES * refine)
    share, u_weight = _unit_gauss(LINE_PHASE_NODES * refine)
    shift = row_shifts(len(psi), len(share)) * (eta[1] - eta[0])
    eta, psi, share = np.meshgrid(eta, psi, share, indexing="ij")
    eta = eta + shift

    # the photon, the direction (sin, 0, cos) to the OM and the angle between them
    sin_theta = 1. / np.cosh(eta)
    cos_theta = -np.tanh(eta)
    photon = np.stack((np.sin(cone_rad) * np.cos(psi), np.sin(cone_rad) * np.sin(psi),
                       np.full_like(psi, np.cos(cone_rad))))
    gamma = np.arccos(np.clip(photon[0] * sin_theta + photon[2] * cos_theta, -1., 1.))

    # the scattering angles above gamma
    largest = phase.share_beyond(gamma)
    chi = phase.angle_of_share(largest * share)

    measure = 2. * LINE_END / cells / psi.shape[1] * u_weight * largest / (2. * np.pi * np.sin(chi))
    weight = measure * np.sin(gamma) / (sin_theta**2 + np.sin(gamma)**2)
    return _columns(_Triangles(sin_theta=sin_theta, cos_theta=cos_theta, photon=photon, gamma=gamma, chi=chi,
                               weight=weight))


def _columns(nodes):
    """The nodes that form a triangle, as the flat columns of :class:`ConeNodes`."""
    # sides of the triangle over r
    before, after = triangle_sides(r_m=1., sin_gamma=np.sin(nodes.gamma), sin_alpha=np.sin(nodes.chi - nodes.gamma),
                                   sin_chi=np.sin(nodes.chi))
    keep = (after > 0.) & (before > 0.)

    # from the scattering point to the OM: rho * arrival = r * to_om - s * photon
    to_om = np.stack((nodes.sin_theta, np.zeros_like(nodes.sin_theta), nodes.cos_theta))
    arrival = (to_om - before * nodes.photon) / after
    return ConeNodes(distance=(1. / nodes.sin_theta)[keep], behind=(nodes.cos_theta / nodes.sin_theta)[keep],
                     before=before[keep], after=after[keep], cos_gamma=np.cos(nodes.gamma)[keep],
                     sin_gamma=np.sin(nodes.gamma)[keep], arrival=arrival[:, keep].T, weight=nodes.weight[keep])


def _unit_gauss(count):
    """Gauss-Legendre nodes and weights on (0, 1)."""
    x, weight = np.polynomial.legendre.leggauss(count)
    return _UnitGauss(nodes=.5 * (x + 1.), weights=.5 * weight)


def equal_azimuths(count: int) -> np.ndarray:
    """Middles of ``count`` equal steps of azimuth, rad.

    Example
    -------
    >>> np.degrees(equal_azimuths(4)).round(6).tolist()
    [45.0, 135.0, 225.0, 315.0]
    """
    return 2. * np.pi * (np.arange(count) + .5) / count


def row_shifts(first: int, second: int) -> np.ndarray:
    r"""Shifts of the rows of equal steps against each other, in units of a step (step 4).

    A lattice with two irrational periods, the golden ratio and
    :math:`\sqrt 2`. Without it whole rows of nodes cross the end of a piece
    at once.

    Parameters
    ----------
    first, second : int
        Numbers of nodes of the other two integrals.

    Returns
    -------
    (first, second) array
        Shifts between -1/2 and 1/2.

    Example
    -------
    >>> shifts = row_shifts(40, 32)
    >>> bool(np.all(np.abs(shifts) <= .5)), bool(abs(shifts.mean()) < .01)
    (True, True)
    """
    golden = .5 * (np.sqrt(5.) - 1.)
    return (np.arange(first)[:, None] * golden + np.arange(second) * np.sqrt(2.)) % 1. - .5
