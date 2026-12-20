r"""Order 1 of a muon's own Cherenkov light as a luminous line.

Why
---
The atlas of order 1 (:mod:`lighthit.muon.track_first_atlas`) begins at an
impact of 3 m and ends at a finite distance along the track. What remains,
the passes closer than 3 m first of all, used to be integrated ray by ray
through the glass tables: half a second per optical module (OM), most of the
time of a muon along a string. The muon is a uniform straight line whose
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
:math:`\rho_\perp`             ``across``, distance of the OM from the track  m
:math:`z_{OM}`                 ``closest``, its coordinate along the track    m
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
:math:`\beta`                  azimuth of :math:`\hat e` around               rad
                               :math:`\hat v`
:math:`s,\ \rho`               path before and after the scattering           m
:math:`N'_b(z)`                detected-spectrum photons per metre in band    1/m
                               :math:`b`
:math:`\mu_{s,b},\ \mu_{t,b}`  ``mus``, ``mut``, scattering and extinction    1/m
:math:`A,\ a(c)`               ``areas_m2``, ``polynomial``: area and         m\ :sup:`2`, 1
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

   with the path :math:`L` and the glass factor :math:`\kappa` of
   :mod:`lighthit.muon.halo_line`. The photon that flies straight at the OM,
   :math:`\gamma = 0`, makes it singular.
2. **Angles around the photon.** At a fixed photon the direction
   :math:`\hat e` covers the sphere once, and

   .. math::
       d\eta\,d\psi = \frac{d\theta\,d\psi}{\sin\theta}
       = \frac{\sin\gamma\,d\gamma\,d\beta}{\sin^2\theta} .

   The factor :math:`\sin\gamma` cancels the singularity. The new pole,
   :math:`\theta = 0` or :math:`\pi`, is the far track seen along itself.
3. **Two charts.** The weight
   :math:`w = \sin^2\theta/(\sin^2\theta + \sin^2\gamma)` splits the integral:
   :math:`w` goes to the angles of step 2, :math:`1 - w` to
   :math:`(\eta, \psi)` of step 1. Both integrands stay bounded
   (:func:`cone_nodes`).
4. **Quadrature.** :math:`p(\cos\chi)\sin\chi\,d\chi = du/2\pi` with the
   cumulative phase function :math:`u` removes the forward peak, as in
   :func:`lighthit.muon.halo_line.phase_function_angles`. Gauss-Legendre
   nodes in :math:`u` and :math:`(\gamma - \alpha)/\chi`, equal steps in
   :math:`\beta`, :math:`\eta` and :math:`\psi`, the rows of :math:`\beta` and
   :math:`\eta` shifted against each other, so that the end of a piece cuts
   them one by one. The nodes of a band depend
   on :math:`\theta_C` only and serve all OMs: a node is a point of the track
   at :math:`z = z_{OM} - \rho_\perp\cot\theta`, and it counts if a piece of
   the track shines there.

Approximations
--------------
The pieces seen by one OM lie on one straight line, the nearest piece
prolonged, and share the cone of :math:`\beta = 1`; photons that would
scatter inside the glass or pass through it first are left out.
:func:`on_line` refuses the pieces for which this is not good enough. The
measured error is in ``docs/muon-primary-transport.md``, "The cone as a line".
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np
from numba import njit, prange

from .halo_line import LineOrder1, phase_function_angles

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from .secondary_first import SecondaryReceivers

__all__ = ["ConeNodes", "cone_nodes", "on_line", "cone_line_order1"]

#: Nodes around the photon (step 2): in the cumulative phase function, in
#: :math:`(\gamma - \alpha)/\chi` and in :math:`\beta`.
PHASE_NODES, PATH_NODES, AZIMUTH_NODES = 40, 32, 24

#: Nodes along the line (step 1): step of :math:`\eta`, nodes of :math:`\psi`
#: and of the cumulative phase function. This chart holds a small part of the
#: light of an OM 1 m or farther from the track.
LINE_STEP, RING_NODES, LINE_PHASE_NODES = .125, 32, 16

#: The nodes along the line end at this :math:`|\eta|`, a distance of
#: :math:`\rho_\perp\cosh 8 = 1490\,\rho_\perp`.
LINE_END = 8.

#: Optical depth beyond which the light of a node is left out, e\ :sup:`-40`.
LARGEST_DEPTH = 40.

#: Smallest distance of an OM from the line, m (:func:`on_line`).
MIN_DISTANCE_M = .5

#: Largest change of the Cherenkov angle from :math:`\beta = 1`, rad.
MAX_CONE_SHIFT_RAD = 1e-2

#: Smallest cosine between a piece and the nearest one. Bends of a few degrees
#: within 60 m change the light by less than 0.4 %; this only keeps the
#: projection on the line defined.
MIN_BEND_COSINE = .5


class ConeNodes(NamedTuple):
    """Nodes of the two charts for one Cherenkov angle, arrays (K,) (steps 2-4).

    Distances are in units of :math:`\\rho_\\perp` or :math:`r`; the frame is
    (from the track to the OM, normal, along the track).

    Attributes
    ----------
    distance : (K,) array
        :math:`r/\\rho_\\perp = 1/\\sin\\theta`.
    behind : (K,) array
        :math:`(z_{OM} - z)/\\rho_\\perp = \\cot\\theta`.
    before, after : (K,) arrays
        :math:`s/r` and :math:`\\rho/r`.
    cosine, sine : (K,) arrays
        Of :math:`\\gamma`.
    arrival : (K, 3) array
        Direction of the photon at the OM.
    weight : (K,) array
        Weight of the node without the light, the extinction and the OM.
    """

    distance: np.ndarray
    behind: np.ndarray
    before: np.ndarray
    after: np.ndarray
    cosine: np.ndarray
    sine: np.ndarray
    arrival: np.ndarray
    weight: np.ndarray


def cone_nodes(cone_rad: float, g: float, refine: int = 1) -> ConeNodes:
    r"""Nodes and weights of the two charts (steps 2-4).

    Parameters
    ----------
    cone_rad : float
        :math:`\theta_C`, rad.
    g : float
        Asymmetry of the phase function.
    refine : int
        Divides the steps of all integrals (convergence check).

    Returns
    -------
    ConeNodes

    Example
    -------
    Isotropic scattering of a track without extinction, the OM at 1 m: the
    rays give :math:`\int d\eta\,d\psi\,(\pi - \gamma)/\sin\gamma/(8\pi^2)`,

    >>> nodes = cone_nodes(np.arccos(.75), 0.)
    >>> near = nodes.distance < 20.
    >>> eta, psi = np.meshgrid((np.arange(4000) + .5) / 4000, (np.arange(4000) + .5) / 4000 * np.pi, indexing="ij")
    >>> end = np.arccosh(20.)
    >>> sin, cos = 1. / np.cosh(end * (2. * eta - 1.)), -np.tanh(end * (2. * eta - 1.))
    >>> gamma = np.arccos(np.clip(.75 * cos + np.sqrt(1. - .75**2) * sin * np.cos(psi), -1., 1.))
    >>> rays = 2. * end * 2. * np.pi * np.mean((np.pi - gamma) / np.sin(gamma)) / (8. * np.pi**2)
    >>> bool(abs(nodes.weight[near].sum() / rays - 1.) < .02)
    True
    """
    around = _around_the_photon(cone_rad, g, refine)
    along = _along_the_line(cone_rad, g, refine)
    return ConeNodes(*(np.concatenate(pair) for pair in zip(around, along)))


def _around_the_photon(cone_rad, g, refine):
    """Nodes in (u, (gamma - alpha)/chi, beta): the part w of the integral (step 2)."""
    u, u_weight = _unit_gauss(PHASE_NODES * refine)
    x, x_weight = np.polynomial.legendre.leggauss(PATH_NODES * refine)
    azimuth = _ring(AZIMUTH_NODES * refine)
    stagger = _stagger(len(u), len(x))[:, :, None] * (azimuth[1] - azimuth[0])
    chi, x, azimuth = np.meshgrid(phase_function_angles(u, g), x, azimuth, indexing="ij")
    azimuth = azimuth + stagger
    gamma = .5 * chi * (1. + x)

    # the OM at the angle gamma from the photon (sin, 0, cos), at the azimuth beta around it
    sin_cone, cos_cone = np.sin(cone_rad), np.cos(cone_rad)
    side = np.sin(gamma) * np.cos(azimuth)
    to_om = np.stack((sin_cone * np.cos(gamma) + cos_cone * side, np.sin(gamma) * np.sin(azimuth),
                      cos_cone * np.cos(gamma) - sin_cone * side))
    sine = np.hypot(to_om[0], to_om[1])

    # p dchi = du/(2 pi sin(chi)), dgamma dalpha = dchi (chi/2) dx, the mean over beta, w/sin^2(theta)
    weight = (u_weight[:, None, None] * x_weight[:, None] / azimuth.shape[2] * .5 * chi / (2. * np.pi * np.sin(chi))
              / (sine**2 + np.sin(gamma)**2))
    # the same photon seen from the frame where the OM has the azimuth zero
    photon = np.stack((sin_cone * to_om[0] / sine, -sin_cone * to_om[1] / sine, np.full_like(sine, cos_cone)))
    return _node_columns(sine, to_om[2], photon, gamma, chi, weight)


def _along_the_line(cone_rad, g, refine):
    """Nodes in (eta, psi, u): the part 1 - w of the integral (step 1)."""
    cells = int(np.ceil(2. * LINE_END / LINE_STEP)) * refine
    eta = LINE_END * (2. * (np.arange(cells) + .5) / cells - 1.)
    psi = _ring(RING_NODES * refine)
    share, u_weight = _unit_gauss(LINE_PHASE_NODES * refine)
    stagger = _stagger(len(psi), len(share)) * (eta[1] - eta[0])
    eta, psi, share = np.meshgrid(eta, psi, share, indexing="ij")
    eta = eta + stagger
    sine, cosine = 1. / np.cosh(eta), -np.tanh(eta)
    photon = np.stack((np.sin(cone_rad) * np.cos(psi), np.sin(cone_rad) * np.sin(psi),
                       np.full_like(psi, np.cos(cone_rad))))
    gamma = np.arccos(np.clip(photon[0] * sine + photon[2] * cosine, -1., 1.))

    # only scattering angles above gamma lead to the OM
    largest = _cumulative_phase(np.cos(gamma), g)
    chi = phase_function_angles(largest * share, g)
    weight = (2. * LINE_END / cells / psi.shape[1] * u_weight * largest / (2. * np.pi * np.sin(chi))
              * np.sin(gamma) / (sine**2 + np.sin(gamma)**2))
    return _node_columns(sine, cosine, photon, gamma, chi, weight)


def _node_columns(sine, cosine, photon, gamma, chi, weight):
    """Flat columns of :class:`ConeNodes` from the triangle of every node."""
    before, after = np.sin(chi - gamma) / np.sin(chi), np.sin(gamma) / np.sin(chi)
    to_om = np.stack((sine, np.zeros_like(sine), cosine))
    arrival = (to_om - before * photon) / after
    keep = (after > 0.) & (before > 0.)
    return ConeNodes(distance=(1. / sine)[keep], behind=(cosine / sine)[keep], before=before[keep],
                     after=after[keep], cosine=np.cos(gamma)[keep], sine=np.sin(gamma)[keep],
                     arrival=arrival[:, keep].T, weight=weight[keep])


def _cumulative_phase(cosine, g):
    r"""Share of the Henyey-Greenstein phase function below ``cosine``, the inverse of
    :func:`~lighthit.muon.halo_line.phase_function_angles`."""
    if abs(g) < 1e-6:
        return .5 * (1. + cosine) - .75 * g * (1. - cosine**2)
    return ((1. - g * g) / np.sqrt(1. + g * g - 2. * g * cosine) - (1. - g)) / (2. * g)


def _unit_gauss(count):
    """Gauss-Legendre nodes and weights on (0, 1)."""
    x, weight = np.polynomial.legendre.leggauss(count)
    return .5 * (x + 1.), .5 * weight


def _stagger(first, second):
    """Shifts (first, second) in (-1/2, 1/2) of rows of equal steps, a Fibonacci-like lattice.

    Without them whole rows of nodes cross the end of a piece at once.
    """
    golden = .5 * (np.sqrt(5.) - 1.)
    return (np.arange(first)[:, None] * golden + np.arange(second) * np.sqrt(2.)) % 1. - .5


def _ring(count):
    """Equal azimuths, rad."""
    return 2. * np.pi * (np.arange(count) + .5) / count


def on_line(pieces: SpectralLightElements, position_m: np.ndarray, phase_index: np.ndarray) -> np.ndarray:
    r"""Pieces of the track that the line may answer at one OM.

    None if the OM is closer than ``MIN_DISTANCE_M`` to the nearest piece or
    to its prolongation: there the glass is not small. Otherwise the pieces whose cone differs from that of
    :math:`\beta = 1` by at most ``MAX_CONE_SHIFT_RAD`` at every wavelength.

    Parameters
    ----------
    pieces : lighthit.sources.SpectralLightElements
        Straight pieces of the track.
    position_m : (3,) array
        The OM, m.
    phase_index : (B,) array

    Returns
    -------
    (N,) bool array

    Example
    -------
    >>> from dataclasses import replace
    >>> from lighthit.muon.universal_primary import _example_inputs
    >>> muon = _example_inputs()[1]
    >>> index = np.array([1.35])
    >>> [on_line(m, np.array([x, 0., 25.]), index).tolist()
    ...  for m, x in ((muon, 2.), (muon, .3), (replace(muon, beta=np.array([.95])), 2.))]
    [[True], [False], [False]]
    """
    nearest = _nearest(pieces, position_m)
    offset, axis = position_m - pieces.start_m[nearest], pieces.direction[nearest]
    if np.linalg.norm(offset - (offset @ axis) * axis) < MIN_DISTANCE_M:
        return np.zeros(len(pieces), bool)
    cosine = 1. / (pieces.beta[:, None] * phase_index)
    shift = np.abs(np.arccos(np.minimum(cosine, 1.)) - np.arccos(1. / phase_index)).max(axis=1)
    return (shift <= MAX_CONE_SHIFT_RAD) & (pieces.direction @ pieces.direction[nearest] > MIN_BEND_COSINE)


def _nearest(pieces, position_m):
    """Index of the piece nearest to the OM."""
    along = np.einsum("ij,ij->i", position_m - pieces.start_m, pieces.direction)
    points = pieces.start_m + np.clip(along, 0., pieces.length_m)[:, None] * pieces.direction
    return int(np.argmin(np.linalg.norm(points - position_m, axis=1)))


def cone_line_order1(tracks: Sequence[SpectralLightElements], *, receivers: SecondaryReceivers, tables: dict,
                     polynomial: np.ndarray, edges_ns: np.ndarray, g: float, glass_radius_m: float,
                     refine: int = 1) -> LineOrder1:
    r"""Order 1 of a track at every OM (steps 1-4).

    Parameters
    ----------
    tracks : sequence of lighthit.sources.SpectralLightElements
        Per OM the pieces that shine on it.
    receivers : lighthit.muon.secondary_first.SecondaryReceivers
        The OMs, one per entry of ``tracks``: positions, looks, areas and
        clock origins.
    tables : dict
        Optics of the bands (:func:`lighthit.prompt.spectral_tables`).
    polynomial : array
        Acceptance :math:`a(c)`, coefficients of :math:`1, c, c^2, \dots`.
    edges_ns : (E,) array
        Uniform edges of the time bins from the clock origins, ns.
    g : float
        Asymmetry of the phase function.
    glass_radius_m : float
        :math:`R`, m.
    refine : int
        Divides the steps of all integrals (convergence check).

    Returns
    -------
    lighthit.muon.halo_line.LineOrder1
        Charge (J,) and time bins (J, E - 1), pe.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.secondary_first import secondary_receivers
    >>> from lighthit.muon.universal_primary import _example_inputs
    >>> from lighthit.prompt import spectral_tables
    >>> muon = _example_inputs()[1]
    >>> kernel = example_kernel([[2., 0., 25.], [20., 0., 25.]])
    >>> light = cone_line_order1([muon, muon], receivers=secondary_receivers(kernel, np.arange(2), np.zeros(2)),
    ...                          tables=spectral_tables(kernel), polynomial=np.ones(1),
    ...                          edges_ns=np.arange(0., 2001., 5.), g=.9, glass_radius_m=.2)
    >>> bool(light.charge_pe[0] > light.charge_pe[1] > 0.), bool(np.allclose(light.bins_pe.sum(1), light.charge_pe))
    (True, True)
    """
    charge = np.zeros(len(tracks))
    bins = np.zeros((len(tracks), len(edges_ns) - 1))
    if not len(tracks):
        return LineOrder1(charge, bins)
    seen = _lines_at_oms(tracks, receivers)
    for b, index in enumerate(tables["phase_index"]):
        if index <= 1.:
            continue
        nodes = cone_nodes(np.arccos(1. / index), g, refine)
        _add_band(charge, bins, *seen, *nodes, np.asarray(receivers.areas_m2, float),
                  np.asarray(polynomial, float), *(float(tables[k][b]) for k in ("s0w", "s2w", "mus", "mut", "speed")),
                  float(edges_ns[0]), float(edges_ns[1] - edges_ns[0]), float(glass_radius_m))
    return LineOrder1(charge, bins)


class _Seen(NamedTuple):
    """The line of every OM and its pieces, those of OM j at ``first[j]:first[j + 1]``."""

    across: np.ndarray       # (J,) distance of the OM from the line, m
    look: np.ndarray         # (J, 3) look of the OM in the frame of the nodes
    first: np.ndarray        # (J + 1,) offsets of the pieces
    low: np.ndarray          # (P,) ends of the pieces along the line from the OM, m, increasing
    high: np.ndarray
    light0: np.ndarray       # (P,) coefficients c0, c2 per metre
    light2: np.ndarray
    clock: np.ndarray        # (P,) time at the low end from the clock origin of the OM, ns
    pace: np.ndarray         # (P,) ns/m


def _lines_at_oms(tracks, receivers):
    """The nearest piece prolonged to a line, and all pieces projected on it."""
    across, look, columns = [], [], []
    for j, pieces in enumerate(tracks):
        position = receivers.positions_m[j]
        nearest = _nearest(pieces, position)
        axis = pieces.direction[nearest]
        offset = position - pieces.start_m[nearest]
        closest = offset @ axis
        side = offset - closest * axis
        distance = np.linalg.norm(side)
        side = side / distance
        across.append(distance)
        look.append(np.stack((side, np.cross(axis, side), axis)) @ receivers.looks[j])

        low = (pieces.start_m - position) @ axis
        length = pieces.length_m * (pieces.direction @ axis)
        order = np.argsort(low, kind="stable")
        columns.append(np.stack((low, low + length, pieces.coefficient0 / length, pieces.coefficient2 / length,
                                 pieces.start_ns - receivers.origins_ns[j],
                                 (pieces.end_ns - pieces.start_ns) / length))[:, order])
    first = np.cumsum([0, *(c.shape[1] for c in columns)])
    return _Seen(np.array(across), np.array(look), first, *np.concatenate(columns, axis=1))


@njit(cache=True, nogil=True, parallel=True)
def _add_band(charge, bins, across, look, first, low, high, light0, light2, clock, pace,
              distance, behind, before, after, cosine, sine, arrival, weight,
              areas, polynomial, spectrum0, spectrum2, scattering, extinction, speed, first_edge, width, glass):
    """Add the light of one band at every OM, one OM per thread."""
    for j in prange(len(across)):
        pieces = slice(first[j], first[j + 1])
        starts = low[pieces]
        total = 0.
        for k in range(len(weight)):
            # the point of the track, in metres from the OM along the line
            z = -across[j] * behind[k]
            p = np.searchsorted(starts, z, side="right") - 1
            if p < 0 or z >= high[first[j] + p]:
                continue
            p += first[j]

            # the triangle; the glass hides what scatters in it or behind it
            r = across[j] * distance[k]
            s, rho = r * before[k], r * after[k]
            path = s + rho - 2. / 3. * glass
            if rho <= glass or extinction * path > LARGEST_DEPTH:
                continue
            if cosine[k] > 0. and r * sine[k] < glass and s > r * cosine[k]:
                continue

            c = look[j, 0] * arrival[k, 0] + look[j, 1] * arrival[k, 1] + look[j, 2] * arrival[k, 2]
            acceptance = 0.
            for n in range(len(polynomial) - 1, -1, -1):
                acceptance = acceptance * c + polynomial[n]
            solid = 2. / (1. + np.sqrt(1. - (glass / rho)**2))
            photons = max(spectrum0 * light0[p] + spectrum2 * light2[p], 0.)
            value = photons * weight[k] * acceptance * solid * np.exp(-extinction * path)
            total += value
            time = clock[p] + pace[p] * (z - low[p]) + path / speed
            column = int(np.floor((time - first_edge) / width))
            if 0 <= column < bins.shape[1]:
                bins[j, column] += value * areas[j] * scattering
        charge[j] += total * areas[j] * scattering
