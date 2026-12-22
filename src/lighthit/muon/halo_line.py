r"""Order 1 of the delta-electron halo of a muon as a luminous line.

Why
---
A muon of 100 GeV knocks out some 8 electrons of 1-20 MeV per metre; with the
electrons that these and their photons set free there are some 17. Each is
weak, and together they surround the track with an almost uniform glow. The
light they scatter once into an optical module (OM) is a few per cent of its
charge, while the grouped order 1 of every step
(:mod:`lighthit.muon.secondary_first`) would be the longest part of the route.
Seen from an OM the halo is a line: light leaves every point of the track
with one angular distribution, uniform in azimuth around the muon. The inverse
squares of the paths before and after the scattering cancel against the volume
element, and order 1 of the line is a smooth integral that needs no tables.

Notation
--------
=============================  =============================================  =========
symbol                         name in the code                               unit
=============================  =============================================  =========
:math:`z`                      coordinate along the axis of the muon          m
:math:`\Lambda(z)`             ``HaloLine.light``, share of the halo light    1
                               emitted before :math:`z`
:math:`N_b`                    ``photons``, photons of the halo in band       1
                               :math:`b` times the spectral efficiency of
                               the OM
:math:`W(\mu)`                 ``angular``, density of the photons in         1
                               :math:`\mu = \cos\theta` to the muon,
                               :math:`\int W\,d\mu = 1`
:math:`r`                      distance from the point of the line to the OM  m
:math:`\gamma`                 angle between the photon and the direction     rad
                               to the OM at the source
:math:`\alpha`                 angle at the OM between the source and the     rad
                               scattering point
:math:`\chi`                   scattering angle, :math:`\gamma + \alpha`      rad
:math:`\delta`                 :math:`(\gamma - \alpha)/2`                    rad
:math:`\varphi`                azimuth of the triangle around the line        rad
                               source - OM
:math:`\mu_{s,b},\ \mu_{t,b}`  ``mus``, ``mut``, scattering and extinction    1/m
:math:`v_b`                    ``speed``, group speed                         m/ns
:math:`A,\ a(c)`               ``area_m2``, ``acceptance``: area and          m\ :sup:`2`, 1
                               angular acceptance of the OM
:math:`\rho`                   distance from the scattering point to the OM   m
:math:`R`                      radius of the glass                            m
:math:`g`                      asymmetry of the Henyey-Greenstein phase       1
                               function :math:`p`
=============================  =============================================  =========

Method
------
1. **Steps** (:func:`halo_steps`): the soft groups of the partition and the
   electromagnetic families whose root is below ``energy_GeV``. Hadronic,
   late and unknown packets never join the line, nor do families whose root
   is born late (:func:`lighthit.muon.muon_packets.born_after_front`): the
   line runs on the clock of the muon, and the electron of a stopped muon
   shines microseconds after it.
2. **Line** (:func:`compile_halo_line`): the steps of the event itself give
   :math:`N_b`, :math:`\Lambda(z)` and :math:`W(\mu)`. A step at the angle
   :math:`\psi` to the muon with the Cherenkov angle :math:`\theta_C` sends
   photons to

   .. math::
       \mu = \cos\psi\cos\theta_C + \sin\psi\sin\theta_C\cos\phi,

   :math:`\phi` uniform. :math:`\theta_C` is taken at the phase index
   averaged over the detected light of the halo. Positions and clock are those
   of the muon at :math:`z`.
3. **Order 1** (:func:`line_order1`). In the triangle source - scattering
   point - OM (:mod:`lighthit.muon.line_light`) the photon travels
   :math:`s + \rho = r\cos\delta/\cos(\chi/2)`. The volume element
   :math:`\rho^2 d\rho\,d\Omega` and the two inverse squares leave

   .. math::
       Q_1 = A\sum_b \mu_{s,b} N_b \int \frac{d\Lambda(z)}{r(z)}
       \int_0^\pi d\chi\, p(\cos\chi)
       \int_{-\chi/2}^{\chi/2} d\delta\;
       e^{-\mu_{t,b} L}\, \kappa(\rho)
       \left\langle W(\mu)\, a(c)\right\rangle_\varphi ,

   read at the time :math:`t = t(z) + L/v_b`. The path in the water
   :math:`L = s + \rho - 2R/3` and the solid angle :math:`\kappa` hold the
   finite glass.
4. **Quadrature** (:func:`halo_nodes`). :math:`p(\cos\chi)\sin\chi\,d\chi = du/2\pi` with
   :math:`u` the cumulative phase function
   (:meth:`lighthit.phase_functions.PhaseFunction.angle_of_share`) removes the forward peak; Gauss-Legendre
   nodes in :math:`u` and :math:`2\delta/\chi`, equal steps in
   :math:`\varphi`. Along the line the cells are uniform in
   :math:`\eta = \operatorname{arsinh}((z - z_{OM})/\rho_\perp)`, where
   :math:`dz/r = d\eta`; a cell carries exactly the light the steps emit in
   it, so the light of a nonuniform halo is conserved.

Approximations
--------------
Two properties of the single electrons are lost: their azimuth around the
muon, and the change of :math:`W(\mu)` from one part of the track to another,
since one :math:`W` serves the whole track. Both are fluctuations of one event.
The steps are also moved to the track and to the clock of the muon, and one
phase index gives the cone of a step in all bands.
The measured error is in ``docs/muon-secondaries.md``, "The halo as a line".
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._halo_line_numba import HaloBands, HaloNodes, halo_order1, ring_histogram
from .line_light import LineOptics, LineOrder1
from .muon_packets import MuonAxis, muon_axis

if TYPE_CHECKING:
    from ..phase_functions import PhaseFunction
    from ..sources import SpectralLightElements
    from .muon_packets import SourcePacket
    from .secondary_first import SecondaryReceivers

__all__ = ["HaloLine", "StepLight", "LightAlongAxis", "TrackAlongAxis", "halo_steps", "compile_halo_line",
           "step_light", "ring_distribution", "light_along_axis", "track_along_axis", "halo_nodes", "line_order1"]

# Nodes of the angular distribution (step 2). Four times more of both change the
# light at an OM 0.5-30 m from a 100 GeV muon by at most 0.2 %.

#: Nodes of the angular distribution between :math:`\mu = -1` and 1.
ANGULAR_NODES = 201

#: Azimuths of the Cherenkov ring of a step in :func:`ring_distribution`.
RING_NODES = 24

#: Length over which the share of the light rises to that of the first step,
#: m: far above the round-off of a coordinate and far below any distance here.
FIRST_STEP_M = 1e-6

# Nodes of the four integrals (step 4). Against a grid 3 to 4 times finer in
# every integral, on the halos of muons of 100 GeV and 1 TeV, the light of the
# line at an OM changes by 0.4 % (median) and at most 1.6 %, its 5 ns bins by
# 5 % in L1. Half of the nodes and twice the cell give 1.5 %, 5 % and 13 %.

#: Cell of the line in :math:`\eta`; at the distance :math:`r` it is
#: :math:`0.05\,r` long.
CELL_ETA = .05

#: Nodes in the cumulative phase function :math:`u`.
PHASE_NODES = 40

#: Nodes in :math:`2\delta/\chi`.
PATH_NODES = 16

#: Azimuths :math:`\varphi` of the triangle.
AZIMUTH_NODES = 16


# ---------------------------------------------------------------------------
# The line and the intermediate results of step 2
# ---------------------------------------------------------------------------

class HaloLine(NamedTuple):
    """The halo of one muon as a luminous line (step 2).

    Attributes
    ----------
    axis : (3,) array
        Axis of the muon, unit.
    z_m : (K,) array
        Increasing coordinates of the nodes of the muon track along the axis, m.
    points_m : (K, 3) array
        The track at the nodes, m.
    times_ns : (K,) array
        Time of the muon at the nodes, ns.
    light_z_m, light : (L,) arrays
        Increasing coordinates of the halo steps, m, and the share of the
        halo light emitted up to each of them, from 0 to 1.
    photons : (B,) array
        Photons of the halo in every band times the spectral efficiency.
    angular : (M,) array
        :math:`W` on equidistant nodes of :math:`\\mu` from -1 to 1.
    """

    axis: np.ndarray
    z_m: np.ndarray
    points_m: np.ndarray
    times_ns: np.ndarray
    light_z_m: np.ndarray
    light: np.ndarray
    photons: np.ndarray
    angular: np.ndarray


class StepLight(NamedTuple):
    """Photons of the halo times the spectral efficiency of the OM."""

    of_step: np.ndarray    #: photons of every step, all bands, (K,)
    of_band: np.ndarray    #: photons of every band, all steps, (B,)


class LightAlongAxis(NamedTuple):
    """Share :math:`\\Lambda(z)` of the halo light emitted before :math:`z`."""

    z_m: np.ndarray      #: increasing coordinates, (L,), m
    share: np.ndarray    #: from 0 to 1, (L,)


class TrackAlongAxis(NamedTuple):
    """Position and clock of the muon."""

    z_m: np.ndarray         #: increasing coordinates of the ends of its steps, (K,), m
    points_m: np.ndarray    #: the ends, (K, 3), m
    times_ns: np.ndarray    #: times there, (K,), ns


# ---------------------------------------------------------------------------
# From the steps to the line (steps 1 and 2)
# ---------------------------------------------------------------------------

def halo_steps(packets: list[SourcePacket], energy_GeV: float) -> np.ndarray:
    """Steps of the soft packets and of the showers below ``energy_GeV`` (step 1).

    Parameters
    ----------
    packets : list of SourcePacket
        Partition of the event (:func:`lighthit.muon.muon_packets.partition_muon`).
    energy_GeV : float
        Showers with a root below this total energy join, GeV. The soft packets
        (roots below ``PacketConfig.shower_energy_GeV``) join for any positive
        value; 0 selects nothing. Packets ``born_late`` never join.

    Returns
    -------
    (K,) int array
        Increasing indices of the steps in the event.

    Example
    -------
    The soft electrons of the example are steps 9 and 10; the shower has 5 GeV:

    >>> from lighthit.muon.muon_packets import example_muon_event, partition_muon
    >>> packets = partition_muon(*example_muon_event(), primary_uid=1)
    >>> halo_steps(packets, 1.).tolist(), halo_steps(packets, 10.).tolist(), halo_steps(packets, 0.).tolist()
    ([9, 10], [5, 6, 7, 9, 10], [])
    """
    if energy_GeV <= 0:
        return np.empty(0, np.int64)
    chosen = []
    for packet in packets:
        small_shower = packet.kind == "shower" and packet.root_energy_GeV < energy_GeV
        if (packet.kind == "soft" or small_shower) and not packet.born_late:
            chosen.append(packet.indices)
    if not chosen:
        return np.empty(0, np.int64)
    return np.sort(np.concatenate(chosen))


def compile_halo_line(elements: SpectralLightElements, indices: np.ndarray, *, primary_uid: int,
                      tables: dict) -> HaloLine | None:
    r"""Light, angular distribution and clock of the line from the steps (step 2).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    indices : (K,) int array
        Increasing indices of the steps of the halo (:func:`halo_steps`).
    primary_uid : int
        ``uid`` of the muon's steps.
    tables : dict
        Optics of the bands (:func:`lighthit.prompt.spectral_tables`).

    Returns
    -------
    HaloLine or None
        None when the halo has no light above the Cherenkov threshold.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from lighthit.prompt import spectral_tables
    >>> event, _ = example_muon_event()
    >>> line = compile_halo_line(event, np.array([9, 10]), primary_uid=1,
    ...                          tables=spectral_tables(example_kernel([[3., 0., 0.]])))
    >>> line.axis.tolist(), line.light.tolist()[-1], round(float(np.trapezoid(line.angular, dx=.01)), 12)
    ([0.0, 0.0, 1.0], 1.0, 1.0)
    """
    in_halo = np.zeros(len(elements), bool)
    in_halo[indices] = True
    halo = elements.subset(in_halo)
    muon = muon_axis(elements, primary_uid)

    # 2. the photons N_b
    photons = step_light(halo, tables)
    if not photons.of_band.sum() > 0:
        return None

    # 2. the angular distribution W(mu), with the cones at the mean phase index
    mean_index = float(np.average(tables["phase_index"], weights=photons.of_band))
    angular = ring_distribution(cos_psi=halo.direction @ muon.axis,
                                cos_cone=np.minimum(1. / (halo.beta * mean_index), 1.), light=photons.of_step)

    # 2. the light Lambda(z) along the axis and the clock of the muon
    light = light_along_axis(muon.z_m(halo.midpoints_m), photons.of_step)
    track = track_along_axis(elements.subset(muon.primary), muon)
    return HaloLine(axis=muon.axis, z_m=track.z_m, points_m=track.points_m, times_ns=track.times_ns,
                    light_z_m=light.z_m, light=light.share, photons=photons.of_band, angular=angular)


def step_light(halo: SpectralLightElements, tables: dict) -> StepLight:
    r"""Photons of every step and of every band (step 2).

    .. math::
        N_{i,b} = \max(s_{0,b}\, c_{0,i} + s_{2,b}\, c_{2,i},\ 0)
        \quad\text{for}\quad \beta_i n_b > 1 ,

    with the weights :math:`s_{0,b}, s_{2,b}` of the band (``s0w``, ``s2w`` of
    :func:`lighthit.prompt.spectral_tables`).

    Parameters
    ----------
    halo : lighthit.sources.SpectralLightElements
        The K steps of the halo with the light coefficients :math:`c_0, c_2`.
    tables : dict
        Optics of the bands (:func:`lighthit.prompt.spectral_tables`).

    Returns
    -------
    StepLight

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from lighthit.prompt import spectral_tables
    >>> event, _ = example_muon_event()
    >>> photons = step_light(event, spectral_tables(example_kernel([[3., 0., 0.]])))
    >>> photons.of_step.shape, photons.of_band.shape, bool(np.isclose(photons.of_step.sum(), photons.of_band.sum()))
    ((11,), (32,), True)
    """
    of_step = np.zeros(len(halo))
    of_band = np.zeros(len(tables["phase_index"]))
    for b, phase_index in enumerate(tables["phase_index"]):
        radiates = halo.beta * phase_index > 1.
        photons = tables["s0w"][b] * halo.coefficient0 + tables["s2w"][b] * halo.coefficient2
        photons = np.where(radiates, np.maximum(photons, 0.), 0.)
        of_step += photons
        of_band[b] = photons.sum()
    return StepLight(of_step, of_band)


def ring_distribution(*, cos_psi: np.ndarray, cos_cone: np.ndarray, light: np.ndarray) -> np.ndarray:
    r"""Density in :math:`\mu` of the rings of all steps, uniform around the muon (step 2).

    Parameters
    ----------
    cos_psi, cos_cone : (K,) arrays
        :math:`\cos\psi` of the step to the muon and :math:`\cos\theta_C`.
    light : (K,) array
        Photons of the steps.

    Returns
    -------
    (ANGULAR_NODES,) array
        :math:`W`, piecewise linear, :math:`\int W\,d\mu = 1`.

    Example
    -------
    A step along the muon shines at its Cherenkov angle:

    >>> w = ring_distribution(cos_psi=np.ones(1), cos_cone=np.array([.75]), light=np.ones(1))
    >>> round(-1. + 2. * int(np.argmax(w)) / (ANGULAR_NODES - 1), 6)
    0.75
    """
    phi = np.pi * (np.arange(RING_NODES) + .5) / RING_NODES
    density = ring_histogram(cos_psi=np.ascontiguousarray(np.clip(cos_psi, -1., 1.)),
                             cos_cone=np.ascontiguousarray(cos_cone), light=np.ascontiguousarray(light),
                             cos_phi=np.cos(phi), nodes=ANGULAR_NODES)
    # the end nodes stand for half a cell
    density[[0, -1]] *= 2.
    return density / np.trapezoid(density, dx=2. / (ANGULAR_NODES - 1))


def light_along_axis(z_m: np.ndarray, light: np.ndarray) -> LightAlongAxis:
    """Share of the light emitted before every step, each step shining from its middle (step 2).

    Parameters
    ----------
    z_m : (K,) array
        Coordinates of the midpoints of the steps along the axis, m.
    light : (K,) array
        Photons of the steps.

    Returns
    -------
    LightAlongAxis

    Example
    -------
    >>> light_along_axis(np.array([3., 1.]), np.array([1., 3.])).share.tolist()
    [0.0, 0.75, 1.0]
    """
    order = np.argsort(z_m, kind="stable")
    z_m = z_m[order]
    emitted = np.cumsum(light[order])
    return LightAlongAxis(z_m=np.r_[z_m[0] - FIRST_STEP_M, z_m], share=np.r_[0., emitted / emitted[-1]])


def track_along_axis(track: SpectralLightElements, muon: MuonAxis) -> TrackAlongAxis:
    """Both ends of every step of the muon in the order of the axis (step 2).

    Parameters
    ----------
    track : lighthit.sources.SpectralLightElements
        Steps of the muon.
    muon : lighthit.muon.muon_packets.MuonAxis
        Its axis.

    Returns
    -------
    TrackAlongAxis

    Example
    -------
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> muon = muon_axis(event, 1)
    >>> bool(np.all(np.diff(track_along_axis(event.subset(muon.primary), muon).z_m) > 0))
    True
    """
    ends_m = track.start_m + track.length_m[:, None] * track.direction
    points_m = np.vstack((track.start_m, ends_m))
    times_ns = np.r_[track.start_ns, track.end_ns]
    z_m = muon.z_m(points_m)

    # increasing z; the end of a step and the start of the next are one point
    order = np.argsort(z_m, kind="stable")
    different = np.r_[True, np.diff(z_m[order]) > 0]
    order = order[different]
    return TrackAlongAxis(z_m=z_m[order], points_m=points_m[order], times_ns=times_ns[order])


# ---------------------------------------------------------------------------
# From the line to the OMs (steps 3 and 4)
# ---------------------------------------------------------------------------

def line_order1(line: HaloLine, receivers: SecondaryReceivers, optics: LineOptics, *, reach_m: float,
                refine: int = 1) -> LineOrder1:
    r"""Order 1 of the line at the OMs (steps 3 and 4).

    Parameters
    ----------
    line : HaloLine
        The halo.
    receivers : lighthit.muon.secondary_first.SecondaryReceivers
        The J OMs.
    optics : lighthit.muon.line_light.LineOptics
        Water, spectrum, acceptance and time bins.
    reach_m : float
        Points of the line farther from the OM along the axis are left out, m.
    refine : int
        Divides the steps of all four integrals (convergence check).

    Returns
    -------
    lighthit.muon.line_light.LineOrder1

    Example
    -------
    A line of 20 m; the OM 5 m aside sees more than the OM at 30 m:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.secondary_first import secondary_receivers
    >>> kernel = example_kernel([[5., 0., 10.], [30., 0., 10.]])
    >>> optics = LineOptics.of(kernel)
    >>> z = np.array([0., 20.])
    >>> line = HaloLine(axis=np.array([0., 0., 1.]), z_m=z, points_m=np.array([[0., 0., 0.], [0., 0., 20.]]),
    ...                 times_ns=z / .299792458, light_z_m=z, light=np.array([0., 1.]),
    ...                 photons=np.ones(len(optics.tables["mus"])), angular=np.full(ANGULAR_NODES, .5))
    >>> receivers = secondary_receivers(kernel, np.arange(2), np.zeros(2))
    >>> light = line_order1(line, receivers, optics, reach_m=400.)
    >>> bool(light.charge_pe[0] > light.charge_pe[1] > 0), light.bins_pe.shape
    (True, (2, 99))
    """
    # 3. the light and the optics of the bands
    bands = HaloBands(scattered_per_m=line.photons * optics.tables["mus"],
                      mut_per_m=np.ascontiguousarray(optics.tables["mut"], float),
                      speed_m_per_ns=np.ascontiguousarray(optics.tables["speed"], float))
    # 4. the integrals at every OM
    return halo_order1(line, receivers=optics.receivers(receivers), bands=bands, clock=optics.clock(receivers),
                       nodes=halo_nodes(optics.phase_function, refine), reach_m=float(reach_m))


def halo_nodes(phase: PhaseFunction, refine: int = 1) -> HaloNodes:
    r"""Nodes and weights of the four integrals (step 4).

    With :math:`p\sin\chi\,d\chi = du/2\pi` and :math:`d\delta = \tfrac{\chi}{2}dx`
    the weight of a node is

    .. math::
        \frac{w_u}{2\pi}\,\frac{\chi}{2\sin\chi}\,\frac{w_x}{N_\varphi} .

    Parameters
    ----------
    phase : lighthit.phase_functions.PhaseFunction
    refine : int
        Divides the steps of all integrals.

    Returns
    -------
    HaloNodes

    Example
    -------
    Isotropic scattering, :math:`N_\varphi\sum w = \int_0^\pi \chi\,d\chi/4\pi = \pi/8`:

    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> nodes = halo_nodes(HenyeyGreenstein(0.), refine=4)
    >>> bool(abs(nodes.weight.sum() * len(nodes.cos_phi) / (np.pi / 8.) - 1.) < 5e-3)
    True
    """
    # Gauss-Legendre nodes of u and x, equal azimuths
    u, u_weight = np.polynomial.legendre.leggauss(PHASE_NODES * refine)
    x, x_weight = np.polynomial.legendre.leggauss(PATH_NODES * refine)
    azimuths = AZIMUTH_NODES * refine
    phi = 2. * np.pi * (np.arange(azimuths) + .5) / azimuths

    # u from -1..1 to 0..1 and to the scattering angle
    chi = phase.angle_of_share(.5 * (u + 1.))
    chi_weight = .5 * u_weight / (2. * np.pi) * .5 * chi / np.sin(chi)
    return HaloNodes(chi_rad=chi, x=x, weight=np.outer(chi_weight, x_weight) / azimuths, cos_phi=np.cos(phi),
                     sin_phi=np.sin(phi), cell_eta=CELL_ETA / refine)
