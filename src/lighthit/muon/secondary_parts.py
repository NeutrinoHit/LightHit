r"""The secondary packets of a muon, cut into parts with one cone index each.

Why
---
Order 1 of the secondaries is computed packet by packet and unit of bands by
unit of bands (:mod:`lighthit.muon.secondary_first`). A part is what one such
solve takes: the steps of a packet that emit in the unit, the OMs they can
reach and the error they may make.

Notation
--------
As in :mod:`lighthit.prompt`:

=========================  ===========================================  ======
symbol                     name in the code                             unit
=========================  ===========================================  ======
:math:`p`                  a secondary packet, ``packets[p]``           --
                           (``packet_number``)
:math:`j`                  an OM of ``receiver_indices``                --
:math:`b,\ B`              wavelength node, their number                1
:math:`n_b,\ n_{max}`      phase index at node :math:`b`, its           1
                           largest value
:math:`i`                  a step of the event, primary included        --
:math:`V_b`                steps with :math:`\beta_i n_{max} > 1`
                           and :math:`\beta_i n_b > 1`,
                           ``band_valid[b]``
:math:`u`                  a unit of bands computed together            --
                           (:func:`lighthit.prompt_units
                           .band_units`)
:math:`n_u`                phase index of the frozen cone of            1
                           unit :math:`u`, ``cone_index``
:math:`E_{p,u}`            steps of packet :math:`p` that emit          --
                           in unit :math:`u`
:math:`C_{0,b}`            :math:`\sum_{i \in V_b} c_{0,i}`,            ph nm
                           ``light_c0[b]``
:math:`\epsilon`           ``batch_charge_tolerance_pe``                pe
:math:`s_{0,b}`            spectral weight of band :math:`b`,           1/nm
                           ``tables["s0w"]``; the cone index of
                           the fused unit is
                           :math:`\sum_b s_{0,b} n_b / \sum_b s_{0,b}`
                           (:func:`lighthit.prompt_units
                           .band_units`)
:math:`\epsilon_{p,u}`     budget of a part, ``budget_pe``              pe
:math:`R`                  ``radius_m``                                 m
:math:`J_{p,u}`            OMs of a part                                --
:math:`c_{0,i}`            light of step :math:`i`,                     ph nm
                           ``full_source.coefficient0``
:math:`\beta_i`            velocity of step :math:`i`,                  1
                           ``full_source.beta``
:math:`\mathbf x_j`        centre of OM :math:`j`,                      m
                           ``receivers.positions_m``
:math:`\mathbf c_{p,u}`    centre of the support sphere of a            m
                           part, ``support_sphere(part)``
:math:`r_{p,u}`            its radius                                   m
=========================  ===========================================  ======

Method
------
1. **Optics** (:func:`secondary_spectrum`): the tables of the wavelength
   nodes (:func:`lighthit.prompt.spectral_tables`), the acceptance
   polynomial, the time edges of the kernel; the steps :math:`V_b` that emit
   at every node, their light :math:`C_{0,b}`, and the units: one per band,
   or with ``fuse_bands`` one fused unit of the steps that emit in every
   band (cone at the index of :func:`lighthit.prompt_units.shared_cone_index`, faces and rings of
   ``fused_pixel_face`` and ``fused_ring_nodes`` of the configuration)
   followed by one unit per band of its other steps.
2. **Part of a packet in a unit** (:func:`packet_part`): the steps
   :math:`E_{p,u}` with their cone frozen at :math:`n_u`; the OMs within
   :math:`R` of their support sphere
   (:func:`lighthit.muon.muon_packets.support_sphere`),

   .. math::
       J_{p,u} = \{j : \lvert\mathbf x_j - \mathbf c_{p,u}\rvert - r_{p,u} \le R\} ;

   and the omission budget of the grouped algorithm, the share of the part
   in the light of each band of the unit,

   .. math::
       \epsilon_{p,u} = \sum_{b \in u} \frac{\epsilon}{B}\,
                        \frac{\sum_{i \in E_{p,u}} c_{0,i}}{C_{0,b}} .

   The packets are disjoint and a step emits in band :math:`b` in exactly
   one unit holding :math:`b`, so :math:`\sum_{p,u}\epsilon_{p,u} \le
   \epsilon`: the secondaries together omit at most :math:`\epsilon` per OM;
   :math:`C_{0,b}` includes the steps of the primary, which has its own
   budget. The cut at :math:`R` is not part of this budget: order 1 of a part
   at an OM farther than :math:`R` from its support sphere is set to zero
   without a bound; its size is measured in ``docs/muon-secondaries.md``.

Docs: ``docs/muon-secondaries.md``, "Settings of the packets".
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .. import prompt
from ..order1_unit import LightUnit, OMGeometry
from ..prompt_units import BandUnit, band_units
from ..sources import SpectralLightElements
from .muon_packets import SourcePacket, support_sphere

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["SecondaryReceivers", "SecondarySpectrum", "SecondaryCall", "PacketPart", "secondary_receivers",
           "secondary_spectrum", "grouped_config", "every_part", "packet_part", "part_budget_pe",
           "example_secondary_call", "DEFAULT_RADIUS_M", "DEFAULT_BATCH_CHARGE_TOLERANCE_PE"]

#: :math:`R`, m: the OMs farther than this from the support sphere of a part
#: are not computed. For the secondaries of a 200 GeV muon and OMs at 5-40 m
#: 100 m and 400 m give the same light in the same time, 50 m loses 56 % of an
#: OM (``docs/muon-secondaries.md``, "Settings of the packets"). The value of
#: ``JointMuonConfig.prompt_radius_m``.
DEFAULT_RADIUS_M = 400.

#: :math:`\epsilon`, pe: the omission budget of the grouped algorithm of the
#: muon route: 1e-4 of the 0.01 pe above which an OM is computed in detail.
#: Values of 1e-4 to 1e-7 give the same light within 1e-5 (same section).
DEFAULT_BATCH_CHARGE_TOLERANCE_PE = 1e-6


@dataclass(frozen=True)
class SecondaryReceivers:
    r"""The OMs of the call.

    Attributes
    ----------
    indices : (J,) int array
        OMs of the kernel, each once.
    positions_m : (J, 3) array
        Their centres, m.
    looks : (J, 3) array
        Their looks, the unit vectors along which an OM looks at the arriving
        light (inward normals of the glass). ``detector.orientations`` is the
        axis of the OM pointing the other way, so look = -orientation, as in
        :class:`lighthit.prompt.PromptOMs`.
    areas_m2 : (J,) array
        Their effective areas, m\ :sup:`2`.
    origins_ns : (J,) array
        Clock origin of every OM, ns; the bins are relative to it.
    """
    indices: np.ndarray
    positions_m: np.ndarray
    looks: np.ndarray
    areas_m2: np.ndarray
    origins_ns: np.ndarray


@dataclass(frozen=True)
class SecondarySpectrum:
    r"""Optics and units of the call (step 1).

    Attributes
    ----------
    tables : dict
        :func:`lighthit.prompt.spectral_tables` of the kernel (keys
        ``"wavelength_nm"``, ``"phase_index"``, ...), one entry per node.
    polynomial : (K,) array
        :func:`lighthit.prompt.acceptance_polynomial`.
    edges_ns : (E,) array
        Time edges of the bins from the origins, ns.
    common_valid : (N,) bool array
        Steps with :math:`\beta_i n_{max} > 1`.
    band_valid : list of (N,) bool arrays
        :math:`V_b` per band.
    light_c0 : list of float
        :math:`C_{0,b}`, ph nm.
    units : list of lighthit.prompt_units.BandUnit
        The units, the fused one first.
    """
    tables: dict
    polynomial: np.ndarray
    edges_ns: np.ndarray
    common_valid: np.ndarray
    band_valid: list[np.ndarray]
    light_c0: list[float]
    units: list[BandUnit]

    @property
    def bands(self) -> int:
        """:math:`B`."""
        return len(self.tables["wavelength_nm"])

    def wavelengths_nm(self, unit: BandUnit) -> list[float]:
        """The wavelength nodes of the bands of ``unit``, nm."""
        return [float(self.tables["wavelength_nm"][band]) for band in unit.bands]


@dataclass(frozen=True)
class SecondaryCall:
    r"""The inputs of one call, checked and with its optics (step 1).

    Attributes
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event, the primary included.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The packets; a packet is named by its position :math:`p` here.
    receivers : SecondaryReceivers
        The OMs of the call.
    spectrum : SecondarySpectrum
        Bands and units.
    config : lighthit.prompt.PromptConfig
        Grouped settings with :math:`\epsilon` and without screen.
    radius_m : float
        :math:`R`, m.
    """
    kernel: TransportKernel
    full_source: SpectralLightElements
    packets: list[SourcePacket]
    receivers: SecondaryReceivers
    spectrum: SecondarySpectrum
    config: prompt.PromptConfig
    radius_m: float

    @property
    def secondary(self) -> list[int]:
        """The numbers :math:`p` of the secondary packets."""
        return [number for number, packet in enumerate(self.packets) if packet.kind != 'primary']

    def geometry(self) -> OMGeometry:
        """The OMs with the time edges and the acceptance, as order 1 takes them."""
        oms = self.receivers
        return OMGeometry(positions_m=oms.positions_m, looks=oms.looks, areas_m2=oms.areas_m2,
                          origins_ns=oms.origins_ns, edges_ns=self.spectrum.edges_ns,
                          polynomial=self.spectrum.polynomial)


@dataclass(frozen=True)
class PacketPart:
    r"""Steps of a packet in a unit, its OMs and settings (step 2).

    Attributes
    ----------
    packet_number, unit_index : int
        :math:`p` and :math:`u`, positions in ``call.packets`` and
        ``call.spectrum.units``.
    light : lighthit.order1_unit.LightUnit
        :math:`E_{p,u}` with the cone frozen at :math:`n_u`, and the grouped
        settings with :math:`\epsilon_{p,u}` (and the fused faces and rings for
        the fused unit).
    receivers : (W,) int array
        :math:`J_{p,u}`, positions in :class:`SecondaryReceivers`.
    budget_pe : float
        :math:`\epsilon_{p,u}`, pe.
    """
    packet_number: int
    unit_index: int
    light: LightUnit
    receivers: np.ndarray
    budget_pe: float


def grouped_config(config: prompt.PromptConfig | None) -> prompt.PromptConfig:
    """The settings of the grouped algorithm without screen.

    ``None`` gives ``PromptConfig(screen=False,
    batch_charge_tolerance_pe=DEFAULT_BATCH_CHARGE_TOLERANCE_PE)``.

    Raises
    ------
    ValueError
        If ``config.element_method`` is not ``"grouped"``.

    Example
    -------
    >>> config = grouped_config(None)
    >>> config.screen, config.element_method, config.batch_charge_tolerance_pe
    (False, 'grouped', 1e-06)
    """
    config = config or prompt.PromptConfig(screen=False,
                                           batch_charge_tolerance_pe=DEFAULT_BATCH_CHARGE_TOLERANCE_PE)
    if config.element_method != 'grouped':
        raise ValueError('secondary first requires grouped prompt settings')
    return replace(config, screen=False)


def secondary_receivers(kernel: TransportKernel, receiver_indices: np.ndarray,
                        time_origin_ns: np.ndarray) -> SecondaryReceivers:
    """The OMs of the call with their clock origins.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its detector.
    receiver_indices : (J,) int array
        OMs of the kernel, each once.
    time_origin_ns : (J,) array
        Finite clock origin per OM, ns.

    Returns
    -------
    SecondaryReceivers

    Raises
    ------
    ValueError
        If an index is repeated, negative, beyond the detector or not an
        integer, or an origin is missing or not finite.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 5.0, 0.0]])
    >>> oms = secondary_receivers(kernel, np.array([1]), np.zeros(1))
    >>> oms.positions_m.tolist()
    [[0.0, 5.0, 0.0]]
    >>> secondary_receivers(kernel, np.array([1, 1]), np.zeros(2))
    Traceback (most recent call last):
        ...
    ValueError: unique receiver indices and one finite origin per receiver required
    """
    receiver_ids = np.asarray(receiver_indices)
    origins_ns = np.ascontiguousarray(time_origin_ns, float)
    detector = kernel.detector
    if (receiver_ids.ndim != 1 or receiver_ids.dtype.kind not in 'iu' or
            origins_ns.shape != receiver_ids.shape or not np.isfinite(origins_ns).all() or
            np.any(receiver_ids < 0) or np.any(receiver_ids >= len(detector.positions_m)) or
            len(np.unique(receiver_ids)) != len(receiver_ids)):
        raise ValueError('unique receiver indices and one finite origin per receiver required')
    return SecondaryReceivers(
        indices=receiver_ids, positions_m=np.ascontiguousarray(detector.positions_m[receiver_ids], float),
        looks=np.ascontiguousarray(-detector.orientations[receiver_ids], float),
        areas_m2=np.ascontiguousarray(detector.effective_area_m2[receiver_ids], float),
        origins_ns=origins_ns)


def secondary_spectrum(kernel: TransportKernel, full_source: SpectralLightElements, *,
                       fuse_bands: bool) -> SecondarySpectrum:
    r"""Optics, the steps of every band and the units (step 1).

    .. math::
        V_b = \{i : \beta_i n_{max} > 1,\ \beta_i n_b > 1\}, \qquad
        C_{0,b} = \sum_{i \in V_b} c_{0,i} .

    Since :math:`n_b \le n_{max}`, :math:`V_b = \{i : \beta_i n_b > 1\}`; the
    first condition is kept in the code as ``common_valid``, the steps that
    emit at some node, which the units use.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OMs, wavelength nodes.
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event, the primary included.
    fuse_bands : bool
        One fused unit for the steps that emit in every band.

    Returns
    -------
    SecondarySpectrum

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> spectrum = secondary_spectrum(example_kernel([[3.0, 0.0, 0.0]]), event, fuse_bands=True)
    >>> spectrum.bands, [len(unit.bands) for unit in spectrum.units][:2]
    (32, [32, 1])
    >>> int(spectrum.common_valid.sum()), [int(valid.sum()) for valid in spectrum.band_valid[:1]]
    (11, [11])
    """
    tables = prompt.spectral_tables(kernel)
    n_max = float(np.max(tables['phase_index']))
    common_valid = full_source.beta * n_max > 1.
    band_valid = [common_valid & (full_source.beta * n_b > 1.) for n_b in tables['phase_index']]
    light_c0 = [float(full_source.coefficient0[valid].sum()) for valid in band_valid]
    return SecondarySpectrum(
        tables=tables, polynomial=prompt.acceptance_polynomial(kernel.acceptance()['alpha']),
        edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float), common_valid=common_valid,
        band_valid=band_valid, light_c0=light_c0, units=band_units(tables, band_valid, fuse=fuse_bands))


def every_part(call: SecondaryCall) -> Iterator[tuple[PacketPart, np.ndarray]]:
    r"""Every secondary packet in turn, every unit of it, with the OMs it reaches (step 2).

    Yields
    ------
    PacketPart, (W,) int array
        A part with an OM in reach, and :math:`J_{p,u}`.

    Example
    -------
    >>> call = example_secondary_call()
    >>> parts = list(every_part(call))
    >>> sorted({part.packet_number for part, _ in parts}), parts[0][1].tolist()
    ([1, 2, 3, 4], [0])
    """
    for packet_number in call.secondary:
        for unit_index in range(len(call.spectrum.units)):
            part = packet_part(call, packet_number, unit_index)
            if part is not None and len(part.receivers):
                yield part, part.receivers


def packet_part(call: SecondaryCall, packet_number: int, unit_index: int) -> PacketPart | None:
    r"""The steps of a packet in a unit, the OMs they reach and the budget (step 2).

    .. math::
        J_{p,u} = \{j : \lvert\mathbf x_j - \mathbf c_{p,u}\rvert - r_{p,u} \le R\}, \qquad
        \epsilon_{p,u} = \sum_{b \in u} \frac{\epsilon}{B}\,
                         \frac{\sum_{i \in E_{p,u}} c_{0,i}}{C_{0,b}} .

    Parameters
    ----------
    call : SecondaryCall
        Step 1.
    packet_number, unit_index : int
        :math:`p` and :math:`u`.

    Returns
    -------
    PacketPart or None
        None when no step of the packet emits in the unit.

    Example
    -------
    The shower of the example event, 100 m from the first OM; the OM at
    600 m is beyond :math:`R = 400` m of its support sphere. The budget is
    :math:`\epsilon/B` times the share of the shower in the light of band 0:

    >>> call = example_secondary_call()
    >>> part = packet_part(call, 2, 0)
    >>> part.receivers.tolist()
    [0]
    >>> share = part.light.elements.coefficient0.sum() / call.spectrum.light_c0[0]
    >>> bool(np.isclose(part.budget_pe, 1e-6 / 32 * share, rtol=1e-12))
    True
    """
    packet, unit = call.packets[packet_number], call.spectrum.units[unit_index]
    indices = np.asarray(packet.indices)
    steps = indices[unit.valid[indices]]
    if not len(steps):
        return None
    elements = replace(SourcePacket(packet.kind, steps).source(call.full_source), cone_model='frozen',
                       reference_phase_index=float(unit.cone_index))
    distance_m = support_sphere(elements).distance_m(call.receivers.positions_m)
    budget_pe = part_budget_pe(elements, unit, call.spectrum,
                               batch_charge_tolerance_pe=call.config.batch_charge_tolerance_pe)
    config = replace(call.config, batch_charge_tolerance_pe=budget_pe)
    if unit.fused:
        config = replace(config, pixel_face=config.fused_pixel_face, ring_nodes=config.fused_ring_nodes)
    light = LightUnit(elements=elements, segments=prompt.Segments.of_elements(elements), tables=unit.tables,
                      config=config)
    return PacketPart(packet_number, unit_index, light=light, receivers=np.flatnonzero(distance_m <= call.radius_m),
                      budget_pe=budget_pe)


def part_budget_pe(part: SpectralLightElements, unit: BandUnit, spectrum: SecondarySpectrum, *,
                   batch_charge_tolerance_pe: float) -> float:
    r""":math:`\epsilon_{p,u}`: the share of the part in the light of every band of its unit.

    .. math::
        \epsilon_{p,u} = \sum_{b \in u} \frac{\epsilon}{B}\,
                         \frac{\sum_{i \in E_{p,u}} c_{0,i}}{C_{0,b}} .

    Example
    -------
    A part that carries all the light of a one-band unit has the budget
    :math:`\epsilon / B`:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> spectrum = secondary_spectrum(example_kernel([[3.0, 0.0, 0.0]]), event, fuse_bands=False)
    >>> unit = spectrum.units[0]
    >>> whole = event.subset(unit.valid)
    >>> round(part_budget_pe(whole, unit, spectrum, batch_charge_tolerance_pe=3.2e-5) / (3.2e-5 / 32), 12)
    1.0
    """
    budget_pe = 0.
    for band in unit.bands:
        budget_pe += (batch_charge_tolerance_pe / spectrum.bands
                      * float(part.coefficient0.sum() / spectrum.light_c0[band]))
    return budget_pe


def example_secondary_call(*, fuse_bands: bool = False) -> SecondaryCall:
    r"""The call of the examples: the example muon event on two OMs with synthetic glass tables.

    The OM at 600 m is out of reach of every packet (:math:`R = 400` m), and
    :math:`\epsilon` = 1e-6 pe.

    Parameters
    ----------
    fuse_bands : bool
        One fused unit, as in :func:`secondary_spectrum`.

    Example
    -------
    >>> call = example_secondary_call()
    >>> [packet.kind for packet in call.packets], call.receivers.positions_m[:, 0].tolist()
    (['primary', 'late', 'shower', 'soft', 'soft'], [3.0, 600.0])
    """
    from ..examples.glass_tables import example_glass_kernel
    from .muon_packets import example_muon_event, partition_muon

    event, ancestry = example_muon_event()
    kernel = example_glass_kernel([[3.0, 0.0, 0.0], [600.0, 0.0, 0.0]])
    return SecondaryCall(
        kernel, event, partition_muon(event, ancestry, primary_uid=1),
        receivers=secondary_receivers(kernel, np.arange(2), np.zeros(2)),
        spectrum=secondary_spectrum(kernel, event, fuse_bands=fuse_bands), config=grouped_config(None),
        radius_m=DEFAULT_RADIUS_M)
