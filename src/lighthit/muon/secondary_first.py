r"""Order 1 of the secondary packets of a muon, one grouped call per packet and unit.

Why
---
The secondaries of a muon are most of its steps (on the muon of
``notebooks/muon_secondaries.ipynb``: 18 665 of 22 954 steps) and they lie
along the whole track. The grouped order-1 algorithm
(:func:`lighthit.prompt.order1`) compresses its elements into pencils and
groups them per OM; on all secondaries of a 1 TeV muon at once its pencil
table would need 15.5 GB of scratch per OM block (``docs/muon-route.md``).
Here order 1 is computed one packet (:mod:`lighthit.muon.muon_packets`) at a
time, on the OMs that the packet's support sphere can reach, and summed.
The primary muon has its own order 1 (:mod:`lighthit.muon.muon_integral`);
order 0 and orders :math:`\ge 2` are computed elsewhere.

Notation
--------
As in :mod:`lighthit.prompt`:

=========================  =====================================  ======
symbol                     name in the code                       unit
=========================  =====================================  ======
:math:`p`                  a secondary packet, ``packets[p]``     --
:math:`j`                  an OM of ``receiver_indices``          --
:math:`b,\ B`              wavelength node, their number          1
:math:`n_b,\ n_{max}`      phase index at node :math:`b`, its     1
                           largest value
:math:`i`                  a step of the event, primary included  --
:math:`V_b`                steps with :math:`\beta_i n_{max} > 1`
                           and :math:`\beta_i n_b > 1`,
                           ``band_valid[b]``
:math:`u`                  a unit of bands computed together      --
                           (:func:`lighthit.prompt_units
                           .band_units`)
:math:`n_u`                phase index of the frozen cone of      1
                           unit :math:`u`, ``cone_index``
:math:`E_{p,u}`            steps of packet :math:`p` that emit    --
                           in unit :math:`u`
:math:`C_{0,b}`            :math:`\sum_{i \in V_b} c_{0,i}`,      ph nm
                           ``light_c0[b]``
:math:`\epsilon`           ``batch_charge_tolerance_pe``          pe
:math:`\epsilon_{p,u}`     budget of a part, ``budget_pe``        pe
:math:`R`                  ``radius_m``                           m
:math:`J_{p,u}`            OMs of a part                          --
:math:`q_{1,p,u,j}`        order 1 of a part at OM :math:`j`      pe
:math:`Q_{p,j}`            full-spectrum charge of packet         pe
                           :math:`p` at OM :math:`j` (common
                           charge)
=========================  =====================================  ======

Method
------
1. **Optics** (:func:`secondary_spectrum`): the tables of the wavelength
   nodes (:func:`lighthit.prompt.spectral_tables`), the acceptance
   polynomial, the time edges of the kernel; the steps :math:`V_b` that emit
   at every node, their light :math:`C_{0,b}`, and the units: one per band,
   or with ``fuse_bands`` one fused unit of the steps that emit in every
   band (cone at the :math:`s_0`-weighted mean index, faces and rings of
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
   budget.
3. **Order 1 of a part** (:func:`part_order1`): the grouped algorithm of
   :func:`lighthit.prompt.order1` (no screen; the pencil geometry shared
   between pencils at one point) at :math:`J_{p,u}`.
4. **Sum** over the packets in turn (:func:`packets_in_turn`),

   .. math::
       q_{1,j} = \sum_p \sum_u q_{1,p,u,j}, \qquad
       h_{1,j} = \sum_p \sum_u h_{1,p,u,j} .

**Common charge.** The time budget of a band in the grouped algorithm adds
:math:`10^{-3}\,\lvert Q_j\rvert/B` (``receiver_prompt.COMMON_CHARGE_BUDGET``),
:math:`Q_j` the last full-spectrum charge at OM :math:`j` stored on the
kernel (``kernel._first_entry_common_charge``). Here every packet has its
own :math:`Q_{p,j}`, zero at its first unit: the fused unit of a packet sets
it, and the band units of the same packet that follow read it. Without
fusion no unit is full-spectrum and :math:`Q_{p,j} = 0`. After the call the
kernel keeps the array of the last packet computed. So the time budget of a
band unit depends on the full-spectrum charge of its own packet only, and a
later call on the same kernel starts from the array this call left.

**Omission of weak packets** (``skip_epsilon > 0``, :func:`units_with_skips`;
:mod:`lighthit.muon.packet_skip`). Unit by unit, every packet gets an upper
bound :math:`U_{p,j}` of its all-time order 1 at every OM it reaches. At an
OM the packets with the largest bounds that cover ``skip_seed_fraction`` of
:math:`\sum_p U_{p,j}` are computed first (the seed, charge
:math:`S_j`); others are left out while

.. math::
    \sum_{p\ \text{left out}} U_{p,j} \le \epsilon_s\, S_j ,

and the rest are computed. Order 1 of the grouped algorithm is a
nonnegative sum, so the charge left out at an OM is at most
:math:`\epsilon_s` times the computed charge. The computed parts are those
of steps 2-3; only the order of the sum changes.

Docs: ``docs/muon-secondaries.md``; the settings of the route in
``docs/muon-route.md`` and ``docs/route-speed.md``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from .. import prompt
from ..prompt_units import BandUnit, band_units
from ..sources import SpectralLightElements
from .muon_packets import SourcePacket, support_sphere

if TYPE_CHECKING:
    from ..receiver_segment import Order1Result
    from ..transport import TransportKernel

__all__ = ["SecondaryReceivers", "SecondarySpectrum", "PacketPart", "SecondarySums", "PartOrder1",
           "SecondaryFirst", "secondary_receivers", "secondary_spectrum", "packet_part", "part_order1",
           "packets_in_turn", "SkipPlan", "SkipCall", "skip_plan", "stage_order1", "unit_with_skips",
           "units_with_skips", "evaluate_secondary_first", "CERTIFICATE_ROUNDOFF"]

#: Relative slack of the check of the omission certificate. The skips are
#: chosen with the omitted bounds summed one by one (``packet_skip
#: .select_skips``) and checked with the same bounds summed by numpy; two
#: orders of a sum of :math:`P` nonnegative terms differ by at most
#: :math:`2(P - 1)\,u` relative, :math:`u = 2^{-53}`, which stays below
#: :math:`10^{-9}` up to :math:`P = 4.5\cdot 10^6` packets.
CERTIFICATE_ROUNDOFF = 1e-9


# ---------------------------------------------------------------------------
# Intermediate results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SecondaryReceivers:
    """The OMs of the call.

    Attributes
    ----------
    indices : (J,) int array
        OMs of the kernel, each once.
    positions_m : (J, 3) array
        Their centres, m.
    looks : (J, 3) array
        Their looks (inward normals of the glass).
    areas_m2 : (J,) array
        Their effective areas, m\\ :sup:`2`.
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
        :func:`lighthit.prompt.spectral_tables` of the kernel.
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
    band_valid: list
    light_c0: list
    units: list

    @property
    def bands(self) -> int:
        """:math:`B`."""
        return len(self.tables["wavelength_nm"])


@dataclass(frozen=True)
class PacketPart:
    r"""Steps of a packet in a unit, its OMs and settings (step 2).

    Attributes
    ----------
    elements : lighthit.sources.SpectralLightElements
        :math:`E_{p,u}`, cone frozen at :math:`n_u`.
    receivers : (W,) int array
        :math:`J_{p,u}`, positions in :class:`SecondaryReceivers`.
    segments : lighthit.prompt.Segments
        Their segments.
    budget_pe : float
        :math:`\epsilon_{p,u}`, pe.
    config : lighthit.prompt.PromptConfig
        The grouped settings with :math:`\epsilon_{p,u}` (and the fused faces
        and rings for the fused unit).
    """
    elements: SpectralLightElements
    receivers: np.ndarray
    segments: prompt.Segments
    budget_pe: float
    config: prompt.PromptConfig


@dataclass
class SecondarySums:
    r"""Order 1 summed over the computed parts, and the records per unit (step 4).

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_1`, pe.
    bins_pe : (J, E - 1) array
        :math:`h_1`, pe.
    omission_pe : (J, 2) array
        ``order1_batch_omission`` of the grouped algorithm, summed.
    band_rows : list of dict
        Per band: its elements, charge and times.
    fused_row : dict or None
        The same for the fused unit.
    common_charge : dict of (J,) arrays
        :math:`Q_{p,j}` per packet number.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    omission_pe: np.ndarray
    band_rows: list
    fused_row: dict | None
    common_charge: dict = field(default_factory=dict)

    def record(self, unit: BandUnit, key: str, value) -> None:
        """Add ``value`` to entry ``key`` of the row of ``unit``."""
        target = self.fused_row if unit.fused else self.band_rows[unit.bands[0]]
        target[key] += value


class PartOrder1(NamedTuple):
    """Order 1 of one part (step 3).

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_{1,p,u}` at every OM of the call (0 outside the part's OMs), pe.
    metadata : dict
        The metadata of :func:`lighthit.prompt.order1`, arrays as lists.
    """
    charge_pe: np.ndarray
    metadata: dict


class SecondaryFirst(NamedTuple):
    """Order 1 of the secondaries at the OMs of the call.

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_1`, pe.
    bins_pe : (J, E - 1) array
        :math:`h_1`, pe per bin of ``kernel.config.relative_time_edges_ns``.
    metadata : dict
        Packets, bands, settings, times; ``packet_skip`` with the omission
        certificate when ``skip_epsilon > 0``.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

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

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> oms = secondary_receivers(example_kernel([[3.0, 0.0, 0.0], [0.0, 5.0, 0.0]]), np.array([1]), np.zeros(1))
    >>> oms.positions_m.tolist()
    [[0.0, 5.0, 0.0]]
    """
    ids = np.asarray(receiver_indices)
    origins = np.ascontiguousarray(time_origin_ns, float)
    if (ids.ndim != 1 or ids.dtype.kind not in 'iu' or
            origins.shape != ids.shape or not np.isfinite(origins).all() or
            np.any(ids < 0) or np.any(ids >= len(kernel.detector.positions_m)) or
            len(np.unique(ids)) != len(ids)):
        raise ValueError('unique receiver indices and one finite origin per receiver required')
    return SecondaryReceivers(indices=ids, positions_m=np.ascontiguousarray(kernel.detector.positions_m[ids], float),
                              looks=np.ascontiguousarray(-kernel.detector.orientations[ids], float),
                              areas_m2=np.ascontiguousarray(kernel.detector.effective_area_m2[ids], float),
                              origins_ns=origins)


def secondary_spectrum(kernel: TransportKernel, full_source: SpectralLightElements, *,
                       fuse_bands: bool) -> SecondarySpectrum:
    r"""Optics, the steps of every band and the units (step 1).

    .. math::
        V_b = \{i : \beta_i n_{max} > 1,\ \beta_i n_b > 1\}, \qquad
        C_{0,b} = \sum_{i \in V_b} c_{0,i} .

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
    """
    tables = prompt.spectral_tables(kernel)
    common_valid = full_source.beta * float(np.max(tables['phase_index'])) > 1.
    band_valid = [common_valid & (full_source.beta * phase > 1.) for phase in tables['phase_index']]
    return SecondarySpectrum(
        tables=tables, polynomial=prompt.acceptance_polynomial(kernel.acceptance()['alpha']),
        edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float), common_valid=common_valid,
        band_valid=band_valid, light_c0=[float(full_source.coefficient0[valid].sum()) for valid in band_valid],
        units=band_units(tables, band_valid, fuse=fuse_bands))


def packet_part(full_source: SpectralLightElements, packet: SourcePacket, unit: BandUnit, selected: np.ndarray, *,
                receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
                radius_m: float) -> PacketPart:
    r"""The steps of a packet in a unit, the OMs they reach and the budget (step 2).

    .. math::
        J_{p,u} = \{j : \lvert\mathbf x_j - \mathbf c_{p,u}\rvert - r_{p,u} \le R\}, \qquad
        \epsilon_{p,u} = \sum_{b \in u} \frac{\epsilon}{B}\,
                         \frac{\sum_{i \in E_{p,u}} c_{0,i}}{C_{0,b}} .

    Parameters
    ----------
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event.
    packet : lighthit.muon.muon_packets.SourcePacket
        The packet :math:`p`.
    unit : lighthit.prompt_units.BandUnit
        The unit :math:`u`.
    selected : (K,) int array
        :math:`E_{p,u}`: the steps of the packet in ``unit.valid``, in any
        order (:meth:`lighthit.muon.muon_packets.SourcePacket.source` sorts
        them).
    receivers : SecondaryReceivers
        The OMs of the call.
    spectrum : SecondarySpectrum
        :math:`B` and :math:`C_{0,b}`.
    config : lighthit.prompt.PromptConfig
        Grouped settings with :math:`\epsilon`; the fused unit takes
        ``fused_pixel_face`` and ``fused_ring_nodes`` as its faces and rings.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    PacketPart

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event, partition_muon
    >>> event, ancestry = example_muon_event()
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [600.0, 0.0, 0.0]])
    >>> spectrum = secondary_spectrum(kernel, event, fuse_bands=False)
    >>> shower = partition_muon(event, ancestry, primary_uid=1)[2]
    >>> part = packet_part(event, shower, spectrum.units[0], shower.indices,
    ...                    receivers=secondary_receivers(kernel, np.arange(2), np.zeros(2)), spectrum=spectrum,
    ...                    config=prompt.PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6), radius_m=400.0)
    >>> part.receivers.tolist(), f"{part.budget_pe:.3g}"
    ([0], '3.07e-09')
    """
    part = SourcePacket(packet.kind, selected).source(full_source)
    part = replace(part, cone_model='frozen', reference_phase_index=float(unit.cone_index))
    work = np.flatnonzero(support_sphere(part).distance_m(receivers.positions_m) <= radius_m)
    budget = 0.
    for band in unit.bands:
        budget += (config.batch_charge_tolerance_pe / spectrum.bands
                   * float(part.coefficient0.sum() / spectrum.light_c0[band]))
    settings = (replace(config, pixel_face=config.fused_pixel_face, ring_nodes=config.fused_ring_nodes)
                if unit.fused else config)
    return PacketPart(elements=part, receivers=work, segments=prompt.Segments.of_elements(part), budget_pe=budget,
                      config=replace(settings, batch_charge_tolerance_pe=budget))


def part_order1(kernel: TransportKernel, part: PacketPart, *, unit: BandUnit, number: int, targets: np.ndarray,
                receivers: SecondaryReceivers, spectrum: SecondarySpectrum, sums: SecondarySums) -> PartOrder1:
    r"""Order 1 of one part at the OMs ``targets``, added to the sums (step 3).

    The grouped algorithm of :func:`lighthit.prompt.order1` without screen,
    with :math:`Q_{p,j}` of packet ``number`` as the kernel's common charge.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    part : PacketPart
        Step 2.
    unit : lighthit.prompt_units.BandUnit
        Its unit.
    number : int
        The packet's position in ``packets``.
    targets : (W,) int array
        OMs to compute, positions in :class:`SecondaryReceivers`.
    receivers : SecondaryReceivers
        The OMs of the call.
    spectrum : SecondarySpectrum
        Polynomial and edges.
    sums : SecondarySums
        Updated in place: charge, bins, omissions, the row of the unit,
        :math:`Q_{p,j}`.

    Returns
    -------
    PartOrder1

    Example
    -------
    ``tests/test_secondary_first.py``: one packet equals
    :func:`lighthit.prompt.order1` of its steps.
    """
    count = len(receivers.indices)
    kernel._first_entry_common_charge = sums.common_charge.setdefault(number, np.zeros(count))
    result: Order1Result = prompt.order1(
        algorithm='grouped', kernel=kernel, elements=part.elements, segments=part.segments,
        positions_m=receivers.positions_m, looks=receivers.looks, areas_m2=receivers.areas_m2,
        origins_ns=receivers.origins_ns, work=targets, tables=unit.tables, polynomial=spectrum.polynomial,
        edges_ns=spectrum.edges_ns, config=part.config, order0_charge=np.zeros(count), reuse_geometry=True)
    sums.charge_pe[:] += result.charge
    sums.bins_pe[:] += result.bins
    sums.omission_pe[:] += result.metadata.get('order1_batch_omission', 0.)
    sums.record(unit, 'charge_pe_per_om', result.charge)
    return PartOrder1(charge_pe=result.charge,
                      metadata={key: value.tolist() if isinstance(value, np.ndarray) else value
                                for key, value in result.metadata.items()})


def packets_in_turn(kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
                    receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
                    radius_m: float, sums: SecondarySums, progress: Callable | None = None) -> list[dict]:
    r"""Every secondary packet in turn, every unit of it (steps 2-4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The packets; the ``"primary"`` one is skipped.
    receivers, spectrum : SecondaryReceivers, SecondarySpectrum
        Steps 1.
    config : lighthit.prompt.PromptConfig
        Grouped settings with :math:`\epsilon`.
    radius_m : float
        :math:`R`, m.
    sums : SecondarySums
        Updated in place.
    progress : callable, optional
        Called with ``("secondary first packet", row)`` after every packet.

    Returns
    -------
    list of dict
        One row per secondary packet: its elements, OMs, times and units.

    Example
    -------
    ``tests/test_secondary_first.py`` and ``tests/test_muon_axial_first.py``.
    """
    rows = []
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        row = dict(packet=number, kind=packet.kind, family_uid=packet.family_uid,
                   elements=len(packet.indices), prompt_receivers=0,
                   first_compile_cpu_s=0., first_apply_cpu_s=0., wavelengths=[])
        touched = np.zeros(len(receivers.indices), bool)
        for unit in spectrum.units:
            # 2. the part of the packet in this unit
            selected = np.asarray(packet.indices)[unit.valid[packet.indices]]
            if not len(selected):
                continue
            started = process_time()
            part = packet_part(full_source, packet, unit, selected, receivers=receivers, spectrum=spectrum,
                               config=config, radius_m=radius_m)
            compile_cpu = process_time() - started
            row['first_compile_cpu_s'] += compile_cpu
            sums.record(unit, 'first_compile_cpu_s', compile_cpu)
            sums.record(unit, 'secondary_elements', len(part.elements))
            band_row = dict(wavelength_nm=[float(spectrum.tables['wavelength_nm'][b]) for b in unit.bands]
                            if unit.fused else float(spectrum.tables['wavelength_nm'][unit.bands[0]]),
                            source_elements=len(part.elements), receivers=len(part.receivers),
                            batch_charge_tolerance_pe=part.budget_pe, compile_cpu_s=compile_cpu,
                            apply_cpu_s=0.)
            # 3. its order 1, added to the sums (4)
            if len(part.receivers):
                started = process_time()
                result = part_order1(kernel, part, unit=unit, number=number, targets=part.receivers,
                                     receivers=receivers, spectrum=spectrum, sums=sums)
                apply_cpu = process_time() - started
                touched[part.receivers] = True
                row['first_apply_cpu_s'] += apply_cpu
                sums.record(unit, 'first_apply_cpu_s', apply_cpu)
                band_row.update(apply_cpu_s=apply_cpu, prompt_metadata=result.metadata)
            row['wavelengths'].append(band_row)
        row['prompt_receivers'] = int(touched.sum())
        rows.append(row)
        if progress:
            progress('secondary first packet', row)
    return rows


@dataclass
class SkipPlan:
    r"""The plan of the omission (step 2 with omission, part a).

    Attributes
    ----------
    secondary : list of int
        Positions in ``packets`` of the secondary packets; ``packet_row``
        below counts them.
    selections : list of list
        :math:`E_{p,u}` of every packet and unit (``None`` when empty).
    reach : (U, P, J) bool array
        The OMs :math:`J_{p,u}` of every part.
    bounds : (U, P, J) array
        :math:`U_{p,j}` of every unit, 0 outside :math:`J_{p,u}`, pe.
    cost : (U, P) array
        Steps of every part.
    plan_cpu_s : float
        CPU time of the plan, s.
    """
    secondary: list
    selections: list
    reach: np.ndarray
    bounds: np.ndarray
    cost: np.ndarray
    plan_cpu_s: float


@dataclass
class SkipCall:
    """The inputs of one call with omission, and its records per packet.

    Attributes
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The packets.
    receivers, spectrum : SecondaryReceivers, SecondarySpectrum
        Step 1.
    config : lighthit.prompt.PromptConfig
        Grouped settings with :math:`\\epsilon`.
    radius_m : float
        :math:`R`, m.
    sums : SecondarySums
        Updated in place.
    rows : list of dict
        One row per secondary packet, as :func:`packets_in_turn`.
    touched : (P, J) bool array
        The OMs computed for every packet.
    """
    kernel: TransportKernel
    full_source: SpectralLightElements
    packets: list
    receivers: SecondaryReceivers
    spectrum: SecondarySpectrum
    config: prompt.PromptConfig
    radius_m: float
    sums: SecondarySums
    rows: list
    touched: np.ndarray


def skip_plan(call: SkipCall) -> SkipPlan:
    r"""The OMs, cost and bound :math:`U_{p,j}` of every packet and unit (part a).

    For every packet and unit the part of step 2 gives the OMs it reaches
    and its cost (its steps). The bound of a unit is the sum over its bands
    of :func:`lighthit.muon.packet_skip.packet_first_bounds` (the smaller of
    a finite-ray and an infinite-line bound per step and band) on the steps
    of the packet in a pool: the fused unit's steps with its frozen cone,
    and for the band units the steps that emit in some band but not in all
    (the bright fused steps cannot certify the small charge of a band unit).

    Parameters
    ----------
    call : SkipCall
        The inputs; ``call.sums`` records the steps of every unit.

    Returns
    -------
    SkipPlan

    Example
    -------
    ``tests/test_packet_skip.py``.
    """
    from .packet_skip import bound_constants, packet_first_bounds
    units = call.spectrum.units
    packets, receivers, spectrum = call.packets, call.receivers, call.spectrum
    secondary = [number for number, packet in enumerate(packets) if packet.kind != 'primary']
    n_packet, n_receiver, n_unit = len(secondary), len(receivers.indices), len(units)
    selections = [[None] * n_unit for _ in secondary]
    reach = np.zeros((n_unit, n_packet, n_receiver), bool)
    bounds = np.zeros((n_unit, n_packet, n_receiver))
    cost = np.zeros((n_unit, n_packet))
    constants = bound_constants(call.kernel)
    receiver_radius = call.kernel._receiver_contract()['radius_m']
    if units[0].fused:
        bound_pools = [([0], units[0].valid),
                       (list(range(1, n_unit)), spectrum.common_valid & ~units[0].valid)]
    else:
        bound_pools = [(list(range(n_unit)), spectrum.common_valid)]
    plan_cpu = process_time()
    for packet_row, number in enumerate(secondary):
        packet = packets[number]
        for unit_index, unit in enumerate(units):
            selected = np.asarray(packet.indices)[unit.valid[packet.indices]]
            if not len(selected):
                continue
            part = packet_part(call.full_source, packet, unit, selected, receivers=receivers, spectrum=spectrum,
                               config=call.config, radius_m=call.radius_m)
            selections[packet_row][unit_index] = selected
            reach[unit_index, packet_row, part.receivers] = True
            cost[unit_index, packet_row] = len(selected)
            call.sums.record(unit, 'secondary_elements', len(selected))
        for unit_indices, pool in bound_pools:
            targets = np.flatnonzero(reach[unit_indices, packet_row].any(0))
            if not len(targets):
                continue
            selected = np.asarray(packet.indices)[pool[packet.indices]]
            pooled = SourcePacket(packet.kind, selected).source(call.full_source)
            if units[unit_indices[0]].fused:
                pooled = replace(pooled, cone_model='frozen',
                                 reference_phase_index=float(units[unit_indices[0]].cone_index))
            per_band = packet_first_bounds(pooled, receivers.positions_m[targets], receivers.areas_m2[targets],
                                           spectrum.tables, constants, receiver_radius_m=receiver_radius)
            for unit_index in unit_indices:
                bounds[unit_index, packet_row, targets] = per_band[units[unit_index].bands].sum(0)
    bounds[~reach] = 0.
    return SkipPlan(secondary=secondary, selections=selections, reach=reach, bounds=bounds, cost=cost,
                    plan_cpu_s=process_time() - plan_cpu)


def stage_order1(call: SkipCall, plan: SkipPlan, *, packet_row: int, unit_index: int, targets: np.ndarray,
                 stage: str) -> np.ndarray:
    r"""Steps 2-3 of one packet in one unit at the OMs ``targets``, recorded in its row (parts b and d).

    Parameters
    ----------
    call : SkipCall
        The inputs and records.
    plan : SkipPlan
        Part a.
    packet_row : int
        The packet, a position in ``plan.secondary``.
    unit_index : int
        The unit.
    targets : (W,) int array
        OMs to compute.
    stage : str
        ``"seed"`` or ``"rest"``.

    Returns
    -------
    (J,) array
        :math:`q_{1,p,u}` at every OM of the call, pe.

    Example
    -------
    ``tests/test_packet_skip.py``.
    """
    number = plan.secondary[packet_row]
    packet, unit = call.packets[number], call.spectrum.units[unit_index]
    started = process_time()
    part = packet_part(call.full_source, packet, unit, plan.selections[packet_row][unit_index],
                       receivers=call.receivers, spectrum=call.spectrum, config=call.config,
                       radius_m=call.radius_m)
    compile_cpu = process_time() - started
    started = process_time()
    result = part_order1(call.kernel, part, unit=unit, number=number, targets=targets, receivers=call.receivers,
                         spectrum=call.spectrum, sums=call.sums)
    apply_cpu = process_time() - started
    call.touched[packet_row, targets] = True
    row = call.rows[packet_row]
    row['first_compile_cpu_s'] += compile_cpu
    row['first_apply_cpu_s'] += apply_cpu
    call.sums.record(unit, 'first_compile_cpu_s', compile_cpu)
    call.sums.record(unit, 'first_apply_cpu_s', apply_cpu)
    row['wavelengths'].append(dict(
        wavelength_nm=[float(call.spectrum.tables['wavelength_nm'][b]) for b in unit.bands],
        fused=unit.fused, stage=stage, source_elements=len(part.elements), receivers=len(targets),
        batch_charge_tolerance_pe=part.budget_pe, compile_cpu_s=compile_cpu,
        apply_cpu_s=apply_cpu, prompt_metadata=result.metadata))
    return result.charge_pe


def unit_with_skips(call: SkipCall, plan: SkipPlan, *, unit_index: int, epsilon: float,
                    seed_fraction: float) -> dict:
    r"""One unit: the seed packets, the omission, the rest and the certificate (parts b-e).

    b. the seed of every OM (:func:`lighthit.muon.packet_skip.seed_packets`)
       is computed, its charge :math:`S_j`;
    c. the packets left out (:func:`lighthit.muon.packet_skip.select_skips`);
    d. the rest is computed;
    e. the certificate :math:`\sum_{p\ \text{left out}} U_{p,j} \le
       \epsilon_s S_j` at every OM, checked with the slack
       :data:`CERTIFICATE_ROUNDOFF`; a ``RuntimeError`` if it fails.

    Parameters
    ----------
    call : SkipCall
        The inputs and records.
    plan : SkipPlan
        Part a.
    unit_index : int
        The unit.
    epsilon : float
        :math:`\epsilon_s`.
    seed_fraction : float
        Share of :math:`\sum_p U_{p,j}` covered by the seed.

    Returns
    -------
    dict
        The certificate row of the unit: pairs, seeds, skips, the largest
        omitted bound over the seed charge.

    Example
    -------
    ``tests/test_packet_skip.py``.
    """
    from .packet_skip import seed_packets, select_skips
    unit = call.spectrum.units[unit_index]
    reach, bounds, cost = plan.reach[unit_index], plan.bounds[unit_index], plan.cost[unit_index]
    n_receiver = len(call.receivers.indices)
    # b. seeds
    seed = seed_packets(bounds, seed_fraction) & reach
    seed_charge = np.zeros(n_receiver)
    for packet_row in np.flatnonzero(seed.any(1)):
        seed_charge += stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                                    targets=np.flatnonzero(seed[packet_row]), stage='seed')
    # c. omission
    skip = select_skips(bounds, cost, seed, seed_charge, epsilon) & reach
    # d. the rest
    rest = reach & ~seed & ~skip
    for packet_row in np.flatnonzero(rest.any(1)):
        stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                     targets=np.flatnonzero(rest[packet_row]), stage='rest')
    # e. certificate: sum of the omitted bounds <= epsilon * seed charge at every OM
    omitted = np.where(skip, bounds, 0.).sum(0)
    ratio = np.divide(omitted, seed_charge, out=np.zeros(n_receiver), where=seed_charge > 0)
    if (np.any((omitted > 0) & ~(seed_charge > 0))
            or ratio.max(initial=0.) > epsilon * (1 + CERTIFICATE_ROUNDOFF)):
        raise RuntimeError('packet omission certificate violated')
    computed = reach & ~skip
    return dict(wavelength_nm=[float(call.spectrum.tables['wavelength_nm'][b]) for b in unit.bands],
                fused=unit.fused,
                pairs=int(reach.sum()), seed_pairs=int(seed.sum()),
                skipped_pairs=int(skip.sum()),
                skipped_elements_x_receivers=float((cost[:, None] * skip).sum()),
                elements_x_receivers=float((cost[:, None] * reach).sum()),
                packets_fully_skipped=int((reach.any(1) & ~computed.any(1)).sum()),
                max_omitted_bound_over_seed_charge=float(ratio.max(initial=0.)),
                omitted_bound_pe=omitted.tolist(), seed_charge_pe=seed_charge.tolist())


def units_with_skips(kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
                     receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
                     radius_m: float, sums: SecondarySums, epsilon: float, seed_fraction: float,
                     progress: Callable | None = None) -> tuple[list[dict], dict]:
    r"""Unit by unit, the seed packets of every OM, then the others not left out (steps 2-4 with omission).

    a. the plan (:func:`skip_plan`): OMs, cost and bound of every packet and
       unit;
    b.-e. unit by unit (:func:`unit_with_skips`): the seeds, the omission,
       the rest and the certificate;
    f. the OMs computed for every packet.

    Parameters
    ----------
    kernel, full_source, packets, receivers, spectrum, config, radius_m, sums, progress
        As :func:`packets_in_turn`; ``progress`` is called with
        ``("secondary first unit", row)`` after every unit.
    epsilon : float
        :math:`\epsilon_s`, in [0, 1).
    seed_fraction : float
        Share of :math:`\sum_p U_{p,j}` covered by the seed, in (0, 1].

    Returns
    -------
    rows : list of dict
        One row per secondary packet, as :func:`packets_in_turn`, with the
        stage (``"seed"`` or ``"rest"``) of every part.
    certificate : dict
        Per unit: pairs, seeds, skips, the largest omitted bound over the
        seed charge; ``epsilon``, ``seed_fraction``.

    Example
    -------
    ``tests/test_packet_skip.py``.
    """
    secondary = [number for number, packet in enumerate(packets) if packet.kind != 'primary']
    rows = [dict(packet=number, kind=packets[number].kind,
                 family_uid=packets[number].family_uid,
                 elements=len(packets[number].indices), prompt_receivers=0,
                 first_compile_cpu_s=0., first_apply_cpu_s=0., wavelengths=[])
            for number in secondary]
    call = SkipCall(kernel=kernel, full_source=full_source, packets=packets, receivers=receivers,
                    spectrum=spectrum, config=config, radius_m=radius_m, sums=sums, rows=rows,
                    touched=np.zeros((len(secondary), len(receivers.indices)), bool))

    # a. plan
    plan = skip_plan(call)

    # b.-e. unit by unit
    certificate = []
    for unit_index in range(len(spectrum.units)):
        if not plan.reach[unit_index].any():
            continue
        row = unit_with_skips(call, plan, unit_index=unit_index, epsilon=epsilon, seed_fraction=seed_fraction)
        certificate.append(row)
        if progress:
            progress('secondary first unit', {key: value for key, value in row.items()
                                              if not isinstance(value, list) or key == 'wavelength_nm'})

    # f. OMs computed per packet
    for packet_row, row in enumerate(rows):
        row['prompt_receivers'] = int(call.touched[packet_row].sum())
    return rows, dict(epsilon=epsilon, seed_fraction=seed_fraction, plan_and_bound_cpu_s=plan.plan_cpu_s,
                      bands=certificate,
                      certificate=('per evaluation unit and receiver, omitted all-time Q1 <= sum of '
                                   'rigorous packet bounds <= epsilon * computed seed Q1 of that '
                                   'receiver, for the supplied positive spectral quadrature'),
                      bound='min(finite-ray, infinite-line) per element and band; track_first_bounds')


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def evaluate_secondary_first(kernel: TransportKernel, full_source: SpectralLightElements,
                             packets: list[SourcePacket], receiver_indices: np.ndarray,
                             time_origin_ns: np.ndarray, *, radius_m: float = 400.,
                             config: prompt.PromptConfig | None = None, progress: Callable | None = None,
                             skip_epsilon: float = 0., skip_seed_fraction: float = .5,
                             fuse_bands: bool = False) -> SecondaryFirst:
    r"""Order 1 of the secondary packets at the OMs ``receiver_indices`` (steps 1-4 of the module docstring).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    full_source : lighthit.sources.SpectralLightElements
        All steps of the event, ``cone_model="spectral"``; the primary's
        steps enter :math:`C_{0,b}` only.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The packets (:func:`lighthit.muon.muon_packets.partition_muon` or
        :func:`lighthit.muon.muon_packets.axial_packets`); the
        ``"primary"`` packet is skipped.
    receiver_indices : (J,) int array
        OMs of the kernel, each once.
    time_origin_ns : (J,) array
        Clock origin per OM, ns.
    radius_m : float
        :math:`R`, m. 400 m is ``JointMuonConfig.prompt_radius_m``, not
        measured; ``python scripts/muon_secondaries_settings.py --vary
        radius_m --values 50 100 200 400`` measures it
        (``docs/muon-secondaries.md``, "Numbers to measure").
    config : lighthit.prompt.PromptConfig, optional
        Settings of the grouped algorithm (``element_method`` ``"auto"`` or
        ``"grouped"``; the screen is switched off). Default:
        ``PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6)``, the
        :math:`\epsilon` of the muon route, not measured; ``--vary
        batch_charge_tolerance_pe`` of the same script measures it.
    progress : callable, optional
        Called after every packet (or unit, with omission).
    skip_epsilon : float
        :math:`\epsilon_s` of the omission of weak packets, in [0, 1); 0:
        every packet is computed.
    skip_seed_fraction : float
        Share of the bounds covered by the seed, in (0, 1]; 0.5 is
        ``JointMuonConfig.first_skip_seed_fraction``, not measured (the
        certificate holds for any value, the time changes); ``--vary
        skip_seed_fraction`` of the same script measures it.
    fuse_bands : bool
        One fused unit for the steps that emit in every band.

    Returns
    -------
    SecondaryFirst
        :math:`q_1`, :math:`h_1` and the metadata.

    Example
    -------
    ``tests/test_secondary_first.py`` (a packet equals
    :func:`lighthit.prompt.order1` of its steps); ``docs/muon-secondaries.md``.
    """
    # input checks
    if full_source.cone_model != 'spectral':
        raise ValueError('secondary first requires spectral cones')
    if not np.isfinite(radius_m) or radius_m <= 0.:
        raise ValueError('prompt packet radius must be finite and positive')
    if not (np.isfinite(skip_epsilon) and 0. <= skip_epsilon < 1.):
        raise ValueError('skip_epsilon must be finite and in [0, 1)')
    if not (np.isfinite(skip_seed_fraction) and 0. < skip_seed_fraction <= 1.):
        raise ValueError('skip_seed_fraction must be in (0, 1]')
    receivers = secondary_receivers(kernel, receiver_indices, time_origin_ns)
    config = config or prompt.PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6)
    if config.element_method not in ('auto', 'grouped'):
        raise ValueError('secondary first requires grouped prompt settings')
    config = replace(config, screen=False, element_method='grouped')

    # 1. optics and units
    spectrum = secondary_spectrum(kernel, full_source, fuse_bands=fuse_bands)
    count = len(receivers.indices)
    band_rows = [dict(wavelength_nm=float(wave), source_elements=int(valid.sum()),
                      secondary_elements=0, charge_pe_per_om=np.zeros(count),
                      first_compile_cpu_s=0., first_apply_cpu_s=0.)
                 for wave, valid in zip(spectrum.tables['wavelength_nm'], spectrum.band_valid)]
    fused_row = dict(bands=spectrum.units[0].bands, cone_phase_index=spectrum.units[0].cone_index,
                     pixel_face=int(config.fused_pixel_face), ring_nodes=int(config.fused_ring_nodes),
                     secondary_elements=0, charge_pe_per_om=np.zeros(count),
                     first_compile_cpu_s=0., first_apply_cpu_s=0.) if fuse_bands else None
    sums = SecondarySums(charge_pe=np.zeros(count), bins_pe=np.zeros((count, len(spectrum.edges_ns) - 1)),
                         omission_pe=np.zeros((count, 2)), band_rows=band_rows, fused_row=fused_row)

    # 2-4. the parts of the packets, their order 1, the sum
    began, cpu = perf_counter(), process_time()
    steps = dict(receivers=receivers, spectrum=spectrum, config=config, radius_m=radius_m, sums=sums,
                 progress=progress)
    if skip_epsilon > 0.:
        details, skip_meta = units_with_skips(kernel, full_source, packets, epsilon=float(skip_epsilon),
                                              seed_fraction=float(skip_seed_fraction), **steps)
    else:
        details = packets_in_turn(kernel, full_source, packets, **steps)

    for row in band_rows + ([fused_row] if fused_row else []):
        row['charge_pe_per_om'] = row['charge_pe_per_om'].tolist()
    metadata = dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - began,
        packets=details, wavelengths=band_rows, config=asdict(config),
        orders=[1], first_backend='grouped', prompt_radius_m=float(radius_m),
        receiver_indices=receivers.indices.tolist(), order1_batch_omission=sums.omission_pe.tolist(),
        compression_included_in_apply_cpu=True,
        source_representation=('original spectral secondary elements, grouped separately by packet; '
                               + ('one fused all-band unit plus per-band threshold remainders'
                                  if fuse_bands else 'one unit per band')),
        ballistic_computed=False, primary_computed=False,
        wavelength_yield_applied_twice=False,
        limitation='grouping, quadrature and batch omission of the grouped prompt solver',
        **({'fused_bands': fused_row} if fuse_bands else {}),
        **({'packet_skip': skip_meta} if skip_epsilon > 0. else {}))
    return SecondaryFirst(charge_pe=sums.charge_pe, bins_pe=sums.bins_pe, metadata=metadata)
