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
:math:`\epsilon_s`         ``skip_epsilon``, the relative               1
                           omission of weak packets
:math:`U_{p,j}`            upper bound of packet :math:`p` at           pe
                           OM :math:`j`
                           (:mod:`lighthit.muon.secondary_skip`)
:math:`s_{0,b}`            spectral weight of band :math:`b`,           1/nm
                           ``tables["s0w"]``; the cone index of
                           the fused unit is
                           :math:`\sum_b s_{0,b} n_b / \sum_b s_{0,b}`
                           (:func:`lighthit.prompt_units
                           .band_units`)
:math:`\epsilon_{p,u}`     budget of a part, ``budget_pe``              pe
:math:`R`                  ``radius_m``                                 m
:math:`J_{p,u}`            OMs of a part                                --
:math:`q_{1,p,u,j}`        order 1 of a part at OM :math:`j`            pe
:math:`Q_{p,j}`            full-spectrum charge of packet               pe
                           :math:`p` at OM :math:`j` (common
                           charge), ``sums.common_charge[p]``
:math:`c_{0,i}`            light of step :math:`i`,                     ph nm
                           ``full_source.coefficient0``
:math:`\beta_i`            velocity of step :math:`i`,                  1
                           ``full_source.beta``
:math:`\mathbf x_j`        centre of OM :math:`j`,                      m
                           ``receivers.positions_m``
:math:`\mathbf c_{p,u}`    centre of the support sphere of a            m
                           part, ``support_sphere(part)``
:math:`r_{p,u}`            its radius                                   m
:math:`h_{1,j}`            order 1 of the OM :math:`j` per              pe
                           time bin, ``bins_pe``
=========================  ===========================================  ======

Method
------
1. **Optics** (:func:`secondary_spectrum`): the tables of the wavelength
   nodes (:func:`lighthit.prompt.spectral_tables`), the acceptance
   polynomial, the time edges of the kernel; the steps :math:`V_b` that emit
   at every node, their light :math:`C_{0,b}`, and the units: one per band,
   or with ``fuse_bands`` one fused unit of the steps that emit in every
   band (cone at the :math:`s_{0,b}`-weighted mean index, faces and rings of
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

**Omission of weak packets** (``skip_epsilon > 0``) is a second method with
its own plan, seeds and certificate; it computes the same parts of steps 2-3
in another order and leaves out packets under a bound. It lives in
:mod:`lighthit.muon.secondary_skip` (:func:`lighthit.muon.secondary_skip
.units_with_skips`).

Docs: ``docs/muon-secondaries.md``; the settings of the route in
``docs/muon-route.md`` and ``docs/route-speed.md``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Callable, NamedTuple, TypedDict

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
           "packets_in_turn", "evaluate_secondary_first", "steps_in_unit", "packet_record", "Timed", "timed",
           "SecondaryCase", "example_secondary_case", "DEFAULT_RADIUS_M", "DEFAULT_BATCH_CHARGE_TOLERANCE_PE",
           "DEFAULT_SKIP_SEED_FRACTION"]


#: :math:`R`, m: the OMs farther than this from the support sphere of a part
#: are not computed. Not measured; ``python scripts/muon_secondaries_settings.py
#: --vary radius_m --values 50 100 200 400`` measures it
#: (``docs/muon-secondaries.md``, "Numbers to measure"). The value of
#: ``JointMuonConfig.prompt_radius_m``.
DEFAULT_RADIUS_M = 400.

#: :math:`\epsilon`, pe: the omission budget of the grouped algorithm of the
#: muon route. Not measured; ``--vary batch_charge_tolerance_pe`` of the
#: same script measures it.
DEFAULT_BATCH_CHARGE_TOLERANCE_PE = 1e-6

#: Share of :math:`\sum_p U_{p,j}` covered by the seed of the omission. Not
#: measured: the certificate holds for any value and the time changes;
#: ``--vary skip_seed_fraction`` of the same script measures it. The value of
#: ``JointMuonConfig.first_skip_seed_fraction``.
DEFAULT_SKIP_SEED_FRACTION = .5


# ---------------------------------------------------------------------------
# Intermediate results
# ---------------------------------------------------------------------------

class PartEntry(TypedDict, total=False):
    """The entry of a part in the ``wavelengths`` of its packet's record.

    ``prompt_metadata`` is absent for a part with no OM to compute and
    ``stage`` (``"seed"`` or ``"rest"``) outside the omission route.
    """
    wavelength_nm: list[float]
    fused: bool
    source_elements: int
    receivers: int
    batch_charge_tolerance_pe: float
    compile_cpu_s: float
    apply_cpu_s: float
    prompt_metadata: dict
    stage: str


class PacketRecord(TypedDict):
    """The record of a secondary packet that the metadata keeps (:func:`packet_record`)."""
    packet: int
    kind: str
    family_uid: int | None
    elements: int
    prompt_receivers: int
    first_compile_cpu_s: float
    first_apply_cpu_s: float
    wavelengths: list[PartEntry]


class BandRow(TypedDict):
    """The row of a band in ``metadata["wavelengths"]`` (:func:`band_rows_of`)."""
    wavelength_nm: float
    source_elements: int
    secondary_elements: int
    charge_pe_per_om: np.ndarray | list[float]
    first_compile_cpu_s: float
    first_apply_cpu_s: float


class FusedRow(TypedDict):
    """The row of the fused unit in ``metadata["fused_bands"]`` (:func:`fused_row_of`)."""
    bands: list[int]
    cone_phase_index: float
    pixel_face: int
    ring_nodes: int
    secondary_elements: int
    charge_pe_per_om: np.ndarray | list[float]
    first_compile_cpu_s: float
    first_apply_cpu_s: float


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
        Their looks, the unit vectors along which an OM looks at the arriving
        light (inward normals of the glass). ``detector.orientations`` is the
        axis of the OM pointing the other way, so look = -orientation, as in
        :class:`lighthit.prompt.PromptOMs`.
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
        ``order1_batch_omission`` of the grouped algorithm
        (:func:`lighthit.prompt.order1`), summed over the parts. Column 0:
        number of pencil batches skipped; column 1: charge omitted with them,
        pe. Column 1 is the quantity that the budget :math:`\epsilon` bounds.
    band_rows : list of BandRow
        Per band: its elements, charge and times (:func:`band_rows_of`).
    fused_row : FusedRow or None
        The same for the fused unit (:func:`fused_row_of`).
    common_charge : dict of (J,) arrays
        :math:`Q_{p,j}` per packet number.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    omission_pe: np.ndarray
    band_rows: list[BandRow]
    fused_row: FusedRow | None
    common_charge: dict[int, np.ndarray] = field(default_factory=dict)

    def record(self, unit: BandUnit, key: str, value) -> None:
        """Add ``value`` to entry ``key`` of the row of ``unit``."""
        target = self.fused_row if unit.fused else self.band_rows[unit.bands[0]]
        target[key] += value


@dataclass(frozen=True)
class PartOrder1:
    """Order 1 of one part (step 3).

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_{1,p,u}` at every OM of the call (0 outside the part's OMs), pe.
    bins_pe : (J, E - 1) array
        :math:`h_{1,p,u}`, pe per time bin.
    omission_pe : (J, 2) array
        ``order1_batch_omission`` of the part: skipped batches and omitted
        charge, pe (see :class:`SecondarySums`).
    metadata : dict
        The metadata of :func:`lighthit.prompt.order1`, arrays as lists.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    omission_pe: np.ndarray
    metadata: dict


class SecondaryFirst(NamedTuple):
    """Order 1 of the secondaries at the OMs of the call.

    A named tuple: it unpacks as ``charge_pe, bins_pe, metadata``.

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


@dataclass(frozen=True)
class Timed:
    """A value and the time its computation took.

    Attributes
    ----------
    value : object
        The result.
    cpu_s : float
        CPU time of the computation, s.
    wall_s : float
        Wall time of the computation, s.
    """
    value: object
    cpu_s: float
    wall_s: float


# ---------------------------------------------------------------------------
# Plumbing: clocks, records, checks
# ---------------------------------------------------------------------------

def timed(function: Callable, /, *args, **kwargs) -> Timed:
    """Call ``function(*args, **kwargs)`` and measure its CPU and wall time.

    Example
    -------
    >>> result = timed(sum, [1, 2, 3])
    >>> result.value, result.cpu_s >= 0., result.wall_s >= 0.
    (6, True, True)
    """
    cpu_start_s, wall_start_s = process_time(), perf_counter()
    value = function(*args, **kwargs)
    return Timed(value=value, cpu_s=process_time() - cpu_start_s, wall_s=perf_counter() - wall_start_s)


def steps_in_unit(packet: SourcePacket, valid: np.ndarray) -> np.ndarray:
    r""":math:`E_{p,u}`: the steps of ``packet`` that are ``True`` in ``valid``.

    Parameters
    ----------
    packet : lighthit.muon.muon_packets.SourcePacket
        The packet :math:`p`.
    valid : (N,) bool array
        ``unit.valid`` of a unit :math:`u`, or a pool of units.

    Returns
    -------
    (K,) int array
        Indices of the steps, in the order of ``packet.indices``.

    Example
    -------
    >>> packet = SourcePacket("shower", np.array([4, 2, 7]), 1)
    >>> valid = np.zeros(8, bool)
    >>> valid[[2, 7]] = True
    >>> steps_in_unit(packet, valid).tolist()
    [2, 7]
    """
    indices = np.asarray(packet.indices)
    return indices[valid[indices]]


def packet_record(packet_number: int, packet: SourcePacket) -> PacketRecord:
    """The record of a packet that the metadata keeps.

    Keys: ``packet`` (its position in ``packets``), ``kind``, ``family_uid``,
    ``elements`` (its steps), ``prompt_receivers`` (OMs computed, filled at
    the end), ``first_compile_cpu_s`` and ``first_apply_cpu_s`` (CPU time of
    step 2, the part, and of step 3, order 1, s, summed over its units) and ``wavelengths`` (one entry
    per part, in the order computed).

    Example
    -------
    >>> record = packet_record(3, SourcePacket("shower", np.array([4, 2, 7]), 1))
    >>> record["packet"], record["kind"], record["elements"], record["wavelengths"]
    (3, 'shower', 3, [])
    """
    return PacketRecord(packet=packet_number, kind=packet.kind, family_uid=packet.family_uid,
                        elements=len(packet.indices), prompt_receivers=0,
                        first_compile_cpu_s=0., first_apply_cpu_s=0., wavelengths=[])


def band_rows_of(spectrum: SecondarySpectrum, count: int) -> list[BandRow]:
    """One empty row per band: its wavelength, steps, charge and times.

    ``spectrum`` is step 1 and ``count`` the number of OMs :math:`J` of the call.

    Keys: ``wavelength_nm``, ``source_elements`` (steps :math:`V_b` of the
    event), ``secondary_elements`` (steps of the secondaries computed),
    ``charge_pe_per_om`` ((J,) array, pe), ``first_compile_cpu_s``,
    ``first_apply_cpu_s``.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> spectrum = secondary_spectrum(example_kernel([[3.0, 0.0, 0.0]]), example_muon_event()[0], fuse_bands=False)
    >>> rows = band_rows_of(spectrum, count=1)
    >>> len(rows), bool(rows[0]["wavelength_nm"] == spectrum.tables["wavelength_nm"][0]), rows[0]["secondary_elements"]
    (32, True, 0)
    """
    return [BandRow(wavelength_nm=float(wavelength_nm), source_elements=int(valid.sum()),
                    secondary_elements=0, charge_pe_per_om=np.zeros(count),
                    first_compile_cpu_s=0., first_apply_cpu_s=0.)
            for wavelength_nm, valid in zip(spectrum.tables['wavelength_nm'], spectrum.band_valid)]


def fused_row_of(spectrum: SecondarySpectrum, config: prompt.PromptConfig, count: int) -> FusedRow:
    """The empty row of the fused unit (the first unit of ``spectrum``).

    ``config`` holds the fused faces and rings, ``count`` is the number of OMs
    :math:`J` of the call.

    Keys: ``bands``, ``cone_phase_index`` (:math:`n_u`), ``pixel_face`` and
    ``ring_nodes`` (``fused_pixel_face`` and ``fused_ring_nodes`` of
    ``config``), then the keys of :func:`band_rows_of` that hold per unit.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> spectrum = secondary_spectrum(example_kernel([[3.0, 0.0, 0.0]]), example_muon_event()[0], fuse_bands=True)
    >>> row = fused_row_of(spectrum, prompt.PromptConfig(), count=1)
    >>> len(row["bands"]), row["secondary_elements"]
    (32, 0)
    """
    fused = spectrum.units[0]
    return FusedRow(bands=fused.bands, cone_phase_index=fused.cone_index,
                    pixel_face=int(config.fused_pixel_face), ring_nodes=int(config.fused_ring_nodes),
                    secondary_elements=0, charge_pe_per_om=np.zeros(count),
                    first_compile_cpu_s=0., first_apply_cpu_s=0.)


def empty_sums(spectrum: SecondarySpectrum, config: prompt.PromptConfig, *, count: int,
               fuse_bands: bool) -> SecondarySums:
    """The sums of step 4 before any part: zero charges, bins and rows.

    Parameters
    ----------
    spectrum : SecondarySpectrum
        Step 1: gives the bands and the edges of the bins.
    config : lighthit.prompt.PromptConfig
        Grouped settings; the fused faces and rings go into the fused row.
    count : int
        :math:`J`, the number of OMs of the call.
    fuse_bands : bool
        Whether the first unit of ``spectrum`` is fused (it then has a row).

    Returns
    -------
    SecondarySums

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> spectrum = secondary_spectrum(example_kernel([[3.0, 0.0, 0.0]]), example_muon_event()[0], fuse_bands=False)
    >>> sums = empty_sums(spectrum, prompt.PromptConfig(), count=1, fuse_bands=False)
    >>> sums.charge_pe.tolist(), sums.bins_pe.shape, sums.omission_pe.shape, sums.fused_row
    ([0.0], (1, 99), (1, 2), None)
    """
    return SecondarySums(
        charge_pe=np.zeros(count), bins_pe=np.zeros((count, len(spectrum.edges_ns) - 1)),
        omission_pe=np.zeros((count, 2)), band_rows=band_rows_of(spectrum, count),
        fused_row=fused_row_of(spectrum, config, count) if fuse_bands else None)


def arrays_as_lists(metadata: dict) -> dict:
    """``metadata`` with the arrays turned to lists, for the record.

    Example
    -------
    >>> arrays_as_lists({"a": np.array([1.0, 2.0]), "b": 3})
    {'a': [1.0, 2.0], 'b': 3}
    """
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in metadata.items()}


def record_times(row: PacketRecord | None, sums: SecondarySums, unit: BandUnit, *,
                 compile_cpu_s: float, apply_cpu_s: float) -> None:
    """Add the CPU times of steps 2 and 3 of a part to its packet's ``row`` and its unit's row.

    ``compile_cpu_s`` is the time of step 2 and ``apply_cpu_s`` that of step 3
    (0 for a part with no OM to compute). ``row`` may be
    ``None`` to record in the unit only.
    """
    if row is not None:
        row['first_compile_cpu_s'] += compile_cpu_s
        row['first_apply_cpu_s'] += apply_cpu_s
    sums.record(unit, 'first_compile_cpu_s', compile_cpu_s)
    sums.record(unit, 'first_apply_cpu_s', apply_cpu_s)


def record_part(record: PacketRecord, sums: SecondarySums, unit: BandUnit, spectrum: SecondarySpectrum,
                part: PacketPart, *, part_run: Timed, order_run: Timed | None) -> None:
    """Record a part: its steps in the row of the unit, its times and its entry in the packet's record.

    ``part_run`` is the timed step 2 (:func:`packet_part`) and ``order_run``
    the timed step 3 (:func:`order1_of_part`), ``None`` for a part with no OM
    to compute. The times are kept under the keys ``compile_cpu_s`` and
    ``first_compile_cpu_s`` for step 2, ``apply_cpu_s`` and
    ``first_apply_cpu_s`` for step 3.
    """
    sums.record(unit, 'secondary_elements', len(part.elements))
    order_cpu_s = order_run.cpu_s if order_run else 0.
    record_times(record, sums, unit, compile_cpu_s=part_run.cpu_s, apply_cpu_s=order_cpu_s)
    record['wavelengths'].append(part_entry(
        spectrum, unit, part, om_count=len(part.receivers), compile_cpu_s=part_run.cpu_s,
        apply_cpu_s=order_cpu_s, prompt_metadata=order_run.value.metadata if order_run else None))


def check_call(full_source: SpectralLightElements, *, radius_m: float, skip_epsilon: float,
               skip_seed_fraction: float) -> None:
    r"""Reject inputs the method does not define.

    The cones must be spectral (step 1 reads :math:`n_b` per band),
    :math:`R > 0` and finite, :math:`\epsilon_s \in [0, 1)`, the seed share
    in :math:`(0, 1]`.

    Raises
    ------
    ValueError
        With the name of the offending input.

    Example
    -------
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event = example_muon_event()[0]
    >>> check_call(event, radius_m=400., skip_epsilon=0., skip_seed_fraction=.5)
    >>> check_call(event, radius_m=400., skip_epsilon=1., skip_seed_fraction=.5)
    Traceback (most recent call last):
        ...
    ValueError: skip_epsilon must be finite and in [0, 1), got 1.0
    """
    if full_source.cone_model != 'spectral':
        raise ValueError(f"full_source.cone_model must be 'spectral', got {full_source.cone_model!r}")
    if not np.isfinite(radius_m) or radius_m <= 0.:
        raise ValueError(f'radius_m must be finite and positive, got {radius_m}')
    if not (np.isfinite(skip_epsilon) and 0. <= skip_epsilon < 1.):
        raise ValueError(f'skip_epsilon must be finite and in [0, 1), got {skip_epsilon}')
    if not (np.isfinite(skip_seed_fraction) and 0. < skip_seed_fraction <= 1.):
        raise ValueError(f'skip_seed_fraction must be in (0, 1], got {skip_seed_fraction}')


def grouped_config(config: prompt.PromptConfig | None) -> prompt.PromptConfig:
    """The settings of the grouped algorithm without screen.

    ``None`` gives ``PromptConfig(screen=False,
    batch_charge_tolerance_pe=DEFAULT_BATCH_CHARGE_TOLERANCE_PE)``.

    Raises
    ------
    ValueError
        If ``config.element_method`` is neither ``"auto"`` nor ``"grouped"``.

    Example
    -------
    >>> config = grouped_config(None)
    >>> config.screen, config.element_method, config.batch_charge_tolerance_pe
    (False, 'grouped', 1e-06)
    """
    config = config or prompt.PromptConfig(screen=False,
                                           batch_charge_tolerance_pe=DEFAULT_BATCH_CHARGE_TOLERANCE_PE)
    if config.element_method not in ('auto', 'grouped'):
        raise ValueError('secondary first requires grouped prompt settings')
    return replace(config, screen=False, element_method='grouped')


def load_common_charge(kernel: TransportKernel, common_charge: dict[int, np.ndarray], *, packet_number: int,
                       count: int) -> None:
    r"""Make :math:`Q_{p,j}` of packet ``packet_number`` the common charge of the kernel.

    The grouped algorithm reads the common charge of the time budget of a
    band (module docstring, "Common charge") from the private attribute
    ``kernel._first_entry_common_charge``; this is the one place that writes
    it. The array of a packet is created with zeros at its first part and
    kept in ``common_charge`` (``sums.common_charge``); the kernel keeps the
    array of the last packet after the call.

    Example
    -------
    >>> class Kernel: pass
    >>> kernel, common = Kernel(), {}
    >>> load_common_charge(kernel, common, packet_number=3, count=2)
    >>> kernel._first_entry_common_charge is common[3], common[3].tolist()
    (True, [0.0, 0.0])
    """
    kernel._first_entry_common_charge = common_charge.setdefault(packet_number, np.zeros(count))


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
        :math:`E_{p,u}`: the steps of the packet in ``unit.valid`` (see
        :func:`steps_in_unit`), in any order
        (:meth:`lighthit.muon.muon_packets.SourcePacket.source` sorts them).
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
    The shower of the example event, 100 m from the first OM; the OM at
    600 m is beyond :math:`R = 400` m of its support sphere. The budget is
    :math:`\epsilon/B` times the share of the shower in the light of band 0:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event, partition_muon
    >>> event, ancestry = example_muon_event()
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [600.0, 0.0, 0.0]])
    >>> spectrum = secondary_spectrum(kernel, event, fuse_bands=False)
    >>> shower = partition_muon(event, ancestry, primary_uid=1)[2]
    >>> part = packet_part(event, shower, spectrum.units[0], selected=shower.indices,
    ...                    receivers=secondary_receivers(kernel, np.arange(2), np.zeros(2)), spectrum=spectrum,
    ...                    config=prompt.PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6), radius_m=400.0)
    >>> part.receivers.tolist()
    [0]
    >>> share = part.elements.coefficient0.sum() / spectrum.light_c0[0]
    >>> bool(np.isclose(part.budget_pe, 1e-6 / 32 * share, rtol=1e-12))
    True
    """
    part = SourcePacket(packet.kind, selected).source(full_source)
    part = replace(part, cone_model='frozen', reference_phase_index=float(unit.cone_index))
    oms_in_reach = np.flatnonzero(support_sphere(part).distance_m(receivers.positions_m) <= radius_m)
    budget_pe = part_budget_pe(part, unit, spectrum, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe)
    settings = (replace(config, pixel_face=config.fused_pixel_face, ring_nodes=config.fused_ring_nodes)
                if unit.fused else config)
    return PacketPart(elements=part, receivers=oms_in_reach, segments=prompt.Segments.of_elements(part),
                      budget_pe=budget_pe, config=replace(settings, batch_charge_tolerance_pe=budget_pe))


def order1_of_part(kernel: TransportKernel, part: PacketPart, *, unit: BandUnit, packet_number: int,
                   targets: np.ndarray, receivers: SecondaryReceivers, spectrum: SecondarySpectrum,
                   common_charge: dict[int, np.ndarray]) -> PartOrder1:
    r"""Order 1 of one part at the OMs ``targets`` (step 3).

    The grouped algorithm of :func:`lighthit.prompt.order1` without screen,
    with :math:`Q_{p,j}` of packet ``packet_number`` as the kernel's common
    charge (:func:`load_common_charge`). Nothing is summed here (step 4 is
    :func:`add_part_to_sums`).

    ``order0_charge`` of :func:`lighthit.prompt.order1` is :math:`q_0` for the
    screen only; the screen is off in the settings of this module
    (:func:`grouped_config`), so zeros are passed and are never read. Order 0
    is computed elsewhere.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    part : PacketPart
        Step 2.
    unit : lighthit.prompt_units.BandUnit
        Its unit.
    packet_number : int
        The packet's position in ``packets``.
    targets : (W,) int array
        OMs to compute, positions in :class:`SecondaryReceivers`.
    receivers : SecondaryReceivers
        The OMs of the call.
    spectrum : SecondarySpectrum
        Polynomial and edges.
    common_charge : dict of (J,) arrays
        :math:`Q_{p,j}` per packet number (``sums.common_charge``); the array
        of ``packet_number`` is created with zeros if absent.

    Returns
    -------
    PartOrder1

    Example
    -------
    Nothing is computed at an empty set of OMs; at the OM in reach the charge
    is positive and the OM beyond :math:`R` gets none:

    >>> case = example_secondary_case()
    >>> unit = case.spectrum.units[0]
    >>> steps = steps_in_unit(case.packets[2], unit.valid)
    >>> part = packet_part(case.event, case.packets[2], unit, selected=steps, receivers=case.receivers,
    ...                    spectrum=case.spectrum, config=case.config, radius_m=case.radius_m)
    >>> common = case.sums.common_charge
    >>> order = order1_of_part(case.kernel, part, unit=unit, packet_number=2, targets=part.receivers[:0],
    ...                        receivers=case.receivers, spectrum=case.spectrum, common_charge=common)
    >>> order.charge_pe.tolist()
    [0.0, 0.0]
    >>> order = order1_of_part(case.kernel, part, unit=unit, packet_number=2, targets=part.receivers,
    ...                        receivers=case.receivers, spectrum=case.spectrum, common_charge=common)
    >>> bool(order.charge_pe[0] > 0 and order.charge_pe[1] == 0), case.sums.charge_pe.tolist()
    (True, [0.0, 0.0])
    """
    om_count = len(receivers.indices)
    load_common_charge(kernel, common_charge, packet_number=packet_number, count=om_count)
    result: Order1Result = prompt.order1(
        algorithm='grouped', kernel=kernel, elements=part.elements, segments=part.segments,
        positions_m=receivers.positions_m, looks=receivers.looks, areas_m2=receivers.areas_m2,
        origins_ns=receivers.origins_ns, work=targets, tables=unit.tables, polynomial=spectrum.polynomial,
        edges_ns=spectrum.edges_ns, config=part.config, order0_charge=np.zeros(om_count), reuse_geometry=True)
    return PartOrder1(charge_pe=result.charge, bins_pe=result.bins,
                      omission_pe=result.metadata.get('order1_batch_omission', 0.),
                      metadata=arrays_as_lists(result.metadata))


def add_part_to_sums(sums: SecondarySums, unit: BandUnit, order: PartOrder1) -> None:
    r"""Add order 1 of a part to the sums (step 4).

    .. math::
        q_{1,j} \mathrel{+}= q_{1,p,u,j}, \qquad
        h_{1,j} \mathrel{+}= h_{1,p,u,j} ,

    the omissions of the part to ``sums.omission_pe`` and its charge to the
    row of ``unit``.

    Example
    -------
    >>> case = example_secondary_case()
    >>> order = PartOrder1(charge_pe=np.array([2., 0.]), bins_pe=np.ones((2, 99)),
    ...                    omission_pe=np.zeros((2, 2)), metadata={})
    >>> add_part_to_sums(case.sums, case.spectrum.units[0], order)
    >>> add_part_to_sums(case.sums, case.spectrum.units[0], order)
    >>> case.sums.charge_pe.tolist(), float(case.sums.bins_pe[0, 0])
    ([4.0, 0.0], 2.0)
    """
    sums.charge_pe[:] += order.charge_pe
    sums.bins_pe[:] += order.bins_pe
    sums.omission_pe[:] += order.omission_pe
    sums.record(unit, 'charge_pe_per_om', order.charge_pe)


def part_order1(kernel: TransportKernel, part: PacketPart, *, unit: BandUnit, packet_number: int,
                targets: np.ndarray, receivers: SecondaryReceivers, spectrum: SecondarySpectrum,
                sums: SecondarySums) -> PartOrder1:
    r"""Steps 3 and 4 for one part: :func:`order1_of_part`, then :func:`add_part_to_sums`.

    For the callers that take both steps at once (the omission route,
    :mod:`lighthit.muon.secondary_skip`). ``sums`` gets the charge, bins,
    omissions, the row of the unit and :math:`Q_{p,j}`.

    Example
    -------
    >>> case = example_secondary_case()
    >>> unit = case.spectrum.units[0]
    >>> steps = steps_in_unit(case.packets[2], unit.valid)
    >>> part = packet_part(case.event, case.packets[2], unit, selected=steps, receivers=case.receivers,
    ...                    spectrum=case.spectrum, config=case.config, radius_m=case.radius_m)
    >>> order = part_order1(case.kernel, part, unit=unit, packet_number=2, targets=part.receivers,
    ...                     receivers=case.receivers, spectrum=case.spectrum, sums=case.sums)
    >>> bool(np.array_equal(order.charge_pe, case.sums.charge_pe)), bool(order.charge_pe[0] > 0)
    (True, True)
    """
    order = order1_of_part(kernel, part, unit=unit, packet_number=packet_number, targets=targets,
                           receivers=receivers, spectrum=spectrum, common_charge=sums.common_charge)
    add_part_to_sums(sums, unit, order)
    return order


def part_entry(spectrum: SecondarySpectrum, unit: BandUnit, part: PacketPart, *, om_count: int,
               compile_cpu_s: float, apply_cpu_s: float = 0., prompt_metadata: dict | None = None,
               stage: str | None = None) -> PartEntry:
    """The entry of a part in the ``wavelengths`` of its packet's record.

    ``wavelength_nm`` lists the nodes of the bands of the unit (one for a band
    unit). ``om_count`` is the number of OMs computed. ``prompt_metadata`` is
    left out for a part with no OM to compute, ``stage`` outside the
    omission route.

    Example
    -------
    >>> case = example_secondary_case()
    >>> unit = case.spectrum.units[0]
    >>> part = packet_part(case.event, case.packets[2], unit, selected=steps_in_unit(case.packets[2], unit.valid),
    ...                    receivers=case.receivers, spectrum=case.spectrum, config=case.config,
    ...                    radius_m=case.radius_m)
    >>> entry = part_entry(case.spectrum, unit, part, om_count=1, compile_cpu_s=0.)
    >>> entry['wavelength_nm'] == case.spectrum.wavelengths_nm(unit), entry['fused'], entry['receivers'], 'stage' in entry
    (True, False, 1, False)
    """
    entry = PartEntry(wavelength_nm=spectrum.wavelengths_nm(unit), fused=unit.fused,
                      source_elements=len(part.elements), receivers=om_count,
                      batch_charge_tolerance_pe=part.budget_pe, compile_cpu_s=compile_cpu_s,
                      apply_cpu_s=apply_cpu_s)
    if stage is not None:
        entry['stage'] = stage
    if prompt_metadata is not None:
        entry['prompt_metadata'] = prompt_metadata
    return entry


def packets_in_turn(kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
                    receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
                    radius_m: float, sums: SecondarySums, progress: Callable | None = None) -> list[PacketRecord]:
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
        Step 1 (:func:`secondary_receivers`, :func:`secondary_spectrum`).
    config : lighthit.prompt.PromptConfig
        Grouped settings with :math:`\epsilon`.
    radius_m : float
        :math:`R`, m.
    sums : SecondarySums
        Updated in place.
    progress : callable, optional
        Called with ``("secondary first packet", record)`` after every packet.

    Returns
    -------
    list of PacketRecord
        One record per secondary packet (:func:`packet_record`): its
        elements, OMs, times and units.

    Example
    -------
    The charge of every OM is the sum of the parts; the OM beyond
    :math:`R` gets none:

    >>> case = example_secondary_case()
    >>> records = packets_in_turn(case.kernel, case.event, case.packets, receivers=case.receivers,
    ...                        spectrum=case.spectrum, config=case.config, radius_m=case.radius_m, sums=case.sums)
    >>> [record["kind"] for record in records]
    ['late', 'shower', 'soft', 'soft']
    >>> bool(case.sums.charge_pe[0] > 0), float(case.sums.charge_pe[1]), [record["prompt_receivers"] for record in records]
    (True, 0.0, [1, 1, 1, 1])
    """
    records = []
    for packet_number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        record = packet_record(packet_number, packet)
        computed_oms = np.zeros(len(receivers.indices), bool)
        for unit in spectrum.units:
            selected = steps_in_unit(packet, unit.valid)
            if not len(selected):
                continue
            # 2. the part of the packet in this unit
            part_run = timed(packet_part, full_source=full_source, packet=packet, unit=unit, selected=selected,
                             receivers=receivers, spectrum=spectrum, config=config, radius_m=radius_m)
            part = part_run.value
            # 3. its order 1, if an OM is in reach
            order_run = None
            if len(part.receivers):
                order_run = timed(order1_of_part, kernel, part, unit=unit, packet_number=packet_number,
                                  targets=part.receivers, receivers=receivers, spectrum=spectrum,
                                  common_charge=sums.common_charge)
                computed_oms[part.receivers] = True
                # 4. the sum
                add_part_to_sums(sums, unit, order_run.value)
            record_part(record, sums, unit, spectrum, part, part_run=part_run, order_run=order_run)
        record['prompt_receivers'] = int(computed_oms.sum())
        records.append(record)
        if progress:
            progress('secondary first packet', record)
    return records


@dataclass(frozen=True)
class SecondaryCase:
    """A small call of the module for the examples: its inputs and empty sums.

    Attributes
    ----------
    kernel : lighthit.transport.TransportKernel
        Two OMs, at 3 m and 600 m from the origin, and synthetic glass tables.
    event : lighthit.sources.SpectralLightElements
        :func:`lighthit.muon.muon_packets.example_muon_event`.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        Its packets: the muon, then the secondaries.
    receivers, spectrum, config, sums
        Step 1, the grouped settings (:math:`\\epsilon` = 1e-6 pe) and empty
        sums (:func:`empty_sums`).
    radius_m : float
        :math:`R` = 400 m: the OM at 600 m is out of reach.
    """
    kernel: TransportKernel
    event: SpectralLightElements
    packets: list
    receivers: SecondaryReceivers
    spectrum: SecondarySpectrum
    config: prompt.PromptConfig
    sums: SecondarySums
    radius_m: float


def example_secondary_case(*, fuse_bands: bool = False) -> SecondaryCase:
    """The call of the examples: the example muon event on two OMs.

    Parameters
    ----------
    fuse_bands : bool
        One fused unit, as in :func:`secondary_spectrum`.

    Example
    -------
    >>> case = example_secondary_case()
    >>> [packet.kind for packet in case.packets], case.receivers.positions_m[:, 0].tolist()
    (['primary', 'late', 'shower', 'soft', 'soft'], [3.0, 600.0])
    """
    from ..examples.glass_tables import example_glass_kernel
    from .muon_packets import example_muon_event, partition_muon
    event, ancestry = example_muon_event()
    kernel = example_glass_kernel([[3.0, 0.0, 0.0], [600.0, 0.0, 0.0]])
    receivers = secondary_receivers(kernel, np.arange(2), np.zeros(2))
    spectrum = secondary_spectrum(kernel, event, fuse_bands=fuse_bands)
    config = grouped_config(None)
    return SecondaryCase(
        kernel=kernel, event=event, packets=partition_muon(event, ancestry, primary_uid=1), receivers=receivers,
        spectrum=spectrum, config=config, radius_m=DEFAULT_RADIUS_M,
        sums=empty_sums(spectrum, config, count=len(receivers.indices), fuse_bands=fuse_bands))


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def secondary_metadata(*, config: prompt.PromptConfig, receivers: SecondaryReceivers, sums: SecondarySums,
                       packet_records: list[PacketRecord], radius_m: float, fuse_bands: bool, run: Timed,
                       skip_certificate: dict | None) -> dict:
    """The metadata of :func:`evaluate_secondary_first`.

    ``cpu_s`` and ``wall_s`` are those of steps 2-4 (``run``); ``packets`` are
    the records per packet, ``wavelengths`` the rows per band (the charge per
    OM as a list); ``fused_bands`` is present with fusion and ``packet_skip``
    with omission. ``ballistic_computed`` and ``primary_computed`` are
    ``False``: order 0 and the primary are not in the charge. The wavelength
    yield enters the charge once, through the spectral quadrature of the
    kernel. ``sums`` is not changed.

    Example
    -------
    >>> case = example_secondary_case()
    >>> metadata = secondary_metadata(
    ...     config=case.config, receivers=case.receivers, sums=case.sums, packet_records=[],
    ...     radius_m=case.radius_m, fuse_bands=False, run=Timed(value=None, cpu_s=0., wall_s=0.),
    ...     skip_certificate=None)
    >>> metadata['orders'], metadata['receiver_indices'], metadata['wavelengths'][0]['charge_pe_per_om']
    ([1], [0, 1], [0.0, 0.0])
    >>> isinstance(case.sums.band_rows[0]['charge_pe_per_om'], np.ndarray)
    True
    """
    band_rows = [charge_as_list(row) for row in sums.band_rows]
    fused_row = charge_as_list(sums.fused_row) if sums.fused_row else None
    return dict(
        cpu_s=run.cpu_s, wall_s=run.wall_s,
        packets=packet_records, wavelengths=band_rows, config=asdict(config),
        orders=[1], first_backend='grouped', prompt_radius_m=float(radius_m),
        receiver_indices=receivers.indices.tolist(), order1_batch_omission=sums.omission_pe.tolist(),
        compression_included_in_apply_cpu=True,
        source_representation=('spectral secondary elements, grouped separately by packet; '
                               + ('one fused all-band unit plus per-band threshold remainders'
                                  if fuse_bands else 'one unit per band')),
        ballistic_computed=False, primary_computed=False,
        limitation='grouping, quadrature and batch omission of the grouped prompt solver',
        **({'fused_bands': fused_row} if fuse_bands else {}),
        **({'packet_skip': skip_certificate} if skip_certificate is not None else {}))


def charge_as_list(row: BandRow | FusedRow) -> dict:
    """A copy of a unit row with ``charge_pe_per_om`` as a list.

    Example
    -------
    >>> row = BandRow(wavelength_nm=400., source_elements=1, secondary_elements=0,
    ...               charge_pe_per_om=np.array([1., 2.]), first_compile_cpu_s=0., first_apply_cpu_s=0.)
    >>> charge_as_list(row)['charge_pe_per_om'], row['charge_pe_per_om'].tolist()
    ([1.0, 2.0], [1.0, 2.0])
    """
    return {**row, 'charge_pe_per_om': row['charge_pe_per_om'].tolist()}


def skip_route(kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
               receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
               radius_m: float, sums: SecondarySums, epsilon: float, seed_fraction: float,
               progress: Callable | None) -> Timed:
    """Steps 2-4 by the omission of weak packets, timed; the value is a :class:`~lighthit.muon.secondary_skip.SkipOutcome`."""
    # Imported here because secondary_skip imports this module.
    from .secondary_skip import units_with_skips
    return timed(units_with_skips, kernel, full_source, packets, receivers=receivers, spectrum=spectrum,
                 config=config, radius_m=radius_m, sums=sums, epsilon=epsilon, seed_fraction=seed_fraction,
                 progress=progress)


def evaluate_secondary_first(kernel: TransportKernel, full_source: SpectralLightElements,
                             packets: list[SourcePacket], receiver_indices: np.ndarray,
                             time_origin_ns: np.ndarray, *, radius_m: float = DEFAULT_RADIUS_M,
                             config: prompt.PromptConfig | None = None, progress: Callable | None = None,
                             skip_epsilon: float = 0., skip_seed_fraction: float = DEFAULT_SKIP_SEED_FRACTION,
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
        :math:`R`, m. The default :data:`DEFAULT_RADIUS_M` is not measured;
        the command of its comment measures it
        (``docs/muon-secondaries.md``, "Numbers to measure").
    config : lighthit.prompt.PromptConfig, optional
        Settings of the grouped algorithm (``element_method`` ``"auto"`` or
        ``"grouped"``; the screen is switched off). Default:
        ``PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6)``
        (:data:`DEFAULT_BATCH_CHARGE_TOLERANCE_PE`, the :math:`\epsilon` of
        the muon route, not measured).
    progress : callable, optional
        Called after every packet (or unit, with omission).
    skip_epsilon : float
        :math:`\epsilon_s` of the omission of weak packets, in [0, 1); 0:
        every packet is computed.
    skip_seed_fraction : float
        Share of the bounds covered by the seed, in (0, 1]
        (:data:`DEFAULT_SKIP_SEED_FRACTION`).
    fuse_bands : bool
        One fused unit for the steps that emit in every band.

    Returns
    -------
    SecondaryFirst
        :math:`q_1`, :math:`h_1` and the metadata.

    Raises
    ------
    ValueError
        For cones that are not spectral, :math:`R` not positive and finite,
        :math:`\epsilon_s \notin [0, 1)`, a seed share outside (0, 1],
        invalid receivers (:func:`secondary_receivers`) or settings that are
        not grouped.

    Example
    -------
    On the example event, the OM at 3 m collects light of the secondaries
    and the OM at 600 m, beyond :math:`R = 400` m of every packet, none; the
    bins hold the charge of the time window:

    >>> case = example_secondary_case()
    >>> result = evaluate_secondary_first(case.kernel, case.event, case.packets, receiver_indices=np.arange(2),
    ...                                   time_origin_ns=np.zeros(2))
    >>> bool(result.charge_pe[0] > 0), float(result.charge_pe[1]), result.bins_pe.shape
    (True, 0.0, (2, 99))
    >>> bool(0 < result.bins_pe[0].sum() <= result.charge_pe[0])
    True
    >>> [row['kind'] for row in result.metadata['packets']]
    ['late', 'shower', 'soft', 'soft']
    >>> evaluate_secondary_first(case.kernel, case.event, case.packets, receiver_indices=np.arange(2),
    ...                                   time_origin_ns=np.zeros(2), radius_m=0.)
    Traceback (most recent call last):
        ...
    ValueError: radius_m must be finite and positive, got 0.0
    """
    check_call(full_source, radius_m=radius_m, skip_epsilon=skip_epsilon, skip_seed_fraction=skip_seed_fraction)
    receivers = secondary_receivers(kernel, receiver_indices, time_origin_ns)
    config = grouped_config(config)

    # 1. optics and units
    spectrum = secondary_spectrum(kernel, full_source, fuse_bands=fuse_bands)
    sums = empty_sums(spectrum, config, count=len(receivers.indices), fuse_bands=fuse_bands)

    # 2-4. the parts of the packets, their order 1, the sum
    skip_certificate = None
    if skip_epsilon > 0.:
        run = skip_route(kernel, full_source, packets, receivers=receivers, spectrum=spectrum, config=config,
                         radius_m=radius_m, sums=sums, epsilon=float(skip_epsilon),
                         seed_fraction=float(skip_seed_fraction), progress=progress)
        packet_records, skip_certificate = run.value.rows, run.value.certificate
    else:
        run = timed(packets_in_turn, kernel, full_source, packets, receivers=receivers, spectrum=spectrum,
                    config=config, radius_m=radius_m, sums=sums, progress=progress)
        packet_records = run.value

    metadata = secondary_metadata(config=config, receivers=receivers, sums=sums, packet_records=packet_records,
                                  radius_m=radius_m, fuse_bands=fuse_bands, run=run,
                                  skip_certificate=skip_certificate)
    return SecondaryFirst(charge_pe=sums.charge_pe, bins_pe=sums.bins_pe, metadata=metadata)
