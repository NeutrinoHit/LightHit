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
                           charge), ``sums.common_charge[p]``
:math:`c_{0,i}`            light of step :math:`i`,               ph nm
                           ``full_source.coefficient0``
:math:`\beta_i`            velocity of step :math:`i`,            1
                           ``full_source.beta``
:math:`\mathbf x_j`        centre of OM :math:`j`,                m
                           ``receivers.positions_m``
:math:`\mathbf c_{p,u}`    centre of the support sphere of a      m
                           part, ``support_sphere(part)``
:math:`r_{p,u}`            its radius                             m
:math:`h_{1,j}`            order 1 of the OM :math:`j` per        pe
                           time bin, ``bins_pe``
:math:`U_{p,j}`            upper bound of the all-time order 1    pe
                           of packet :math:`p` at OM :math:`j`,
                           ``plan.bounds``
:math:`S_j`                charge of the seed at OM :math:`j`,    pe
                           ``seed_charge``
:math:`\epsilon_s`         ``skip_epsilon``, omitted bound over   1
                           seed charge
--                         ``skip_seed_fraction``, share of       1
                           :math:`\sum_p U_{p,j}` in the seed
--                         packet number :math:`p` in             --
                           ``packets`` (``packet_number``); its
                           row among the secondary packets
                           (``packet_row``)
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
:mod:`lighthit.muon.packet_skip`). The parts a-f below are the labels of the
functions of the route.

a. **Plan** (:func:`skip_plan`): for every packet and unit the OMs
   :math:`J_{p,u}`, the cost (steps of the part) and an upper bound
   :math:`U_{p,j}` of the all-time order 1 of the packet at every OM it
   reaches.
b. **Seeds** (:func:`unit_with_skips`): at an OM the packets with the largest
   bounds that cover ``skip_seed_fraction`` of :math:`\sum_p U_{p,j}` are
   computed first (the seed, charge :math:`S_j`).
c. **Omission** (:func:`lighthit.muon.packet_skip.select_skips`): packets are
   left out while

   .. math::
       \sum_{p\ \text{left out}} U_{p,j} \le \epsilon_s\, S_j .

d. **The rest** of the packets are computed.
e. **Certificate**: the inequality of c is checked at every OM with the slack
   :data:`CERTIFICATE_ROUNDOFF`. Order 1 of the grouped algorithm is a
   nonnegative sum, so the charge left out at an OM is at most
   :math:`\epsilon_s` times the computed charge.
f. **OMs computed per packet** are counted in the row of the packet.

The computed parts are those of steps 2-3; only the order of the sum changes.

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
           "packets_in_turn", "SkipPlan", "SkipCall", "SkipOutcome", "skip_plan", "stage_order1",
           "unit_with_skips", "units_with_skips", "evaluate_secondary_first", "steps_in_unit",
           "packet_record", "Timed", "timed", "SecondaryCase", "example_secondary_case",
           "CERTIFICATE_ROUNDOFF", "DEFAULT_RADIUS_M", "DEFAULT_BATCH_CHARGE_TOLERANCE_PE",
           "DEFAULT_SKIP_SEED_FRACTION"]

#: Relative slack of the check of the omission certificate. The skips are
#: chosen with the omitted bounds summed one by one (``packet_skip
#: .select_skips``) and checked with the same bounds summed by numpy; two
#: orders of a sum of :math:`P` nonnegative terms differ by at most
#: :math:`2(P - 1)\,u` relative, :math:`u = 2^{-53}`, which stays below
#: :math:`10^{-9}` up to :math:`P = 4.5\cdot 10^6` packets.
CERTIFICATE_ROUNDOFF = 1e-9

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
        ``order1_batch_omission`` of the grouped algorithm, summed.
    band_rows : list of dict
        Per band: its elements, charge and times (:func:`band_rows_of`).
    fused_row : dict or None
        The same for the fused unit (:func:`fused_row_of`).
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


@dataclass(frozen=True)
class PartOrder1:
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

    A tuple, because callers unpack it as ``charge_pe, bins_pe, metadata``.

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


def packet_record(packet_number: int, packet: SourcePacket) -> dict:
    """The record of a packet that the metadata keeps.

    Keys: ``packet`` (its position in ``packets``), ``kind``, ``family_uid``,
    ``elements`` (its steps), ``prompt_receivers`` (OMs computed, filled at
    the end), ``first_compile_cpu_s`` and ``first_apply_cpu_s`` (CPU time of
    steps 2 and 3, s, summed over its units) and ``wavelengths`` (one entry
    per part, in the order computed).

    Example
    -------
    >>> record = packet_record(3, SourcePacket("shower", np.array([4, 2, 7]), 1))
    >>> record["packet"], record["kind"], record["elements"], record["wavelengths"]
    (3, 'shower', 3, [])
    """
    return dict(packet=packet_number, kind=packet.kind, family_uid=packet.family_uid,
                elements=len(packet.indices), prompt_receivers=0,
                first_compile_cpu_s=0., first_apply_cpu_s=0., wavelengths=[])


def band_rows_of(spectrum: SecondarySpectrum, count: int) -> list[dict]:
    """One empty row per band: its wavelength, steps, charge and times.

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
    return [dict(wavelength_nm=float(wavelength_nm), source_elements=int(valid.sum()),
                 secondary_elements=0, charge_pe_per_om=np.zeros(count),
                 first_compile_cpu_s=0., first_apply_cpu_s=0.)
            for wavelength_nm, valid in zip(spectrum.tables['wavelength_nm'], spectrum.band_valid)]


def fused_row_of(spectrum: SecondarySpectrum, config: prompt.PromptConfig, count: int) -> dict:
    """The empty row of the fused unit (the first unit of ``spectrum``).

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
    return dict(bands=fused.bands, cone_phase_index=fused.cone_index,
                pixel_face=int(config.fused_pixel_face), ring_nodes=int(config.fused_ring_nodes),
                secondary_elements=0, charge_pe_per_om=np.zeros(count),
                first_compile_cpu_s=0., first_apply_cpu_s=0.)


def empty_sums(spectrum: SecondarySpectrum, config: prompt.PromptConfig, *, count: int,
               fuse_bands: bool) -> SecondarySums:
    """The sums of step 4 before any part: zero charges, bins and rows.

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


def record_times(row: dict | None, sums: SecondarySums, unit: BandUnit, *,
                 compile_cpu_s: float, apply_cpu_s: float) -> None:
    """Add the CPU times of steps 2 and 3 of a part to its packet's ``row`` and its unit's row.

    ``apply_cpu_s`` is 0 for a part with no OM to compute. ``row`` may be
    ``None`` to record in the unit only.
    """
    if row is not None:
        row['first_compile_cpu_s'] += compile_cpu_s
        row['first_apply_cpu_s'] += apply_cpu_s
    sums.record(unit, 'first_compile_cpu_s', compile_cpu_s)
    sums.record(unit, 'first_apply_cpu_s', apply_cpu_s)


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
    ValueError: skip_epsilon must be finite and in [0, 1)
    """
    if full_source.cone_model != 'spectral':
        raise ValueError('secondary first requires spectral cones')
    if not np.isfinite(radius_m) or radius_m <= 0.:
        raise ValueError('prompt packet radius must be finite and positive')
    if not (np.isfinite(skip_epsilon) and 0. <= skip_epsilon < 1.):
        raise ValueError('skip_epsilon must be finite and in [0, 1)')
    if not (np.isfinite(skip_seed_fraction) and 0. < skip_seed_fraction <= 1.):
        raise ValueError('skip_seed_fraction must be in (0, 1]')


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


def load_common_charge(kernel: TransportKernel, sums: SecondarySums, *, packet_number: int, count: int) -> None:
    r"""Make :math:`Q_{p,j}` of packet ``packet_number`` the common charge of the kernel.

    The grouped algorithm reads the common charge of the time budget of a
    band (module docstring, "Common charge") from the private attribute
    ``kernel._first_entry_common_charge``; this is the one place that writes
    it. The array of a packet is created with zeros at its first part and
    kept in ``sums.common_charge``; the kernel keeps the array of the last
    packet after the call.
    """
    kernel._first_entry_common_charge = sums.common_charge.setdefault(packet_number, np.zeros(count))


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
    >>> part = packet_part(event, shower, spectrum.units[0], shower.indices,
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


def part_order1(kernel: TransportKernel, part: PacketPart, *, unit: BandUnit, packet_number: int,
                targets: np.ndarray, receivers: SecondaryReceivers, spectrum: SecondarySpectrum,
                sums: SecondarySums) -> PartOrder1:
    r"""Order 1 of one part at the OMs ``targets``, added to the sums (step 3).

    The grouped algorithm of :func:`lighthit.prompt.order1` without screen,
    with :math:`Q_{p,j}` of packet ``packet_number`` as the kernel's common
    charge (:func:`load_common_charge`). The charge and bins of the part
    enter ``sums``:

    .. math::
        q_{1,j} \mathrel{+}= q_{1,p,u,j}, \qquad
        h_{1,j} \mathrel{+}= h_{1,p,u,j} .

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
    sums : SecondarySums
        Updated in place: charge, bins, omissions, the row of the unit,
        :math:`Q_{p,j}`.

    Returns
    -------
    PartOrder1

    Example
    -------
    Nothing is computed at an empty set of OMs, and the sums stay zero:

    >>> case = example_secondary_case()
    >>> unit = case.spectrum.units[0]
    >>> steps = steps_in_unit(case.packets[2], unit.valid)
    >>> part = packet_part(case.event, case.packets[2], unit, steps, receivers=case.receivers,
    ...                    spectrum=case.spectrum, config=case.config, radius_m=case.radius_m)
    >>> result = part_order1(case.kernel, part, unit=unit, packet_number=2, targets=part.receivers[:0],
    ...                      receivers=case.receivers, spectrum=case.spectrum, sums=case.sums)
    >>> result.charge_pe.tolist(), case.sums.charge_pe.tolist()
    ([0.0, 0.0], [0.0, 0.0])
    >>> result = part_order1(case.kernel, part, unit=unit, packet_number=2, targets=part.receivers,
    ...                      receivers=case.receivers, spectrum=case.spectrum, sums=case.sums)
    >>> bool(result.charge_pe[0] > 0 and result.charge_pe[1] == 0)
    True
    >>> bool(np.array_equal(result.charge_pe, case.sums.charge_pe))
    True
    """
    count = len(receivers.indices)
    load_common_charge(kernel, sums, packet_number=packet_number, count=count)
    result: Order1Result = prompt.order1(
        algorithm='grouped', kernel=kernel, elements=part.elements, segments=part.segments,
        positions_m=receivers.positions_m, looks=receivers.looks, areas_m2=receivers.areas_m2,
        origins_ns=receivers.origins_ns, work=targets, tables=unit.tables, polynomial=spectrum.polynomial,
        edges_ns=spectrum.edges_ns, config=part.config, order0_charge=np.zeros(count), reuse_geometry=True)
    sums.charge_pe[:] += result.charge
    sums.bins_pe[:] += result.bins
    sums.omission_pe[:] += result.metadata.get('order1_batch_omission', 0.)
    sums.record(unit, 'charge_pe_per_om', result.charge)
    return PartOrder1(charge_pe=result.charge, metadata=arrays_as_lists(result.metadata))


def band_entry(spectrum: SecondarySpectrum, unit: BandUnit, part: PacketPart, *, compile_cpu_s: float) -> dict:
    """The entry of a part in the ``wavelengths`` of its packet's record, before step 3.

    ``wavelength_nm`` is one number for a band unit and a list for the fused
    unit; ``apply_cpu_s`` is 0 until step 3 sets it, together with
    ``prompt_metadata``.
    """
    wavelength_nm = spectrum.wavelengths_nm(unit) if unit.fused else spectrum.wavelengths_nm(unit)[0]
    return dict(wavelength_nm=wavelength_nm, source_elements=len(part.elements), receivers=len(part.receivers),
                batch_charge_tolerance_pe=part.budget_pe, compile_cpu_s=compile_cpu_s, apply_cpu_s=0.)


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
        Step 1 (:func:`secondary_receivers`, :func:`secondary_spectrum`).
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
        One record per secondary packet (:func:`packet_record`): its
        elements, OMs, times and units.

    Example
    -------
    The charge of every OM is the sum of the parts; the OM beyond
    :math:`R` gets none:

    >>> case = example_secondary_case()
    >>> rows = packets_in_turn(case.kernel, case.event, case.packets, receivers=case.receivers,
    ...                        spectrum=case.spectrum, config=case.config, radius_m=case.radius_m, sums=case.sums)
    >>> [row["kind"] for row in rows]
    ['late', 'shower', 'soft', 'soft']
    >>> bool(case.sums.charge_pe[0] > 0), float(case.sums.charge_pe[1]), [row["prompt_receivers"] for row in rows]
    (True, 0.0, [1, 1, 1, 1])
    """
    rows = []
    for packet_number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        row = packet_record(packet_number, packet)
        touched = np.zeros(len(receivers.indices), bool)
        for unit in spectrum.units:
            # 2. the part of the packet in this unit
            selected = steps_in_unit(packet, unit.valid)
            if not len(selected):
                continue
            compiled = timed(packet_part, full_source, packet, unit, selected, receivers=receivers,
                             spectrum=spectrum, config=config, radius_m=radius_m)
            part = compiled.value
            sums.record(unit, 'secondary_elements', len(part.elements))
            entry = band_entry(spectrum, unit, part, compile_cpu_s=compiled.cpu_s)
            apply_cpu_s = 0.
            # 3. its order 1, added to the sums (4)
            if len(part.receivers):
                applied = timed(part_order1, kernel, part, unit=unit, packet_number=packet_number,
                                targets=part.receivers, receivers=receivers, spectrum=spectrum, sums=sums)
                apply_cpu_s = applied.cpu_s
                touched[part.receivers] = True
                entry.update(apply_cpu_s=apply_cpu_s, prompt_metadata=applied.value.metadata)
            record_times(row, sums, unit, compile_cpu_s=compiled.cpu_s, apply_cpu_s=apply_cpu_s)
            row['wavelengths'].append(entry)
        row['prompt_receivers'] = int(touched.sum())
        rows.append(row)
        if progress:
            progress('secondary first packet', row)
    return rows


@dataclass
class SkipPlan:
    r"""The plan of the omission (part a).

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
    plan_cpu_s: float = 0.


@dataclass
class SkipCall:
    r"""The inputs of one call with omission, and its records per packet.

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
        Grouped settings with :math:`\epsilon`.
    radius_m : float
        :math:`R`, m.
    sums : SecondarySums
        Updated in place.
    rows : list of dict
        One record per secondary packet, as :func:`packets_in_turn`.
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

    @classmethod
    def of(cls, kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
           receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
           radius_m: float, sums: SecondarySums) -> SkipCall:
        """The call with empty records for the secondary packets of ``packets``."""
        secondary = [number for number, packet in enumerate(packets) if packet.kind != 'primary']
        return cls(kernel=kernel, full_source=full_source, packets=packets, receivers=receivers,
                   spectrum=spectrum, config=config, radius_m=radius_m, sums=sums,
                   rows=[packet_record(number, packets[number]) for number in secondary],
                   touched=np.zeros((len(secondary), len(receivers.indices)), bool))


@dataclass(frozen=True)
class SkipOutcome:
    """Result of the computation with omission.

    Attributes
    ----------
    rows : list of dict
        One record per secondary packet, as :func:`packets_in_turn`, with the
        stage (``"seed"`` or ``"rest"``) of every part.
    certificate : dict
        Per unit: pairs, seeds, skips, the largest omitted bound over the
        seed charge; ``epsilon``, ``seed_fraction``.
    """
    rows: list
    certificate: dict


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

    def skip_call(self) -> SkipCall:
        """The :class:`SkipCall` of this case."""
        return SkipCall.of(self.kernel, self.event, self.packets, receivers=self.receivers,
                           spectrum=self.spectrum, config=self.config, radius_m=self.radius_m, sums=self.sums)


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


@dataclass(frozen=True)
class BoundPool:
    """Steps whose bounds :math:`U_{p,j}` are computed together, and their units.

    Attributes
    ----------
    unit_indices : list of int
        The units that share the pool.
    valid : (N,) bool array
        The steps of the pool.
    """
    unit_indices: list
    valid: np.ndarray


def bound_pools(spectrum: SecondarySpectrum) -> list[BoundPool]:
    """The pools of the bounds of :func:`skip_plan`.

    With a fused unit the pools are the fused unit's steps and, for the band
    units, the steps that emit in some band but not in all; without it, all
    the steps that emit in some band, for every unit.

    Example
    -------
    >>> case = example_secondary_case(fuse_bands=True)
    >>> [(len(pool.unit_indices), int(pool.valid.sum())) for pool in bound_pools(case.spectrum)]
    [(1, 11), (32, 0)]
    """
    units = spectrum.units
    if units[0].fused:
        return [BoundPool([0], units[0].valid),
                BoundPool(list(range(1, len(units))), spectrum.common_valid & ~units[0].valid)]
    return [BoundPool(list(range(len(units))), spectrum.common_valid)]


def empty_skip_plan(call: SkipCall) -> SkipPlan:
    """A plan with no OM reached, zero bounds and costs, for the secondary packets of ``call``."""
    secondary = [number for number, packet in enumerate(call.packets) if packet.kind != 'primary']
    shape = (len(call.spectrum.units), len(secondary), len(call.receivers.indices))
    return SkipPlan(secondary=secondary, selections=[[None] * shape[0] for _ in secondary],
                    reach=np.zeros(shape, bool), bounds=np.zeros(shape), cost=np.zeros(shape[:2]))


def plan_reach(call: SkipCall, plan: SkipPlan, packet_row: int) -> None:
    r"""Fill :math:`E_{p,u}`, :math:`J_{p,u}` and the cost of every unit of one packet (part a, 1)."""
    packet = call.packets[plan.secondary[packet_row]]
    for unit_index, unit in enumerate(call.spectrum.units):
        selected = steps_in_unit(packet, unit.valid)
        if not len(selected):
            continue
        part = packet_part(call.full_source, packet, unit, selected, receivers=call.receivers,
                           spectrum=call.spectrum, config=call.config, radius_m=call.radius_m)
        plan.selections[packet_row][unit_index] = selected
        plan.reach[unit_index, packet_row, part.receivers] = True
        plan.cost[unit_index, packet_row] = len(selected)
        call.sums.record(unit, 'secondary_elements', len(selected))


def plan_bounds(call: SkipCall, plan: SkipPlan, packet_row: int, *, pools: list[BoundPool]) -> None:
    r"""Fill :math:`U_{p,j}` of every unit of one packet from its pools (part a, 2).

    The bound of a unit is the sum over its bands of
    :func:`lighthit.muon.packet_skip.packet_first_bounds` on the steps of the
    packet in the pool; the fused pool has its frozen cone.
    """
    from .packet_skip import bound_constants, packet_first_bounds
    units, receivers, spectrum = call.spectrum.units, call.receivers, call.spectrum
    packet = call.packets[plan.secondary[packet_row]]
    constants = bound_constants(call.kernel)
    receiver_radius_m = call.kernel.receiver_contract()['radius_m']
    for pool in pools:
        targets = np.flatnonzero(plan.reach[pool.unit_indices, packet_row].any(0))
        if not len(targets):
            continue
        pooled = SourcePacket(packet.kind, steps_in_unit(packet, pool.valid)).source(call.full_source)
        first_unit = units[pool.unit_indices[0]]
        if first_unit.fused:
            pooled = replace(pooled, cone_model='frozen', reference_phase_index=float(first_unit.cone_index))
        per_band = packet_first_bounds(pooled, receivers.positions_m[targets], receivers.areas_m2[targets],
                                       spectrum.tables, constants, receiver_radius_m=receiver_radius_m)
        for unit_index in pool.unit_indices:
            plan.bounds[unit_index, packet_row, targets] = per_band[units[unit_index].bands].sum(0)


def skip_plan(call: SkipCall) -> SkipPlan:
    r"""The OMs, cost and bound :math:`U_{p,j}` of every packet and unit (part a).

    For every packet and unit the part of step 2 gives the OMs it reaches
    and its cost (its steps). The bound of a unit is the sum over its bands
    of :func:`lighthit.muon.packet_skip.packet_first_bounds` (the smaller of
    a finite-ray and an infinite-line bound per step and band) on the steps
    of the packet in a pool (:func:`bound_pools`): the fused unit's steps
    with its frozen cone, and for the band units the steps that emit in some
    band but not in all (the bright fused steps cannot certify the small
    charge of a band unit).

    Parameters
    ----------
    call : SkipCall
        The inputs; ``call.sums`` records the steps of every unit.

    Returns
    -------
    SkipPlan

    Example
    -------
    The bounds are nonnegative and vanish where the part does not reach:

    >>> plan = skip_plan(example_secondary_case().skip_call())
    >>> plan.secondary, plan.reach.shape
    ([1, 2, 3, 4], (32, 4, 2))
    >>> bool((plan.bounds >= 0).all() and (plan.bounds[~plan.reach] == 0).all())
    True
    >>> bool(plan.reach[:, :, 1].any())
    False
    """
    plan = empty_skip_plan(call)
    pools = bound_pools(call.spectrum)
    started = process_time()
    for packet_row in range(len(plan.secondary)):
        plan_reach(call, plan, packet_row)
        plan_bounds(call, plan, packet_row, pools=pools)
    plan.bounds[~plan.reach] = 0.
    plan.plan_cpu_s = process_time() - started
    return plan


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
    >>> case = example_secondary_case()
    >>> call = case.skip_call()
    >>> plan = skip_plan(call)
    >>> unit_index = int(np.flatnonzero(plan.reach.any(axis=(1, 2)))[0])
    >>> charge_pe = stage_order1(call, plan, packet_row=0, unit_index=unit_index, targets=np.array([0]),
    ...                          stage='seed')
    >>> call.rows[0]['wavelengths'][0]['stage'], call.touched[0].tolist()
    ('seed', [True, False])
    >>> bool(np.array_equal(charge_pe, case.sums.charge_pe))
    True
    """
    packet_number = plan.secondary[packet_row]
    packet, unit = call.packets[packet_number], call.spectrum.units[unit_index]
    compiled = timed(packet_part, call.full_source, packet, unit, plan.selections[packet_row][unit_index],
                     receivers=call.receivers, spectrum=call.spectrum, config=call.config,
                     radius_m=call.radius_m)
    part = compiled.value
    applied = timed(part_order1, call.kernel, part, unit=unit, packet_number=packet_number, targets=targets,
                    receivers=call.receivers, spectrum=call.spectrum, sums=call.sums)
    call.touched[packet_row, targets] = True
    record_times(call.rows[packet_row], call.sums, unit, compile_cpu_s=compiled.cpu_s, apply_cpu_s=applied.cpu_s)
    call.rows[packet_row]['wavelengths'].append(dict(
        wavelength_nm=call.spectrum.wavelengths_nm(unit), fused=unit.fused, stage=stage,
        source_elements=len(part.elements), receivers=len(targets), batch_charge_tolerance_pe=part.budget_pe,
        compile_cpu_s=compiled.cpu_s, apply_cpu_s=applied.cpu_s, prompt_metadata=applied.value.metadata))
    return applied.value.charge_pe


def check_certificate(omitted_pe: np.ndarray, seed_charge_pe: np.ndarray, *, epsilon: float) -> float:
    r"""Check :math:`\sum_{p\ \text{left out}} U_{p,j} \le \epsilon_s S_j` at every OM (part e).

    The check allows the relative slack :data:`CERTIFICATE_ROUNDOFF`. An OM
    with omitted bound and no seed charge violates it.

    Parameters
    ----------
    omitted_pe : (J,) array
        :math:`\sum_{p\ \text{left out}} U_{p,j}`, pe.
    seed_charge_pe : (J,) array
        :math:`S_j`, pe.
    epsilon : float
        :math:`\epsilon_s`.

    Returns
    -------
    float
        The largest ratio :math:`\sum U_{p,j} / S_j` over the OMs with
        :math:`S_j > 0`, 0 if none.

    Raises
    ------
    RuntimeError
        If the certificate fails.

    Example
    -------
    >>> check_certificate(np.array([0.5, 0.0]), np.array([10.0, 0.0]), epsilon=0.1)
    0.05
    >>> check_certificate(np.array([2.0]), np.array([10.0]), epsilon=0.1)
    Traceback (most recent call last):
        ...
    RuntimeError: packet omission certificate violated
    """
    ratio = np.divide(omitted_pe, seed_charge_pe, out=np.zeros(len(omitted_pe)), where=seed_charge_pe > 0)
    largest_ratio = float(ratio.max(initial=0.))
    if (np.any((omitted_pe > 0) & ~(seed_charge_pe > 0))
            or largest_ratio > epsilon * (1 + CERTIFICATE_ROUNDOFF)):
        raise RuntimeError('packet omission certificate violated')
    return largest_ratio


def unit_with_skips(call: SkipCall, plan: SkipPlan, *, unit_index: int, epsilon: float,
                    seed_fraction: float) -> dict:
    r"""One unit: the seed packets, the omission, the rest and the certificate (parts b-e).

    b. the seed of every OM (:func:`lighthit.muon.packet_skip.seed_packets`)
       is computed, its charge :math:`S_j`;
    c. the packets left out (:func:`lighthit.muon.packet_skip.select_skips`);
    d. the rest is computed;
    e. the certificate :math:`\sum_{p\ \text{left out}} U_{p,j} \le
       \epsilon_s S_j` at every OM (:func:`check_certificate`); a
       ``RuntimeError`` if it fails.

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
        The certificate row of the unit: ``wavelength_nm``, ``fused``,
        ``pairs`` (parts :math:`(p, j)` reached), ``seed_pairs``,
        ``skipped_pairs``, ``skipped_elements_x_receivers`` and
        ``elements_x_receivers`` (steps times OMs), ``packets_fully_skipped``,
        ``max_omitted_bound_over_seed_charge``, ``omitted_bound_pe`` and
        ``seed_charge_pe`` (per OM).

    Example
    -------
    With :math:`\epsilon_s = 0` nothing is left out, and the seed and the rest
    together are every reached pair:

    >>> case = example_secondary_case()
    >>> call = case.skip_call()
    >>> plan = skip_plan(call)
    >>> unit_index = int(np.flatnonzero(plan.reach.any(axis=(1, 2)))[0])
    >>> row = unit_with_skips(call, plan, unit_index=unit_index, epsilon=0., seed_fraction=.5)
    >>> row['skipped_pairs'], row['pairs'], row['max_omitted_bound_over_seed_charge']
    (0, 4, 0.0)
    """
    from .packet_skip import seed_packets, select_skips
    unit = call.spectrum.units[unit_index]
    reach, bounds, cost = plan.reach[unit_index], plan.bounds[unit_index], plan.cost[unit_index]
    count = len(call.receivers.indices)
    # b. seeds
    seed = seed_packets(bounds, seed_fraction) & reach
    seed_charge_pe = np.zeros(count)
    for packet_row in np.flatnonzero(seed.any(1)):
        seed_charge_pe += stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                                       targets=np.flatnonzero(seed[packet_row]), stage='seed')
    # c. omission
    skip = select_skips(bounds, cost, seed, seed_charge_pe, epsilon) & reach
    # d. the rest
    rest = reach & ~seed & ~skip
    for packet_row in np.flatnonzero(rest.any(1)):
        stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                     targets=np.flatnonzero(rest[packet_row]), stage='rest')
    # e. certificate: sum of the omitted bounds <= epsilon * seed charge at every OM
    omitted_pe = np.where(skip, bounds, 0.).sum(0)
    largest_ratio = check_certificate(omitted_pe, seed_charge_pe, epsilon=epsilon)
    computed = reach & ~skip
    return dict(wavelength_nm=call.spectrum.wavelengths_nm(unit),
                fused=unit.fused,
                pairs=int(reach.sum()), seed_pairs=int(seed.sum()),
                skipped_pairs=int(skip.sum()),
                skipped_elements_x_receivers=float((cost[:, None] * skip).sum()),
                elements_x_receivers=float((cost[:, None] * reach).sum()),
                packets_fully_skipped=int((reach.any(1) & ~computed.any(1)).sum()),
                max_omitted_bound_over_seed_charge=largest_ratio,
                omitted_bound_pe=omitted_pe.tolist(), seed_charge_pe=seed_charge_pe.tolist())


def units_with_skips(kernel: TransportKernel, full_source: SpectralLightElements, packets: list[SourcePacket], *,
                     receivers: SecondaryReceivers, spectrum: SecondarySpectrum, config: prompt.PromptConfig,
                     radius_m: float, sums: SecondarySums, epsilon: float, seed_fraction: float,
                     progress: Callable | None = None) -> SkipOutcome:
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
    SkipOutcome
        The records per packet and the certificate.

    Example
    -------
    The packets in turn and the omission with :math:`\epsilon_s = 0`
    compute the same parts, so the charges are equal:

    >>> case = example_secondary_case()
    >>> packets_in_turn(case.kernel, case.event, case.packets, receivers=case.receivers, spectrum=case.spectrum,
    ...                 config=case.config, radius_m=case.radius_m, sums=case.sums) and None
    >>> other = example_secondary_case()
    >>> outcome = units_with_skips(other.kernel, other.event, other.packets, receivers=other.receivers,
    ...                            spectrum=other.spectrum, config=other.config, radius_m=other.radius_m,
    ...                            sums=other.sums, epsilon=0., seed_fraction=.5)
    >>> bool(np.allclose(other.sums.charge_pe, case.sums.charge_pe, rtol=1e-12, atol=0.))
    True
    >>> [row['prompt_receivers'] for row in outcome.rows], outcome.certificate['epsilon']
    ([1, 1, 1, 1], 0.0)
    """
    call = SkipCall.of(kernel, full_source, packets, receivers=receivers, spectrum=spectrum, config=config,
                       radius_m=radius_m, sums=sums)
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
    for packet_row, row in enumerate(call.rows):
        row['prompt_receivers'] = int(call.touched[packet_row].sum())
    return SkipOutcome(rows=call.rows, certificate=certificate_metadata(
        epsilon=epsilon, seed_fraction=seed_fraction, plan=plan, units=certificate))


def certificate_metadata(*, epsilon: float, seed_fraction: float, plan: SkipPlan, units: list[dict]) -> dict:
    """The ``packet_skip`` entry of the metadata: the settings, the plan's CPU time, the rows of the units.

    The two texts say what the certificate bounds: the omitted all-time
    order 1 per unit and OM, by the sum of the packet bounds, by
    :math:`\\epsilon_s` times the seed charge.
    """
    return dict(epsilon=epsilon, seed_fraction=seed_fraction, plan_and_bound_cpu_s=plan.plan_cpu_s,
                bands=units,
                certificate=('per evaluation unit and receiver, omitted all-time Q1 <= sum of '
                             'rigorous packet bounds <= epsilon * computed seed Q1 of that '
                             'receiver, for the supplied positive spectral quadrature'),
                bound='min(finite-ray, infinite-line) per element and band; track_first_bounds')


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def secondary_metadata(*, config: prompt.PromptConfig, receivers: SecondaryReceivers, sums: SecondarySums,
                       details: list[dict], radius_m: float, fuse_bands: bool, run: Timed,
                       skip_certificate: dict | None) -> dict:
    """The metadata of :func:`evaluate_secondary_first`.

    ``cpu_s`` and ``wall_s`` are those of steps 2-4 (``run``); ``packets`` are
    the records per packet (``details``), ``wavelengths`` the rows per band;
    ``fused_bands`` is present with fusion and ``packet_skip`` with
    omission. The flags ``ballistic_computed`` and ``primary_computed`` say
    that order 0 and the primary are not in the charge, and
    ``wavelength_yield_applied_twice`` that the yield enters once.
    """
    for row in sums.band_rows + ([sums.fused_row] if sums.fused_row else []):
        row['charge_pe_per_om'] = row['charge_pe_per_om'].tolist()
    return dict(
        cpu_s=run.cpu_s, wall_s=run.wall_s,
        packets=details, wavelengths=sums.band_rows, config=asdict(config),
        orders=[1], first_backend='grouped', prompt_radius_m=float(radius_m),
        receiver_indices=receivers.indices.tolist(), order1_batch_omission=sums.omission_pe.tolist(),
        compression_included_in_apply_cpu=True,
        source_representation=('original spectral secondary elements, grouped separately by packet; '
                               + ('one fused all-band unit plus per-band threshold remainders'
                                  if fuse_bands else 'one unit per band')),
        ballistic_computed=False, primary_computed=False,
        wavelength_yield_applied_twice=False,
        limitation='grouping, quadrature and batch omission of the grouped prompt solver',
        **({'fused_bands': sums.fused_row} if fuse_bands else {}),
        **({'packet_skip': skip_certificate} if skip_certificate is not None else {}))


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
    >>> result = evaluate_secondary_first(case.kernel, case.event, case.packets, np.arange(2), np.zeros(2))
    >>> bool(result.charge_pe[0] > 0), float(result.charge_pe[1]), result.bins_pe.shape
    (True, 0.0, (2, 99))
    >>> bool(0 < result.bins_pe[0].sum() <= result.charge_pe[0])
    True
    >>> [row['kind'] for row in result.metadata['packets']]
    ['late', 'shower', 'soft', 'soft']
    >>> evaluate_secondary_first(case.kernel, case.event, case.packets, np.arange(2), np.zeros(2), radius_m=0.)
    Traceback (most recent call last):
        ...
    ValueError: prompt packet radius must be finite and positive
    """
    check_call(full_source, radius_m=radius_m, skip_epsilon=skip_epsilon, skip_seed_fraction=skip_seed_fraction)
    receivers = secondary_receivers(kernel, receiver_indices, time_origin_ns)
    config = grouped_config(config)

    # 1. optics and units
    spectrum = secondary_spectrum(kernel, full_source, fuse_bands=fuse_bands)
    sums = empty_sums(spectrum, config, count=len(receivers.indices), fuse_bands=fuse_bands)

    # 2-4. the parts of the packets, their order 1, the sum
    shared = dict(receivers=receivers, spectrum=spectrum, config=config, radius_m=radius_m, sums=sums,
                  progress=progress)
    skip_certificate = None
    if skip_epsilon > 0.:
        run = timed(units_with_skips, kernel, full_source, packets, epsilon=float(skip_epsilon),
                    seed_fraction=float(skip_seed_fraction), **shared)
        details, skip_certificate = run.value.rows, run.value.certificate
    else:
        run = timed(packets_in_turn, kernel, full_source, packets, **shared)
        details = run.value

    metadata = secondary_metadata(config=config, receivers=receivers, sums=sums, details=details,
                                  radius_m=radius_m, fuse_bands=fuse_bands, run=run,
                                  skip_certificate=skip_certificate)
    return SecondaryFirst(charge_pe=sums.charge_pe, bins_pe=sums.bins_pe, metadata=metadata)
