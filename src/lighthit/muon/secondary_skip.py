r"""Order 1 of the secondary packets of a muon with the omission of weak packets.

Why
---
Most packets of a muon are far from a given OM and add little to its charge.
With the grouped order-1 algorithm of :mod:`lighthit.muon.secondary_first`
every packet is computed at every OM it reaches. Here the packets whose total
contribution at an OM is a small share of the charge already computed there
are left out, and the claim is checked at every OM (a certificate). The
parts that are computed are those of steps 2-3 of
:mod:`lighthit.muon.secondary_first`; only the order of the sum changes.

Notation
--------
As in :mod:`lighthit.muon.secondary_first`, and

=========================  =====================================  ======
symbol                     name in the code                       unit
=========================  =====================================  ======
:math:`U_{p,j}`            upper bound of the all-time order 1    pe
                           of packet :math:`p` at OM :math:`j`,
                           ``plan.bounds``
:math:`S_j`                charge of the seed at OM :math:`j`,    pe
                           ``seed_charge_pe``
:math:`\epsilon_s`         ``epsilon``, omitted bound over        1
                           seed charge
--                         ``seed_fraction``, share of            1
                           :math:`\sum_p U_{p,j}` in the seed
--                         row of packet :math:`p` among the      --
                           secondary packets (``packet_row``)
=========================  =====================================  ======

Method
------
Called for ``skip_epsilon > 0`` (:func:`units_with_skips`;
:mod:`lighthit.muon.packet_skip`).

a. **Plan** (:func:`skip_plan`): for every packet and unit the OMs
   :math:`J_{p,u}`, the cost (steps of the part) and an upper bound
   :math:`U_{p,j}` of the all-time order 1 of the packet at every OM it
   reaches.
b. **Seeds** (:func:`unit_with_skips`): at an OM the packets with the largest
   bounds that cover ``seed_fraction`` of :math:`\sum_p U_{p,j}` are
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

Docs: ``docs/muon-secondaries.md``; the settings in ``docs/muon-route.md``
and ``docs/route-speed.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Callable, TypedDict

import numpy as np

from .. import prompt
from ..sources import SpectralLightElements
from .muon_packets import SourcePacket
from .packet_skip import bound_constants, packet_first_bounds, seed_packets, select_skips
from .secondary_first import (PacketRecord, SecondaryCase, SecondaryReceivers, SecondarySpectrum, SecondarySums,
                              example_secondary_case, packet_part, packet_record, part_entry, part_order1,
                              record_times, steps_in_unit, timed)

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["SkipPlan", "SkipCall", "SkipOutcome", "UnitCertificate", "BoundPool", "skip_call_of_case",
           "skip_plan", "stage_order1", "check_certificate", "unit_with_skips", "units_with_skips",
           "CERTIFICATE_ROUNDOFF"]

#: Relative slack of the check of the omission certificate. The skips are
#: chosen with the omitted bounds summed one by one (``packet_skip
#: .select_skips``) and checked with the same bounds summed by numpy; two
#: orders of a sum of :math:`P` nonnegative terms differ by at most
#: :math:`2(P - 1)\,u` relative, :math:`u = 2^{-53}`, which stays below
#: :math:`10^{-9}` up to :math:`P = 4.5\cdot 10^6` packets.
CERTIFICATE_ROUNDOFF = 1e-9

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
    secondary: list[int]
    selections: list[list[np.ndarray | None]]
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
    rows : list of PacketRecord
        One record per secondary packet, as :func:`~lighthit.muon.secondary_first.packets_in_turn`.
    touched : (P, J) bool array
        The OMs computed for every packet.
    """
    kernel: TransportKernel
    full_source: SpectralLightElements
    packets: list[SourcePacket]
    receivers: SecondaryReceivers
    spectrum: SecondarySpectrum
    config: prompt.PromptConfig
    radius_m: float
    sums: SecondarySums
    rows: list[PacketRecord]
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


def skip_call_of_case(case: SecondaryCase) -> SkipCall:
    """The :class:`SkipCall` of an example case of :mod:`lighthit.muon.secondary_first`.

    Example
    -------
    >>> call = skip_call_of_case(example_secondary_case())
    >>> [row['kind'] for row in call.rows], call.touched.shape
    (['late', 'shower', 'soft', 'soft'], (4, 2))
    """
    return SkipCall.of(case.kernel, case.event, case.packets, receivers=case.receivers, spectrum=case.spectrum,
                       config=case.config, radius_m=case.radius_m, sums=case.sums)


class UnitCertificate(TypedDict):
    """The certificate row of a unit (:func:`unit_with_skips`)."""
    wavelength_nm: list[float]
    fused: bool
    pairs: int
    seed_pairs: int
    skipped_pairs: int
    skipped_elements_x_receivers: float
    elements_x_receivers: float
    packets_fully_skipped: int
    max_omitted_bound_over_seed_charge: float
    omitted_bound_pe: list[float]
    seed_charge_pe: list[float]


@dataclass(frozen=True)
class SkipOutcome:
    """Result of the computation with omission.

    Attributes
    ----------
    rows : list of PacketRecord
        One record per secondary packet, as :func:`~lighthit.muon.secondary_first.packets_in_turn`, with the
        stage (``"seed"`` or ``"rest"``) of every part.
    certificate : dict
        ``epsilon``, ``seed_fraction``, ``plan_and_bound_cpu_s``, ``bands`` (one
        :class:`UnitCertificate` per unit) and the texts that say what is bounded.
    """
    rows: list[PacketRecord]
    certificate: dict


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
    unit_indices: list[int]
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
        part = packet_part(full_source=call.full_source, packet=packet, unit=unit, selected=selected,
                           receivers=call.receivers, spectrum=call.spectrum, config=call.config,
                           radius_m=call.radius_m)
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
        per_band = packet_first_bounds(pooled, receivers_m=receivers.positions_m[targets],
                                       areas_m2=receivers.areas_m2[targets], tables=spectrum.tables,
                                       constants=constants, receiver_radius_m=receiver_radius_m)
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

    >>> plan = skip_plan(skip_call_of_case(example_secondary_case()))
    >>> plan.secondary, plan.reach.shape
    ([1, 2, 3, 4], (32, 4, 2))
    >>> bool((plan.bounds >= 0).all() and (plan.bounds[~plan.reach] == 0).all())
    True
    >>> bool(plan.reach[:, :, 1].any())
    False
    """
    plan = empty_skip_plan(call)
    plan.plan_cpu_s = timed(fill_skip_plan, call, plan).cpu_s
    return plan


def fill_skip_plan(call: SkipCall, plan: SkipPlan) -> None:
    """Fill the reach, cost and bounds of ``plan``, packet by packet (part a)."""
    pools = bound_pools(call.spectrum)
    for packet_row in range(len(plan.secondary)):
        plan_reach(call, plan, packet_row)
        plan_bounds(call, plan, packet_row, pools=pools)
    plan.bounds[~plan.reach] = 0.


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
    >>> call = skip_call_of_case(case)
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
    record = call.rows[packet_row]
    compiled = timed(packet_part, full_source=call.full_source, packet=packet, unit=unit,
                     selected=plan.selections[packet_row][unit_index], receivers=call.receivers,
                     spectrum=call.spectrum, config=call.config, radius_m=call.radius_m)
    part = compiled.value
    applied = timed(part_order1, call.kernel, part, unit=unit, packet_number=packet_number, targets=targets,
                    receivers=call.receivers, spectrum=call.spectrum, sums=call.sums)
    call.touched[packet_row, targets] = True
    record_times(record, call.sums, unit, compile_cpu_s=compiled.cpu_s, apply_cpu_s=applied.cpu_s)
    record['wavelengths'].append(part_entry(
        call.spectrum, unit, part, om_count=len(targets), compile_cpu_s=compiled.cpu_s,
        apply_cpu_s=applied.cpu_s, prompt_metadata=applied.value.metadata, stage=stage))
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
                    seed_fraction: float) -> UnitCertificate:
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
    UnitCertificate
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
    >>> call = skip_call_of_case(case)
    >>> plan = skip_plan(call)
    >>> unit_index = int(np.flatnonzero(plan.reach.any(axis=(1, 2)))[0])
    >>> row = unit_with_skips(call, plan, unit_index=unit_index, epsilon=0., seed_fraction=.5)
    >>> row['skipped_pairs'], row['pairs'], row['max_omitted_bound_over_seed_charge']
    (0, 4, 0.0)
    """
    unit = call.spectrum.units[unit_index]
    reach, bounds, cost = plan.reach[unit_index], plan.bounds[unit_index], plan.cost[unit_index]
    om_count = len(call.receivers.indices)
    # b. seeds
    seed = seed_packets(bounds, seed_fraction) & reach
    seed_charge_pe = np.zeros(om_count)
    for packet_row in np.flatnonzero(seed.any(1)):
        seed_charge_pe += stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                                       targets=np.flatnonzero(seed[packet_row]), stage='seed')
    # c. omission
    skip = select_skips(bounds=bounds, cost=cost, seed=seed,
                        computed_seed_charge=seed_charge_pe, epsilon=epsilon) & reach
    # d. the rest
    rest = reach & ~seed & ~skip
    for packet_row in np.flatnonzero(rest.any(1)):
        stage_order1(call, plan, packet_row=packet_row, unit_index=unit_index,
                     targets=np.flatnonzero(rest[packet_row]), stage='rest')
    # e. certificate: sum of the omitted bounds <= epsilon * seed charge at every OM
    omitted_pe = np.where(skip, bounds, 0.).sum(0)
    largest_ratio = check_certificate(omitted_pe, seed_charge_pe, epsilon=epsilon)
    computed = reach & ~skip
    return UnitCertificate(
        wavelength_nm=call.spectrum.wavelengths_nm(unit), fused=unit.fused,
        pairs=int(reach.sum()), seed_pairs=int(seed.sum()), skipped_pairs=int(skip.sum()),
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
        As :func:`~lighthit.muon.secondary_first.packets_in_turn`; ``progress`` is called with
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

    >>> from lighthit.muon.secondary_first import packets_in_turn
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
    unit_certificates = []
    for unit_index in range(len(spectrum.units)):
        if not plan.reach[unit_index].any():
            continue
        unit_certificate = unit_with_skips(call, plan, unit_index=unit_index, epsilon=epsilon,
                                           seed_fraction=seed_fraction)
        unit_certificates.append(unit_certificate)
        if progress:
            progress('secondary first unit', {key: value for key, value in unit_certificate.items()
                                              if not isinstance(value, list) or key == 'wavelength_nm'})
    # f. OMs computed per packet
    for packet_row, record in enumerate(call.rows):
        record['prompt_receivers'] = int(call.touched[packet_row].sum())
    return SkipOutcome(rows=call.rows, certificate=certificate_metadata(
        epsilon=epsilon, seed_fraction=seed_fraction, plan=plan, units=unit_certificates))


def certificate_metadata(*, epsilon: float, seed_fraction: float, plan: SkipPlan, units: list[UnitCertificate]) -> dict:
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
