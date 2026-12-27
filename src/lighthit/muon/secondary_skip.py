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
                           ``plan.bounds_pe``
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
:class:`PacketOmission` plans the parts and gives them out in this order; the
caller computes each part and returns its charge.

a. **Plan** (:func:`skip_plan`): for every packet and unit the OMs
   :math:`J_{p,u}`, the cost (steps of the part) and an upper bound
   :math:`U_{p,j}` of the all-time order 1 of the packet at every OM it
   reaches (:mod:`lighthit.muon.packet_skip`).

Then, unit by unit (:meth:`PacketOmission.parts`):

b. **Seeds** (:func:`lighthit.muon.packet_skip.seed_packets`): at an OM the
   packets with the largest bounds that cover ``seed_fraction`` of
   :math:`\sum_p U_{p,j}` are computed first (the seed, charge :math:`S_j`).
c. **Omission** (:func:`lighthit.muon.packet_skip.select_skips`): packets are
   left out while

   .. math::
       \sum_{p\ \text{left out}} U_{p,j} \le \epsilon_s\, S_j .

d. **The rest** of the packets are computed.
e. **Certificate** (:func:`check_certificate`): the inequality of c is checked
   at every OM with the slack :data:`CERTIFICATE_ROUNDOFF`. Order 1 of the
   grouped algorithm is a nonnegative sum, so the charge left out at an OM is
   at most :math:`\epsilon_s` times the computed charge.

Docs: ``docs/muon-secondaries.md``; the settings in ``docs/muon-route.md``.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .muon_packets import SourcePacket
from .packet_skip import bound_constants, packet_first_bounds, seed_packets, select_skips
from .secondary_parts import packet_part
from .step_time import timed

if TYPE_CHECKING:
    from .secondary_parts import PacketPart, SecondaryCall, SecondarySpectrum

__all__ = ["SkipPlan", "BoundPool", "PacketOmission", "bound_pools", "skip_plan", "packet_bounds",
           "check_certificate", "CERTIFICATE_ROUNDOFF"]

#: Relative slack of the check of the omission certificate. The skips are
#: chosen with the omitted bounds summed one by one (``packet_skip
#: .select_skips``) and checked with the same bounds summed by numpy; two
#: orders of a sum of :math:`P` nonnegative terms differ by at most
#: :math:`2(P - 1)\,u` relative, :math:`u = 2^{-53}`, which stays below
#: :math:`10^{-9}` up to :math:`P = 4.5\cdot 10^6` packets.
CERTIFICATE_ROUNDOFF = 1e-9


@dataclass(frozen=True)
class SkipPlan:
    r"""The plan of the omission (part a).

    :math:`P` counts the secondary packets, in the order of ``call.secondary``.

    Attributes
    ----------
    reach : (U, P, J) bool array
        The OMs :math:`J_{p,u}` of every part.
    bounds_pe : (U, P, J) array
        :math:`U_{p,j}` of every unit, 0 outside :math:`J_{p,u}`, pe.
    cost : (U, P) array
        Steps of every part.
    metadata : dict
        ``plan_and_bound_cpu_s``: CPU time of the plan, s.
    """
    reach: np.ndarray
    bounds_pe: np.ndarray
    cost: np.ndarray
    metadata: dict = field(default_factory=dict)


class BoundPool(NamedTuple):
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


class PacketOmission:
    r"""The parts of the packets in the order seeds, rest, and the certificate of those left out.

    Parameters
    ----------
    call : SecondaryCall
        Step 1 of :mod:`lighthit.muon.secondary_parts`.
    epsilon : float
        :math:`\epsilon_s`, in [0, 1).
    seed_fraction : float
        Share of :math:`\sum_p U_{p,j}` covered by the seed, in (0, 1].

    Example
    -------
    With :math:`\epsilon_s = 0` nothing is left out: the seeds and the rest
    together are every part.

    >>> from lighthit.muon.secondary_parts import every_part, example_secondary_call
    >>> call = example_secondary_call()
    >>> omission = PacketOmission(call, epsilon=0., seed_fraction=.5)
    >>> computed = 0
    >>> for part, oms in omission.parts():
    ...     omission.accept(np.where(np.arange(2) == 0, 1e-3, 0.))
    ...     computed += len(oms)
    >>> computed == sum(len(oms) for _, oms in every_part(call))
    True
    >>> omission.certificate()['bands'][0]['skipped_pairs']
    0
    """

    def __init__(self, call: SecondaryCall, *, epsilon: float, seed_fraction: float) -> None:
        """Plan the parts of ``call`` (part a)."""
        self.call = call
        self.epsilon = epsilon
        self.seed_fraction = seed_fraction
        self.plan = skip_plan(call)
        self.unit_charge_pe = np.zeros(len(call.receivers.indices))
        self.unit_certificates: list[dict] = []

    def parts(self) -> Iterator[tuple[PacketPart, np.ndarray]]:
        """Unit by unit, the seeds of every OM, then the parts that are not left out (parts b to e).

        Yields
        ------
        PacketPart, (W,) int array
            A part and its OMs. The caller passes the charge of the part to
            :meth:`accept` before it asks for the next one.
        """
        for unit_index in np.flatnonzero(self.plan.reach.any(axis=(1, 2))):
            reach, bounds_pe = self.plan.reach[unit_index], self.plan.bounds_pe[unit_index]
            cost = self.plan.cost[unit_index]
            self.unit_charge_pe[:] = 0.

            # b. The seeds and their charge S_j.
            seed = seed_packets(bounds_pe, self.seed_fraction) & reach
            yield from self._selected(unit_index, seed)
            seed_charge_pe = self.unit_charge_pe.copy()

            # c. The packets left out.
            skip = select_skips(bounds=bounds_pe, cost=cost, seed=seed, computed_seed_charge=seed_charge_pe,
                                epsilon=self.epsilon) & reach

            # d. The rest.
            yield from self._selected(unit_index, reach & ~seed & ~skip)

            # e. The certificate.
            omitted_pe = np.where(skip, bounds_pe, 0.).sum(0)
            largest_ratio = check_certificate(omitted_pe, seed_charge_pe, epsilon=self.epsilon)
            unit = self.call.spectrum.units[unit_index]
            self.unit_certificates.append(dict(
                wavelength_nm=self.call.spectrum.wavelengths_nm(unit), fused=unit.fused,
                pairs=int(reach.sum()), seed_pairs=int(seed.sum()), skipped_pairs=int(skip.sum()),
                skipped_elements_x_receivers=float((cost[:, None] * skip).sum()),
                elements_x_receivers=float((cost[:, None] * reach).sum()),
                packets_fully_skipped=int((reach.any(1) & ~(reach & ~skip).any(1)).sum()),
                max_omitted_bound_over_seed_charge=largest_ratio,
                omitted_bound_pe=omitted_pe.tolist(), seed_charge_pe=seed_charge_pe.tolist()))

    def accept(self, charge_pe: np.ndarray) -> None:
        """Add the charge of the part given out last, (J,) array, pe."""
        self.unit_charge_pe += charge_pe

    def _selected(self, unit_index: int, selected: np.ndarray) -> Iterator[tuple[PacketPart, np.ndarray]]:
        """The parts of a unit marked in ``selected`` (P, J), with their OMs."""
        for packet_row in np.flatnonzero(selected.any(1)):
            part = packet_part(self.call, self.call.secondary[packet_row], int(unit_index))
            yield part, np.flatnonzero(selected[packet_row])

    def certificate(self) -> dict:
        """The ``packet_skip`` entry of the metadata: the settings, the claim and one row per unit."""
        return dict(epsilon=self.epsilon, seed_fraction=self.seed_fraction, **self.plan.metadata,
                    bands=self.unit_certificates,
                    certificate=('per evaluation unit and receiver, omitted all-time Q1 <= sum of '
                                 'rigorous packet bounds <= epsilon * computed seed Q1 of that '
                                 'receiver, for the supplied positive spectral quadrature'),
                    bound='min(finite-ray, infinite-line) per element and band; track_first_bounds')


@timed(cpu='plan_and_bound_cpu_s')
def skip_plan(call: SecondaryCall) -> SkipPlan:
    r"""The OMs, cost and bound :math:`U_{p,j}` of every packet and unit (part a).

    Parameters
    ----------
    call : SecondaryCall
        Step 1 of :mod:`lighthit.muon.secondary_parts`.

    Returns
    -------
    SkipPlan

    Example
    -------
    The bounds are nonnegative and vanish where the part does not reach:

    >>> from lighthit.muon.secondary_parts import example_secondary_call
    >>> plan = skip_plan(example_secondary_call())
    >>> plan.reach.shape
    (32, 4, 2)
    >>> bool((plan.bounds_pe >= 0).all() and (plan.bounds_pe[~plan.reach] == 0).all())
    True
    >>> bool(plan.reach[:, :, 1].any())
    False
    """
    shape = (len(call.spectrum.units), len(call.secondary), len(call.receivers.indices))
    plan = SkipPlan(reach=np.zeros(shape, bool), bounds_pe=np.zeros(shape), cost=np.zeros(shape[:2]))
    pools = bound_pools(call.spectrum)
    for packet_row, packet_number in enumerate(call.secondary):
        for unit_index in range(shape[0]):
            part = packet_part(call, packet_number, unit_index)
            if part is not None:
                plan.reach[unit_index, packet_row, part.receivers] = True
                plan.cost[unit_index, packet_row] = len(part.light.elements)
        plan.bounds_pe[:, packet_row] = packet_bounds(call, packet_number, plan.reach[:, packet_row], pools=pools)
    plan.bounds_pe[~plan.reach] = 0.
    return plan


def bound_pools(spectrum: SecondarySpectrum) -> list[BoundPool]:
    """The pools of the bounds of :func:`skip_plan`.

    With a fused unit the pools are the fused unit's steps and, for the band
    units, the steps that emit in some band but not in all; without it, all
    the steps that emit in some band, for every unit.

    Example
    -------
    >>> from lighthit.muon.secondary_parts import example_secondary_call
    >>> spectrum = example_secondary_call(fuse_bands=True).spectrum
    >>> [(len(pool.unit_indices), int(pool.valid.sum())) for pool in bound_pools(spectrum)]
    [(1, 11), (32, 0)]
    """
    units = spectrum.units
    if units[0].fused:
        return [BoundPool([0], units[0].valid),
                BoundPool(list(range(1, len(units))), spectrum.common_valid & ~units[0].valid)]
    return [BoundPool(list(range(len(units))), spectrum.common_valid)]


def packet_bounds(call: SecondaryCall, packet_number: int, reach: np.ndarray, *, pools: list[BoundPool]) -> np.ndarray:
    r"""Bound :math:`U_{p,j}` of every unit of one packet (part a).

    The bound of a unit is the sum over its bands of
    :func:`lighthit.muon.packet_skip.packet_first_bounds` (the smaller of a
    finite-ray and an infinite-line bound per step and band) on the steps of
    the packet in a pool. The fused unit has the pool of its own steps with its
    frozen cone. The band units have the steps that emit in some band but not
    in all: the bright fused steps cannot certify the small charge of a band
    unit.

    Parameters
    ----------
    call : SecondaryCall
        Step 1 of :mod:`lighthit.muon.secondary_parts`.
    packet_number : int
        :math:`p`.
    reach : (U, J) bool array
        The OMs :math:`J_{p,u}`.
    pools : list of BoundPool
        :func:`bound_pools`.

    Returns
    -------
    (U, J) array
        pe; 0 at the OMs that no unit of a pool reaches.
    """
    packet, units, receivers = call.packets[packet_number], call.spectrum.units, call.receivers
    constants = bound_constants(call.kernel)
    receiver_radius_m = call.kernel.receiver_contract()['radius_m']
    indices = np.asarray(packet.indices)
    bounds_pe = np.zeros(reach.shape)
    for pool in pools:
        oms = np.flatnonzero(reach[pool.unit_indices].any(0))
        if not len(oms):
            continue
        steps = SourcePacket(packet.kind, indices[pool.valid[indices]]).source(call.full_source)
        first_unit = units[pool.unit_indices[0]]
        if first_unit.fused:
            steps = replace(steps, cone_model='frozen', reference_phase_index=float(first_unit.cone_index))
        per_band = packet_first_bounds(steps, receivers_m=receivers.positions_m[oms], areas_m2=receivers.areas_m2[oms],
                                       tables=call.spectrum.tables, constants=constants,
                                       receiver_radius_m=receiver_radius_m)
        for unit_index in pool.unit_indices:
            bounds_pe[unit_index, oms] = per_band[units[unit_index].bands].sum(0)
    return bounds_pe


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
