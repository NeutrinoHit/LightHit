r"""Metadata of order 1 of the secondaries: packets, units, settings and counts.

Why
---
The record says which packets were computed at which OMs, with what budgets, and
how the charge splits between the units of bands. It is filled from finished
parts, so that :mod:`lighthit.muon.secondary_first` holds the physics only.

Notation
--------
As in :mod:`lighthit.muon.secondary_first`: :math:`p` is a packet, :math:`u` a
unit of bands, :math:`j` an OM of the call and :math:`q_{1,p,u,j}` the order-1
charge of a part, pe.

Method
------
1. :meth:`FirstRecord.add` keeps the counts and the solver's metadata of a part
   and adds its charge to that of its unit,

   .. math:: q_{1,u,j} = \sum_p q_{1,p,u,j} .

2. :meth:`FirstRecord.metadata` writes the rows of the packets, of the bands
   and of the fused unit, and the settings of the call.

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..receiver_segment import Order1Result
    from .secondary_parts import PacketPart, SecondaryCall
    from .secondary_skip import PacketOmission


class FirstRecord:
    """Counts of one call of :func:`lighthit.muon.secondary_first.evaluate_secondary_first`.

    Attributes
    ----------
    call : SecondaryCall
        Inputs of the call.
    progress : callable or None
        Called with ``("secondary first part", counts)`` after every part.
    parts : dict of list
        Per packet number: the entries of its computed parts.
    computed : dict of (J,) bool arrays
        Per packet number: the OMs at which a part was computed.
    unit_charge_pe : (U, J) array
        :math:`q_{1,u,j}`, pe.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.muon.secondary_parts import every_part, example_secondary_call
    >>> call = example_secondary_call()
    >>> record = FirstRecord(call)
    >>> part, oms = next(every_part(call))
    >>> record.add(part, oms, SimpleNamespace(charge=np.array([2., 0.]), metadata={}))
    >>> metadata = record.metadata()
    >>> metadata['wavelengths'][0]['charge_pe_per_om'], metadata['packets'][0]['prompt_receivers']
    ([2.0, 0.0], 1)
    """

    def __init__(self, call: SecondaryCall, progress: Callable | None = None) -> None:
        """An empty record of ``call``."""
        oms = len(call.receivers.indices)
        self.call = call
        self.progress = progress
        self.parts = {number: [] for number in call.secondary}
        self.computed = {number: np.zeros(oms, bool) for number in call.secondary}
        self.unit_charge_pe = np.zeros((len(call.spectrum.units), oms))

    def add(self, part: PacketPart, oms: np.ndarray, order1: Order1Result) -> None:
        """Record a part computed at the OMs ``oms``, positions in the receivers of the call."""
        unit = self.call.spectrum.units[part.unit_index]
        metadata = {key: value.tolist() if isinstance(value, np.ndarray) else value
                    for key, value in order1.metadata.items()}
        self.unit_charge_pe[part.unit_index] += order1.charge
        self.computed[part.packet_number][oms] = True
        self.parts[part.packet_number].append(dict(
            wavelength_nm=self.call.spectrum.wavelengths_nm(unit), fused=unit.fused,
            source_elements=len(part.light.elements), receivers=len(oms), batch_charge_tolerance_pe=part.budget_pe,
            prompt_metadata=metadata))
        if self.progress:
            self.progress('secondary first part', dict(packet=part.packet_number, fused=unit.fused,
                                                       elements=len(part.light.elements), receivers=len(oms)))

    def metadata(self, omission: PacketOmission | None = None) -> dict:
        """The rows and the settings of the call; ``packet_skip`` holds the certificate of ``omission``."""
        call = self.call
        fused = call.spectrum.units[0].fused
        rest = 'one fused all-band unit plus per-band threshold remainders' if fused else 'one unit per band'
        record = dict(
            packets=self._packet_rows(), wavelengths=self._band_rows(), config=asdict(call.config),
            orders=[1], first_backend='grouped', prompt_radius_m=float(call.radius_m),
            receiver_indices=call.receivers.indices.tolist(),
            source_representation='spectral secondary elements, grouped separately by packet; ' + rest,
            ballistic_computed=False, primary_computed=False,
            limitation='grouping and quadrature of the grouped prompt solver')
        if fused:
            unit = call.spectrum.units[0]
            record['fused_bands'] = dict(
                bands=unit.bands, cone_phase_index=unit.cone_index, pixel_face=int(call.config.fused_pixel_face),
                ring_nodes=int(call.config.fused_ring_nodes), secondary_elements=self._secondary_steps(0),
                charge_pe_per_om=self.unit_charge_pe[0].tolist())
        if omission is not None:
            record['packet_skip'] = omission.certificate()
        return record

    def _packet_rows(self) -> list[dict]:
        """One row per secondary packet: its steps, the number of OMs computed and its parts."""
        rows = []
        for number in self.call.secondary:
            packet = self.call.packets[number]
            rows.append(dict(packet=number, kind=packet.kind, family_uid=packet.family_uid,
                             elements=len(packet.indices), prompt_receivers=int(self.computed[number].sum()),
                             wavelengths=self.parts[number]))
        return rows

    def _band_rows(self) -> list[dict]:
        """One row per band: emitting steps of the event and of the secondaries, and the charge of its unit."""
        spectrum = self.call.spectrum
        rows = []
        for unit_index, unit in enumerate(spectrum.units):
            if unit.fused:
                continue
            band = unit.bands[0]
            rows.append(dict(wavelength_nm=float(spectrum.tables['wavelength_nm'][band]),
                             source_elements=int(spectrum.band_valid[band].sum()),
                             secondary_elements=self._secondary_steps(unit_index),
                             charge_pe_per_om=self.unit_charge_pe[unit_index].tolist()))
        return rows

    def _secondary_steps(self, unit_index: int) -> int:
        """Steps of the secondary packets that emit in a unit."""
        valid = self.call.spectrum.units[unit_index].valid
        return sum(int(valid[np.asarray(self.call.packets[number].indices)].sum()) for number in self.call.secondary)
