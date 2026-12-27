r"""Order 1 of the secondary packets of a muon, one grouped call per packet and unit.

Why
---
The secondaries of a muon are most of its steps (on the muon of
``notebooks/muon_secondaries.ipynb``: 18 665 of 22 954 steps) and they lie
along the whole track. The grouped order-1 algorithm
(:func:`lighthit.receiver_prompt.grouped_order1`) compresses its elements into pencils and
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
:math:`u`                  a unit of bands computed together            --
                           (:func:`lighthit.prompt_units
                           .band_units`)
:math:`E_{p,u}`            steps of packet :math:`p` that emit          --
                           in unit :math:`u`
:math:`\epsilon`           ``batch_charge_tolerance_pe``                pe
:math:`\epsilon_s`         ``skip_epsilon``, the relative               1
                           omission of weak packets
:math:`U_{p,j}`            upper bound of packet :math:`p` at           pe
                           OM :math:`j`
                           (:mod:`lighthit.muon.secondary_skip`)
:math:`\epsilon_{p,u}`     budget of a part, ``budget_pe``              pe
:math:`J_{p,u}`            OMs of a part                                --
:math:`q_{1,p,u,j}`        order 1 of a part at OM :math:`j`            pe
:math:`Q_{p,j}`            full-spectrum charge of packet               pe
                           :math:`p` at OM :math:`j` (common
                           charge), ``common_charge_pe[p]``
:math:`h_{1,j}`            order 1 of the OM :math:`j` per              pe
                           time bin, ``bins_pe``
=========================  ===========================================  ======

Method
------
1. **Call**: the OMs, the bands and their units
   (:func:`lighthit.muon.secondary_parts.secondary_spectrum`).
2. **Parts** (:func:`lighthit.muon.secondary_parts.every_part`): the steps of a
   packet that emit in a unit, their cone frozen at the index of the unit, and
   the OMs :math:`J_{p,u}` within reach.
3. **Order 1 of a part**: the grouped algorithm
   (:func:`lighthit.receiver_prompt.grouped_order1`; the pencil geometry
   shared between pencils at one point) at :math:`J_{p,u}`.
4. **Sum** over the packets in turn,

   .. math::
       q_{1,j} = \sum_p \sum_u q_{1,p,u,j}, \qquad
       h_{1,j} = \sum_p \sum_u h_{1,p,u,j} .

**Common charge.** The time budget of a band in the grouped algorithm adds
:math:`10^{-3}\,\lvert Q_j\rvert/B` (``receiver_prompt.COMMON_CHARGE_BUDGET``),
:math:`Q_j` the full-spectrum charge of the source at OM :math:`j`. Here
every packet has its own :math:`Q_{p,j}` (``common_charge_pe[p]``), zero at
its first unit: the fused unit of a packet sets it, and the band units of the
same packet that follow read it. Without fusion no unit is full-spectrum and
:math:`Q_{p,j} = 0`. So the time budget of a band unit depends on the
full-spectrum charge of its own packet only.

**Omission of weak packets** (``skip_epsilon > 0``) replaces the turn of the
packets by another one, with a plan, seeds and a certificate
(:class:`lighthit.muon.secondary_skip.PacketOmission`). It computes the same
parts in another order and leaves out packets under a bound.

Counts and settings are recorded by :mod:`lighthit.muon.secondary_first_record`.
Docs: ``docs/muon-secondaries.md``; the settings of the route in
``docs/muon-route.md``.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..receiver_prompt import grouped_order1
from .secondary_first_record import FirstRecord
from .secondary_parts import (DEFAULT_RADIUS_M, SecondaryCall, every_part, grouped_config, secondary_receivers,
                              secondary_spectrum)
from .secondary_skip import PacketOmission
from .step_time import timed

if TYPE_CHECKING:
    from .. import prompt
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .muon_packets import SourcePacket

__all__ = ["SecondaryFirst", "evaluate_secondary_first", "check_call", "DEFAULT_SKIP_SEED_FRACTION"]

#: Share of :math:`\sum_p U_{p,j}` covered by the seed of the omission.
#: The certificate holds for any value and only the time depends on it: 62 s
#: at 0.1, 54 s at 0.5, 51 s at 0.9 for a 200 GeV muon (``docs/muon-secondaries.md``,
#: "Settings of the packets"). The value of ``JointMuonConfig.first_skip_seed_fraction``.
DEFAULT_SKIP_SEED_FRACTION = .5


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
        Packets, bands, settings, times
        (:class:`lighthit.muon.secondary_first_record.FirstRecord`);
        ``packet_skip`` with the omission certificate when ``skip_epsilon > 0``.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


@timed(wall='wall_s', cpu='cpu_s')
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
        :math:`R`, m. The default is :data:`DEFAULT_RADIUS_M`
        (``docs/muon-secondaries.md``, "Settings of the packets").
    config : lighthit.prompt.PromptConfig, optional
        Settings of the grouped algorithm (``element_method="grouped"``; the
        screen is switched off). Default:
        ``PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6)``
        (:data:`~lighthit.muon.secondary_parts.DEFAULT_BATCH_CHARGE_TOLERANCE_PE`, the :math:`\epsilon` of
        the muon route).
    progress : callable, optional
        Called with ``("secondary first part", counts)`` after every part.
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

    >>> from lighthit.muon.secondary_parts import example_secondary_call
    >>> call = example_secondary_call()
    >>> result = evaluate_secondary_first(call.kernel, call.full_source, call.packets, np.arange(2), np.zeros(2))
    >>> bool(result.charge_pe[0] > 0), float(result.charge_pe[1]), result.bins_pe.shape
    (True, 0.0, (2, 99))
    >>> bool(0 < result.bins_pe[0].sum() <= result.charge_pe[0])
    True
    >>> [row['kind'] for row in result.metadata['packets']]
    ['late', 'shower', 'soft', 'soft']
    >>> evaluate_secondary_first(call.kernel, call.full_source, call.packets, np.arange(2), np.zeros(2), radius_m=0.)
    Traceback (most recent call last):
        ...
    ValueError: radius_m must be finite and positive, got 0.0
    """
    check_call(full_source, radius_m=radius_m, skip_epsilon=skip_epsilon, skip_seed_fraction=skip_seed_fraction)
    receivers = secondary_receivers(kernel, receiver_indices, time_origin_ns)

    # 1. Optics and units.
    call = SecondaryCall(kernel, full_source, packets, receivers=receivers, config=grouped_config(config),
                         spectrum=secondary_spectrum(kernel, full_source, fuse_bands=fuse_bands), radius_m=radius_m)

    # 2. The parts of the packets with the OMs they reach, all of them or without the weak ones.
    omission = None
    parts = every_part(call)
    if skip_epsilon > 0.:
        omission = PacketOmission(call, epsilon=float(skip_epsilon), seed_fraction=float(skip_seed_fraction))
        parts = omission.parts()

    geometry = call.geometry()
    charge_pe = np.zeros(len(receivers.indices))
    bins_pe = np.zeros((len(receivers.indices), len(call.spectrum.edges_ns) - 1))
    common_charge_pe = defaultdict(lambda: np.zeros(len(receivers.indices)))
    record = FirstRecord(call, progress)
    for part, oms in parts:
        # 3. Order 1 of the part. The fused unit of a packet writes its charge into common_charge_pe[p].
        order1 = grouped_order1(kernel, part.light, geometry, oms, reuse_geometry=True,
                                full_spectrum_charge_pe=common_charge_pe[part.packet_number])
        # 4. The sum over the parts.
        charge_pe += order1.charge
        bins_pe += order1.bins
        if omission is not None:
            omission.accept(order1.charge)
        record.add(part, oms, order1)

    return SecondaryFirst(charge_pe=charge_pe, bins_pe=bins_pe, metadata=record.metadata(omission))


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
