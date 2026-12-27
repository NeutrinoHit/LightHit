r"""Sources, clock and direct light of one muon event.

Why
---
Order 0 is sharp in direction and time, so it is computed from the original
Geant4 steps. Orders 1 and :math:`\ge 2` are smooth, and the steps of the
secondary families can go into emission cells, which are far fewer. An event
therefore reaches the route as two things: the elements that scatter, and the
clock and direct light of the steps they came from. A light sink may also have
filled the direct light while Geant4 made the steps, which are then not kept.

Notation
--------
=========================  ====================  ================================================
symbol                     name in the code      meaning, unit
=========================  ====================  ================================================
:math:`d`                  OM index              optical module
:math:`t_d`                ``origins_ns``        time zero of the OM, ns
:math:`Q_{0,d}`            ``charge_pe``         direct charge, pe
:math:`\mathbf x_i,
\hat u_i, h_i, t_i`        ``start_m``, ...      start, direction, length, m, and start time, ns,
                                                 of step :math:`i`
:math:`n_{g,\min}`         ``group_index``       smallest group index of the spectrum
=========================  ====================  ================================================

Method
------
1. **OMs** (:func:`computed_oms`): a given list of OMs restricts the detector,
   and all of them are computed in detail (threshold zero).
2. **Clock** (:func:`event_clock`): a common clock of the event, or the
   earliest arrival of any light,

   .. math::
       t_d = \min_i \Big( t_i + \frac{n_{g,\min}}{c}\,
       \min_{0 \le s \le h_i} |\mathbf x_d - \mathbf x_i - s\,\hat u_i| \Big) .

3. **Direct light** (:func:`direct_light`): the direct ring
   (:mod:`lighthit.direct_ring`) of the original steps on that clock.
4. **Cells** (:func:`lighthit.streamed.muon_cells`): the steps of the families
   go into emission cells; the muon's own steps stay.

:func:`muon_source` performs the steps for stored and for streamed events. See
docs/muon-route.md and docs/streamed-showers.md.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .kernel_subset import subset_kernel
from .step_time import timed

if TYPE_CHECKING:
    from ..emission_cells import EmissionCells
    from ..sources import SpectralLightElements
    from ..streamed import StreamedMuon
    from ..transport import TransportKernel


@dataclass(frozen=True)
class DirectLight:
    """Order 0 of every OM on the event clock.

    Attributes
    ----------
    charge_pe : (D,) array
        :math:`Q_{0,d}`, pe.
    bins_pe : (D, B) array
        Direct charge in the relative time bins, pe.
    metadata : dict
        ``ring``: how the light was obtained; ``seconds``: wall time, s.
    """

    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class MuonSource:
    """One muon event as the route reads it.

    Attributes
    ----------
    kernel : TransportKernel
        Medium, readout and the OMs to compute.
    elements : SpectralLightElements
        The muon's own steps and the steps or cells of its families.
    ancestry : dict
        Family table of ``elements``.
    primary_uid : int
        Identifier of the muon.
    origins_ns : (D,) array or None
        Clock :math:`t_d`, ns; None when the route takes the earliest arrival.
    direct : DirectLight or None
        Order 0 of the original steps; None when ``elements`` are those steps.
    record : dict
        Provenance: ``emission_cells`` and, for a streamed event, ``streamed``.
    """

    kernel: TransportKernel
    elements: SpectralLightElements
    ancestry: dict
    primary_uid: int
    origins_ns: np.ndarray | None
    direct: DirectLight | None
    record: dict


def muon_source(kernel: TransportKernel, source: SpectralLightElements | StreamedMuon, ancestry: dict | None, *,
                primary_uid: int, cells: EmissionCells | None, receivers: ArrayLike | None = None,
                time_origin_ns: ArrayLike | None = None) -> MuonSource:
    """Scattering elements, clock and direct light of a stored or streamed event.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and readout.
    source : SpectralLightElements or StreamedMuon
        Stored steps, or the output of a light sink.
    ancestry : dict or None
        Family table of stored steps; a streamed muon carries its own.
    primary_uid : int
        Identifier of the muon among stored steps.
    cells : EmissionCells or None
        Lattice of the emission cells; None keeps every stored step.
    receivers : (D,) int array, optional
        OMs to compute; every OM by default.
    time_origin_ns : (D,) array, optional
        Common clock of the event, ns.

    Returns
    -------
    MuonSource

    Example
    -------
    Without cells the stored steps go to the route as they are:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> steps, ancestry = example_muon_event()
    >>> event = muon_source(example_kernel([[3., 0., 0.]]), steps, ancestry, primary_uid=1, cells=None)
    >>> event.elements is steps, event.direct
    (True, None)
    """
    from ..direct_ring import ring_unavailable
    from ..streamed import StreamedMuon, muon_cells

    # 1. The OMs of the call.
    local = kernel if receivers is None else computed_oms(kernel, receivers)

    # 2-4. A light sink has filled the direct light and the cells already.
    if isinstance(source, StreamedMuon):
        if ancestry is not None and ancestry is not source.ancestry:
            raise ValueError("a streamed muon brings its own ancestry")
        streamed = source if receivers is None else source.restricted(receivers)
        origins_ns = streamed.time_origin_ns if time_origin_ns is None else np.asarray(time_origin_ns, float)
        charge_pe, bins_pe = streamed.direct(origins_ns, kernel.config.relative_time_edges_ns)
        sink = dict(method='direct ring filled while the steps were made (streamed)')
        return MuonSource(local, streamed.elements, source.ancestry, source.primary_uid, origins_ns,
                          direct=DirectLight(charge_pe, bins_pe, metadata=dict(ring=sink)),
                          record=dict(streamed=dict(streamed.info), emission_cells=None))

    # Stored steps that stay steps: the route computes their clock and direct light.
    stored = MuonSource(local, source, ancestry, primary_uid, time_origin_ns, direct=None,
                        record=dict(emission_cells=None))
    if cells is None:
        return stored
    refusal = ring_unavailable(local)
    if refusal is not None:
        return replace(stored, record=dict(emission_cells=dict(used=False, reason=refusal)))
    steps = local.source_elements(source)
    if steps.cone_model != 'spectral':
        return replace(stored, record=dict(emission_cells=dict(used=False, reason='cells need spectral cones')))

    # 4. Cells of the families. The largest phase index has the widest Cherenkov cone,
    # cos(theta_c) = 1 / (beta n_max), which bounds the directions merged into one cell.
    n_max = float(np.max(local.medium.sample(np.asarray(local.wavelength.wavelength_nm, float))['phase_index']))
    families = muon_cells(steps, ancestry, primary_uid, cells=cells, max_phase=n_max)
    if families is None:
        reason = 'no family steps, or steps not from the muon'
        return replace(stored, record=dict(emission_cells=dict(used=False, reason=reason)))

    # 2-3. Clock and direct light of the steps before the cells.
    origins_ns = event_clock(local, steps, time_origin_ns)
    direct = direct_light(local, steps, origins_ns)
    ring = dict(direct.metadata['ring'], steps='stored steps, before their families went into emission cells')
    return MuonSource(local, families.elements, families.ancestry, primary_uid, origins_ns,
                      direct=replace(direct, metadata=dict(direct.metadata, ring=ring)),
                      record=dict(emission_cells=dict(families.info, used=True)))


def computed_oms(kernel: TransportKernel, receivers: ArrayLike) -> TransportKernel:
    """The kernel of the OMs ``receivers``, each computed whatever its charge (step 1).

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = computed_oms(example_kernel([[3., 0., 0.], [9., 0., 0.]]), [1])
    >>> kernel.detector.positions_m.tolist(), kernel.config.threshold_pe
    ([[9.0, 0.0, 0.0]], 0.0)
    """
    local = subset_kernel(kernel, receivers)
    local.config = replace(kernel.config, threshold_pe=0.)
    return local


def event_clock(kernel: TransportKernel, steps: SpectralLightElements, time_origin_ns: ArrayLike | None = None, *,
                group_index: float | None = None) -> np.ndarray:
    r"""Time zero :math:`t_d` of every OM: the given one, or the earliest arrival of any light (step 2).

    The smallest group index of the spectrum makes the delay the shortest, so no
    light of any wavelength arrives before :math:`t_d`.

    Parameters
    ----------
    kernel : TransportKernel
        OM positions, medium and wavelength nodes.
    steps : SpectralLightElements
        Steps of the event.
    time_origin_ns : (D,) array, optional
        Common clock, ns.
    group_index : float, optional
        :math:`n_{g,\min}`; the smallest value at the wavelength nodes of the
        kernel by default.

    Returns
    -------
    (D,) array
        ns.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> event_clock(kernel, example_step(), [7.]).tolist()
    [7.0]
    >>> bool(event_clock(kernel, example_step())[0] > 0.)
    True
    """
    from ..basis_response import earliest_element_arrival

    if time_origin_ns is None:
        if group_index is None:
            group_index = float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)['group_index']))
        return earliest_element_arrival(
            receivers=np.ascontiguousarray(kernel.detector.positions_m), starts=steps.start_m,
            directions=steps.direction, lengths=steps.length_m, start_ns=steps.start_ns,
            group_index=group_index)
    origins_ns = np.asarray(time_origin_ns, float)
    if origins_ns.shape != (len(kernel.detector.positions_m),) or not np.isfinite(origins_ns).all():
        raise ValueError('time_origin_ns must hold one finite origin per OM, '
                         f'{len(kernel.detector.positions_m)} OMs, got shape {origins_ns.shape}')
    return origins_ns


@timed(wall='seconds')
def direct_light(kernel: TransportKernel, steps: SpectralLightElements, origins_ns: np.ndarray) -> DirectLight:
    """Order 0 of the steps by the direct ring on the clock ``origins_ns`` (step 3).

    Parameters
    ----------
    kernel : TransportKernel
        OMs that are spheres of one radius, and uniform time bins.
    steps : SpectralLightElements
        Original steps.
    origins_ns : (D,) array
        :math:`t_d`, ns.

    Returns
    -------
    DirectLight

    Example
    -------
    One step of 1 mm and an OM 10 m away on its cone:

    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> light = direct_light(kernel, example_step(), event_clock(kernel, example_step()))
    >>> bool(light.charge_pe[0] > 0.), sorted(light.metadata)
    (True, ['ring', 'seconds'])
    """
    from ..direct_ring import direct_ring, require_ring

    require_ring(kernel)
    charge_pe, bins_pe, ring = direct_ring(kernel=kernel, source=steps, time_origin_ns=origins_ns,
                                           relative_edges_ns=kernel.config.relative_time_edges_ns)
    return DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, metadata=dict(ring=dict(ring)))
