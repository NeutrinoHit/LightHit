r"""Orders :math:`\ge 2` of all secondary packets at the selected optical modules (OMs).

Why
---
Every packet of secondaries has its own axis and clock, so its multiply
scattered light is computed from its own point source. The cost is a matrix
product per wavelength node and radial interval; packets that share one product
are cheaper than packets applied one by one. The sources therefore wait in a
queue until they hold ``ge2_batch_points`` points.

Notation
--------
======================  =====================  ================================================
symbol                  name in the code       meaning, unit
======================  =====================  ================================================
:math:`d`               OM index               selected OM
:math:`\omega`          ``omega_per_ns``       angular frequency, rad/ns
:math:`S_d(\omega)`     ``spectrum_pe``        absolute-time spectrum of orders
                                               :math:`\ge 2`, (F, D), pe
:math:`\beta`           ``beta``               velocity of a step divided by :math:`c`
:math:`\rho(\beta)`     ``fold.residual``      residual of the band fold
======================  =====================  ================================================

Method
------
For every secondary packet, in the order of the partition:

1. **OMs**: those within the outer radius of the point kernels that the omission
   plan keeps (:meth:`lighthit.muon.ge2_omission.OmissionPlan.kept`).
2. **Folded steps**: the steps with
   :math:`\rho(\beta) \le` ``ge2_fold_tolerance`` become points in the node
   bands of the prepared fold and join the folded queue.
3. **Other steps** become points at every wavelength node and join the full
   queue. A packet above the memory limit is added at once by the axial response
   (:func:`lighthit.muon.axial_band.axial_band_spectra`).
4. **Queues** (:class:`PointQueue`): a queue that holds enough points adds the
   responses of its packets to :math:`S_d(\omega)`. After the last packet both
   queues are emptied, the full one first.

The order of the additions fixes the last bits of the answer. See
docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .axial_band import axial_band_spectra
from .packet_points import SecondaryOptics, packet_frame, packet_points, radiates
from .step_time import timed_method

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .ge2_omission import OmissionPlan
    from .muon_packets import SourcePacket
    from .point_ge2_blas import PointSource
    from .prepared_fold import PreparedFold
    from .settings import JointMuonConfig

TOO_LARGE = 'axial basis: the point source exceeds max_payload_bytes'
"""Record of a packet that took the axial response because of its size."""


@dataclass(frozen=True)
class SecondaryGe2:
    r"""Multiply scattered light of the secondaries.

    Attributes
    ----------
    spectrum_pe : (F, D) complex array
        :math:`S_d(\omega)`, pe.
    packets : list of dict
        One row per secondary packet: kind, family, steps, OMs and points.
    full, folded : PointQueue
        The emptied queues, with the points that they applied.
    """

    spectrum_pe: np.ndarray
    packets: list[dict]
    full: PointQueue
    folded: PointQueue


@dataclass
class PointQueue:
    """Point sources that wait for a common matrix product (step 4).

    Attributes
    ----------
    bands : str
        ``'full'`` or ``'folded'``, for the progress messages.
    bundle : dict or None
        Point kernels of the queue: every node, or the folded bands. None for
        a folded queue without a fold; it stays empty.
    scale : (B, D) array or None
        Weight, efficiency and area of the OMs in those bands.
    waiting : dict of int to PointSource
        Sources to apply, by the number of their packet.
    points : int
        Points that wait.
    applied_points : int
        Points applied so far.
    seconds : dict
        CPU seconds of the products, ``apply_cpu_s``.
    """

    bands: str
    bundle: dict | None
    scale: np.ndarray | None
    waiting: dict[int, PointSource] = field(default_factory=dict)
    points: int = 0
    applied_points: int = 0
    seconds: dict = field(default_factory=lambda: dict(apply_cpu_s=0.))

    def add(self, number: int, source: PointSource) -> None:
        """Let the source of packet ``number`` wait for the next product."""
        self.waiting[number] = source
        self.points += len(source.times_ns)

    @timed_method('seconds', cpu='apply_cpu_s')
    def apply_to(self, spectrum_pe: np.ndarray, optics: SecondaryOptics, *, precision: str,
                 progress: Callable) -> None:
        """Add the responses of the waiting sources to ``spectrum_pe`` and empty the queue."""
        from .point_ge2_blas import apply_point_spectral_blas_multi

        if not self.waiting:
            return
        spectrum_pe += apply_point_spectral_blas_multi(
            bundle=self.bundle, items=list(self.waiting.values()), receivers_m=optics.positions_m,
            looks=optics.looks, alpha=optics.alpha, out_scale=self.scale, azimuthal_degree=optics.azimuthal_degree,
            radial_window_m=optics.radial_window_m, precision=precision)
        progress('secondary multiple-scattering batch',
                 dict(bands=self.bands, packets=tuple(self.waiting), points=self.points))
        self.applied_points += self.points
        self.points = 0
        self.waiting.clear()


def secondary_ge2(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket], *,
                  optics: SecondaryOptics, fold: PreparedFold, plan: OmissionPlan, config: JointMuonConfig,
                  progress: Callable) -> SecondaryGe2:
    r"""Sum the point responses of every secondary packet.

    Parameters
    ----------
    kernel : TransportKernel
        Frequency grid.
    source : SpectralLightElements
        All steps of the event.
    packets : list of SourcePacket
        Partition of the event; the primary is passed over.
    optics : SecondaryOptics
        Selected OMs and the point kernels at every node.
    fold : PreparedFold
        Folded kernels, or none.
    plan : OmissionPlan
        Packet-OM pairs left out.
    config : JointMuonConfig
        The ``ge2_*`` settings.
    progress : callable
        Receives stage names and work counts.

    Returns
    -------
    SecondaryGe2

    Example
    -------
    Without secondary packets the spectrum is zero at every frequency:

    >>> from types import SimpleNamespace
    >>> from lighthit.muon.ge2_omission import OmissionPlan
    >>> from lighthit.muon.prepared_fold import PreparedFold
    >>> from lighthit.muon.settings import JointMuonConfig
    >>> kernel = SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([0., .1])))
    >>> optics = SimpleNamespace(ids=np.array([4]), bundle={}, scale=None)
    >>> secondary_ge2(kernel, None, [], optics=optics, fold=PreparedFold(), plan=OmissionPlan(),
    ...               config=JointMuonConfig(), progress=lambda stage, counts: None).spectrum_pe.tolist()
    [[0j], [0j]]
    """
    from .muon_packets import support_sphere

    omega_per_ns = kernel.config.omega_per_ns
    spectrum_pe = np.zeros((len(omega_per_ns), len(optics.ids)), complex)
    full = PointQueue('full', bundle=optics.bundle, scale=optics.scale)
    folded = PointQueue('folded', bundle=fold.bundle, scale=fold.node_rows(optics.scale))
    apply = dict(optics=optics, precision=config.ge2_blas_precision, progress=progress)
    rows = []
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        distance_m = support_sphere(part).distance_m(optics.positions_m)

        # 1. OMs within the outer radius that the omission plan keeps.
        within = np.flatnonzero(distance_m <= optics.radial_window_m[1])
        oms = plan.kept(number, within)
        row = dict(packet=number, kind=packet.kind, family_uid=packet.family_uid, elements=len(part),
                   prompt_receivers=int(np.count_nonzero(distance_m <= config.prompt_radius_m)), ge2_rows=0)
        if number in plan.keep:
            row['ge2_skipped_receivers'] = len(within) - len(oms)

        if len(oms):
            # 2. Steps that the band fold represents, in its node bands.
            in_fold = _queue_folded_steps(folded, number, part, oms, optics=optics, fold=fold, config=config)
            if folded.points >= config.ge2_batch_points:
                folded.apply_to(spectrum_pe, **apply)

            # 3. The other steps at every wavelength node.
            others = _other_steps(part, in_fold, optics)
            if others is not None:
                row |= _add_steps(full, spectrum_pe, number, others, oms, optics=optics, config=config,
                                  omega_per_ns=omega_per_ns)
            if full.points >= config.ge2_batch_points:
                full.apply_to(spectrum_pe, **apply)
            if in_fold.any():
                row['ge2_folded_elements'] = int(in_fold.sum())
        rows.append(row)
        progress('secondary packet', row)

    # 4. The sources that still wait, the full queue first.
    full.apply_to(spectrum_pe, **apply)
    folded.apply_to(spectrum_pe, **apply)
    return SecondaryGe2(spectrum_pe=spectrum_pe, packets=rows, full=full, folded=folded)


def _queue_folded_steps(folded: PointQueue, number: int, part: SpectralLightElements, oms: np.ndarray, *,
                        optics: SecondaryOptics, fold: PreparedFold, config: JointMuonConfig) -> np.ndarray:
    r"""Queue the steps with :math:`\rho(\beta) \le` ``ge2_fold_tolerance``; return which steps those are (step 2)."""
    from .point_ge2_blas import PointSource

    none = np.zeros(len(part), bool)
    in_fold = fold.residual(part.beta) <= config.ge2_fold_tolerance
    if not in_fold.any() or not radiates(part.beta, optics.phase_index.max()).any():
        return none
    frame = packet_frame(part, optics)
    points = packet_points(part.subset(in_fold), optics, frame=frame, config=config, bands=list(fold.fold.bands))
    if points is None:
        return none
    folded.add(number, PointSource(frame=frame, points_m=points.points_m, angular=points.angular,
                                   times_ns=points.times_ns, targets=oms))
    return in_fold


def _other_steps(part: SpectralLightElements, in_fold: np.ndarray,
                 optics: SecondaryOptics) -> SpectralLightElements | None:
    """The steps outside the fold, None when none of them radiates (step 3)."""
    if in_fold.all():
        return None
    others = part.subset(~in_fold)
    return others if radiates(others.beta, optics.phase_index.max()).any() else None


def _add_steps(full: PointQueue, spectrum_pe: np.ndarray, number: int, part: SpectralLightElements,
               oms: np.ndarray, *, optics: SecondaryOptics, config: JointMuonConfig,
               omega_per_ns: np.ndarray) -> dict:
    """Queue the points of a packet at every node, or add its response at once; return the counts (step 3)."""
    from .point_ge2 import apply_point_spectral
    from .point_ge2_blas import PointSource

    points = None
    frame = packet_frame(part, optics)
    if config.ge2_backend == 'joint':
        points = packet_points(part, optics, frame=frame, config=config)

    # The axial response: the setting 'basis', or a packet above the memory limit.
    if points is None:
        for node_spectrum_pe in axial_band_spectra(part, oms, optics, omega_per_ns=omega_per_ns, config=config):
            spectrum_pe[:, oms] += node_spectrum_pe
        return {} if config.ge2_backend == 'basis' else dict(ge2_fallback=TOO_LARGE)

    # The points in the queue, or alone when ge2_batch_points = 0.
    if config.ge2_batch_points:
        full.add(number, PointSource(frame=frame, points_m=points.points_m, angular=points.angular,
                                     times_ns=points.times_ns, targets=oms))
    else:
        spectrum_pe[:, oms] += apply_point_spectral(
            bundle=optics.bundle, frame=frame, points_m=points.points_m, angular=points.angular,
            times_ns=points.times_ns, receivers_m=optics.positions_m[oms], looks=optics.looks[oms],
            alpha=optics.alpha, out_scale=optics.scale[:, oms], azimuthal_degree=optics.azimuthal_degree,
            radial_window_m=optics.radial_window_m, backend=config.ge2_operator,
            blas_precision=config.ge2_blas_precision)
    return dict(ge2_rows=len(points.times_ns))
