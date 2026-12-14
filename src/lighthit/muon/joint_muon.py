r"""Direct and scattered light of one muon event.

Why
---
The direct ring needs the original steps. The primary's scattered light can
use finite-track atlases, while secondary families have different axes and
clocks. Joint calls share the RTE interpolation and matrix products across
packets while preserving their individual frames, clocks and receiver pairs.
Only OMs selected by the independent preview are evaluated in detail.

Notation
--------
=======================  ====================================================
:math:`d, p`             optical module (OM), secondary packet
:math:`Q_{j,d}`          all-time charge of scattering order :math:`j`, pe
:math:`S_d(\omega)`     absolute-time spectrum of orders :math:`\ge 2`, pe
:math:`t_d`             per-OM time origin ``time_origin_ns``, ns
:math:`\widehat Q_{pd}` centroid prediction of secondary charge, pe
:math:`\epsilon, s`    omission fraction and prediction safety factor
=======================  ====================================================

Method
------
1. **Direct light and selection.** Put the direct ring of the original steps
   into the independent preview. Evaluate batches proposed by the adaptive OM
   selection, using the same clock for the primary and secondaries.
2. **Primary light.** Query the finite-track atlases or their direct fallbacks.
   The event has already supplied direct light.
3. **Secondary order 1.** In packet mode, each ancestry packet has one
   grouped physical-time solve with the spectral bands fused when enabled.
   In axial mode, eligible shower and general packets keep their own solve
   and the other steps share solves in axial pieces.
4. **Secondary orders >=2.** With the joint backend, compile angular point
   sources per packet. A centroid prediction at zero frequency chooses distant
   packet-OM pairs to omit, subject to
   :math:`s\sum_{p\,\mathrm{omitted}} |\widehat Q_{pd}|
   \le \epsilon |\sum_p\widehat Q_{pd}|`. This bounds the sum of the omitted
   centroid estimates (pe). Pairs near the source or crossing a radial boundary
   stay in the calculation. Full-band packets share one queue. Elements represented
   by the prepared band fold share another. Each queue is flushed when its
   point count reaches the batch target, and both are drained after the last
   packet.
5. **OM clock and sum.** For orders :math:`\ge 2`, invert
   :math:`S_d(\omega)e^{-i\omega t_d}` on the relative bin edges. Add primary
   and secondary charge and bins by scattering order. Unselected OMs carry
   directional scattered-charge estimates.

The source binning and finite RTE pack set the resolution of the scattered
light. See docs/muon-route.md and docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit
from numpy.typing import ArrayLike

from ..constants import C_VACUUM_M_PER_NS
from .muon_packets import PacketConfig

if TYPE_CHECKING:
    from ..axial_source import AxisFrame
    from ..band_fold import BandFold
    from ..ge2_kernel_store import Ge2KernelStore
    from ..prompt import PromptConfig
    from ..sources import SpectralLightElements
    from ..transport import HybridTransportResponse, TransportKernel
    from .adaptive_screen import AdaptiveScreenConfig
    from .joint_source import JointSource
    from .muon_packets import SourcePacket
    from .preview import Preview
    from .track_first_atlas import TrackFirstAtlasStore
    from .track_ge2_atlas import DiskTrackGe2Atlas


# Time grid of the axial fallback response.
AXIAL_BASIS_TIME_STEP_NS = .1
# Number of pairs per stationary contraction, retaining per-packet float64 sums.
CENTROID_PAIR_BLOCK = 128
# Positive denominator for zero charge, above the float64 underflow limit.
PREDICTION_DENOMINATOR_FLOOR = 1e-300


@dataclass(frozen=True)
class JointMuonConfig:
    """Settings of the muon route.

    Source grid steps, prompt radius, seed fraction and axial piece scale
    follow the convergence checks in docs/muon-secondaries.md. The batch
    size, point precision and fold tolerance are discussed in docs/route-speed.md.
    The skip fractions give the budget relative to computed charge for order 1
    and predicted charge for orders >=2. PacketConfig supplies the ancestry
    partition scales. The event route passes the UID of the incoming muon.

    Secondary Q1: grouped physical-time solver with the spectral bands fused and weak
    packet-OM pairs omitted under a certified bound (``first_*``). Secondary >=2:
    point RTE sources applied in float32 batches, with predicted weak pairs omitted
    (``ge2_*``). ``ge2_backend='basis'`` and ``ge2_operator='scalar'`` select
    alternative implementations outside the default :class:`lighthit.muon.MuonTransport`
    configuration.

    Order 0: charge and bins of every OM from
    :func:`lighthit.direct_ring.direct_ring`, which needs OMs that are spheres
    of one radius and uniform time bins; other kernels are refused.
    """
    ge2_z_step_m: float = .25
    ge2_tau_step_ns: float = .5
    ge2_transverse_step_m: float = .1
    ge2_backend: str = 'joint'
    ge2_operator: str = 'blas'
    prompt_radius_m: float = 400.
    primary_uid: int = 0
    first_skip_epsilon: float = 1e-3
    first_skip_seed_fraction: float = .5
    first_fuse_bands: bool = True
    ge2_batch_points: int = 2000
    ge2_blas_precision: str = 'float32'
    ge2_skip_epsilon: float = 1e-3
    ge2_skip_safety: float = 3.
    ge2_skip_near_factor: float = 3.
    # first_prompt replaces the grouped solver settings of the secondary Q1.
    first_prompt: PromptConfig | None = None
    # Secondary Q1 per packet ('packets': one grouped call per packet, weak
    # packet-OM pairs omitted under first_skip_epsilon) or 'axial': shower and
    # general packets whose family root reaches first_axial_family_GeV keep their
    # own grouped call, all other secondary steps are one source cut along the
    # muon into pieces of first_axial_m, one grouped call per piece; no packet
    # omission.
    first_source: str = 'packets'
    first_axial_m: float = 100.
    first_axial_family_GeV: float = 1.
    # Secondary >=2 of elements whose beta the prepared band fold represents
    # within ge2_fold_tolerance: compiled in the fold's node bands and applied
    # with the folded kernels (the shower route's fold) instead of every node.
    ge2_fold: bool = False
    ge2_fold_tolerance: float = 1e-2

    packet_config: PacketConfig = field(default_factory=PacketConfig)

    def __post_init__(self) -> None:
        """Reject grids, budgets and combinations that the route does not support."""
        numeric=[self.ge2_z_step_m,
            self.ge2_tau_step_ns,self.ge2_transverse_step_m,self.prompt_radius_m]
        if not np.isfinite(numeric).all() or min(numeric)<=0:
            raise ValueError('joint source grid lengths must be positive and finite')
        if self.ge2_backend not in ('joint','basis'):
            raise ValueError('ge2_backend must be joint or basis')
        if self.ge2_operator not in ('scalar','blas'):
            raise ValueError('ge2_operator must be scalar or blas')
        if not (np.isfinite(self.first_skip_epsilon) and 0<=self.first_skip_epsilon<1):
            raise ValueError('first_skip_epsilon must be finite and in [0, 1)')
        if not (np.isfinite(self.first_skip_seed_fraction) and 0<self.first_skip_seed_fraction<=1):
            raise ValueError('first_skip_seed_fraction must be in (0, 1]')
        if not (np.isfinite(self.ge2_skip_epsilon) and 0<=self.ge2_skip_epsilon<1):
            raise ValueError('ge2_skip_epsilon must be finite and in [0, 1)')
        if self.first_source not in ('packets','axial'):
            raise ValueError("first_source must be 'packets' or 'axial'")
        if not (np.isfinite(self.first_axial_m) and self.first_axial_m>0):
            raise ValueError('first_axial_m must be finite and positive')
        if not self.first_axial_family_GeV>0:
            raise ValueError('first_axial_family_GeV must be positive (inf: no shower packets)')
        if (not isinstance(self.ge2_batch_points,(int,np.integer)) or isinstance(self.ge2_batch_points,bool)
                or self.ge2_batch_points<0):
            raise ValueError('ge2_batch_points must be a nonnegative integer')
        if self.ge2_blas_precision not in ('float64','float32'):
            raise ValueError("ge2_blas_precision must be 'float64' or 'float32'")
        if (self.ge2_batch_points or self.ge2_blas_precision!='float64') and (
                self.ge2_backend!='joint' or self.ge2_operator!='blas'):
            raise ValueError('ge2 batching/precision require ge2_backend=joint and ge2_operator=blas')
        if self.ge2_skip_epsilon and self.ge2_backend!='joint':
            raise ValueError('ge2_skip_epsilon requires ge2_backend=joint')
        if not (np.isfinite(self.ge2_skip_safety) and self.ge2_skip_safety>=1):
            raise ValueError('ge2_skip_safety must be finite and >= 1')
        if not (np.isfinite(self.ge2_skip_near_factor) and self.ge2_skip_near_factor>=1):
            raise ValueError('ge2_skip_near_factor must be finite and >= 1')
        if not (np.isfinite(self.ge2_fold_tolerance) and self.ge2_fold_tolerance>0):
            raise ValueError('ge2_fold_tolerance must be finite and positive')


class SecondaryFold(NamedTuple):
    """Prepared folded bundle and its weights, or a reason it cannot be used."""

    bundle: dict | None
    fold: BandFold | str


def secondary_fold(kernel: TransportKernel, directory: str | Path | None, bundle: dict) -> SecondaryFold:
    """Find a prepared fold matching the secondary point kernels.

    Parameters
    ----------
    kernel : TransportKernel
        Receiver boundary, medium, detector and wavelength nodes.
    directory : str or Path or None
        Prepared band fold, when available.
    bundle : dict
        Full-band kernels defining frequency, angular degree and subdivision.

    Returns
    -------
    SecondaryFold
        Folded kernel bundle and BandFold, or a missing bundle and reason.

    Example
    -------
    >>> secondary_fold(None, None, {}).fold
    'no prepared band fold'
    """
    from ..band_fold import BandFold, load_folded
    if directory is None:
        return SecondaryFold(None, 'no prepared band fold')
    key = (str(directory), id(kernel))
    if key in _FOLDS:
        return _FOLDS[key]
    prepared = load_folded(directory)
    bands = [int(b) for b in prepared['band_fold']['bands']]
    reason = None
    if not kernel.bundle_matches(prepared):
        reason = 'folded for another receiver boundary'
    elif (prepared['omega'].shape != bundle['omega'].shape
            or not np.allclose(prepared['omega'], bundle['omega'], rtol=0, atol=1e-12)
            or int(prepared['degree']) != int(bundle['degree'])
            or int(prepared.get('subdivide', 1)) != 1):
        reason = 'folded for other frequencies, degree or subdivision'
    elif max(bands) >= len(kernel.wavelength.wavelength_nm):
        reason = 'folded for other wavelength nodes'
    else:
        fold = BandFold.of(kernel, rank=len(bands), bands=bands)
        if not np.isclose(fold.metadata()['worst_residual_design'],
                          prepared['band_fold']['worst_residual_design'], rtol=1e-9, atol=0):
            reason = 'folded for another medium or detector'
    result = SecondaryFold(None, reason) if reason else SecondaryFold(prepared, fold)
    _FOLDS.clear()
    _FOLDS[key] = result
    return result


_FOLDS = {}


class SecondaryLight(NamedTuple):
    """Secondary charges (pe), relative time bins (pe) and absolute spectrum (pe)."""

    first_charge_pe: np.ndarray
    first_bins_pe: np.ndarray
    ge2_charge_pe: np.ndarray
    ge2_bins_pe: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray


@dataclass(frozen=True)
class _SecondaryOptics:
    """Optical inputs and the selected OM geometry for all secondary packets."""

    ids: np.ndarray
    origins_ns: np.ndarray
    positions_m: np.ndarray
    looks: np.ndarray
    alpha: np.ndarray
    wavelength_nm: np.ndarray
    phase_index: np.ndarray
    scale: np.ndarray
    bundle: dict


@dataclass
class _PointBatch:
    """A queue of packet sources that share a spectral operator."""

    bundle: dict
    scale: np.ndarray
    bands: str
    progress: Callable | None = None
    items: list = field(default_factory=list)
    packets: list[int] = field(default_factory=list)
    points: int = 0
    applied_points: int = 0
    apply_cpu_s: float = 0.


@dataclass(frozen=True)
class _FoldedBatch:
    batch: _PointBatch | None = None
    fold: BandFold | None = None
    reason: str | None = None


@dataclass(frozen=True)
class _SkipPlan:
    keep: dict[int, np.ndarray] = field(default_factory=dict)
    metadata: dict | None = None


def secondary_joint_transport(
    kernel: TransportKernel, source: SpectralLightElements, ancestry: dict,
    receiver_indices: ArrayLike, *, time_origin_ns: ArrayLike, ge2_store: Ge2KernelStore,
    config: JointMuonConfig | None = None, progress: Callable | None = None,
    ge2_fold_directory: str | Path | None = None,
) -> SecondaryLight:
    r"""Transport every secondary family without a per-family charge threshold.

    Order 1 uses the grouped first-entry solver. With ``first_source='packets'``
    it runs once per packet, with weak packet-OM pairs omitted under the
    certified ``first_skip_epsilon`` bound. In axial mode, shower and general
    packets whose root energy reaches ``first_axial_family_GeV``
    keep their own solve. All other secondary steps are grouped into pieces
    of length ``first_axial_m`` by midpoint along the muon axis, with no
    weak-pair omission. Each group uses its own support sphere for the prompt
    radius cut. Orders :math:`\ge 2` use the original packets in either mode
    and retain the supplied finite angular and frequency grid and radial window.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and readout.
    source : SpectralLightElements
        All event steps, including the primary that defines the axial frame.
    ancestry : dict
        Family roots and per-element family identifiers.
    receiver_indices, time_origin_ns : (D,) arrays
        Selected detector indices and their time zeros, ns. The caller
        selects the OMs independently and labels any uncomputed OMs.
    ge2_store : Ge2KernelStore
        Point response for orders :math:`\ge 2`.
    config : JointMuonConfig, optional
        Defaults to per-packet order 1 and joint harmonic sources.
    progress : callable, optional
        Receives stage names and work counts.
    ge2_fold_directory : str or Path, optional
        Directory of the prepared band fold.

    Returns
    -------
    SecondaryLight
        Order 1 and :math:`\ge 2` charge (D,), bins (D, B), metadata and the
        absolute-time :math:`\ge 2` spectrum (F, D).

    Example
    -------
    A primary-only event has zero secondary charge, even on selected OMs.

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from types import SimpleNamespace
    >>> event, ancestry = example_muon_event()
    >>> primary = event.uid == 1
    >>> ancestry = dict(ancestry, element_family=ancestry['element_family'][primary])
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> kernel.config = replace(kernel.config, omega_per_ns=np.array([0., .1]))
    >>> store = SimpleNamespace(bundle=lambda kernel, indices: {})
    >>> result = secondary_joint_transport(
    ...     kernel=kernel, source=event.subset(primary), ancestry=ancestry,
    ...     receiver_indices=[0], time_origin_ns=[0.], ge2_store=store,
    ...     config=JointMuonConfig(primary_uid=1, ge2_skip_epsilon=0.))
    >>> result.ge2_charge_pe.tolist()
    [0.0]
    """
    from .muon_packets import partition_muon

    config = config or JointMuonConfig()
    optics = _secondary_optics(kernel, receiver_indices, time_origin_ns, ge2_store=ge2_store)
    folded = _folded_batch(kernel, optics, config, directory=ge2_fold_directory, progress=progress)
    packets = partition_muon(source, ancestry, primary_uid=config.primary_uid, config=config.packet_config)
    cpu, wall = process_time(), perf_counter()

    # 3. Order 1 in physical time on the selected OM clocks.
    first = _secondary_order1(kernel, source, packets, optics=optics, config=config, progress=progress)

    # 4. Orders >=2 from the ancestry packets, with a budget on predicted charge.
    skip = _ge2_skip_plan(kernel, source, packets, optics=optics, ge2_store=ge2_store, config=config)
    multiple = _secondary_ge2(kernel, source, packets, optics=optics, folded=folded, skip=skip,
                              first_metadata=first.metadata, config=config, progress=progress)

    # 5. Read the bins on the same OM clocks as order 1.
    bins_pe = _ge2_bins(kernel, multiple.spectrum_pe, optics.origins_ns)
    metadata = _secondary_metadata(first.metadata, multiple, folded, skip=skip,
                                   config=config, cpu=cpu, wall=wall)
    return SecondaryLight(first_charge_pe=first.charge_pe, first_bins_pe=first.bins_pe,
                          ge2_charge_pe=multiple.spectrum_pe[0].real, ge2_bins_pe=bins_pe,
                          metadata=metadata, spectrum_ge2_pe=multiple.spectrum_pe)


def _secondary_optics(kernel, receiver_indices, time_origin_ns, *, ge2_store):
    """Select OM positions, directions and spectral collection weights."""
    ids = np.asarray(receiver_indices, np.int64)
    origins_ns = np.asarray(time_origin_ns, float)
    if ids.ndim != 1 or origins_ns.shape != ids.shape or not np.isfinite(origins_ns).all():
        raise ValueError('one finite local time origin per selected receiver required')
    positions_m = np.ascontiguousarray(kernel.detector.positions_m[ids])
    looks = np.ascontiguousarray(-kernel.detector.orientations[ids])
    area_m2 = np.asarray(kernel.detector.effective_area_m2)[ids]
    alpha = np.ascontiguousarray(kernel.acceptance()['alpha'], float)
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    bundle = ge2_store.bundle(kernel, np.arange(len(kernel.config.omega_per_ns)))
    # W_{bd} = quadrature weight times spectral efficiency times area.
    scale = (wave.weight_nm[:, None]
             * np.asarray(kernel.detector.spectral_weight(wave.wavelength_nm))[:, None] * area_m2[None, :])
    return _SecondaryOptics(ids=ids, origins_ns=origins_ns, positions_m=positions_m, looks=looks,
                            alpha=alpha, wavelength_nm=wave.wavelength_nm,
                            phase_index=sample['phase_index'], scale=scale, bundle=bundle)


def _folded_batch(kernel, optics, config, *, directory, progress):
    """Prepare the separate queue of node-band sources if the fold fits."""
    if not (config.ge2_fold and config.ge2_backend == 'joint' and config.ge2_batch_points):
        return _FoldedBatch()
    bundle, fold = secondary_fold(kernel, directory, optics.bundle)
    if bundle is None:
        return _FoldedBatch(reason=fold)
    if config.ge2_blas_precision == 'float32' and np.asarray(bundle['coefficients']).dtype != np.complex64:
        return _FoldedBatch(reason='folded coefficients are not complex64')
    scale = np.ascontiguousarray(optics.scale[list(fold.bands)])
    return _FoldedBatch(batch=_PointBatch(bundle=bundle, scale=scale, bands='folded', progress=progress),
                        fold=fold)


def _secondary_order1(kernel, source, packets, *, optics, config, progress):
    """Solve order 1 on the ancestry packets or axial groups."""
    from .muon_packets import axial_packets
    from .secondary_first import evaluate_secondary_first

    axial = config.first_source == 'axial'
    if axial:
        packets = axial_packets(source, packets, primary_uid=config.primary_uid,
                                length_m=config.first_axial_m, family_GeV=config.first_axial_family_GeV)
    first = evaluate_secondary_first(
        kernel=kernel, full_source=source, packets=packets, receiver_indices=optics.ids,
        time_origin_ns=optics.origins_ns, radius_m=config.prompt_radius_m, progress=progress,
        skip_epsilon=0. if axial else config.first_skip_epsilon,
        skip_seed_fraction=config.first_skip_seed_fraction, fuse_bands=config.first_fuse_bands,
        config=config.first_prompt)
    first.metadata['first_source'] = config.first_source
    return first


@dataclass
class _MultipleScattering:
    spectrum_pe: np.ndarray
    packets: list[dict]
    batch: _PointBatch


def _secondary_ge2(kernel, source, packets, *, optics, folded, skip, first_metadata, config, progress):
    """Sum the secondary point responses in packet and queue-flush order."""
    from .muon_packets import support_sphere

    spectrum_pe = np.zeros((len(kernel.config.omega_per_ns), len(optics.ids)), complex)
    full = _PointBatch(bundle=optics.bundle, scale=optics.scale, bands='full', progress=progress)
    residual = _fold_residual(folded.fold)
    first_rows = ({row['packet']: row for row in first_metadata['packets']}
                  if config.first_source == 'packets' else {})
    rows = []
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        distance_m = support_sphere(part).distance_m(optics.positions_m)
        row = _packet_metadata(number, packet, part, distance_m=distance_m,
                               first=first_rows.get(number), config=config)
        target = _packet_receivers(kernel, distance_m, skip.keep.get(number), row=row)
        if len(target):
            part = _foldable_points(kernel, part, target, optics=optics, folded=folded,
                                    residual=residual, spectrum_pe=spectrum_pe, row=row, config=config)
            _full_band_points(kernel, part, target, optics=optics, batch=full, spectrum_pe=spectrum_pe,
                              row=row, config=config)
        rows.append(row)
        if progress:
            progress('secondary packet', row)

    # The final full-band sum precedes the final folded sum.
    _flush_points(full, spectrum_pe, optics, kernel=kernel, config=config)
    if folded.batch is not None:
        _flush_points(folded.batch, spectrum_pe, optics, kernel=kernel, config=config)
    return _MultipleScattering(spectrum_pe, rows, full)


def _packet_metadata(number, packet, part, *, distance_m, first, config):
    row = dict(packet=number, kind=packet.kind, family_uid=packet.family_uid, elements=len(part),
               prompt_receivers=len(np.flatnonzero(distance_m <= config.prompt_radius_m)),
               first_compile_cpu_s=0., first_apply_cpu_s=0., ge2_compile_cpu_s=0., ge2_apply_cpu_s=0.,
               first_clock_rows=0, ge2_rows=0)
    if first is not None:
        for key in ('first_compile_cpu_s', 'first_apply_cpu_s'):
            row[key] = first[key]
    return row


def _packet_receivers(kernel, distance_m, keep, *, row):
    """OMs within the outer radial window and kept by the skip plan."""
    target = np.flatnonzero(distance_m <= kernel.config.radial_range_m[1])
    if keep is not None:
        row['ge2_skipped_receivers'] = int(np.count_nonzero(~keep[target]))
        target = target[keep[target]]
    return target


@dataclass(frozen=True)
class _FoldResidual:
    beta: np.ndarray
    residual: np.ndarray


def _fold_residual(fold):
    """Residual of the prepared band fold ordered by velocity for interpolation."""
    if fold is None:
        return None
    order = np.argsort(fold.residual_beta)
    return _FoldResidual(fold.residual_beta[order], fold.residual[order])


def _foldable_points(kernel, part, target, *, optics, folded, residual, spectrum_pe, row, config):
    """Queue the foldable elements and return the elements needing every band."""
    if residual is None or not np.any(part.beta * optics.phase_index.max() > 1):
        return part
    good = np.interp(part.beta, residual.beta, residual.residual) <= config.ge2_fold_tolerance
    if not np.any(good):
        return part
    started = process_time()
    frame = _packet_frame(part, optics)
    sub = part if good.all() else part.subset(good)
    joint = _packet_points(kernel, sub, optics, frame=frame, config=config, bands=list(folded.fold.bands))
    row['ge2_compile_cpu_s'] += process_time() - started
    if joint is None:
        return part
    row['ge2_folded_elements'] = int(good.sum())
    _queue_points(folded.batch, frame, joint, packet=row['packet'], target=target, spectrum_pe=spectrum_pe,
                  optics=optics, kernel=kernel, config=config)
    return None if good.all() else part.subset(~good)


def _packet_frame(part: SpectralLightElements, optics: _SecondaryOptics) -> AxisFrame:
    """Packet axis evaluated from its light at the highest phase index."""
    from ..axial_source import AxisFrame

    return AxisFrame.of(part.field(0, phase_index=float(optics.phase_index.max())))


def _packet_points(kernel, part, optics, *, frame, config, bands=None) -> JointSource | None:
    """Compile the joint source or defer a packet beyond the payload limit."""
    from .joint_source import compile_joint_source

    wavelength_nm, phase_index = optics.wavelength_nm, optics.phase_index
    if bands is not None:
        wavelength_nm, phase_index = np.asarray(wavelength_nm)[bands], np.asarray(phase_index)[bands]
    try:
        return compile_joint_source(
            source=part, wavelength_nm=wavelength_nm, phase_index=phase_index, z_step_m=config.ge2_z_step_m,
            mu_step=np.inf, tau_step_ns=config.ge2_tau_step_ns, transverse_step_m=config.ge2_transverse_step_m,
            degree=int(optics.bundle['degree']), azimuthal_degree=kernel.config.azimuthal_degree, frame=frame)
    except ValueError as error:
        if 'max_payload_bytes' not in str(error):
            raise
        return None


def _queue_points(batch, frame, joint, *, packet, target, spectrum_pe, optics, kernel, config):
    """Keep each packet's frame and receiver pairs in the shared apply call."""
    batch.items.append((frame, joint.points_m, joint.angular, joint.times_ns, target))
    if batch.progress is not None:
        batch.packets.append(packet)
    batch.points += len(joint.times_ns)
    if batch.points >= config.ge2_batch_points:
        _flush_points(batch, spectrum_pe, optics, kernel=kernel, config=config)


def _flush_points(batch, spectrum_pe, optics, *, kernel, config):
    """Add one queue's point responses to the absolute-time spectrum."""
    from .point_ge2_blas import apply_point_spectral_blas_multi

    if batch.items:
        started = process_time()
        spectrum_pe[:] += apply_point_spectral_blas_multi(
            bundle=batch.bundle, items=batch.items, receivers_m=optics.positions_m, looks=optics.looks,
            alpha=optics.alpha, out_scale=batch.scale, azimuthal_degree=kernel.config.azimuthal_degree,
            radial_window_m=kernel.config.radial_range_m, precision=config.ge2_blas_precision)
        batch.apply_cpu_s += process_time() - started
        batch.applied_points += batch.points
        if batch.progress is not None:
            batch.progress('secondary multiple-scattering batch',
                           dict(bands=batch.bands, packets=tuple(batch.packets), points=batch.points))
        batch.items.clear()
        batch.packets.clear()
        batch.points = 0


def _full_band_points(kernel, part, target, *, optics, batch, spectrum_pe, row, config):
    """Add the full-band point response or use the axial basis fallback."""
    if part is None or not np.any(part.beta * optics.phase_index.max() > 1):
        return
    started = process_time()
    frame = _packet_frame(part, optics)
    joint = None
    if config.ge2_backend != 'basis':
        joint = _packet_points(kernel, part, optics, frame=frame, config=config)
        if joint is None:
            row['ge2_fallback'] = 'axial basis after histogram payload guard'
    row['ge2_compile_cpu_s'] += process_time() - started
    if joint is None:
        _axial_band_response(kernel, part, target, optics=optics, frame=frame, spectrum_pe=spectrum_pe,
                             row=row, config=config)
    else:
        row['ge2_rows'] = len(joint.times_ns)
        if config.ge2_batch_points:
            _queue_points(batch, frame, joint, packet=row['packet'], target=target, spectrum_pe=spectrum_pe,
                          optics=optics, kernel=kernel, config=config)
        else:
            _apply_packet_points(kernel, joint, target, optics=optics, frame=frame, spectrum_pe=spectrum_pe,
                                 row=row, config=config)


def _apply_packet_points(kernel, joint, target, *, optics, frame, spectrum_pe, row, config):
    """Apply a single full-band point response to the requested OMs."""
    from .point_ge2 import apply_point_spectral

    started = process_time()
    spectrum_pe[:, target] += apply_point_spectral(
        bundle=optics.bundle, frame=frame, points_m=joint.points_m, angular=joint.angular,
        times_ns=joint.times_ns, receivers_m=optics.positions_m[target], looks=optics.looks[target],
        alpha=optics.alpha, out_scale=optics.scale[:, target],
        azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=kernel.config.radial_range_m,
        backend=config.ge2_operator, blas_precision=config.ge2_blas_precision)
    row['ge2_apply_cpu_s'] += process_time() - started


def _axial_band_response(kernel, part, target, *, optics, frame, spectrum_pe, row, config):
    r"""Sum the axial basis using :math:`(C_0-C_2^{\rm field}/n^2)/\lambda^2` per band."""
    from ..axial_slices import compile_axial_slices
    from ..basis_response import response_two_fields

    geometry = part.field(0, phase_index=float(optics.phase_index.max()))
    bundle = optics.bundle
    for i, (wavelength_nm, n_phase) in enumerate(zip(optics.wavelength_nm, optics.phase_index)):
        valid = part.beta * n_phase > 1
        if not valid.any():
            continue
        subset = part if valid.all() else part.subset(valid)
        first = subset.field(0, phase_index=float(n_phase))
        second = subset.field(2, phase_index=float(n_phase))
        photons = (first.photons - second.photons / n_phase**2) / wavelength_nm**2
        field = replace(first, photons=np.ascontiguousarray(photons))
        started = process_time()
        compiled = compile_axial_slices(
            fields=field, degree=int(bundle['degree']), omega_per_ns=kernel.config.omega_per_ns,
            azimuthal_degree=kernel.config.azimuthal_degree, cell_m=config.ge2_z_step_m,
            time_step_ns=AXIAL_BASIS_TIME_STEP_NS, time_deposit='cubic', frame=frame, geometry_reference=geometry,
            stencil_center='centroid', stencil_threshold_m=0.0, axial_clock_ns_per_m=1/C_VACUUM_M_PER_NS)
        row['ge2_compile_cpu_s'] += process_time() - started
        started = process_time()
        band = dict(bundle, coefficients=bundle['coefficients'][i:i+1],
                    absorption=bundle['absorption'][i:i+1], speed=bundle['speed'][i:i+1])
        spectrum_pe[:, target] += response_two_fields(
            bundle=band, first_source=compiled, second_source=compiled,
            receivers_m=optics.positions_m[target], look_directions=optics.looks[target],
            alpha=optics.alpha, first_scale=np.ones(1), second_scale=np.zeros(1),
            out_scale=optics.scale[i:i+1, target], radial_window_m=kernel.config.radial_range_m)
        row['ge2_apply_cpu_s'] += process_time() - started


def _ge2_bins(kernel, spectrum_pe, origins_ns):
    r"""Invert the spectrum shifted by :math:`e^{-i\omega t_d}` into relative bins."""
    from scipy.interpolate import CubicSpline

    from ..readout import inverse_bins

    edges_ns = np.asarray(kernel.config.relative_time_edges_ns)
    omega = kernel.config.omega_per_ns
    readout = kernel.config.readout_omega_per_ns
    outomega = omega if readout is None else np.asarray(readout)
    relative = spectrum_pe * np.exp(-1j * omega[:, None] * origins_ns[None, :])
    if not np.array_equal(outomega, omega):
        relative = CubicSpline(omega, relative, axis=0)(outomega)
    return inverse_bins(outomega, relative, edges_ns)


def _secondary_metadata(first, multiple, folded, *, skip, config, cpu, wall):
    fold_metadata = dict(unused=folded.reason)
    apply_cpu_s = multiple.batch.apply_cpu_s
    if folded.fold is not None:
        fold_metadata = dict(bands=list(folded.fold.bands), points=int(folded.batch.applied_points),
                             tolerance=config.ge2_fold_tolerance)
        apply_cpu_s += folded.batch.apply_cpu_s
    return dict(cpu_s=process_time() - cpu, wall_s=perf_counter() - wall, packets=multiple.packets,
                orders=[1, '>=2'], scope='all secondary families on supplied receivers',
                waveform_scope='>=2 retains sampled RTE frequency/readout; first order physical time',
                prompt_radius_m=config.prompt_radius_m, first_metadata=first,
                ge2_batched_apply_cpu_s=apply_cpu_s, ge2_batch_points=config.ge2_batch_points,
                ge2_blas_precision=config.ge2_blas_precision, ge2_fold=fold_metadata,
                **({'ge2_skip': skip.metadata} if skip.metadata is not None else {}))


@dataclass(frozen=True)
class _CentroidSource:
    number: int
    item: tuple
    candidate: np.ndarray
    cost: float


def _ge2_skip_plan(kernel, source, packets, *, optics, ge2_store, config) -> _SkipPlan:
    r"""Budget predicted omitted charge per OM at zero frequency.

    The centroid estimate supplies :math:`\widehat Q_{pd}`. Among far pairs
    that stay on one side of each radial boundary, omit in decreasing order
    of point count per predicted charge while
    :math:`s\sum_{p\;\mathrm{omitted}}|\widehat Q_{pd}|
    \le \epsilon|\sum_p\widehat Q_{pd}|`. A packet that exceeds the source
    payload limit stays in the detailed calculation. See docs/muon-secondaries.md.
    """
    if config.ge2_skip_epsilon <= 0:
        return _SkipPlan()
    started = process_time()
    zero = dict(ge2_store.bundle(kernel, np.array([0])))
    window = tuple(map(float, kernel.config.radial_range_m))

    # Collapse each packet and evaluate all centroids in one stationary apply.
    centroids = _centroid_sources(kernel, source, packets, optics=optics, window=window, config=config)
    predicted = _centroid_charge(kernel, centroids, optics, zero=zero, window=window)

    # Spend the predicted omission budget independently on each OM.
    receivers = len(optics.positions_m)
    candidate = np.array([row.candidate for row in centroids], bool).reshape(len(centroids), receivers)
    cost = np.array([row.cost for row in centroids], float)
    total = predicted.sum(0) if centroids else np.zeros(receivers)
    skip, omitted = _greedy_skip(predicted=predicted, candidate=candidate, cost=cost,
                                 budget=config.ge2_skip_epsilon * abs(total),
                                 safety=float(config.ge2_skip_safety))
    keep = {row.number: ~skip[i] for i, row in enumerate(centroids)}
    metadata = dict(epsilon=config.ge2_skip_epsilon, safety=config.ge2_skip_safety,
                    near_factor=config.ge2_skip_near_factor, predict_cpu_s=process_time() - started,
                    predicted_packets=len(centroids), skipped_pairs=int(skip.sum()),
                    predicted_omitted_charge_pe=omitted.tolist(), predicted_total_charge_pe=total.tolist(),
                    statement=('prediction-based omission, not a certificate: one centroid point per packet '
                               'with summed angular coefficients at omega=0'))
    return _SkipPlan(keep, metadata)


def _centroid_sources(kernel, source, packets, *, optics, window, config):
    """Collapse emitting secondary packets within reach of the OM array."""
    from .muon_packets import support_sphere

    centroids = []
    phase_max = float(optics.phase_index.max())
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        if not np.any(part.beta * phase_max > 1):
            continue
        target = np.flatnonzero(support_sphere(part).distance_m(optics.positions_m) <= window[1])
        if not len(target):
            continue
        frame = _packet_frame(part, optics)
        joint = _packet_points(kernel, part, optics, frame=frame, config=config)
        if joint is None:
            continue
        centroid = _packet_centroid(number, joint, target, frame=frame, positions_m=optics.positions_m,
                                    window=window, near_factor=config.ge2_skip_near_factor)
        if centroid is not None:
            centroids.append(centroid)
    return centroids


def _packet_centroid(number, joint, target, *, frame, positions_m, window, near_factor):
    r"""Weight each point by :math:`\sum_b|A_{b,0}|` and sum its angular coefficients."""
    weight = np.abs(joint.angular[:, :, 0]).sum(0)
    if not len(weight) or not weight.sum() > 0:
        return None
    point_m = (weight[:, None] * joint.points_m).sum(0) / weight.sum()
    candidate = _omission_candidates(positions_m, target, joint.points_m, centroid_m=point_m,
                                     window=window, near_factor=near_factor)
    item = (frame, point_m[None, :], joint.angular.sum(axis=1, keepdims=True), np.zeros(1), target)
    return _CentroidSource(number=number, item=item, candidate=candidate, cost=float(len(joint.times_ns)))


def _omission_candidates(positions_m, target, points_m, *, centroid_m, window, near_factor):
    r"""Require :math:`r\ge f\,\delta r` and a packet wholly inside or beyond the radial window."""
    low_m, high_m = window
    offset_m = float(np.linalg.norm(points_m - centroid_m, axis=1).max())
    distance_m = np.linalg.norm(positions_m[target] - centroid_m, axis=1)
    inside = (distance_m - offset_m >= low_m) & (distance_m + offset_m <= high_m)
    outside = distance_m - offset_m > high_m
    eligible = (inside | outside) & (distance_m >= near_factor * offset_m)
    mask = np.zeros(len(positions_m), bool)
    mask[target[eligible]] = True
    return mask


def _centroid_charge(kernel, centroids, optics, *, zero, window):
    """Apply the stationary operator once and keep each packet's predicted charge."""
    from .point_ge2_blas import apply_point_spectral_blas_multi

    if not centroids:
        return np.zeros((0, len(optics.positions_m)))
    return apply_point_spectral_blas_multi(
        bundle=zero, items=[row.item for row in centroids], receivers_m=optics.positions_m,
        looks=optics.looks, alpha=optics.alpha, out_scale=optics.scale,
        azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=window,
        block_size=CENTROID_PAIR_BLOCK, precision='float64', per_item=True)[:, 0, :].real


@dataclass(frozen=True)
class _DirectLight:
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict
    seconds: float


@dataclass(frozen=True)
class _FineBatch:
    kernel: TransportKernel
    elements: SpectralLightElements
    ancestry: dict
    origins_ns: np.ndarray
    ballistic: _DirectLight
    primary_first_store: TrackFirstAtlasStore
    primary_ge2_store: DiskTrackGe2Atlas
    ge2_store: Ge2KernelStore
    primary_options: dict
    config: JointMuonConfig
    ge2_fold_directory: str | Path | None
    progress: Callable | None


@dataclass(frozen=True)
class _EventLight:
    bins_pe: np.ndarray
    spectrum_pe: np.ndarray
    batches: list[dict]


def transport_joint_muon(
    kernel: TransportKernel, source: object, ancestry: dict, *, preview: Preview,
    primary_first_store: TrackFirstAtlasStore, primary_ge2_store: DiskTrackGe2Atlas,
    ge2_store: Ge2KernelStore, config: JointMuonConfig | None = None, primary_options: dict | None = None,
    screen_config: AdaptiveScreenConfig | None = None, progress: Callable | None = None,
    time_origin_ns: ArrayLike | None = None, selection_extra_charge: ArrayLike | None = None,
    ge2_fold_directory: str | Path | None = None, direct: tuple[ArrayLike, ArrayLike] | None = None,
    direct_metadata: dict | None = None,
) -> HybridTransportResponse:
    """Sum all orders and source families on independently selected OMs.

    The empirical preview uses sentinels and reopens OMs where needed.
    Unselected scattered charges remain labelled estimates. Order 0 is the
    direct ring on the original charged steps. Histograms serve scattered light.

    Secondary order 1 runs per packet, or in axial mode per eligible shower
    or general packet and per axial piece of all remaining secondary steps
    (:func:`secondary_joint_transport`). The metadata names this choice.

    Parameters
    ----------
    kernel, source : TransportKernel, object
        Detector, medium and readout, and the event source accepted by the kernel.
    ancestry : dict
        Family roots and the family identifier of each element.
    preview : Preview
        Independent scattered-charge estimates and OM selection candidates.
    primary_first_store, primary_ge2_store, ge2_store : atlas and pack stores
        Primary finite-track responses and the secondary point response.
    config, primary_options, screen_config, progress, ge2_fold_directory : optional
        Route configuration, primary transport keywords, OM selection settings,
        progress callback and prepared secondary band-fold directory.
    time_origin_ns, selection_extra_charge : (D,) arrays, optional
        Common event clock in ns, replacing the earliest local arrival, and
        charge in pe from other event sources for every threshold decision.
    direct, direct_metadata : optional
        Precomputed charge (D,) and bins (D, B) on the supplied clock.
        A streamed sink or stored steps before family cell compilation can
        supply these arrays. The origin is recorded in the ballistic metadata.
        When omitted, metadata for a supplied direct response defaults to
        the streamed label.

    Returns
    -------
    HybridTransportResponse
        Charges and bins by order on the OM clocks. The active mask refers
        to the event sum, and bins exist for every evaluated OM.

    Example
    -------
    The primary atlas must use the same frequency grid as the point response.

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from types import SimpleNamespace
    >>> event, ancestry = example_muon_event()
    >>> transport_joint_muon(example_kernel([[3., 0., 0.]]), event, ancestry,
    ...     preview=None, primary_first_store=None, ge2_store=None,
    ...     primary_ge2_store=SimpleNamespace(omega_per_ns=np.array([])))
    Traceback (most recent call last):
    ...
    ValueError: primary atlas and joint RTE frequency grids differ
    """
    config = config or JointMuonConfig()
    elements = kernel.source_elements(source)
    _check_event_tables(kernel, primary_ge2_store, preview, screen_config=screen_config)
    origins_ns = _event_clock(kernel, elements, time_origin_ns)
    extra = _extra_charge(kernel, selection_extra_charge)
    began, cpu = perf_counter(), process_time()

    # 1. Direct light on the event clock.
    ballistic = _direct_light(kernel, elements, origins_ns, direct=direct, metadata=direct_metadata,
                              supplied_clock=time_origin_ns is not None)

    # 2–4. Evaluate scattered light of the primary and secondaries on selected OMs.
    batch = _FineBatch(kernel=kernel, elements=elements, ancestry=ancestry, origins_ns=origins_ns,
                       ballistic=ballistic, primary_first_store=primary_first_store,
                       primary_ge2_store=primary_ge2_store, ge2_store=ge2_store, config=config,
                       primary_options={} if primary_options is None else dict(primary_options),
                       ge2_fold_directory=ge2_fold_directory, progress=progress)
    light = _empty_event_light(kernel, ballistic)
    selected = _select_event_oms(batch, light, preview, screen_config=screen_config,
                                 extra=None if selection_extra_charge is None else extra)

    # 5. Sum the orders and record detailed or estimated charge for each OM.
    return _event_response(batch, light, selected, preview=preview, extra=extra, began=began, cpu=cpu)


def _check_event_tables(kernel, primary_ge2_store, preview, *, screen_config):
    if not np.array_equal(np.asarray(primary_ge2_store.omega_per_ns), kernel.config.omega_per_ns):
        raise ValueError('primary atlas and joint RTE frequency grids differ')
    if (kernel.config.threshold_pe > 0 and not getattr(screen_config, 'audit_all_rejected', False)
            and getattr(preview, 'angular_scattered_pe', None) is None):
        raise ValueError('muon preview atlas lacks arrival-direction moments; '
                         'rebuild it with tools/tables/build_positive_fluence.py')


def _event_clock(kernel, elements, time_origin_ns):
    """Local earliest arrival or a supplied time zero for every OM, ns."""
    from ..basis_response import earliest_element_arrival

    sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
    if time_origin_ns is None:
        return earliest_element_arrival(
            receivers=np.ascontiguousarray(kernel.detector.positions_m), starts=elements.start_m,
            directions=elements.direction, lengths=elements.length_m, start_ns=elements.start_ns,
            group_index=float(sample['group_index'].min()))
    origins_ns = np.asarray(time_origin_ns, float)
    if origins_ns.shape != (len(kernel.detector.positions_m),) or not np.isfinite(origins_ns).all():
        raise ValueError('time_origin_ns must hold one finite origin per OM')
    return origins_ns


def _extra_charge(kernel, selection_extra_charge):
    """Threshold contribution of the other sources, in pe per OM."""
    receivers = len(kernel.detector.positions_m)
    extra = np.zeros(receivers) if selection_extra_charge is None else np.asarray(selection_extra_charge, float)
    if extra.shape != (receivers,) or not np.isfinite(extra).all():
        raise ValueError('selection_extra_charge must hold one finite value per OM')
    return extra


def _direct_light(kernel, elements, origins_ns, *, direct, metadata, supplied_clock):
    """Read or calculate direct charge and its bins before screening."""
    from ..direct_ring import direct_ring, require_ring

    started = perf_counter()
    require_ring(kernel)
    edges_ns = kernel.config.relative_time_edges_ns
    if direct is None:
        charge_pe, bins_pe, ring = direct_ring(
            kernel=kernel, source=elements, time_origin_ns=origins_ns, relative_edges_ns=edges_ns)
    else:
        if not supplied_clock:
            raise ValueError('a supplied order 0 needs its clock (time_origin_ns)')
        charge_pe, bins_pe = np.asarray(direct[0], float), np.asarray(direct[1], float)
        receivers = len(kernel.detector.positions_m)
        if charge_pe.shape != (receivers,) or bins_pe.shape != (receivers, len(edges_ns) - 1):
            raise ValueError('the supplied order 0 needs one charge and one bin row per OM')
        ring = (dict(method='direct ring filled while the steps were made (streamed)')
                if metadata is None else dict(metadata))
    return _DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, metadata=dict(ring),
                        seconds=perf_counter() - started)


def _empty_event_light(kernel, ballistic):
    receivers = len(kernel.detector.positions_m)
    bins_pe = np.zeros((receivers, len(kernel.config.relative_time_edges_ns) - 1, 3))
    bins_pe[:, :, 0] = ballistic.bins_pe
    spectrum_pe = np.zeros((len(kernel.config.omega_per_ns), receivers), complex)
    return _EventLight(bins_pe, spectrum_pe, [])


def _select_event_oms(batch, light, preview, *, screen_config, extra):
    """Include exact direct charge in every preview threshold decision."""
    from .adaptive_screen import adaptive_candidates

    coarse = copy(preview)
    coarse.charge_components_pe = np.asarray(preview.charge_components_pe).copy()
    coarse.charge_components_pe[:, 0] = batch.ballistic.charge_pe
    coarse.charge_pe = coarse.charge_components_pe.sum(1)
    return adaptive_candidates(preview=coarse, detector=batch.kernel.detector,
                               threshold=batch.kernel.config.threshold_pe,
                               evaluate=partial(_fine_batch, batch=batch, light=light),
                               config=screen_config, extra_charge=extra)


def _fine_batch(receiver_indices, *, batch, light):
    """Add the primary and secondary scattered light on a batch of OM clocks."""
    from .universal_primary import subset_kernel, transport_universal_primary

    progress = batch.progress
    receivers = len(receiver_indices)
    if progress:
        progress('fine batch started', dict(receivers=receivers))

    # 2. Finite-track primary response.
    local = subset_kernel(batch.kernel, receiver_indices)
    local.config = replace(batch.kernel.config, threshold_pe=0.)
    origins_ns = batch.origins_ns[receiver_indices]
    primary = transport_universal_primary(
        kernel=local, source=batch.elements, first_store=batch.primary_first_store,
        ge2_store=batch.primary_ge2_store,
        primary_uid=batch.config.primary_uid, time_origin_ns=origins_ns,
        skip_ballistic=True, **batch.primary_options)
    if progress:
        progress('primary complete', dict(receivers=receivers, cpu_seconds=primary.metadata['cpu_seconds'],
                                          elapsed_seconds=primary.metadata['elapsed_seconds']))

    # 3–4. Joint packet responses on those same OMs.
    secondary = secondary_joint_transport(
        kernel=batch.kernel, source=batch.elements, ancestry=batch.ancestry, receiver_indices=receiver_indices,
        time_origin_ns=origins_ns,
        ge2_store=batch.ge2_store, config=batch.config, progress=progress,
        ge2_fold_directory=batch.ge2_fold_directory)

    # 5. Sum the contributions of each source in charge, bins and spectrum.
    charge_pe = np.column_stack((
        batch.ballistic.charge_pe[receiver_indices],
        primary.charge_orders_pe[:, 1] + secondary.first_charge_pe,
        primary.charge_orders_pe[:, 2] + secondary.ge2_charge_pe))
    light.bins_pe[receiver_indices, :, 1] = primary.bins_orders_pe[:, :, 1] + secondary.first_bins_pe
    light.bins_pe[receiver_indices, :, 2] = primary.bins_orders_pe[:, :, 2] + secondary.ge2_bins_pe
    light.spectrum_pe[:, receiver_indices] = primary.spectrum_ge2_pe + secondary.spectrum_ge2_pe
    light.batches.append(dict(receivers=receivers, primary=primary.metadata, secondary=secondary.metadata))
    return charge_pe


def _event_response(batch, light, selected, *, preview, extra, began, cpu):
    """Use directional estimates for OMs outside the detailed calculation."""
    from ..transport import HybridTransportResponse

    kernel = batch.kernel
    charge, evaluated, audit = selected
    charge = np.asarray(charge, float).copy()
    if np.any(~evaluated):
        charge[~evaluated, 1:] = _directional_estimate(preview, len(charge))[~evaluated]
    active = evaluated & (charge.sum(1) + extra >= kernel.config.threshold_pe)
    light.spectrum_pe[0, ~evaluated] = charge[~evaluated, 2]
    metadata = _event_metadata(batch, light, evaluated, active=active, audit=audit, began=began, cpu=cpu)
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=kernel.config.omega_per_ns,
        relative_time_edges_ns=kernel.config.relative_time_edges_ns,
        spectrum_ge2_pe=light.spectrum_pe, components_pe=light.bins_pe, charge_components_pe=charge,
        time_origin_ns=batch.origins_ns, active=active, method='joint-muon', metadata=metadata)


def _directional_estimate(preview, receivers):
    angular = getattr(preview, 'angular_scattered_pe', None)
    if angular is None:
        raise ValueError('muon preview atlas lacks arrival-direction moments; '
                         'rebuild it with tools/tables/build_positive_fluence.py')
    angular = np.asarray(angular, float)
    if angular.shape != (receivers, 2) or not np.isfinite(angular).all() or np.any(angular < 0):
        raise ValueError('invalid angular scattered-charge preview')
    return angular


def _event_metadata(batch, light, evaluated, *, active, audit, began, cpu):
    config = batch.config
    # The response configuration records the route settings in the existing schema.
    settings = asdict(config)
    settings.pop('packet_config')
    return dict(elapsed_seconds=perf_counter()-began,cpu_seconds=process_time()-cpu,
        ballistic_seconds=batch.ballistic.seconds, config=settings, batches=light.batches, smart_screen=audit,
        ballistic=batch.ballistic.metadata,
        receiver_reference_by_order={'0': 'first-entry', '1': 'first-entry', '>=2': 'first-entry'},
        fine_charge_mask=evaluated.tolist(),active_modules=int(active.sum()),
        inactive_order1_charge_may_be_coarse=bool((~evaluated).any()),
        inactive_ge2_charge_may_be_coarse=bool((~evaluated).any()),
        inactive_scattered_estimate='first-entry cone fluence with arrival-direction moments',
        prompt_order1_level=np.where(evaluated,2,1).tolist(),
        computed_orders=[0,1,'>=2'],ge2_backend=config.ge2_backend,
        source_representation=((
            'grouped secondary Q1 per packet' if config.first_source=='packets' else
            'grouped secondary Q1 per shower or hadronic packet from first_axial_family_GeV '
            'and per first_axial_m piece of the other secondary steps along the muon')
            +'; joint harmonic bins for >=2 per packet'
            if config.ge2_backend=='joint' else
            'explicit local source representations, recorded separately by collision order'),
        primary_uid=config.primary_uid,
        limitations=['empirical OM selection, not an inactivity certificate',
                     'finite source bins need response convergence',
                     '>=2 shares existing finite RTE frequency/radial/angular approximations'])


@njit(cache=True)
def _greedy_skip(predicted, candidate, cost, budget, safety):
    """Omit candidates by decreasing cost per unit predicted charge."""
    packets, receivers = predicted.shape
    skip = np.zeros((packets, receivers), np.bool_)
    omitted = np.zeros(receivers)
    for j in range(receivers):
        if not budget[j] > 0:
            continue
        pool = np.flatnonzero(candidate[:, j])
        if not len(pool):
            continue
        ratio = np.empty(len(pool))
        for k in range(len(pool)):
            ratio[k] = cost[pool[k]] / max(safety * abs(predicted[pool[k], j]), PREDICTION_DENOMINATOR_FLOOR)
        order = np.argsort(-ratio, kind='mergesort')
        used = 0.
        for k in order:
            i = pool[k]
            charge = safety * abs(predicted[i, j])
            if used + charge <= budget[j]:
                used += charge
                skip[i, j] = True
        omitted[j] = used / safety
    return skip, omitted
