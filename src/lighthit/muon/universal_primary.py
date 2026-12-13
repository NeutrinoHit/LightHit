r"""The light of a primary muon at the optical modules (OMs).

Why
---
A primary can illuminate many OMs over a long path. The atlases store
integrals of straight pieces for the medium and the receiver. A new event
needs only its own geometry and light. No earlier event enters either
selection or evaluation. Charge over the complete source selects the OMs
that need time profiles.

Notation
--------
=====================  ===============================================  ======
symbol                 name                                             unit
=====================  ===============================================  ======
:math:`\hat a,L`       direction and length of a fitted piece           1, m
:math:`z,\rho`         axial projection and impact of the OM            m
:math:`s,u=z-s`        distance from start, distance before closest     m
:math:`\alpha,d`       clock (end-start)/L, density coefficient0/L      ns/m, nm/m
:math:`t_c`            time at closest approach relative to OM origin   ns
:math:`q_j,B_j`        order-1 charge and bound for interval j          pe
=====================  ===============================================  ======

Method
------
1. **Source and direct ring**. Fit a connected polyline to the primary
   steps. For order 0, :func:`lighthit.direct_ring.direct_ring` integrates
   the original steps over the solid angle of the glass sphere unless
   the joint muon already computed the ring and selected the OMs. The
   ring supplies the all-time order-0 charge for that selection and
   deposits its arrival times on the same receiver clock as scattering.
2. **Geometry and support**. In each piece frame clip order 1 to the
   tabulated u/rho and radii. Require an open cone and
   :math:`\max_n|\arccos(1/(\beta n))-\arccos(1/n)|\le` cone_rad.
   Order >=2 intersects the finite radial shell, leaving inner points
   for lighthit.near_field. The base row requires
   :math:`|1-\beta|\le` beta_gap and a validated radius bracket.
3. **Atlas charge**. Take differences of the primitives at the endpoints.
   A slower physical cone can use the order-1 yield and shape correction,
   or two order >=2 modes in delta = 1/beta - 1. A negative or nonfinite
   order-1 correction goes to direct integration. Finite signed RTE terms
   remain signed, including those of the beta expansion. The modes give
   :math:`q_0+\delta q_1+\delta^2 q_2`, where the subscripts here denote
   powers of delta within order >=2.
4. **Direct charge**. Integrate the remaining spectral cones, batching
   slow order >=2 tails. For order 1 omit only a bounded tail (below).
   With the time anchors and threshold zero the time integral supplies
   the direct order-1 charge too.
5. **Selected times**. Shift each primitive to match the piece clock at
   its midpoint. The largest endpoint residual is
   :math:`|\alpha-\alpha_{\rm row}|(u_h-u_l)/2`. Failed clock or domain
   tests require the actual segment integral. Order 1 can interpolate
   between two beta anchors in :math:`1/\beta^2-1`. Order >=2 uses the actual cone and clock
   for the direct spectrum, by Gauss or Filon quadrature.
6. **Sum and readout**. Replace provisional charges where the time
   integral refines them, recompute the active mask and put the sampled
   spectrum on the global clock for composition with secondaries.

Omitted order 1
---------------
At node b let the finite-ray and infinite-line bounds of track_first_bounds
majorise the same nonnegative segment response. Multiplication by positive
spectral weights and summation preserve either inequality. Their smaller
total is still an upper bound B_j. Sorting by B_j and dropping the longest
prefix D within budget therefore gives

.. math::
    0\le\sum_{j\in D}q_j\le\sum_{j\in D}B_j\le Q_{\rm budget}.

The same inequality bounds any time window of that positive response.
It is rigorous for the positive spectral quadrature under the glass
acceptance assumption of track_first_bounds, in exact arithmetic. It
does not certify continuous wavelength integration, roundoff, atlas
interpolation, the finite RTE kernel or light beyond the outer radius.
See docs/muon-primary-transport.md.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, process_time
from typing import Callable, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .._portable import RTOL
from ..basis_response import earliest_element_arrival
from ..constants import C_VACUUM_M_PER_NS
from ..direct_ring import direct_ring, require_ring
from ..prompt import PromptConfig
from ..readout import inverse_bins
from ..sources import SpectralLightElements
from ..transport import TransportKernel
from . import first_time_beta, ge2_beta_response
from .filon_ge2 import RULE, TrackIntegral, backward_ge2_filon_many, gauss_points
from .first_charge_beta_atlas import FirstChargeBetaAtlas
from .first_charge_only import first_scattering_charge_only
from .first_time_beta import PHYSICAL_RTOL, RESIDUAL_CLOCK_NS, FirstTimeBetaAtlas
from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
from .muon_integral import order1_integrals
from .optics_contract import primary_spectral_quadrature
from .primary_polyline import fit_primary_polyline
from .response_cubature import ResponseCubature
from .track_first_atlas import TrackFirstAtlasStore
from .track_first_bounds import combined_first_scattering_segment_bounds
from .track_ge2_atlas import DiskTrackGe2Atlas, track_ge2_optics_match


@dataclass(frozen=True)
class PrimaryLimits:
    """Limits of the queries, measured in docs/muon-primary-transport.md.

    cone_rad bounds the change of the order-1 cone, beta_gap the speed
    change for the order >=2 atlas. tail_pe bounds the missing charge per
    OM. margin multiplies the nonnegative score for time selection.
    fold_residual bounds the largest relative cone interpolation residual
    over degrees. Frequency agreement uses the pack precision in
    docs/computation.md, the band fold contract.
    """
    cone_rad: float = 1e-6
    beta_gap: float = 1e-5
    tail_pe: float = 1e-6
    margin: float = 1.05
    fold_residual: float = 1e-3
    frequency_atol_per_ns: float = 1e-12


LIMITS = PrimaryLimits()


@dataclass
class UniversalPrimaryResult:
    """Primary light on N OMs in B time bins, in order 0, 1, >=2.

    Charge (N, 3) and bins (N, B, 3) are in pe. Origins (N,) and relative
    edges (B+1,) are in ns. Active is the final threshold mask. Metadata
    includes the separate time selection mask and per-OM omitted bounds.
    The optional spectrum (frequencies, N) is on the global clock, in pe.
    """
    charge_orders_pe: np.ndarray
    bins_orders_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray | None = None


@dataclass(frozen=True)
class _Atlases:
    """The two beta-one tables, optional charge modes and order-1 time anchors."""
    first: TrackFirstAtlasStore
    ge2: DiskTrackGe2Atlas
    first_mode: FirstChargeBetaAtlas | None
    ge2_modes: Ge2ChargeBetaAtlas | None
    time: FirstTimeBetaAtlas | None


@dataclass
class _Light:
    """Per-OM sums on the relative clock and records of the contributing pieces."""
    origins_ns: np.ndarray
    edges_ns: np.ndarray
    charge: np.ndarray
    bins: np.ndarray
    spectra: np.ndarray
    progress: Callable | None
    begin: float
    cpu: float
    timings: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    profile_start: float = field(default=0., init=False)

    def report(self, message: str, **values: int | float) -> None:
        """Pass completed work to the route when requested."""
        if self.progress:
            self.progress(message, values)


def transport_universal_primary(
    kernel: TransportKernel, source: SpectralLightElements, first_store: TrackFirstAtlasStore,
    ge2_store: DiskTrackGe2Atlas, *, primary_uid: int = 0, tail_budget_pe: float = LIMITS.tail_pe,
    fallback_pack: str | Path | None = None, fallback_fold: str | Path | None = None,
    selection_margin: float = LIMITS.margin, time_origin_ns: np.ndarray | None = None,
    progress: Callable | None = None, batch_beta_charge: bool = True,
    beta_cell_m: float = ge2_beta_response.TAIL_CELL_M, first_cubature: ResponseCubature | None = None,
    ge2_beta_atlas: Ge2ChargeBetaAtlas | None = None, first_beta_atlas: FirstChargeBetaAtlas | None = None,
    direct_ge2_quadrature: str = "fixed12", first_time_beta_atlas: FirstTimeBetaAtlas | None = None,
    skip_ballistic: bool = False,
) -> UniversalPrimaryResult:
    """Compute primary charges, then time bins on selected OMs only.

    Parameters
    ----------
    kernel, source : TransportKernel, SpectralLightElements
        Receiver set and source steps, possibly including other particles.
    first_store, ge2_store : TrackFirstAtlasStore, DiskTrackGe2Atlas
        Order 1 and >=2 primitives with matching optical contracts.
    primary_uid : int
        Particle identifier, zero for the stored primary.
    tail_budget_pe, selection_margin : float
        Per-OM omission budget (pe) and time selection factor (>=1).
    fallback_pack, fallback_fold : path, optional
        Direct RTE pack and its optional prepared wavelength fold.
    time_origin_ns : (N,) array, optional
        Per-OM time zeros in ns. Otherwise use the earliest element arrival.
    progress : callable, optional
        Receives a stage name and counts.
    batch_beta_charge, beta_cell_m : bool, float
        Group slow pieces for stationary charge only, in cells of this
        length in m (ge2_beta_response.TAIL_CELL_M).
    first_cubature : ResponseCubature, optional
        Reduced spectral rule. Waveforms need separate validation.
    ge2_beta_atlas, first_beta_atlas, first_time_beta_atlas : optional
        Two charge corrections and the order-1 time anchors.
    direct_ge2_quadrature : str
        "fixed12" for individual integrals or "filon" for the route batch.
    skip_ballistic : bool
        The joint route supplies order 0 externally at zero threshold.

    Returns
    -------
    UniversalPrimaryResult
        The three orders, charges, bins, absolute spectrum and work counts.

    Notes
    -----
    Stored beta = 1 and the reference clock apply only inside the cone and
    clock guards of docs/muon-primary-transport.md. Unsupported and failed
    reconstructions use direct transport. Selection uses this event alone.

    Example
    -------
    Order 0 cannot be omitted when it affects OM selection.

    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> kernel = example_kernel([[10., 0., 0.]])
    >>> from dataclasses import replace
    >>> kernel.config = replace(kernel.config, threshold_pe=1.)
    >>> transport_universal_primary(kernel, example_step(), first_store=None, ge2_store=None,
    ...                             skip_ballistic=True)
    Traceback (most recent call last):
    ...
    ValueError: skip_ballistic requires an externally selected receiver set and threshold_pe=0
    """
    # 1. The original steps give the ring, their fitted chords the scattered light.
    requested = _Atlases(first=first_store, ge2=ge2_store, first_mode=first_beta_atlas,
                         ge2_modes=ge2_beta_atlas, time=first_time_beta_atlas)
    _validate(kernel, requested, budget_pe=tail_budget_pe, margin=selection_margin, skip_ring=skip_ballistic)
    primary = _primary_light(kernel, source, requested, uid=primary_uid, origins_ns=time_origin_ns,
                             progress=progress, skip=skip_ballistic)
    light, pieces = primary.light, primary.track.pieces

    # 2. For each OM project the pieces, then separate atlas intervals and tails.
    track = primary.track
    atlas = _needed_modes(requested, track)
    first = _DirectFirst(kernel, first_store, first_cubature)
    multiple = DirectGe2(kernel, fallback_pack, quadrature=direct_ge2_quadrature, folded=fallback_fold)
    paths = _paths_at_receivers(track, atlas, light, kernel=first.full, budget_pe=tail_budget_pe)

    # 3. Accumulate the primitive differences and the available beta corrections.
    slow = _slow_tail(track, atlas.ge2_modes, batch_beta_charge)
    single = _first_atlas_charge(paths, atlas, light, detector=kernel.detector)
    corrected = _multiple_atlas_charge(paths, atlas, light, track=track, slow=slow)

    # 4. Complete the all-time charge on the unsupported intervals.
    _direct_charge(light, paths, single=single, first=first, multiple=multiple, slow=slow,
                   corrected=corrected, track=track, cell_m=beta_cell_m, atlas=atlas)

    # 5. The charge selects receivers for time profiles and clock refinements.
    compute = _time_selection(light, kernel.config.threshold_pe, selection_margin)
    _first_profiles(paths, atlas, light, first=first, single=single, compute=compute, pieces=pieces)
    _multiple_profiles(paths, atlas, light, direct=multiple, compute=compute)

    # 6. Read out the sum on the OM clock and restore the global spectrum.
    _readout(light, compute, kernel=kernel, omega=ge2_store.omega_per_ns)
    return _result(light, paths, requested=requested, atlas=atlas, direct=multiple, compute=compute,
                   steps=primary.steps, pieces=len(pieces), margin=selection_margin,
                   budget_pe=tail_budget_pe, cubature=first_cubature)


def subset_kernel(kernel: TransportKernel, ids: Sequence[int] | np.ndarray) -> TransportKernel:
    """Restrict a shallow kernel copy to the specified OMs (step 1).

    Parameters
    ----------
    kernel : TransportKernel
        Shared medium and solver settings.
    ids : (M,) integers
        Receiver indices in output order.

    Returns
    -------
    TransportKernel
        The same optical model on M receivers.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[1., 0., 0.], [2., 0., 0.]])
    >>> subset_kernel(kernel, [1]).detector.positions_m.tolist()
    [[2.0, 0.0, 0.0]]
    """
    local = copy(kernel)
    local.detector = kernel.detector.subset(np.asarray(ids, int))
    return local


def _validate(kernel, atlas, *, budget_pe, margin, skip_ring):
    """Check selection and every requested optical contract before querying rows."""
    if not np.isfinite(budget_pe) or budget_pe < 0 or margin < 1:
        raise ValueError("invalid omission budget or selection margin")
    if skip_ring and kernel.config.threshold_pe != 0:
        raise ValueError("skip_ballistic requires an externally selected receiver set and threshold_pe=0")
    for table in (atlas.first, atlas.time, atlas.first_mode, atlas.ge2_modes):
        if table is not None:
            table.validate_kernel(kernel)
    if not track_ge2_optics_match(kernel, atlas.ge2.metadata):
        raise ValueError(">=2 optical contract differs")


def _primary(source, uid):
    """Only steps of the requested particle enter either fit or time origin."""
    mask = source.uid == uid
    if not mask.any():
        raise ValueError("primary UID absent")
    return source if mask.all() else source.subset(mask)


@dataclass(frozen=True)
class _Primary:
    """The original step count, fitted track and the ring on the receiver clocks."""
    steps: int
    track: _Track
    light: _Light


def _primary_light(kernel, source, atlas, *, uid, origins_ns, progress, skip):
    """Step 1. Fit the track, set the time zeros and integrate the independent direct ring."""
    begin, cpu = perf_counter(), process_time()
    original = _primary(source, uid)
    pieces = fit_primary_polyline(original, phase_indices=kernel.medium.phase_index).elements
    light = _initial_light(kernel, original, atlas, origins_ns=origins_ns, progress=progress, begin=begin, cpu=cpu)
    _ring(kernel, original, light, skip=skip)
    return _Primary(len(original), _track_properties(pieces, kernel.medium.phase_index), light)


def _initial_light(kernel, original, atlas, *, origins_ns, progress, begin, cpu):
    """Choose the earliest arrival unless the composite event supplies a common origin."""
    positions = kernel.detector.positions_m
    count = len(positions)
    if origins_ns is None:
        origins_ns = earliest_element_arrival(
            receivers=np.ascontiguousarray(positions), starts=original.start_m, directions=original.direction,
            lengths=original.length_m, start_ns=original.start_ns, group_index=float(kernel.medium.group_index.min()))
    else:
        origins_ns = np.asarray(origins_ns, float)
        if origins_ns.shape != (count,) or not np.isfinite(origins_ns).all():
            raise ValueError("invalid time origin")
    edges = np.asarray(kernel.config.relative_time_edges_ns)
    return _Light(origins_ns=origins_ns, edges_ns=edges, charge=np.zeros((count, 3)),
                  bins=np.zeros((count, len(edges) - 1, 3)),
                  spectra=np.zeros((count, len(atlas.ge2.omega_per_ns)), complex), progress=progress, begin=begin, cpu=cpu)


def _ring(kernel, original, light, *, skip):
    """Keep the full step geometry for order 0, unless already in the joint response."""
    start = perf_counter()
    if not skip:
        require_ring(kernel)
        light.charge[:, 0], light.bins[:, :, 0], _ = direct_ring(
            kernel, original, time_origin_ns=light.origins_ns, relative_edges_ns=light.edges_ns)
    light.timings["ballistic_seconds"] = perf_counter() - start
    light.report("ballistic complete", seconds=light.timings["ballistic_seconds"])


@dataclass(frozen=True)
class _Track:
    """OM-independent properties of each piece, arrays of length N."""
    pieces: SpectralLightElements
    clock_ns_per_m: np.ndarray
    density: np.ndarray
    cone_rad: np.ndarray
    physical: np.ndarray
    relativistic: np.ndarray


def _physical(pieces):
    """The beta modes require the spectral identity -c2 beta^2 = c0."""
    return np.isclose(-pieces.coefficient2 * pieces.beta**2, pieces.coefficient0, rtol=PHYSICAL_RTOL, atol=0.)


def _track_properties(pieces, phases):
    """Maximum shift of acos(1/(beta n)) from beta one, infinite for any closed cone."""
    product = pieces.beta[:, None] * phases[None, :]
    angles = np.arccos(np.clip(1 / product, -1, 1))
    change = np.max(abs(angles - np.arccos(1 / phases)[None, :]), axis=1)
    change[~np.all(product > 1, axis=1)] = np.inf
    return _Track(pieces=pieces, clock_ns_per_m=(pieces.end_ns - pieces.start_ns) / pieces.length_m,
                  density=pieces.coefficient0 / pieces.length_m, cone_rad=change, physical=_physical(pieces),
                  relativistic=abs(pieces.beta - 1) <= LIMITS.beta_gap)


def _needed_modes(atlas, track):
    """Read beta rows only if a piece needs the correction and lies above its speed floor."""
    first, multiple = atlas.first_mode, atlas.ge2_modes
    beta = track.pieces.beta
    if first is not None:
        needs = (beta >= first.metadata["beta_min"]) & np.isfinite(track.cone_rad) & (track.cone_rad > LIMITS.cone_rad)
        if not needs.any():
            first = None
    if multiple is not None:
        needs = ~track.relativistic & (beta >= multiple.metadata["beta_min"]) & track.physical
        if not needs.any():
            multiple = None
    return _Atlases(first=atlas.first, ge2=atlas.ge2, first_mode=first, ge2_modes=multiple, time=atlas.time)


@dataclass(frozen=True)
class _Intervals:
    """Piece indices and increasing endpoints in m, either in s or in u."""
    index: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray

    def __len__(self):
        return len(self.index)


def _ordered(*groups):
    """Stable piece order preserves the two sides of each cut and the order of summation."""
    index = np.concatenate([part.index for part in groups])
    order = np.argsort(index, kind="stable")
    return _Intervals(index[order], np.concatenate([part.low_m for part in groups])[order],
                      np.concatenate([part.high_m for part in groups])[order])


def split_source(source: SpectralLightElements, parts: _Intervals | list | tuple) -> SpectralLightElements:
    r"""Cut uniform chords without changing either spectral density (step 2).

    Parameters
    ----------
    source : SpectralLightElements
        Fitted pieces.
    parts : list or tuple or _Intervals
        Rows (piece, start, stop) or three arrays with those columns.
        Distances s in m from the piece start.

    Returns
    -------
    SpectralLightElements
        Both coefficients scaled by (stop-start)/L. Times interpolate
        linearly at the new endpoints, preserving the emission clock.

    Example
    -------
    >>> from lighthit.muon.primary_polyline import example_track
    >>> part = split_source(example_track(), [(0, 0.25, 0.75)])
    >>> part.coefficient0.tolist(), part.coefficient2.tolist()
    ([0.5], [-0.5])
    """
    if isinstance(parts, _Intervals):
        index, low, high = parts.index, parts.low_m, parts.high_m
    else:
        columns = parts if isinstance(parts, tuple) else list(zip(*parts)) if parts else ([], [], [])
        index = np.asarray(columns[0], int)
        low, high = np.asarray(columns[1], float), np.asarray(columns[2], float)
    fraction = (high - low) / source.length_m[index]
    duration_ns = source.end_ns[index] - source.start_ns[index]
    return SpectralLightElements(
        start_m=source.start_m[index] + low[:, None] * source.direction[index],
        direction=source.direction[index], length_m=high - low,
        coefficient0=source.coefficient0[index] * fraction, coefficient2=source.coefficient2[index] * fraction,
        beta=source.beta[index], start_ns=source.start_ns[index] + low / source.length_m[index] * duration_ns,
        end_ns=source.start_ns[index] + high / source.length_m[index] * duration_ns,
        row_index=np.arange(len(index)), uid=source.uid[index], cone_model="spectral")


@dataclass(frozen=True)
class PieceFrame:
    """Axial distance, transverse displacement and impact of one OM for N pieces, in m."""
    z_m: np.ndarray
    radial_m: np.ndarray
    rho_m: np.ndarray


def piece_frame(pieces: SpectralLightElements, position_m: np.ndarray) -> PieceFrame:
    r"""Resolve the OM displacement along and across each track axis (step 2).

    Parameters
    ----------
    pieces : SpectralLightElements
        N straight pieces with unit directions a.
    position_m : (3,) array
        OM centre, m.

    Returns
    -------
    PieceFrame
        For displacement D from the start, z = D dot a, transverse vector
        D - z a, and its length rho. Shapes (N,), (N, 3), (N,).

    Example
    -------
    >>> from lighthit.muon.primary_polyline import example_track
    >>> frame = piece_frame(example_track(), np.array([3., 4., 1.]))
    >>> frame.z_m.tolist(), frame.rho_m.tolist()
    ([1.0, 0.0, -1.0, -2.0], [5.0, 5.0, 5.0, 5.0])
    """
    delta = position_m[None, :] - pieces.start_m
    z_m = np.einsum("ij,ij->i", delta, pieces.direction)
    radial_m = delta - z_m[:, None] * pieces.direction
    return PieceFrame(z_m, radial_m, np.linalg.norm(radial_m, axis=1))


def _orientations(frame, axes, normal, *, rows=slice(None)):
    """OM normal in the right-handed basis (radial/rho, axis cross radial/rho, axis)."""
    radial = frame.radial_m[rows]
    rho = frame.rho_m[rows, None]
    transverse = np.divide(radial, rho, out=np.zeros_like(radial), where=rho > 0)
    perpendicular = np.cross(axes[rows], transverse)
    return np.column_stack((transverse @ normal, perpendicular @ normal, axes[rows] @ normal))


@dataclass(frozen=True)
class _ChargePairs:
    """Geometry and light of (OM, piece, interval) rows in signed distance u."""
    om: np.ndarray
    index: np.ndarray
    rho_m: np.ndarray
    normal: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray
    z_m: np.ndarray
    density: np.ndarray
    beta: np.ndarray

    def __len__(self):
        return len(self.om)

    def parts(self, rows: np.ndarray | slice) -> _Intervals:
        """Back to increasing distance along the piece, s = z - u."""
        return _Intervals(self.index[rows], self.z_m[rows] - self.high_m[rows],
                          self.z_m[rows] - self.low_m[rows])


@dataclass(frozen=True)
class _Pairs(_ChargePairs):
    """Timed intervals. The order >=2 look points opposite the normal."""
    clock_ns_per_m: np.ndarray
    closest_ns: np.ndarray

    def take(self, rows: np.ndarray) -> _Pairs:
        """Apply the same selection to every column."""
        return _Pairs(**{name: value[rows] for name, value in vars(self).items()})

    def shift(self, reference: float) -> np.ndarray:
        """Match t_c - alpha u at the midpoint of each interval."""
        return self.closest_ns + (reference - self.clock_ns_per_m) * (self.low_m + self.high_m) / 2

    def query(self, i: int) -> TrackIntegral:
        """One direct integral with its actual cone and clock."""
        return TrackIntegral(rho_m=self.rho_m[i], look=-self.normal[i], beta=self.beta[i],
                             clock_ns_per_m=self.clock_ns_per_m[i], low_m=self.low_m[i],
                             high_m=self.high_m[i], density=self.density[i], closest_ns=self.closest_ns[i])


def _join(blocks):
    """Concatenate columns once, in OM then piece order."""
    columns = {name: np.concatenate([getattr(block, name) for block in blocks])
               for name in vars(blocks[0])}
    return type(blocks[0])(**columns)


def _pairs(track, frame, intervals, *, om, normal, closest_ns):
    """Attach densities and clocks to the surviving intervals in u."""
    i = intervals.index
    return _Pairs(om=np.full(len(i), om), index=i, rho_m=frame.rho_m[i], normal=normal[i],
                  low_m=intervals.low_m, high_m=intervals.high_m, z_m=frame.z_m[i],
                  density=track.density[i], beta=track.pieces.beta[i], clock_ns_per_m=track.clock_ns_per_m[i],
                  closest_ns=closest_ns[i])


@dataclass(frozen=True)
class _FirstCut:
    """Inside in atlas coordinates u, outside in distance s from the start."""
    inside: _Intervals
    outside: _Intervals


def _first_cut(frame, pieces, store, *, cone_rad=None, mode=None):
    """Intersect [z-L,z] with rho times the order-1 x grid, then test radius and cone."""
    z, rho, length = frame.z_m, frame.rho_m, pieces.length_m
    low = np.maximum(z - length, store.x_edges[0] * rho)
    high = np.minimum(z, store.x_edges[-1] * rho)
    if mode is None:
        usable = ((rho > 0) & (store.radii_m[0] <= rho) & (rho <= store.radii_m[-1])
                  & (low < high) & (cone_rad <= LIMITS.cone_rad))
    else:
        usable = (rho > 0) & _physical(pieces)
        usable[usable] = mode.supports_many(rho=rho[usable], beta=pieces.beta[usable],
                                            lo=low[usable], hi=high[usable])
    inside = np.flatnonzero(usable)
    # The two ends not covered by the atlas, measured from the start.
    whole = np.flatnonzero(~usable)
    before = np.flatnonzero(usable & (z - high > 0))
    after = np.flatnonzero(usable & (z - low < length))
    outside = _ordered(_Intervals(whole, np.zeros(len(whole)), length[whole]),
                       _Intervals(before, np.zeros(len(before)), (z - high)[before]),
                       _Intervals(after, (z - low)[after], length[after]))
    return _FirstCut(_Intervals(inside, low[inside], high[inside]), outside)


@dataclass(frozen=True)
class FirstCoverage:
    """Lengths in m of each piece eligible for the base row, beta mode or direct integral."""
    atlas_m: np.ndarray
    mode_m: np.ndarray
    direct_m: np.ndarray


def first_coverage(pieces: SpectralLightElements, frame: PieceFrame, phases: np.ndarray,
                   *, mode: FirstChargeBetaAtlas) -> FirstCoverage:
    """Lengths of the order-1 intervals by geometric and cone support (step 2).

    Parameters
    ----------
    pieces, frame : SpectralLightElements, PieceFrame
        N chords and one OM in their frames.
    phases : array
        Phase indices at the spectral nodes.
    mode : FirstChargeBetaAtlas
        The charge mode and its base grid.

    Returns
    -------
    FirstCoverage
        Three (N,) arrays in m. The direct length is the remainder
        L minus both accepted lengths, before budget pruning, numerical
        failures and time refinement. See docs/muon-primary-transport.md.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> from lighthit.muon.first_charge_beta_atlas import example_first_beta_atlas
    >>> from lighthit.muon.primary_polyline import example_track
    >>> pieces = example_track()
    >>> frame = piece_frame(pieces, np.array([5., 0., 2.]))
    >>> with TemporaryDirectory() as folder:
    ...     lengths = first_coverage(pieces, frame, np.array([1.5]), mode=example_first_beta_atlas(folder))
    >>> lengths.atlas_m.tolist()
    [1.0, 1.0, 1.0, 1.0]
    """
    track = _track_properties(pieces, phases)
    base = _first_cut(frame, pieces, mode.base, cone_rad=track.cone_rad).inside
    beta = _first_cut(frame, pieces, mode.base, mode=mode).inside
    atlas_m = np.zeros(len(pieces))
    mode_m = np.zeros(len(pieces))
    atlas_m[base.index] = base.high_m - base.low_m
    mode_m[beta.index] = beta.high_m - beta.low_m
    mode_m[base.index] = 0.
    return FirstCoverage(atlas_m, mode_m, np.maximum(0., pieces.length_m - atlas_m - mode_m))


def _radial_shell(frame, length, window_m, *, om, near_oms):
    """Intersect [z-L,z] with r_min^2 <= rho^2 + u^2 <= r_max^2.

    Only an overlap of the finite piece with the open inner ball counts
    as near. A line passing near the OM far beyond the piece is harmless.
    """
    low, high = window_m
    z, rho = frame.z_m, frame.rho_m
    axial = rho == 0
    if np.any(axial & (z >= -high) & (z - length <= high)):
        raise ValueError("primary enters unvalidated inner >=2 radius; separate near-field solver required")
    reach = np.sqrt(np.maximum(high * high - rho * rho, 0.))
    top, bottom = np.minimum(z, reach), np.maximum(z - length, -reach)
    candidate = (~axial) & (rho < high) & (top > bottom)
    inner = np.sqrt(np.maximum(low * low - rho * rho, 0.))
    split = candidate & (rho < low)
    if np.any(split & ~((top <= -inner) | (bottom >= inner))):
        near_oms.add(om)
    plain = np.flatnonzero(candidate & ~split)
    back = np.flatnonzero(split & (np.minimum(top, -inner) > bottom))
    ahead = np.flatnonzero(split & (top > np.maximum(bottom, inner)))
    return _ordered(_Intervals(plain, bottom[plain], top[plain]),
                    _Intervals(back, bottom[back], np.minimum(top, -inner)[back]),
                    _Intervals(ahead, np.maximum(bottom, inner)[ahead], top[ahead]))


def _omitted(bounds, budget_pe):
    """Longest increasing-bound prefix whose cumulative upper bound fits the OM budget."""
    ranked = np.argsort(bounds)
    omit = np.zeros(len(bounds), bool)
    omit[ranked[np.cumsum(bounds[ranked]) <= budget_pe]] = True
    return omit


@dataclass(frozen=True)
class _Segments:
    """Explicit order-1 chords at one OM."""
    om: int
    source: SpectralLightElements


@dataclass(frozen=True)
class _Paths:
    """Disjoint atlas and fallback intervals, with the excluded light recorded separately."""
    first: _Pairs
    remainder: list[_Segments]
    multiple: _Pairs
    fallback: _Pairs
    bounds_pe: np.ndarray
    near_oms: set[int]
    minimum_m: float


def _supported(store, pairs, mask, *, charge_only):
    """Test the published charge or time brackets only inside the candidate set."""
    mask = mask.copy()
    mask[mask] = store.query_supported_many(pairs.rho_m[mask], pairs.high_m[mask],
                                            pairs.low_m[mask], charge_only=charge_only)
    return mask


def _paths_at_receivers(track, atlas, light, *, kernel, budget_pe):
    """Step 2. Geometry is vectorised over pieces, atlas queries over all receivers."""
    start = perf_counter()
    window = atlas.ge2.metadata.get("radius_window_m", kernel.config.radial_range_m)
    detector = kernel.detector
    pieces = track.pieces
    first, multiple, tails = [], [], []
    bounds_pe = np.zeros(len(light.origins_ns))
    near_oms = set()
    for om, position in enumerate(detector.positions_m):
        frame = piece_frame(pieces, position)
        normal = _orientations(frame, pieces.direction, detector.orientations[om])
        closest = pieces.start_ns + frame.z_m * track.clock_ns_per_m - light.origins_ns[om]
        cut = _first_cut(frame, pieces, atlas.first, cone_rad=track.cone_rad)
        shell = _radial_shell(frame, pieces.length_m, window, om=om, near_oms=near_oms)
        first.append(_pairs(track, frame, cut.inside, om=om, normal=normal, closest_ns=closest))
        multiple.append(_pairs(track, frame, shell, om=om, normal=normal, closest_ns=closest))
        if len(cut.outside):
            part = split_source(pieces, cut.outside)
            bounds, _ = combined_first_scattering_segment_bounds(
                kernel, part, position, effective_area_m2=float(detector.effective_area_m2[om]))
            omit = _omitted(bounds, budget_pe)
            bounds_pe[om] = float(bounds[omit].sum())
            if not omit.all():
                tails.append(_Segments(om, part.subset(~omit)))
    pairs = _join(multiple)
    radii = atlas.ge2.impact_nodes_m
    accepted = (radii[0] <= pairs.rho_m) & (pairs.rho_m <= radii[-1]) & track.relativistic[pairs.index]
    if accepted.any():
        accepted = _supported(atlas.ge2, pairs, accepted, charge_only=True)
    paths = _Paths(first=_join(first), remainder=tails, multiple=pairs.take(accepted),
                   fallback=pairs.take(~accepted), bounds_pe=bounds_pe, near_oms=near_oms,
                   minimum_m=float(window[0]))
    light.timings["geometry_bounds_seconds"] = perf_counter() - start
    return paths


@dataclass
class _FirstCharge:
    """Explicit segments still to integrate and provisional charges outside the base atlas."""
    direct: list[_Segments]
    outside_pe: np.ndarray
    deferred: bool = False


def _first_charge(store, pairs):
    """Order-1 endpoint difference times light per metre."""
    return store.query_charge_many(rho_m=pairs.rho_m, orientation=pairs.normal, u_low_m=pairs.low_m,
                                   u_high_m=pairs.high_m, coefficient0_per_m=pairs.density)


def _first_modes(segments, atlas, detector, direct):
    """Split each remaining chord again at the beta mode's accepted interval."""
    blocks = []
    for segment in segments:
        om, part = segment.om, segment.source
        frame = piece_frame(part, detector.positions_m[om])
        cut = _first_cut(frame, part, atlas.first, mode=atlas.first_mode)
        i = cut.inside.index
        normal = _orientations(frame, part.direction, detector.orientations[om], rows=i)
        blocks.append(_ChargePairs(
            om=np.full(len(i), om), index=i, rho_m=frame.rho_m[i], normal=normal,
            low_m=cut.inside.low_m, high_m=cut.inside.high_m, z_m=frame.z_m[i],
            density=part.coefficient0[i] / part.length_m[i], beta=part.beta[i]))
        if len(cut.outside):
            direct.append(_Segments(om, split_source(part, cut.outside)))
    return blocks


def _first_atlas_charge(paths, atlas, light, *, detector):
    """Step 3. Add base rows and nonnegative finite shape reconstructions."""
    start = perf_counter()
    single = _FirstCharge([], np.zeros(len(light.charge)))
    blocks = []
    if atlas.first_mode is None:
        single.direct.extend(paths.remainder)
    else:
        blocks = _first_modes(paths.remainder, atlas, detector, direct=single.direct)
    light.timings["q1_beta_partition_seconds"] = perf_counter() - start
    start = perf_counter()
    if len(paths.first):
        np.add.at(light.charge[:, 1], paths.first.om, _first_charge(atlas.first, paths.first))
    accepted = failed = 0
    if any(map(len, blocks)):
        pairs = _join(blocks)
        values = atlas.first_mode.query_charge_many(
            rho=pairs.rho_m, look=pairs.normal, lo=pairs.low_m, hi=pairs.high_m, beta=pairs.beta,
            coefficient0_per_m=pairs.density)
        valid = np.isfinite(values) & (values >= 0)
        accepted, failed = int(valid.sum()), int((~valid).sum())
        np.add.at(light.charge[:, 1], pairs.om[valid], values[valid])
        np.add.at(single.outside_pe, pairs.om[valid], values[valid])
        # Append refused intervals after the geometrical remainders.
        offset = 0
        for segment, block in zip(paths.remainder, blocks):
            bad = ~valid[offset:offset + len(block)]
            offset += len(block)
            if bad.any():
                single.direct.append(_Segments(segment.om, split_source(segment.source, block.parts(bad))))
    light.counts.update(q1_beta_charge_pairs=accepted, q1_beta_failed_pairs=failed,
                        q1_direct_charge_oms=len(single.direct))
    light.timings["atlas_charge_seconds"] = perf_counter() - start
    return single


def _slow_tail(track, modes, enabled):
    """Stationary batch for pieces outside both the beta-one and two-mode response."""
    slow = ~track.relativistic if enabled else np.zeros(len(track.pieces), bool)
    if modes is not None:
        slow &= ~track.physical | (track.pieces.beta < modes.metadata["beta_min"])
    return slow


def _multiple_charge(atlas, pairs):
    """Evaluate the same primitive difference for screening and later replacement."""
    if atlas.ge2_modes is None:
        return atlas.ge2.segment_charge_many(
            impact_m=pairs.rho_m, look=-pairs.normal, u_start_m=pairs.high_m, u_end_m=pairs.low_m,
            coefficient0_per_m=pairs.density)
    return atlas.ge2_modes.segment_charge_many(
        rho=pairs.rho_m, looks=-pairs.normal, a=pairs.high_m, b=pairs.low_m, beta=pairs.beta,
        coefficient0_per_m=pairs.density)


def _multiple_atlas_charge(paths, atlas, light, *, track, slow):
    """Order >=2 charge. Signed weak RTE terms are physical inputs to the sum.

    A finite angular expansion can give negative weak segment contributions
    even in the base or direct solver. Only nonfinite beta results fail.
    Charge coverage is recorded by (OM, piece), including split pieces.
    """
    start = perf_counter()
    if len(paths.multiple):
        np.add.at(light.charge[:, 2], paths.multiple.om, _multiple_charge(atlas, paths.multiple))
    rest = paths.fallback
    corrected = np.zeros(len(rest), bool)
    mass = np.zeros(len(light.charge))
    negative_count = failed = count = 0
    if atlas.ge2_modes is not None and len(rest):
        candidate = track.physical[rest.index] & ~slow[rest.index]
        candidate[candidate] = atlas.ge2_modes.supports_many(
            rho=rest.rho_m[candidate], beta=rest.beta[candidate],
            a=rest.high_m[candidate], b=rest.low_m[candidate])
        if candidate.any():
            pairs = rest.take(candidate)
            values = _multiple_charge(atlas, pairs)
            valid = np.isfinite(values)
            negative = valid & (values < 0)
            negative_count, failed = int(negative.sum()), int((~valid).sum())
            np.add.at(mass, pairs.om[negative], abs(values[negative]))
            np.add.at(light.charge[:, 2], pairs.om[valid], values[valid])
            codes = rest.om * len(track.pieces) + rest.index
            charged = np.unique(codes[candidate][valid])
            corrected, count = np.isin(codes, charged), len(charged)
    light.counts.update(ge2_beta_charge_pairs=count, ge2_beta_negative_reconstructions=negative_count,
                        ge2_beta_negative_pair_mass_pe=mass.tolist(), ge2_beta_nonfinite_fallbacks=failed)
    light.timings["atlas_charge_seconds"] += perf_counter() - start
    light.report("charge atlas pass", q1_pairs=len(paths.first), ge2_pairs=len(paths.multiple),
                 q1_fallback_oms=len(paths.remainder), ge2_fallback_pairs=len(rest))
    return corrected


@dataclass
class _Profile:
    """All-time single scattering and its binned part at one receiver, pe."""
    charge_pe: float
    bins_pe: np.ndarray


class _DirectFirst:
    """Explicit order 1 with separate spectral validation for charge and for time."""

    def __init__(self, kernel, store, cubature):
        self.full = copy(kernel)
        self.full.wavelength = primary_spectral_quadrature(
            kernel.medium, kernel.detector, wavelength_range_nm=kernel.config.wavelength_range_nm)
        self.config = PromptConfig(element_method="segment", screen=False)
        self.reduced = None
        self.validation = None
        if cubature is not None:
            cubature.validate_optics(kernel, recorded_contract=store.metadata)
            self.reduced = copy(self.full)
            self.reduced.wavelength = cubature.quadrature
            self.minimum = cubature.metadata["beta_min"]
            self.validation = cubature.metadata.get("first_entry_waveform_validation")

    def _groups(self, om, part, timed):
        """Use the reduced rule only for physical cones in its validated beta range."""
        if self.reduced is None or (timed and not (self.validation and self.validation.get("passed", False))):
            yield _SegmentsAtOM(subset_kernel(self.full, [om]), part)
            return
        minimum = max(self.minimum, min(self.validation["betas"])) if timed else self.minimum
        eligible = (part.beta >= minimum) & _physical(part)
        for selected, kernel in ((eligible, self.reduced), (~eligible, self.full)):
            if selected.any():
                yield _SegmentsAtOM(subset_kernel(kernel, [om]), part.subset(selected))

    def _charge(self, segment):
        """Stationary integral on the two disjoint wavelength-rule groups."""
        total = 0.
        for group in self._groups(segment.om, segment.source, False):
            charge, _ = first_scattering_charge_only(group.kernel, group.source, config=self.config)
            total += charge[0]
        return total

    def _profile(self, om, part, light):
        """Time integral of all refused intervals at one OM, using its own origin."""
        result = _Profile(0., np.zeros(len(light.edges_ns) - 1))
        for group in self._groups(om, part, True):
            charge, bins, _ = order1_integrals(group.kernel, group.source,
                                                time_origin_ns=light.origins_ns[[om]], config=self.config)
            result.charge_pe += charge[0]
            result.bins_pe += bins[0]
        return result


@dataclass(frozen=True)
class _SegmentsAtOM:
    """One receiver, its spectral rule and the pieces integrated on that rule."""
    kernel: TransportKernel
    source: SpectralLightElements


def _direct_charge(light, paths, *, single, first, multiple, slow, corrected, track, cell_m, atlas):
    """Step 4. Integrate only terms with no atlas charge or later joint integral.

    Only the stationary slow tail is batched. On a few selected receivers
    a direct segment integral avoids compiling all frequencies. A joint
    batch has threshold zero and the time pass already integrates the
    same order-1 charge, so those explicit pieces are deferred.
    """
    start = perf_counter()
    kernel = multiple.kernel
    single.deferred = atlas.time is not None and kernel.config.threshold_pe == 0
    if not single.deferred:
        for i, segment in enumerate(single.direct):
            charge = first._charge(segment)
            light.charge[segment.om, 1] += charge
            single.outside_pe[segment.om] += charge
            light.report("q1 fallback", done=i + 1, total=len(single.direct))
    rest = paths.fallback
    rows = np.flatnonzero(~slow[rest.index] & ~corrected)
    for i in rows:
        light.charge[rest.om[i], 2] += multiple(**_arguments(rest.query(i)), full=False)[0].real
    metadata = None
    if slow.any():
        batch = ge2_beta_response.transport_ge2_tail_batch(
            kernel, track.pieces.subset(slow), multiple.directory, cell_m=cell_m, time_origin_ns=light.origins_ns)
        light.charge[:, 2] += batch.charge_pe
        metadata = batch.metadata
    light.counts.update(ge2_direct_charge_pairs=len(rows), beta_charge_batch=metadata,
                        q1_charge_deferred_to_time=single.deferred)
    light.timings["fallback_charge_seconds"] = perf_counter() - start


def _time_selection(light, threshold_pe, margin):
    """A signed weak order cannot suppress another. Include the margin before refinement."""
    score = np.maximum(light.charge, 0).sum(1)
    compute = score * margin >= threshold_pe
    light.report("time selection", active=int((score >= threshold_pe).sum()), computed=int(compute.sum()))
    return compute


def _first_profiles(paths, atlas, light, *, first, single, compute, pieces):
    """Step 5a. First cover the tails by time anchors and direct integration, then the base rows."""
    start = perf_counter()
    light.profile_start = start
    refinement = np.zeros(len(compute))
    direct_count = cached_count = 0
    detector = first.full.detector
    for segment in paths.remainder:
        om, part = segment.om, segment.source
        if not compute[om]:
            continue
        charge, bins = 0., np.zeros(len(light.edges_ns) - 1)
        cached = 0
        if atlas.time is not None:
            charge, bins, leftover, cached = first_time_beta.supported_time_part(
                first.full, part, position=detector.positions_m[om], normal=detector.orientations[om],
                origin=float(light.origins_ns[om]), edges=light.edges_ns, atlas=atlas.time)
            cached_count += cached
            part = split_source(part, leftover) if len(leftover[0]) else None
        if part is not None:
            profile = first._profile(om, part, light)
            charge += profile.charge_pe
            bins += profile.bins_pe
            direct_count += 1
        if atlas.first_mode is not None or cached or single.deferred:
            refinement[om] = charge - single.outside_pe[om]
            light.charge[om, 1] += refinement[om]
        light.bins[om, :, 1] += bins
    light.timings["q1_direct_time_seconds"] = perf_counter() - start
    start = perf_counter()
    pairs = paths.first.take(compute[paths.first.om])
    light.counts.update(q1_fallback_time_oms=direct_count, q1_time_beta_cached_pieces=cached_count,
                        q1_beta_selected_charge_refinement_pe=refinement.tolist(), q1_time_fallback_pairs=0)
    if len(pairs):
        _first_row_times(pairs, atlas, light, first=first, pieces=pieces)
    light.timings["q1_atlas_time_seconds"] = perf_counter() - start


def _first_row_times(pairs, atlas, light, *, first, pieces):
    """Align row clocks at the midpoint and replace failed profiles by exact segments."""
    base = 1 / atlas.first.metadata["speed_m_per_ns"]
    reference = 1 / (pairs.beta * C_VACUUM_M_PER_NS) if atlas.time is not None else base
    residual = abs(pairs.clock_ns_per_m - reference) * (pairs.high_m - pairs.low_m) / 2
    rows = np.flatnonzero(residual <= RESIDUAL_CLOCK_NS)
    accepted = np.zeros(len(pairs), bool)
    profiles = np.zeros((len(pairs), len(light.edges_ns) - 1))
    if len(rows):
        selected = pairs.take(rows)
        shift = selected.shift(base)
        if atlas.time is None:
            _, profiles[rows], accepted[rows] = atlas.first.query_many(
                rho_m=selected.rho_m, orientation=selected.normal, u_low_m=selected.low_m,
                u_high_m=selected.high_m, edges_ns=light.edges_ns, shift_ns=shift,
                coefficient0_per_m=selected.density)
        else:
            shift += (reference[rows] - base) * (selected.low_m + selected.high_m) / 2
            charge, profiles[rows], accepted[rows] = atlas.time.query_many(
                rho=selected.rho_m, orientation=selected.normal, lo=selected.low_m, hi=selected.high_m,
                edges=light.edges_ns, shift=shift, beta=selected.beta, coefficient0_per_m=selected.density)
            done = accepted[rows]
            previous = _first_charge(atlas.first, selected.take(done))
            np.add.at(light.charge[:, 1], selected.om[done], charge[done] - previous)
            light.counts["q1_time_beta_cached_pieces"] += int(done.sum())
    np.add.at(light.bins[:, :, 1], pairs.om[accepted], profiles[accepted])
    # Group failed pieces for a single exact segment integral per OM.
    failed = pairs.take(~accepted)
    light.counts["q1_time_fallback_pairs"] = len(failed)
    for om in np.unique(failed.om):
        block = failed.take(failed.om == om)
        part = split_source(pieces, block.parts(slice(None)))
        profile = first._profile(om, part, light)
        light.charge[om, 1] += profile.charge_pe - _first_charge(atlas.first, block).sum()
        light.bins[om, :, 1] += profile.bins_pe


def _arguments(query):
    """Named arguments of the single-piece integral in increasing u."""
    return dict(rho=query.rho_m, look=query.look, beta=query.beta, clock=query.clock_ns_per_m,
                lo=query.low_m, hi=query.high_m, density=query.density, closest=query.closest_ns)


def _multiple_profiles(paths, atlas, light, *, direct, compute):
    """Step 5b. Query spectra, then integrate guards before ordinary fallback pairs."""
    start = perf_counter()
    pairs = paths.multiple.take(compute[paths.multiple.om])
    reference = float(atlas.ge2.metadata["clock_ns_per_m"])
    usable = abs(pairs.clock_ns_per_m - reference) * (pairs.high_m - pairs.low_m) / 2 <= RESIDUAL_CLOCK_NS
    if usable.any():
        usable = _supported(atlas.ge2, pairs, usable, charge_only=False)
    light.timings.update(ge2_cached_query_wall_seconds=0., ge2_cached_query_cpu_seconds=0.,
                         ge2_guard_direct_wall_seconds=0., ge2_guard_direct_cpu_seconds=0.)
    if usable.any():
        selected = pairs.take(usable)
        wall, cpu = perf_counter(), process_time()
        values = atlas.ge2.segment_many(
            impact_m=selected.rho_m, look=-selected.normal, u_start_m=selected.high_m,
            u_end_m=selected.low_m, closest_time_ns=selected.shift(reference),
            coefficient0_per_m=selected.density)
        np.add.at(light.spectra, selected.om, values)
        light.timings.update(ge2_cached_query_wall_seconds=perf_counter() - wall,
                             ge2_cached_query_cpu_seconds=process_time() - cpu)
    guards = pairs.take(~usable)
    rest = paths.fallback.take(compute[paths.fallback.om])
    light.counts.update(ge2_time_fallback_pairs=len(guards), ge2_direct_time_pairs=len(rest))
    wall, cpu = perf_counter(), process_time()
    previous = _multiple_charge(atlas, guards) if len(guards) else np.empty(0)
    pending = _direct_spectra(guards, direct, light, previous=previous)
    light.timings.update(ge2_guard_direct_wall_seconds=perf_counter() - wall,
                         ge2_guard_direct_cpu_seconds=process_time() - cpu,
                         ge2_atlas_time_seconds=perf_counter() - start)
    start = perf_counter()
    pending.extend(_direct_spectra(rest, direct, light))
    light.timings["ge2_direct_time_seconds"] = perf_counter() - start
    if pending:
        wall, cpu = perf_counter(), process_time()
        values = direct.many(pending)
        np.add.at(light.spectra, np.concatenate([guards.om, rest.om]), values)
        # Only time guards replace a previously accepted atlas charge.
        known = ~np.isnan(previous)
        np.add.at(light.charge[:, 2], guards.om[known], values[:len(guards), 0].real[known] - previous[known])
        light.timings.update(ge2_batch_wall_seconds=perf_counter() - wall, ge2_batch_cpu_seconds=process_time() - cpu)


def _direct_spectra(pairs, direct, light, *, previous=None):
    """Defer Filon queries to one plane sweep, or sum individual fixed rules in row order."""
    queries = [pairs.query(i) for i in range(len(pairs))]
    if direct.quadrature == "filon":
        return queries
    for i, query in enumerate(queries):
        spectrum = direct(**_arguments(query), full=True)
        om = pairs.om[i]
        if previous is not None:
            light.charge[om, 2] += spectrum[0].real - previous[i]
        light.spectra[om] += spectrum
    return []


def _readout(light, compute, *, kernel, omega):
    """Spline the summed spectrum to the readout grid and integrate relative time bins."""
    start = perf_counter()
    grid = getattr(kernel.config, "readout_omega_per_ns", None)
    grid = omega if grid is None else np.asarray(grid)
    if compute.any():
        values = CubicSpline(omega, light.spectra[compute].T, axis=0)(grid)
        light.bins[compute, :, 2] = inverse_bins(grid, values, light.edges_ns)
    light.bins[~compute, :, 1:] = 0
    light.timings["ge2_readout_seconds"] = perf_counter() - start
    light.timings["atlas_time_and_fallback_seconds"] = perf_counter() - light.profile_start


def _result(light, paths, *, requested, atlas, direct, compute, steps, pieces, margin, budget_pe, cubature):
    """Step 6. Report the refined charges and change from relative to absolute time."""
    active = np.maximum(light.charge, 0).sum(1) >= direct.kernel.config.threshold_pe
    resident = sum(table.resident_bytes for table in
                   (requested.first, requested.ge2, requested.ge2_modes, requested.first_mode) if table is not None)
    metadata = dict(
        primary_only=True, computed_orders=[0, 1, ">=2"], secondaries_computed=False,
        source_steps=steps, source_pieces=pieces, modules=len(active), active=int(active.sum()),
        time_computed_mask=compute.tolist(), timings=light.timings, elapsed_seconds=perf_counter() - light.begin,
        cpu_seconds=process_time() - light.cpu, q1_cached_pairs=len(paths.first), ge2_cached_pairs=len(paths.multiple),
        q1_fallback_oms=len(paths.remainder), ge2_fallback_pairs=len(paths.fallback),
        ge2_direct_backend=direct.backend, ge2_direct_quadrature=direct.quadrature, ge2_direct_timings=direct.timings,
        ge2_row_io_statistics=getattr(atlas.ge2, "io_statistics", {}), ge2_row_io_log=getattr(atlas.ge2, "row_io_log", []),
        q1_charge_response_cubature=None if cubature is None else cubature.metadata,
        q1_beta_charge_metadata=None if atlas.first_mode is None else atlas.first_mode.metadata,
        q1_beta_charge_requested=requested.first_mode is not None, q1_beta_charge_active=atlas.first_mode is not None,
        ge2_beta_charge_metadata=None if atlas.ge2_modes is None else atlas.ge2_modes.metadata,
        ge2_beta_charge_requested=requested.ge2_modes is not None, ge2_beta_charge_active=atlas.ge2_modes is not None,
        q1_omitted_bound_pe=paths.bounds_pe.tolist(), q1_tail_budget_pe=budget_pe,
        ge2_near_field_oms=sorted(paths.near_oms), ge2_near_field_radius_m=paths.minimum_m,
        negative_charge_counts=(light.charge < 0).sum(0).tolist(), selection_margin=margin,
        q1_time_row_loads=atlas.first.time_row_loads, ge2_time_row_loads=atlas.ge2.full_row_loads,
        atlas_resident_bytes=resident, **light.counts,
        limits=[">=2 inherits finite radial window and original RTE spectral/angular errors",
                "atlas interpolation is validated numerically, not a certified transport error bound",
                "time profiles outside the computed mask are not evaluated"])
    absolute = light.spectra.T * np.exp(1j * atlas.ge2.omega_per_ns[:, None] * light.origins_ns[None, :])
    return UniversalPrimaryResult(charge_orders_pe=light.charge, bins_orders_pe=light.bins,
                                  time_origin_ns=light.origins_ns, relative_time_edges_ns=light.edges_ns,
                                  active=active, metadata=metadata, spectrum_ge2_pe=absolute)


class DirectGe2:
    """Direct multiple scattering on the existing RTE pack, loaded only on demand.

    This evaluator plays no part in atlas construction. With a prepared
    band_fold.save_folded pack, the Filon batch applies its node bands
    when the interpolated BandFold.residual at the actual beta (relative,
    worst over degrees) is within fold_tolerance. All other pieces use
    every wavelength node. See docs/muon-primary-transport.md, "Direct rules".
    """
    backend = "fused-looks"

    def __init__(self, kernel: TransportKernel, directory: str | Path | None, *,
                 quadrature: str = "fixed12", folded: str | Path | None = None,
                 fold_tolerance: float = LIMITS.fold_residual) -> None:
        """Attach the pack location and choose individual Gauss or batched Filon spectra."""
        if quadrature not in ("fixed12", "filon"):
            raise ValueError("unknown direct quadrature")
        self.kernel = kernel
        self.directory = directory
        self.bundle = self.charge_bundle = None
        self.folded_directory = folded
        self.folded = self.fold = None
        self.fold_tolerance = float(fold_tolerance)
        self.quadrature = quadrature
        self.timings = dict(load_wall_seconds=0., load_cpu_seconds=0., full_eval_wall_seconds=0.,
                            full_eval_cpu_seconds=0., charge_eval_wall_seconds=0., charge_eval_cpu_seconds=0.,
                            full_calls=0, charge_calls=0, full_points=0, charge_points=0)

    def _load_bundle(self):
        """Load the pack once and keep its bundle."""
        from ..ge2_kernel_store import Ge2KernelStore
        if self.bundle is None:
            if self.directory is None:
                raise ValueError('direct >=2 fallback needs a pack: pass fallback_pack '
                                 '(MuonTransport passes the ge2_pack of muon-data.json)')
            wall, cpu = perf_counter(), process_time()
            store = Ge2KernelStore.load(self.directory)
            self.bundle = store.bundle(self.kernel, np.arange(len(self.kernel.config.omega_per_ns)))
            if not self.kernel._receiver_matches(self.bundle.get('receiver_contract') or {}):
                raise ValueError('primary >=2 pack has another receiver boundary')
            self.charge_bundle = next((band for band in store.bundles.values()
                                       if len(band['omega']) == 1 and band['omega'][0] == 0), None)
            self.timings['load_wall_seconds'] += perf_counter() - wall
            self.timings['load_cpu_seconds'] += process_time() - cpu

    def _load_fold(self):
        """Load the prepared fold once. A fold made for other frequencies, degree,
        wavelength nodes or optics is not used (every node is then applied) and
        the reason is recorded in ``timings['fold_unused']``."""
        from ..band_fold import BandFold, load_folded
        if self.folded is not None or self.folded_directory is None or 'fold_unused' in self.timings:
            return
        prepared = load_folded(self.folded_directory)
        bands = [int(b) for b in prepared['band_fold']['bands']]
        reason = None
        if not self.kernel._bundle_matches(prepared):
            reason = 'folded for another receiver boundary'
        elif (prepared['omega'].shape != self.bundle['omega'].shape
                or not np.allclose(prepared['omega'], self.bundle['omega'], rtol=0, atol=LIMITS.frequency_atol_per_ns)
                or int(prepared['degree']) != int(self.bundle['degree'])
                or int(prepared.get('subdivide', 1)) != 1):
            reason = 'folded for other frequencies, degree or subdivision'
        elif max(bands) >= len(self.kernel.wavelength.wavelength_nm):
            reason = 'folded for other wavelength nodes'
        else:
            fold = BandFold.of(self.kernel, rank=len(bands), bands=bands)
            if not np.isclose(fold.metadata()['worst_residual_design'],
                              prepared['band_fold']['worst_residual_design'], rtol=RTOL, atol=0):
                reason = 'folded for another medium or detector'
        if reason is not None:
            self.timings['fold_unused'] = f'{self.folded_directory}: {reason}'
            return
        self.folded, self.fold = prepared, fold

    def foldable(self, beta: float) -> bool:
        """Check the worst band residual by linear interpolation in beta.

        Parameters
        ----------
        beta : float
            Particle velocity divided by c.

        Returns
        -------
        bool
            False without a matching fold or above its error budget.

        Example
        -------
        >>> DirectGe2(None, None).foldable(1.)
        False
        """
        if self.fold is None:
            return False
        order = np.argsort(self.fold.residual_beta)
        residual = np.interp(float(beta), self.fold.residual_beta[order], self.fold.residual[order])
        return bool(residual <= self.fold_tolerance)

    def _node_bands(self):
        """Select wavelength, quadrature weight, cone index and efficiency at the fold nodes."""
        wave = self.kernel.wavelength
        bands = list(self.fold.bands)
        sample = self.kernel.medium.sample(wave.wavelength_nm)
        efficiency = self.kernel.detector.spectral_weight(wave.wavelength_nm)
        return dict(wavelength_nm=np.asarray(wave.wavelength_nm)[bands],
                    weight_nm=np.asarray(wave.weight_nm)[bands],
                    phase_index=np.asarray(sample["phase_index"])[bands],
                    efficiency=np.broadcast_to(np.asarray(efficiency), wave.wavelength_nm.shape)[bands])

    # Seven fallback spectra in 0.200 s with the prepared fold. See the command and
    # full-band comparison in docs/muon-primary-transport.md, "Direct rules".
    def many(self, queries: Sequence[TrackIntegral | tuple]) -> np.ndarray:
        """Compute full spectra in bounded wavelength-plane batches (step 5).

        Parameters
        ----------
        queries : sequence
            TrackIntegral records or equivalent tuples as in backward_ge2_filon_many.

        Returns
        -------
        (N, F) array
            Complex spectra in pe in input order. The two subsets are
            evaluated separately and scattered back to their original rows.

        Example
        -------
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
        >>> direct = DirectGe2(example_ge2_kernel(), None)
        >>> direct.bundle = Ge2KernelStore().bundle(direct.kernel, np.arange(3))
        >>> direct.many([(5., np.array([0., 0., 1.]), 1., 4., -3., 0., 1., 0.)]).shape
        (1, 3)
        """
        self._load_bundle()
        self._load_fold()
        wall, cpu = perf_counter(), process_time()
        folded = [i for i, q in enumerate(queries) if self.foldable(q.beta if isinstance(q, TrackIntegral) else q[2])]
        if folded:
            values = np.zeros((len(queries), len(self.bundle["omega"])), complex)
            values[folded], work = backward_ge2_filon_many(
                self.kernel, self.folded, [queries[i] for i in folded], allow_gauss=True, spectral=self._node_bands())
            metadata = dict(folded_queries=len(folded), folded=work)
            rest = np.setdiff1d(np.arange(len(queries)), folded).tolist()
            if rest:
                values[rest], metadata["full"] = backward_ge2_filon_many(
                    self.kernel, self.bundle, [queries[i] for i in rest], allow_gauss=True)
        else:
            values, metadata = backward_ge2_filon_many(self.kernel, self.bundle, queries, allow_gauss=True)
        self.timings["full_batch_wall_seconds"] = self.timings.get("full_batch_wall_seconds", 0.) + perf_counter() - wall
        self.timings["full_batch_cpu_seconds"] = self.timings.get("full_batch_cpu_seconds", 0.) + process_time() - cpu
        self.timings["full_calls"] += len(queries)
        self.timings["full_batch_work"] = metadata
        return values

    def __call__(self, rho: float, look: np.ndarray, beta: float, clock: float, lo: float, hi: float,
                 density: float, closest: float, full: bool) -> np.ndarray:
        r"""Direct spectrum or charge of one interval (steps 4-5).

        Parameters
        ----------
        rho, look, beta, clock : float, (3,) array, float, float
            Impact in m, unit look, velocity divided by c and clock in ns/m.
        lo, hi, density, closest : float
            Increasing endpoints in m, coefficient0 per m and closest time in ns.
        full : bool
            All frequencies if true, zero only otherwise.

        Returns
        -------
        (F,) or (1,) array
            Complex pe. The point evaluator includes flight, so the extra
            phase is exp(i omega (closest - u clock)).

        Example
        -------
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
        >>> direct = DirectGe2(example_ge2_kernel(), None)
        >>> direct.bundle = Ge2KernelStore().bundle(direct.kernel, np.arange(3))
        >>> direct(rho=5., look=np.array([0., 0., 1.]), beta=1., clock=4., lo=-3., hi=0.,
        ...        density=1., closest=0., full=False).shape
        (1,)
        """
        from .track_ge2_primitive import cone_point_evaluator

        if full and self.quadrature == "filon":
            piece = TrackIntegral(rho_m=rho, look=look, beta=beta, clock_ns_per_m=clock,
                                  low_m=lo, high_m=hi, density=density, closest_ns=closest)
            return self.many([piece])[0]
        self._load_bundle()
        bundle = self.bundle
        if not full:
            bundle = self.charge_bundle or dict(bundle, omega=bundle["omega"][:1],
                                                 coefficients=bundle["coefficients"][..., :1])
        wave = self.kernel.wavelength
        sample = self.kernel.medium.sample(wave.wavelength_nm)
        if not np.allclose(sample["absorption_per_m"], bundle["absorption"], rtol=RTOL, atol=0):
            raise ValueError("fallback RTE optics differ")
        evaluate = cone_point_evaluator(
            bundle, impact_m=rho, look=look, beta=beta, alpha=self.kernel.acceptance()["alpha"],
            wavelength_nm=wave.wavelength_nm, wavelength_weight_nm=wave.weight_nm, phase_index=sample["phase_index"],
            efficiency=self.kernel.detector.spectral_weight(wave.wavelength_nm),
            effective_area_m2=float(self.kernel.detector.effective_area_m2[0]), backend=self.backend)
        points = gauss_points(lo, hi, None if self.quadrature == "filon" else RULE.fixed_order)
        wall, cpu = perf_counter(), process_time()
        values = evaluate(points.u_m)
        kind = "full" if full else "charge"
        self.timings[kind + "_eval_wall_seconds"] += perf_counter() - wall
        self.timings[kind + "_eval_cpu_seconds"] += process_time() - cpu
        self.timings[kind + "_calls"] += 1
        self.timings[kind + "_points"] += len(points.u_m)
        spectrum = (points.weights_m[:, None] * values
                    * np.exp(-1j * points.u_m[:, None] * clock * bundle["omega"])).sum(0)
        return spectrum * density * np.exp(1j * closest * bundle["omega"])
