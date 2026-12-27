r"""The light of a primary muon at the optical modules (OMs).

Why
---
A muon of hundreds of metres lights many OMs. Integrating its steps one by
one at every OM costs a full transport per pair (piece, OM). The track tables
(:mod:`lighthit.muon.track_first_atlas`, :mod:`lighthit.muon.track_ge2_atlas`)
store the response of one straight piece of the medium and the receiver in
the frame of the piece, so the light of a long track at an OM is a sum of
differences of stored primitives. The tables hold the medium and the
receiver, not the event: a new event needs only its own geometry and light.
What a table does not cover is integrated directly.

Notation
--------
==============================  ======================  ================================================
symbol                          name in the code        meaning, unit
==============================  ======================  ================================================
:math:`t_{OM}`                  ``origins_ns``          time zero of the OM, ns
:math:`q_k`                     ``charge_orders_pe``    all-time charge of order :math:`k = 0, 1, \ge 2`,
                                                        pe
:math:`h_k`                     ``bins_orders_pe``      charge of order :math:`k` per time bin, pe
:math:`T`                       ``threshold_pe``        charge that switches an OM on, pe
:math:`m`                       ``selection_margin``    factor on the charge that selects the OMs for
                                                        time profiles
:math:`Q_{\rm budget}`          ``tail_budget_pe``      order-1 charge left out per OM, pe
:math:`S(\omega)`               ``spectra_pe``          spectrum of orders :math:`\ge 2` from the time
                                                        zero of the OM, pe
:math:`S^{abs}(\omega)`         ``spectrum_ge2_pe``     the same on the global clock, pe
==============================  ======================  ================================================

Method
------
1. **Source and direct light**. A connected polyline is fitted to the primary
   steps (:func:`lighthit.muon.primary_polyline.fit_primary_polyline`). Order 0
   is the direct ring of the original steps
   (:func:`lighthit.muon.event_source.direct_light`), unless the caller has it.
2. **Paths** (:func:`lighthit.muon.primary_paths.primary_paths`): at every OM
   the pieces are cut into intervals that a table holds and the rest. Order 1 of
   weak chords is left out within :math:`Q_{\rm budget}`.
3. **Order 1, charge** (:func:`lighthit.muon.primary_order1.order1_charge`) and
4. **orders** :math:`\ge 2` **, charge**
   (:func:`lighthit.muon.primary_ge2.ge2_charge`): differences of the stored
   primitives, corrections for :math:`\beta < 1`, direct integrals.
5. **Selection** (:func:`time_selection`): an OM gets time profiles when
   :math:`m \sum_k \max(q_k, 0) \ge T`.
6. **Time profiles** of the selected OMs
   (:func:`lighthit.muon.primary_order1.order1_profiles`,
   :func:`lighthit.muon.primary_ge2.ge2_spectra`). They replace the charge where
   the integral over time is more exact.
7. **Response** (:func:`primary_response`): time bins of orders :math:`\ge 2`, the active OMs,
   and the spectrum on the global clock,

   .. math::
       S^{abs}(\omega) = S(\omega)\, e^{i\omega t_{OM}},

   with the sign of :func:`lighthit.readout.inverse_bins`: a flash at
   :math:`t_0` has :math:`S = e^{i\omega t_0}`.

The measured cost and accuracy are in docs/muon-primary-transport.md ("Direct
rules", "Primary limits"); the place in the route is in docs/muon-route.md.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from .direct_ge2 import DirectGe2
from .direct_order1 import DirectOrder1
from .event_source import DirectLight, direct_light, event_clock
from .ge2_beta_response import TAIL_CELL_M
from .kernel_subset import subset_kernel
from .primary_ge2 import Ge2Spectra, Ge2Tables, ge2_bins, ge2_charge, ge2_spectra, slow_modes
from .primary_limits import LIMITS, PrimaryLimits
from .primary_order1 import Order1Profiles, Order1Tables, order1_charge, order1_profiles, slow_correction
from .primary_paths import FirstCoverage, MuonTrackRefused, first_coverage, primary_paths
from .primary_polyline import fit_primary_polyline
from .primary_record import ge2_record, order1_record, primary_record
from .step_time import timed
from .track_ge2_atlas import DiskTrackGe2Atlas, track_ge2_optics_match
from .track_pieces import PieceFrame, PieceIntervals, TrackPieces, piece_frame, split_source

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .first_charge_beta_atlas import FirstChargeBetaAtlas
    from .first_time_beta import FirstTimeBetaAtlas
    from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
    from .response_cubature import ResponseCubature
    from .track_first_atlas import TrackFirstAtlasStore

__all__ = ["DirectGe2", "FirstCoverage", "LIMITS", "MuonTrackRefused", "PieceFrame", "PieceIntervals",
           "PrimaryLimits", "UniversalPrimaryResult", "first_coverage", "piece_frame", "split_source",
           "subset_kernel", "transport_universal_primary"]


@dataclass(frozen=True)
class UniversalPrimaryResult:
    """Primary light on N OMs in B time bins, in order 0, 1, >=2.

    Charge (N, 3) and bins (N, B, 3) are in pe. Origins (N,) and relative
    edges (B+1,) are in ns. Active is the final threshold mask.
    ``time_computed`` is the mask of the OMs that have time profiles,
    ``omitted_order1_bound_pe`` (N,) the upper bound of the order-1 charge
    left out at each OM and ``near_field_oms`` the OMs whose inner ball
    :mod:`lighthit.near_field` must supply. Metadata holds the counts, the
    timings, the settings and the limits of validity. The optional spectrum
    (frequencies, N) is on the global clock, in pe.
    """
    charge_orders_pe: np.ndarray
    bins_orders_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray | None = None
    time_computed: np.ndarray | None = None
    omitted_order1_bound_pe: np.ndarray | None = None
    near_field_oms: tuple[int, ...] = ()


@timed(wall='elapsed_seconds', cpu='cpu_seconds')
def transport_universal_primary(
    kernel: TransportKernel, source: SpectralLightElements, first_store: TrackFirstAtlasStore,
    ge2_store: DiskTrackGe2Atlas, *, primary_uid: int = 0, tail_budget_pe: float = LIMITS.tail_pe,
    fallback_pack: str | Path | None = None, fallback_fold: str | Path | None = None,
    selection_margin: float = LIMITS.margin, time_origin_ns: np.ndarray | None = None,
    progress: Callable | None = None, batch_beta_charge: bool = True,
    beta_cell_m: float = TAIL_CELL_M, first_cubature: ResponseCubature | None = None,
    ge2_beta_atlas: Ge2ChargeBetaAtlas | None = None, first_beta_atlas: FirstChargeBetaAtlas | None = None,
    direct_ge2_quadrature: str = "fixed12", first_time_beta_atlas: FirstTimeBetaAtlas | None = None,
    skip_ballistic: bool = False, cone_line: bool = False,
) -> UniversalPrimaryResult:
    """Compute primary charges, then time bins on selected OMs only (steps 1 to 7).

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
        Receives ``("time selection", counts)`` after step 5.
    batch_beta_charge, beta_cell_m : bool, float
        Group slow pieces for stationary charge only, in cells of this
        length in m (``ge2_beta_response.TAIL_CELL_M``).
    first_cubature : ResponseCubature, optional
        Reduced spectral rule. Waveforms need separate validation.
    ge2_beta_atlas, first_beta_atlas, first_time_beta_atlas : optional
        Two charge corrections and the order-1 time anchors.
    direct_ge2_quadrature : str
        Quadrature of the direct order >=2 integrals: ``"fixed12"`` is a
        Gauss rule of ``RULE.fixed_order`` = 12 points per panel for each
        integral (relative error 3.3e-7 against 24 points); ``"filon"`` is
        the route batch of :meth:`DirectGe2.many`.
        Measured in ``docs/muon-primary-transport.md``, "Direct rules".
    skip_ballistic : bool
        The joint route supplies order 0 (the direct ring) externally at
        zero threshold; the order-0 charge is then zero here.
    cone_line : bool
        Order 1 outside the atlas comes from :mod:`lighthit.muon.cone_line`
        where that line applies. Used at zero threshold with
        ``first_time_beta_atlas``, as in the joint route.

    Returns
    -------
    UniversalPrimaryResult
        The three orders, charges, bins, absolute spectrum and work counts.

    Raises
    ------
    ValueError
        For an optical contract of an atlas that differs from the kernel, an
        invalid budget or margin, a missing primary UID, or ``skip_ballistic``
        with a nonzero threshold.

    Notes
    -----
    Stored beta = 1 and the reference clock apply only inside the cone and
    clock guards of docs/muon-primary-transport.md. Unsupported and failed
    reconstructions use direct transport. Selection uses this event alone.

    Example
    -------
    One 50 m piece and one OM, with stand-in atlases that answer 0.2 pe in
    order 1 and in order >=2 for every interval (and order 0 left to the
    joint route): the charges pass through unchanged,

    >>> kernel, muon, first_store, ge2_store = example_inputs()
    >>> result = transport_universal_primary(kernel, muon, first_store=first_store,
    ...                                      ge2_store=ge2_store, skip_ballistic=True)
    >>> result.charge_orders_pe.tolist(), result.active.tolist()
    ([[0.0, 0.2, 0.2]], [True])

    Order 0 cannot be omitted when it affects OM selection.

    >>> from dataclasses import replace
    >>> kernel.config = replace(kernel.config, threshold_pe=1.)
    >>> transport_universal_primary(kernel, muon, first_store=None, ge2_store=None,
    ...                             skip_ballistic=True)
    Traceback (most recent call last):
    ...
    ValueError: skip_ballistic requires an externally selected receiver set and threshold_pe=0
    """
    check_primary_call(kernel, budget_pe=tail_budget_pe, margin=selection_margin, skip_ballistic=skip_ballistic)
    check_primary_tables(kernel, ge2_store, first_store, first_beta_atlas, first_time_beta_atlas, ge2_beta_atlas)

    # 1. The fitted pieces scatter; the original steps give the direct light.
    steps = primary_steps(source, primary_uid)
    phase_index = kernel.medium.phase_index
    track = TrackPieces.of(fit_primary_polyline(steps, phase_indices=phase_index).elements, phase_index)
    origins_ns = event_clock(kernel, steps, time_origin_ns, group_index=float(kernel.medium.group_index.min()))
    direct = no_direct_light(kernel) if skip_ballistic else direct_light(kernel, steps, origins_ns)

    # 2. The intervals of every piece at every OM that a table holds, and the rest.
    order1_tables = Order1Tables(
        first_store, slow=slow_correction(track, first_beta_atlas), anchors=first_time_beta_atlas,
        direct=DirectOrder1(kernel, first_store, first_cubature))
    ge2_tables = Ge2Tables(
        ge2_store, slow=slow_modes(track, ge2_beta_atlas),
        direct=DirectGe2(kernel, fallback_pack, quadrature=direct_ge2_quadrature, folded=fallback_fold))
    paths = primary_paths(track, order1_tables.direct.full, first_store=first_store, ge2_store=ge2_store,
                          origins_ns=origins_ns, budget_pe=tail_budget_pe)

    # 3. All-time charge of order 1. At zero threshold every OM gets a profile, which gives the direct part.
    every_om_profiled = first_time_beta_atlas is not None and kernel.config.threshold_pe == 0
    order1 = order1_charge(paths, order1_tables, deferred=every_om_profiled)

    # 4. All-time charge of orders >=2.
    multiple = ge2_charge(paths, ge2_tables, track, origins_ns=origins_ns, compile_slow=batch_beta_charge,
                          cell_m=beta_cell_m)

    # 5. The OMs that get time profiles.
    compute = time_selection(np.column_stack((direct.charge_pe, order1.charge_pe, multiple.charge_pe)),
                             threshold_pe=kernel.config.threshold_pe, margin=selection_margin)
    if progress:
        progress('time selection', dict(computed=int(compute.sum()), oms=len(compute)))

    # 6. Time profiles and the charge that follows from them.
    profiles = order1_profiles(paths, order1_tables, order1, track=track, origins_ns=origins_ns, compute=compute,
                               cone_line=cone_line)
    spectra = ge2_spectra(paths, ge2_tables, multiple, compute=compute)

    # 7. Time bins, active OMs and the spectrum on the global clock.
    response = primary_response(kernel, direct, profiles, spectra, origins_ns=origins_ns,
                                omega_per_ns=ge2_store.omega_per_ns, compute=compute, omitted_pe=paths.omitted_pe,
                                near_field_oms=tuple(sorted(paths.near_oms)))
    response.metadata.update(
        primary_record(paths, charge_orders_pe=response.charge_orders_pe, active=response.active, compute=compute,
                       budget_pe=tail_budget_pe, margin=selection_margin, steps=len(steps), pieces=len(track),
                       first_beta=first_beta_atlas, ge2_beta=ge2_beta_atlas, order1=order1_tables, ge2=ge2_tables,
                       cubature_metadata=None if first_cubature is None else first_cubature.metadata),
        **order1_record(order1_tables, order1, profiles), **ge2_record(ge2_tables, multiple, spectra),
        timings=dict(ballistic_seconds=direct.metadata['seconds'], **paths.metadata, **order1.metadata,
                     **multiple.metadata, **profiles.metadata, **spectra.metadata))
    return response


def check_primary_call(kernel: TransportKernel, *, budget_pe: float, margin: float, skip_ballistic: bool) -> None:
    """Refuse an invalid budget or margin, and a missing order 0 that would affect the selection."""
    if not np.isfinite(budget_pe) or budget_pe < 0 or margin < 1:
        raise ValueError(f"tail budget must be finite and >= 0 pe, got {budget_pe}; "
                         f"selection margin must be >= 1, got {margin}")
    if skip_ballistic and kernel.config.threshold_pe != 0:
        raise ValueError("skip_ballistic requires an externally selected receiver set and threshold_pe=0")


def check_primary_tables(kernel: TransportKernel, ge2_store: DiskTrackGe2Atlas,
                         *order1_and_corrections: object) -> None:
    """Refuse tables made for other optics than those of the kernel; None stands for a table that was not given."""
    for table in order1_and_corrections:
        if table is not None:
            table.validate_kernel(kernel)
    if not track_ge2_optics_match(kernel, ge2_store.metadata):
        raise ValueError(">=2 optical contract of the atlas differs from the optics of the kernel")


def primary_steps(source: SpectralLightElements, uid: int) -> SpectralLightElements:
    """The steps of the particle ``uid``; only they enter the fit and the clock."""
    mask = source.uid == uid
    if not mask.any():
        raise ValueError(f"primary UID absent: no step with uid {uid} in the source")
    return source if mask.all() else source.subset(mask)


def no_direct_light(kernel: TransportKernel) -> DirectLight:
    """Zero order 0 of every OM, for a caller that adds it itself."""
    oms, bins = len(kernel.detector.positions_m), len(kernel.config.relative_time_edges_ns) - 1
    return DirectLight(np.zeros(oms), np.zeros((oms, bins)), metadata=dict(ring=None, seconds=0.))


def time_selection(charge_orders_pe: np.ndarray, *, threshold_pe: float, margin: float) -> np.ndarray:
    r"""OMs that get time profiles, :math:`m \sum_k \max(q_k, 0) \ge T` (step 5).

    A negative order cannot suppress another one, and the margin :math:`m`
    covers the change of the charge by the time profiles that follow.

    Example
    -------
    >>> charge_pe = np.array([[.5, .5, -.3], [.1, .1, .1]])
    >>> time_selection(charge_pe, threshold_pe=1., margin=1.).tolist()
    [True, False]
    """
    return np.maximum(charge_orders_pe, 0).sum(1) * margin >= threshold_pe


def primary_response(kernel: TransportKernel, direct: DirectLight, order1: Order1Profiles, ge2: Ge2Spectra, *,
                     origins_ns: np.ndarray, omega_per_ns: np.ndarray, compute: np.ndarray, omitted_pe: np.ndarray,
                     near_field_oms: tuple[int, ...]) -> UniversalPrimaryResult:
    """Orders 0, 1 and >=2 together, with the time bins of the spectrum and the active OMs (step 7).

    Parameters
    ----------
    kernel : TransportKernel
        Threshold, time edges and readout frequencies.
    direct, order1, ge2 : DirectLight, Order1Profiles, Ge2Spectra
        The light by order.
    origins_ns : (N,) array
        :math:`t_{OM}`, ns.
    omega_per_ns : (F,) array
        Frequencies of the spectra, rad/ns.
    compute : (N,) bool array
        OMs with time profiles.
    omitted_pe : (N,) array
        Bound of the order-1 charge left out, pe.
    near_field_oms : tuple of int
        OMs with a piece inside the inner radius of the tables.

    Returns
    -------
    UniversalPrimaryResult
    """
    charge_pe = np.column_stack((direct.charge_pe, order1.charge_pe, ge2.charge_pe))
    ge2_bins_pe = ge2_bins(kernel, ge2.spectra_pe, omega_per_ns=omega_per_ns, compute=compute)
    return UniversalPrimaryResult(
        charge_orders_pe=charge_pe, bins_orders_pe=np.stack((direct.bins_pe, order1.bins_pe, ge2_bins_pe), axis=-1),
        time_origin_ns=origins_ns, relative_time_edges_ns=np.asarray(kernel.config.relative_time_edges_ns),
        active=np.maximum(charge_pe, 0).sum(1) >= kernel.config.threshold_pe, metadata={},
        spectrum_ge2_pe=absolute_spectrum(ge2.spectra_pe, omega_per_ns, origins_ns), time_computed=compute,
        omitted_order1_bound_pe=omitted_pe, near_field_oms=near_field_oms)


def absolute_spectrum(spectra_pe: np.ndarray, omega_per_ns: np.ndarray, origins_ns: np.ndarray) -> np.ndarray:
    r""":math:`S^{abs}(\omega) = S(\omega)\,e^{i\omega t_{OM}}`, shape ``(F, N)`` (step 7).

    ``spectra_pe`` is ``(N, F)`` relative to the time origin of each OM.

    Example
    -------
    A flash at the origin of the OM, :math:`S = 1`, arrives at
    :math:`t_{OM} = 5` ns:

    >>> omega = np.array([0.0, 0.3])
    >>> absolute = absolute_spectrum(np.ones((1, 2), complex), omega, np.array([5.0]))
    >>> bool(np.allclose(absolute[:, 0], np.exp(1j * omega * 5.0)))
    True
    """
    return spectra_pe.T * np.exp(1j * omega_per_ns[:, None] * origins_ns[None, :])


def example_inputs() -> tuple:
    """Synthetic kernel, muon and stand-in atlases of the examples: every interval gives 0.2 pe.

    The muon is one 50 m piece of coefficient :math:`c_0 = 10^8` along
    :math:`z`, the OM sits at :math:`(10, 0, 25)` m. The stand-in order-1 and
    order >=2 atlases return 0.2 pe for the charge of every interval and a
    flat profile for the time.
    """
    from types import SimpleNamespace
    from .track_ge2_atlas import track_ge2_optics_metadata
    import lighthit as lh

    def efficiency(wavelength_nm):
        return np.full_like(wavelength_nm, 0.2)
    efficiency.wavelength_knots_nm = np.array([350., 610.])
    omega_per_ns = np.linspace(0, 1.2, 65)
    medium = lh.SpectralMedium(wavelength_nm=[350., 610.], absorption_per_m=[.05, .05], scattering_per_m=[0., 0.],
                               phase_index=[1.35, 1.35], group_index=[1.4, 1.4])
    detector = lh.DetectorArray(positions_m=[[10., 0., 25.]], orientations=[[0., 0., -1.]], effective_area_m2=.05,
                                angular_acceptance=lambda x: np.ones_like(x), spectral_efficiency=efficiency,
                                receiver_surface=lh.SphereSurface(.216))
    kernel = lh.TransportKernel(medium, detector, lh.KernelConfig(omega_per_ns=omega_per_ns, threshold_pe=0.))
    first_store = SimpleNamespace(
        radii_m=np.array([3., 300.]), x_edges=np.array([-8.5, 8.5]), metadata={'speed_m_per_ns': C_VACUUM_M_PER_NS},
        resident_bytes=0, time_row_loads=0, validate_kernel=lambda kernel: True,
        query_charge_many=lambda rho_m, **kw: np.full(len(rho_m), 0.2),
        query_many=lambda rho_m, edges_ns, **kw: (
            np.full(len(rho_m), 0.2), np.full((len(rho_m), len(edges_ns) - 1), 0.2 / (len(edges_ns) - 1)),
            np.ones(len(rho_m), bool)))
    ge2_store = SimpleNamespace(
        impact_nodes_m=np.array([3.01, 300.]), omega_per_ns=omega_per_ns, metadata=track_ge2_optics_metadata(kernel),
        resident_bytes=0, full_row_loads=0, query_supported_many=lambda rho, *a, **kw: np.ones(len(rho), bool),
        segment_charge_many=lambda impact_m, **kw: np.full(len(impact_m), 0.2),
        segment_many=lambda impact_m, **kw: np.tile(0.2 * np.exp(-omega_per_ns), (len(impact_m), 1)))
    muon = lh.SpectralLightElements(
        start_m=np.zeros((1, 3)), direction=np.array([[0., 0., 1.]]), length_m=np.array([50.]),
        coefficient0=np.array([1e8]), coefficient2=np.array([-1e8]), beta=np.ones(1), start_ns=np.zeros(1),
        end_ns=np.array([50 / C_VACUUM_M_PER_NS]), row_index=np.zeros(1, int), uid=np.zeros(1, int),
        cone_model='spectral')
    return kernel, muon, first_store, ge2_store
