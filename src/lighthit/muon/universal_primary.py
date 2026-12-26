r"""The light of a primary muon at the optical modules (OMs).

Why
---
A muon of hundreds of metres lights many OMs. Integrating its steps one by
one at every OM costs a full transport per pair (piece, OM). The atlases
(:mod:`lighthit.muon.track_first_atlas`, :mod:`lighthit.muon.track_ge2_atlas`)
store the response of one straight piece of the medium and the receiver in
the frame of the piece, so the light of a long track at an OM is a sum of
differences of stored primitives. This module cuts the track into straight
pieces, finds the part of each piece an atlas covers at each OM, adds the
atlas answers, and integrates directly only the rest. The atlases hold
the medium and the receiver, not the event: a new event needs only its own
geometry and light. The charge over the whole source selects the OMs that
get time profiles; the other OMs get a charge only.

The measured cost and accuracy of the pieces are in
``docs/muon-primary-transport.md`` ("Direct rules", "Primary limits").

Notation
--------
=========================  ===========================  ===============================================  ======
symbol                     name in the code             meaning                                          unit
=========================  ===========================  ===============================================  ======
:math:`\hat a,\ L`         ``direction``, ``length_m``  direction and length of a fitted piece           1, m
:math:`z,\ \rho`           ``z_m``, ``rho_m``           axial projection and impact of the OM            m
:math:`s`                  ``low_m``, ``high_m`` of     distance from the start of the piece; the        m
                           :class:`PieceIntervals`      endpoints :math:`s_l \le s_h` of an interval
:math:`u = z - s`          ``low_m``, ``high_m`` of     distance before the closest point (:math:`u>0`   m
                           ``_Pairs``                   before it); endpoints :math:`u_l \le u_h`
:math:`\alpha`             ``clock_ns_per_m``           clock :math:`(t_{end} - t_{start})/L`            ns/m
:math:`c_0'`               ``density``                  :math:`c_0/L`, with :math:`c_0` of               photons nm/m
                                                        ``coefficient0`` in photons nm
:math:`t_c`                ``closest_ns``               time at the closest approach, relative to the    ns
                                                        OM origin
:math:`\delta`             not stored (``1/beta - 1``)  change of the speed of a slow piece              1
:math:`h_0, h_1, h_2`      ``modes``                    charge of order :math:`\ge 2` as the series      pe
                                                        :math:`h_0 + h_1\delta + h_2\delta^2`
:math:`q_i,\ B_i`          ``bounds``                   order-1 charge and bound of interval :math:`i`   pe
:math:`\omega`             ``omega_per_ns``             angular frequency of the order :math:`\ge 2`     rad/ns
                                                        spectra
=========================  ===========================  ===============================================  ======

Method
------
1. **Source and direct ring**. Fit a connected polyline to the primary
   steps (:func:`lighthit.muon.primary_polyline.fit_primary_polyline`).
   Order 0 is the direct ring of the original steps
   (:func:`lighthit.direct_ring.direct_ring`) unless the joint muon
   already computed it and selected the OMs. The ring supplies the all-time
   order-0 charge for the selection and the arrival times on the same
   receiver clock as scattering.
2. **Geometry and support** (:func:`piece_frame`). For an OM at
   :math:`\vec r` and a piece from :math:`\vec r_0` along :math:`\hat a`,

   .. math::
       z = (\vec r - \vec r_0)\cdot\hat a, \qquad
       \rho = |\vec r - \vec r_0 - z\hat a|, \qquad
       u = z - s \in [z - L, z] .

   Order 1 is clipped to the tabulated :math:`u/\rho` and radii
   (:func:`_first_cut`). An open cone is required and
   :math:`\max_n|\arccos(1/(\beta n)) - \arccos(1/n)|\le` ``cone_rad``.
   Order :math:`\ge 2` intersects the finite radial shell
   :math:`r_{min}^2 \le \rho^2 + u^2 \le r_{max}^2`, that is

   .. math::
       u \in [-\sqrt{r_{max}^2 - \rho^2},\ -\sqrt{r_{min}^2 - \rho^2}]
       \cup [\sqrt{r_{min}^2 - \rho^2},\ \sqrt{r_{max}^2 - \rho^2}]

   (:func:`_radial_shell`), leaving the points inside :math:`r_{min}` to
   :mod:`lighthit.near_field`. The base row needs
   :math:`|1 - \beta|\le` ``beta_gap`` and a validated radius bracket. The
   closest-approach time is :math:`t_c = t_{start} + \alpha z - t_{OM}`.
3. **Atlas charge**. The charge of an interval is the difference of the
   primitives of the atlas at the two ends, times :math:`c_0'`. A slower
   physical cone (:func:`_physical`, derivation there) uses either the
   order-1 yield and shape correction or two modes of order
   :math:`\ge 2` in :math:`\delta = 1/\beta - 1`,
   :math:`h_0 + h_1\delta + h_2\delta^2` (:mod:`lighthit.muon.ge2_beta_response`).
   A negative or non-finite order-1 correction goes to direct integration.
   Finite signed RTE terms stay signed, including those of the beta
   expansion.
4. **Direct charge**. Integrate the remaining spectral cones, batching the
   slow order :math:`\ge 2` tails (:func:`~lighthit.muon.ge2_beta_response.transport_ge2_tail_batch`).
   For order 1 omit only a bounded tail (below). With the time anchors and
   threshold zero the time integral supplies the direct order-1 charge too.
5. **Selected times**. For the selected OMs the stored profile is shifted to
   match the piece clock at the midpoint of the interval,

   .. math::
       t_c' = t_c + (\alpha_{ref} - \alpha)\,\frac{u_l + u_h}{2}, \qquad
       \text{largest endpoint residual } |\alpha - \alpha_{ref}|\,\frac{u_h - u_l}{2}
       \le \text{RESIDUAL\_CLOCK\_NS},

   so that the clock :math:`t = t_c - \alpha u` of the piece agrees with the
   one of the row at the midpoint (:meth:`_Pairs.shift`). Failed clock or
   domain tests require the actual segment integral. Order 1 can interpolate
   between two beta anchors in :math:`1/\beta^2 - 1`. Order :math:`\ge 2`
   uses the actual cone and clock for the direct spectrum, by Gauss or Filon
   quadrature (:class:`DirectGe2`).
6. **Sum and readout**. Replace provisional charges where the time integral
   refines them, recompute the active mask and put the sampled spectrum on
   the global clock for the composition with secondaries,

   .. math::
       S^{abs}(\omega) = S(\omega)\, e^{i\omega t_{OM}},

   where :math:`t_{OM}` is the time origin of the OM (the sign follows
   :func:`lighthit.readout.inverse_bins`: a flash at :math:`t_0` has
   :math:`U = e^{i\omega t_0}`).

Omitted order 1
---------------
At node :math:`b` the finite-ray and infinite-line bounds of
:mod:`lighthit.muon.track_first_bounds` majorise the same nonnegative
segment response. Multiplication by positive spectral weights and summation
preserve either inequality. Their smaller total is still an upper bound
:math:`B_i`. Sorting by :math:`B_i` and dropping the longest prefix
:math:`D` within the budget therefore gives

.. math::
    0\le\sum_{i\in D}q_i\le\sum_{i\in D}B_i\le Q_{\rm budget}.

The same inequality bounds any time window of that positive response. It is
rigorous for the positive spectral quadrature under the glass acceptance
assumption of ``track_first_bounds``, in exact arithmetic. It does not
certify continuous wavelength integration, roundoff, atlas interpolation,
the finite RTE kernel or light beyond the outer radius.
See ``docs/muon-primary-transport.md``.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass, field
from itertools import repeat
from pathlib import Path
from time import perf_counter, process_time
from typing import Callable, Iterator, Sequence

import numpy as np
from scipy.interpolate import CubicSpline

from .._portable import RTOL
from ..basis_response import earliest_element_arrival
from ..constants import C_VACUUM_M_PER_NS
from ..direct_ring import direct_ring, require_ring
from ..prompt import PromptConfig, thread_count
from ..prompt_pencils import prompt_pool
from ..readout import inverse_bins
from ..sources import SpectralLightElements
from ..transport import TransportKernel
from . import first_time_beta, ge2_beta_response
from .cone_line import cone_line_order1, on_line
from .filon_ge2 import RULE, TrackIntegral, backward_ge2_filon_many, gauss_points
from .first_charge_beta_atlas import FirstChargeBetaAtlas
from .first_charge_only import first_scattering_charge_only
from .first_time_beta import PHYSICAL_RTOL, RESIDUAL_CLOCK_NS, FirstTimeBetaAtlas
from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
from .line_light import LineOptics
from .muon_integral import order1_integrals
from .optics_contract import primary_spectral_quadrature
from .primary_polyline import fit_primary_polyline
from .response_cubature import ResponseCubature
from .secondary_first import secondary_receivers
from .track_first_atlas import TrackFirstAtlasStore
from .track_first_bounds import combined_first_scattering_segment_bounds
from .track_ge2_atlas import DiskTrackGe2Atlas, track_ge2_optics_match


@dataclass(frozen=True)
class PrimaryLimits:
    """Limits of the queries (``docs/muon-primary-transport.md``, "Primary limits").

    Every field is a setting of a method, not a measured constant; the
    measurement that supports each value is named in its comment.
    """
    #: Largest change of the order-1 cone from beta = 1, rad: the atlas
    #: holds the cone of beta = 1. At 1e-6 rad the cut leaves out 0 of 35
    #: fitted chords at 1 TeV and 15 of 33 at 300 GeV (measured by
    #: ``scripts/shower_basis/probe_direct_ge2_backend.py INPUTS``, which logs
    #: the counts of both cuts; ``docs/muon-primary-transport.md``).
    cone_rad: float = 1e-6
    #: Largest speed change :math:`|1 - \beta|` for the order >= 2 base row,
    #: from the same measurement: it leaves out 0 and 2 of the chords.
    beta_gap: float = 1e-5
    #: Budget of the order-1 charge left out per OM, pe. The largest omitted
    #: bounds of the 1 TeV and 300 GeV samples were 3.98e-7 and 9.71e-7 pe,
    #: below it (the same command logs them; the bound against the direct
    #: order 1 is checked by ``scripts/check_primary_bounds.py``).
    tail_pe: float = 1e-6
    #: Factor on the nonnegative charge score that selects the OMs for time
    #: profiles. A score short of the final charge by the fraction
    #: :math:`1 - 1/\text{margin}` (4.76 % for 1.05) still reaches the
    #: threshold; the charge changes after the selection by the time refinements.
    #: A setting, not a measurement: the size of the refinements is logged per
    #: OM as ``q1_beta_selected_charge_refinement_pe`` in the metadata, and
    #: the margin is described in ``docs/muon-primary-transport.md``, "Primary limits".
    margin: float = 1.05
    #: Largest relative residual of the band fold over the degrees (the
    #: fold of the prepared pack, ``docs/computation.md``, "band fold"). A
    #: tolerance of the method: at 1e-3 the prepared fold gave a relative
    #: spectral error 2.481e-5 against all bands (``docs/muon-primary-transport.md``,
    #: "Direct rules", measured by the same probe script).
    fold_residual: float = 1e-3
    #: Agreement of the pack frequencies with the fold, rad/ns: at the
    #: precision of the pack (``docs/computation.md``, the band fold contract).
    frequency_atol_per_ns: float = 1e-12


LIMITS = PrimaryLimits()


@dataclass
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


@contextmanager
def _stopwatch(timings: dict, name: str, *, add: bool = False) -> Iterator[None]:
    """Record the wall and CPU seconds of a block as ``{name}_wall_seconds`` and ``{name}_cpu_seconds``.

    With ``add`` the seconds are added to the values already in ``timings``.

    Example
    -------
    >>> timings = {}
    >>> with _stopwatch(timings, "work"):
    ...     pass
    >>> sorted(timings)
    ['work_cpu_seconds', 'work_wall_seconds']
    """
    wall, cpu = perf_counter(), process_time()
    try:
        yield
    finally:
        for kind, seconds in (("wall", perf_counter() - wall), ("cpu", process_time() - cpu)):
            key = f"{name}_{kind}_seconds"
            timings[key] = timings.get(key, 0.) + seconds if add else seconds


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

    @contextmanager
    def timed(self, key: str, *, add: bool = False) -> Iterator[None]:
        """Record the wall time of a block in ``timings[key]`` (added to the old value if ``add``)."""
        start = perf_counter()
        try:
            yield
        finally:
            elapsed = perf_counter() - start
            self.timings[key] = self.timings.get(key, 0.) + elapsed if add else elapsed


def transport_universal_primary(
    kernel: TransportKernel, source: SpectralLightElements, first_store: TrackFirstAtlasStore,
    ge2_store: DiskTrackGe2Atlas, *, primary_uid: int = 0, tail_budget_pe: float = LIMITS.tail_pe,
    fallback_pack: str | Path | None = None, fallback_fold: str | Path | None = None,
    selection_margin: float = LIMITS.margin, time_origin_ns: np.ndarray | None = None,
    progress: Callable | None = None, batch_beta_charge: bool = True,
    beta_cell_m: float = ge2_beta_response.TAIL_CELL_M, first_cubature: ResponseCubature | None = None,
    ge2_beta_atlas: Ge2ChargeBetaAtlas | None = None, first_beta_atlas: FirstChargeBetaAtlas | None = None,
    direct_ge2_quadrature: str = "fixed12", first_time_beta_atlas: FirstTimeBetaAtlas | None = None,
    skip_ballistic: bool = False, cone_line: bool = False,
) -> UniversalPrimaryResult:
    """Compute primary charges, then time bins on selected OMs only (steps 1-6).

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

    >>> kernel, muon, first_store, ge2_store = _example_inputs()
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
    # 1. The original steps give the ring, their fitted chords the scattered light.
    requested = _Atlases(first=first_store, ge2=ge2_store, first_mode=first_beta_atlas,
                         ge2_modes=ge2_beta_atlas, time=first_time_beta_atlas)
    _validate(kernel, requested, budget_pe=tail_budget_pe, margin=selection_margin, skip_ring=skip_ballistic)
    primary = _primary_light(kernel, source, requested, uid=primary_uid, origins_ns=time_origin_ns,
                             progress=progress, skip=skip_ballistic)
    light, track = primary.light, primary.track

    # 2. For each OM project the pieces, then separate atlas intervals and tails.
    atlas = _needed_modes(requested, track)
    direct_order1 = _DirectFirst(kernel, first_store, first_cubature)
    direct_ge2 = DirectGe2(kernel, fallback_pack, quadrature=direct_ge2_quadrature, folded=fallback_fold)
    paths = _paths_at_receivers(track, atlas, light, kernel=direct_order1.full, budget_pe=tail_budget_pe)

    # 3. Accumulate the primitive differences and the available beta corrections.
    slow = _slow_tail(track, modes=atlas.ge2_modes, enabled=batch_beta_charge)
    order1 = _first_atlas_charge(paths, atlas, light, detector=kernel.detector)
    corrected = _multiple_atlas_charge(paths, atlas, light, track=track, slow=slow)

    # 4. Complete the all-time charge on the unsupported intervals.
    _direct_charge(light, paths, order1=order1, direct_order1=direct_order1, direct_ge2=direct_ge2,
                   slow=slow, corrected=corrected, track=track, cell_m=beta_cell_m, atlas=atlas)

    # 5. The charge selects receivers for time profiles and clock refinements.
    compute = _time_selection(light, kernel.config.threshold_pe, selection_margin)
    _first_profiles(paths, atlas, light, direct_order1=direct_order1, order1=order1, compute=compute,
                    pieces=track.pieces, cone_line=cone_line)
    _multiple_profiles(paths, atlas, light, direct=direct_ge2, compute=compute)

    # 6. Read out the sum on the OM clock and restore the global spectrum.
    _readout(light, compute, kernel=kernel, omega=ge2_store.omega_per_ns)
    return _result(light, paths, requested=requested, atlas=atlas, direct=direct_ge2, compute=compute,
                   steps=primary.steps, pieces=len(track.pieces), margin=selection_margin,
                   budget_pe=tail_budget_pe, cubature=first_cubature)


def _example_inputs() -> tuple:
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


def subset_kernel(kernel: TransportKernel, ids: Sequence[int] | np.ndarray) -> TransportKernel:
    """Restrict a shallow kernel copy to the specified OMs (the direct order-1 integrals of steps 4-5).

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
        raise ValueError(f"tail budget must be finite and >= 0 pe, got {budget_pe}; "
                         f"selection margin must be >= 1, got {margin}")
    if skip_ring and kernel.config.threshold_pe != 0:
        raise ValueError("skip_ballistic requires an externally selected receiver set and threshold_pe=0")
    for table in (atlas.first, atlas.time, atlas.first_mode, atlas.ge2_modes):
        if table is not None:
            table.validate_kernel(kernel)
    if not track_ge2_optics_match(kernel, atlas.ge2.metadata):
        raise ValueError(">=2 optical contract of the atlas differs from the optics of the kernel")


def _primary(source, uid):
    """The steps of particle ``uid``; only they enter the fit and the time origin."""
    mask = source.uid == uid
    if not mask.any():
        raise ValueError(f"primary UID absent: no step with uid {uid} in the source")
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
            raise ValueError(f"time origin must be a finite array of shape ({count},), got shape {origins_ns.shape}")
    edges = np.asarray(kernel.config.relative_time_edges_ns)
    return _Light(origins_ns=origins_ns, edges_ns=edges, charge=np.zeros((count, 3)),
                  bins=np.zeros((count, len(edges) - 1, 3)),
                  spectra=np.zeros((count, len(atlas.ge2.omega_per_ns)), complex), progress=progress, begin=begin, cpu=cpu)


def _ring(kernel, original, light, *, skip):
    """Order 0 is the direct ring of the full step geometry, unless it is already in the joint response."""
    with light.timed("ballistic_seconds"):
        if not skip:
            require_ring(kernel)
            light.charge[:, 0], light.bins[:, :, 0], _ = direct_ring(
                kernel, original, time_origin_ns=light.origins_ns, relative_edges_ns=light.edges_ns)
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
    r"""True for pieces of one particle at one speed: :math:`-c_2\beta^2 = c_0` (the beta modes need it).

    The Frank-Tamm yield of a charge-one particle is
    :math:`dN/dx \propto 1 - 1/(\beta^2 n^2) = c_0 + c_2/n^2` with
    :math:`c_0 = K` and :math:`c_2 = -K/\beta^2`, so
    :math:`-c_2\beta^2 = c_0` holds for one particle of speed :math:`\beta`
    and fails for merged or rescaled pieces. Compared with the relative
    tolerance :data:`~lighthit.muon.first_time_beta.PHYSICAL_RTOL`.
    """
    return np.isclose(-pieces.coefficient2 * pieces.beta**2, pieces.coefficient0, rtol=PHYSICAL_RTOL, atol=0.)


def _track_properties(pieces, phases):
    r"""OM-independent properties of each piece (step 2).

    .. math::
        \alpha = \frac{t_{end} - t_{start}}{L}, \quad c_0' = \frac{c_0}{L}, \quad
        \Delta\theta = \max_n\left|\arccos\frac{1}{\beta n} - \arccos\frac{1}{n}\right|,

    the clock, the density and the largest shift of the cone from
    :math:`\beta = 1` over the wavelength nodes (infinite if the cone is
    closed at any node), plus the flags ``physical`` (:func:`_physical`)
    and ``relativistic`` :math:`|1 - \beta| \le` ``beta_gap``.
    """
    product = pieces.beta[:, None] * phases[None, :]
    angles = np.arccos(np.clip(1 / product, -1, 1))
    change = np.max(abs(angles - np.arccos(1 / phases)[None, :]), axis=1)
    change[~np.all(product > 1, axis=1)] = np.inf
    return _Track(pieces=pieces, clock_ns_per_m=(pieces.end_ns - pieces.start_ns) / pieces.length_m,
                  density=pieces.coefficient0 / pieces.length_m, cone_rad=change, physical=_physical(pieces),
                  relativistic=abs(pieces.beta - 1) <= LIMITS.beta_gap)


def _needed_modes(atlas, track):
    """Read beta rows only if a piece needs the correction and lies above its speed floor."""
    first_mode, ge2_modes = atlas.first_mode, atlas.ge2_modes
    beta = track.pieces.beta
    if first_mode is not None:
        needs = ((beta >= first_mode.metadata["beta_min"]) & np.isfinite(track.cone_rad)
                 & (track.cone_rad > LIMITS.cone_rad))
        if not needs.any():
            first_mode = None
    if ge2_modes is not None:
        needs = ~track.relativistic & (beta >= ge2_modes.metadata["beta_min"]) & track.physical
        if not needs.any():
            ge2_modes = None
    return _Atlases(first=atlas.first, ge2=atlas.ge2, first_mode=first_mode, ge2_modes=ge2_modes, time=atlas.time)


@dataclass(frozen=True)
class PieceIntervals:
    """Intervals of pieces: piece indices and increasing endpoints in m.

    The endpoints are distances ``s`` from the start of the piece, or signed
    distances ``u = z - s`` in the frame of an OM, as the caller says.

    Attributes
    ----------
    index : (M,) int array
        Piece of each interval.
    low_m, high_m : (M,) arrays
        Endpoints, ``low_m <= high_m``.
    """
    index: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray

    def __len__(self) -> int:
        return len(self.index)

    @classmethod
    def from_rows(cls, rows: Sequence[tuple[int, float, float]]) -> PieceIntervals:
        """Intervals of the rows ``(piece, low, high)``.

        Example
        -------
        >>> len(PieceIntervals.from_rows([(0, 0.25, 0.75), (1, 0.0, 2.0)])), len(PieceIntervals.from_rows([]))
        (2, 0)
        """
        columns = list(zip(*rows)) if rows else ([], [], [])
        return cls.from_columns(columns)

    @classmethod
    def from_columns(cls, columns: Sequence) -> PieceIntervals:
        """Intervals of the three columns ``(piece, low, high)``."""
        return cls(np.asarray(columns[0], int), np.asarray(columns[1], float), np.asarray(columns[2], float))


def _ordered(*groups):
    """Concatenate the intervals of ``groups`` sorted by piece (stable).

    A stable sort keeps the two sides of each cut and the order of summation.
    """
    index = np.concatenate([part.index for part in groups])
    order = np.argsort(index, kind="stable")
    return PieceIntervals(index[order], np.concatenate([part.low_m for part in groups])[order],
                          np.concatenate([part.high_m for part in groups])[order])


def split_source(source: SpectralLightElements, parts: PieceIntervals) -> SpectralLightElements:
    r"""Cut uniform chords without changing either spectral density (steps 2-5).

    The piece :math:`i` cut to :math:`[s_1, s_2]` has length :math:`s_2 - s_1`,
    both coefficients multiplied by :math:`(s_2 - s_1)/L` and the times
    interpolated linearly at the new ends, :math:`t = t_{start} + (s/L)
    (t_{end} - t_{start})`, which keeps the emission clock
    :math:`\alpha` and the density :math:`c_0' = c_0/L`.

    Parameters
    ----------
    source : SpectralLightElements
        Fitted pieces.
    parts : PieceIntervals or sequence of (piece, low, high)
        Intervals of the pieces, in distances ``s`` in m from the piece
        start.

    Returns
    -------
    SpectralLightElements
        One element per interval, in the order of ``parts``.

    Example
    -------
    The half of a piece keeps half of each coefficient:

    >>> from lighthit.muon.primary_polyline import example_track
    >>> part = split_source(example_track(), PieceIntervals.from_rows([(0, 0.25, 0.75)]))
    >>> part.coefficient0.tolist(), part.coefficient2.tolist()
    ([0.5], [-0.5])
    """
    if not isinstance(parts, PieceIntervals):  # plain rows (piece, low, high)
        parts = PieceIntervals.from_rows(parts)
    index, low, high = parts.index, parts.low_m, parts.high_m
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
    r"""OM normal :math:`\hat n` in the right-handed basis of the piece (step 2).

    With :math:`\hat e_\rho` the unit transverse vector from the axis to the
    OM (zero if :math:`\rho = 0`) and :math:`\hat a` the axis, the basis is
    :math:`(\hat e_\rho,\ \hat a\times\hat e_\rho,\ \hat a)` and the result
    :math:`(\hat n\cdot\hat e_\rho,\ \hat n\cdot(\hat a\times\hat e_\rho),\
    \hat n\cdot\hat a)`, shape ``(N, 3)``.
    """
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

    def parts(self, rows: np.ndarray | slice) -> PieceIntervals:
        """Back to increasing distance along the piece, s = z - u."""
        return PieceIntervals(self.index[rows], self.z_m[rows] - self.high_m[rows],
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
        r"""Closest time :math:`t_c' = t_c + (\alpha_{ref} - \alpha)(u_l + u_h)/2` (step 5), ns.

        Matches the clock :math:`t_c - \alpha u` of the interval to that of the
        row, ``reference`` = :math:`\alpha_{ref}`, at the midpoint of the interval.
        """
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
    inside: PieceIntervals
    outside: PieceIntervals


def _first_cut(frame, pieces, store, *, cone_rad=None, mode=None):
    r"""Intersect :math:`[z - L, z]` with :math:`\rho` times the order-1 :math:`x` grid, then test radius and cone (step 2).

    ``inside`` holds the intervals in the atlas coordinate :math:`u` that the
    base atlas (or, with ``mode``, the beta mode) answers: :math:`\rho > 0`,
    :math:`\rho` in the radii of the table, a nonempty overlap and
    :math:`\Delta\theta \le` ``cone_rad``. ``outside`` holds the ends of the
    pieces that no table covers, and the whole of the pieces that are not
    usable, in distance :math:`s` from the start.
    """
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
    outside = _ordered(PieceIntervals(whole, np.zeros(len(whole)), length[whole]),
                       PieceIntervals(before, np.zeros(len(before)), (z - high)[before]),
                       PieceIntervals(after, (z - low)[after], length[after]))
    return _FirstCut(PieceIntervals(inside, low[inside], high[inside]), outside)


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


class MuonTrackRefused(ValueError):
    """A track the muon route cannot transport: its line runs through the centre of an OM.

    :class:`lighthit.EventTransport` takes such a muon through the shower route.
    """


def _radial_shell(frame, length, window_m, *, om, near_oms):
    r"""Intersect :math:`[z - L, z]` with :math:`r_{min}^2 \le \rho^2 + u^2 \le r_{max}^2` (step 2).

    The shell is :math:`u \in [-\sqrt{r_{max}^2 - \rho^2}, -\sqrt{r_{min}^2 -
    \rho^2}] \cup [\sqrt{r_{min}^2 - \rho^2}, \sqrt{r_{max}^2 - \rho^2}]`
    (one interval where :math:`\rho \ge r_{min}`). Only an overlap of the
    finite piece with the open inner ball counts as near (the OM is then
    recorded in ``near_oms``). A line passing near the OM far beyond the
    piece is harmless.

    A piece on the axis of the OM (:math:`\rho = 0`) cannot be tabulated at
    any :math:`u`. It raises :class:`MuonTrackRefused` when its interval :math:`[z - L, z]`
    meets :math:`[-r_{max}, r_{max}]`, that is when it comes within the outer
    radius of the OM, not only the inner ball; the near-field solver is
    separate (``docs/computation.md``, "Muon rules near an OM").

    Example
    -------
    One piece of length 10 m along the line of sight, :math:`z = 12` m, with
    the window :math:`r_{min} = 1`, :math:`r_{max} = 20` m. The axial piece
    :math:`u \in [2, 12]` is outside the inner ball but inside the outer one,
    and raises:

    >>> frame = PieceFrame(z_m=np.array([12.]), radial_m=np.zeros((1, 3)), rho_m=np.array([0.]))
    >>> _radial_shell(frame, np.array([10.]), (1., 20.), om=0, near_oms=set())
    Traceback (most recent call last):
    ...
    lighthit.muon.universal_primary.MuonTrackRefused: the muon track runs through the centre of OM 0, where the order >=2 tables of a track do not reach; use the shower route

    An axial piece ending beyond the outer radius, :math:`u \in [30, 40]`
    (z = 40), is not tabulated and does not raise:

    >>> frame = PieceFrame(z_m=np.array([40.]), radial_m=np.zeros((1, 3)), rho_m=np.array([0.]))
    >>> len(_radial_shell(frame, np.array([10.]), (1., 20.), om=0, near_oms=set()))
    0
    """
    low, high = window_m
    z, rho = frame.z_m, frame.rho_m
    axial = rho == 0
    if np.any(axial & (z >= -high) & (z - length <= high)):
        raise MuonTrackRefused(f"the muon track runs through the centre of OM {om}, where the order >=2 tables "
                               "of a track do not reach; use the shower route")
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
    return _ordered(PieceIntervals(plain, bottom[plain], top[plain]),
                    PieceIntervals(back, bottom[back], np.minimum(top, -inner)[back]),
                    PieceIntervals(ahead, np.maximum(bottom, inner)[ahead], top[ahead]))


def _omitted(bounds, budget_pe):
    r"""Mask of the longest increasing-bound prefix whose cumulative upper bound fits the budget.

    Sorting the bounds :math:`B_i` ascending, the pieces :math:`i \in D` with
    :math:`\sum_{i \in D} B_i \le Q_{budget}` (the prefix sums stay below
    the budget).

    Example
    -------
    Bounds 0.4, 0.1, 0.3 and budget 0.5: ascending 0.1, 0.3 (sum 0.4), then
    0.4 would give 0.8,

    >>> _omitted(np.array([0.4, 0.1, 0.3]), 0.5).tolist()
    [False, True, True]
    """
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
    """``mask`` restricted to the intervals whose radius and u brackets the atlas publishes (queried only inside ``mask``)."""
    mask = mask.copy()
    mask[mask] = store.query_supported_many(pairs.rho_m[mask], pairs.high_m[mask],
                                            pairs.low_m[mask], charge_only=charge_only)
    return mask


@dataclass(frozen=True)
class _OmittedTail:
    """Bound of the order-1 charge left out at one OM and the intervals still to integrate."""
    omitted_pe: float
    kept: SpectralLightElements | None


def _order1_tail(part, position, area_m2, *, kernel, budget_pe):
    """Bound the order 1 of the intervals outside the atlas and omit the longest prefix in budget.

    ``omitted_pe`` is the sum of the omitted bounds (pe); ``kept`` holds the
    intervals that remain, ``None`` if all are omitted (:func:`_omitted`).
    """
    bounds, _ = combined_first_scattering_segment_bounds(kernel, part, position, effective_area_m2=area_m2)
    omit = _omitted(bounds, budget_pe)
    return _OmittedTail(float(bounds[omit].sum()), None if omit.all() else part.subset(~omit))


def _paths_at_receivers(track, atlas, light, *, kernel, budget_pe):
    """Step 2. Geometry is vectorised over pieces, atlas queries over all receivers."""
    with light.timed("geometry_bounds_seconds"):
        window = atlas.ge2.metadata.get("radius_window_m", kernel.config.radial_range_m)
        detector = kernel.detector
        pieces = track.pieces
        order1_pairs, ge2_pairs, tails = [], [], []
        bounds_pe = np.zeros(len(light.origins_ns))
        near_oms = set()
        for om, position in enumerate(detector.positions_m):
            # z, rho of the OM in the frame of every piece; t_c = t_start + alpha z - t_OM
            frame = piece_frame(pieces, position)
            normal = _orientations(frame, pieces.direction, detector.orientations[om])
            closest = pieces.start_ns + frame.z_m * track.clock_ns_per_m - light.origins_ns[om]
            cut = _first_cut(frame, pieces, atlas.first, cone_rad=track.cone_rad)
            shell = _radial_shell(frame, pieces.length_m, window, om=om, near_oms=near_oms)
            order1_pairs.append(_pairs(track, frame, cut.inside, om=om, normal=normal, closest_ns=closest))
            ge2_pairs.append(_pairs(track, frame, shell, om=om, normal=normal, closest_ns=closest))
            if len(cut.outside):
                tail = _order1_tail(
                    split_source(pieces, cut.outside), position, float(detector.effective_area_m2[om]),
                    kernel=kernel, budget_pe=budget_pe)
                bounds_pe[om] = tail.omitted_pe
                if tail.kept is not None:
                    tails.append(_Segments(om, tail.kept))
        pairs = _join(ge2_pairs)
        radii = atlas.ge2.impact_nodes_m
        accepted = (radii[0] <= pairs.rho_m) & (pairs.rho_m <= radii[-1]) & track.relativistic[pairs.index]
        if accepted.any():
            accepted = _supported(atlas.ge2, pairs, accepted, charge_only=True)
        return _Paths(first=_join(order1_pairs), remainder=tails, multiple=pairs.take(accepted),
                      fallback=pairs.take(~accepted), bounds_pe=bounds_pe, near_oms=near_oms,
                      minimum_m=float(window[0]))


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
    order1 = _FirstCharge([], np.zeros(len(light.charge)))
    blocks = []
    with light.timed("q1_beta_partition_seconds"):
        if atlas.first_mode is None:
            order1.direct.extend(paths.remainder)
        else:
            blocks = _first_modes(paths.remainder, atlas, detector, direct=order1.direct)
    with light.timed("atlas_charge_seconds"):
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
            np.add.at(order1.outside_pe, pairs.om[valid], values[valid])
            # Append refused intervals after the geometrical remainders.
            offset = 0
            for segment, block in zip(paths.remainder, blocks):
                bad = ~valid[offset:offset + len(block)]
                offset += len(block)
                if bad.any():
                    order1.direct.append(_Segments(segment.om, split_source(segment.source, block.parts(bad))))
        light.counts.update(q1_beta_charge_pairs=accepted, q1_beta_failed_pairs=failed,
                            q1_direct_charge_oms=len(order1.direct))
    return order1


def _slow_tail(track, *, modes, enabled):
    """Mask of the pieces charged by the stationary batch: outside both the beta-one and the two-mode response."""
    slow = ~track.relativistic if enabled else np.zeros(len(track.pieces), bool)
    if modes is not None:
        slow &= ~track.physical | (track.pieces.beta < modes.metadata["beta_min"])
    return slow


def _multiple_charge(atlas, pairs):
    """Order >=2 charge of the intervals: difference of the primitives times :math:`c_0'`.

    The same difference is used for the screening and for the later replacement.

    The order >=2 atlas integrates along the flight, where ``s`` grows and
    ``u = z - s`` falls, so the start of an interval is ``u_high`` and its end
    ``u_low``. Its look is the OM normal reversed (:class:`_Pairs`; the same
    convention as :attr:`lighthit.prompt.PromptOMs.looks`).
    """
    if atlas.ge2_modes is None:
        return atlas.ge2.segment_charge_many(
            impact_m=pairs.rho_m, look=-pairs.normal, u_start_m=pairs.high_m, u_end_m=pairs.low_m,
            coefficient0_per_m=pairs.density)
    return atlas.ge2_modes.segment_charge_many(
        rho=pairs.rho_m, looks=-pairs.normal, a=pairs.high_m, b=pairs.low_m, beta=pairs.beta,
        coefficient0_per_m=pairs.density)  # a, b: start and end of the interval along the flight, u_high and u_low


def _multiple_atlas_charge(paths, atlas, light, *, track, slow):
    """Order >=2 charge: atlas differences, then the beta modes of the intervals the base row cannot answer.

    Order >=2 terms keep their sign: a truncated angular expansion can give
    small negative contributions, and they are summed as computed. Only
    non-finite beta-mode values fall back to direct integration. Charge
    coverage is recorded by (OM, piece), including split pieces.
    """
    rest = paths.fallback
    corrected = np.zeros(len(rest), bool)
    negative_charge_pe = np.zeros(len(light.charge))
    negative_count = failed = count = 0
    with light.timed("atlas_charge_seconds", add=True):
        if len(paths.multiple):
            np.add.at(light.charge[:, 2], paths.multiple.om, _multiple_charge(atlas, paths.multiple))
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
                np.add.at(negative_charge_pe, pairs.om[negative], abs(values[negative]))
                np.add.at(light.charge[:, 2], pairs.om[valid], values[valid])
                codes = rest.om * len(track.pieces) + rest.index
                charged = np.unique(codes[candidate][valid])
                corrected, count = np.isin(codes, charged), len(charged)
        light.counts.update(ge2_beta_charge_pairs=count, ge2_beta_negative_reconstructions=negative_count,
                            ge2_beta_negative_pair_mass_pe=negative_charge_pe.tolist(), ge2_beta_nonfinite_fallbacks=failed)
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

    @property
    def waveforms_validated(self):
        """True if the reduced rule may be used for time profiles."""
        return self.reduced is not None and bool(self.validation and self.validation.get("passed", False))

    def _groups(self, om, part, timed):
        """Use the reduced rule only for physical cones in its validated beta range."""
        if self.reduced is None or (timed and not self.waveforms_validated):
            yield _SegmentsAtOM(subset_kernel(self.full, [om]), part)
            return
        minimum = max(self.minimum, min(self.validation["betas"])) if timed else self.minimum
        eligible = (part.beta >= minimum) & _physical(part)
        for selected, kernel in ((eligible, self.reduced), (~eligible, self.full)):
            if selected.any():
                yield _SegmentsAtOM(subset_kernel(kernel, [om]), part.subset(selected))

    def charge(self, segment):
        """Stationary integral on the two disjoint wavelength-rule groups."""
        total = 0.
        for group in self._groups(segment.om, segment.source, False):
            charge, _ = first_scattering_charge_only(group.kernel, group.source, config=self.config)
            total += charge[0]
        return total

    def profile(self, om, part, light):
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


def _direct_charge(light, paths, *, order1, direct_order1, direct_ge2, slow, corrected, track, cell_m, atlas):
    """Step 4. Integrate only terms with no atlas charge or later joint integral.

    Only the stationary slow tail is batched. On a few selected receivers
    a direct segment integral avoids compiling all frequencies. A joint
    batch has threshold zero and the time pass already integrates the
    same order-1 charge, so those explicit pieces are deferred.
    """
    with light.timed("fallback_charge_seconds"):
        kernel = direct_ge2.kernel
        order1.deferred = atlas.time is not None and kernel.config.threshold_pe == 0
        if not order1.deferred:
            for i, segment in enumerate(order1.direct):
                charge = direct_order1.charge(segment)
                light.charge[segment.om, 1] += charge
                order1.outside_pe[segment.om] += charge
                light.report("q1 fallback", done=i + 1, total=len(order1.direct))
        rest = paths.fallback
        rows = np.flatnonzero(~slow[rest.index] & ~corrected)
        for i in rows:
            light.charge[rest.om[i], 2] += direct_ge2(**_arguments(rest.query(i)), full=False)[0].real
        metadata = None
        if slow.any():
            batch = ge2_beta_response.transport_ge2_tail_batch(
                kernel, track.pieces.subset(slow), direct_ge2.directory, cell_m=cell_m,
                time_origin_ns=light.origins_ns)
            light.charge[:, 2] += batch.charge_pe
            metadata = batch.metadata
        light.counts.update(ge2_direct_charge_pairs=len(rows), beta_charge_batch=metadata,
                            q1_charge_deferred_to_time=order1.deferred)


def _time_selection(light, threshold_pe, margin):
    """Mask of the OMs that get time profiles: ``margin * sum_k max(q_k, 0) >= threshold_pe``.

    The sum runs over the orders k = 0, 1, >=2 of the provisional charge. A
    negative order cannot suppress another, and the margin covers the
    charge change of the time refinements that follow.
    """
    score = np.maximum(light.charge, 0).sum(1)
    compute = score * margin >= threshold_pe
    light.report("time selection", active=int((score >= threshold_pe).sum()), computed=int(compute.sum()))
    return compute


@dataclass(frozen=True)
class _TailProfiles:
    """Work of the order-1 tail profiles: OMs integrated directly, pieces answered by the anchors, charge change per OM (pe)."""
    direct_oms: int
    cached_pieces: int
    charge_refinement_pe: np.ndarray
    line_oms: int


def _tail_profiles(paths, atlas, light, *, direct_order1, order1, compute, cone_line):
    """Order-1 time profiles of the tails outside the base atlas, on the selected OMs.

    The time anchors answer what they support; the leftover intervals are
    integrated directly or, with ``cone_line``, all at once by
    :func:`_cone_line_profiles`. The provisional charge of the tails of step 4
    (``order1.outside_pe``) is replaced by the time integral when it came
    from the beta mode, when time anchors answered part of the tail, or when
    the direct charge was deferred to this pass (``order1.deferred``). The
    replacement is recorded as ``charge_refinement_pe``. Otherwise step 4
    already integrated the same segments with the same rule and the charge
    is kept.
    """
    refinement = np.zeros(len(compute))
    direct_count = cached_count = 0
    detector = direct_order1.full.detector
    cone_line = cone_line and order1.deferred and direct_order1.waveforms_validated
    line_optics = LineOptics.of(direct_order1.reduced) if cone_line else None
    tracks = {}
    segments = [segment for segment in paths.remainder if compute[segment.om]]

    def anchored(segment) -> first_time_beta.TimePart:
        """What the time anchors answer of one tail."""
        om = segment.om
        return first_time_beta.supported_time_part(
            direct_order1.full, segment.source, position=detector.positions_m[om], normal=detector.orientations[om],
            origin=float(light.origins_ns[om]), edges=light.edges_ns, atlas=atlas.time)

    # every tail reads the anchors alone, in a compiled loop that releases the interpreter
    parts = prompt_pool(thread_count()).map(anchored, segments) if atlas.time is not None else repeat(None)
    for segment, answer in zip(segments, parts):
        om, part = segment.om, segment.source
        charge, bins = 0., np.zeros(len(light.edges_ns) - 1)
        cached = 0
        if answer is not None:
            charge, bins, leftover, cached = answer
            cached_count += cached
            part = split_source(part, PieceIntervals.from_columns(leftover)) if len(leftover[0]) else None
        if part is not None and cone_line:
            straight = _physical(part) & on_line(part, detector.positions_m[om], line_optics.tables["phase_index"])
            if straight.any():
                tracks[om] = part.subset(straight)
                part = None if straight.all() else part.subset(~straight)
        if part is not None:
            profile = direct_order1.profile(om, part, light)
            charge += profile.charge_pe
            bins += profile.bins_pe
            direct_count += 1
        replaces_provisional = atlas.first_mode is not None or cached or order1.deferred
        if replaces_provisional:
            refinement[om] = charge - order1.outside_pe[om]
            light.charge[om, 1] += refinement[om]
        light.bins[om, :, 1] += bins
    if tracks:
        oms = np.array(list(tracks))
        line = _cone_line_profiles(direct_order1.reduced, oms, list(tracks.values()), light=light,
                                   optics=line_optics)
        refinement[oms] += line.charge_pe
        light.charge[oms, 1] += line.charge_pe
        light.bins[oms, :, 1] += line.bins_pe
    return _TailProfiles(direct_count, cached_count, refinement, len(tracks))


def _cone_line_profiles(kernel, oms, tracks, *, light, optics):
    """Order 1 of the straight tails at many OMs, as one luminous line per OM."""
    receivers = secondary_receivers(kernel, oms, light.origins_ns[oms])
    return cone_line_order1(tracks, receivers, optics)


def _first_profiles(paths, atlas, light, *, direct_order1, order1, compute, pieces, cone_line):
    """Step 5a. First cover the tails by time anchors and direct integration, then the base rows."""
    light.profile_start = perf_counter()
    with light.timed("q1_direct_time_seconds"):
        tails = _tail_profiles(paths, atlas, light, direct_order1=direct_order1, order1=order1, compute=compute,
                               cone_line=cone_line)
    with light.timed("q1_atlas_time_seconds"):
        pairs = paths.first.take(compute[paths.first.om])
        light.counts.update(q1_fallback_time_oms=tails.direct_oms, q1_cone_line_oms=tails.line_oms,
                            q1_time_beta_cached_pieces=tails.cached_pieces,
                            q1_beta_selected_charge_refinement_pe=tails.charge_refinement_pe.tolist(),
                            q1_time_fallback_pairs=0)
        if len(pairs):
            _first_row_times(pairs, atlas, light, direct_order1=direct_order1, pieces=pieces)


def _first_row_times(pairs, atlas, light, *, direct_order1, pieces):
    r"""Order-1 time profiles of the base rows, with clocks aligned at the midpoint (step 5).

    The row clock is ``base`` = :math:`\alpha_{ref}` = :math:`1/v` of the table, or :math:`1/(\beta
    c)` with the beta anchors. A pair whose largest endpoint residual
    :math:`|\alpha - \alpha_{ref}|(u_h - u_l)/2` exceeds
    :data:`~lighthit.muon.first_time_beta.RESIDUAL_CLOCK_NS`, and a pair the
    table refuses, is integrated as an exact segment, one call per OM.
    """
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
            # Anchor clock alpha_ref = 1/(beta c) = ``reference``:
            # t_c' = t_c + (alpha_ref - alpha)(u_l + u_h)/2, written as
            # shift(base) + (alpha_ref - base)(u_l + u_h)/2 with base = 1/v of the table.
            shift += (reference[rows] - base) * (selected.low_m + selected.high_m) / 2
            charge, profiles[rows], accepted[rows] = atlas.time.query_many(
                rho_m=selected.rho_m, orientation=selected.normal, u_low_m=selected.low_m,
                u_high_m=selected.high_m, tau_edges_ns=light.edges_ns, shift_ns=shift, beta=selected.beta,
                coefficient0_per_m=selected.density)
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
        profile = direct_order1.profile(om, part, light)
        light.charge[om, 1] += profile.charge_pe - _first_charge(atlas.first, block).sum()
        light.bins[om, :, 1] += profile.bins_pe


def _arguments(query):
    """Named arguments of the single-piece integral in increasing u."""
    return dict(rho=query.rho_m, look=query.look, beta=query.beta, clock=query.clock_ns_per_m,
                lo=query.low_m, hi=query.high_m, density=query.density, closest=query.closest_ns)


def _multiple_profiles(paths, atlas, light, *, direct, compute):
    r"""Step 5b. Order :math:`\ge 2` spectra of the selected OMs.

    The atlas answers :math:`S(\omega)` for the intervals whose clock agrees
    with the row to :data:`~lighthit.muon.first_time_beta.RESIDUAL_CLOCK_NS`
    (:meth:`_Pairs.shift` gives the closest time); the other intervals
    ("guards") and the ordinary fallback pairs are integrated by
    :class:`DirectGe2`. A guard replaces the charge the atlas gave before:
    :math:`q \mathrel{+}= \mathrm{Re}\,S_{direct}(0) - q_{atlas}`.
    """
    with light.timed("ge2_atlas_time_seconds"):
        pairs = paths.multiple.take(compute[paths.multiple.om])
        cached = _atlas_spectra(pairs, atlas, light)
        guards = pairs.take(~cached)
        rest = paths.fallback.take(compute[paths.fallback.om])
        light.counts.update(ge2_time_fallback_pairs=len(guards), ge2_direct_time_pairs=len(rest))
        with _stopwatch(light.timings, "ge2_guard_direct"):
            previous = _multiple_charge(atlas, guards) if len(guards) else np.empty(0)
            pending = _direct_spectra(guards, direct, light, previous=previous)
    with light.timed("ge2_direct_time_seconds"):
        pending.extend(_direct_spectra(rest, direct, light))
    if pending:
        with _stopwatch(light.timings, "ge2_batch"):
            _batched_spectra(pending, guards=guards, rest=rest, direct=direct, light=light, previous=previous)


def _atlas_spectra(pairs, atlas, light):
    r"""Add the atlas spectra of the intervals whose clock matches the row; return their mask.

    An interval matches if :math:`|\alpha - \alpha_{ref}|(u_h - u_l)/2 \le` ``RESIDUAL_CLOCK_NS``
    and the atlas supports it.
    """
    reference = float(atlas.ge2.metadata["clock_ns_per_m"])
    usable = abs(pairs.clock_ns_per_m - reference) * (pairs.high_m - pairs.low_m) / 2 <= RESIDUAL_CLOCK_NS
    if usable.any():
        usable = _supported(atlas.ge2, pairs, usable, charge_only=False)
    light.timings.update(ge2_cached_query_wall_seconds=0., ge2_cached_query_cpu_seconds=0.)
    if usable.any():
        selected = pairs.take(usable)
        with _stopwatch(light.timings, "ge2_cached_query"):
            values = atlas.ge2.segment_many(
                impact_m=selected.rho_m, look=-selected.normal, u_start_m=selected.high_m,
                u_end_m=selected.low_m, closest_time_ns=selected.shift(reference),
                coefficient0_per_m=selected.density)
            np.add.at(light.spectra, selected.om, values)
    return usable


def _batched_spectra(pending, *, guards, rest, direct, light, previous):
    """Integrate the deferred Filon queries in one batch and add them (guards first, then ``rest``).

    Only the guards replace a previously accepted atlas charge:
    ``q += Re S(0) - previous`` where ``previous`` is known (not NaN).
    ``previous`` is NaN where the atlas gave no finite charge for the guard
    (:func:`_multiple_charge`), so there is no charge to replace; the spectrum
    is still added.
    """
    values = direct.many(pending)
    np.add.at(light.spectra, np.concatenate([guards.om, rest.om]), values)
    known = ~np.isnan(previous)
    np.add.at(light.charge[:, 2], guards.om[known], values[:len(guards), 0].real[known] - previous[known])


def _direct_spectra(pairs, direct, light, *, previous=None):
    """Spectra of ``pairs`` by the fixed Gauss rule, added to ``light`` in row order; or, for Filon, the queries for one batch.

    With ``previous`` (the atlas charges of the same pairs) the charge is
    replaced: ``q += Re S(0) - previous``.
    """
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
    with light.timed("ge2_readout_seconds"):
        grid = getattr(kernel.config, "readout_omega_per_ns", None)
        grid = omega if grid is None else np.asarray(grid)
        if compute.any():
            values = CubicSpline(omega, light.spectra[compute].T, axis=0)(grid)
            light.bins[compute, :, 2] = inverse_bins(grid, values, light.edges_ns)
        light.bins[~compute, :, 1:] = 0
    light.timings["atlas_time_and_fallback_seconds"] = perf_counter() - light.profile_start


def _active_mask(charge_orders_pe, threshold_pe):
    """OMs whose summed nonnegative charge over the three orders reaches the threshold."""
    return np.maximum(charge_orders_pe, 0).sum(1) >= threshold_pe


def _absolute_spectrum(spectra, omega_per_ns, origins_ns):
    r""":math:`S^{abs}(\omega) = S(\omega)\,e^{i\omega t_{OM}}`, shape ``(F, N)`` (step 6).

    ``spectra`` is ``(N, F)`` relative to the time origin of each OM.

    Example
    -------
    A flash at the origin of the OM, :math:`S = 1`, arrives at
    :math:`t_{OM} = 5` ns:

    >>> omega = np.array([0.0, 0.3])
    >>> absolute = _absolute_spectrum(np.ones((1, 2), complex), omega, np.array([5.0]))
    >>> bool(np.allclose(absolute[:, 0], np.exp(1j * omega * 5.0)))
    True
    """
    return spectra.T * np.exp(1j * omega_per_ns[:, None] * origins_ns[None, :])


def _metadata(light, paths, *, requested, atlas, direct, compute, active, steps, pieces, margin, budget_pe, cubature):
    """The record of the work: counts, timings, settings and the limits of the answer."""
    resident = sum(table.resident_bytes for table in
                   (requested.first, requested.ge2, requested.ge2_modes, requested.first_mode) if table is not None)
    return dict(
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


def _result(light, paths, *, requested, atlas, direct, compute, steps, pieces, margin, budget_pe, cubature):
    """Step 6. Report the refined charges and change from relative to absolute time."""
    active = _active_mask(light.charge, direct.kernel.config.threshold_pe)
    metadata = _metadata(light, paths, requested=requested, atlas=atlas, direct=direct, compute=compute,
                         active=active, steps=steps, pieces=pieces, margin=margin, budget_pe=budget_pe,
                         cubature=cubature)
    absolute = _absolute_spectrum(light.spectra, atlas.ge2.omega_per_ns, light.origins_ns)
    return UniversalPrimaryResult(charge_orders_pe=light.charge, bins_orders_pe=light.bins,
                                  time_origin_ns=light.origins_ns, relative_time_edges_ns=light.edges_ns,
                                  active=active, metadata=metadata, spectrum_ge2_pe=absolute,
                                  time_computed=compute, omitted_order1_bound_pe=paths.bounds_pe,
                                  near_field_oms=tuple(sorted(paths.near_oms)))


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
            raise ValueError(f"unknown direct quadrature {quadrature!r}; use 'fixed12' or 'filon'")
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
            with _stopwatch(self.timings, "load", add=True):
                store = Ge2KernelStore.load(self.directory)
                self.bundle = store.bundle(self.kernel, np.arange(len(self.kernel.config.omega_per_ns)))
                if not self.kernel.receiver_matches(self.bundle.get('receiver_contract') or {}):
                    raise ValueError('primary >=2 pack has another receiver boundary')
                self.charge_bundle = next((band for band in store.bundles.values()
                                           if len(band['omega']) == 1 and band['omega'][0] == 0), None)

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
        if not self.kernel.bundle_matches(prepared):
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
    def many(self, queries: Sequence[TrackIntegral]) -> np.ndarray:
        """Compute full spectra in bounded wavelength-plane batches (step 5).

        Parameters
        ----------
        queries : sequence of TrackIntegral
            Intervals with their cone, clock and density, as in ``backward_ge2_filon_many``.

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
        >>> query = TrackIntegral(rho_m=5., look=np.array([0., 0., 1.]), beta=1., clock_ns_per_m=4.,
        ...                       low_m=-3., high_m=0., density=1., closest_ns=0.)
        >>> direct.many([query]).shape
        (1, 3)
        """
        self._load_bundle()
        self._load_fold()
        with _stopwatch(self.timings, "full_batch", add=True):
            folded = [i for i, query in enumerate(queries) if self.foldable(query.beta)]
            if folded:
                values = np.zeros((len(queries), len(self.bundle["omega"])), complex)
                values[folded], work = backward_ge2_filon_many(
                    self.kernel, self.folded, [queries[i] for i in folded], allow_gauss=True,
                    spectral=self._node_bands())
                metadata = dict(folded_queries=len(folded), folded=work)
                rest = np.setdiff1d(np.arange(len(queries)), folded).tolist()
                if rest:
                    values[rest], metadata["full"] = backward_ge2_filon_many(
                        self.kernel, self.bundle, [queries[i] for i in rest], allow_gauss=True)
            else:
                values, metadata = backward_ge2_filon_many(self.kernel, self.bundle, queries, allow_gauss=True)
        self.timings["full_calls"] += len(queries)
        self.timings["full_batch_work"] = metadata
        return values

    def __call__(self, rho: float, look: np.ndarray, beta: float, clock: float, lo: float, hi: float,
                 density: float, closest: float, full: bool) -> np.ndarray:
        r"""Direct spectrum or charge of one interval (steps 4-5).

        .. math::
            S(\omega) = c_0'\, e^{i\omega t_c} \sum_k w_k\, g(u_k)\,
            e^{-i\omega\alpha u_k},

        with the Gauss points :math:`u_k` and weights :math:`w_k` of the
        interval :math:`[lo, hi]` (:func:`~lighthit.muon.filon_ge2.gauss_points`)
        and :math:`g(u)` the point evaluator of the cone at the actual
        :math:`\beta`; it includes the flight, so the extra phase is
        :math:`e^{i\omega(t_c - \alpha u)}`.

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
            Complex pe, :math:`S(\omega)` for all frequencies, or its
            zero-frequency value (the charge) alone.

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
        kind = "full" if full else "charge"
        with _stopwatch(self.timings, f"{kind}_eval", add=True):
            values = evaluate(points.u_m)
        self.timings[kind + "_calls"] += 1
        self.timings[kind + "_points"] += len(points.u_m)
        spectrum = (points.weights_m[:, None] * values
                    * np.exp(-1j * points.u_m[:, None] * clock * bundle["omega"])).sum(0)
        return spectrum * density * np.exp(1j * closest * bundle["omega"])
