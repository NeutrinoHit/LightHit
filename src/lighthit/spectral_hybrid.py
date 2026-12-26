r"""The hybrid route for spectral cones: order :math:`\ge 2` compiled and applied one wavelength band at a time.

Why
---
With spectral cones (``cone_model="spectral"``) the Cherenkov angle, the
threshold and the yield of a step depend on the wavelength, so the source of
order :math:`\ge 2` differs from band to band. The route compiles the basis
of each band of the kernel's wavelength quadrature separately and keeps the
memory of the source to one band (or a few fused bands) at a time. It is the
route of the slow pieces of a stopping muon (``muon/ge2_beta_response.py``,
with ``ShowerBasis(spectral_fusion=True)`` and ``near_points="exclude"``).
The combination of orders is that of :mod:`lighthit.hybrid_orders`.

Notation
--------
More symbols, for the bands and the combination of orders, are defined in
:mod:`lighthit.spectral_bands`, :mod:`lighthit.hybrid_orders` and
:mod:`lighthit.basis_response`.

==========================================  ===============================  =============
symbol                                      name in the code                 unit
==========================================  ===============================  =============
:math:`b`                                   wavelength band, ``band``        1
:math:`B`                                   number of bands                  1
:math:`J`                                   number of time bins              1
:math:`L`                                   ``setup.pieces``, pieces         1
:math:`d`                                   OM, ``receivers_m[d]``           1
:math:`D`                                   number of OMs                    1
:math:`p`                                   basis point of one band and      1
                                            piece (:math:`P` of them)
:math:`c`                                   channel of the real harmonics    1
                                            (:math:`C` of them)
:math:`W, W'`                               computed and readout             1
                                            frequencies
:math:`w_b`                                 ``setup.weight_nm[band]``        nm
:math:`\eta_b`                              ``setup.efficiency[band]``       1
:math:`S_d`                                 ``setup.area_m2[d]``             m\ :sup:`2`
:math:`A_{p,c}(\omega)`                     ``compiled.channels[p, c]``      photons/nm
:math:`Q_p`                                 source block of point :math:`p`  photons/nm
                                            (its channels :math:`A_{p,c}`)
:math:`K_b(\omega)`                         kernel of band :math:`b`         1/m\ :sup:`2`
                                            (fluence per photon)
:math:`n_p`                                 ``photons[p]``                   photons
:math:`r_{min}, r_{max}`                    ``r_min_m``, ``r_max_m``         m
:math:`\varepsilon`                         ``basis.apply_tolerance_pe``     pe
:math:`q^{(\ge 2)}_d`                       ``charge[d, ORDER_GE2]``         pe
:math:`N_d(\omega)`                         ``spectrum_pe[w, d]``            pe
:math:`G_{ji}`                              map from spectrum to bins        1
:math:`t_d`                                 ``origins.time_origin_ns[d]``    ns
==========================================  ===============================  =============

The units close the formulas of the Method:
:math:`w_b` [nm] :math:`\cdot Q_p` [photons/nm] :math:`\cdot K_b` [1/m\ :sup:`2`]
:math:`\cdot S_d` [m\ :sup:`2`] :math:`\cdot \eta_b` = photoelectrons.

Method
------
The light, kernels and basis of one band and the fused application of
several bands are those of :mod:`lighthit.spectral_bands`.
:func:`transport_spectral_hybrid`:

1. **Pieces and frames**: elements above threshold at the largest phase
   index (:func:`emitting_elements`), the pieces of
   :func:`lighthit.hybrid_orders.source_pieces`, the axis frame of each piece
   at that index, the radial window :math:`(r_{min}, r_{max})` and the
   shared setup of every band application (:func:`band_application`); all
   in :func:`route_source`.
2. **Charge pass** (:func:`zero_frequency_pass`): for every band and piece
   the basis at :math:`\omega = 0`, the radial window of every OM
   (:func:`lighthit.radial_tail.radial_window_counts`) and its order
   :math:`\ge 2` charge,

   .. math::
       q_d = w_b \eta_b S_d \sum_p Q_p \cdot K_b(0),

   added over the bands and the pieces (:func:`apply_band`).
3. **Far-light screen and readout origins**
   (:func:`lighthit.radial_tail.screen_radial_tail`,
   :func:`lighthit.hybrid_orders.readout_origins`).
4. **Orders 0 and 1** by the prompt, with :math:`q^{(\ge 2)} + \varepsilon`
   in its selection; when a threshold decision lies within
   :math:`\varepsilon` (:func:`threshold_is_ambiguous`) the first pass is
   discarded and the route is repeated with :math:`\varepsilon = 0`. Then the
   active OMs.
5. **Points of the spectrum** (:func:`full_point_selection`): the basis
   points within :math:`r_{max}` of an active OM.
6. **Spectrum pass** (:func:`full_frequency_pass`): the basis of every band
   and piece on those points at all frequencies, applied to the active OMs,

   .. math::
       N_d(\omega) = w_b \eta_b S_d \sum_p Q_p \cdot K_b(\omega),

   added over the bands and the pieces (:func:`apply_band`).
7. **Bins** (:func:`lighthit.hybrid_orders.ge2_bins`) and, with
   :math:`\varepsilon > 0`, the bound of the bins left out by the pair screen
   (:func:`pair_screen_bin_bound`), together in :func:`readout_bins`.

The pair screen of :func:`apply_band` omits the pairs whose contribution is
below a tolerance. The tolerance of the whole spectrum is :math:`\varepsilon`
per frequency; it is split equally over the :math:`L` pieces and the
:math:`B` bands, each application omitting at most
:math:`\varepsilon/(L B)` (:func:`pair_tolerance_pe`), so that the omitted
pairs of all applications add up to at most :math:`\varepsilon`, the value
:func:`pair_screen_bin_bound` assumes.

With ``ShowerBasis.spectral_fusion`` consecutive bands whose points coincide
are applied together (:func:`lighthit.spectral_bands.apply_band_group`).

Documentation: docs/muon-route.md, "One event" (the slow pieces of a
stopping muon); docs/shower-route.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING, Iterator, NamedTuple

import numpy as np

from .axial_source import AxisFrame
from .basis_response import response_two_fields
from .ge2_kernel_store import frequency_indices
from .hybrid_orders import (SourcePiece, active_modules, check_prompt_clock, ge2_bins,
                            prompt_metadata, readout_origins, source_pieces)
from .radial_tail import RadialWindowCounts, radial_window_counts, screen_radial_tail
from .readout import inverse_bins
from .spectral_bands import (BandApplication, BandSource, FusionCounts,
                             apply_band_group, band_bundle, band_field, compile_band,
                             consecutive_band_groups)

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .ge2_kernel_store import Ge2KernelStore
    from .hybrid_orders import ReadoutOrigins
    from .prompt import PromptConfig
    from .prompt_response import PromptTransportResponse
    from .shower_basis import ShowerBasis
    from .g4_source import LightElements
    from .sources import G4Shower, SpectralLightElements, SyntheticShower
    from .transport import HybridTransportResponse, TransportKernel

__all__ = ["FUSED_BANDS", "FUSED_BANDS_AXIAL", "N_ORDERS", "ORDER_0", "ORDER_1", "ORDER_GE2",
           "PROMPT_ORDERS", "SELECTION_SLACK_M", "BandLight", "BandSummary", "PassClocks",
           "PieceKey", "PointSetKey", "ReadoutBins", "RouteClocks", "RouteFrequencies",
           "RouteSettings", "RouteSource", "RouteTimings", "SpectrumPass", "Stopwatch",
           "ZeroFrequencyPass", "apply_band", "as_fusable", "assemble_response",
           "band_application", "band_summary", "charge_by_order", "compile_piece_band",
           "emitting_elements", "full_frequency_pass", "full_point_selection",
           "hybrid_components", "lit_band_pieces", "pair_screen_bin_bound",
           "pair_tolerance_pe", "radial_window", "route_metadata", "run_is_closed", "run_route",
           "spectrum_with_charge", "stencil_references", "threshold_is_ambiguous",
           "transport_spectral_hybrid", "zero_frequency_pass"]

#: Bands fused at most in the spectrum pass, which holds the source blocks
#: of a whole run at all frequencies: two for a piece with :math:`M > 0`;
#: nine for an axial :math:`m = 0` piece, whose blocks have one channel per
#: degree where :math:`M = 4` has up to nine, so that nine of its bands take
#: the memory of one band with :math:`M = 4`. They set memory and speed only:
#: fused bands equal separate bands to the rounding of the ``complex64``
#: blocks (``tests/test_hybrid_basis.py``). 2 keeps the
#: blocks of one run at twice the memory of one band. The charge of the slow
#: tail of a muon, the use of this module in the routes, needs no spectrum pass.
FUSED_BANDS = 2
FUSED_BANDS_AXIAL = 9

#: Slack, m, of the test :math:`r \le r_{max}` in :func:`full_point_selection`:
#: the apply rotates each pair to the frame of the point, whose round-off at
#: the window edge must not drop a point that the charge pass used. Round-off
#: of a rotation is a few units of :math:`2.2 \times 10^{-16}` of the
#: distance, about :math:`10^{-14}` m at 50 m; the slack is six orders of
#: magnitude larger. A point kept inside the slack is read at the end of the
#: table: its light, which falls no faster than :math:`e^{-\mu_t r}/r^2`, is off
#: by :math:`(\mu_t + 2/r)\cdot10^{-8}` m, below 1e-8 of itself.
SELECTION_SLACK_M = 1e-8

#: Columns of the order-resolved charge ``charge[d, order]``: the orders 0 and
#: 1 come from the prompt (:mod:`lighthit.prompt`), the order :math:`\ge 2`
#: from the basis of this module.
ORDER_0, ORDER_1, ORDER_GE2 = 0, 1, 2

#: Number of columns of ``charge[d, order]``.
N_ORDERS = ORDER_GE2 + 1

#: The columns of the orders 0 and 1 in ``charge``.
PROMPT_ORDERS = slice(ORDER_0, ORDER_GE2)


class PieceKey(NamedTuple):
    """Key of a band of a piece: the band :math:`b` and the label of the piece."""
    band: int
    label: str


class PointSetKey(NamedTuple):
    """Key of a set of points: the label of the piece and the number of its points.

    Bands of a piece with the same number of points have the same points, so
    they share one selection.
    """
    label: str
    n_points: int


class Stopwatch:
    """Wall time, s, accumulated over the ``with`` blocks it wraps.

    Attributes
    ----------
    seconds : float
        Sum of the durations of the finished blocks.

    Example
    -------
    >>> clock = Stopwatch()
    >>> with clock:
    ...     pass
    >>> clock.seconds >= 0.0
    True
    """

    def __init__(self) -> None:
        self.seconds = 0.0
        self._started = 0.0

    def __enter__(self) -> Stopwatch:
        self._started = perf_counter()
        return self

    def __exit__(self, *exception) -> None:
        self.seconds += perf_counter() - self._started


@dataclass
class PassClocks:
    """The two stopwatches of a pass: compiling the bases and applying them."""
    compile: Stopwatch = field(default_factory=Stopwatch)
    apply: Stopwatch = field(default_factory=Stopwatch)


@dataclass(frozen=True)
class BandSummary:
    """What one band of one piece compiled to (an entry of the metadata).

    Attributes
    ----------
    wavelength_nm : float
        Wavelength of the band, nm.
    name : str
        Label of the piece.
    elements : int
        Elements of the piece that emit in the band.
    cells : int
        Slices of the axis of the basis.
    azimuthal_degree : int
        :math:`M` of the piece.
    """
    wavelength_nm: float
    name: str
    elements: int
    cells: int
    azimuthal_degree: int


@dataclass(frozen=True)
class RouteTimings:
    """Wall time of the parts of one route call, s.

    Attributes
    ----------
    prepare_seconds : float
        The order :math:`\\ge 2` bundle of the store.
    prompt_seconds : float
        Orders 0 and 1.
    readout_seconds : float
        Step 7.
    elapsed_seconds : float
        The whole call.
    """
    prepare_seconds: float
    prompt_seconds: float
    readout_seconds: float
    elapsed_seconds: float


@dataclass
class ZeroFrequencyPass:
    r"""The result of the charge pass (step 2).

    Attributes
    ----------
    charge_pe : (D,) array
        :math:`q^{(\ge 2)}_d`, pe.
    points_used, points_far, points_near : (D,) int arrays
        Points in, beyond and below the radial window, summed over bands and
        pieces.
    tail_pe : (D,) array
        Far-light estimate, pe.
    points_used_by_band : dict[PieceKey, (D,) int array]
        The ``points_used`` counts of that band and piece.
    points_by_band : dict[PieceKey, (n, 3) array]
        The points of that band and piece, m.
    summaries : list of BandSummary
        Per band and piece.
    compile_seconds, apply_seconds : float
        Wall time, s.
    """
    charge_pe: np.ndarray
    points_used: np.ndarray
    points_far: np.ndarray
    points_near: np.ndarray
    tail_pe: np.ndarray
    points_used_by_band: dict[PieceKey, np.ndarray] = field(default_factory=dict)
    points_by_band: dict[PieceKey, np.ndarray] = field(default_factory=dict)
    summaries: list[BandSummary] = field(default_factory=list)
    compile_seconds: float = 0.0
    apply_seconds: float = 0.0

    @classmethod
    def empty(cls, n_oms: int) -> ZeroFrequencyPass:
        """The pass before any band: zero charge and zero counts for ``n_oms`` OMs."""
        return cls(charge_pe=np.zeros(n_oms), points_used=np.zeros(n_oms, np.int64),
                   points_far=np.zeros(n_oms, np.int64), points_near=np.zeros(n_oms, np.int64),
                   tail_pe=np.zeros(n_oms, float))


@dataclass(frozen=True)
class SpectrumPass:
    r"""The result of the spectrum pass (step 6).

    Attributes
    ----------
    spectrum_pe : (W, D) complex array
        :math:`N_d(\omega)`, pe; zero for inactive OMs.
    compile_seconds, apply_seconds : float
        Wall time, s.
    """
    spectrum_pe: np.ndarray
    compile_seconds: float
    apply_seconds: float


@dataclass(frozen=True)
class BandLight:
    """The light of one band of one piece (the source of one band application).

    Attributes
    ----------
    band : int
        Wavelength band :math:`b`.
    piece_index : int
        Position of the piece in the list of pieces (the frame and the
        reference of the piece are at the same position).
    piece : lighthit.hybrid_orders.SourcePiece
    wavelength_nm : float
    light : lighthit.sources.LightElements
        :func:`lighthit.spectral_bands.band_field` of the piece.
    """
    band: int
    piece_index: int
    piece: SourcePiece
    wavelength_nm: float
    light: LightElements

    @property
    def key(self) -> PieceKey:
        """The band and the label of the piece."""
        return PieceKey(self.band, self.piece.label)


@dataclass(frozen=True)
class RouteSettings:
    """The choices of the caller that the steps of the route only pass on.

    Attributes
    ----------
    representation : str
        ``"basis"`` or ``"cells"``.
    track_stencil_center : str
        ``"axis"`` or ``"centroid"``.
    near_points : str
        ``"raise"`` or ``"exclude"``.
    """
    representation: str
    track_stencil_center: str
    near_points: str


@dataclass(frozen=True)
class RouteFrequencies:
    """The frequencies of the route, rad/ns.

    Attributes
    ----------
    indices : (W,) int array
        Positions of the computed frequencies in ``kernel.config.omega_per_ns``.
    omega_per_ns : (W,) array
        Computed frequencies.
    output_omega_per_ns : (W',) array
        Frequencies of the readout: ``kernel.config.readout_omega_per_ns``, or
        the computed ones when it is None.
    """
    indices: np.ndarray
    omega_per_ns: np.ndarray
    output_omega_per_ns: np.ndarray


@dataclass
class RouteClocks:
    """The stopwatches of one route call (step 1 bundle, step 4 prompt, step 7 bins) and its start time."""
    prepare: Stopwatch = field(default_factory=Stopwatch)
    prompt: Stopwatch = field(default_factory=Stopwatch)
    readout: Stopwatch = field(default_factory=Stopwatch)
    began: float = field(default_factory=perf_counter)

    def timings(self) -> RouteTimings:
        """The times so far, the whole call ending now."""
        return RouteTimings(prepare_seconds=self.prepare.seconds,
                            prompt_seconds=self.prompt.seconds,
                            readout_seconds=self.readout.seconds,
                            elapsed_seconds=perf_counter() - self.began)


@dataclass(frozen=True)
class RouteSource:
    """The result of step 1: the source of the route and the setup of its band applications.

    Attributes
    ----------
    emitting : lighthit.sources.SpectralLightElements
        The elements above threshold at the largest phase index.
    pieces : list of lighthit.hybrid_orders.SourcePiece
    frames : list of lighthit.axial_source.AxisFrame
        One per piece, at the largest phase index.
    references : list
        Per piece the field of its centroid stencils, or None.
    radial_window_m : (float, float)
        :math:`(r_{min}, r_{max})`, m.
    setup : lighthit.spectral_bands.BandApplication
    """
    emitting: SpectralLightElements
    pieces: list[SourcePiece]
    frames: list[AxisFrame]
    references: list[LightElements | None]
    radial_window_m: tuple[float, float]
    setup: BandApplication


@dataclass(frozen=True)
class SpectrumInputs:
    """What the spectrum pass takes from the steps before it (the arguments of :func:`full_frequency_pass`)."""
    kernel: TransportKernel
    pieces: list[SourcePiece]
    frames: list[AxisFrame]
    references: list[LightElements | None]
    basis: ShowerBasis
    setup: BandApplication
    representation: str
    zero: ZeroFrequencyPass
    selection: dict[PointSetKey, np.ndarray]
    active: np.ndarray

    def selected_points(self, entry: BandLight) -> np.ndarray:
        """The mask of the points of the band ``entry`` that the spectrum is applied on."""
        zero_points = self.zero.points_by_band[entry.key]
        return self.selection[PointSetKey(entry.piece.label, len(zero_points))]


@dataclass(frozen=True)
class ReadoutBins:
    """The result of step 7.

    Attributes
    ----------
    components_pe : (D, J, 3) array
        Bins of every order, pe (:func:`hybrid_components`).
    bin_error_bound_pe : (J,) array
        Largest error of each bin from the pair screen, pe
        (:func:`pair_screen_bin_bound`); zero without the screen.
    """
    components_pe: np.ndarray
    bin_error_bound_pe: np.ndarray


# ---------------------------------------------------------------------------
# Pieces of the band applications shared by the two passes
# ---------------------------------------------------------------------------


def lit_band_pieces(kernel: TransportKernel, pieces: list[SourcePiece]) -> Iterator[BandLight]:
    """Every (band, piece) pair whose piece emits in the band, band by band.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    pieces : list of lighthit.hybrid_orders.SourcePiece

    Yields
    ------
    BandLight
        Pairs in which no element is above the threshold of the band are
        skipped.
    """
    wavelengths = kernel.wavelength.wavelength_nm
    phase_index = kernel.medium.sample(wavelengths)["phase_index"]
    for band, (wavelength, phase) in enumerate(zip(wavelengths, phase_index, strict=True)):
        for piece_index, piece in enumerate(pieces):
            light = band_field(piece.elements, float(wavelength), float(phase))
            if light is not None:
                yield BandLight(band=band, piece_index=piece_index, piece=piece,
                                wavelength_nm=float(wavelength), light=light)


def compile_piece_band(kernel: TransportKernel, entry: BandLight, *, frames: list[AxisFrame],
                       references: list[LightElements | None], basis: ShowerBasis, omega_per_ns: np.ndarray,
                       representation: str,
                       point_selection: np.ndarray | None = None) -> AxialSource:
    r"""The basis of one band of one piece at the frequencies ``omega_per_ns``.

    A call of :func:`lighthit.spectral_bands.compile_band` with the degree,
    the cell size and the frame the kernel and the piece set.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    entry : BandLight
    frames : list of lighthit.axial_source.AxisFrame
        One per piece.
    references : list
        Per piece the field of its centroid stencils, or None.
    basis : lighthit.shower_basis.ShowerBasis
    omega_per_ns : (W,) array
        rad/ns.
    representation : str
        ``"basis"`` or ``"cells"``.
    point_selection : (n,) bool array, optional
        Points to keep; all by default.

    Returns
    -------
    lighthit.axial_source.AxialSource
    """
    return compile_band(entry.light, entry.piece, frame=frames[entry.piece_index], basis=basis,
                        degree=int(kernel.config.source_degree), omega_per_ns=omega_per_ns,
                        representation=representation, lattice_cell_m=kernel.config.cell_m,
                        point_selection=point_selection,
                        geometry_reference=references[entry.piece_index])


def as_fusable(compiled: AxialSource) -> AxialSource:
    """``compiled`` with its channels contiguous in ``complex64``, the form band fusion needs."""
    return replace(compiled, channels=np.ascontiguousarray(compiled.channels, dtype=np.complex64))


def pair_tolerance_pe(*, tolerance_pe: float, pieces: int, bands: int) -> float:
    r"""The tolerance of one band application: :math:`\varepsilon\,(1/L)/B = \varepsilon/(L B)`, pe.

    The tolerance :math:`\varepsilon` of the spectrum is split equally over
    the :math:`L` pieces and the :math:`B` bands; the pairs omitted by the
    :math:`L B` applications add up to at most :math:`\varepsilon`.

    Parameters
    ----------
    tolerance_pe : float
        :math:`\varepsilon`, pe.
    pieces : int
        :math:`L`.
    bands : int
        :math:`B`.

    Returns
    -------
    float
        pe.

    Example
    -------
    >>> pair_tolerance_pe(tolerance_pe=0.06, pieces=2, bands=3)
    0.01
    """
    # the order of the divisions is kept: it fixes the last bit of the result
    return tolerance_pe * (1. / pieces) / bands


def apply_band(setup: BandApplication, compiled: AxialSource, *, band: int, reached: np.ndarray,
               tolerance_pe: float, frequencies: slice | None = None) -> np.ndarray:
    r"""The order :math:`\ge 2` response of the OMs ``reached`` to one band of one piece.

    .. math::
        N_d(\omega) = w_b \eta_b S_d \sum_p Q_p \cdot K_b(\omega),

    with :math:`K_b` the kernel of the bundle at band :math:`b` and
    :math:`Q_p` the source blocks of ``compiled``
    (:func:`lighthit.basis_response.response_two_fields`, with the second
    field at zero). Pairs of a point and an OM that add less than
    ``tolerance_pe`` are omitted.

    Parameters
    ----------
    setup : BandApplication
    compiled : lighthit.axial_source.AxialSource
        :func:`compile_piece_band`.
    band : int
        :math:`b`.
    reached : (D',) int array
        Indices of the OMs to apply to.
    tolerance_pe : float
        Pairs adding less than this are omitted (:func:`pair_tolerance_pe`), pe.
    frequencies : slice, optional
        Frequencies to compute; all of ``setup.omega_per_ns`` by default.

    Returns
    -------
    (W, D') complex array
        :math:`N_d(\omega)`, pe.
    """
    out_scale = (setup.weight_nm[band] * setup.efficiency[band] * setup.area_m2[reached])[None, :]
    return response_two_fields(
        band_bundle(setup.bundle, band), compiled, compiled, receivers_m=setup.receivers_m[reached],
        look_directions=setup.look_directions[reached], alpha=setup.alpha,
        first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=out_scale,
        frequencies=frequencies, radial_window_m=setup.radial_window_m,
        absolute_tolerance_pe=tolerance_pe)


# ---------------------------------------------------------------------------
# Step 1: the source, the window and the setup of the band applications
# ---------------------------------------------------------------------------


def emitting_elements(elements: SpectralLightElements, max_phase: float) -> SpectralLightElements:
    r"""The elements that emit at the largest phase index: :math:`\beta\, n_{max} > 1`.

    An element below the Cherenkov threshold at the largest phase index of
    the wavelength range emits in no band and is dropped.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    max_phase : float
        :math:`n_{max}`, the largest phase index of the wavelength quadrature.

    Returns
    -------
    lighthit.sources.SpectralLightElements
        ``elements`` itself when all emit.

    Raises
    ------
    ValueError
        When no element is above threshold.

    Example
    -------
    A source at :math:`\beta = 0.7` is below threshold for :math:`n = 1.35`,
    since :math:`0.7 \times 1.35 = 0.945`:

    >>> from lighthit.sources import CherenkovTrack
    >>> slow = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=0.7).to_elements(step_m=0.5)
    >>> emitting_elements(slow, 1.35)
    Traceback (most recent call last):
    ...
    ValueError: source is below Cherenkov threshold over the wavelength range
    """
    above_threshold = elements.beta * max_phase > 1
    if not np.any(above_threshold):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    return elements if np.all(above_threshold) else elements.subset(above_threshold)


def check_route_settings(basis: ShowerBasis, settings: RouteSettings) -> None:
    """Raise ``ValueError`` when ``basis.track_uid`` is used with another representation than ``"basis"``."""
    if basis.track_uid is not None and settings.representation != "basis":
        raise ValueError("track_uid is supported only by the shower basis")


def stencil_references(pieces: list[SourcePiece], *, basis: ShowerBasis, max_phase: float,
                       track_stencil_center: str) -> list[LightElements | None]:
    """Per piece the field of its centroid stencils, or None.

    Only the piece that is the straight track ``basis.track_uid``, and only
    with ``track_stencil_center="centroid"``, has a reference.

    Parameters
    ----------
    pieces : list of lighthit.hybrid_orders.SourcePiece
    basis : lighthit.shower_basis.ShowerBasis
    max_phase : float
        Largest phase index, at which the reference field is taken.
    track_stencil_center : str
        ``"axis"`` or ``"centroid"``.

    Returns
    -------
    list of lighthit.g4_source.LightElements or None
        One entry per piece.
    """
    centroid = track_stencil_center == "centroid" and basis.track_uid is not None
    return [piece.elements.field(0, phase_index=max_phase)
            if centroid and np.all(piece.elements.uid == basis.track_uid) else None
            for piece in pieces]


def radial_window(kernel: TransportKernel, basis: ShowerBasis) -> tuple[float, float]:
    r"""The radial window :math:`(r_{min}, r_{max})` of the route, m.

    :math:`r_{min}` is the first radius of the tables; :math:`r_{max}` is
    ``basis.radial_high_m`` or, without it, the last radius of the tables.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    basis : lighthit.shower_basis.ShowerBasis

    Returns
    -------
    (float, float)
        :math:`(r_{min}, r_{max})`, m.

    Raises
    ------
    ValueError
        Unless :math:`r_{min} < r_{max} \le` the last radius of the tables.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.shower_basis import ShowerBasis
    >>> radial_window(example_ge2_kernel(), ShowerBasis(radial_high_m=15.0))
    (2.0, 15.0)
    """
    r_min_m, cache_r_max_m = kernel.config.radial_range_m
    r_max_m = cache_r_max_m if basis.radial_high_m is None else basis.radial_high_m
    if not r_min_m < r_max_m <= cache_r_max_m:
        raise ValueError("basis radial_high_m must lie inside the kernel radial range")
    return r_min_m, r_max_m


def band_application(kernel: TransportKernel, *, bundle: dict, zero_bundle: dict | None,
                     omega_per_ns: np.ndarray, radial_window_m: tuple[float, float],
                     tolerance_pe: float, pieces: int) -> BandApplication:
    r"""What every band application of the route shares: bundle, detector, window.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    bundle : dict
        The order :math:`\ge 2` bundle at the computed frequencies
        (:meth:`lighthit.ge2_kernel_store.Ge2KernelStore.bundle`).
    zero_bundle : dict or None
        The bundle stored at :math:`\omega = 0` alone; ``bundle`` when None.
    omega_per_ns : (W,) array
        Computed frequencies, rad/ns.
    radial_window_m : (float, float)
        :math:`(r_{min}, r_{max})`, m.
    tolerance_pe : float
        :math:`\varepsilon`, pe.
    pieces : int
        :math:`L`.

    Returns
    -------
    lighthit.spectral_bands.BandApplication
    """
    detector = kernel.detector
    return BandApplication(
        bundle=bundle, zero_bundle=bundle if zero_bundle is None else zero_bundle,
        omega_per_ns=omega_per_ns, receivers_m=np.asarray(detector.positions_m, float),
        look_directions=np.ascontiguousarray(-detector.orientations, float),
        alpha=np.ascontiguousarray(kernel.acceptance()["alpha"], float),
        area_m2=np.asarray(detector.effective_area_m2, float),
        weight_nm=kernel.wavelength.weight_nm,
        efficiency=np.asarray(detector.spectral_weight(kernel.wavelength.wavelength_nm), float),
        radial_window_m=radial_window_m, tolerance_pe=tolerance_pe, pieces=pieces)


def route_frequencies(kernel: TransportKernel, frequency_nodes: int) -> RouteFrequencies:
    """The ``frequency_nodes`` computed frequencies spread evenly over those of the kernel, and the readout ones."""
    indices = frequency_indices(kernel.config.omega_per_ns, frequency_nodes)
    omega = kernel.config.omega_per_ns[indices]
    output_omega = (kernel.config.readout_omega_per_ns
                    if kernel.config.readout_omega_per_ns is not None else omega)
    return RouteFrequencies(indices=indices, omega_per_ns=omega, output_omega_per_ns=output_omega)


def fastest_group_index(kernel: TransportKernel) -> float:
    """The smallest group index :math:`n_g` of the wavelength quadrature: the fastest flight, which sets the readout origins."""
    return float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)["group_index"]))


def route_source(kernel: TransportKernel, elements: SpectralLightElements, *, basis: ShowerBasis,
                 settings: RouteSettings, store: Ge2KernelStore, frequencies: RouteFrequencies,
                 clocks: RouteClocks) -> RouteSource:
    """Step 1: the elements above threshold, the pieces and their frames, the radial window and the setup of the band applications.

    The time of building the bundle is added to ``clocks.prepare``.
    """
    max_phase = float(np.max(kernel.medium.sample(kernel.wavelength.wavelength_nm)["phase_index"]))
    emitting = emitting_elements(elements, max_phase)
    check_route_settings(basis, settings)
    pieces = source_pieces(emitting, basis, azimuthal_degree=int(kernel.config.azimuthal_degree))
    frames = [AxisFrame.of(piece.elements.field(0, phase_index=max_phase)) for piece in pieces]
    references = stencil_references(pieces, basis=basis, max_phase=max_phase,
                                    track_stencil_center=settings.track_stencil_center)
    window_m = radial_window(kernel, basis)
    with clocks.prepare:
        bundle = store.bundle(kernel, frequencies.indices)
    setup = band_application(kernel, bundle=bundle,
                             zero_bundle=store.find(kernel, frequencies.indices[:1]),
                             omega_per_ns=frequencies.omega_per_ns, radial_window_m=window_m,
                             tolerance_pe=basis.apply_tolerance_pe, pieces=len(pieces))
    return RouteSource(emitting=emitting, pieces=pieces, frames=frames, references=references,
                       radial_window_m=window_m, setup=setup)


# ---------------------------------------------------------------------------
# Step 2: charge pass
# ---------------------------------------------------------------------------


def zero_frequency_pass(kernel: TransportKernel, pieces: list[SourcePiece], *, frames: list[AxisFrame],
                        references: list[LightElements | None], basis: ShowerBasis, setup: BandApplication,
                        counts: FusionCounts, representation: str,
                        near_points: str) -> ZeroFrequencyPass:
    r"""Step 2: the basis at :math:`\omega = 0`, the radial windows and the order :math:`\ge 2` charge, band by band.

    The photons of a point for the window counts are
    :math:`n_p = \sqrt{4\pi}\, \max_c |A_{p,c}(0)|\, w_b` (:func:`point_photons`),
    attenuated with the absorption of band :math:`b` alone: scattered photons
    stay in the far light, so absorption gives an upper bound of the tail
    (:func:`add_window_counts`). With ``basis.spectral_fusion`` the bands of
    each piece are applied after all are compiled, in runs of consecutive
    bands with equal points (:func:`consecutive_band_groups`); otherwise
    each band at once (:func:`apply_band`).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    pieces : list of lighthit.hybrid_orders.SourcePiece
    frames : list of lighthit.axial_source.AxisFrame
        One per piece.
    references : list
        Per piece the field of its centroid stencils, or None.
    basis : lighthit.shower_basis.ShowerBasis
    setup : BandApplication
        The shared data of the applications; the charge is at
        ``setup.omega_per_ns[0]``, which must be 0.
    counts : FusionCounts
        Filled in place: the points the fused applications share and the
        points they apply separately.
    representation : str
        ``"basis"`` or ``"cells"``.
    near_points : str
        ``"raise"`` refuses points closer than :math:`r_{min}`.

    Returns
    -------
    ZeroFrequencyPass

    Notes
    -----
    A point closer to an OM than :math:`r_{min}` (below the radial range of
    the tables) with ``near_points="raise"`` raises ``ValueError`` as soon as
    its band and piece are counted; with ``"exclude"`` it is left out of the
    charge and counted in ``points_near``.

    Example
    -------
    A 2 m track of spectral cones in four elements of 0.5 m, one OM 10 m away
    (:func:`lighthit.ge2_kernel_store.example_ge2_kernel`): the 11 basis
    points of each band lie in the radial window (2 to 20 m) of the OM (the
    number 11 is the number of axis slices that the basis compiled for the
    band, read off by running this example). The charge is 0.0525 pe. It
    is proportional to :math:`S_d`: doubling ``area_m2`` doubles it
    (the last line); at :math:`\omega = 0` it equals the spectrum of
    :func:`full_frequency_pass` (the example there).

    >>> from dataclasses import replace
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.hybrid_orders import source_pieces
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> kernel = example_ge2_kernel()
    >>> oms = kernel.detector
    >>> bundle = kernel.ge2_kernel_store().bundle(kernel, [0, 1, 2])
    >>> steps = replace(CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5),
    ...                 cone_model="spectral")
    >>> basis = ShowerBasis(radial_high_m=20.0)
    >>> pieces = source_pieces(steps, basis, azimuthal_degree=0)
    >>> frames = [AxisFrame.of(piece.elements.field(0, phase_index=1.35)) for piece in pieces]
    >>> setup = BandApplication(
    ...     bundle=bundle, zero_bundle=bundle, omega_per_ns=kernel.config.omega_per_ns,
    ...     receivers_m=oms.positions_m, look_directions=-oms.orientations,
    ...     alpha=kernel.acceptance()["alpha"], area_m2=np.full(1, 0.15),
    ...     weight_nm=kernel.wavelength.weight_nm, efficiency=np.full(2, 0.25),
    ...     radial_window_m=(2.0, 20.0), tolerance_pe=0.0, pieces=len(pieces))
    >>> zero = zero_frequency_pass(kernel, pieces, frames=frames, references=[None], basis=basis,
    ...                            setup=setup, counts=FusionCounts(), representation="basis",
    ...                            near_points="raise")
    >>> zero.points_used_by_band[(0, "whole source")].tolist(), round(float(zero.charge_pe[0]), 4)
    ([11], 0.0525)
    >>> double = zero_frequency_pass(kernel, pieces, frames=frames, references=[None], basis=basis,
    ...                              setup=replace(setup, area_m2=np.full(1, 0.30)),
    ...                              counts=FusionCounts(), representation="basis",
    ...                              near_points="raise")
    >>> bool(np.isclose(double.charge_pe[0], 2 * zero.charge_pe[0], rtol=1e-12))
    True
    """
    wavelengths = kernel.wavelength.wavelength_nm
    absorption_per_m = kernel.medium.sample(wavelengths)["absorption_per_m"]
    result = ZeroFrequencyPass.empty(len(setup.receivers_m))
    tolerance_pe = pair_tolerance_pe(tolerance_pe=basis.apply_tolerance_pe, pieces=setup.pieces,
                                     bands=len(wavelengths))
    clocks = PassClocks()
    fused = {piece.label: [] for piece in pieces}
    for entry in lit_band_pieces(kernel, pieces):
        with clocks.compile:
            compiled = compile_piece_band(kernel, entry, frames=frames, references=references,
                                          basis=basis, omega_per_ns=setup.omega_per_ns[:1],
                                          representation=representation)
        window = add_window_counts(
            result, kernel, entry, compiled, setup=setup,
            absorption_per_m=float(absorption_per_m[entry.band]), near_points=near_points)
        result.summaries.append(band_summary(entry, compiled))
        if basis.spectral_fusion:
            fused[entry.piece.label].append(
                BandSource(band=entry.band, source=as_fusable(compiled), used=window.used))
        else:
            with clocks.apply:
                add_charge_of_band(result, setup, compiled, band=entry.band, window=window,
                                   tolerance_pe=tolerance_pe)
    with clocks.apply:
        add_charge_of_fused_bands(result, setup, fused, counts=counts)
    result.compile_seconds = clocks.compile.seconds
    result.apply_seconds = clocks.apply.seconds
    return result


def band_summary(entry: BandLight, compiled: AxialSource) -> BandSummary:
    """What the band ``entry`` compiled to, for the metadata of the response."""
    return BandSummary(wavelength_nm=entry.wavelength_nm, name=entry.piece.label,
                       elements=len(entry.light), cells=len(compiled.z_m),
                       azimuthal_degree=entry.piece.azimuthal_degree)


def point_photons(compiled: AxialSource, *, weight_nm: float) -> np.ndarray:
    r"""The photons of each point of ``compiled`` for the radial-window counts, :math:`n_p`.

    .. math::
        n_p = \sqrt{4\pi}\, \max_c |A_{p,c}(0)|\, w_b .

    The channel :math:`c = 0` is the isotropic one: with
    :math:`Y_{00} = 1/\sqrt{4\pi}` a point radiating :math:`A_{p,0}` per nm
    has :math:`\sqrt{4\pi}\,A_{p,0}` photons per nm in total. The maximum
    over the channels :math:`c` takes the strongest channel of the point
    instead, so that :math:`n_p` is never below that isotropic total
    count; times :math:`w_b` it is the photons of the band. What is
    bounded is this total count, not the light toward one direction
    :math:`\sum_c A_{p,c}\, Y_c(\mathbf\Omega)`. The margin of the far light
    covers the direction: for one Cherenkov cone in the water of Baikal the
    order :math:`\ge 2` charge is at most 5.02 times the unscattered flux of
    these :math:`n_p` photons, on 288 OMs, in 200 directions and up to 300 m,
    against :data:`lighthit.radial_tail.TAIL_MARGIN` = 10
    (``python scripts/far_light_margin.py``).

    Parameters
    ----------
    compiled : lighthit.axial_source.AxialSource
        The basis at :math:`\omega = 0`, channels ``(P, C, 1)``: points
        :math:`p`, channels :math:`c`, one frequency.
    weight_nm : float
        :math:`w_b`, nm.

    Returns
    -------
    (P,) array
        :math:`n_p`, photons.

    Example
    -------
    Two points with one channel, :math:`A = 1/\sqrt{4\pi}` and
    :math:`2/\sqrt{4\pi}` per nm; the band is 10 nm wide, so the photons are
    10 and 20:

    >>> from types import SimpleNamespace
    >>> channels = np.array([[[1.0]], [[2.0]]]) / np.sqrt(4 * np.pi)
    >>> np.round(point_photons(SimpleNamespace(channels=channels), weight_nm=10.0), 12).tolist()
    [10.0, 20.0]
    """
    return (np.sqrt(4 * np.pi) * np.max(np.abs(compiled.channels[:, :, 0]), axis=1)
            * weight_nm)


def add_window_counts(result: ZeroFrequencyPass, kernel: TransportKernel, entry: BandLight,
                      compiled: AxialSource, *, setup: BandApplication, absorption_per_m: float,
                      near_points: str) -> RadialWindowCounts:
    r"""Count the points of one band and piece in the radial window of every OM, into ``result``.

    The photons are :func:`point_photons`; the far light is attenuated with
    the absorption :math:`\mu_{a,b}` alone, not with absorption plus
    scattering: a scattered photon stays in the light, so the absorption
    gives an upper bound of the tail
    (:func:`lighthit.radial_tail.radial_window_counts`). The counts are added
    to ``points_used``, ``points_far``, ``points_near`` and ``tail_pe`` and
    stored under ``entry.key``.

    Parameters
    ----------
    result : ZeroFrequencyPass
        Changed in place.
    kernel : lighthit.transport.TransportKernel
    entry : BandLight
    compiled : lighthit.axial_source.AxialSource
        The basis at :math:`\omega = 0` of the band and the piece.
    setup : BandApplication
    absorption_per_m : float
        :math:`\mu_{a,b}`, 1/m.
    near_points : str
        ``"raise"`` refuses points closer than :math:`r_{min}`.

    Returns
    -------
    lighthit.radial_tail.RadialWindowCounts
        The counts of this band and piece alone.

    Raises
    ------
    ValueError
        When a point is closer to an OM than :math:`r_{min}` and
        ``near_points="raise"``.
    """
    band = entry.band
    points = compiled.points_m()
    window = radial_window_counts(
        kernel, points_m=points, photons=point_photons(compiled, weight_nm=setup.weight_nm[band]),
        receivers_m=setup.receivers_m, radial_window_m=setup.radial_window_m,
        attenuation=absorption_per_m, efficiency=float(setup.efficiency[band]))
    result.points_used_by_band[entry.key] = window.used
    result.points_by_band[entry.key] = points
    result.points_used += window.used
    result.points_far += window.far
    result.points_near += window.near
    result.tail_pe += window.tail_pe
    if np.any(window.near) and near_points == "raise":
        raise ValueError(
            f"{int(np.count_nonzero(window.near))} OMs have source points closer than "
            f"the validated radial minimum {setup.radial_window_m[0]:g} m")
    return window


def add_charge_of_band(result: ZeroFrequencyPass, setup: BandApplication, compiled: AxialSource, *,
                       band: int, window: RadialWindowCounts, tolerance_pe: float) -> None:
    r"""Add the charge :math:`q_d` of one band and piece to ``result`` for the OMs it reaches."""
    reached = np.flatnonzero(window.used > 0)
    if len(reached):
        result.charge_pe[reached] += apply_band(
            setup, compiled, band=band, reached=reached, tolerance_pe=tolerance_pe,
            frequencies=slice(0, 1))[0].real


def add_charge_of_fused_bands(result: ZeroFrequencyPass, setup: BandApplication,
                              fused: dict[str, list[BandSource]], *, counts: FusionCounts) -> None:
    """Add the charge of the bands collected per piece, in runs of consecutive bands (fusion only)."""
    for entries in fused.values():
        for group in consecutive_band_groups(entries, len(entries)):
            apply_band_group(group, result.charge_pe, setup=setup, counts=counts, active=None)


# ---------------------------------------------------------------------------
# Step 4: orders 0 and 1, the ambiguous decisions, the charge by order
# ---------------------------------------------------------------------------


def prompt_orders(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements, *,
                  prompt_config: PromptConfig | None, charge_ge2_pe: np.ndarray, tolerance_pe: float,
                  origins: ReadoutOrigins, edges_ns: np.ndarray) -> PromptTransportResponse:
    r"""Step 4a: orders 0 and 1 by the prompt, selecting OMs with :math:`q^{(\ge 2)} + \varepsilon`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : G4Shower, SyntheticShower or SpectralLightElements
    prompt_config : lighthit.prompt.PromptConfig or None
    charge_ge2_pe : (D,) array
        :math:`q^{(\ge 2)}_d`, pe.
    tolerance_pe : float
        :math:`\varepsilon`, pe.
    origins : lighthit.hybrid_orders.ReadoutOrigins
    edges_ns : (J + 1,) array
        Edges of the time bins, ns.

    Returns
    -------
    lighthit.prompt_response.PromptTransportResponse

    Raises
    ------
    ValueError
        When the time origins of the prompt and of the readout disagree
        (:func:`lighthit.hybrid_orders.check_prompt_clock`).
    """
    prompt = kernel.transport_prompt(
        source, prompt_config, selection_extra_charge=charge_ge2_pe + tolerance_pe,
        time_origin_ns=origins.time_origin_ns if origins.local else None)
    check_prompt_clock(prompt, edges_ns, origins.time_origin_ns)
    return prompt


def threshold_is_ambiguous(charge: np.ndarray, *, threshold_pe: float, tolerance_pe: float) -> bool:
    r"""Whether an OM lies so close to the threshold that :math:`\varepsilon` can decide it.

    An OM is ambiguous when :math:`|\sum_{o} q^{(o)}_d - q_{thr}| \le \varepsilon`,
    the sum over the orders; then the pair screen, which changes the charge
    by up to :math:`\varepsilon`, could change whether the OM fires. With
    :math:`\varepsilon = 0` no OM is ambiguous.

    Parameters
    ----------
    charge : (D, 3) array
        Charge of the orders 0, 1 and :math:`\ge 2` (:data:`ORDER_0`,
        :data:`ORDER_1`, :data:`ORDER_GE2`), pe.
    threshold_pe : float
        :math:`q_{thr}`, pe.
    tolerance_pe : float
        :math:`\varepsilon`, pe.

    Returns
    -------
    bool

    Example
    -------
    Two OMs with 0.30 and 0.45 pe in all orders; the threshold is 0.5 pe and
    :math:`\varepsilon` = 0.1 pe. The second is 0.05 pe from it:

    >>> charge = np.array([[0.1, 0.1, 0.1], [0.2, 0.2, 0.05]])
    >>> threshold_is_ambiguous(charge, threshold_pe=0.5, tolerance_pe=0.1)
    True
    >>> threshold_is_ambiguous(charge, threshold_pe=0.5, tolerance_pe=0.01)
    False
    >>> threshold_is_ambiguous(charge, threshold_pe=0.5, tolerance_pe=0.0)
    False
    """
    if not tolerance_pe:
        return False
    return bool(np.any(np.abs(charge.sum(axis=1) - threshold_pe) <= tolerance_pe))


def charge_by_order(charge_ge2_pe: np.ndarray, prompt_charge_orders_pe: np.ndarray) -> np.ndarray:
    r"""The charge of every order, ``charge[d, order]``, pe.

    Columns :data:`ORDER_0` and :data:`ORDER_1` are the prompt charges,
    column :data:`ORDER_GE2` is the charge of the basis.

    Parameters
    ----------
    charge_ge2_pe : (D,) array
        :math:`q^{(\ge 2)}_d`, pe.
    prompt_charge_orders_pe : (D, 2) array
        Charge of the orders 0 and 1, pe.

    Returns
    -------
    (D, 3) array
        pe.

    Example
    -------
    >>> charge_by_order(np.array([0.5, 0.25]), np.array([[0.1, 0.2], [0.3, 0.4]])).tolist()
    [[0.1, 0.2, 0.5], [0.3, 0.4, 0.25]]
    """
    charge = np.zeros((len(charge_ge2_pe), N_ORDERS))
    charge[:, ORDER_GE2] = charge_ge2_pe
    charge[:, PROMPT_ORDERS] = prompt_charge_orders_pe
    return charge


# ---------------------------------------------------------------------------
# Step 5: points of the spectrum
# ---------------------------------------------------------------------------


def full_point_selection(points_by_band: dict[PieceKey, np.ndarray], receivers_m: np.ndarray,
                         radial_high_m: float) -> dict[PointSetKey, np.ndarray]:
    r"""Step 5: the points of each piece that lie within :math:`r_{max}` of an active OM.

    .. math::
        |\mathbf x_p - \mathbf x_d|^2 \le (r_{max} + \delta)^2 \quad\text{for some active } d,

    :math:`\delta` = :data:`SELECTION_SLACK_M`. Bands of a piece with the same
    number of points share one mask (the union over them), so that their
    points stay equal and their fusion is kept. With no active OM no point
    is selected.

    Parameters
    ----------
    points_by_band : dict
        :class:`PieceKey` to the points of the charge pass, (n, 3) m.
    receivers_m : (D', 3) array
        The active OMs, m.
    radial_high_m : float
        :math:`r_{max}`, m.

    Returns
    -------
    dict
        :class:`PointSetKey` to a bool mask.

    Example
    -------
    A point at the origin and one 50 m away; the OM is at 10 m and
    :math:`r_{max} = 30` m, so the first point (10 m from the OM) is kept
    and the second (40 m) is not:

    >>> points = {PieceKey(0, "whole source"): np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])}
    >>> full_point_selection(points, np.array([[10.0, 0.0, 0.0]]), 30.0)
    {PointSetKey(label='whole source', n_points=2): array([ True, False])}
    """
    selection = {}
    for (_, label), points in points_by_band.items():
        key = PointSetKey(label, len(points))
        selected = selection.setdefault(key, np.zeros(len(points), bool))
        for receiver in receivers_m:
            selected |= np.sum((points - receiver) ** 2, axis=1) <= (radial_high_m + SELECTION_SLACK_M) ** 2
    return selection


# ---------------------------------------------------------------------------
# Step 6: spectrum pass
# ---------------------------------------------------------------------------


def run_is_closed(pending: list[BandSource], *, band: int, n_points: int, max_bands: int) -> bool:
    """Whether the band ``band`` with ``n_points`` points cannot join the run ``pending``.

    A run of fused bands is closed when it holds ``max_bands`` bands, when
    ``band`` does not follow its last band, or when its points differ in
    number from those of ``band``.

    Example
    -------
    >>> run_is_closed([], band=3, n_points=5, max_bands=2)
    False
    """
    if not pending:
        return False
    return (len(pending) >= max_bands or band != pending[-1].band + 1
            or n_points != len(pending[0].source.z_m))


def fused_band_limit(piece: SourcePiece) -> int:
    """The most bands of ``piece`` fused in one run: :data:`FUSED_BANDS_AXIAL` if axial (:math:`M = 0`), else :data:`FUSED_BANDS`."""
    return FUSED_BANDS_AXIAL if piece.azimuthal_degree == 0 else FUSED_BANDS


def full_frequency_pass(kernel: TransportKernel, pieces: list[SourcePiece], *, frames: list[AxisFrame],
                        references: list[LightElements | None], basis: ShowerBasis, setup: BandApplication,
                        counts: FusionCounts, representation: str, zero: ZeroFrequencyPass,
                        selection: dict[PointSetKey, np.ndarray], active: np.ndarray) -> SpectrumPass:
    r"""Step 6: the basis of every band on the selected points at all frequencies, applied to the active OMs.

    With ``basis.spectral_fusion`` the bands of a piece are applied in runs
    of at most :data:`FUSED_BANDS` (:data:`FUSED_BANDS_AXIAL` for an axial
    piece) consecutive bands with equal points; a run is applied before the
    next band is compiled, so that at most one run of source blocks is held.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    pieces, frames, references : lists
        As in :func:`zero_frequency_pass`.
    basis : lighthit.shower_basis.ShowerBasis
    setup : BandApplication
    counts : FusionCounts
        Filled in place, as in :func:`zero_frequency_pass`.
    representation : str
        ``"basis"`` or ``"cells"``.
    zero : ZeroFrequencyPass
        The charge pass: its points and its reach decide where the spectrum
        is applied.
    selection : dict
        :func:`full_point_selection`.
    active : (D,) bool array
        The OMs whose spectrum is computed.

    Returns
    -------
    SpectrumPass

    Notes
    -----
    The points of a band must equal those of the charge pass restricted to
    the selection; otherwise ``ValueError`` is raised, since the counts of
    the charge pass would not describe the points applied.

    Example
    -------
    The spectrum of the example of :func:`zero_frequency_pass`; at
    :math:`\omega = 0` it is the charge of the charge pass:

    >>> from dataclasses import replace
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.hybrid_orders import source_pieces
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> kernel = example_ge2_kernel()
    >>> oms = kernel.detector
    >>> bundle = kernel.ge2_kernel_store().bundle(kernel, [0, 1, 2])
    >>> steps = replace(CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5),
    ...                 cone_model="spectral")
    >>> basis = ShowerBasis(radial_high_m=20.0)
    >>> pieces = source_pieces(steps, basis, azimuthal_degree=0)
    >>> frames = [AxisFrame.of(piece.elements.field(0, phase_index=1.35)) for piece in pieces]
    >>> setup = BandApplication(
    ...     bundle=bundle, zero_bundle=bundle, omega_per_ns=kernel.config.omega_per_ns,
    ...     receivers_m=oms.positions_m, look_directions=-oms.orientations,
    ...     alpha=kernel.acceptance()["alpha"], area_m2=np.full(1, 0.15),
    ...     weight_nm=kernel.wavelength.weight_nm, efficiency=np.full(2, 0.25),
    ...     radial_window_m=(2.0, 20.0), tolerance_pe=0.0, pieces=len(pieces))
    >>> zero = zero_frequency_pass(kernel, pieces, frames=frames, references=[None], basis=basis,
    ...                            setup=setup, counts=FusionCounts(), representation="basis",
    ...                            near_points="raise")
    >>> selection = full_point_selection(zero.points_by_band, oms.positions_m, 20.0)
    >>> full = full_frequency_pass(kernel, pieces, frames=frames, references=[None], basis=basis,
    ...                            setup=setup, counts=FusionCounts(), representation="basis",
    ...                            zero=zero, selection=selection, active=np.ones(1, bool))
    >>> full.spectrum_pe.shape, bool(np.isclose(full.spectrum_pe[0, 0].real, zero.charge_pe[0],
    ...                                         rtol=1e-12))
    ((3, 1), True)
    """
    inputs = SpectrumInputs(kernel=kernel, pieces=pieces, frames=frames, references=references,
                            basis=basis, setup=setup, representation=representation, zero=zero,
                            selection=selection, active=active)
    spectrum = np.zeros((len(setup.omega_per_ns), len(setup.receivers_m)), complex)
    clocks = PassClocks()
    if basis.spectral_fusion:
        spectrum_of_fused_runs(inputs, spectrum, clocks=clocks, counts=counts)
    else:
        spectrum_of_separate_bands(inputs, spectrum, clocks=clocks)
    return SpectrumPass(spectrum_pe=spectrum, compile_seconds=clocks.compile.seconds,
                        apply_seconds=clocks.apply.seconds)


def check_points_match(compiled: AxialSource, *, zero_points: np.ndarray,
                       selected_points: np.ndarray) -> None:
    """Raise ``ValueError`` unless the points of ``compiled`` are the selected points of the charge pass."""
    if not np.array_equal(compiled.points_m(), zero_points[selected_points]):
        raise ValueError("spectral source points differ between zero and full frequency passes")


def compile_on_selection(inputs: SpectrumInputs, entry: BandLight,
                         selected_points: np.ndarray) -> AxialSource:
    """The basis of the band ``entry`` at all frequencies on the selected points, checked against the charge pass."""
    compiled = compile_piece_band(
        inputs.kernel, entry, frames=inputs.frames, references=inputs.references,
        basis=inputs.basis, omega_per_ns=inputs.setup.omega_per_ns,
        representation=inputs.representation, point_selection=selected_points)
    check_points_match(compiled, zero_points=inputs.zero.points_by_band[entry.key],
                       selected_points=selected_points)
    return compiled


def spectrum_of_separate_bands(inputs: SpectrumInputs, spectrum: np.ndarray, *,
                               clocks: PassClocks) -> None:
    r"""Add :math:`N_d(\omega)` of every band and piece, each applied on its own, to ``spectrum``."""
    tolerance_pe = pair_tolerance_pe(
        tolerance_pe=inputs.basis.apply_tolerance_pe, pieces=inputs.setup.pieces,
        bands=len(inputs.kernel.wavelength.wavelength_nm))
    for entry in lit_band_pieces(inputs.kernel, inputs.pieces):
        selected_points = inputs.selected_points(entry)
        if not np.any(selected_points):
            continue
        with clocks.compile:
            compiled = compile_on_selection(inputs, entry, selected_points)
        used = inputs.zero.points_used_by_band[entry.key]
        reached = np.flatnonzero(inputs.active & (used > 0))
        if len(reached):
            with clocks.apply:
                spectrum[:, reached] += apply_band(
                    inputs.setup, compiled, band=entry.band, reached=reached,
                    tolerance_pe=tolerance_pe)


def spectrum_of_fused_runs(inputs: SpectrumInputs, spectrum: np.ndarray, *, clocks: PassClocks,
                           counts: FusionCounts) -> None:
    r"""Add :math:`N_d(\omega)` of every band and piece to ``spectrum``, applying runs of consecutive bands together.

    A run is applied as soon as the next band cannot join it
    (:func:`run_is_closed`), before the block of that band is compiled; the
    runs left at the end are applied last.
    """
    pending_by_label = {piece.label: [] for piece in inputs.pieces}
    for entry in lit_band_pieces(inputs.kernel, inputs.pieces):
        selected_points = inputs.selected_points(entry)
        if not np.any(selected_points):
            continue
        label = entry.piece.label
        if run_is_closed(pending_by_label[label], band=entry.band,
                         n_points=int(selected_points.sum()),
                         max_bands=fused_band_limit(entry.piece)):
            with clocks.apply:
                apply_band_group(pending_by_label[label], spectrum, setup=inputs.setup,
                                 counts=counts, active=inputs.active)
            pending_by_label[label] = []
        with clocks.compile:
            compiled = compile_on_selection(inputs, entry, selected_points)
        pending_by_label[label].append(
            BandSource(band=entry.band, source=as_fusable(compiled),
                       used=inputs.zero.points_used_by_band[entry.key]))
    for pending in pending_by_label.values():
        if pending:
            with clocks.apply:
                apply_band_group(pending, spectrum, setup=inputs.setup, counts=counts,
                                 active=inputs.active)


# ---------------------------------------------------------------------------
# Step 7: the bins and the bound of the pair screen
# ---------------------------------------------------------------------------


def pair_screen_bin_bound(omega_per_ns: np.ndarray, output_omega_per_ns: np.ndarray, *,
                          relative_time_edges_ns: np.ndarray, tolerance_pe: float) -> np.ndarray:
    r"""Step 7: the largest error of each bin from a spectrum error of at most :math:`\varepsilon` per frequency.

    The bins are a linear map :math:`G` of the spectrum (cubic interpolation
    and inversion, :func:`lighthit.hybrid_orders.ge2_bins`); for an error
    :math:`|\delta N(\omega_i)| \le \varepsilon` at every computed frequency,

    .. math::
        |\delta q_j| \le \varepsilon \sum_i \bigl|(G_{ji}^{re}, G_{ji}^{im})\bigr|,

    the induced norm of :math:`G` acting on complex values. The origin
    factor :math:`e^{-i\omega t_d}` has modulus 1 and changes nothing. The
    bound is linear in :math:`\varepsilon`: it is zero for
    :math:`\varepsilon = 0`. As in :func:`~lighthit.hybrid_orders.ge2_bins`,
    the interpolation enters whenever the two grids differ in any frequency,
    not only in length.

    Parameters
    ----------
    omega_per_ns : (W,) array
        The computed frequencies, rad/ns.
    output_omega_per_ns : (W',) array
        The frequencies of the readout, rad/ns; the spectrum is interpolated
        from the computed to these when they differ.
    relative_time_edges_ns : (J + 1,) array
        Edges of the time bins :math:`j = 0 \dots J - 1`, ns.
    tolerance_pe : float
        :math:`\varepsilon`, pe.

    Returns
    -------
    (J,) array
        pe.

    Example
    -------
    >>> omega = np.linspace(0.0, 1.2, 9)
    >>> bound = pair_screen_bin_bound(omega, omega, relative_time_edges_ns=np.array([0.0, 10.0, 20.0]),
    ...                               tolerance_pe=1e-3)
    >>> bound.shape, bool(np.all(bound > 0))
    ((2,), True)

    The bound is proportional to :math:`\varepsilon`:

    >>> double = pair_screen_bin_bound(omega, omega, relative_time_edges_ns=np.array([0.0, 10.0, 20.0]),
    ...                                tolerance_pe=2e-3)
    >>> bool(np.allclose(double, 2 * bound, rtol=1e-12))
    True
    """
    interpolation = np.eye(len(omega_per_ns))
    if not np.array_equal(omega_per_ns, output_omega_per_ns):
        from scipy.interpolate import CubicSpline
        interpolation = CubicSpline(omega_per_ns, interpolation, axis=0)(output_omega_per_ns)
    real_map = inverse_bins(output_omega_per_ns, interpolation, edges_ns=relative_time_edges_ns)
    imag_map = inverse_bins(output_omega_per_ns, 1j * interpolation, edges_ns=relative_time_edges_ns)
    return tolerance_pe * np.hypot(real_map, imag_map).sum(axis=0)


def spectrum_with_charge(spectrum_pe: np.ndarray, charge: np.ndarray) -> np.ndarray:
    r"""A copy of the spectrum whose value at :math:`\omega = 0` is the order :math:`\ge 2` charge.

    The charge pass covers every reachable OM; the spectrum pass the active
    OMs only. At :math:`\omega = 0` the spectrum is the charge,
    :math:`N_d(0) = q^{(\ge 2)}_d`, so row 0 of the copy is ``charge[:, ORDER_GE2]``.

    Parameters
    ----------
    spectrum_pe : (W, D) complex array
        :math:`N_d(\omega)`, pe.
    charge : (D, 3) array
        Charge by order, pe.

    Returns
    -------
    (W, D) complex array

    Example
    -------
    >>> spectrum = np.zeros((2, 2), complex)
    >>> charge = np.array([[0.0, 0.0, 0.5], [0.0, 0.0, 0.25]])
    >>> spectrum_with_charge(spectrum, charge)[0].real.tolist(), spectrum[0].real.tolist()
    ([0.5, 0.25], [0.0, 0.0])
    """
    with_charge = spectrum_pe.copy()
    with_charge[0] = charge[:, ORDER_GE2]
    return with_charge


def hybrid_components(*, prompt: PromptTransportResponse, spectrum_pe: np.ndarray, charge: np.ndarray, active: np.ndarray,
                      omega_per_ns: np.ndarray, output_omega_per_ns: np.ndarray,
                      origins: ReadoutOrigins, relative_time_edges_ns: np.ndarray) -> np.ndarray:
    r"""The bins of every order, (D, J, 3), pe: orders 0 and 1 from the prompt, order :math:`\ge 2` from the spectrum.

    ``spectrum_pe`` is not changed; its row at :math:`\omega = 0` should be
    the charge pass (:func:`spectrum_with_charge`), so that the bins and the
    reported charge of order :math:`\ge 2` agree for every OM.

    Parameters
    ----------
    prompt : lighthit.prompt_response.PromptTransportResponse
        Orders 0 and 1.
    spectrum_pe : (W, D) complex array
        :math:`N_d(\omega)`.
    charge : (D, 3) array
        Charge by order, pe.
    active : (D,) bool array
    omega_per_ns, output_omega_per_ns : (W,), (W',) arrays
        Computed and readout frequencies, rad/ns.
    origins : lighthit.hybrid_orders.ReadoutOrigins
    relative_time_edges_ns : (J + 1,) array
        ns.

    Returns
    -------
    (D, J, 3) array
        pe; zero for inactive OMs.

    Raises
    ------
    ValueError
        When the prompt did not compute an active OM.
    """
    if not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every hybrid-active OM")
    components = np.zeros((len(charge), len(relative_time_edges_ns) - 1, N_ORDERS))
    components[active, :, PROMPT_ORDERS] = prompt.bins_orders_pe[active]
    if np.any(active):
        components[active, :, ORDER_GE2] = ge2_bins(
            spectrum_pe[:, active], omega_per_ns=omega_per_ns,
            output_omega_per_ns=output_omega_per_ns, time_origin_ns=origins.time_origin_ns[active],
            relative_time_edges_ns=relative_time_edges_ns)
    return components


def readout_bins(*, prompt: PromptTransportResponse, spectrum_pe: np.ndarray, charge: np.ndarray,
                 active: np.ndarray, omega_per_ns: np.ndarray, output_omega_per_ns: np.ndarray,
                 origins: ReadoutOrigins, relative_time_edges_ns: np.ndarray,
                 tolerance_pe: float) -> ReadoutBins:
    r"""Step 7: the bins of every order and the bound of the bins left out by the pair screen.

    Parameters
    ----------
    prompt, spectrum_pe, charge, active, omega_per_ns, output_omega_per_ns, origins, relative_time_edges_ns
        As in :func:`hybrid_components`.
    tolerance_pe : float
        :math:`\varepsilon`, pe; the bound is zero for 0.

    Returns
    -------
    ReadoutBins
    """
    components = hybrid_components(
        prompt=prompt, spectrum_pe=spectrum_pe, charge=charge, active=active,
        omega_per_ns=omega_per_ns, output_omega_per_ns=output_omega_per_ns, origins=origins,
        relative_time_edges_ns=relative_time_edges_ns)
    bin_error_bound = np.zeros(len(relative_time_edges_ns) - 1)
    if tolerance_pe:
        bin_error_bound = pair_screen_bin_bound(
            omega_per_ns, output_omega_per_ns, relative_time_edges_ns=relative_time_edges_ns,
            tolerance_pe=tolerance_pe)
    return ReadoutBins(components_pe=components, bin_error_bound_pe=bin_error_bound)


# ---------------------------------------------------------------------------
# The route and its response
# ---------------------------------------------------------------------------


def route_metadata(*, kernel: TransportKernel, basis: ShowerBasis, store: Ge2KernelStore,
                   elements: SpectralLightElements, emitting: SpectralLightElements,
                   pieces: list[SourcePiece], track_stencil_center: str, selection: dict,
                   zero: ZeroFrequencyPass, full: SpectrumPass, counts: FusionCounts,
                   origins: ReadoutOrigins, prompt: PromptTransportResponse, active: np.ndarray, radial_tail: dict,
                   radial_window_m: tuple[float, float], omega_per_ns: np.ndarray,
                   output_omega_per_ns: np.ndarray, bin_error_bound: np.ndarray,
                   timings: RouteTimings) -> dict:
    """The metadata of the response: what was computed, with which settings, how long it took.

    Parameters
    ----------
    kernel, basis, store, elements, emitting, pieces, track_stencil_center, selection, zero, full, counts, origins, prompt, active, radial_tail
        The objects of :func:`transport_spectral_hybrid` of the same name;
        ``elements`` is the source before the threshold cut, ``emitting``
        after it, ``radial_tail`` the result of
        :func:`lighthit.radial_tail.screen_radial_tail`.
    radial_window_m : (float, float)
        :math:`(r_{min}, r_{max})`, m.
    omega_per_ns, output_omega_per_ns : arrays
        Computed and readout frequencies, rad/ns.
    bin_error_bound : (J,) array
        :func:`pair_screen_bin_bound`, pe; zero without the pair screen.
    timings : RouteTimings

    Returns
    -------
    dict
        The ``metadata`` of :class:`lighthit.transport.HybridTransportResponse`.
    """
    return {
        "elapsed_seconds": timings.elapsed_seconds,
        "rte_elapsed_seconds": timings.elapsed_seconds - timings.prompt_seconds,
        "apply_spectrum_absolute_error_bound_pe": basis.apply_tolerance_pe,
        "apply_bin_absolute_error_bound_pe": float(bin_error_bound.max()),
        "apply_bins_l1_error_bound_pe": float(bin_error_bound.sum()),
        "apply_bound_scope": "omitted pairs at computed frequencies, same numerical cache; "
                             "points within SELECTION_SLACK_M of r_max are kept so that "
                             "rounding in the frame rotation does not drop a point of the charge pass",
        "spectral_geometry_shared_points": counts.shared_points,
        "spectral_geometry_separate_points": counts.separate_points,
        "full_source_points_available": sum(len(mask) for mask in selection.values()),
        "full_source_points_kept": sum(int(mask.sum()) for mask in selection.values()),
        "ge2_source": "wavelength-dependent axial-slice shower basis",
        "source_partition_components": len(pieces),
        "track_stencil_center": track_stencil_center,
        "cone_model": "spectral", "ge2_basis": asdict(basis),
        "ge2_basis_summary": {"max_cells_per_band": max(
            (item.cells for item in zero.summaries), default=0),
            "bands": [asdict(item) for item in zero.summaries]},
        "ge2_kernel_store_bytes": store.nbytes,
        "ge2_prepare_seconds": timings.prepare_seconds,
        "compile_zero_seconds": zero.compile_seconds,
        "zero_apply_seconds": zero.apply_seconds,
        "compile_full_seconds": full.compile_seconds,
        "full_apply_seconds": full.apply_seconds,
        "prompt_elapsed_seconds": timings.prompt_seconds,
        "readout_seconds": timings.readout_seconds,
        "radial_window_m": [float(radial_window_m[0]), float(radial_window_m[1])],
        "radial_windowed_modules": int(np.count_nonzero(zero.points_far)),
        "radial_source_points_skipped": int(zero.points_far.sum()),
        "radial_tail_estimate_max_pe": float(zero.tail_pe.max()),
        "radial_tail_tolerance_pe": basis.radial_tail_tolerance_pe,
        "radial_tail": radial_tail,
        "time_origin": ("earliest local segment and fastest group flight"
                        if origins.local else "earliest element start and fastest group flight"),
        "source_extent_m": origins.source_extent_m,
        "source_time_span_ns": origins.source_time_span_ns,
        "source_elements": len(emitting),
        "source_coefficient_fraction_dropped":
            1 - float(emitting.coefficient0.sum()) / float(elements.coefficient0.sum()),
        "active_modules": int(active.sum()),
        "threshold_pe": kernel.config.threshold_pe,
        "wavelength_nodes": len(kernel.wavelength.wavelength_nm),
        "azimuthal_degree": int(kernel.config.azimuthal_degree),
        "source_degree": int(kernel.config.source_degree),
        "spectrum_computed_orders": [ORDER_GE2],
        "frequency_nodes_computed": len(omega_per_ns),
        "frequency_nodes_readout": len(output_omega_per_ns),
        "frequency_interpolation": "cubic after OM time-origin demodulation",
        **prompt_metadata(prompt),
    }


def assemble_response(kernel: TransportKernel, *, basis: ShowerBasis, store: Ge2KernelStore,
                      settings: RouteSettings, elements: SpectralLightElements, route: RouteSource,
                      frequencies: RouteFrequencies, zero: ZeroFrequencyPass, full: SpectrumPass,
                      counts: FusionCounts, selection: dict[PointSetKey, np.ndarray],
                      origins: ReadoutOrigins, prompt: PromptTransportResponse, radial_tail: dict,
                      active: np.ndarray, charge: np.ndarray, spectrum: np.ndarray,
                      bins: ReadoutBins, timings: RouteTimings) -> HybridTransportResponse:
    r"""The response of the route: the spectrum, the bins, the charges and the metadata.

    ``spectrum`` is the spectrum with the charge at :math:`\omega = 0`
    (:func:`spectrum_with_charge`), ``charge`` the charge by order
    (:func:`charge_by_order`), ``bins`` the result of step 7.
    """
    from .transport import HybridTransportResponse  # the response type of the routes' layer
    metadata = route_metadata(
        kernel=kernel, basis=basis, store=store, elements=elements, emitting=route.emitting,
        pieces=route.pieces, track_stencil_center=settings.track_stencil_center,
        selection=selection, zero=zero, full=full, counts=counts, origins=origins, prompt=prompt,
        active=active, radial_tail=radial_tail, radial_window_m=route.radial_window_m,
        omega_per_ns=frequencies.omega_per_ns,
        output_omega_per_ns=frequencies.output_omega_per_ns,
        bin_error_bound=bins.bin_error_bound_pe, timings=timings)
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=frequencies.omega_per_ns.copy(),
        relative_time_edges_ns=kernel.config.relative_time_edges_ns.copy(),
        spectrum_ge2_pe=spectrum, components_pe=bins.components_pe, charge_components_pe=charge,
        time_origin_ns=origins.time_origin_ns, active=active, method="hybrid-basis",
        metadata=metadata)


def transport_spectral_hybrid(kernel: TransportKernel,
                              source: G4Shower | SyntheticShower | SpectralLightElements, *,
                              elements: SpectralLightElements, basis: ShowerBasis,
                              frequency_nodes: int, prompt_config: PromptConfig | None,
                              store: Ge2KernelStore, representation: str,
                              track_stencil_center: str = "axis",
                              near_points: str = "raise") -> HybridTransportResponse:
    r"""The hybrid of a source with spectral cones (steps 1-7 of the module docstring).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : G4Shower, SyntheticShower or SpectralLightElements
        Passed to the prompt.
    elements : lighthit.sources.SpectralLightElements
        The elements of ``source``.
    basis : lighthit.shower_basis.ShowerBasis
    frequency_nodes : int
        Number of angular frequencies computed, a subset of
        ``kernel.config.omega_per_ns`` spread evenly
        (:func:`lighthit.ge2_kernel_store.frequency_indices`).
    prompt_config : lighthit.prompt.PromptConfig or None
        Settings of the prompt (orders 0 and 1); its defaults when None.
    store : lighthit.ge2_kernel_store.Ge2KernelStore
        Serves the order :math:`\ge 2` bundle.
    representation : str
        ``"basis"`` or ``"cells"``.
    track_stencil_center : str
        ``"axis"`` or ``"centroid"``.
    near_points : str
        ``"raise"`` or ``"exclude"``.

    Returns
    -------
    lighthit.transport.HybridTransportResponse
        When a threshold decision lies within :math:`\varepsilon`, the answer
        of the route run again with :math:`\varepsilon = 0` (step 4).

    Raises
    ------
    ValueError
        When the source is below the Cherenkov threshold in every band
        (:func:`emitting_elements`), when ``basis.track_uid`` is used with
        another representation than ``"basis"``, when ``basis.radial_high_m``
        lies outside the radial range of the kernel
        (:func:`radial_window`), or when a point lies closer to an OM than
        :math:`r_{min}` and ``near_points="raise"``.

    Example
    -------
    Orders 0 and 1 need the first-entry tables of a data bundle, whose build
    takes minutes; the call is therefore not run here. It is run on small
    tables in ``tests/test_hybrid_basis.py``
    (``test_spectral_cone_basis_matches_two_band_hybrid``), where ``kernel``
    is the :class:`lighthit.transport.TransportKernel` of that test and
    ``steps`` its source with ``cone_model="spectral"``. The order
    :math:`\ge 2` column of the charge is the spectrum at
    :math:`\omega = 0` (:func:`spectrum_with_charge`):

    >>> import lighthit as lh
    >>> response = transport_spectral_hybrid(  # doctest: +SKIP
    ...     kernel, steps, elements=steps, basis=lh.ShowerBasis(spectral_fusion=True),
    ...     frequency_nodes=65, prompt_config=None, store=kernel.ge2_kernel_store(),
    ...     representation="basis", track_stencil_center="axis", near_points="raise")
    >>> response.method  # doctest: +SKIP
    'hybrid-basis'
    >>> bool(np.array_equal(response.charge_components_pe[:, ORDER_GE2],
    ...                     response.spectrum_ge2_pe[0].real))  # doctest: +SKIP
    True
    """
    settings = RouteSettings(representation=representation,
                             track_stencil_center=track_stencil_center, near_points=near_points)
    response = run_route(kernel, source, elements=elements, basis=basis,
                         frequency_nodes=frequency_nodes, prompt_config=prompt_config, store=store,
                         settings=settings)
    if response is None:
        # a threshold decision within the tolerance: the route again without the pair screen
        response = run_route(kernel, source, elements=elements,
                             basis=replace(basis, apply_tolerance_pe=0.),
                             frequency_nodes=frequency_nodes, prompt_config=prompt_config,
                             store=store, settings=settings)
    return response


def run_route(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements, *,
              elements: SpectralLightElements, basis: ShowerBasis, frequency_nodes: int,
              prompt_config: PromptConfig | None, store: Ge2KernelStore,
              settings: RouteSettings) -> HybridTransportResponse | None:
    r"""Steps 1-7 once, with the tolerance ``basis.apply_tolerance_pe``.

    Parameters
    ----------
    kernel, source, elements, basis, frequency_nodes, prompt_config, store
        As in :func:`transport_spectral_hybrid`.
    settings : RouteSettings

    Returns
    -------
    lighthit.transport.HybridTransportResponse or None
        None when a threshold decision lies within the tolerance
        (:func:`threshold_is_ambiguous`, step 4): the caller repeats the
        route with :math:`\varepsilon = 0`, for which this never happens.
    """
    clocks = RouteClocks()
    tolerance_pe = basis.apply_tolerance_pe
    frequencies = route_frequencies(kernel, frequency_nodes)
    edges = kernel.config.relative_time_edges_ns

    # 1. elements above threshold, pieces, frames, window, setup
    route = route_source(kernel, elements, basis=basis, settings=settings, store=store,
                         frequencies=frequencies, clocks=clocks)
    r_max_m = route.radial_window_m[1]
    counts = FusionCounts()

    # 2. charge pass
    zero = zero_frequency_pass(kernel, route.pieces, frames=route.frames,
                               references=route.references, basis=basis, setup=route.setup,
                               counts=counts, representation=settings.representation,
                               near_points=settings.near_points)

    # 3. far-light screen and readout origins
    radial_tail = screen_radial_tail(zero.tail_pe, basis, high_m=r_max_m)
    origins = readout_origins(route.emitting, route.setup.receivers_m,
                              group_index=fastest_group_index(kernel), radial_high_m=r_max_m,
                              relative_time_edges_ns=edges)

    # 4. orders 0 and 1, the screen's ambiguous decisions, active OMs
    with clocks.prompt:
        prompt = prompt_orders(kernel, source, prompt_config=prompt_config,
                               charge_ge2_pe=zero.charge_pe, tolerance_pe=tolerance_pe,
                               origins=origins, edges_ns=edges)
    charge = charge_by_order(zero.charge_pe, prompt.charge_orders_pe)
    if threshold_is_ambiguous(charge, threshold_pe=kernel.config.threshold_pe,
                              tolerance_pe=tolerance_pe):
        return None
    active = active_modules(charge, reachable=zero.points_used > 0,
                            prompt_charge_pe=prompt.charge_pe,
                            threshold_pe=kernel.config.threshold_pe)

    # 5. points of the spectrum
    selection = full_point_selection(zero.points_by_band, route.setup.receivers_m[active],
                                     radial_high_m=r_max_m)

    # 6. spectrum pass
    full = full_frequency_pass(kernel, route.pieces, frames=route.frames,
                               references=route.references, basis=basis, setup=route.setup,
                               counts=counts, representation=settings.representation,
                               zero=zero, selection=selection, active=active)
    spectrum = spectrum_with_charge(full.spectrum_pe, charge)

    # 7. bins and the bound of the pair screen
    with clocks.readout:
        bins = readout_bins(
            prompt=prompt, spectrum_pe=spectrum, charge=charge, active=active,
            omega_per_ns=frequencies.omega_per_ns,
            output_omega_per_ns=frequencies.output_omega_per_ns, origins=origins,
            relative_time_edges_ns=edges, tolerance_pe=tolerance_pe)
    return assemble_response(
        kernel, basis=basis, store=store, settings=settings, elements=elements, route=route,
        frequencies=frequencies, zero=zero, full=full, counts=counts, selection=selection,
        origins=origins, prompt=prompt, radial_tail=radial_tail, active=active, charge=charge,
        spectrum=spectrum, bins=bins, timings=clocks.timings())
