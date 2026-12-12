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
As in :mod:`lighthit.hybrid_orders`, :mod:`lighthit.hybrid_basis` and
:mod:`lighthit.basis_response`; in addition

===========================  =====================================  =========
symbol                       name in the code                       unit
===========================  =====================================  =========
:math:`b`                    wavelength band, ``band``              1
:math:`\lambda_b,\ n_b`      wavelength and phase index of band     nm, 1
                             :math:`b`
:math:`c_{0,i},\ c_{2,i}`    yield coefficients of step :math:`i`   photons nm
:math:`Q_{b,i}`              light of step :math:`i` in band        photons/nm
                             :math:`b`
:math:`\varepsilon`          ``ShowerBasis.apply_tolerance_pe``     pe
:math:`C`                    number of source pieces                1
:math:`B`                    number of wavelength bands             1
===========================  =====================================  =========

Method
------
The light of step :math:`i` in band :math:`b` (:func:`band_field`) is

.. math::
    Q_{b,i} = \frac{c_{0,i}}{\lambda_b^2} + \frac{c_{2,i}}{\lambda_b^2 n_b^2}
    \quad \text{for } \beta_i n_b > 1, \qquad 0 \text{ otherwise},

the Frank-Tamm yield :math:`\propto (1 - 1/(\beta n)^2)/\lambda^2` written
with the two coefficients of :meth:`lighthit.sources.SpectralLightElements.field`
(field 2 holds :math:`-c_2`). :func:`transport_spectral_hybrid`:

1. **Pieces and frames**: elements above threshold at the largest phase
   index, the pieces of :func:`lighthit.hybrid_orders.source_pieces`, the
   axis frame of each piece at that index.
2. **Charge pass** (:func:`zero_frequency_pass`): for every band and piece
   the basis at :math:`\omega = 0`, the radial window of every OM
   (:func:`lighthit.radial_tail.radial_window_counts`) and its order
   :math:`\ge 2` charge, :math:`w_b \eta_b S_d \sum_p Q \cdot K_b(0)`.
3. **Far-light screen and readout origins**
   (:func:`lighthit.radial_tail.screen_radial_tail`,
   :func:`lighthit.hybrid_orders.readout_origins`).
4. **Orders 0 and 1** by the prompt, with :math:`q^{(\ge 2)} + \varepsilon`
   in its selection; when a threshold decision lies within
   :math:`\varepsilon` the route is repeated with :math:`\varepsilon = 0`.
   Then the active OMs.
5. **Points of the spectrum** (:func:`full_point_selection`): the basis
   points within :math:`r_{max}` of an active OM.
6. **Spectrum pass** (:func:`full_frequency_pass`): the basis of every band
   and piece on those points at all frequencies, applied to the active OMs.
7. **Bins** (:func:`lighthit.hybrid_orders.ge2_bins`) and, with
   :math:`\varepsilon > 0`, the bound of the bins left out by the pair screen
   (:func:`pair_screen_bin_bound`).

With ``ShowerBasis.spectral_fusion`` consecutive bands whose points coincide
are applied together (:func:`apply_band_group`): the geometry of a pair
(point, OM) is computed once for them (:func:`lighthit.basis_response.response_per_band`),
on ``complex64`` source blocks. Points that differ between the bands are
applied band by band; nothing is approximated beyond the rounding of the
channels. The pair screen of each application gets the share
:math:`\varepsilon f\, n / (C B)` of the tolerance, where :math:`f` is its
fraction of the points of its group and :math:`n` its number of bands.

Documentation: docs/muon-route.md ("Order >=2 of slow pieces"),
docs/shower-route.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .axial_slices import compile_axial_slices
from .axial_source import AxisFrame
from .basis_response import response_per_band, response_two_fields
from .ge2_kernel_store import frequency_indices
from .hybrid_orders import (SourcePiece, active_modules, check_prompt_clock, ge2_bins,
                            prompt_metadata, readout_origins, source_pieces)
from .radial_tail import radial_window_counts, screen_radial_tail
from .readout import inverse_bins

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .ge2_kernel_store import Ge2KernelStore
    from .prompt import PromptConfig
    from .shower_basis import ShowerBasis
    from .sources import G4Shower, LightElements, SpectralLightElements, SyntheticShower
    from .transport import HybridTransportResponse, TransportKernel

__all__ = ["APPLY_POINTS_PER_GROUP", "BandApplication", "BandSource", "FUSED_BANDS",
           "FUSED_BANDS_AXIAL", "FusionCounts", "SELECTION_SLACK_M", "SpectrumPass", "ZeroFrequencyPass",
           "apply_band_group", "band_bundle", "band_field", "compile_band",
           "consecutive_band_groups", "full_frequency_pass", "full_point_selection",
           "pair_screen_bin_bound", "transport_spectral_hybrid", "zero_frequency_pass"]

#: Points of one fused application: a larger group is split first, before
#: the points shared by its bands are selected, since that selection copies
#: the source blocks of every band of the group. It sets memory and speed
#: only (the sum over the points is the same); not varied in a measurement.
APPLY_POINTS_PER_GROUP = 2048

#: Bands fused at most in the spectrum pass, which holds the source blocks
#: of a whole run at all frequencies: two for a piece with :math:`M > 0`;
#: nine for an axial :math:`m = 0` piece, whose blocks have one channel per
#: degree where :math:`M = 4` has up to nine, so that nine of its bands take
#: the memory of one band with :math:`M = 4`. They set memory and speed only:
#: fused bands equal separate bands to the rounding of the ``complex64``
#: blocks (``tests/test_hybrid_basis.py``); not varied in a measurement.
FUSED_BANDS = 2
FUSED_BANDS_AXIAL = 9

#: Slack, m, of the test :math:`r \le r_{max}` in :func:`full_point_selection`:
#: the apply rotates each pair to the frame of the point, whose round-off at
#: the window edge must not drop a point that the charge pass used.
SELECTION_SLACK_M = 1e-8


def band_field(elements: SpectralLightElements, wavelength_nm: float,
               phase_index: float) -> LightElements | None:
    r"""The light :math:`Q_{b,i}` of the steps in one band: threshold and yield of that band.

    .. math::
        Q_{b,i} = \frac{F^{(0)}_i}{\lambda_b^2} - \frac{F^{(2)}_i}{\lambda_b^2 n_b^2},
        \qquad \beta_i n_b > 1,

    with :math:`F^{(0)}, F^{(2)}` the photons of fields 0 and 2 at the phase
    index :math:`n_b` (their cones are those of band :math:`b`).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    wavelength_nm : float
        :math:`\lambda_b`, nm.
    phase_index : float
        :math:`n_b`.

    Returns
    -------
    lighthit.sources.LightElements or None
        Field 0 of the emitting steps with :math:`Q_{b,i}` as photons; None
        when no step is above threshold.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, beta=0.74).to_elements(
    ...     step_m=0.5)
    >>> band_field(steps, 400.0, 1.33) is None, len(band_field(steps, 400.0, 1.36))
    (True, 2)
    """
    mask = elements.beta * phase_index > 1
    if not np.any(mask):
        return None
    subset = elements if np.all(mask) else elements.subset(mask)
    first = subset.field(0, phase_index=phase_index)
    second = subset.field(2, phase_index=phase_index)
    first_scale = 1.0 / wavelength_nm ** 2
    second_scale = first_scale / phase_index ** 2
    return replace(first, photons=np.ascontiguousarray(
        first_scale * first.photons - second_scale * second.photons))


def band_bundle(bundle: dict, band: int) -> dict:
    """The bundle of one band: coefficients, absorption and speed of ``band`` only.

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle.
    band : int

    Returns
    -------
    dict
        The same keys; ``coefficients`` of shape :math:`(1, J, L_s + 1, P, 4, W)`.

    Example
    -------
    >>> bundle = {"coefficients": np.zeros((3, 2)), "absorption": np.arange(3.0),
    ...           "speed": np.ones(3)}
    >>> band_bundle(bundle, 1)["absorption"].tolist()
    [1.0]
    """
    return dict(bundle, coefficients=bundle["coefficients"][band:band + 1],
                absorption=bundle["absorption"][band:band + 1],
                speed=bundle["speed"][band:band + 1])


def compile_band(light: LightElements, piece: SourcePiece, *, frame: AxisFrame, basis: ShowerBasis,
                 degree: int, omega_per_ns: np.ndarray, representation: str, lattice_cell_m: float,
                 point_selection: np.ndarray | None = None,
                 geometry_reference: LightElements | None = None) -> AxialSource:
    r"""The basis of one band of one piece (steps 2 and 6).

    Parameters
    ----------
    light : lighthit.sources.LightElements
        :func:`band_field`.
    piece : lighthit.hybrid_orders.SourcePiece
    frame : lighthit.axial_source.AxisFrame
        Of the piece, at the largest phase index.
    basis : lighthit.shower_basis.ShowerBasis
    degree : int
        :math:`L_s`.
    omega_per_ns : (W,) array
        rad/ns.
    representation : str
        ``"basis"`` or ``"cells"`` (the cloud-in-cell lattice of cell
        ``lattice_cell_m``).
    lattice_cell_m : float
        m.
    point_selection : (P,) bool array, optional
        The points of the charge pass to keep.
    geometry_reference : lighthit.sources.LightElements, optional
        With it, the stencils sit on the centroids of the slices of this
        field (``track_stencil_center="centroid"``).

    Returns
    -------
    lighthit.axial_source.AxialSource
        ``complex64`` channels with ``basis.spectral_fusion``.

    Example
    -------
    >>> from lighthit.hybrid_orders import SourcePiece
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> light = band_field(steps, 400.0, 1.34)
    >>> piece = SourcePiece(label="whole source", elements=steps, azimuthal_degree=0,
    ...                     cell_m=0.25, transverse="stencil")
    >>> compile_band(light, piece, frame=AxisFrame.of(light), basis=ShowerBasis(), degree=2,
    ...              omega_per_ns=np.zeros(1), representation="basis",
    ...              lattice_cell_m=0.5).channels.dtype
    dtype('complex128')
    """
    if representation == "cells":
        from .axial_fast import compile_axial_source_fast
        compiled = compile_axial_source_fast(
            light, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=lattice_cell_m, element_order=2, frame=frame)
        if point_selection is not None:
            compiled = replace(compiled, z_m=compiled.z_m[point_selection],
                               transverse_m=compiled.transverse_m[point_selection],
                               channels=compiled.channels[point_selection])
        return compiled
    centroid = {"geometry_reference": geometry_reference} if geometry_reference is not None else {}
    return compile_axial_slices(
        light, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
        cell_m=piece.cell_m, axial_order=basis.axial_order,
        transverse=piece.transverse, stencil_m=basis.stencil_m,
        stencil_threshold_m=basis.stencil_threshold_m,
        time_step_ns=basis.time_step_ns, time_deposit=basis.time_deposit, frame=frame,
        point_selection=point_selection,
        stencil_center="centroid" if geometry_reference is not None else "axis",
        channel_dtype=np.complex64 if basis.spectral_fusion else np.complex128, **centroid)


@dataclass(frozen=True)
class BandSource:
    """The compiled basis of one band of one piece and the OMs it reaches.

    Attributes
    ----------
    band : int
        Wavelength band :math:`b`.
    source : lighthit.axial_source.AxialSource
    used : (D,) int array
        Points in the radial window of every OM (charge pass).
    """
    band: int
    source: AxialSource
    used: np.ndarray


@dataclass(frozen=True)
class BandApplication:
    r"""What every band application of one route call shares.

    Attributes
    ----------
    bundle : dict
        The order :math:`\ge 2` bundle at all route frequencies.
    zero_bundle : dict
        The bundle stored at :math:`\omega = 0` alone, or ``bundle``.
    omega_per_ns : (W,) array
        rad/ns.
    receivers_m, look_directions : (D, 3) arrays
        OM centres (m) and axes.
    alpha : (L_A + 1,) array
        Acceptance coefficients.
    area_m2 : (D,) array
        :math:`S_d`, m\ :sup:`2`.
    weight_nm, efficiency : (B,) arrays
        :math:`w_b` (nm) and :math:`\eta_b`.
    radial_window_m : (2,) tuple
        :math:`(r_{min}, r_{max})`, m.
    tolerance_pe : float
        :math:`\varepsilon`, pe.
    pieces : int
        :math:`C`.
    """
    bundle: dict
    zero_bundle: dict
    omega_per_ns: np.ndarray
    receivers_m: np.ndarray
    look_directions: np.ndarray
    alpha: np.ndarray
    area_m2: np.ndarray
    weight_nm: np.ndarray
    efficiency: np.ndarray
    radial_window_m: tuple[float, float]
    tolerance_pe: float
    pieces: int


@dataclass
class FusionCounts:
    """Points applied with a geometry shared by fused bands, and points applied band by band.

    Attributes
    ----------
    shared_points : int
        Points times bands of fused applications.
    separate_points : int
        Points of single-band applications.
    """
    shared_points: int = 0
    separate_points: int = 0


def consecutive_band_groups(entries: list[BandSource], max_bands: int) -> list[list[BandSource]]:
    """Runs of consecutive bands with the same number of points, at most ``max_bands`` long.

    Parameters
    ----------
    entries : list of BandSource
        In the order of the bands.
    max_bands : int

    Returns
    -------
    list of lists of BandSource
        The runs, in the order of the bands.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> def entry(band, points):
    ...     return BandSource(band, SimpleNamespace(points_m=lambda: np.zeros((points, 3))), None)
    >>> [[item.band for item in group] for group in consecutive_band_groups(
    ...     [entry(0, 5), entry(1, 5), entry(2, 4), entry(4, 4)], max_bands=9)]
    [[0, 1], [2], [4]]
    """
    groups = []
    pending = []
    for entry in entries:
        if pending and (len(pending) >= max_bands
                        or entry.band != pending[-1].band + 1
                        or entry.source.points_m().shape != pending[0].source.points_m().shape):
            groups.append(pending)
            pending = []
        pending.append(entry)
    if pending:
        groups.append(pending)
    return groups


def _point_subset(source: AxialSource, select: slice | np.ndarray, contiguous: bool) -> AxialSource:
    """The points ``select`` of ``source``."""
    channels = source.channels[select]
    return replace(source, z_m=source.z_m[select], transverse_m=source.transverse_m[select],
                   channels=np.ascontiguousarray(channels) if contiguous else channels)


def apply_band_group(entries: list[BandSource], target: np.ndarray, *, setup: BandApplication,
                     counts: FusionCounts, active: np.ndarray | None,
                     point_fraction: float = 1.0) -> None:
    r"""Add the order :math:`\ge 2` light of consecutive bands to ``target``, their geometry shared where the points coincide.

    A one-dimensional ``target`` (OM) receives the charge,
    :math:`\mathrm{Re}\, N_d(0)`; a two-dimensional one (frequency, OM) the
    spectrum of the ``active`` OMs. In order:

    1. a group of more than :data:`APPLY_POINTS_PER_GROUP` points is split
       into blocks of points (views of the channels);
    2. the points that are equal in every band of the group are applied
       together, the others band by band;
    3. one band: :func:`lighthit.basis_response.response_two_fields`; several:
       :func:`lighthit.basis_response.response_per_band`, with the detector
       scale :math:`w_b \eta_b S_d` of each band and the pair tolerance
       :math:`\varepsilon f n/(C B)`.

    Parameters
    ----------
    entries : list of BandSource
        Consecutive bands with the same number of points.
    target : (D,) or (W, D) array
        Charge (pe) or spectrum (pe); added to.
    setup : BandApplication
    counts : FusionCounts
        Updated.
    active : (D,) bool array or None
        The active OMs (spectrum); None for the charge.
    point_fraction : float
        :math:`f`, the fraction of the original group's points.

    Returns
    -------
    None

    Example
    -------
    The charge of two bands with the same points, fused and one by one (equal
    to the rounding of the ``complex64`` store):

    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.sources import CherenkovTrack
    >>> kernel = example_ge2_kernel()
    >>> omega = kernel.config.omega_per_ns
    >>> bundle = kernel.ge2_kernel_store().bundle(kernel, [0, 1, 2])
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> source = compile_axial_slices(steps.field(0), 2, omega[:1], stencil_threshold_m=0.03,
    ...                               azimuthal_degree=0)
    >>> setup = BandApplication(
    ...     bundle=bundle, zero_bundle=bundle, omega_per_ns=omega,
    ...     receivers_m=kernel.detector.positions_m, look_directions=-kernel.detector.orientations,
    ...     alpha=kernel.acceptance()["alpha"], area_m2=np.ones(1), weight_nm=np.ones(2),
    ...     efficiency=np.ones(2), radial_window_m=(2.0, 20.0), tolerance_pe=0.0, pieces=1)
    >>> used = np.ones(1, int)
    >>> fused, counts = np.zeros(1), FusionCounts()
    >>> apply_band_group([BandSource(0, source, used), BandSource(1, source, used)], fused,
    ...                  setup=setup, counts=counts, active=None)
    >>> separate = np.zeros(1)
    >>> for band in (0, 1):
    ...     apply_band_group([BandSource(band, source, used)], separate, setup=setup,
    ...                      counts=FusionCounts(), active=None)
    >>> bool(np.isclose(fused[0], separate[0], rtol=1e-6)), counts.shared_points == 2 * len(source.z_m)
    (True, True)
    """
    first = entries[0]
    count = len(first.source.z_m)
    # 1. blocks of points
    if count > APPLY_POINTS_PER_GROUP:
        for start in range(0, count, APPLY_POINTS_PER_GROUP):
            stop = min(start + APPLY_POINTS_PER_GROUP, count)
            part = [BandSource(item.band, _point_subset(item.source, slice(start, stop), False),
                               item.used) for item in entries]
            apply_band_group(part, target, setup=setup, counts=counts, active=active,
                             point_fraction=point_fraction * (stop - start) / count)
        return
    # 2. points equal in every band, and the others
    last_band = entries[-1].band
    if len(entries) > 1:
        points = first.source.points_m()
        common = np.ones(len(points), bool)
        for item in entries[1:]:
            common &= np.all(item.source.points_m() == points, axis=1)
        if not np.all(common):
            fraction = float(common.mean())
            if np.any(common):
                apply_band_group([BandSource(item.band, _point_subset(item.source, common, True),
                                             item.used) for item in entries],
                                 target, setup=setup, counts=counts, active=active,
                                 point_fraction=point_fraction * fraction)
            for item in entries:
                apply_band_group([BandSource(item.band, _point_subset(item.source, ~common, True),
                                             item.used)],
                                 target, setup=setup, counts=counts, active=active,
                                 point_fraction=point_fraction * (1 - fraction))
            return
        counts.shared_points += len(points) * len(entries)
    else:
        counts.separate_points += len(first.source.z_m)
    # 3. the response of the group
    is_zero = target.ndim == 1
    frequencies = slice(0, 1) if is_zero else slice(None)
    prepared = setup.zero_bundle if is_zero else setup.bundle
    band = dict(
        prepared,
        coefficients=prepared["coefficients"][first.band:last_band + 1][..., frequencies],
        absorption=setup.bundle["absorption"][first.band:last_band + 1],
        speed=setup.bundle["speed"][first.band:last_band + 1],
        omega=setup.omega_per_ns[frequencies])
    selected = np.zeros(len(setup.receivers_m), bool)
    for item in entries:
        selected |= item.used > 0
    if not is_zero:
        selected &= active
    work = np.flatnonzero(selected)
    if not len(work):
        return
    out_scale = np.stack([setup.weight_nm[item.band] * setup.efficiency[item.band]
                          * setup.area_m2[work] for item in entries])
    tolerance = (setup.tolerance_pe * point_fraction * len(entries)
                 * (1. / setup.pieces) / len(setup.weight_nm))
    if len(entries) == 1:
        response = response_two_fields(
            band, first.source, first.source, receivers_m=setup.receivers_m[work],
            look_directions=setup.look_directions[work], alpha=setup.alpha,
            first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=out_scale,
            radial_window_m=setup.radial_window_m, absolute_tolerance_pe=tolerance)
    else:
        response = response_per_band(
            band, [item.source for item in entries], receivers_m=setup.receivers_m[work],
            look_directions=setup.look_directions[work], alpha=setup.alpha, out_scale=out_scale,
            radial_window_m=setup.radial_window_m, absolute_tolerance_pe=tolerance)
    if is_zero:
        target[work] += response[0].real
    else:
        target[:, work] += response


@dataclass
class ZeroFrequencyPass:
    r"""The result of the charge pass (step 2).

    Attributes
    ----------
    charge_pe : (D,) array
        :math:`q^{(\ge 2)}_d`, pe.
    used, far, near : (D,) int arrays
        Points in, beyond and below the radial window, summed over bands and
        pieces.
    tail_pe : (D,) array
        Far-light estimate, pe.
    used_by_band : dict
        ``(band, label)`` to the ``used`` counts of that band and piece.
    points_by_band : dict
        ``(band, label)`` to the points of that band and piece, m.
    summaries : list of dict
        Per band and piece: wavelength, name, elements, cells, azimuthal degree.
    compile_seconds, apply_seconds : float
        Wall time, s.
    """
    charge_pe: np.ndarray
    used: np.ndarray
    far: np.ndarray
    near: np.ndarray
    tail_pe: np.ndarray
    used_by_band: dict = field(default_factory=dict)
    points_by_band: dict = field(default_factory=dict)
    summaries: list = field(default_factory=list)
    compile_seconds: float = 0.0
    apply_seconds: float = 0.0


def zero_frequency_pass(kernel: TransportKernel, pieces: list[SourcePiece], *, frames: list[AxisFrame],
                        references: list, basis: ShowerBasis, setup: BandApplication,
                        counts: FusionCounts, representation: str,
                        near_points: str) -> ZeroFrequencyPass:
    r"""Step 2: the basis at :math:`\omega = 0`, the radial windows and the order :math:`\ge 2` charge, band by band.

    The photons of a point for the window counts are
    :math:`N_p = \sqrt{4\pi}\, \max_c |A_{p,c}(0)|\, w_b`, attenuated with the
    absorption of band :math:`b`. With ``basis.spectral_fusion`` the bands of
    each piece are applied after all are compiled, in runs of consecutive
    bands with equal points (:func:`consecutive_band_groups`); otherwise
    each band at once.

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
    counts : FusionCounts
    representation : str
    near_points : str
        ``"raise"`` refuses points closer than :math:`r_{min}`.

    Returns
    -------
    ZeroFrequencyPass

    Example
    -------
    Called by :func:`transport_spectral_hybrid`; checked in
    ``tests/test_spectral_hybrid.py``.

    >>> ZeroFrequencyPass.__dataclass_fields__["charge_pe"].type
    'np.ndarray'
    """
    wavelengths = kernel.wavelength.wavelength_nm
    sample = kernel.medium.sample(wavelengths)
    positions = setup.receivers_m
    low, high = setup.radial_window_m
    result = ZeroFrequencyPass(charge_pe=np.zeros(len(positions)),
                               used=np.zeros(len(positions), np.int64),
                               far=np.zeros(len(positions), np.int64),
                               near=np.zeros(len(positions), np.int64),
                               tail_pe=np.zeros(len(positions), float))
    fused = {piece.label: [] for piece in pieces}
    for band, (wavelength, phase) in enumerate(zip(wavelengths, sample["phase_index"], strict=True)):
        for number, piece in enumerate(pieces):
            light = band_field(piece.elements, float(wavelength), float(phase))
            if light is None:
                continue
            stage = perf_counter()
            compiled = compile_band(light, piece, frame=frames[number], basis=basis,
                                    degree=int(kernel.config.source_degree),
                                    omega_per_ns=setup.omega_per_ns[:1], representation=representation,
                                    lattice_cell_m=kernel.config.cell_m,
                                    geometry_reference=references[number])
            result.compile_seconds += perf_counter() - stage
            # N_p = sqrt(4 pi) max_c |A_pc(0)| w_b
            photons = (np.sqrt(4 * np.pi) * np.max(np.abs(compiled.channels[:, :, 0]), axis=1)
                       * setup.weight_nm[band])
            points = compiled.points_m()
            window = radial_window_counts(
                kernel, points_m=points, photons=photons, receivers_m=positions,
                radial_window_m=(low, high), attenuation=float(sample["absorption_per_m"][band]),
                efficiency=float(setup.efficiency[band]))
            result.used_by_band[(band, piece.label)] = window.used
            result.points_by_band[(band, piece.label)] = points
            result.used += window.used
            result.far += window.far
            result.near += window.near
            result.tail_pe += window.tail_pe
            if np.any(window.near) and near_points == "raise":
                raise ValueError(
                    f"{int(np.count_nonzero(window.near))} OMs have source points closer than "
                    f"the validated radial minimum {low:g} m")
            result.summaries.append({"wavelength_nm": float(wavelength), "name": piece.label,
                                     "elements": len(light), "cells": len(compiled.z_m),
                                     "azimuthal_degree": piece.azimuthal_degree})
            if basis.spectral_fusion:
                compiled = replace(compiled, channels=np.ascontiguousarray(
                    compiled.channels, dtype=np.complex64))
                fused[piece.label].append(BandSource(band, compiled, window.used))
                continue
            work = np.flatnonzero(window.used > 0)
            if len(work):
                stage = perf_counter()
                detector_scale = (setup.weight_nm[band] * setup.efficiency[band]
                                  * setup.area_m2[work])[None, :]
                result.charge_pe[work] += response_two_fields(
                    band_bundle(setup.bundle, band), compiled, compiled, receivers_m=positions[work],
                    look_directions=setup.look_directions[work], alpha=setup.alpha,
                    first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=detector_scale,
                    frequencies=slice(0, 1), radial_window_m=(low, high),
                    absolute_tolerance_pe=basis.apply_tolerance_pe * (1. / setup.pieces)
                    / len(wavelengths))[0].real
                result.apply_seconds += perf_counter() - stage
    if basis.spectral_fusion:
        for entries in fused.values():
            for group in consecutive_band_groups(entries, len(entries)):
                stage = perf_counter()
                apply_band_group(group, result.charge_pe, setup=setup, counts=counts, active=None)
                result.apply_seconds += perf_counter() - stage
    return result


def full_point_selection(points_by_band: dict, receivers_m: np.ndarray,
                         radial_high_m: float) -> dict:
    r"""Step 5: the points of each piece that lie within :math:`r_{max}` of an active OM.

    .. math::
        |\mathbf x_p - \mathbf x_d|^2 \le (r_{max} + \delta)^2 \quad\text{for some active } d,

    :math:`\delta` = :data:`SELECTION_SLACK_M`. Bands of a piece with the same
    number of points share one mask (the union over them), so that their
    points stay equal and their fusion is kept.

    Parameters
    ----------
    points_by_band : dict
        ``(band, label)`` to the points of the charge pass, m.
    receivers_m : (D', 3) array
        The active OMs, m.
    radial_high_m : float
        :math:`r_{max}`, m.

    Returns
    -------
    dict
        ``(label, number of points)`` to a bool mask.

    Example
    -------
    >>> points = {(0, "whole source"): np.array([[0.0, 0.0, 0.0], [50.0, 0.0, 0.0]])}
    >>> full_point_selection(points, np.array([[10.0, 0.0, 0.0]]), 30.0)
    {('whole source', 2): array([ True, False])}
    """
    selection = {}
    for (_, label), points in points_by_band.items():
        key = (label, len(points))
        selected = selection.setdefault(key, np.zeros(len(points), bool))
        for receiver in receivers_m:
            selected |= np.sum((points - receiver) ** 2, axis=1) <= (radial_high_m + SELECTION_SLACK_M) ** 2
    return selection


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


def full_frequency_pass(kernel: TransportKernel, pieces: list[SourcePiece], *, frames: list[AxisFrame],
                        references: list, basis: ShowerBasis, setup: BandApplication,
                        counts: FusionCounts, representation: str, zero: ZeroFrequencyPass,
                        selection: dict, active: np.ndarray) -> SpectrumPass:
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
    representation : str
    zero : ZeroFrequencyPass
    selection : dict
        :func:`full_point_selection`.
    active : (D,) bool array

    Returns
    -------
    SpectrumPass

    Example
    -------
    Called by :func:`transport_spectral_hybrid`.

    >>> FUSED_BANDS, FUSED_BANDS_AXIAL
    (2, 9)
    """
    wavelengths = kernel.wavelength.wavelength_nm
    sample = kernel.medium.sample(wavelengths)
    positions = setup.receivers_m
    spectrum = np.zeros((len(setup.omega_per_ns), len(positions)), complex)
    compile_seconds = apply_seconds = 0.0
    pending_by_label = {piece.label: [] for piece in pieces}
    for band, (wavelength, phase) in enumerate(zip(wavelengths, sample["phase_index"], strict=True)):
        for number, piece in enumerate(pieces):
            light = band_field(piece.elements, float(wavelength), float(phase))
            if light is None:
                continue
            stage = perf_counter()
            zero_points = zero.points_by_band[(band, piece.label)]
            selected_points = selection[(piece.label, len(zero_points))]
            if not np.any(selected_points):
                continue
            if basis.spectral_fusion:
                pending = pending_by_label[piece.label]
                max_bands = FUSED_BANDS_AXIAL if piece.azimuthal_degree == 0 else FUSED_BANDS
                if pending and (len(pending) >= max_bands
                                or band != pending[-1].band + 1
                                or int(selected_points.sum()) != len(pending[0].source.z_m)):
                    # apply the run before the next band's block is allocated
                    stage_apply = perf_counter()
                    apply_band_group(pending, spectrum, setup=setup, counts=counts, active=active)
                    apply_seconds += perf_counter() - stage_apply
                    pending_by_label[piece.label] = []
                stage = perf_counter()
            compiled = compile_band(light, piece, frame=frames[number], basis=basis,
                                    degree=int(kernel.config.source_degree),
                                    omega_per_ns=setup.omega_per_ns, representation=representation,
                                    lattice_cell_m=kernel.config.cell_m,
                                    point_selection=selected_points,
                                    geometry_reference=references[number])
            compile_seconds += perf_counter() - stage
            if not np.array_equal(compiled.points_m(), zero_points[selected_points]):
                raise ValueError("spectral source points differ between zero and full frequency passes")
            if basis.spectral_fusion:
                compiled = replace(compiled, channels=np.ascontiguousarray(
                    compiled.channels, dtype=np.complex64))
                pending_by_label[piece.label].append(
                    BandSource(band, compiled, zero.used_by_band[(band, piece.label)]))
                continue
            if not np.any(active):
                continue
            work = np.flatnonzero(active & (zero.used_by_band[(band, piece.label)] > 0))
            if len(work):
                stage = perf_counter()
                detector_scale = (setup.weight_nm[band] * setup.efficiency[band]
                                  * setup.area_m2[work])[None, :]
                spectrum[:, work] += response_two_fields(
                    band_bundle(setup.bundle, band), compiled, compiled, receivers_m=positions[work],
                    look_directions=setup.look_directions[work], alpha=setup.alpha,
                    first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=detector_scale,
                    radial_window_m=setup.radial_window_m,
                    absolute_tolerance_pe=basis.apply_tolerance_pe * (1. / setup.pieces)
                    / len(wavelengths))
                apply_seconds += perf_counter() - stage
    if basis.spectral_fusion:
        for pending in pending_by_label.values():
            if pending:
                stage = perf_counter()
                apply_band_group(pending, spectrum, setup=setup, counts=counts, active=active)
                apply_seconds += perf_counter() - stage
    return SpectrumPass(spectrum_pe=spectrum, compile_seconds=compile_seconds,
                        apply_seconds=apply_seconds)


def pair_screen_bin_bound(omega_per_ns: np.ndarray, output_omega_per_ns: np.ndarray, *,
                          relative_time_edges_ns: np.ndarray, tolerance_pe: float) -> np.ndarray:
    r"""Step 7: the largest error of each bin from a spectrum error of at most :math:`\varepsilon` per frequency.

    The bins are a linear map :math:`G` of the spectrum (cubic interpolation
    and inversion, :func:`lighthit.hybrid_orders.ge2_bins`); for an error
    :math:`|\delta N(\omega_i)| \le \varepsilon` at every computed frequency,

    .. math::
        |\delta q_j| \le \varepsilon \sum_i \bigl|(G_{ji}^{re}, G_{ji}^{im})\bigr|,

    the induced norm of :math:`G` acting on complex values. The origin
    factor :math:`e^{-i\omega t_d}` has modulus 1 and changes nothing.

    Parameters
    ----------
    omega_per_ns : (W,) array
    output_omega_per_ns : (W',) array
    relative_time_edges_ns : (B + 1,) array
    tolerance_pe : float
        :math:`\varepsilon`, pe.

    Returns
    -------
    (B,) array
        pe.

    Example
    -------
    >>> omega = np.linspace(0.0, 1.2, 9)
    >>> bound = pair_screen_bin_bound(omega, omega, relative_time_edges_ns=np.array([0.0, 10.0, 20.0]),
    ...                               tolerance_pe=1e-3)
    >>> bound.shape, bool(np.all(bound > 0))
    ((2,), True)
    """
    interpolation = np.eye(len(omega_per_ns))
    if len(omega_per_ns) != len(output_omega_per_ns):
        from scipy.interpolate import CubicSpline
        interpolation = CubicSpline(omega_per_ns, interpolation, axis=0)(output_omega_per_ns)
    real_map = inverse_bins(output_omega_per_ns, interpolation, relative_time_edges_ns)
    imag_map = inverse_bins(output_omega_per_ns, 1j * interpolation, relative_time_edges_ns)
    return tolerance_pe * np.hypot(real_map, imag_map).sum(axis=0)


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
    prompt_config : lighthit.prompt.PromptConfig or None
    store : lighthit.ge2_kernel_store.Ge2KernelStore
    representation : str
        ``"basis"`` or ``"cells"``.
    track_stencil_center : str
        ``"axis"`` or ``"centroid"``.
    near_points : str
        ``"raise"`` or ``"exclude"``.

    Returns
    -------
    lighthit.transport.HybridTransportResponse

    Example
    -------
    The route needs the first-entry tables of order 1: ``tests/test_spectral_hybrid.py``.

    >>> transport_spectral_hybrid.__module__
    'lighthit.spectral_hybrid'
    """
    from .transport import HybridTransportResponse  # the response type of the routes' layer
    began = perf_counter()
    indices = frequency_indices(kernel.config.omega_per_ns, frequency_nodes)
    omega = kernel.config.omega_per_ns[indices]
    output_omega = (kernel.config.readout_omega_per_ns
                    if kernel.config.readout_omega_per_ns is not None else omega)
    edges = kernel.config.relative_time_edges_ns
    wavelengths = kernel.wavelength.wavelength_nm
    sample = kernel.medium.sample(wavelengths)

    # 1. elements above threshold at the largest phase index, pieces, frames
    max_phase = float(np.max(sample["phase_index"]))
    valid = elements.beta * max_phase > 1
    if not np.any(valid):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    original_coefficient = float(elements.coefficient0.sum())
    emitting = elements if np.all(valid) else elements.subset(valid)
    if basis.track_uid is not None and representation != "basis":
        raise ValueError("track_uid is supported only by the shower basis")
    pieces = source_pieces(emitting, basis, int(kernel.config.azimuthal_degree))
    frames = [AxisFrame.of(piece.elements.field(0, phase_index=max_phase)) for piece in pieces]
    references = [piece.elements.field(0, phase_index=max_phase)
                  if (track_stencil_center == "centroid" and basis.track_uid is not None
                      and np.all(piece.elements.uid == basis.track_uid)) else None
                  for piece in pieces]
    low, cache_high = kernel.config.radial_range_m
    high = cache_high if basis.radial_high_m is None else basis.radial_high_m
    if not low < high <= cache_high:
        raise ValueError("basis radial_high_m must lie inside the kernel radial range")
    stage = perf_counter()
    bundle = store.bundle(kernel, indices)
    prepare_seconds = perf_counter() - stage
    zero_bundle = store.find(kernel, indices[:1])
    setup = BandApplication(
        bundle=bundle, zero_bundle=bundle if zero_bundle is None else zero_bundle,
        omega_per_ns=omega, receivers_m=np.asarray(kernel.detector.positions_m, float),
        look_directions=np.ascontiguousarray(-kernel.detector.orientations, float),
        alpha=np.ascontiguousarray(kernel.acceptance()["alpha"], float),
        area_m2=np.asarray(kernel.detector.effective_area_m2, float),
        weight_nm=kernel.wavelength.weight_nm,
        efficiency=np.asarray(kernel.detector.spectral_weight(wavelengths), float),
        radial_window_m=(low, high), tolerance_pe=basis.apply_tolerance_pe, pieces=len(pieces))
    counts = FusionCounts()
    positions = setup.receivers_m

    # 2. charge pass
    zero = zero_frequency_pass(kernel, pieces, frames=frames, references=references, basis=basis,
                               setup=setup, counts=counts, representation=representation,
                               near_points=near_points)

    # 3. far-light screen and readout origins
    if np.any(zero.near) and near_points == "raise":
        raise ValueError(
            f"{int(np.count_nonzero(zero.near))} OMs have source points closer than "
            f"the validated radial minimum {low:g} m")
    radial_tail = screen_radial_tail(zero.tail_pe, basis, high)
    origins = readout_origins(emitting, positions, group_index=float(np.min(sample["group_index"])),
                              radial_high_m=high, relative_time_edges_ns=edges)

    # 4. orders 0 and 1, the screen's ambiguous decisions, active OMs
    charge = np.zeros((len(positions), 3))
    charge[:, 2] = zero.charge_pe
    stage = perf_counter()
    prompt = kernel.transport_prompt(
        source, prompt_config, selection_extra_charge=charge[:, 2] + basis.apply_tolerance_pe,
        time_origin_ns=origins.time_origin_ns if origins.local else None)
    prompt_seconds = perf_counter() - stage
    check_prompt_clock(prompt, edges, origins.time_origin_ns)
    charge[:, :2] = prompt.charge_orders_pe
    if basis.apply_tolerance_pe and np.any(
            np.abs(charge.sum(axis=1) - kernel.config.threshold_pe) <= basis.apply_tolerance_pe):
        # a threshold decision within the tolerance: the route again without the pair screen
        return transport_spectral_hybrid(
            kernel, source, elements=elements, basis=replace(basis, apply_tolerance_pe=0.),
            frequency_nodes=frequency_nodes, prompt_config=prompt_config, store=store,
            representation=representation, track_stencil_center=track_stencil_center,
            near_points=near_points)
    active = active_modules(charge, reachable=zero.used > 0, prompt_charge_pe=prompt.charge_pe,
                            threshold_pe=kernel.config.threshold_pe)

    # 5. points of the spectrum; 6. spectrum pass
    selection = full_point_selection(zero.points_by_band, positions[active], high)
    full = full_frequency_pass(kernel, pieces, frames=frames, references=references, basis=basis,
                               setup=setup, counts=counts, representation=representation,
                               zero=zero, selection=selection, active=active)
    spectrum = full.spectrum_pe

    # 7. bins and the bound of the pair screen
    stage = perf_counter()
    spectrum[0] = charge[:, 2]
    if not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every hybrid-active OM")
    components = np.zeros((len(positions), len(edges) - 1, 3))
    components[active, :, :2] = prompt.bins_orders_pe[active]
    if np.any(active):
        components[active, :, 2] = ge2_bins(spectrum[:, active], omega_per_ns=omega,
                                            output_omega_per_ns=output_omega,
                                            time_origin_ns=origins.time_origin_ns[active],
                                            relative_time_edges_ns=edges)
    bin_error_bound = np.zeros(len(edges) - 1)
    if basis.apply_tolerance_pe:
        bin_error_bound = pair_screen_bin_bound(omega, output_omega, relative_time_edges_ns=edges,
                                                tolerance_pe=basis.apply_tolerance_pe)
    readout_seconds = perf_counter() - stage
    elapsed = perf_counter() - began
    metadata = {
        "elapsed_seconds": elapsed, "rte_elapsed_seconds": elapsed - prompt_seconds,
        "apply_spectrum_absolute_error_bound_pe": basis.apply_tolerance_pe,
        "apply_bin_absolute_error_bound_pe": float(bin_error_bound.max()),
        "apply_bins_l1_error_bound_pe": float(bin_error_bound.sum()),
        "apply_bound_scope": "omitted pairs at computed frequencies, same numerical cache; "
                             "floating-roundoff guard",
        "spectral_geometry_shared_points": counts.shared_points,
        "spectral_geometry_separate_points": counts.separate_points,
        "full_source_points_available": sum(len(mask) for mask in selection.values()),
        "full_source_points_kept": sum(int(mask.sum()) for mask in selection.values()),
        "ge2_source": "wavelength-dependent axial-slice shower basis",
        "source_partition_components": len(pieces),
        "track_stencil_center": track_stencil_center,
        "cone_model": "spectral", "ge2_basis": asdict(basis),
        "ge2_basis_summary": {"max_cells_per_band": max(
            (item["cells"] for item in zero.summaries), default=0),
            "bands": zero.summaries},
        "ge2_kernel_store_bytes": store.nbytes,
        "ge2_prepare_seconds": prepare_seconds,
        "compile_zero_seconds": zero.compile_seconds,
        "zero_apply_seconds": zero.apply_seconds,
        "compile_full_seconds": full.compile_seconds,
        "full_apply_seconds": full.apply_seconds,
        "prompt_elapsed_seconds": prompt_seconds,
        "readout_seconds": readout_seconds,
        "radial_window_m": [float(low), float(high)],
        "radial_windowed_modules": int(np.count_nonzero(zero.far)),
        "radial_source_points_skipped": int(zero.far.sum()),
        "radial_tail_estimate_max_pe": float(zero.tail_pe.max()),
        "radial_tail_tolerance_pe": basis.radial_tail_tolerance_pe,
        "radial_tail": radial_tail,
        "time_origin": ("earliest local segment and fastest group flight"
                        if origins.local else "earliest element start and fastest group flight"),
        "source_extent_m": origins.source_extent_m,
        "source_time_span_ns": origins.source_time_span_ns,
        "source_elements": len(emitting),
        "source_coefficient_fraction_dropped":
            1 - float(emitting.coefficient0.sum()) / original_coefficient,
        "active_modules": int(active.sum()),
        "threshold_pe": kernel.config.threshold_pe,
        "wavelength_nodes": len(wavelengths),
        "azimuthal_degree": int(kernel.config.azimuthal_degree),
        "source_degree": int(kernel.config.source_degree),
        "spectrum_computed_orders": [2],
        "frequency_nodes_computed": len(omega),
        "frequency_nodes_readout": len(output_omega),
        "frequency_interpolation": "cubic after OM time-origin demodulation",
        **prompt_metadata(prompt),
    }
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=omega.copy(), relative_time_edges_ns=edges.copy(),
        spectrum_ge2_pe=spectrum.copy(), components_pe=components, charge_components_pe=charge,
        time_origin_ns=origins.time_origin_ns, active=active, method="hybrid-basis",
        metadata=metadata)
