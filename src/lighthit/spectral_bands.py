r"""One wavelength band of a spectral source: its light, its kernels, its basis, and the fused application of several bands.

Why
---
With spectral cones (``cone_model="spectral"``) the Cherenkov angle, the
threshold and the yield of a step depend on the wavelength, so the order
:math:`\ge 2` source differs from band to band. The per-band routes
(:mod:`lighthit.spectral_hybrid`, the node bands of :mod:`lighthit.shower.ge2`)
compile the basis of one band at a time and apply it with the kernel of that
band. When consecutive bands give the basis the same points, the geometry of a
pair (point, OM) is computed once for all of them.

Notation
--------
As in :mod:`lighthit.basis_response`; in addition

===========================  =====================================  =========
symbol                       name in the code                       unit
===========================  =====================================  =========
:math:`b`                    wavelength band, ``band``              1
:math:`\lambda_b,\ n_b`      wavelength and phase index of band     nm, 1
                             :math:`b`
:math:`c_{0,i},\ c_{2,i}`    yield coefficients of step :math:`i`   photons nm
:math:`Q_{b,i}`              light of step :math:`i` in band        photons/nm
                             :math:`b`
:math:`w_b,\ \eta_b`         quadrature weight and OM efficiency    nm, 1
:math:`S_d`                  effective area of OM :math:`d`         m\ :sup:`2`
:math:`\varepsilon`          ``ShowerBasis.apply_tolerance_pe``     pe
:math:`C`                    number of source pieces                1
:math:`B`                    number of wavelength bands             1
===========================  =====================================  =========

Method
------
1. **Light of a band** (:func:`band_field`):

   .. math::
       Q_{b,i} = \frac{c_{0,i}}{\lambda_b^2} + \frac{c_{2,i}}{\lambda_b^2 n_b^2}
       \quad \text{for } \beta_i n_b > 1, \qquad 0 \text{ otherwise},

   the Frank-Tamm yield :math:`\propto (1 - 1/(\beta n)^2)/\lambda^2` written
   with the two coefficients of :meth:`lighthit.sources.SpectralLightElements.field`
   (field 2 holds :math:`-c_2`).
2. **Kernels of a band** (:func:`band_bundle`): the slice of the order
   :math:`\ge 2` bundle at band :math:`b`.
3. **Basis of a band** (:func:`compile_band`): the axial-slice basis of
   :math:`Q_b` (:func:`lighthit.axial_slices.compile_axial_slices`), or the
   reference lattice of cells.
4. **Application** (:func:`apply_band_group`): the response
   :math:`w_b \eta_b S_d \sum_p K_b \cdot A_{b,p}` of a run of consecutive
   bands (:func:`consecutive_band_groups`). Points equal in every band of the
   run are applied together (:func:`lighthit.basis_response.response_per_band`)
   on ``complex64`` source blocks; the others band by band. Nothing is
   approximated beyond the rounding of the channels. The pair screen of each
   application gets the share :math:`\varepsilon f\, n / (C B)` of the
   tolerance, where :math:`f` is its fraction of the points of its run and
   :math:`n` its number of bands.

Documentation: docs/shower-route.md; the fused bands against separate ones:
``tests/test_hybrid_basis.py``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .axial_slices import compile_axial_slices
from .axial_source import AxisFrame
from .basis_response import response_per_band, response_two_fields

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .hybrid_orders import SourcePiece
    from .shower_basis import ShowerBasis
    from .sources import LightElements, SpectralLightElements

__all__ = ["APPLY_POINTS_PER_GROUP", "BandApplication", "BandSource", "FusionCounts",
           "apply_band_group", "band_bundle", "band_field", "compile_band",
           "consecutive_band_groups"]

#: Points of one fused application: a larger group is split first, before
#: the points shared by its bands are selected, since that selection copies
#: the source blocks of every band of the group. It sets memory and speed
#: only (the sum over the points is the same); not varied in a measurement.
APPLY_POINTS_PER_GROUP = 2048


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
