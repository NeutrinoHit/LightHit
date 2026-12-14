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
                             (:math:`c_2 < 0`)
:math:`F^{(0)},\ F^{(2)}`    photons of field 0 and 2 of step       photons nm
                             :math:`i`: :math:`F^{(0)} = c_0`,
                             :math:`F^{(2)} = -c_2`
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
   with the two coefficients of :meth:`lighthit.sources.SpectralLightElements.field`.
   Field 2 holds :math:`F^{(2)} = -c_2 \ge 0`, so the code computes the
   equal form :math:`Q_{b,i} = F^{(0)}_i/\lambda_b^2 - F^{(2)}_i/(\lambda_b^2 n_b^2)`.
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
   approximated beyond the rounding of the channels and the pair screen,
   whose omitted light is bounded by its share of the tolerance: the pair
   screen of each application gets the share :math:`\varepsilon f\, n / (C B)` of the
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

#: Order of the cloud-in-cell element of the reference lattice
#: (``element_order`` of :func:`lighthit.axial_fast.compile_axial_source_fast`,
#: where 2 is the default of :class:`lighthit.axial_source.AxialGrid`).
LATTICE_ELEMENT_ORDER = 2


def band_field(elements: SpectralLightElements, wavelength_nm: float,
               phase_index: float) -> LightElements | None:
    r"""The light :math:`Q_{b,i}` of the steps in one band: threshold and yield of that band.

    .. math::
        Q_{b,i} = \frac{c_{0,i}}{\lambda_b^2} + \frac{c_{2,i}}{\lambda_b^2 n_b^2}
        = \frac{F^{(0)}_i}{\lambda_b^2} - \frac{F^{(2)}_i}{\lambda_b^2 n_b^2},
        \qquad \beta_i n_b > 1,

    with :math:`F^{(0)} = c_0` and :math:`F^{(2)} = -c_2 \ge 0` the photons of
    fields 0 and 2 at the phase index :math:`n_b` (their cones are those of
    band :math:`b`). The code evaluates the second form. Below the threshold,
    :math:`\beta n_b \le 1`, there is no cone and no light.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        Charged steps with wavelength-dependent cones and the two yield
        coefficients :math:`c_0`, :math:`c_2`.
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

    The threshold is :math:`\beta n = 1`: here :math:`0.74 \cdot 1.33 = 0.984 < 1`
    (no cone) and :math:`0.74 \cdot 1.36 = 1.006 > 1`.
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


def band_bundle(bundle: dict, band: int, last_band: int | None = None) -> dict:
    """The bundle of one band, or of the run ``band`` to ``last_band``: coefficients, absorption and speed.

    Parameters
    ----------
    bundle : dict
        A :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle.
    band : int
        Band :math:`b`; the first band of the run.
    last_band : int, optional
        Last band of the run, included; ``band`` if omitted.

    Returns
    -------
    dict
        The same keys; ``coefficients`` of shape :math:`(B', J, L_s + 1, P, 4, W)`
        with :math:`B'` the bands of the run (:math:`J` radial nodes,
        :math:`L_s + 1` source degrees, :math:`P` pair index, 4 coefficients
        of the radial cubic, :math:`W` frequencies; see
        :mod:`lighthit.ge2_kernel_store`), ``absorption`` and ``speed`` of
        shape :math:`(B',)`.

    Example
    -------
    >>> bundle = {"coefficients": np.zeros((3, 2)), "absorption": np.arange(3.0),
    ...           "speed": np.ones(3)}
    >>> band_bundle(bundle, 1)["absorption"].tolist()
    [1.0]
    >>> band_bundle(bundle, 0, last_band=1)["absorption"].tolist()
    [0.0, 1.0]
    """
    stop = (band if last_band is None else last_band) + 1
    return dict(bundle, coefficients=bundle["coefficients"][band:stop],
                absorption=bundle["absorption"][band:stop],
                speed=bundle["speed"][band:stop])


def compile_band(light: LightElements, piece: SourcePiece, *, frame: AxisFrame, basis: ShowerBasis,
                 degree: int, omega_per_ns: np.ndarray, representation: str, lattice_cell_m: float,
                 point_selection: np.ndarray | None = None,
                 geometry_reference: LightElements | None = None) -> AxialSource:
    r"""The basis of one band of one piece (method, step 3).

    The routes call it in the charge pass and the spectrum pass (steps 2 and 6
    of :mod:`lighthit.spectral_hybrid`).

    Parameters
    ----------
    light : lighthit.sources.LightElements
        :func:`band_field`.
    piece : lighthit.hybrid_orders.SourcePiece
        The piece the light belongs to: azimuthal degree, cell size and
        transverse treatment.
    frame : lighthit.axial_source.AxisFrame
        Of the piece, at the largest phase index.
    basis : lighthit.shower_basis.ShowerBasis
        Settings of the axial-slice basis (stencil, time step, fusion).
    degree : int
        :math:`L_s`.
    omega_per_ns : (W,) array
        rad/ns.
    representation : str
        ``"basis"`` or ``"cells"`` (the cloud-in-cell lattice of cell
        ``lattice_cell_m``); anything else is refused.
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

    Raises
    ------
    ValueError
        ``representation`` is neither ``"basis"`` nor ``"cells"``.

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
    if representation not in ("basis", "cells"):
        raise ValueError(f"representation must be 'basis' or 'cells', got {representation!r}")
    if representation == "cells":
        from .axial_fast import compile_axial_source_fast
        compiled = compile_axial_source_fast(
            light, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=lattice_cell_m, element_order=LATTICE_ELEMENT_ORDER, frame=frame)
        if point_selection is not None:
            compiled = replace(compiled, z_m=compiled.z_m[point_selection],
                               transverse_m=compiled.transverse_m[point_selection],
                               channels=compiled.channels[point_selection])
        return compiled
    # The stencils sit on the axis, or on the centroids of the slices of the reference field.
    if geometry_reference is None:
        stencil = dict(stencil_center="axis")
    else:
        stencil = dict(stencil_center="centroid", geometry_reference=geometry_reference)
    return compile_axial_slices(
        light, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
        cell_m=piece.cell_m, axial_order=basis.axial_order,
        transverse=piece.transverse, stencil_m=basis.stencil_m,
        stencil_threshold_m=basis.stencil_threshold_m,
        time_step_ns=basis.time_step_ns, time_deposit=basis.time_deposit, frame=frame,
        point_selection=point_selection,
        channel_dtype=np.complex64 if basis.spectral_fusion else np.complex128, **stencil)


@dataclass(frozen=True)
class BandSource:
    """The compiled basis of one band of one piece and the OMs it reaches.

    Attributes
    ----------
    band : int
        Wavelength band :math:`b`.
    source : lighthit.axial_source.AxialSource
        The basis of the band (:func:`compile_band`).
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
        The order :math:`\ge 2` bundle at all route frequencies, a
        :class:`lighthit.ge2_kernel_store.Ge2KernelStore` bundle:
        ``coefficients`` :math:`(B, J, L_s + 1, P, 4, W)`, ``absorption``
        (1/m) and ``speed`` (m/ns) :math:`(B,)`, ``omega`` rad/ns.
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
        Longest run fused in one application (memory).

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


@dataclass(frozen=True)
class _CommonSplit:
    """The points of a group of bands split into those equal in every band and the others.

    Attributes
    ----------
    shared : list of BandSource or None
        All bands on the points equal in every band; None when there are none.
    separate : list of BandSource
        Every band on the remaining points, one entry per band.
    fraction : float
        Fraction of the points that are equal in every band.
    """
    shared: list[BandSource] | None
    separate: list[BandSource]
    fraction: float


def _point_blocks(entries: list[BandSource]) -> list[tuple[list[BandSource], int]]:
    """Blocks of at most :data:`APPLY_POINTS_PER_GROUP` points of the group, with their sizes.

    The blocks are views of the channels, so no source block is copied.
    """
    count = len(entries[0].source.z_m)
    blocks = []
    for start in range(0, count, APPLY_POINTS_PER_GROUP):
        stop = min(start + APPLY_POINTS_PER_GROUP, count)
        block = [BandSource(item.band, _point_subset(item.source, slice(start, stop), False),
                            item.used) for item in entries]
        blocks.append((block, stop - start))
    return blocks


def _split_common_points(entries: list[BandSource]) -> _CommonSplit | None:
    """Split a group of several bands into the points equal in every band and the rest.

    A point is common when its position is the same in every band. Returns
    None for a single band or when all points are common.
    """
    if len(entries) == 1:
        return None
    first = entries[0]
    points = first.source.points_m()
    common = np.ones(len(points), bool)
    for item in entries[1:]:
        common &= np.all(item.source.points_m() == points, axis=1)
    if np.all(common):
        return None
    shared = None
    if np.any(common):
        shared = [BandSource(item.band, _point_subset(item.source, common, True), item.used)
                  for item in entries]
    separate = [BandSource(item.band, _point_subset(item.source, ~common, True), item.used)
                for item in entries]
    return _CommonSplit(shared=shared, separate=separate, fraction=float(common.mean()))


def _count_points(entries: list[BandSource], counts: FusionCounts) -> None:
    """Record the points of a group applied with a shared geometry (several bands) or alone."""
    if len(entries) > 1:
        counts.shared_points += len(entries[0].source.points_m()) * len(entries)
    else:
        counts.separate_points += len(entries[0].source.z_m)


def _group_bundle(setup: BandApplication, entries: list[BandSource], *, charge: bool) -> dict:
    r"""The kernels of the bands of the group: the charge pass uses :math:`\omega = 0` alone.

    The coefficients come from ``setup.zero_bundle`` (charge) or ``setup.bundle``
    (spectrum), the absorption and the speed from ``setup.bundle``.
    """
    first_band, last_band = entries[0].band, entries[-1].band
    frequencies = slice(0, 1) if charge else slice(None)
    prepared = band_bundle(setup.zero_bundle if charge else setup.bundle, first_band, last_band)
    kernels = band_bundle(setup.bundle, first_band, last_band)
    return dict(prepared, coefficients=prepared["coefficients"][..., frequencies],
                absorption=kernels["absorption"], speed=kernels["speed"],
                omega=setup.omega_per_ns[frequencies])


def _reached_oms(entries: list[BandSource], active: np.ndarray | None, n_oms: int) -> np.ndarray:
    """Indices of the OMs that a point of some band reaches (and that are active, for a spectrum)."""
    selected = np.zeros(n_oms, bool)
    for item in entries:
        selected |= item.used > 0
    if active is not None:
        selected &= active
    return np.flatnonzero(selected)


def _detector_scale(setup: BandApplication, entries: list[BandSource], om_indices: np.ndarray) -> np.ndarray:
    r""":math:`w_b \eta_b S_d` of every band of the group and OM, shape (bands, OMs)."""
    return np.stack([setup.weight_nm[item.band] * setup.efficiency[item.band]
                     * setup.area_m2[om_indices] for item in entries])


def _pair_tolerance_pe(setup: BandApplication, point_fraction: float, n_bands: int) -> float:
    r"""Share of the tolerance of the pair screen: :math:`\varepsilon f n/(C B)`, pe.

    :math:`f` is ``point_fraction``, :math:`n` the bands of the group, :math:`C`
    the pieces and :math:`B` all wavelength bands (``len(setup.weight_nm)``).
    """
    return (setup.tolerance_pe * point_fraction * n_bands
            * (1. / setup.pieces) / len(setup.weight_nm))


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

    Raises
    ------
    ValueError
        ``target`` is a spectrum (two-dimensional) and ``active`` is None.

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
    if active is None and target.ndim == 2:
        raise ValueError("active OMs are required for a spectrum target")
    count = len(entries[0].source.z_m)
    # 1. blocks of points
    if count > APPLY_POINTS_PER_GROUP:
        for block, size in _point_blocks(entries):
            apply_band_group(block, target, setup=setup, counts=counts, active=active,
                             point_fraction=point_fraction * size / count)
        return
    # 2. points equal in every band, and the others
    split = _split_common_points(entries)
    if split is not None:
        if split.shared is not None:
            apply_band_group(split.shared, target, setup=setup, counts=counts, active=active,
                             point_fraction=point_fraction * split.fraction)
        for item in split.separate:
            apply_band_group([item], target, setup=setup, counts=counts, active=active,
                             point_fraction=point_fraction * (1 - split.fraction))
        return
    _count_points(entries, counts)
    # 3. the response of the group on the OMs it reaches
    charge = target.ndim == 1
    om_indices = _reached_oms(entries, None if charge else active, len(setup.receivers_m))
    if not len(om_indices):
        return
    kernels = _group_bundle(setup, entries, charge=charge)
    out_scale = _detector_scale(setup, entries, om_indices)
    tolerance_pe = _pair_tolerance_pe(setup, point_fraction, len(entries))
    receivers = dict(receivers_m=setup.receivers_m[om_indices],
                     look_directions=setup.look_directions[om_indices], alpha=setup.alpha)
    if len(entries) == 1:
        # one band: the two-field response with field 2 weighted zero is the single-field response
        response = response_two_fields(
            kernels, entries[0].source, entries[0].source, **receivers,
            first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=out_scale,
            radial_window_m=setup.radial_window_m, absolute_tolerance_pe=tolerance_pe)
    else:
        response = response_per_band(
            kernels, [item.source for item in entries], **receivers, out_scale=out_scale,
            radial_window_m=setup.radial_window_m, absolute_tolerance_pe=tolerance_pe)
    if charge:
        target[om_indices] += response[0].real
    else:
        target[:, om_indices] += response
