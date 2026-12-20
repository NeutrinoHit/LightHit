r"""Order 1 of straight track segments at the first entry into the glass, from the glass geometry.

Why
---
The tables of the primary muon track and the checks of the grouped route
need order 1 of the original segments, without the pencil grouping of
:mod:`lighthit.receiver_prompt`. Every segment of one band is cut into
point pencils with a Cherenkov cone
(:func:`lighthit._receiver_segment_numba.segment_pencils`); their profiles
come from the glass geometry (:class:`lighthit.receiver_geometry.ReceiverGeometry`)
and are folded linearly in the path
(:func:`lighthit._receiver_geometry_lookup.sum_linear_pencils`). The cone
and the spectrum are those the caller passes, one band at a time.

Notation
--------
.. list-table::
   :header-rows: 1

   * - Symbol
     - Name in the code
     - Unit
   * - :math:`q_0,\ q_2`
     - ``segments.field0_per_m``, ``segments.field2_per_m``, densities of the two fields
     - photons nm/m
   * - :math:`s_{0,b},\ s_{2,b}`
     - ``s0_per_nm``, ``s2_per_nm``
     - 1/nm
   * - :math:`\rho_b`
     - ``density_per_m``, :math:`q_0 s_{0,b} + q_2 s_{2,b}`, density in band :math:`b`
     - photons/m
   * - :math:`A`
     - ``areas``, collection area
     - m\ :sup:`2`
   * - :math:`R`
     - ``radius_m``, glass radius
     - m
   * - :math:`\mu_{t,b},\mu_{s,b}`
     - ``extinction_per_m``, ``scattering_per_m``
     - 1/m
   * - :math:`v_b`
     - ``speed_m_per_ns``, group speed
     - m/ns
   * - :math:`w_p`
     - ``pencils.weights``, pencil light
     - photons
   * - :math:`Q_k,\ B_{kj}`
     - ``charge``, ``bins``
     - photoelectrons

Method
------
For every receiver position and clock (the OMs that share them share the
pencils), every band with scattering and every segment:

1. **Density**: :math:`\rho_b`; a segment without light is skipped.
2. **Pencils** (:func:`lighthit._receiver_segment_numba.segment_pencils`):
   Gauss-Legendre panels along the segment and in the azimuth of the cone,
   graded towards the closest approach, with the settings of the order-1
   quadrature of :class:`lighthit.prompt.PromptConfig`.
3. **Fold** (:func:`lighthit._receiver_geometry_lookup.sum_linear_pencils`):
   the geometry profile of every pencil, attenuated in the band and
   contracted with the acceptance of every look.
4. **Sum**: charge and bins times :math:`A`.

   .. math::
       Q_k = \sum_{b,i} A_k \sum_p w_p P_b(r_p,\theta_p;\hat\ell_k),
       \qquad
       B_{kj} = \sum_{b,i} A_k \sum_p w_p
       \left[C_b(t_{j+1}-t_p)-C_b(t_j-t_p)\right].

   Here :math:`p` runs over the pencils of segment :math:`i` in band
   :math:`b`; :math:`w_p` is its segment density times the quadrature
   weight. :math:`P_b` and :math:`C_b` are the all-time and cumulative
   folded profiles per photon and area, both for the look :math:`\hat\ell_k`.
   :math:`t_p` is the pencil's emission time relative to the OM clock.

The orientation enters only through the ten arrival moments, so all looks
at one position share the profiles. Reflection across the pencil plane
removes odd powers of the transverse component, whose square is determined
by the two in-plane components of the unit arrival direction. The ten
monomials of degree at most three in those two components suffice for
cubic acceptance. The tabulated cumulative profiles are folded piecewise
linearly in path. A band with zero scattering or a segment with zero
density contributes zero. As a segment shrinks away from the glass at
fixed light yield, its spatial integral tends to the cone integral at its
start point, provided the profiles are continuous there. See ``docs/order1.md`` and
``docs/receiver-first-entry.md``. The quadrature settings have their own
convergence checks (``python scripts/order1_accuracy.py``).
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._receiver_geometry_lookup import LookCharges, sum_linear_pencils
from ._receiver_segment_numba import SegmentPencils, segment_pencils
from .receiver_first_rows import QuadratureRule
from .receiver_geometry import ReceiverGeometry

if TYPE_CHECKING:
    from .prompt import PromptConfig, Segments
    from .transport import TransportKernel

#: Tolerance on :math:`g` between the geometry and the medium of a kernel:
#: both come from the same JSON value, so only round-off may differ.
PHASE_FUNCTION_TOLERANCE = 1e-12


class _Order1Level(IntEnum):
    """Codes shared by the segment and grouped routes in ``order1_level``."""

    NONE = 0
    SCREENING = 1
    FULL = 2


#: Level of the OMs computed by order 1 of the segments in ``order1_level``.
FULL_LEVEL = _Order1Level.FULL.value

#: One coefficient for each power from zero through the cubic term.
CUBIC_COEFFICIENTS = 4

#: Number of distinct quadrature orders retained in memory.
QUADRATURE_CACHE_SIZE = 16


class Order1Result(NamedTuple):
    """Order 1 at every OM (:func:`segment_order1`, :func:`lighthit.receiver_prompt.grouped_order1`).

    Attributes
    ----------
    charge : (N,) array
        Charge per OM, photoelectrons before the efficiency.
    bins : (N, E - 1) array
        Charge per OM and time bin.
    metadata : dict
        Timings, levels and counts, written into the numerics of the route.
        The shared record reports zero ``order1_segments_too_close`` and
        ``order1_batch_omission`` for the segment route, which evaluates
        the near segments and applies no batch omission.
    """
    charge: np.ndarray
    bins: np.ndarray
    metadata: dict[str, object]


@dataclass(frozen=True)
class _SharedReceiver:
    """OMs at one position and clock, with their indices and looks."""

    position_m: np.ndarray
    origin_ns: float
    indices: np.ndarray
    looks: np.ndarray


@dataclass(frozen=True)
class _BandOptics:
    """Water coefficients and group speed of one band."""

    scattering_per_m: float
    extinction_per_m: float
    speed_m_per_ns: float


@dataclass(frozen=True)
class _SegmentQuadrature:
    """Gauss-Legendre rules along the segment and around the cone, with panel settings."""

    along: QuadratureRule
    azimuth: QuadratureRule
    config: PromptConfig
    compute_bins: bool


@dataclass(frozen=True)
class _GlassFold:
    """Geometry, acceptance and time edges shared by all the pencil folds."""

    geometry: ReceiverGeometry
    radius_m: float
    log_radii: np.ndarray
    polynomial: np.ndarray
    edges_ns: np.ndarray


@lru_cache(maxsize=QUADRATURE_CACHE_SIZE)
def gauss_legendre(order: int) -> QuadratureRule:
    """Gauss-Legendre nodes and weights on [-1, 1].

    Parameters
    ----------
    order : int
        Number of nodes.

    Returns
    -------
    QuadratureRule

    Example
    -------
    >>> rule = gauss_legendre(2)
    >>> float(rule.weights.sum())
    2.0
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return QuadratureRule(nodes=nodes, weights=weights)


def geometry_for(kernel: TransportKernel) -> ReceiverGeometry:
    """The glass geometry of a kernel, loaded once and kept on the kernel.

    The bundle may hold a finer geometry for the primary track,
    ``geometry-primary``; it is used when present.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        With ``config.first_entry_tables``.

    Returns
    -------
    ReceiverGeometry

    Example
    -------
    ``tests/test_track_first_primitive.py`` exercises the geometry in the
    primary-track route. A synthetic glass bundle has the same phase
    asymmetry as its kernel, and repeated calls share the loaded geometry:

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> geometry = geometry_for(kernel)
    >>> geometry.g == kernel.medium.g and geometry_for(kernel) is geometry
    True
    """
    geometry = getattr(kernel, 'first_entry_geometry', None)
    if geometry is None:
        if kernel.config.first_entry_tables is None:
            raise FileNotFoundError('kernel.config.first_entry_tables must point to a glass geometry bundle')
        root = Path(kernel.config.first_entry_tables)
        primary = root / 'geometry-primary'
        directory = primary if (primary / 'manifest.json').exists() else root / 'geometry'
        geometry = ReceiverGeometry.load(directory)
        kernel.first_entry_geometry = geometry
    if not np.isclose(geometry.g, kernel.medium.g, rtol=0, atol=PHASE_FUNCTION_TOLERANCE):
        raise ValueError(f'geometry g = {geometry.g} differs from medium g = {kernel.medium.g}')
    return geometry


def segment_order1(kernel: TransportKernel, segments: Segments, positions: np.ndarray, looks: np.ndarray,
                   areas: np.ndarray, origins: np.ndarray, work: np.ndarray, tables: dict, polynomial: np.ndarray,
                   edges: np.ndarray,
                   config: PromptConfig, *, compute_bins: bool = True) -> Order1Result:
    r"""Order 1 of the segments at the OMs ``work``, for the bands of ``tables`` (steps 1-4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with the glass bundle.
    segments : lighthit.prompt.Segments
        Straight segments with their cone, clock and field densities.
    positions, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas : (N,) array
        Collection areas, m\ :sup:`2`.
    origins : (N,) array
        Clock origins of the OMs, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        One value per band in each of ``mut`` (extinction, 1/m), ``mus``
        (scattering, 1/m), ``speed`` (group speed, m/ns), and ``s0w``,
        ``s2w`` (two spectral weights, 1/nm). See
        :func:`lighthit.receiver_first_rows.optical_tables`.
    polynomial : (<=4,) array
        Coefficients of the cubic acceptance in ascending powers of the
        cosine of the arriving photon direction to the look. Missing
        high-order coefficients are padded with zeros.
    edges : (E,) array
        Time edges, ns.
    config : lighthit.prompt.PromptConfig
        Quadrature settings.
    compute_bins : bool
        Also the time bins.

    Returns
    -------
    Order1Result

    Example
    -------
    ``tests/test_track_first_primitive.py`` and ``tests/test_order1.py`` run
    it on the glass bundle. With a flat acceptance and two OMs sharing their
    position and clock, doubling the collection area doubles charge and
    bins. Setting :math:`\mu_s=0` gives zero in both.

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> from lighthit.prompt import PromptConfig, Segments
    >>> positions = np.array([[3., 0., 0.], [3., 0., 0.]])
    >>> kernel = example_glass_kernel(positions)
    >>> segments = Segments(
    ...     start_m=np.zeros((1, 3)), direction=np.array([[0., 0., 1.]]),
    ...     length_m=np.ones(1), field0_per_m=np.ones(1), field2_per_m=-np.ones(1),
    ...     cone_cosine=np.array([0.75]), start_ns=np.zeros(1), ns_per_m=np.array([3.5]))
    >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.25], s0w=[1.0], s2w=[0.5])
    >>> options = dict(kernel=kernel, segments=segments, positions=positions,
    ...                looks=np.array([[1., 0., 0.], [1., 0., 0.]]), areas=np.array([1., 2.]),
    ...                origins=np.zeros(2), work=np.arange(2), polynomial=np.ones(1),
    ...                edges=np.array([0., 100.]), config=PromptConfig())
    >>> result = segment_order1(tables=tables, **options)
    >>> bool(result.charge[0] > 0), (result.charge / result.charge[0]).tolist()
    (True, [1.0, 2.0])
    >>> bool(result.bins[0, 0] > 0), (result.bins[:, 0] / result.bins[0, 0]).tolist()
    (True, [1.0, 2.0])
    >>> clear = segment_order1(tables=dict(tables, mus=[0.0]), **options)
    >>> clear.charge.tolist(), clear.bins.tolist()
    ([0.0, 0.0], [[0.0], [0.0]])
    """
    glass = _glass_fold(kernel=kernel, polynomial=polynomial, edges=edges, compute_bins=compute_bins)
    work = np.asarray(work, np.int64)
    count = len(positions)
    charge = np.zeros(count)
    bins = np.zeros((count, max(0, len(glass.edges_ns) - 1)))

    began = perf_counter()
    quadrature = _SegmentQuadrature(
        along=gauss_legendre(int(config.a_gauss)), azimuth=gauss_legendre(int(config.phi_gauss)),
        config=config, compute_bins=compute_bins,
    )
    pencils_total = 0
    for receiver in _shared_receivers(positions=positions, origins=origins, looks=looks, work=work):
        indices = receiver.indices
        for b in range(len(tables['mut'])):
            band = _band_optics(tables, b)
            if band.scattering_per_m == 0:
                continue
            for i in range(len(segments.length_m)):
                # 1. Band density of this segment.
                density_per_m = _band_density(segments=segments, i=i, tables=tables, b=b)
                if density_per_m == 0:
                    continue
                # 2. Point pencils along the segment and around its cone.
                pencils = _segment_pencils(
                    segments=segments, i=i, density_per_m=density_per_m, receiver=receiver,
                    radius_m=glass.radius_m, speed_m_per_ns=band.speed_m_per_ns, quadrature=quadrature,
                )
                if not len(pencils.radii):
                    continue
                # 3. Fold the pencils with the water and each look.
                folded = _fold_pencils(pencils=pencils, band=band, looks=receiver.looks, glass=glass)
                # 4. Sum with the area of each OM.
                charge[indices] += areas[indices] * folded.charge
                bins[indices] += areas[indices, None] * folded.bins
                pencils_total += len(pencils.radii)

    metadata = _order1_metadata(
        count=count, work=work, pencils_total=pencils_total, seconds=perf_counter() - began,
    )
    return Order1Result(charge=charge, bins=bins, metadata=metadata)


def _glass_fold(
    *, kernel: TransportKernel, polynomial: np.ndarray, edges: np.ndarray, compute_bins: bool,
) -> _GlassFold:
    """Prepare the radius grid in metres, the cubic acceptance and the bin edges."""
    geometry = geometry_for(kernel)
    radius_m = kernel.receiver_contract()['radius_m']
    edges_ns = np.asarray(edges, float) if compute_bins else np.empty(0)
    coefficients = np.pad(np.asarray(polynomial, float), (0, CUBIC_COEFFICIENTS - len(polynomial)))
    return _GlassFold(
        geometry=geometry, radius_m=radius_m, log_radii=np.log(geometry.radii_unit * radius_m),
        polynomial=coefficients, edges_ns=edges_ns,
    )


def _shared_receivers(
    *, positions: np.ndarray, origins: np.ndarray, looks: np.ndarray, work: np.ndarray,
) -> Iterator[_SharedReceiver]:
    """Group equal positions and clock origins in the order returned by np.unique."""
    keys = np.column_stack((positions[work], origins[work]))
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    for j, key in enumerate(unique):
        indices = work[inverse == j]
        yield _SharedReceiver(
            position_m=np.ascontiguousarray(key[:3]), origin_ns=float(key[3]),
            indices=indices, looks=np.ascontiguousarray(looks[indices]),
        )


def _band_optics(tables: dict, b: int) -> _BandOptics:
    """Read the optics of band b from the caller's table columns."""
    return _BandOptics(
        scattering_per_m=float(tables['mus'][b]), extinction_per_m=float(tables['mut'][b]),
        speed_m_per_ns=float(tables['speed'][b]),
    )


def _band_density(*, segments: Segments, i: int, tables: dict, b: int) -> float:
    """Step 1: photons per metre, rho_b = q_0 s_0b + q_2 s_2b."""
    s0_per_nm = tables['s0w'][b]
    s2_per_nm = tables['s2w'][b]
    return segments.field0_per_m[i] * s0_per_nm + segments.field2_per_m[i] * s2_per_nm


def _segment_pencils(
    *, segments: Segments, i: int, density_per_m: float, receiver: _SharedReceiver,
    radius_m: float, speed_m_per_ns: float, quadrature: _SegmentQuadrature,
) -> SegmentPencils:
    """Step 2: quadrature nodes along the segment and around the Cherenkov cone.

    The kernel takes segment nodes and weights as ``ax``, ``aw`` and
    azimuth nodes and weights as ``gx``, ``gw``. Its emission time at
    distance :math:`a` along the segment is ``t0 + a * dtda`` in ns.
    """
    config = quadrature.config
    return segment_pencils(
        receiver=receiver.position_m,
        start=np.ascontiguousarray(segments.start_m[i]),
        axis=np.ascontiguousarray(segments.direction[i]),
        length=float(segments.length_m[i]),
        density=float(density_per_m),
        cone=float(segments.cone_cosine[i]),
        t0=float(segments.start_ns[i]),
        dtda=float(segments.ns_per_m[i]),
        origin=receiver.origin_ns,
        R=radius_m,
        speed=speed_m_per_ns,
        front_width=float(config.front_width_ns),
        grade_ratio=float(config.grade_ratio),
        grade_min=float(config.grade_min),
        max_relative=float(config.panel_max_relative),
        phi_panel=float(config.phi_w_panel),
        phi_uniform=int(config.phi_uniform),
        max_breaks=int(config.max_a_breaks),
        ax=quadrature.along.nodes,
        aw=quadrature.along.weights,
        gx=quadrature.azimuth.nodes,
        gw=quadrature.azimuth.weights,
        compute_bins=quadrature.compute_bins,
    )


def _fold_pencils(
    *, pencils: SegmentPencils, band: _BandOptics, looks: np.ndarray, glass: _GlassFold,
) -> LookCharges:
    """Step 3: sum the attenuated pencil profiles against the cubic acceptance."""
    geometry = glass.geometry
    return sum_linear_pencils(
        radii=pencils.radii, angles=pencils.angles, clocks=pencils.clocks,
        source_weight=pencils.weights, direction=pencils.directions, basis_x=pencils.basis_x,
        looks=looks, polynomial=glass.polynomial, edges=glass.edges_ns, R=glass.radius_m,
        g=geometry.g, log_radii=glass.log_radii, maximum=geometry.path_u_max,
        max_excess=geometry.max_excess_unit, hit_cdf=geometry.hit_cdf,
        hit_total=geometry.hit_total, miss_cdf=geometry.miss_cdf, miss_total=geometry.miss_total,
        extinction_per_m=band.extinction_per_m, scattering_per_m=band.scattering_per_m,
        speed_m_per_ns=band.speed_m_per_ns,
    )


def _order1_metadata(*, count: int, work: np.ndarray, pencils_total: int, seconds: float) -> dict[str, object]:
    """Record the order-1 coverage, quadrature and evaluation time."""
    return dict(
        timings=dict(order1_eval_seconds=seconds),
        order1_level=np.where(np.isin(np.arange(count), work), FULL_LEVEL, _Order1Level.NONE.value).astype(np.int8),
        order1_segments_too_close=0,
        order1_pencils_total=pencils_total,
        order1_batch_omission=np.zeros((count, 2)),
        order1_receiver_reference='first-entry',
        order1_backward_profile='finite sphere geometry CDF',
        order1_quadrature='continuous segment/cone; glass-grazing splits; linear positive path-CDF moments',
    )
