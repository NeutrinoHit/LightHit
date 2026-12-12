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
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`q_0,\ q_2`          ``segments.field0_per_m``,           photons nm/m
                           ``segments.field2_per_m``,
                           densities of the two fields
:math:`s_{0,b},\ s_{2,b}`  ``tables['s0w']``, ``tables['s2w']``  1/nm
:math:`\rho_b`             :math:`q_0 s_{0,b} + q_2 s_{2,b}`,   photons/m
                           density of the segment in band
                           :math:`b`
:math:`A`                  ``areas``, collection area           m\ :sup:`2`
=========================  ===================================  ==================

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

The orientation enters only through the ten arrival moments, so all looks
at one position share the profiles. The quadrature settings have their own
convergence checks (``python scripts/order1_accuracy.py``).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .receiver_first_rows import QuadratureRule

if TYPE_CHECKING:
    from .prompt import PromptConfig, Segments
    from .receiver_geometry import ReceiverGeometry
    from .transport import TransportKernel

#: Tolerance on :math:`g` between the geometry and the medium of a kernel:
#: both come from the same JSON value, so only round-off may differ.
PHASE_FUNCTION_TOLERANCE = 1e-12

#: Level of the OMs computed by order 1 of the segments in
#: ``order1_level`` (0: none, 1: screening only, 2: full).
FULL_LEVEL = 2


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
    """
    charge: np.ndarray
    bins: np.ndarray
    metadata: dict


@lru_cache(maxsize=16)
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
    ``tests/test_track_first_primitive.py`` loads it from the glass bundle.
    """
    from .receiver_geometry import ReceiverGeometry
    geometry = getattr(kernel, '_first_entry_geometry', None)
    if geometry is None:
        if kernel.config.first_entry_tables is None:
            raise FileNotFoundError('first_entry_tables geometry required')
        root = Path(kernel.config.first_entry_tables)
        primary = root / 'geometry-primary'
        directory = primary if (primary / 'manifest.json').exists() else root / 'geometry'
        geometry = ReceiverGeometry.load(directory)
        kernel._first_entry_geometry = geometry
    if not np.isclose(geometry.g, kernel.medium.g, rtol=0, atol=PHASE_FUNCTION_TOLERANCE):
        raise ValueError('geometry CDF belongs to another phase function')
    return geometry


def segment_order1(kernel: TransportKernel, segments: Segments, positions: np.ndarray, looks: np.ndarray,
                   areas: np.ndarray, origins: np.ndarray, work: np.ndarray, tables: dict, polynomial: np.ndarray,
                   edges: np.ndarray,
                   config: PromptConfig, *, compute_bins: bool = True) -> Order1Result:
    """Order 1 of the segments at the OMs ``work``, for the bands of ``tables`` (steps 1-4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with the glass bundle.
    segments : lighthit.prompt.Segments
        Straight segments with their cone, clock and field densities.
    positions, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas : (N,) array
        Collection areas, m\\ :sup:`2`.
    origins : (N,) array
        Clock origins of the OMs, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
    polynomial : (<=4,) array
        Coefficients of the cubic acceptance.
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
    it on the glass bundle.
    """
    from ._receiver_geometry_lookup import sum_linear_pencils
    from ._receiver_segment_numba import segment_pencils
    geometry = geometry_for(kernel)
    R = kernel._receiver_contract()['radius_m']
    edges = np.asarray(edges, float) if compute_bins else np.empty(0)
    count = len(positions)
    charge = np.zeros(count)
    bins = np.zeros((count, max(0, len(edges) - 1)))
    pencils_total = 0
    polynomial = np.pad(np.asarray(polynomial, float), (0, 4 - len(polynomial)))
    work = np.asarray(work, np.int64)
    began = perf_counter()
    along = gauss_legendre(int(config.a_gauss))
    azimuth = gauss_legendre(int(config.phi_gauss))
    log_radii = np.log(geometry.radii_unit * R)
    keys = np.column_stack((positions[work], origins[work]))
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    for shared, key in enumerate(unique):
        indices = work[inverse == shared]
        receiver = np.ascontiguousarray(key[:3])
        origin = float(key[3])
        local_looks = np.ascontiguousarray(looks[indices])
        for band in range(len(tables['mut'])):
            scattering = float(tables['mus'][band])
            extinction = float(tables['mut'][band])
            speed = float(tables['speed'][band])
            if scattering == 0:
                continue
            for i in range(len(segments.length_m)):
                # 1. the density of the segment in the band
                density = (segments.field0_per_m[i] * tables['s0w'][band]
                           + segments.field2_per_m[i] * tables['s2w'][band])
                if density == 0:
                    continue
                # 2. the pencils
                pencils = segment_pencils(
                    receiver=receiver, start=np.ascontiguousarray(segments.start_m[i]),
                    axis=np.ascontiguousarray(segments.direction[i]), length=float(segments.length_m[i]),
                    density=float(density), cone=float(segments.cone_cosine[i]),
                    t0=float(segments.start_ns[i]), dtda=float(segments.ns_per_m[i]), origin=origin, R=R,
                    speed=speed,
                    front_width=float(config.front_width_ns), grade_ratio=float(config.grade_ratio),
                    grade_min=float(config.grade_min), max_relative=float(config.panel_max_relative),
                    phi_panel=float(config.phi_w_panel), phi_uniform=int(config.phi_uniform),
                    max_breaks=int(config.max_a_breaks), ax=along.nodes, aw=along.weights, gx=azimuth.nodes,
                    gw=azimuth.weights, compute_bins=compute_bins)
                # 3. the fold at every look
                folded = sum_linear_pencils(
                    radii=pencils.radii, angles=pencils.angles, clocks=pencils.clocks,
                    source_weight=pencils.weights, direction=pencils.directions, basis_x=pencils.basis_x,
                    looks=local_looks, polynomial=polynomial, edges=edges, R=R, g=geometry.g, log_radii=log_radii,
                    maximum=geometry.path_u_max, max_excess=geometry.max_excess_unit, hit_cdf=geometry.hit_cdf,
                    hit_total=geometry.hit_total, miss_cdf=geometry.miss_cdf, miss_total=geometry.miss_total,
                    extinction_per_m=extinction, scattering_per_m=scattering, speed_m_per_ns=speed)
                # 4. times the collection area
                charge[indices] += areas[indices] * folded.charge
                bins[indices] += areas[indices, None] * folded.bins
                pencils_total += len(pencils.radii)
    metadata = dict(timings=dict(order1_eval_seconds=perf_counter() - began),
                    order1_level=np.where(np.isin(np.arange(count), work), FULL_LEVEL, 0).astype(np.int8),
                    order1_segments_too_close=0, order1_pencils_total=pencils_total,
                    order1_batch_omission=np.zeros((count, 2)), order1_receiver_reference='first-entry',
                    order1_backward_profile='finite sphere geometry CDF',
                    order1_quadrature='continuous segment/cone; glass-grazing splits; linear positive path-CDF moments')
    return Order1Result(charge=charge, bins=bins, metadata=metadata)
