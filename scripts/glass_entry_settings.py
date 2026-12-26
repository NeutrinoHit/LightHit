"""Measure the resolutions of the glass entry: profile, fold, vertex and adjoint tables.

Every number quoted in the docstrings of :mod:`lighthit.receiver_first`,
:mod:`lighthit.receiver_first_fold`, :mod:`lighthit.receiver_vertex` and
:mod:`lighthit.receiver_adjoint` about their default resolutions and times
comes from this script. It uses the synthetic medium
(:func:`lighthit.medium.synthetic_medium`) and a glass radius of 0.216 m;
no calibration data.

Usage::

    PYTHONPATH=src python scripts/glass_entry_settings.py            # all
    PYTHONPATH=src python scripts/glass_entry_settings.py profile    # one part

Parts: ``profile`` (path grid and rules of a profile, its time), ``fold``
(quadrature order of the fold), ``vertex`` (resolutions of the vertex, its
time), ``adjoint`` (the exterior tables against forward pencils), ``near_glass``
(where the finite Legendre series makes the response negative).
"""
from __future__ import annotations

import sys
from dataclasses import replace
from time import perf_counter

import numpy as np
from scipy.interpolate import CubicSpline

from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache
from lighthit.green import SolverSettings
from lighthit.medium import Medium, synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_adjoint import (ballistic_moments, galerkin_operators, normalized_legendre,
                                       solve_exterior)
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_fold import fold_first_entry
from lighthit.receiver_vertex import ReceiverVertexConfig, first_entry_vertex

#: Glass radius of the measurements, m.
RADIUS_M = 0.216


def largest_relative_change(value: np.ndarray, reference: np.ndarray) -> float:
    """max |value - reference| / max |reference|."""
    return float(np.max(np.abs(value - reference)) / np.max(np.abs(reference)))


def profile() -> None:
    """Path grid and rules of first_entry_profile against a doubled resolution, and its time."""
    medium = synthetic_medium()
    cases = [(6 * RADIUS_M, np.cos(0.7)), (6 * RADIUS_M, 1.0), (20 * RADIUS_M, np.cos(2.8))]

    def charge(distance_m, cosine, **resolution):
        row = first_entry_profile(SphereSurface(RADIUS_M), distance_m=distance_m,
                                  direction_cosine=cosine, g=medium.g,
                                  max_path_m=distance_m + 300.0, **resolution)
        return fold_first_entry(row, extinction_per_m=[medium.extinction_per_m],
                                scattering_per_m=[medium.scattering_per_m],
                                speed_m_per_ns=[medium.speed_m_per_ns],
                                spectral_weights=[[1.0, 0.0]]).charge[0]

    for name, finer in [("path_nodes 256 -> 512", dict(path_nodes=512)),
                        ("path_order 8 -> 16", dict(path_order=16)),
                        ("scatter_order 16 -> 32", dict(scatter_order=32))]:
        changes = [largest_relative_change(charge(r, c), charge(r, c, **finer)) for r, c in cases]
        print(f"profile {name}: largest change of the ten folded moments {max(changes):.1e}")
    first_entry_profile(SphereSurface(RADIUS_M), distance_m=6 * RADIUS_M, direction_cosine=0.5,
                        g=medium.g, max_path_m=300.0)
    began = perf_counter()
    repeats = 20
    for c in np.linspace(-0.95, 0.95, repeats):
        first_entry_profile(SphereSurface(RADIUS_M), distance_m=6 * RADIUS_M, direction_cosine=c,
                            g=medium.g, max_path_m=300.0)
    print(f"profile with the defaults: {(perf_counter() - began) / repeats * 1e3:.0f} ms per pencil")


def fold() -> None:
    """Quadrature order of fold_first_entry: 8 against 16."""
    medium = synthetic_medium()
    row = first_entry_profile(SphereSurface(RADIUS_M), distance_m=6 * RADIUS_M,
                              direction_cosine=np.cos(0.7), g=medium.g, max_path_m=300.0)
    options = dict(extinction_per_m=[medium.extinction_per_m],
                   scattering_per_m=[medium.scattering_per_m],
                   speed_m_per_ns=[medium.speed_m_per_ns], spectral_weights=[[1.0, 0.0]],
                   time_edges_ns=np.geomspace(1.0, 1000.0, 30))
    eight = fold_first_entry(row, **options)
    sixteen = fold_first_entry(row, **options, quadrature_order=16)
    print(f"fold quadrature_order 8 -> 16: charge {largest_relative_change(eight.charge, sixteen.charge):.1e}, "
          f"cumulative {largest_relative_change(eight.cumulative, sixteen.cumulative):.1e}")


def glass_table(config: ReceiverVertexConfig) -> np.ndarray:
    """Directional table of the glass at 3, 10 and 30 m, omega = 0 and 0.1 rad/ns, lambda <= 1."""
    settings = SolverSettings(scattering_degree=96, spatial_degree=8, k_max_per_m=6.0,
                              k_panel_per_m=0.04, k_order=8)
    cache = DirectionalCache.build(medium=synthetic_medium(), settings=settings,
                                   grid=CacheGrid(np.array([3.0, 10.0, 30.0]), np.array([0.0, 0.1])),
                                   acceptance_degree=1, receiver_surface=SphereSurface(RADIUS_M), receiver_config=config,
                                   radial_phase="flight")
    return cache.coefficients


def vertex() -> None:
    """Resolutions of the vertex: orders 1 and >= 2 of a small glass table against finer ones."""
    base = ReceiverVertexConfig()
    reference = glass_table(replace(base, angular_pairs=128, radial_nodes=800))
    for name, config in [("defaults (64 pairs, 400 nodes)", base),
                         ("96 pairs", replace(base, angular_pairs=96)),
                         ("128 pairs, 400 nodes", replace(base, angular_pairs=128)),
                         ("128 pairs, 200 nodes", replace(base, angular_pairs=128, radial_nodes=200)),
                         ("128 pairs, 800 nodes, radial_grading 1",
                          replace(base, angular_pairs=128, radial_nodes=800, radial_grading=1.0)),
                         ("32 return angles", replace(base, return_angle_nodes=32)),
                         ("128 return path nodes", replace(base, return_path_nodes=128))]:
        table = glass_table(config)
        changes = [largest_relative_change(table[..., order], reference[..., order]) for order in (0, 1)]
        print(f"glass table, {name}, against 128 pairs and 800 nodes: "
              f"order 1 {changes[0]:.1e}, order >= 2 {changes[1]:.1e}")
    medium = synthetic_medium()
    k = np.linspace(0.0, 12.0, 200)
    began = perf_counter()
    first_entry_vertex(k=k, omega_per_ns=0.0, medium=medium, surface=SphereSurface(RADIUS_M),
                       scattering_degree=96, acceptance_degree=3, config=replace(base, angular_pairs=96))
    print(f"vertex of one frequency (96 pairs, lambda <= 3, 200 k nodes): {perf_counter() - began:.1f} s")


def forward_moments(medium: Medium, distance_m: float, degrees: int, *, nodes: int = 64) -> np.ndarray:
    """Moments int P_j(mu) Q1(mu) dmu of order 1 by forward pencils, ``nodes`` Gauss nodes on each side of the
    edge of the glass cone (64 against 128 nodes: 0.01-0.12 %, printed by :func:`adjoint`)."""
    edge = -np.sqrt(1 - (RADIUS_M / distance_m) ** 2)
    x, w = np.polynomial.legendre.leggauss(nodes)
    mu = np.concatenate([(edge + 1) / 2 * x + (edge - 1) / 2, (1 - edge) / 2 * x + (1 + edge) / 2])
    weights = np.concatenate([w * (edge + 1) / 2, w * (1 - edge) / 2])
    charge = []
    for cosine in mu:
        row = first_entry_profile(SphereSurface(RADIUS_M), distance_m=distance_m, direction_cosine=-cosine,
                                  g=medium.g, max_path_m=distance_m + 300.0)
        charge.append(fold_first_entry(row, extinction_per_m=[medium.extinction_per_m],
                                       scattering_per_m=[medium.scattering_per_m],
                                       speed_m_per_ns=[medium.speed_m_per_ns],
                                       spectral_weights=[[1.0, 0.0]]).charge[0, 0])
    return normalized_legendre(mu, 0, np.arange(degrees)).T @ (weights * np.asarray(charge))


def adjoint() -> None:
    """Order 0 quadrature, and order 1 of the exterior solve against forward pencils (reciprocity)."""
    radii = np.array([0.3, 1.0, 3.0, 10.0, 30.0])
    modes = galerkin_operators(0, 4).modes
    order0 = [ballistic_moments(radii, glass_radius_m=RADIUS_M, sigma_t_per_m=synthetic_medium().extinction_per_m + 0j,
                                acceptance_degree=0, modes=modes, quadrature_order=n) for n in (64, 512)]
    print(f"order 0, ballistic_quadrature 64 -> 512 at 0.3..30 m: {largest_relative_change(*order0):.1e}")
    distance_m = 3.0
    fields = [solve_exterior(synthetic_medium(), RADIUS_M, 0, angular_pairs=96, radial_nodes=nodes,
                             farthest_m=30.0, omega_per_ns=0.0, exterior_relative_bound=1e-10)
              for nodes in (600, 1200)]
    at = [CubicSpline(np.log(f.radii_m), f.components, axis=0)(np.log(radii)) for f in fields]
    print(f"exterior solve, 96 pairs, radial_nodes 600 -> 1200 at 0.3..30 m: "
          f"order 1 {largest_relative_change(at[0][..., 1], at[1][..., 1]):.1e}, "
          f"order >= 2 {largest_relative_change(at[0][..., 2], at[1][..., 2]):.1e}")
    for g in (0.0, 0.5, 0.9):
        medium = replace(synthetic_medium(), g=g)
        forward = forward_moments(medium, distance_m, 4)
        finer = forward_moments(medium, distance_m, 4, nodes=128)
        print(f"forward pencils, g = {g}, 64 -> 128 nodes per side: {np.abs(forward / finer - 1).min():.1e} .. "
              f"{np.abs(forward / finer - 1).max():.1e}")
        for pairs, nodes in ((24, 300), (96, 600), (192, 600)):
            solution = solve_exterior(medium, RADIUS_M, 0, angular_pairs=pairs, radial_nodes=nodes,
                                      farthest_m=distance_m, omega_per_ns=0.0, exterior_relative_bound=1e-10)
            h1 = CubicSpline(np.log(solution.radii_m), solution.components[:, :, 1], axis=0)(np.log(distance_m))
            adjoint_moments = h1[:4].real / (2 * np.sqrt(np.pi))
            deviation = np.abs(adjoint_moments / forward - 1)
            print(f"adjoint order 1, g = {g}, {pairs} pairs, {nodes} nodes: "
                  f"moments j = 0..3 within {deviation.min():.1e} .. {deviation.max():.1e} of forward pencils")


def near_glass() -> None:
    """Distance from the glass up to which the angular mean of the exterior solve is negative."""
    for pairs in (24, 48, 96, 192):
        solution = solve_exterior(synthetic_medium(), RADIUS_M, 0, angular_pairs=pairs, radial_nodes=600,
                                  farthest_m=30.0, omega_per_ns=0.0, exterior_relative_bound=1e-10)
        extents = []
        for order in (1, 2):
            negative = solution.radii_m[solution.components[:, 0, order].real < 0]
            extents.append(f"up to {negative.max() - RADIUS_M:.3f} m from the glass" if len(negative) else "nowhere")
        print(f"near glass, {pairs} pairs: order 1 negative {extents[0]}, order >= 2 {extents[1]}")


PARTS = dict(profile=profile, fold=fold, vertex=vertex, adjoint=adjoint, near_glass=near_glass)

if __name__ == "__main__":
    for part in sys.argv[1:] or list(PARTS):
        PARTS[part]()
