"""Times of the hot functions of the point solver, quoted in their docstrings.

Best of 5 repeats (``timeit``) after one call that compiles the Numba kernels:

1. ``lighthit.angular.angular_components`` with the defaults of
   ``SolverSettings`` (1200 nodes in k, L = 96, J = 160), NumPy backend;
2. the free moments with the NumPy and the Numba backend, at the defaults of
   the point solver (1200 nodes, N = 160) and at those of the table builds of
   ``KernelConfig`` (k_max = 8 /m, panels of 0.04 /m with 10 nodes: 2000
   nodes, N = L = 96), at omega = 0 and 1.2 rad/ns;
3. one call of ``lighthit.single_fast.single_spectrum_integrand`` with 17
   frequencies, isotropic flash and directed photon;
4. ``PointGreenSolver.solve`` with the defaults at 7 frequencies and 3
   detectors, directed photon and isotropic flash.

Usage::

    PYTHONPATH=src python scripts/time_green_kernels.py
"""
from __future__ import annotations

import timeit

import numpy as np

import lighthit as lh
from lighthit._angular_numba import free_moments_numba
from lighthit.angular import angular_components, complex_extinction, free_moments_numpy
from lighthit.single import spheroid_rule
from lighthit.single_fast import single_spectrum_integrand

REPEATS = 5


def best_s(call, number: int = 1) -> float:
    """Best time of one call, s, after a first call."""
    call()
    return min(timeit.repeat(call, number=number, repeat=REPEATS)) / number


def main() -> None:
    medium = lh.synthetic_medium()
    settings = lh.SolverSettings()
    nodes = settings.quadrature().k_per_m

    # 1. one frequency of the angular system
    seconds = best_s(lambda: angular_components(
        nodes, 0.1, medium, scattering_degree=settings.scattering_degree,
        output_degree=settings.spatial_degree))
    print(f"angular_components, defaults, omega = 0.1: {seconds * 1e3:.1f} ms")

    # 2. free moments, NumPy against Numba
    tables = lh.SolverSettings(scattering_degree=96, spatial_degree=96, k_max_per_m=8.0,
                               k_panel_per_m=0.04, k_order=10).quadrature().k_per_m
    for label, k_per_m, degree in (("point solver", nodes, 160), ("table builds", tables, 96)):
        for omega in (0.0, 1.2):
            d0 = complex_extinction(medium, omega)
            numpy_s = best_s(lambda: free_moments_numpy(k_per_m, d0, degree))
            numba_s = best_s(lambda: free_moments_numba(k_per_m, d0, degree))
            print(f"free moments, {label} ({len(k_per_m)} nodes, N = {degree}), "
                  f"omega = {omega}: numpy {numpy_s * 1e3:.1f} ms, numba {numba_s * 1e3:.1f} ms")

    # 3. the integrand of order 1
    rule_nodes, rule_weights = spheroid_rule()
    omega = np.linspace(0.0, 0.3, 17)
    for label, cosine in (("isotropic", np.nan), ("directed", 0.5)):
        # positional, as lighthit.single calls the compiled kernel
        seconds = best_s(lambda: single_spectrum_integrand(
            25.0, 20.0, cosine, medium.speed_m_per_ns, medium.scattering_per_m,
            medium.extinction_per_m, medium.g, rule_nodes, rule_weights, omega), number=2000)
        print(f"single_spectrum_integrand, {label}, 17 frequencies: {seconds * 1e6:.2f} us")

    # 4. one solve of the point solver
    solver = lh.PointGreenSolver(medium, settings)
    omega = np.linspace(0.0, 0.3, 7)
    detectors_m = np.array([[8.0, 3.0, 6.0], [20.0, 0.0, 0.0], [0.0, 5.0, -30.0]])
    for label, direction in (("directed", (0.0, 0.0, 1.0)), ("isotropic", None)):
        seconds = best_s(lambda: solver.solve(omega, detectors_m, direction=direction))
        print(f"PointGreenSolver.solve, defaults, 7 frequencies, 3 detectors, {label}: "
              f"{seconds:.2f} s")


if __name__ == "__main__":
    main()
