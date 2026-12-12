"""Time the compiled kernels of the joint source and its compilation by ``chunk``.

A synthetic shower packet: 2349 steps of 1 mm to 5 cm, directions spread
about +z by a Gaussian of 0.5 rad per component, beta from 0.75 to 1, at the
32 wavelength nodes of ``direct_ring.example_kernel`` with n = 1.35, moments
to L = 32, M = 4 (the degrees of the route), seed 1. The size of the largest
shower packet of ``notebooks/muon_secondaries.ipynb``.

* ``direction_harmonics``: Y_lm of the 4698 chord nodes;
* ``accumulate_cone_moments``: their light and cone moments into 98 cells at
  32 bands;
* ``compile_joint_source`` with ``chunk`` from the arguments (default 512 to
  65536), on the grid of the route.

Each the best mean of 5 repeats of 5 calls, after one call that compiles.

Usage::

    NUMBA_NUM_THREADS=1 python scripts/time_joint_source.py
    NUMBA_NUM_THREADS=1 python scripts/time_joint_source.py --chunk 1024 4096 16384
"""
from __future__ import annotations

import argparse
import timeit

import numpy as np

from lighthit.axial_fast import harmonic_layout
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon.joint_source import accumulate_cone_moments, compile_joint_source, direction_harmonics
from lighthit.sources import SpectralLightElements

STEPS = 2349
CELLS = 98
REPEATS, CALLS = 5, 5


def best_ms(call) -> float:
    """Best mean time of one call over the repeats, ms."""
    call()
    return 1e3 * min(timeit.repeat(call, repeat=REPEATS, number=CALLS)) / CALLS


def packet(rng: np.random.Generator) -> SpectralLightElements:
    """The synthetic shower packet of the module docstring."""
    direction = np.column_stack((rng.normal(0.0, 0.5, STEPS), rng.normal(0.0, 0.5, STEPS), np.ones(STEPS)))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(1e-3, 5e-2, STEPS)
    start = rng.normal(0.0, 0.3, (STEPS, 3)) + np.outer(rng.uniform(0.0, 3.0, STEPS), [0.0, 0.0, 1.0])
    beta = rng.uniform(0.75, 1.0, STEPS)
    start_ns = start[:, 2] / C_VACUUM_M_PER_NS
    return SpectralLightElements(start_m=start, direction=direction, length_m=length, start_ns=start_ns,
                                 end_ns=start_ns + length / (beta * C_VACUUM_M_PER_NS), beta=beta,
                                 coefficient0=3.7e4 * length, coefficient2=-3.7e4 * length / beta ** 2,
                                 row_index=np.arange(STEPS), uid=np.ones(STEPS, int), cone_model="spectral")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--chunk", type=int, nargs="*", default=[512, 1024, 4096, 16384, 65536])
    args = parser.parse_args()
    rng = np.random.default_rng(1)
    source = packet(rng)
    wavelength_nm = np.linspace(300.0, 600.0, 32)
    phase_index = np.full(32, 1.35)
    layout = harmonic_layout(32, 4)

    nodes = 2 * STEPS
    vectors = np.ascontiguousarray(np.repeat(source.direction, 2, axis=0))
    print(f"direction_harmonics, {nodes} nodes, L = 32, M = 4: "
          f"{best_ms(lambda: direction_harmonics(vectors, layout.degree_start, layout.recurrence_a, layout.recurrence_b, 4)):.2f} ms")

    harmonics = direction_harmonics(vectors, layout.degree_start, layout.recurrence_a, layout.recurrence_b, 4)
    cones = np.tile(1 / (np.repeat(source.beta, 2) * 1.35), (32, 1))
    light = rng.uniform(0.0, 1.0, (32, nodes))
    cell = np.sort(rng.integers(0, CELLS, nodes))

    def accumulate():
        accumulate_cone_moments(harmonics, cones, light, cell, layout.degree_start,
                                np.zeros((32, CELLS, len(layout.kept))), np.zeros((32, CELLS)))

    print(f"accumulate_cone_moments, {nodes} nodes, {CELLS} cells, 32 bands: {best_ms(accumulate):.2f} ms")

    for chunk in args.chunk:
        def compile_once():
            compile_joint_source(source, wavelength_nm, phase_index, z_step_m=0.25, mu_step=np.inf,
                                 tau_step_ns=0.5, transverse_step_m=0.1, degree=32, azimuthal_degree=4,
                                 chunk=chunk)
        print(f"compile_joint_source, chunk {chunk}: {best_ms(compile_once):.2f} ms")


if __name__ == "__main__":
    main()
