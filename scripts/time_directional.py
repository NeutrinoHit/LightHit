"""Times of the directional tables and of their apply, quoted in the docstrings.

Best of 5 repeats (``timeit``) after one call that compiles the Numba kernels,
in the synthetic medium:

1. ``DirectionalCache.build`` of a small table: L = L_s = 8, L_A = 3,
   k_max = 2 /m in panels of 0.1 /m with 6 nodes, 16 radii from 4 to 40 m,
   2 frequencies;
2. equation (*) for a source of 64 cells (degree 8, azimuthal degree 2) at
   8 OMs: the numpy definition ``directional_response`` against the fused
   ``PreparedDirectionalKernel.apply``;
3. the fused apply at 64 OMs for 1, 2, 4 and 8 OMs per parallel task
   (``receiver_block``).

Usage::

    PYTHONPATH=src python scripts/time_directional.py
"""
from __future__ import annotations

import timeit
from typing import Callable

import numpy as np

import lighthit as lh
from lighthit._directional_numba import PreparedDirectionalKernel
from lighthit.axial_source import AxialSource, AxisFrame, channel_index
from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache, directional_response

REPEATS = 5
DEGREE = 8
CELLS = 64
OMS = 8


def best_s(call: Callable[[], object]) -> float:
    """Best time of one call, s, after a first call that compiles.

    Parameters
    ----------
    call : callable without arguments

    Returns
    -------
    float
        The shortest of :data:`REPEATS` calls, s.

    Example
    -------
    >>> best_s(lambda: None) < 1.0
    True
    """
    call()
    return min(timeit.repeat(call, number=1, repeat=REPEATS))


def main() -> None:
    """Print the times of steps 1-3.

    Returns
    -------
    None
    """
    medium = lh.synthetic_medium()
    settings = lh.SolverSettings(scattering_degree=DEGREE, spatial_degree=DEGREE,
                                 k_max_per_m=2.0, k_panel_per_m=0.1, k_order=6)
    grid = CacheGrid(np.geomspace(4.0, 40.0, 16), np.array([0.0, 0.07]))

    # 1. the table
    seconds = best_s(lambda: DirectionalCache.build(medium, settings, grid, acceptance_degree=3,
                                                    radial_phase="flight"))
    print(f"DirectionalCache.build, L = {DEGREE}, L_A = 3, 16 radii, 2 frequencies: "
          f"{seconds:.2f} s")
    cache = DirectionalCache.build(medium, settings, grid, acceptance_degree=3,
                                   radial_phase="flight")

    # 2. the apply
    rng = np.random.default_rng(1)
    angular_channels = channel_index(DEGREE, 2)
    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                      first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    source = AxialSource(frame=frame, z_m=np.linspace(-3.0, 3.0, CELLS),
                         transverse_m=rng.normal(size=(CELLS, 2)) * 0.1,
                         channels=(rng.normal(size=(CELLS, len(kept), 2))
                                   + 1j * rng.normal(size=(CELLS, len(kept), 2))),
                         kept=kept, channel_degree=channel_degree, degree=DEGREE,
                         azimuthal_degree=2, reference_ns=0.0, summary={})
    receivers = rng.normal(size=(OMS, 3))
    receivers *= 15.0 / np.linalg.norm(receivers, axis=1)[:, None]
    looks = rng.normal(size=(OMS, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    alpha = np.array([4 * np.pi, 1.3, -0.5, 0.2])
    numpy_s = best_s(lambda: directional_response(
        cache, source, receivers_m=receivers, look_directions=looks, alpha=alpha,
        source_omega_per_ns=grid.omega_per_ns))
    prepared = PreparedDirectionalKernel.from_cache(cache)
    fused_s = best_s(lambda: prepared.apply(
        source, receivers_m=receivers, look_directions=looks, alpha=alpha,
        source_omega_per_ns=grid.omega_per_ns))
    print(f"equation (*), {CELLS} cells, {OMS} OMs: numpy {numpy_s:.3f} s, "
          f"fused {fused_s * 1e3:.2f} ms")

    # 3. OMs per parallel task
    many = rng.normal(size=(8 * OMS, 3))
    many *= 15.0 / np.linalg.norm(many, axis=1)[:, None]
    many_looks = rng.normal(size=(8 * OMS, 3))
    many_looks /= np.linalg.norm(many_looks, axis=1)[:, None]
    for block in (1, 2, 4, 8):
        seconds = best_s(lambda: prepared.apply(
            source, receivers_m=many, look_directions=many_looks, alpha=alpha,
            source_omega_per_ns=grid.omega_per_ns, receiver_block=block))
        print(f"fused, {8 * OMS} OMs, receiver_block = {block}: {seconds * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
