"""Times of the hot functions of the axial source, quoted in their comments.

A synthetic needle of 20000 elements (1.2 m along the axis, 0.08 m across,
directions spread by 0.4 about it) at the source degree L = 32 with |m| <= 4
(277 channels) and 65 frequencies up to 1.2 rad/ns, the setting of the shower
route (docs/route-speed.md), on cells of 0.12 m. Best of ``REPEATS`` after
one call that compiles the Numba kernels:

1. ``cone_harmonics_fast`` (``real_harmonics_kept_into`` in a Numba loop) against
   its numpy reference ``cone_harmonics``, for the 20000 directions;
2. ``accumulate_cell_channels`` for one block of 16384 elements (the default
   ``chunk``) and two chord nodes;
3. ``compile_axial_source_fast`` against ``AxialSource.of`` for the event.

Usage::

    PYTHONPATH=src python scripts/time_axial_source.py
"""
from __future__ import annotations

import timeit

import numpy as np
from scipy.sparse import coo_matrix

from lighthit.axial_fast import (accumulate_cell_channels, compile_axial_source_fast,
                                 cone_harmonics_fast)
from lighthit.axial_source import (AxialGrid, AxialSource, AxisFrame, cone_harmonics,
                                   deposit_on_lattice)
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.g4_source import LightElements, SourceContract

REPEATS = 3
ELEMENTS = 20000
DEGREE = 32
AZIMUTHAL_DEGREE = 4
OMEGA_PER_NS = np.linspace(0.0, 1.2, 65)
CELL_M = 0.12
BLOCK = 16384


def best_s(call, repeats: int = REPEATS) -> float:
    """Best time of one call, s, after a first call."""
    call()
    return min(timeit.repeat(call, number=1, repeat=repeats))


def needle(count: int, seed: int = 5) -> LightElements:
    """Elements long along z, thin across, with a spread of directions."""
    rng = np.random.default_rng(seed)
    start = np.column_stack((rng.normal(scale=0.08, size=count),
                             rng.normal(scale=0.08, size=count),
                             rng.normal(scale=1.2, size=count)))
    direction = rng.normal(scale=0.4, size=(count, 3))
    direction[:, 2] += 1.0
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(0.002, 0.01, count)
    times = (start[:, 2] - start[:, 2].min()) / C_VACUUM_M_PER_NS + rng.uniform(0, 2.0, count)
    return LightElements(start, direction, length, rng.uniform(1.0, 4.0, count),
                         np.full(count, 1 / 1.35), times, times + length / 0.22,
                         np.arange(count), np.zeros(count, np.int64),
                         SourceContract(), {"synthetic": True})


def main() -> None:
    elements = needle(ELEMENTS)
    frame = AxisFrame.of(elements)
    local = frame.rotate(elements.direction)

    # 1. the cone harmonics
    numba_s = best_s(lambda: cone_harmonics_fast(
        DEGREE, local_directions=local, cone_cosine=elements.cone_cosine,
        azimuthal_degree=AZIMUTHAL_DEGREE))
    numpy_s = best_s(lambda: cone_harmonics(
        DEGREE, local_directions=local, cone_cosine=elements.cone_cosine,
        azimuthal_degree=AZIMUTHAL_DEGREE))
    print(f"cone harmonics, {ELEMENTS} directions, L = {DEGREE}, M = {AZIMUTHAL_DEGREE}: "
          f"numba {numba_s * 1e3:.1f} ms, numpy {numpy_s * 1e3:.1f} ms")

    # 2. the sum cell by cell for one block, as compile_axial_source_fast builds it
    cells = deposit_on_lattice(elements, frame, AxialGrid(cell_m=CELL_M))
    nodes, corners, _ = cells.cell.shape
    piece = slice(0, BLOCK)
    angular = cone_harmonics_fast(DEGREE, local_directions=local[piece],
                                  cone_cosine=elements.cone_cosine[piece],
                                  azimuthal_degree=AZIMUTHAL_DEGREE)
    link_column = (np.arange(nodes)[:, None, None] * BLOCK
                   + np.arange(BLOCK)[None, None, :]).repeat(corners, axis=1)
    spread = coo_matrix(
        ((elements.photons[piece][None, None, :] * cells.weight[:, :, piece]).reshape(-1),
         (cells.cell[:, :, piece].reshape(-1), link_column.reshape(-1))),
        shape=(len(cells.centre_m), BLOCK * nodes)).tocsr()
    table = np.zeros((len(cells.centre_m), angular.shape[1], len(OMEGA_PER_NS)), complex)
    seconds = best_s(lambda: accumulate_cell_channels(
        spread, angular=angular, node_elements=np.tile(np.arange(BLOCK), nodes),
        times_ns=cells.time_ns[:, piece].reshape(-1), omega_per_ns=OMEGA_PER_NS,
        reference_ns=0.0, out=table, link_chunk=8192))
    print(f"accumulate_cell_channels, {BLOCK} elements, {nodes} nodes, "
          f"{len(cells.centre_m)} cells, {len(OMEGA_PER_NS)} frequencies: {seconds:.2f} s")

    # 3. the whole source, cell by cell against the numpy reference
    options = dict(azimuthal_degree=AZIMUTHAL_DEGREE, cell_m=CELL_M, frame=frame)
    fast_s = best_s(lambda: compile_axial_source_fast(elements, DEGREE, OMEGA_PER_NS,
                                                      **options))
    reference_s = best_s(lambda: AxialSource.of(elements, DEGREE, OMEGA_PER_NS, **options),
                         repeats=1)
    print(f"axial source, {ELEMENTS} elements: compile_axial_source_fast {fast_s:.2f} s, "
          f"AxialSource.of {reference_s:.2f} s")


if __name__ == "__main__":
    main()
