"""Time order 1 on the source of ``notebooks/order1.ipynb`` through its public entries.

The notebook cells are run without their figures; then, at the notebook OM,

* ``prompt_pencils.compress``: steps 1-4 of the pencils (one range of cells, one thread);
* ``FirstEntryAtlas.pencil_groups``: the groups;
* ``FirstEntryAtlas.sum_groups``: their lookup into 79 bins of 1 ns;
* ``SpectralFirstEntry.sum_groups``: the same groups on the band tables of the
  notebook water (``charge_bounds`` and ``sum_band_groups``), every group on
  the fine paths (``relative_tolerance=0``);

each the best mean of 5 repeats of 5 calls. The kernels without a public
entry of their own are timed by ``scripts/time_order1_kernels.py``.

Usage::

    NUMBA_NUM_THREADS=1 python scripts/time_order1.py
"""
from __future__ import annotations

import contextlib
import io
import timeit
from pathlib import Path

import nbformat
import numpy as np

from lighthit.prompt_pencils import compress
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig

ROOT = Path(__file__).resolve().parents[1]


def notebook_namespace() -> dict:
    """The variables of the notebook after its code cells, figures skipped and prints silenced."""
    notebook = nbformat.read(ROOT / "notebooks" / "order1.ipynb", as_version=4)
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for cell in notebook.cells:
            if cell.cell_type != "code":
                continue
            lines = [line for line in cell.source.splitlines()
                     if not line.startswith(("%", "figures."))]
            exec("\n".join(lines), namespace)
    return namespace


def band_tables(names: dict):
    """Band tables of the notebook water and their path geometry, at the radii of the notebook atlas."""
    atlas = names["atlas"]
    geometry = ReceiverGeometry.build(radii_unit=atlas.radii_m / atlas.radius_m, g=atlas.g,
                                      max_excess_unit=10 * atlas.radii_m[-1] / atlas.radius_m,
                                      config=ReceiverGeometryConfig(hit_nodes=17, miss_nodes=65,
                                                                    path_grid_nodes=129, path_nodes=64))
    bands = SpectralFirstEntry.build(geometry=geometry, radius_m=atlas.radius_m, tables=names["tables"],
                                     config=SpectralFirstEntryConfig(33))
    return bands, geometry


def main() -> None:
    names = notebook_namespace()
    atlas, config, groups = names["atlas"], names["config"], names["groups"]
    group_arrays = (groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments, names["edges"])
    bands, geometry = band_tables(names)

    def compress_elements():
        compress(names["elements"], cone_cosine=names["cone_cosine"], config=config)

    def pencil_groups():
        atlas.pencil_groups(names["pencils"], names["receiver"], names["look"], names["acceptance"], config)

    def sum_groups():
        atlas.sum_groups(*group_arrays)

    def sum_band_groups():
        bands.sum_groups(*group_arrays, tables=names["tables"], geometry=geometry, relative_tolerance=0.0)

    print(f"{len(names['pencils']['w0'])} pencils, {len(groups.radii)} groups, {len(names['edges']) - 1} bins")
    for function in (compress_elements, pencil_groups, sum_groups, sum_band_groups):
        function()
        best = min(timeit.repeat(function, number=5, repeat=5)) / 5
        print(f"{function.__name__}: {best * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
