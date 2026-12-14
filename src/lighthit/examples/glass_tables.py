"""Synthetic order-1 tables for the glass of an optical module (OM).

Why
---
Order 1 is counted where a photon first enters the glass sphere of an OM.
The kernel reads prepared tables of its optics for grouped pencils and
straight segments. The reduced grids :data:`ATLAS` and :data:`GEOMETRY`
serve synthetic checks. The demonstration uses the full grids from
:func:`lighthit.examples.synthetic.prepare_demo_cache`. The Baikal-GVD
kernel reads the tables of its data bundle.

Notation
--------
``radii_m`` are the source-to-OM distances in metres. The sphere radius
``radius_m`` also sets the unit of length for the straight-segment geometry.

Method
------
1. Sample the kernel water and detector response at its wavelength nodes.
2. Integrate the first-entry CDFs of grouped pencils (``q1-reference``) and
   build their coarser interpolation atlas (``q1-adaptive``).
3. Integrate the geometry CDFs of straight segments (``geometry``).
4. Fold those CDFs with the optics of each wavelength band (``q1-bands``).

See ``docs/order1-tables.md`` for the branches, approximations and grids.
"""
from __future__ import annotations

from dataclasses import replace
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from ..prompt import spectral_tables
from ..receiver_first_adaptive import AdaptiveFirstEntry
from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from ..receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from ..receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["ATLAS", "GEOMETRY", "BAND_NODES", "EXAMPLE_RADII_M", "build_first_entry_tables",
           "example_glass_kernel"]

#: Nodes of the atlases of grouped pencils; coarse, for synthetic checks.
ATLAS = FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=33, time_nodes=65, path_nodes=64)

#: Nodes of the geometry of straight segments; coarse, for synthetic checks.
GEOMETRY = ReceiverGeometryConfig(hit_nodes=9, miss_nodes=33, path_grid_nodes=129, path_nodes=64)

#: Nodes of the band tables (:class:`lighthit.receiver_first_spectral.SpectralFirstEntryConfig`).
BAND_NODES = 33

#: OM distances of the tables of :func:`example_glass_kernel`, m: from just
#: outside the glass to the OMs of the examples.
EXAMPLE_RADII_M = np.geomspace(0.5, 40.0, 10)

#: Degree of the acceptance of :func:`example_glass_kernel`: the order-1
#: tables read an acceptance cubic in the arrival cosine
#: (``docs/order1.md``, "Groups of one OM").
ACCEPTANCE_DEGREE = 3

#: Coarser nodes of :func:`example_glass_kernel`: the tables build in about
#: a second.
EXAMPLE_ATLAS = FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=17, time_nodes=33, path_nodes=32)
EXAMPLE_GEOMETRY = ReceiverGeometryConfig(hit_nodes=5, miss_nodes=17, path_grid_nodes=65, path_nodes=32)


def build_first_entry_tables(kernel: TransportKernel, root: Path, radii_m: np.ndarray, *,
                             atlas: FirstEntryAtlasConfig = ATLAS,
                             geometry: ReceiverGeometryConfig = GEOMETRY,
                             bands: SpectralFirstEntryConfig = SpectralFirstEntryConfig(BAND_NODES),
                             progress: Callable[[str, int, int], None] | None = None) -> Path:
    """Write the order-1 tables of ``kernel`` for the OM distances ``radii_m`` into ``root``.

    The tables follow the optics, the wavelength nodes and the glass radius
    of the kernel. ``kernel.config.first_entry_tables`` must name ``root``;
    the kernel reads the tables when it first needs them.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    root : Path
        The folder of the bundle.
    radii_m : (R,) array
        OM distances of the atlases, m, increasing.
    atlas : lighthit.receiver_first_atlas.FirstEntryAtlasConfig
    geometry : lighthit.receiver_geometry.ReceiverGeometryConfig
    bands : lighthit.receiver_first_spectral.SpectralFirstEntryConfig
    progress : callable, optional
        Receives the table name, number of completed rows and total rows.

    Returns
    -------
    Path
        ``root``.

    Example
    -------
    :func:`example_glass_kernel` builds a bundle with it.

    >>> (Path(example_tables().name) / "q1-bands" / "manifest.json").is_file()
    True
    """
    # 1. Resolve the optical bands and lengths.
    root = Path(root)
    surface = kernel.detector.receiver_surface
    radius_m = float(surface.radii(1)[0])
    radii_m = np.asarray(radii_m, float)
    tables = spectral_tables(kernel)
    g = kernel.medium.g
    # 2. Prepare both pencil atlases.
    _build_pencil_tables(root, radii_m=radii_m, surface=surface, g=g,
                         tables=tables, config=atlas, progress=progress)
    # 3. Integrate straight paths in sphere radii.
    paths = ReceiverGeometry.build(
        radii_unit=radii_m / radius_m, g=g,
        max_excess_unit=10 * radii_m[-1] / radius_m, config=geometry,
        progress=_table_progress(progress, "geometry"))
    paths.save(root / "geometry")
    # 4. Fold the geometry with each optical band.
    SpectralFirstEntry.build(geometry=paths, radius_m=radius_m, tables=tables, config=bands,
                             progress=_table_progress(progress, "q1-bands")).save(root / "q1-bands")
    return root


def _table_progress(progress, name):
    if progress is None:
        return None
    return lambda done, total: progress(name, done, total)


def _build_pencil_tables(root, *, radii_m, surface, g, tables, config, progress):
    fine = FirstEntryAtlas.build(
        radii_m=radii_m, surface=surface, g=g, tables=tables, config=config,
        progress=_table_progress(progress, "q1-reference"))
    fine.save(root / "q1-reference")
    if progress is not None:
        progress("q1-adaptive", 0, 1)
    AdaptiveFirstEntry.of(fine).save(root / "q1-adaptive")
    if progress is not None:
        progress("q1-adaptive", 1, 1)


@lru_cache(maxsize=1)
def example_tables() -> TemporaryDirectory:
    """The tables of :func:`example_glass_kernel`, built once per process in a temporary folder.

    Returns
    -------
    tempfile.TemporaryDirectory
        Removed when the process ends.

    Example
    -------
    >>> (Path(example_tables().name) / "q1-adaptive").exists()
    True
    """
    from ..direct_ring import example_kernel
    folder = TemporaryDirectory(prefix="lighthit-example-glass-")
    build_first_entry_tables(example_kernel(np.zeros((1, 3))), Path(folder.name), EXAMPLE_RADII_M,
                             atlas=EXAMPLE_ATLAS, geometry=EXAMPLE_GEOMETRY)
    return folder


def example_glass_kernel(positions_m: np.ndarray, *, edges_ns: np.ndarray | None = None) -> TransportKernel:
    """The kernel of :func:`lighthit.direct_ring.example_kernel` with small order-1 tables of its glass.

    Parameters
    ----------
    positions_m : (J, 3) array
        OM centres, m.
    edges_ns : (E,) array, optional
        Time bins relative to the OM origin, ns; those of
        :func:`lighthit.direct_ring.example_kernel` if omitted.

    Returns
    -------
    lighthit.transport.TransportKernel
        Synthetic water, OMs looking down, threshold 0.01 pe, the
        acceptance to the degree :data:`ACCEPTANCE_DEGREE`, the tables of
        :func:`example_tables`.

    Example
    -------
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> kernel.config.threshold_pe, Path(kernel.config.first_entry_tables).exists()
    (0.01, True)
    """
    from ..direct_ring import example_kernel
    from ..transport import TransportKernel
    kernel = example_kernel(positions_m, edges_ns=edges_ns)
    return TransportKernel(medium=kernel.medium, detector=kernel.detector,
                           config=replace(kernel.config, acceptance_degree=ACCEPTANCE_DEGREE,
                                          first_entry_tables=Path(example_tables().name)))
