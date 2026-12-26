r"""Synthetic order-1 tables for the glass of an optical module (OM).

Why
---
Order 1 is counted where a photon first enters the glass sphere of an OM.
The kernel reads prepared tables of its optics for grouped pencils and
straight segments. The reduced grids :data:`ATLAS` and :data:`GEOMETRY`
serve synthetic checks. The demonstration uses the full grids from
:func:`lighthit.examples.flash.prepare_demo_cache`. The Baikal-GVD
kernel reads the tables of its data bundle.

Notation
--------
=======================  ====================  ================================
symbol                   code                  meaning
=======================  ====================  ================================
:math:`r`                ``radii_m``           source-to-OM distances, m
:math:`a`                ``radius_m``          radius of the OM glass sphere, m
:math:`\rho = r/a`       ``radii_unit``        distances in sphere radii, 1
:math:`g`                ``g``                 mean scattering cosine, 1
:math:`\epsilon_{max}`   ``max_excess_unit``   longest excess path of a missing
                                               pencil, sphere radii; the excess
                                               is the path length beyond the
                                               source-to-OM distance
tables                   ``tables``            water and detector response at
                                               each wavelength node
=======================  ====================  ================================

The sphere radius :math:`a` is also the unit of length of the
straight-segment geometry.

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

import numpy as np

from ..direct_ring import example_kernel
from ..phase_functions import PhaseFunction
from ..prompt import spectral_tables
from ..receiver_first_adaptive import AdaptiveFirstEntry
from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from ..receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from ..receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from ..transport import TransportKernel

__all__ = ["ATLAS", "GEOMETRY", "BAND_NODES", "EXAMPLE_RADII_M", "ACCEPTANCE_DEGREE",
           "EXAMPLE_ATLAS", "EXAMPLE_GEOMETRY", "MAX_EXCESS_OVER_RADIUS",
           "build_first_entry_tables", "example_tables", "example_glass_kernel"]

#: Nodes of the atlases of grouped pencils; about half of the full grids of
#: :func:`lighthit.examples.flash.prepare_demo_cache` (hit 9, miss 33,
#: time 65, path 64), for synthetic checks. Order 1 of a 2 m track taken
#: as 0.25 m elements, at four OMs 3 to 27 m away, is 0.9 to 2.8 % above that of the
#: default nodes of :class:`~lighthit.receiver_first_atlas.FirstEntryAtlasConfig`.
ATLAS = FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=33, time_nodes=65, path_nodes=64)

#: Nodes of the geometry of straight segments, on the scale of :data:`ATLAS`,
#: for synthetic checks. Order 1 of the same track as one segment is 0.9 to
#: 2.4 % above that of the default nodes of
#: :class:`~lighthit.receiver_geometry.ReceiverGeometryConfig`.
GEOMETRY = ReceiverGeometryConfig(hit_nodes=9, miss_nodes=33, path_grid_nodes=129, path_nodes=64)

#: Nodes of the band tables (:class:`lighthit.receiver_first_spectral.SpectralFirstEntryConfig`).
BAND_NODES = 33

#: Longest excess path of the straight-segment geometry, in units of the
#: largest OM distance: :math:`\epsilon_{max} = 10\,\rho_{max}`, where the
#: excess path is the path length beyond the source-to-OM distance. A missing
#: pencil is followed up to :math:`\rho + \epsilon_{max}` sphere radii.
#: Factors of 5 and 20 change order 1 of that track by less than 5e-5.
MAX_EXCESS_OVER_RADIUS = 10

#: OM distances of the tables of :func:`example_glass_kernel`, m: ten
#: logarithmically spaced nodes from 0.5 m, just outside the glass of the
#: example kernel, to 40 m, beyond the farthest OM of the examples.
EXAMPLE_RADII_M = np.geomspace(0.5, 40.0, 10)

#: Degree of the acceptance of :func:`example_glass_kernel`: the order-1
#: tables read an acceptance cubic in the arrival cosine
#: (``docs/order1.md``, "Groups of one OM").
ACCEPTANCE_DEGREE = 3

#: Coarser pencil nodes of :func:`example_glass_kernel`, about half of
#: :data:`ATLAS` (hit 5, miss 17, time 33, path 32); the tables build in
#: about a second. Order 1 of the same track is 4 to 15 % too high: enough to show
#: how a function is called, too coarse for a physical number.
EXAMPLE_ATLAS = FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=17, time_nodes=33, path_nodes=32)

#: Coarser geometry nodes of :func:`example_glass_kernel`, about half of
#: :data:`GEOMETRY`. Order 1 of the same track is 4 to 13 % too high.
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
        Gives the water, the OM glass sphere and the wavelength nodes of
        the tables.
    root : Path
        The folder of the bundle.
    radii_m : (R,) array
        OM distances of the atlases, m, increasing.
    atlas : lighthit.receiver_first_atlas.FirstEntryAtlasConfig
        Nodes of the atlas of grouped pencils (hit, miss, time, path).
    geometry : lighthit.receiver_geometry.ReceiverGeometryConfig
        Nodes of the geometry of straight segments.
    bands : lighthit.receiver_first_spectral.SpectralFirstEntryConfig
        Nodes of the band tables.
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
    root = Path(root)
    radii_m = np.asarray(radii_m, float)
    surface = kernel.detector.receiver_surface
    radius_m = _glass_radius_m(surface)
    phase = kernel.medium.phase_function
    # 1. Sample the kernel water and detector response at its wavelength nodes.
    tables = spectral_tables(kernel)
    # 2. Integrate the first-entry CDFs of grouped pencils and build their
    #    coarser interpolation atlas.
    _build_pencil_tables(root, radii_m=radii_m, surface=surface, phase=phase,
                         tables=tables, config=atlas, progress=progress)
    # 3. Integrate the geometry CDFs of straight segments, in sphere radii.
    segment_geometry = ReceiverGeometry.build(
        radii_unit=radii_m / radius_m, phase_function=phase,
        max_excess_unit=MAX_EXCESS_OVER_RADIUS * radii_m[-1] / radius_m, config=geometry,
        progress=_table_progress(progress, "geometry"))
    segment_geometry.save(root / "geometry")
    # 4. Fold those CDFs with the optics of each wavelength band.
    SpectralFirstEntry.build(
        geometry=segment_geometry, radius_m=radius_m, tables=tables, config=bands,
        progress=_table_progress(progress, "q1-bands")).save(root / "q1-bands")
    return root


def _glass_radius_m(surface) -> float:
    """Radius of the glass sphere, m: the radius that ``surface`` gives for one OM.

    All OMs of a kernel share one surface; ``surface.radii(1)`` is the array
    of the radii of one OM, which holds the sphere radius.
    """
    return float(surface.radii(1)[0])


def _table_progress(progress: Callable[[str, int, int], None] | None,
                    name: str) -> Callable[[int, int], None] | None:
    """Progress callback of one table: ``progress(name, done, total)`` with the name fixed."""
    if progress is None:
        return None
    return lambda done, total: progress(name, done, total)


def _build_pencil_tables(root: Path, *, radii_m: np.ndarray, surface, phase: PhaseFunction, tables: dict,
                         config: FirstEntryAtlasConfig,
                         progress: Callable[[str, int, int], None] | None) -> None:
    """Method step 2: write ``q1-reference`` and, interpolated from it, ``q1-adaptive``.

    ``q1-reference`` holds the integrated first-entry CDFs of grouped
    pencils. ``q1-adaptive`` is the coarser atlas that
    :meth:`AdaptiveFirstEntry.of` derives from the reference atlas.
    """
    reference_atlas = FirstEntryAtlas.build(
        radii_m=radii_m, surface=surface, phase_function=phase, tables=tables, config=config,
        progress=_table_progress(progress, "q1-reference"))
    reference_atlas.save(root / "q1-reference")
    if progress is not None:
        progress("q1-adaptive", 0, 1)
    AdaptiveFirstEntry.of(reference_atlas).save(root / "q1-adaptive")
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
    kernel = example_kernel(positions_m, edges_ns=edges_ns)
    return TransportKernel(medium=kernel.medium, detector=kernel.detector,
                           config=replace(kernel.config, acceptance_degree=ACCEPTANCE_DEGREE,
                                          first_entry_tables=Path(example_tables().name)))
