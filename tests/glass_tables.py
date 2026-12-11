"""Small first-entry tables for test kernels.

Order 1 is counted where a photon first enters the glass sphere of an OM. A
kernel needs the prepared tables of its optics for that: the q1 atlases of
grouped pencils (``q1-reference``, ``q1-adaptive``), the geometry CDFs of
straight segments (``geometry``) and their wavelength bands (``q1-bands``).
The tables built here are coarse; they serve synthetic checks only.
"""
import numpy as np

from lighthit.prompt import _spectral_tables
from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig

ATLAS = FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=33, time_nodes=65, path_nodes=64)
GEOMETRY = ReceiverGeometryConfig(hit_nodes=9, miss_nodes=33, path_grid_nodes=129, path_nodes=64)


def build_first_entry_tables(kernel, root, radii_m, *, atlas=ATLAS, geometry=GEOMETRY):
    """Write the first-entry tables of ``kernel`` (its optics, wavelength nodes
    and glass radius) for OM distances ``radii_m`` into ``root``.

    ``kernel.config.first_entry_tables`` must name ``root``; the kernel reads
    the tables when it first needs them.
    """
    surface = kernel.detector.receiver_surface
    radius = float(surface.radii(1)[0])
    radii = np.asarray(radii_m, float)
    tables = _spectral_tables(kernel)
    fine = FirstEntryAtlas.build(radii_m=radii, surface=surface, g=kernel.medium.g,
                                 tables=tables, config=atlas)
    fine.save(root / "q1-reference")
    AdaptiveFirstEntry.of(fine).save(root / "q1-adaptive")
    paths = ReceiverGeometry.build(radii_unit=radii / radius, g=kernel.medium.g,
                                   max_excess_unit=10 * radii[-1] / radius, config=geometry)
    paths.save(root / "geometry")
    SpectralFirstEntry.build(geometry=paths, radius_m=radius, tables=tables,
                             config=SpectralFirstEntryConfig(33)).save(root / "q1-bands")
    return root
