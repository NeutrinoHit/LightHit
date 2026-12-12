"""Cost and accuracy of the order-1 tables of the glass: the measurements quoted in their docstrings and docs.

Prints, in the synthetic water of :func:`lighthit.medium.synthetic_medium`
(one band, the isotropic Cherenkov field, a glass of 0.216 m):

1. **Row and lookup**: the time of one atlas row
   (:func:`lighthit.receiver_first_rows.atlas_row`, default settings) and of
   the lookup of one pencil group (:meth:`FirstEntryAtlas.sum_groups` with
   80 time bins, per group of a batch of 1000).
2. **Interpolation**: an atlas with the default settings at the radii 3 m
   and :math:`3e^{0.05}` m (the radial step of the glass bundle) against
   direct profiles (:func:`lighthit.receiver_first.first_entry_profile` and
   :func:`lighthit.receiver_first_fold.fold_first_entry`, 256 path nodes)
   at the middle radius and at angles between the angular rows: the
   relative error of the charge and the L1 error of 1 ns bins over the
   charge, largest over the angles, for each branch.
3. **Path nodes**: rows with ``path_nodes`` 128 (the default) against 256
   (the glass bundle), largest relative change of the charge over the rows
   of one radius, for each branch.
4. **Adaptive time grid**: :class:`AdaptiveFirstEntry` with stride 4 on the
   atlas of section 2, 1000 random groups: the bound of the bin L1 error
   against the actual difference from the fine grid, relative to the
   charge.

Usage::

    python scripts/order1_tables.py
"""
from __future__ import annotations

import timeit

import numpy as np

from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_fold import fold_first_entry
from lighthit.receiver_first_rows import BRANCHES, atlas_row, miss_path_extent, row_direction

WATER = synthetic_medium()
SURFACE = SphereSurface(0.216)
TABLES = dict(mut=np.array([WATER.extinction_per_m]), mus=np.array([WATER.scattering_per_m]),
              speed=np.array([WATER.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))
RADII = 3.0 * np.exp(np.array([0.0, 0.05]))


def default_atlas() -> FirstEntryAtlas:
    """Section 2: the atlas of the default settings at the two radii."""
    return FirstEntryAtlas.build(radii_m=RADII, surface=SURFACE, g=WATER.g, tables=TABLES)


def random_groups(count: int, seed: int) -> dict:
    """Groups between the two radii, at all angles, with clocks and the isotropic moment only."""
    rng = np.random.default_rng(seed)
    moments = np.zeros((count, 2, 10))
    moments[:, 0, 0] = rng.uniform(0.5, 1.5, count)
    return dict(radii=rng.uniform(RADII[0], RADII[1], count), angles=rng.uniform(0.0, np.pi, count),
                clocks=rng.uniform(-2.0, 2.0, count), spreads=rng.uniform(0.0, 1.0, count), moments=moments)


def row_and_lookup(atlas: FirstEntryAtlas) -> None:
    """Section 1."""
    config = FirstEntryAtlasConfig()
    u_grid = np.linspace(0.0, atlas.metadata['time_u_max'], config.time_nodes)

    def row():
        atlas_row(SURFACE, r=3.0, branch='miss', x=0.5, g=WATER.g, tables=TABLES, config=config, u_grid=u_grid)

    groups = random_groups(1000, seed=1)
    edges = np.arange(10.0, 90.0, 1.0)

    def lookup():
        atlas.sum_groups(**groups, time_edges_ns=edges)

    lookup()
    row_seconds = min(timeit.repeat(row, number=3, repeat=3)) / 3
    lookup_seconds = min(timeit.repeat(lookup, number=5, repeat=5)) / 5 / len(groups['radii'])
    print(f'1. one row {row_seconds * 1e3:.1f} ms, one group {lookup_seconds * 1e6:.2f} us, '
          f'ratio {row_seconds / lookup_seconds:.0f}')


def direct(r: float, theta: float, edges: np.ndarray, *, hit: bool):
    """Charge and bins of one pencil from its profile, 256 path nodes."""
    R = SURFACE.radius_m
    extent = (np.nextafter(np.sqrt((r - R) * (r + R)), np.inf) if hit
              else miss_path_extent(r=r, R=R, g=WATER.g, tables=TABLES, relative=1e-8))
    profile = first_entry_profile(SURFACE, distance_m=r, direction_cosine=np.cos(theta), g=WATER.g,
                                  max_path_m=extent, path_nodes=256)
    folded = fold_first_entry(profile, extinction_per_m=TABLES['mut'], scattering_per_m=TABLES['mus'],
                              speed_m_per_ns=TABLES['speed'], spectral_weights=[[1.0, 0.0]], time_edges_ns=edges)
    return folded.charge[0, 0], np.diff(folded.cumulative[:, 0, 0])


def interpolation(atlas: FirstEntryAtlas) -> None:
    """Section 2."""
    R = atlas.radius_m
    r = float(np.sqrt(RADII[0] * RADII[1]))
    edges = (r - R) / WATER.speed_m_per_ns + np.arange(-1.0, 120.0, 1.0)
    alpha = np.arcsin(R / r)
    for branch in BRANCHES:
        count = atlas.config.hit_nodes if branch == 'hit' else atlas.config.miss_nodes
        charge_error = 0.0
        bin_error = 0.0
        for j in np.linspace(0, count - 2, 6).astype(int):
            x = (j + 0.5) / (count - 1)
            theta = row_direction(r=r, R=R, branch=branch, x=x).theta
            if branch == 'hit' and theta >= alpha:
                continue
            pencil = atlas.moments(r, theta, edges)
            charge = pencil.charge[0, 0]
            bins = np.diff(pencil.cdf[:, 0, 0])
            reference_charge, reference_bins = direct(r, theta, edges, hit=branch == 'hit')
            charge_error = max(charge_error, abs(charge / reference_charge - 1))
            bin_error = max(bin_error, np.abs(bins - reference_bins).sum() / reference_charge)
        print(f'2. {branch}: charge {charge_error:.1e}, bins (L1 over the charge) {bin_error:.1e}')


def path_nodes() -> None:
    """Section 3."""
    u_grid = np.linspace(0.0, 1.0, 2)
    for branch in BRANCHES:
        change = 0.0
        for x in np.linspace(0.0, 1.0, 9):
            charges = [atlas_row(SURFACE, r=3.0, branch=branch, x=x, g=WATER.g, tables=TABLES,
                                 config=FirstEntryAtlasConfig(path_nodes=nodes), u_grid=u_grid).charge[0, 0]
                       for nodes in (128, 256)]
            change = max(change, abs(charges[0] / charges[1] - 1))
        print(f'3. {branch}: path nodes 128 against 256, charge {change:.1e}')


def adaptive(atlas: FirstEntryAtlas) -> None:
    """Section 4."""
    coarse = AdaptiveFirstEntry.of(atlas, stride=4)
    groups = random_groups(1000, seed=2)
    edges = np.arange(10.0, 90.0, 1.0)
    fine = atlas.sum_groups(**groups, time_edges_ns=edges)
    for tolerance in (0.002, 0.02):
        response = coarse.sum_groups(**groups, time_edges_ns=edges, relative_tolerance=tolerance)
        actual = np.abs(response.bins - fine.bins).sum() / fine.charge
        print(f'4. budget {tolerance}: bound {response.numerics["bin_l1_bound"] / fine.charge:.1e}, '
              f'actual {actual:.1e}, fine groups {response.numerics["fine_groups"]}')


def main() -> None:
    atlas = default_atlas()
    row_and_lookup(atlas)
    interpolation(atlas)
    path_nodes()
    adaptive(atlas)


if __name__ == '__main__':
    main()
