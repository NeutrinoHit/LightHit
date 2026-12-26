r"""The defaults of ``KernelConfig`` for the tables of directed sources, one changed at a time.

One band of the synthetic water, frequencies 0 and 0.3 rad/ns, acceptance of degree 3.
The table of the defaults (:math:`L = 96`, :math:`L_s = 32`, :math:`k_{max} = 8` /m, 10 nodes
per panel, 220 radii from 3 to 300 m) is compared with a table in which one setting is
finer:

``degree``   :math:`L = 128`;
``k_max_K``  :math:`k_{max} = K` /m, for any number :math:`K`;
``k_order``  16 nodes per panel;
``panel``    panels of half the width;
``radii``    439 radii: the cubic spline of the defaults halfway between its nodes.

Printed is, per interval of distance and order, the largest over radii and frequencies of
:math:`\|T - T'\| / \|T'\|`, the norm over all channels of source and acceptance, and over
those of the source degrees up to ``LOW_DEGREE``.
``source`` compares the light of one Cherenkov cone (41 degrees) cut at :math:`L_s = 16, 24`
and 28 with that at 32, relative to the largest light over directions of the step and the OM.

    PYTHONPATH=src python scripts/directional_convergence.py [NAME ...]

The tables do not depend on each other: the names can run at the same time. The defaults
are kept in ``--base FILE`` if given.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache
from lighthit.green import SolverSettings, panel_width_per_m
from lighthit.medium import synthetic_medium
from lighthit.transport import KernelConfig

FREQUENCIES_PER_NS = np.array([0.0, 0.3])
ACCEPTANCE_DEGREE = 3
INTERVALS_M = (3.0, 4.0, 5.0, 7.0, 10.0, 30.0, 100.0, 300.0)
#: Highest source degree of the second row of every result: a source as wide as 15 degrees.
LOW_DEGREE = 8


def table(radii: int | None = None, **changes) -> DirectionalCache:
    """The table of the defaults with some settings changed."""
    config = KernelConfig()
    low, high = config.radial_range_m
    settings = SolverSettings(scattering_degree=config.scattering_degree, spatial_degree=config.source_degree,
                              k_max_per_m=config.k_max_per_m, k_order=config.k_order,
                              k_panel_per_m=config.k_panel_per_m or panel_width_per_m(high))
    settings = replace(settings, **changes)
    grid = CacheGrid(np.geomspace(low, high, radii or config.radial_nodes), FREQUENCIES_PER_NS)
    began = time.perf_counter()
    cache = DirectionalCache.build(synthetic_medium(), settings, grid, ACCEPTANCE_DEGREE, angular_backend="numba",
                                   radial_phase="flight")
    print(f"# {changes or radii or 'defaults'}: {time.perf_counter() - began:.0f} s", flush=True)
    return cache


def errors(found: np.ndarray, reference: np.ndarray, radii_m: np.ndarray, name: str) -> None:
    """Relative norm of the difference, the largest per interval; arrays (W, R, l, P, order)."""
    for order, label in enumerate(("order 1", "order >=2")):
        for degrees in (reference.shape[2], LOW_DEGREE + 1):
            d = np.sqrt(np.sum(np.abs(found - reference)[:, :, :degrees, :, order] ** 2, axis=(2, 3)))
            n = np.sqrt(np.sum(np.abs(reference)[:, :, :degrees, :, order] ** 2, axis=(2, 3)))
            ratio = (d / n).max(axis=0)
            cells = [ratio[(radii_m >= a) & (radii_m <= b)].max() for a, b in zip(INTERVALS_M, INTERVALS_M[1:])]
            print(f"{name:9} {label:10} l <= {degrees - 1:2d} " + " ".join(f"{c:9.1e}" for c in cells), flush=True)


def source(base: DirectionalCache) -> None:
    """Channels of the cone cut at a lower source degree: their share of the norm of the light."""
    cosine = np.cos(np.deg2rad(41.0))
    degrees = np.arange(base.coefficients.shape[2])
    weight = np.polynomial.legendre.legvander(np.array([cosine]), len(degrees) - 1)[0] * np.sqrt(2 * degrees + 1)
    light = base.coefficients * weight[None, None, :, None, None]
    for cut in (16, 24, 28):
        errors(light * (degrees <= cut)[None, None, :, None, None], light, base.grid.radii_m, f"L_s {cut}")


def main() -> None:
    names = ("degree", "k_max_12", "k_max_24", "k_order", "panel", "radii", "source")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("names", nargs="*", default=names)
    parser.add_argument("--base", type=Path)
    arguments = parser.parse_args()
    if arguments.base and arguments.base.exists():
        base = DirectionalCache.load(arguments.base)
    else:
        base = table()
        if arguments.base:
            base.save(arguments.base)
    config = KernelConfig()
    panel = config.k_panel_per_m or panel_width_per_m(config.radial_range_m[1])
    print(f"{'':28} " + " ".join(f"{a:g}-{b:g} m".rjust(9) for a, b in zip(INTERVALS_M, INTERVALS_M[1:])))
    finer = dict(degree=dict(scattering_degree=128), k_order=dict(k_order=16),
                 panel=dict(k_panel_per_m=panel / 2))
    for name in arguments.names:
        if name == "source":
            source(base)
        elif name == "radii":
            fine = table(radii=2 * config.radial_nodes - 1)
            errors(base.coefficients_at(fine.grid.radii_m[1::2]), fine.coefficients[:, 1::2], fine.grid.radii_m[1::2], name)
        elif name.startswith("k_max_"):
            errors(base.coefficients, table(k_max_per_m=float(name[6:])).coefficients, base.grid.radii_m, name)
        else:
            errors(base.coefficients, table(**finer[name]).coefficients, base.grid.radii_m, name)


if __name__ == "__main__":
    main()
