r"""Pencils of order 1 in the shower route: error of every setting against a converged run, and the time.

The order 1 of the route sums the steps into pencils: cells of ``cell_m`` in
position, ``6 F^2`` pixels in direction (``fused_pixel_face``) from
``fused_ring_nodes`` azimuths per Cherenkov cone, and the angular width of a
group integrated to ``fine_covariance_tolerance`` (``width``) by a
Gauss-Hermite rule (``width order``). Every row changes one of
them in the reference or gives a complete set; the same steps, OMs and clock
throughout.

Columns: ``bias`` the summed order 1 over the reference minus 1; ``max OM``
the largest relative error of an OM whose order 1 is at least 1 pe (of the
brightest OM if there is none); ``pull``
the largest ``|dQ_1| / sqrt(Q)`` over the OMs, ``Q`` all orders, so 1 is the
Poisson error of the OM; ``bin pull`` the same for the time bins, with at
least 0.1 pe in the denominator; ``s`` the time of orders 0 and 1.

The reference is finer than the default of :class:`lighthit.prompt.PromptConfig`
twice in the cell and in the azimuths and three times in the pixels; against
the adaptive integration of ``scripts/prompt_shower_pencils.py`` pencils of
0.125 m, 128 pixels and 384 azimuths are within 0.3 %.

    LIGHTHIT_DATA=TABLES PYTHONPATH=src python scripts/route_speed/order1_settings.py EVENT.npz [--near 10] [--sets]

``EVENT.npz`` holds the rows of lighthit-g4 as ``tracks``; ``--near`` moves
the event so that its axis passes the OM nearest to the centre of the array
at this distance, m, 5 m behind the vertex.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "experiments"))
from harness.inputs import route_kernel  # noqa: E402
from lighthit import receiver_first_atlas  # noqa: E402
from lighthit.receiver_first_atlas import normal_rule  # noqa: E402
from lighthit.shower import ShowerConfig, ShowerTransport  # noqa: E402
from lighthit.sources import G4Shower  # noqa: E402

#: Pencils of the reference.
REFERENCE = dict(cell_m=0.0625, fused_pixel_face=384, fused_ring_nodes=768, pixel_face=384, ring_nodes=768,
                 fine_covariance_tolerance=1e-4, fine_parent_pixel_face=0)

#: One setting changed in the reference.
SINGLE = {f"cell {v:g} m": dict(cell_m=v) for v in (0.5, 0.25, 0.125)}
SINGLE |= {f"face {v}": dict(fused_pixel_face=v, pixel_face=v) for v in (64, 96, 192)}
SINGLE |= {f"ring {v}": dict(fused_ring_nodes=v, ring_nodes=v) for v in (96, 192, 384)}
SINGLE |= {f"width {v:g}": dict(fine_covariance_tolerance=v) for v in (1e-3, 3e-4)}
SINGLE |= {"parents 16": dict(fine_parent_pixel_face=16)}
SINGLE |= {f"width order {v}": dict(width_order=v) for v in (2, 5)}

#: Gauss-Hermite nodes per axis of a wide group in the package.
WIDTH_ORDER = 3


def pencils(cell_m, face, ring_nodes):
    """A complete set, the same pencils in the fused unit and in those of single bands."""
    return dict(cell_m=cell_m, fused_pixel_face=face, fused_ring_nodes=ring_nodes,
                pixel_face=face, ring_nodes=ring_nodes)


#: Complete sets on the other settings of the route.
SETS = {"default": {}} | {f"{c:g} / {f} / {r}": pencils(c, f, r) for c, f, r in (
    (0.5, 32, 96), (0.5, 64, 192), (0.5, 96, 192), (0.25, 64, 192), (0.25, 128, 192), (0.25, 128, 384),
    (0.125, 128, 192), (0.125, 128, 384), (0.125, 256, 384))}


def elements_of(kernel, path, near_m):
    """Light elements of the event, moved next to an OM if asked."""
    with np.load(path, allow_pickle=True) as stored:
        rows = stored["tracks"].copy()
    if near_m is not None:
        oms = kernel.detector.positions_m
        target = oms[np.argmin(np.linalg.norm(oms - oms.mean(axis=0), axis=1))]
        start = np.array([rows[0][c] for c in ("x_m", "y_m", "z_m")])
        same = np.flatnonzero(rows["uid"] == rows["uid"][0])
        axis = np.array([rows[same[1]][c] for c in ("x_m", "y_m", "z_m")]) - start
        axis /= np.linalg.norm(axis)
        side = np.cross(axis, [0.0, 0.0, 1.0])
        shift = target + near_m * side / np.linalg.norm(side) - 5.0 * axis - start
        for column, value in zip(("x_m", "y_m", "z_m"), shift):
            rows[column] += value
    return replace(G4Shower.from_rows(rows).elements, cone_model="spectral")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("event", type=Path)
    parser.add_argument("--near", type=float, metavar="M")
    parser.add_argument("--sets", action="store_true", help="only the complete sets, for large events")
    arguments = parser.parse_args()
    kernel = route_kernel()
    steps = elements_of(kernel, arguments.event, arguments.near)
    base = ShowerConfig()
    origin = None

    def run(changes):
        nonlocal origin
        changes = dict(changes)
        order = changes.pop("width_order", WIDTH_ORDER)
        receiver_first_atlas.normal_rule = lambda _: normal_rule(order)
        route = ShowerTransport(kernel, config=replace(base, prompt=replace(base.prompt, **changes)))
        response = route(replace(steps), time_origin_ns=origin)
        origin = np.asarray(response.time_origin_ns) if origin is None else origin
        return (np.asarray(response.charge_components_pe), np.asarray(response.components_pe),
                response.metadata["timings"]["prompt_seconds"])

    run({})                                        # compilation
    charge, bins, seconds = run(REFERENCE)
    total, bin_total = charge.sum(axis=1), bins.sum(axis=2)
    bright = charge[:, 1] >= min(1.0, charge[:, 1].max())
    print(f"{arguments.event.stem}, near {arguments.near}: {len(steps.length_m)} steps, order 1 "
          f"{charge[:, 1].sum():.3g} pe, {bright.sum()} OMs of at least {charge[bright, 1].min():.3g} pe; "
          f"reference {seconds:.2f} s")
    print(f"{'setting':>22} {'bias':>9} {'max OM':>8} {'pull':>8} {'bin pull':>8} {'s':>7}")
    for name, changes in (({} if arguments.sets else {k: REFERENCE | v for k, v in SINGLE.items()}) | SETS).items():
        q, b, seconds = run(changes)
        difference = np.abs(q[:, 1] - charge[:, 1])
        lit = total > 0
        pull = (difference[lit] / np.sqrt(np.maximum(total[lit], 0.1))).max()
        bin_pull = (np.abs(b[..., 1] - bins[..., 1]) / np.sqrt(np.maximum(bin_total, 0.1))).max()
        worst = (difference[bright] / charge[bright, 1]).max() if bright.any() else np.nan
        print(f"{name:>22} {100 * (q[:, 1].sum() / charge[:, 1].sum() - 1):+8.3f}% {100 * worst:7.2f}% "
              f"{pull:8.4f} {bin_pull:8.4f} {seconds:7.2f}", flush=True)


if __name__ == "__main__":
    main()
