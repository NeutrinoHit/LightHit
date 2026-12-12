"""Settings of the prompt orders: what halving and doubling each default changes, and what it costs.

Runs on the Baikal-GVD kernel of the data bundle, with the Geant4 electrons
of ``scripts/prompt_screen.py`` (10 and 100 GeV, 10 m beside the centre of
cluster 0) and a straight track of 1 m 10 m beside the same centre (one
call of the segment algorithm on the 711 OMs it computes takes about 20 s,
one on a track of 10 m 140 s), and prints one table per section:

1. **Pencils**: ``cell_m``, ``pixel_face`` and ``ring_nodes`` of the grouped
   algorithm, on the 10 GeV electron with its cone frozen at the reference
   index (one unit, no screen).
2. **Fused**: ``fused_pixel_face`` and ``fused_ring_nodes``, on the 10 GeV
   electron with its spectral cone and ``fuse_bands``.
3. **Segment**: ``a_gauss``, ``front_width_ns``, ``grade_ratio``,
   ``grade_min``, ``panel_max_relative``, ``phi_w_panel``, ``phi_gauss`` and
   ``phi_uniform`` of the segment algorithm, on the track; and the smallest
   ``max_a_breaks`` of the powers of 2 that it needs.
4. **Algorithm**: the time of the segment and the grouped algorithm on the
   first N steps of the 10 GeV electron (frozen cone), and the difference
   of their charge.
5. **Ranges**: the time of :func:`lighthit.prompt_pencils.compress` on the
   steps of the 100 GeV electron with
   :data:`lighthit.prompt_pencils.COMPRESS_RANGE_NODES` from :math:`2^{16}`
   to :math:`2^{20}`.

Columns of sections 1-3, against the defaults, on the OMs whose order 1 is
at least the threshold with the defaults: ``charge`` the relative change of
their summed order 1, ``max OM`` the largest relative change of one OM,
``bins L1`` the summed absolute change of their bins over their summed
bins, ``seconds`` the time of the call (the second of two, compiled).

Usage::

    LIGHTHIT_DATA=... PYTHONPATH=src:<lighthit-g4>/src:<lighthit-g4>/.work/pydeps \\
        python scripts/prompt_settings.py          # all sections
    ... python scripts/prompt_settings.py 3 4       # sections 3 and 4
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

import lighthit as lh
from lighthit import prompt_pencils
from lighthit.prompt import PromptConfig, Segments, thread_count
from lighthit.shower import ShowerTransport

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_screen import electrons, route_kernel, track_beside_cluster  # noqa: E402

#: Changed values of the pencil settings (section 1).
PENCILS = {"cell_m": (0.25, 1.0), "pixel_face": (16, 64), "ring_nodes": (48, 192)}
#: Changed values of the fused settings (section 2).
FUSED = {"fused_pixel_face": (32, 128), "fused_ring_nodes": (96, 384)}
#: Changed values of the segment settings (section 3).
SEGMENT = {"a_gauss": (2, 6), "front_width_ns": (1.25, 5.0), "grade_ratio": (0.15, 0.6),
           "grade_min": (5e-5, 2e-4), "panel_max_relative": (0.25, 1.0), "phi_w_panel": (0.5, 2.0),
           "phi_gauss": (2, 8), "phi_uniform": (8, 32)}
#: Length of the track of section 3, m.
SEGMENT_TRACK_M = 1.0
#: Steps of the electron in section 4.
ALGORITHM_STEPS = (64, 128, 256)
#: Ring nodes of one range in section 5, and the repetitions of each.
RANGE_NODES = (1 << 16, 1 << 17, 1 << 18, 1 << 19, 1 << 20)
REPEATS = 5


def timed(kernel: lh.TransportKernel, source: object, config: PromptConfig) -> tuple:
    """Order 1 per OM, its bins and the time of the second of two calls, s."""
    kernel.transport_prompt(source, config)
    began = perf_counter()
    response = kernel.transport_prompt(source, config)
    return response.charge_orders_pe[:, 1], response.bins_orders_pe[:, :, 1], perf_counter() - began


def compare(kernel: lh.TransportKernel, source: object, base: PromptConfig, changes: dict) -> None:
    """Print a row per changed setting against the defaults ``base``."""
    charge, bins, seconds = timed(kernel, source, base)
    bright = charge >= float(kernel.config.threshold_pe)
    print(f"{int(bright.sum())} OMs with order 1 >= threshold, order 1 {charge[bright].sum():.3f} pe, "
          f"{seconds:.2f} s with the defaults")
    print("setting               value      charge     max OM    bins L1   seconds")
    for name, values in changes.items():
        for value in values:
            other, other_bins, other_seconds = timed(kernel, source, replace(base, **{name: value}))
            total = other[bright].sum() / charge[bright].sum() - 1
            worst = np.max(np.abs(other[bright] / charge[bright] - 1))
            l1 = np.abs(other_bins[bright] - bins[bright]).sum() / bins[bright].sum()
            print(f"{name:20s} {value:7g}  {total:+.2e}  {worst:.2e}  {l1:.2e}  {other_seconds:8.2f}", flush=True)


def smallest_breaks(kernel: lh.TransportKernel, track: lh.CherenkovTrack) -> int:
    """The smallest power of 2 of ``max_a_breaks`` with which the track runs."""
    breaks = 4
    while True:
        try:
            kernel.transport_prompt(track, PromptConfig(element_method="segment", max_a_breaks=breaks))
            return breaks
        except ValueError as error:
            if "max_a_breaks" not in str(error):
                raise
            breaks *= 2


def algorithms(kernel: lh.TransportKernel, steps: lh.SpectralLightElements) -> None:
    """Print section 4."""
    print("steps   segment s   grouped s   grouped/segment charge - 1")
    for count in ALGORITHM_STEPS:
        source = steps.subset(np.arange(len(steps)) < count)
        segment, _, segment_seconds = timed(kernel, source, PromptConfig(element_method="segment", screen=False))
        grouped, _, grouped_seconds = timed(kernel, source, PromptConfig(element_method="grouped", screen=False))
        print(f"{count:5d}  {segment_seconds:10.2f}  {grouped_seconds:10.2f}  {grouped.sum() / segment.sum() - 1:+.2e}",
              flush=True)


def ranges(steps: lh.SpectralLightElements) -> None:
    """Print section 5."""
    config = PromptConfig()
    cone_cosine = Segments.of_elements(steps).cone_cosine
    default = prompt_pencils.COMPRESS_RANGE_NODES
    print(f"{len(steps)} steps, {thread_count()} threads")
    print("nodes per range   median s   min s   max s")
    for nodes in RANGE_NODES:
        prompt_pencils.COMPRESS_RANGE_NODES = nodes
        prompt_pencils.compress(steps, cone_cosine=cone_cosine, config=config)
        times = []
        for _ in range(REPEATS):
            began = perf_counter()
            prompt_pencils.compress(steps, cone_cosine=cone_cosine, config=config)
            times.append(perf_counter() - began)
        print(f"{nodes:15d}  {np.median(times):9.3f}  {min(times):6.3f}  {max(times):6.3f}")
    prompt_pencils.COMPRESS_RANGE_NODES = default


def main(sections: set[int]) -> None:
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    # the shower route sets the glass tables of the bundle on its kernel
    kernel = ShowerTransport(route_kernel(data)).kernel
    small, large = electrons(kernel)
    frozen = replace(small, cone_model="frozen")

    if 1 in sections:
        print("1. Pencils (10 GeV electron, frozen cone)", flush=True)
        compare(kernel, frozen, PromptConfig(screen=False), PENCILS)
    if 2 in sections:
        print("\n2. Fused (10 GeV electron, spectral cone)", flush=True)
        compare(kernel, small, PromptConfig(screen=False, fuse_bands=True), FUSED)
    if 3 in sections:
        print(f"\n3. Segment (track of {SEGMENT_TRACK_M:g} m)", flush=True)
        track = track_beside_cluster(kernel, length_m=SEGMENT_TRACK_M)
        compare(kernel, track, PromptConfig(element_method="segment"), SEGMENT)
        print(f"smallest max_a_breaks: {smallest_breaks(kernel, track)}", flush=True)
    if 4 in sections:
        print("\n4. Algorithm (10 GeV electron, frozen cone)", flush=True)
        algorithms(kernel, frozen)
    if 5 in sections:
        print("\n5. Ranges (100 GeV electron)", flush=True)
        ranges(replace(large, cone_model="frozen"))


if __name__ == "__main__":
    main({int(section) for section in sys.argv[1:]} or {1, 2, 3, 4, 5})
