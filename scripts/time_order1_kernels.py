"""Time the order-1 kernels that have no public entry outside a full route.

* ``segment_pencils``: the point pencils of the 6 m segment of
  ``scripts/order1_accuracy.py`` (from z = -4 m along z, one photon per
  metre) for an OM 3 m off its axis, cone root inside the segment;
* ``full_spectrum_screen``: the screening charges of the pencils of
  ``notebooks/order1.ipynb`` at 32 OMs on a line 2.5 m from the source axis,
  with the screening cells of ``ReceiverPrompt.screen`` (one clock cell, angle
  cells of relative width 0.3) on the notebook tables;

each the best mean of 5 repeats of 5 calls.

Usage::

    NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
"""
from __future__ import annotations

import math
import sys
import timeit
from pathlib import Path

import numpy as np

from lighthit._prompt_numba import pencil_shape
from lighthit._receiver_first_groups import CellGrid, GroupSource, WidthRule, source_pencils
from lighthit._receiver_prompt_numba import SpectrumCharge, full_spectrum_screen
from lighthit._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, inverse_angle_rule
from lighthit._receiver_segment_numba import Segment, segment_pencils
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptConfig
from lighthit.receiver_prompt import CHARGE_ONLY_CLOCK_STEP_NS, SCREEN_THETA_RATIO
from lighthit.receiver_segment import segment_quadrature

sys.path.insert(0, str(Path(__file__).resolve().parent))
from time_order1 import notebook_namespace  # noqa: E402


def main() -> None:
    config = PromptConfig()
    water = synthetic_medium()
    track = Segment(start=np.array([0.0, 0.0, -4.0]), axis=np.array([0.0, 0.0, 1.0]), length=6.0, density=1.0,
                    cone=1 / 1.35, t0=0.0, dtda=1 / 0.2998)
    quadrature = segment_quadrature(config)

    def segment():
        return segment_pencils(receiver=np.array([3.0, 0.0, 0.0]), origin=0.0, R=0.216, speed=water.speed_m_per_ns,
                               segment=track, quadrature=quadrature)

    names = notebook_namespace()
    atlas, pencils = names["atlas"], names["pencils"]
    rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    shape = pencil_shape(direction=pencils["direction"], major=pencils["major"],
                         position_covariance=pencils["pos_cov"])
    grid = CellGrid(R=atlas.radius_m, speed_ref=float(np.max(atlas.tables["speed"])),
                    radial_log_step=config.merge_log_r, clock_step=CHARGE_ONLY_CLOCK_STEP_NS,
                    theta_min=config.merge_theta_min, log_theta_ratio=math.log1p(SCREEN_THETA_RATIO))
    source = GroupSource(
        pencils=source_pencils(pencils, shape),
        polynomial=np.pad(names["acceptance"], (0, 4 - len(names["acceptance"]))), grid=grid,
        width=WidthRule(nodes=rule.tangent, weights=rule.weighted_sec2,
                        covariance_tolerance=1 / config.smoothing_factor ** 2, radial_only=True))
    tables = atlas.tables
    charge = SpectrumCharge(
        log_radii=np.log(atlas.radii_m), R=atlas.radius_m, g=atlas.g, mu=tables["mut"], mus=tables["mus"],
        s0w=tables["s0w"], s2w=tables["s2w"], speed_max=float(np.max(tables["speed"])),
        hit_charge=atlas.hit_charge, miss_charge=atlas.miss_charge, hit_error=atlas.hit_charge,
        miss_error=atlas.miss_charge)  # the screen does not read the errors
    count = 32
    positions = np.c_[np.full(count, 2.5), np.zeros(count), np.linspace(-0.5, 3.5, count)]
    looks = np.tile([0.0, 0.0, -1.0], (count, 1))

    def screen():
        return full_spectrum_screen(positions=positions, looks=looks, origins=np.zeros(count),
                                    targets=np.arange(count), source=source, charge=charge)

    print(f"segment: {len(segment().radii)} point pencils; screening: {len(pencils['w0'])} pencils, "
          f"{int(screen().groups.sum())} groups at {count} OMs")
    for function in (segment, screen):
        best = min(timeit.repeat(function, number=5, repeat=5)) / 5
        print(f"{function.__name__}: {best * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
