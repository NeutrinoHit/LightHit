"""Time the order-1 kernels that have no public entry outside a full route.

* ``segment_pencils``: the point pencils of the 6 m segment of
  ``scripts/order1_accuracy.py`` (from z = -4 m along z, one photon per
  metre) for an OM 3 m off its axis, cone root inside the segment;
* ``screen_batch``: the screening charges of the pencils of
  ``notebooks/order1.ipynb`` at 32 OMs on a line 2.5 m from the source axis,
  with the screening cells of ``ReceiverPrompt.screen`` (one clock cell, angle
  cells of relative width 0.3) on the notebook tables;

each the best mean of 5 repeats of 5 calls.

Usage::

    NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
"""
from __future__ import annotations

import sys
import timeit
from pathlib import Path

import numpy as np

from lighthit._prompt_numba import pencil_shape
from lighthit._receiver_first_lookup import charge_groups
from lighthit._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, inverse_angle_rule, screen_batch
from lighthit._receiver_segment_numba import segment_pencils
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from time_order1 import notebook_namespace  # noqa: E402


def main() -> None:
    config = PromptConfig()
    water = synthetic_medium()
    ax, aw = np.polynomial.legendre.leggauss(config.a_gauss)
    gx, gw = np.polynomial.legendre.leggauss(config.phi_gauss)

    def segment():
        return segment_pencils(np.array([3.0, 0.0, 0.0]), np.array([0.0, 0.0, -4.0]), np.array([0.0, 0.0, 1.0]),
                               6.0, 1.0, 1 / 1.35, 0.0, 1 / 0.2998, 0.0, 0.216, water.speed_m_per_ns,
                               config.front_width_ns, config.grade_ratio, config.grade_min,
                               config.panel_max_relative, config.phi_w_panel, config.phi_uniform,
                               config.max_a_breaks, ax, aw, gx, gw, True)

    names = notebook_namespace()
    atlas, pencils = names["atlas"], names["pencils"]
    rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    shape = pencil_shape(direction=pencils["direction"], major=pencils["major"],
                         position_covariance=pencils["pos_cov"])
    source = (pencils["position"], pencils["direction"], pencils["w0"], pencils["w2"], pencils["time"],
              pencils["major"], pencils["var_major"], pencils["var_minor"], shape,
              np.pad(names["acceptance"], (0, 4 - len(names["acceptance"]))), atlas.radius_m,
              config.merge_log_r, 1e300, config.merge_theta_min, 0.3, float(np.max(atlas.tables["speed"])),
              rule.tangent, rule.weighted_sec2, 1 / config.smoothing_factor ** 2, None, True)
    tables = atlas.tables
    lookup = (np.log(atlas.radii_m), atlas.radius_m, atlas.g, tables["mut"], tables["mus"], tables["s0w"],
              tables["s2w"], float(np.max(tables["speed"])), atlas.hit_charge, atlas.miss_charge)
    count = 32
    positions = np.c_[np.full(count, 2.5), np.zeros(count), np.linspace(-0.5, 3.5, count)]
    looks = np.tile([0.0, 0.0, -1.0], (count, 1))

    def screen():
        return screen_batch(positions, looks, np.zeros(count), np.arange(count), source, charge_groups, lookup)

    print(f"segment: {len(segment().radii)} point pencils; screening: {len(pencils['w0'])} pencils, "
          f"{int(screen().groups.sum())} groups at {count} OMs")
    for function in (segment, screen):
        best = min(timeit.repeat(function, number=5, repeat=5)) / 5
        print(f"{function.__name__}: {best * 1e3:.2f} ms")


if __name__ == "__main__":
    main()
