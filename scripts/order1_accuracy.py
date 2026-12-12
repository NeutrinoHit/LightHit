"""Accuracy of order 1 through pencil groups: the measurements quoted in the docs and tests.

Prints, in the synthetic water of :func:`lighthit.medium.synthetic_medium`:

1. **Small glass**: a narrow pencil 2 m from a glass of 1 cm at the angles
   0.3, 1 and 2.5 rad; the order 1 of the tables against pi R^2 times the
   single-scattering fluence of :mod:`lighthit.single`, in the charge and in
   1 ns bins (L1), for 65, 129 and 257 angular nodes outside the cone of the
   glass (``tests/test_order1.py``).
2. **Aimed pencil**: the light of a pencil aimed at the glass that the
   radial interpolation puts after the tangent time.
3. **Grouping**: 3000 pencils in a blob of 0.15 m and 0.25 rad seen from
   3 m, two bands; groups with the cells of ``PromptConfig`` scaled by s
   against the single pencils (cells 1e-6 of the default); the error ratio
   of neighbouring scales and its power of 2.
4. **Notebook source**: the pencils and groups of ``notebooks/order1.ipynb``
   and their grouping error.
5. **Segment constants**: the order 1 of a straight segment through
   :func:`lighthit._receiver_segment_numba.segment_pencils` with
   ``CONE_GRADING_ANGLE``, ``ROOT_OUTSIDE_STEP`` and ``FAR_FROM_CONE``
   halved and doubled, against the defaults, for OMs with the cone root
   inside the segment and before it.

Usage::

    python scripts/order1_accuracy.py
"""
from __future__ import annotations

import contextlib
import io
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from numba import njit
from scipy.integrate import quad

from lighthit import _receiver_segment_numba as segment_kernels
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptConfig
from lighthit.receiver import SphereSurface
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.single import single_scattering_rate

sys.path.insert(0, str(Path(__file__).resolve().parent))
from time_order1 import notebook_namespace  # noqa: E402

WATER = synthetic_medium()


def narrow_pencils(direction: np.ndarray, *, time_ns: float = 0.0) -> dict:
    """Narrow pencils from the origin, one per direction, of unit light (as in ``tests/test_order1.py``)."""
    direction = np.atleast_2d(np.asarray(direction, float))
    count = len(direction)
    major = np.cross(direction, [0.0, 1.0, 0.0])
    major[np.linalg.norm(major, axis=1) < 1e-12] = [1.0, 0.0, 0.0]
    major /= np.linalg.norm(major, axis=1)[:, None]
    return dict(position=np.zeros((count, 3)), direction=direction, major=major, w0=np.ones(count),
                w2=np.zeros(count), time=np.full(count, time_ns), var_major=np.zeros(count),
                var_minor=np.zeros(count), pos_cov=np.zeros((count, 6)))


def scaled_cells(config: PromptConfig, scale: float) -> PromptConfig:
    """The grouping cells of ``config`` times ``scale``."""
    return replace(config, merge_log_r=config.merge_log_r * scale, merge_tau_ns=config.merge_tau_ns * scale,
                   merge_theta_ratio=config.merge_theta_ratio * scale,
                   merge_theta_min=config.merge_theta_min * scale)


def charge_and_bins(atlas: FirstEntryAtlas, pencils: dict, receiver: np.ndarray, look: np.ndarray,
                    acceptance: np.ndarray, config: PromptConfig, edges: np.ndarray):
    """Charge, bins and group count of the pencils at one OM."""
    grouping = atlas.pencil_groups(dict(pencils), receiver, look, acceptance, config)
    groups = grouping.groups
    response = atlas.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments,
                                edges)
    charge = response.charge
    bins = response.bins
    return charge, bins, len(groups.radii)


def relative_errors(charge: float, bins: np.ndarray, reference_charge: float, reference_bins: np.ndarray):
    """Signed relative charge error and L1 bin error."""
    return charge / reference_charge - 1, np.abs(bins - reference_bins).sum() / np.abs(reference_bins).sum()


def small_glass() -> None:
    print("1. Small glass (R = 1 cm, r = 2 m) against pi R^2 x single scattering")
    one_band = dict(mut=np.array([WATER.extinction_per_m]), mus=np.array([WATER.scattering_per_m]),
                    speed=np.array([WATER.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))
    r, radius = 2.0, 0.01
    area = np.pi * radius ** 2
    front = r / WATER.speed_m_per_ns
    edges = np.r_[front - 1.0, np.arange(front + 2.0, front + 60.0, 1.0)]
    for miss_nodes in (65, 129, 257):
        atlas = FirstEntryAtlas.build(radii_m=np.array([1.9, 2.1]), surface=SphereSurface(radius), g=WATER.g,
                                      tables=one_band,
                                      config=FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=miss_nodes,
                                                                   time_nodes=129, path_nodes=64))
        for theta in (0.3, 1.0, 2.5):
            pencils = narrow_pencils([np.sin(theta), 0.0, np.cos(theta)])
            charge, bins, _ = charge_and_bins(atlas, pencils, np.array([0.0, 0.0, r]), np.array([0.0, 0.0, 1.0]),
                                              np.array([1.0, 0.0, 0.0, 0.0]), PromptConfig(), edges)

            def rate(t, theta=theta):
                return single_scattering_rate([t], radius_m=r, cosine=np.cos(theta), medium=WATER)[0]

            expected = area * quad(rate, front, front + 3000.0, limit=400,
                                   points=[front + 1.0, front + 10.0, front + 100.0])[0]
            expected_bins = area * np.array([quad(rate, max(lo, front), hi, limit=200)[0] if hi > front else 0.0
                                             for lo, hi in zip(edges[:-1], edges[1:])])
            charge_error, bin_error = relative_errors(charge * area, bins * area, expected, expected_bins)
            print(f"   angular nodes {miss_nodes:3d}, theta {theta:.1f}: charge {charge_error:+.2%}, "
                  f"bins (L1) {bin_error:.2%}")

    # 2. a pencil aimed at the glass, emitted at t0
    atlas = FirstEntryAtlas.build(radii_m=np.array([1.9, 2.1]), surface=SphereSurface(radius), g=WATER.g,
                                  tables=one_band,
                                  config=FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=129, time_nodes=129,
                                                               path_nodes=64))
    t0 = 3.0
    first, last = t0 + (r - radius) / WATER.speed_m_per_ns, t0 + np.sqrt(r * r - radius * radius) / WATER.speed_m_per_ns
    edges = np.array([first - 2.0, first - 1e-9, last + 1e-9, last + 2.0])
    charge, bins, _ = charge_and_bins(atlas, narrow_pencils([0.0, 0.0, 1.0], time_ns=t0), np.array([0.0, 0.0, r]),
                                      np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0, 0.0]), PromptConfig(),
                                      edges)
    print("2. Pencil aimed at the glass: light after the tangent time "
          f"{bins[2] / charge:.1e}, before the straight path {bins[0] / charge:.1e}")


def grouping_blob() -> None:
    print("3. Grouping error, 3000 pencils (blob 0.15 m, 0.25 rad, OM at 3 m), two bands")
    tables = dict(mut=np.array([0.1, 0.13]), mus=np.array([0.02, 0.025]), speed=np.array([0.22, 0.215]),
                  s0w=np.array([0.4, 0.6]), s2w=np.array([0.4, 0.6]) / 1.35 ** 2)
    atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 2.5, 3.2, 4.0]), surface=SphereSurface(0.216), g=0.5,
                                  tables=tables,
                                  config=FirstEntryAtlasConfig(hit_nodes=17, miss_nodes=65, time_nodes=129,
                                                               path_nodes=64))
    rng = np.random.default_rng(3)
    count = 3000
    direction = np.array([0.6, 0.0, 0.8]) + rng.normal(scale=0.25, size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    pencils = narrow_pencils(direction)
    pencils.update(position=rng.normal(scale=0.15, size=(count, 3)), w0=np.full(count, 1 / count),
                   w2=np.full(count, -0.5 / count), time=rng.uniform(0.0, 3.0, count))
    arguments = (np.array([0.0, 0.0, 3.0]), np.array([0.3, 0.4, np.sqrt(0.75)]), np.array([0.3, 0.5, 0.2, -0.05]))
    scan(atlas, pencils, arguments, np.arange(5.0, 60.0, 0.5))


def scan(atlas: FirstEntryAtlas, pencils: dict, arguments: tuple, edges: np.ndarray) -> None:
    """Grouping errors at cells x 0.25 ... x 4 against the single pencils."""
    single_charge, single_bins, single_count = charge_and_bins(atlas, pencils, *arguments,
                                                               scaled_cells(PromptConfig(), 1e-6), edges)
    print(f"   single pencils: {single_count} groups")
    previous = None
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        charge, bins, count = charge_and_bins(atlas, pencils, *arguments, scaled_cells(PromptConfig(), scale),
                                              edges)
        charge_error, bin_error = relative_errors(charge, bins, single_charge, single_bins)
        line = f"   cells x{scale:<4g} {count:6d} groups: charge {charge_error:+.1e}, bins (L1) {bin_error:.1e}"
        if previous is not None and previous[0] != 0 and previous[1] != 0:
            charge_ratio, bin_ratio = abs(charge_error / previous[0]), bin_error / previous[1]
            line += (f"; x{charge_ratio:.1f} and x{bin_ratio:.1f} from half the cells "
                     f"(power {np.log2(charge_ratio):.1f} and {np.log2(bin_ratio):.1f})")
        print(line)
        previous = (charge_error, bin_error)


def notebook_source() -> None:
    print("4. Source of notebooks/order1.ipynb")
    with contextlib.redirect_stdout(io.StringIO()):
        names = notebook_namespace()
    pencils = names["pencils"]
    print(f"   {len(pencils['w0'])} pencils")
    scan(names["atlas"], pencils, (names["receiver"], names["look"], names["acceptance"]), names["edges"])


def segment_charge(atlas: FirstEntryAtlas, pencils_of, receiver: np.ndarray, edges: np.ndarray):
    """Charge and bins of a 6 m segment at the OM through point pencils, isotropic acceptance."""
    config = PromptConfig()
    ax, aw = np.polynomial.legendre.leggauss(config.a_gauss)
    gx, gw = np.polynomial.legendre.leggauss(config.phi_gauss)
    nodes = pencils_of(receiver, np.array([0.0, 0.0, -4.0]), np.array([0.0, 0.0, 1.0]), 6.0, 1.0, 1 / 1.35, 0.0,
                       1 / 0.2998, 0.0, 0.216, WATER.speed_m_per_ns, config.front_width_ns, config.grade_ratio,
                       config.grade_min, config.panel_max_relative, config.phi_w_panel, config.phi_uniform,
                       config.max_a_breaks, ax, aw, gx, gw, True)
    moments = np.zeros((len(nodes.radii), 2, 10))
    moments[:, 0, 0] = nodes.weights
    response = atlas.sum_groups(nodes.radii, nodes.angles, nodes.clocks, np.zeros(len(nodes.radii)), moments,
                                edges)
    charge = response.charge
    bins = response.bins
    return charge, bins, len(nodes.radii)


def segment_constants() -> None:
    print("5. Segment constants: a 6 m segment from z = -4 m along z; OMs with the cone root inside it and before it")
    tables = dict(mut=np.array([WATER.extinction_per_m]), mus=np.array([WATER.scattering_per_m]),
                  speed=np.array([WATER.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))
    atlas = FirstEntryAtlas.build(radii_m=np.array([0.4, 0.8, 1.6, 3.2, 6.4, 12.8]), surface=SphereSurface(0.216),
                                  g=WATER.g, tables=tables,
                                  config=FirstEntryAtlasConfig(hit_nodes=17, miss_nodes=65, time_nodes=129,
                                                               path_nodes=64))
    edges = np.arange(0.0, 120.0, 1.0)
    panel_edges, pencils = segment_kernels.segment_panel_edges, segment_kernels.segment_pencils
    for receiver in (np.array([3.0, 0.0, 0.0]), np.array([0.5, 0.0, 1.0]), np.array([3.0, 0.0, -5.0])):
        reference = segment_charge(atlas, pencils, receiver, edges)
        print(f"   OM at {receiver.tolist()}: {reference[2]} nodes with the defaults")
        for name in ("CONE_GRADING_ANGLE", "ROOT_OUTSIDE_STEP", "FAR_FROM_CONE"):
            default = getattr(segment_kernels, name)
            for factor in (0.5, 2.0):
                setattr(segment_kernels, name, default * factor)
                segment_kernels.segment_panel_edges = njit(panel_edges.py_func)
                varied = njit(pencils.py_func)
                try:
                    charge, bins, count = segment_charge(atlas, varied, receiver, edges)
                finally:
                    setattr(segment_kernels, name, default)
                    segment_kernels.segment_panel_edges = panel_edges
                charge_error, bin_error = relative_errors(charge, bins, reference[0], reference[1])
                print(f"   {name} x{factor:g}: {count} nodes, charge {charge_error:+.1e}, bins (L1) {bin_error:.1e}")


def main() -> None:
    small_glass()
    grouping_blob()
    notebook_source()
    segment_constants()


if __name__ == "__main__":
    main()
