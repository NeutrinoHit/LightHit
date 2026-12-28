"""Order 1 through pencil groups: analytic limits, the grouping error and numpy references of the kernels."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from lighthit._prompt_numba import (N_PENCIL_MOMENTS, compress_subsegments,
                                    cube_sphere_pixel, finish_pencils, min_distance_to_segments,
                                    pencil_shape, subsegment_cells)
from lighthit._receiver_band_first import (BandCharge, BandTime, GroupColumns, GroupReading, charge_bounds, charge_only,
                                           fold_row, node_paths, sum_band_groups)
from lighthit._receiver_acceptance_moments import EXPONENTS, add_narrow_moments, second_moment, third_moment
from lighthit._receiver_first_groups import (CellGrid, FilledTable, GroupNodes, _add_nodes, _cell_means,
                                             _empty_table, angular_spread, pencil_frame, tilted_frame)
from lighthit._receiver_first_lookup import atlas_cell, charge_groups, local_cdf_average
from lighthit._receiver_prompt_numba import SpectrumCharge
from lighthit._receiver_segment_numba import (FrontClock, Segment, SegmentQuadrature, axis_frame, segment_panel_edges,
                                              segment_pencils)
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptConfig
from lighthit.receiver import SphereSurface
from lighthit.receiver_first_atlas import LATE_MARGIN_NS, FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_time import panel_cdf
from lighthit.single import single_scattering_rate

WATER = synthetic_medium()


def one_band(medium):
    """Glass-table optics of one band with only the isotropic Cherenkov field."""
    return dict(mut=np.array([medium.extinction_per_m]), mus=np.array([medium.scattering_per_m]),
                speed=np.array([medium.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))


def narrow_pencils(direction, *, time_ns=0.0):
    """Narrow pencils from the origin, one per direction, of unit light."""
    direction = np.atleast_2d(np.asarray(direction, float))
    count = len(direction)
    major = np.cross(direction, [0.0, 1.0, 0.0])
    major[np.linalg.norm(major, axis=1) < 1e-12] = [1.0, 0.0, 0.0]
    major /= np.linalg.norm(major, axis=1)[:, None]
    return dict(position=np.zeros((count, 3)), direction=direction, major=major, w0=np.ones(count),
                w2=np.zeros(count), time=np.full(count, time_ns), var_major=np.zeros(count),
                var_minor=np.zeros(count), shape=np.zeros((count, 4)))


@pytest.fixture(scope="module")
def small_glass():
    """Tables of a glass of 1 cm at 2 m in the synthetic water.

    R/r = 0.005, so the light entering the glass is the fluence at the OM
    centre times pi R^2. 129 angular nodes outside the cone of the glass
    keep the interpolation of the strongly forward g = 0.9 below 0.5 % in
    the charge; at theta = 0.3 the difference halves with every doubling of
    the nodes: 65 nodes +0.95 %, 129 nodes +0.46 %, 257 nodes +0.23 %
    (python scripts/order1_accuracy.py, section 1).
    """
    return FirstEntryAtlas.build(radii_m=np.array([1.9, 2.1]), surface=SphereSurface(0.01), g=WATER.g,
                                 tables=one_band(WATER),
                                 config=FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=129, time_nodes=129,
                                                              path_nodes=64))


@pytest.mark.parametrize("theta", [0.3, 1.0, 2.5])
def test_order1_of_a_small_glass_is_pi_r2_times_the_single_scattering_fluence(small_glass, theta):
    # a pencil at the angle theta to the direction of an OM 2 m away; the
    # light entering a sphere of radius R is pi R^2 times the fluence, and
    # the fluence of order 1 is lighthit.single. The glass is reached up to
    # R/v = 0.05 ns before the centre, so the first bin spans the front.
    # Measured at theta = 0.3, 1, 2.5 (python scripts/order1_accuracy.py,
    # section 1, 129 nodes): +0.46 %, +0.34 %, +0.14 % in the charge, 0.62 %,
    # 1.02 %, 0.71 % in the bins (L1). The bounds, 1 % and 2 %, are about
    # twice the largest of these.
    r = 2.0
    radius = 0.01
    pencils = narrow_pencils([np.sin(theta), 0.0, np.cos(theta)])
    grouping = small_glass.pencil_groups(pencils, np.array([0.0, 0.0, r]), np.array([0.0, 0.0, 1.0]),
                                         np.array([1.0, 0.0, 0.0, 0.0]), PromptConfig())
    groups = grouping.groups
    front = r / WATER.speed_m_per_ns
    edges = np.r_[front - 1.0, np.arange(front + 2.0, front + 60.0, 1.0)]
    response = small_glass.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads,
                                      groups.moments, edges)
    charge = response.charge
    bins = response.bins

    def rate(t):
        return single_scattering_rate([t], radius_m=r, cosine=np.cos(theta), medium=WATER)[0]

    area = np.pi * radius ** 2
    expected = area * quad(rate, front, front + 3000.0, limit=400,
                           points=[front + 1.0, front + 10.0, front + 100.0])[0]
    expected_bins = area * np.array([quad(rate, max(lo, front), hi, limit=200)[0] if hi > front else 0.0
                                     for lo, hi in zip(edges[:-1], edges[1:])])
    assert charge * area == pytest.approx(expected, rel=0.01)
    assert np.abs(bins * area - expected_bins).sum() < 0.02 * expected_bins.sum()


def test_order1_of_a_pencil_aimed_at_the_glass_lies_between_the_straight_and_the_tangent_path(small_glass):
    # a pencil aimed at the OM, emitted at t0: its light scatters before the
    # glass and enters it between the straight path r - R and the tangent
    # length sqrt(r^2 - R^2) (the hit branch of the tables), so all of it
    # arrives in [t0 + (r - R)/v, t0 + sqrt(r^2 - R^2)/v]; the radial
    # interpolation between the rows at 1.9 and 2.1 m leaves 6.4e-5 of it
    # after the tangent time (python scripts/order1_accuracy.py, section 2);
    # the bound 1e-4 is 1.6 times that
    r, radius, t0 = 2.0, 0.01, 3.0
    pencils = narrow_pencils([0.0, 0.0, 1.0], time_ns=t0)
    grouping = small_glass.pencil_groups(pencils, np.array([0.0, 0.0, r]), np.array([0.0, 0.0, 1.0]),
                                         np.array([1.0, 0.0, 0.0, 0.0]), PromptConfig())
    groups = grouping.groups
    assert groups.clocks[0] == t0
    speed = WATER.speed_m_per_ns
    first, last = t0 + (r - radius) / speed, t0 + np.sqrt(r * r - radius * radius) / speed
    edges = np.array([first - 2.0, first - 1e-9, last + 1e-9, last + 2.0])
    response = small_glass.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads,
                                      groups.moments, edges)
    charge = response.charge
    bins = response.bins
    assert bins[0] == 0.0
    assert bins[2] < 1e-4 * charge
    assert bins[1] + bins[2] == pytest.approx(charge, rel=1e-12)


@pytest.fixture(scope="module")
def water_tables():
    tables = dict(mut=np.array([0.1, 0.13]), mus=np.array([0.02, 0.025]), speed=np.array([0.22, 0.215]),
                  s0w=np.array([0.4, 0.6]), s2w=np.array([0.4, 0.6]) / 1.35 ** 2)
    return FirstEntryAtlas.build(radii_m=np.array([2.0, 2.5, 3.2, 4.0]), surface=SphereSurface(0.216), g=0.5,
                                 tables=tables,
                                 config=FirstEntryAtlasConfig(hit_nodes=17, miss_nodes=65, time_nodes=129,
                                                              path_nodes=64))


def test_grouping_error_is_small_and_of_second_order_in_the_cell_widths(water_tables):
    # 3000 pencils in a blob of 0.15 m and 0.25 rad, an OM 3 m away; groups
    # with the cells of PromptConfig scaled by s against the single pencils
    # (cells 1e-6 times smaller). Measured (python scripts/order1_accuracy.py,
    # section 3): s = 1 gives -6.0e-4 in the charge and 6.2e-4 in the bins
    # (L1); s = 2 gives 6.1 and 6.5 times more, s = 0.5 18 and 11 times less.
    # The bound 1e-3 is 1.6 times the error at s = 1; a second-order error
    # would change by 4 per halving of the cells, the measured change is
    # larger on both sides.
    rng = np.random.default_rng(3)
    count = 3000
    direction = np.array([0.6, 0.0, 0.8]) + rng.normal(scale=0.25, size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    pencils = narrow_pencils(direction)
    pencils.update(position=rng.normal(scale=0.15, size=(count, 3)), w0=np.full(count, 1 / count),
                   w2=np.full(count, -0.5 / count), time=rng.uniform(0.0, 3.0, count))
    receiver, look = np.array([0.0, 0.0, 3.0]), np.array([0.3, 0.4, np.sqrt(0.75)])
    acceptance = np.array([0.3, 0.5, 0.2, -0.05])
    edges = np.arange(5.0, 60.0, 0.5)

    def errors(scale, reference=None):
        base = PromptConfig()
        config = replace(base, merge_log_r=base.merge_log_r * scale, merge_tau_ns=base.merge_tau_ns * scale,
                         merge_theta_ratio=base.merge_theta_ratio * scale,
                         merge_theta_min=base.merge_theta_min * scale)
        grouping = water_tables.pencil_groups(dict(pencils), receiver, look, acceptance, config)
        groups = grouping.groups
        response = water_tables.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads,
                                           groups.moments, edges)
        charge = response.charge
        bins = response.bins
        if reference is None:
            return charge, bins
        return abs(charge / reference[0] - 1), np.abs(bins - reference[1]).sum() / np.abs(reference[1]).sum()

    single = errors(1e-6)
    charge_error, bin_error = errors(1.0, single)
    coarse_charge, coarse_bins = errors(2.0, single)
    fine_charge, fine_bins = errors(0.5, single)
    assert charge_error < 1e-3 and bin_error < 1e-3
    assert coarse_charge > 4 * charge_error and coarse_bins > 4 * bin_error
    assert fine_charge < charge_error / 4 and fine_bins < bin_error / 4


# ---------------------------------------------------------------------------
# numpy references of the kernels
# ---------------------------------------------------------------------------

def test_cube_sphere_pixel_matches_numpy():
    rng = np.random.default_rng(1)
    vectors = rng.normal(size=(2000, 3))
    vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    pixels = 6
    largest = np.argmax(np.abs(vectors), axis=1)
    rows = np.arange(len(vectors))
    major = vectors[rows, largest]
    others = np.array([[1, 2], [0, 2], [0, 1]])[largest]
    a = vectors[rows, others[:, 0]] / np.abs(major)
    b = vectors[rows, others[:, 1]] / np.abs(major)
    face = 2 * largest + (major < 0)
    i = np.clip(((np.arctan(a) + np.pi / 4) / (np.pi / 2) * pixels).astype(int), 0, pixels - 1)
    j = np.clip(((np.arctan(b) + np.pi / 4) / (np.pi / 2) * pixels).astype(int), 0, pixels - 1)
    expected = (face * pixels + i) * pixels + j
    actual = [cube_sphere_pixel(sx=x, sy=y, sz=z, face_pixels=pixels) for x, y, z in vectors]
    np.testing.assert_array_equal(actual, expected)


def test_ring_bins_hold_the_moments_of_uniform_rings_on_segments():
    # N equally spaced azimuths: sum cos = 0, sum cos^2 = N/2; a segment cut
    # into n pieces with the piece variance (L/n)^2/12 has the second moment
    # of the uniform segment, m m^T + L^2/12 u u^T
    rng = np.random.default_rng(2)
    count, ring = 5, 8
    start = rng.normal(size=(count, 3))
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(0.2, 1.5, count)
    c0 = rng.uniform(1.0, 2.0, count)
    cone = rng.uniform(0.6, 0.9, count)
    t0 = rng.uniform(0.0, 3.0, count)
    t1 = t0 + length / 0.3
    cell, step = 0.4, 0.2
    ends = start + length[:, None] * direction
    origin = np.minimum(start.min(0), ends.min(0)) - cell
    dims = np.ceil((np.maximum(start.max(0), ends.max(0)) + cell - origin) / cell).astype(np.int64) + 1
    cells = subsegment_cells(start=start, direction=direction, length=length, start_ns=t0, end_ns=t1,
                             cell_m=cell, a_step=step, origin_m=origin, dims=dims)
    bins = compress_subsegments(start=start, direction=direction, length=length, coefficient0=c0,
                                coefficient2=-c0, cone_cosine=cone, start_ns=t0, end_ns=t1, cell_m=cell,
                                face_pixels=8, ring_nodes=ring, a_step=step, origin_m=origin, dims=dims,
                                element=cells.element, sub=cells.sub, capacity=16)
    total = bins.moments.sum(axis=0)
    middle = start + 0.5 * length[:, None] * direction
    sine2 = 1 - cone ** 2
    arc = (2 * np.pi * np.sqrt(sine2) / ring) ** 2 / 12
    normal = np.eye(3)[None] - direction[:, :, None] * direction[:, None, :]
    along = direction[:, :, None] * direction[:, None, :]
    directions2 = c0[:, None, None] * (cone[:, None, None] ** 2 * along
                                       + (sine2 / 2 + arc / 2)[:, None, None] * normal)
    positions2 = c0[:, None, None] * (middle[:, :, None] * middle[:, None, :]
                                      + (length ** 2 / 12)[:, None, None] * along)
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    expected = np.concatenate([[c0.sum(), -c0.sum()], c0 @ middle, [c0 @ (0.5 * (t0 + t1))],
                               (c0 * cone) @ direction,
                               [directions2[:, a, b].sum() for a, b in pairs],
                               [positions2[:, a, b].sum() for a, b in pairs]])
    np.testing.assert_allclose(total, expected, rtol=1e-12, atol=1e-12)
    assert len(total) == N_PENCIL_MOMENTS


def test_finish_pencils_matches_numpy_eigen_axes():
    rng = np.random.default_rng(4)
    nodes = rng.normal(size=(50, 3)) * [0.2, 0.1, 0.05] + [0.0, 0.0, 1.0]
    nodes /= np.linalg.norm(nodes, axis=1)[:, None]
    weight = rng.uniform(0.5, 1.0, 50)
    point = rng.normal(size=(50, 3))
    rows = np.zeros((50, N_PENCIL_MOMENTS))
    rows[:, 0] = weight
    rows[:, 2:5] = weight[:, None] * point
    rows[:, 6:9] = weight[:, None] * nodes
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    rows[:, 9:15] = np.stack([weight * nodes[:, a] * nodes[:, b] for a, b in pairs], axis=1)
    rows[:, 15:21] = np.stack([weight * point[:, a] * point[:, b] for a, b in pairs], axis=1)
    pencils = finish_pencils(np.zeros(50, np.int64), rows, np.arange(50))
    mean = weight @ nodes / weight.sum()
    covariance = np.cov(nodes.T, aweights=weight, bias=True)
    direction = mean / np.linalg.norm(mean)
    projector = np.eye(3) - np.outer(direction, direction)
    values, vectors = np.linalg.eigh(projector @ covariance @ projector)
    np.testing.assert_allclose(pencils.direction[0], direction, rtol=1e-12)
    np.testing.assert_allclose([pencils.var_major[0], pencils.var_minor[0]], values[[2, 1]], rtol=1e-9)
    assert abs(abs(pencils.major[0] @ vectors[:, 2]) - 1) < 1e-9
    position_mean = weight @ point / weight.sum()
    np.testing.assert_allclose(pencils.position[0], position_mean, rtol=1e-12)
    position_cov = np.cov(point.T, aweights=weight, bias=True)
    major, minor = pencils.major[0], np.cross(pencils.direction[0], pencils.major[0])
    expected = [major @ position_cov @ major, minor @ position_cov @ minor, major @ position_cov @ minor,
                np.trace(position_cov)]
    np.testing.assert_allclose(pencils.shape[0], expected, atol=1e-12)


def test_pencil_shape_and_distance_match_numpy():
    rng = np.random.default_rng(5)
    direction = rng.normal(size=(20, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    major = np.cross(direction, rng.normal(size=(20, 3)))
    major /= np.linalg.norm(major, axis=1)[:, None]
    root = rng.normal(size=(20, 3, 3))
    sigma = root @ root.transpose(0, 2, 1)
    packed = sigma[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    shape = pencil_shape(direction=direction, major=major, position_covariance=packed)
    minor = np.cross(direction, major)
    np.testing.assert_allclose(shape[:, 0], np.einsum('pi,pij,pj->p', major, sigma, major), rtol=1e-12)
    np.testing.assert_allclose(shape[:, 1], np.einsum('pi,pij,pj->p', minor, sigma, minor), rtol=1e-12)
    np.testing.assert_allclose(shape[:, 2], np.einsum('pi,pij,pj->p', major, sigma, minor), atol=1e-12)
    np.testing.assert_allclose(shape[:, 3], np.trace(sigma, axis1=1, axis2=2), rtol=1e-12)

    receivers = rng.normal(scale=3.0, size=(30, 3))
    start, length = rng.normal(size=(20, 3)), rng.uniform(0.1, 2.0, 20)
    along = np.clip(np.einsum('rpi,pi->rp', receivers[:, None] - start[None], direction), 0, length)
    nearest = start[None] + along[:, :, None] * direction[None]
    expected = np.linalg.norm(receivers[:, None] - nearest, axis=2).min(axis=1)
    np.testing.assert_allclose(min_distance_to_segments(receivers=receivers, start=start, direction=direction,
                                                        length=length), expected, rtol=1e-12)


def test_narrow_moments_give_the_mean_acceptance_of_mirror_symmetric_arrivals():
    # sum_m v_m M_m = <A(l . u)> for any arrival distribution symmetric in y
    rng = np.random.default_rng(6)
    arrivals = rng.normal(size=(4000, 3)) + [0.3, 0.0, 0.5]
    arrivals /= np.linalg.norm(arrivals, axis=1)[:, None]
    arrivals = np.concatenate([arrivals, arrivals * [1.0, -1.0, 1.0]])
    x, z = arrivals[:, 0], arrivals[:, 2]
    moments = np.stack([np.ones_like(x), x, z, x * x, x * z, z * z, x ** 3, x * x * z, x * z * z, z ** 3]).mean(1)
    acceptance = np.array([0.3, 0.5, 0.2, -0.05])
    for look in [np.array([0.3, 0.4, np.sqrt(0.75)]), np.array([0.0, 1.0, 0.0]), np.array([0.6, 0.0, -0.8])]:
        row = np.zeros(20)
        add_narrow_moments(row=row, fields=(0, 10), w0=1.0, w2=0.0, x=look[0], z=look[2], polynomial=acceptance)
        expected = np.polynomial.polynomial.polyval(arrivals @ look, acceptance).mean()
        assert row[:10] @ moments == pytest.approx(expected, rel=1e-12)

    looks = rng.normal(size=(5, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    raw = np.prod(looks[:, None, :] ** EXPONENTS[None], axis=2).mean(axis=0)
    a, b, c = rng.normal(size=(3, 3))
    assert second_moment(raw=raw, a=a, b=b) == pytest.approx(np.mean((looks @ a) * (looks @ b)), rel=1e-12)
    assert third_moment(raw=raw, a=a, b=b, c=c) == pytest.approx(
        np.mean((looks @ a) * (looks @ b) * (looks @ c)), rel=1e-12)


def test_frame_spread_and_tilt_match_numpy_rotations():
    rng = np.random.default_rng(7)
    for _ in range(20):
        h, s, look = rng.normal(size=(3, 3))
        h, s, look = h / np.linalg.norm(h), s / np.linalg.norm(s), look / np.linalg.norm(look)
        major = np.cross(s, rng.normal(size=3))
        major /= np.linalg.norm(major)
        frame = pencil_frame(hx=h[0], hy=h[1], hz=h[2], sx=s[0], sy=s[1], sz=s[2], cosine=h @ s, major=major,
                             look=look)
        x_axis = (h - (h @ s) * s) / np.linalg.norm(h - (h @ s) * s)
        assert frame.theta == pytest.approx(np.arccos(np.clip(h @ s, -1, 1)), rel=1e-9)
        np.testing.assert_allclose([frame.nx, frame.ny, frame.nz], x_axis, rtol=1e-12, atol=1e-14)
        assert (frame.lx, frame.lz) == pytest.approx((look @ x_axis, look @ s), rel=1e-12, abs=1e-14)

        # covariance of the angles in the axes (a, b) turned into (x, y)
        sigma = rng.normal(size=(3, 3)) * 0.01
        sigma = sigma @ sigma.T
        shape = pencil_shape(direction=s[None], major=major[None],
                             position_covariance=sigma[None, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]])[0]
        r, var_major, var_minor = 3.0, 1e-3, 4e-4
        minor = np.cross(s, major)
        m = np.array([[var_major + major @ sigma @ major / r ** 2, major @ sigma @ minor / r ** 2],
                      [major @ sigma @ minor / r ** 2, var_minor + minor @ sigma @ minor / r ** 2]])
        y_axis = np.cross(s, x_axis)
        turn = np.array([[major @ x_axis, minor @ x_axis], [major @ y_axis, minor @ y_axis]])
        expected = turn @ m @ turn.T
        spread = angular_spread(direction=s, major=major, shape=shape, var_major=var_major, var_minor=var_minor,
                                r=r, nx=x_axis[0], ny=x_axis[1], nz=x_axis[2], threshold=0.0)
        assert spread.wide
        np.testing.assert_allclose([spread.cxx, spread.cyy, spread.cxy],
                                   [expected[0, 0], expected[1, 1], expected[0, 1]], rtol=1e-9, atol=1e-15)

        # a group direction tilted by L xi in its own frame
        theta = rng.uniform(0.0, np.pi)
        l11, l21, l22, xi0, xi1 = rng.normal(size=5) * [0.1, 0.05, 0.1, 1.0, 1.0]
        rotation = np.empty((3, 3))
        angle = tilted_frame(h0=np.sin(theta), h2=np.cos(theta), l11=l11, l21=l21, l22=l22, xi0=xi0, xi1=xi1,
                             rotation=rotation)
        tilted = np.array([l11 * xi0, l21 * xi0 + l22 * xi1, 1.0])
        tilted /= np.linalg.norm(tilted)
        om = np.array([np.sin(theta), 0.0, np.cos(theta)])
        np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), atol=1e-12)
        np.testing.assert_allclose(rotation[:, 2], tilted, rtol=1e-12, atol=1e-15)
        assert angle == pytest.approx(np.arccos(np.clip(om @ tilted, -1, 1)), abs=1e-7)
        assert om @ rotation[:, 1] == pytest.approx(0.0, abs=1e-12)


def test_atlas_cell_and_charge_lookups_match_numpy_interpolation():
    rng = np.random.default_rng(8)
    R, g, speed = 0.216, 0.9, 0.22
    radii_nodes = np.array([2.0, 3.0, 4.5])
    log_radii = np.log(radii_nodes)
    hit_charge, miss_charge = rng.uniform(size=(3, 9, 2, 10)), rng.uniform(size=(3, 33, 2, 10))
    radii = rng.uniform(2.0, 4.5, 40)
    cap = np.arcsin(R / radii)
    angles = np.where(np.arange(40) % 2 == 0, rng.uniform(0, 1, 40) * cap,
                      cap + rng.uniform(1e-6, 1, 40) * (np.pi - cap))
    moments = rng.normal(size=(40, 2, 10))
    mu, mus, s0w, s2w = np.array([0.1, 0.12]), np.array([0.02, 0.03]), np.array([0.4, 0.6]), np.array([0.2, 0.3])
    expected = []
    for r, theta, moment in zip(radii, angles, moments):
        hit = theta <= np.arcsin(R / r)
        if hit:
            x, nodes, table = 2 / np.pi * np.arcsin(r * np.sin(theta) / R), 9, hit_charge
        else:
            alpha = np.arcsin(R / r)
            x = np.arcsinh(r / R * (theta - alpha)) / np.arcsinh(r / R * (np.pi - alpha))
            nodes, table = 33, miss_charge
        coordinate = x * (nodes - 1)
        j = min(int(coordinate), nodes - 2)
        i = min(max(np.searchsorted(log_radii, np.log(r), side='right') - 1, 0), 1)
        radial_fraction = (np.log(r) - log_radii[i]) / (log_radii[i + 1] - log_radii[i])
        angular_fraction = coordinate - j
        cell = atlas_cell(r=r, theta=theta, R=R, log_radii=log_radii, hit_nodes=9, miss_nodes=33, g=g,
                          speed_max=speed)
        assert (cell.hit, cell.i, cell.j) == (hit, i, j)
        assert (cell.radial_fraction, cell.angular_fraction) == pytest.approx((radial_fraction, angular_fraction),
                                                                              abs=1e-12)
        assert cell.front == pytest.approx((r - R) / speed, rel=1e-14)
        width = (R + 0.5 * r * np.sin(theta) * (1 - g) / (1 + g) + 0.25 * r * (1 - np.cos(theta))) / speed
        assert cell.width == pytest.approx(width, rel=1e-12)
        value = ((1 - radial_fraction) * ((1 - angular_fraction) * table[i, j] + angular_fraction * table[i, j + 1])
                 + radial_fraction * ((1 - angular_fraction) * table[i + 1, j]
                                      + angular_fraction * table[i + 1, j + 1]))
        scale = (np.stack([s0w, s2w], axis=1) * (mus * np.exp(-mu * (r - R)))[:, None]).sum(0) / r
        expected.append(np.sum(moment * scale[:, None] * value))
    groups = GroupColumns(radii=radii, angles=angles, clocks=np.zeros(40), spreads=np.zeros(40), moments=moments)
    spectrum = SpectrumCharge(log_radii=log_radii, R=R, g=g, mu=mu, mus=mus, s0w=s0w, s2w=s2w, speed_max=speed,
                              hit_charge=hit_charge, miss_charge=miss_charge, hit_error=hit_charge,
                              miss_error=miss_charge)
    actual = charge_groups(groups, spectrum)
    np.testing.assert_allclose(actual, expected, rtol=1e-12)

    # one band: the same interpolation of the field-weighted moments
    band = charge_only(groups, BandCharge(
        R=R, g=g, log_radii=log_radii, mu=mu[0], mus=mus[0], speed=speed, s0=s0w[0], s2=s2w[0],
        hit_charge=hit_charge[:, :, 0], miss_charge=miss_charge[:, :, 0], hit_error=hit_charge[:, :, 0],
        miss_error=miss_charge[:, :, 0]))
    weighted = np.stack([s0w[0] * moments[:, 0] + s2w[0] * moments[:, 1], np.zeros((40, 10))], axis=1)
    single = charge_groups(groups._replace(moments=weighted), spectrum._replace(
        mu=mu[:1], mus=mus[:1], s0w=np.ones(1), s2w=np.zeros(1)))
    np.testing.assert_allclose(band, single, rtol=1e-12)


def test_local_cdf_average_is_the_mean_of_the_profile_over_the_window():
    # the profile is linear in u = asinh((t - front)/width) between the nodes
    rng = np.random.default_rng(9)
    maximum, nodes = 6.0, 25
    cdf = np.cumsum(rng.uniform(size=nodes))
    front, width = 10.0, 0.7
    grid = np.linspace(0.0, maximum, nodes)

    def profile(t):
        return 0.0 if t <= front else np.interp(min(np.arcsinh((t - front) / width), maximum), grid, cdf)

    kinks = front + width * np.sinh(grid)
    for lo, hi in [(5.0, 9.0), (9.0, 10.3), (10.2, 10.21), (12.0, 30.0), (40.0, 200.0), (150.0, 160.0)]:
        inside = kinks[(kinks > lo) & (kinks < hi)]
        expected = quad(profile, lo, hi, limit=400, points=inside if len(inside) else None,
                        epsabs=1e-13, epsrel=1e-12)[0] / (hi - lo)
        actual = local_cdf_average(lo=lo, hi=hi, front=front, width=width, maximum=maximum, cdf=cdf)
        assert actual == pytest.approx(expected, rel=1e-9, abs=1e-12)


def numpy_cell(r, theta, R, log_radii, hit_nodes, miss_nodes):
    """Branch, rows and fractions of the bilinear interpolation of the tables, in numpy."""
    alpha = np.arcsin(R / r)
    hit = theta <= alpha
    if hit:
        x, nodes = 2 / np.pi * np.arcsin(r * np.sin(theta) / R), hit_nodes
    else:
        x, nodes = np.arcsinh(r / R * (theta - alpha)) / np.arcsinh(r / R * (np.pi - alpha)), miss_nodes
    coordinate = x * (nodes - 1)
    j = min(int(coordinate), nodes - 2)
    i = min(max(np.searchsorted(log_radii, np.log(r), side='right') - 1, 0), len(log_radii) - 2)
    radial_fraction = (np.log(r) - log_radii[i]) / (log_radii[i + 1] - log_radii[i])
    return hit, i, j, radial_fraction, coordinate - j


def numpy_bilinear(table, i, j, radial_fraction, angular_fraction):
    """The four corners of ``table[i:i+2, j:j+2]`` weighted bilinearly."""
    return ((1 - radial_fraction) * ((1 - angular_fraction) * table[i, j] + angular_fraction * table[i, j + 1])
            + radial_fraction * ((1 - angular_fraction) * table[i + 1, j] + angular_fraction * table[i + 1, j + 1]))


def band_groups(rng, count):
    """Random groups inside and outside the cone of a glass of 0.216 m at 2-4.5 m, and band tables."""
    R, log_radii = 0.216, np.log(np.array([2.0, 3.0, 4.5]))
    radii = rng.uniform(2.0, 4.5, count)
    cap = np.arcsin(R / radii)
    angles = np.where(np.arange(count) % 2 == 0, rng.uniform(0, 1, count) * cap,
                      cap + rng.uniform(1e-6, 1, count) * (np.pi - cap))
    return R, log_radii, radii, angles, rng.normal(size=(count, 2, 10))


def test_band_charge_and_bound_match_numpy():
    # charge sum_m w_m q_m and bound sum_m |w_m| e_m, w_m = (s0 M_0m + s2 M_2m) mu_s exp(-mu_t (r - R))/r
    rng = np.random.default_rng(11)
    R, log_radii, radii, angles, moments = band_groups(rng, 40)
    hit_charge, miss_charge = rng.uniform(size=(3, 9, 10)), rng.uniform(size=(3, 33, 10))
    hit_error, miss_error = rng.uniform(size=(3, 9, 10)), rng.uniform(size=(3, 33, 10))
    mu, mus, s0, s2 = 0.1, 0.02, 0.4, 0.2
    nothing = np.zeros(40)
    result = charge_bounds(
        GroupColumns(radii=radii, angles=angles, clocks=nothing, spreads=nothing, moments=moments),
        BandCharge(R=R, g=0.9, log_radii=log_radii, mu=mu, mus=mus, speed=0.22, s0=s0, s2=s2, hit_charge=hit_charge,
                   miss_charge=miss_charge, hit_error=hit_error, miss_error=miss_error))
    for group, (r, theta) in enumerate(zip(radii, angles)):
        hit, i, j, radial_fraction, angular_fraction = numpy_cell(r, theta, R, log_radii, 9, 33)
        weights = (s0 * moments[group, 0] + s2 * moments[group, 1]) * mus * np.exp(-mu * (r - R)) / r
        value = numpy_bilinear(hit_charge if hit else miss_charge, i, j, radial_fraction, angular_fraction)
        error = numpy_bilinear(hit_error if hit else miss_error, i, j, radial_fraction, angular_fraction)
        assert result.charges[group] == pytest.approx(weights @ value, rel=1e-12, abs=1e-15)
        assert result.bounds[group] == pytest.approx(np.abs(weights) @ error, rel=1e-12)


def test_band_bins_match_numpy_interpolation_of_the_profile():
    # coarse grid, no quadratic panels: F(t) linear in u = asinh((t - t_e - t_f)/w) between the
    # nodes u_k = u_max k/(K - 1), 0 before the front and the charge after u_max; a clock window
    # averages F over [t - dt/2, t + dt/2]
    rng = np.random.default_rng(12)
    count, nodes, maximum, g, speed, mu, mus, s0, s2 = 12, 9, 5.0, 0.9, 0.22, 0.1, 0.02, 0.4, 0.2
    R, log_radii, radii, angles, moments = band_groups(rng, count)
    moments = np.abs(moments)
    hit_cdf = np.cumsum(rng.uniform(size=(3, 9, nodes, 10)), axis=2)
    miss_cdf = np.cumsum(rng.uniform(size=(3, 33, nodes, 10)), axis=2)
    clocks = rng.uniform(-2.0, 5.0, count)
    spreads = np.where(np.arange(count) % 3 == 0, 0.0, rng.uniform(0.5, 8.0, count))
    charges = rng.uniform(1.0, 2.0, count)
    edges = np.arange(5.0, 60.0, 1.5)
    u = np.linspace(0.0, maximum, nodes)
    sinh_step = np.diff(np.sinh(u))
    linear_step = (np.diff(u) * np.sinh(u[1:]) - np.cosh(u[1:]) + np.cosh(u[:-1])) / np.diff(u)
    unused = np.zeros(nodes - 1)
    groups = GroupColumns(radii=radii, angles=angles, clocks=clocks, spreads=spreads, moments=moments)
    charge = BandCharge(R=R, g=g, log_radii=log_radii, mu=mu, mus=mus, speed=speed, s0=s0, s2=s2,
                        hit_charge=hit_cdf[:, :, -1], miss_charge=miss_cdf[:, :, -1], hit_error=hit_cdf[:, :, 0],
                        miss_error=miss_cdf[:, :, 0])
    time = BandTime(
        maximum=maximum, hit_cdf=hit_cdf, miss_cdf=miss_cdf, geometry_indices=np.arange(3),
        raw_hit=np.zeros((3, 9, nodes, 10)), raw_miss=np.zeros((3, 33, nodes, 10)), raw_radii=np.exp(log_radii) / R,
        raw_excess=10.0, coarse_sinh=sinh_step, coarse_linear=linear_step, fine_sinh=sinh_step,
        fine_linear=linear_step, coarse_u=u, coarse_a=unused, coarse_b=unused, fine_u=u, fine_a=unused,
        fine_b=unused, coarse_tv=unused, fine_tv=unused)
    reading = GroupReading(charges=charges, fine=np.zeros(count, np.bool_), quadratic=np.zeros(count, np.bool_))
    result = sum_band_groups(groups, edges, charge, time, reading)
    expected = np.zeros(len(edges) - 1)
    for group, (r, theta) in enumerate(zip(radii, angles)):
        hit, i, j, radial_fraction, angular_fraction = numpy_cell(r, theta, R, log_radii, 9, 33)
        weights = (s0 * moments[group, 0] + s2 * moments[group, 1]) * mus * np.exp(-mu * (r - R)) / r
        profile = numpy_bilinear(hit_cdf if hit else miss_cdf, i, j, radial_fraction, angular_fraction) @ weights
        profile[0], profile[-1] = 0.0, charges[group]
        front = (r - R) / speed
        width = (R + 0.5 * r * np.sin(theta) * (1 - g) / (1 + g) + 0.25 * r * (1 - np.cos(theta))) / speed

        def arrived(t, group=group, profile=profile, front=front, width=width):
            delay = t - clocks[group] - front
            return 0.0 if delay <= 0 else np.interp(min(np.arcsinh(delay / width), maximum), u, profile)

        spread = spreads[group]
        if spread == 0:
            at_edges = np.array([arrived(t) for t in edges])
        else:
            kinks = clocks[group] + front + width * np.sinh(u)
            at_edges = []
            for t in edges:
                lo, hi = t - spread / 2, t + spread / 2
                inside = kinks[(kinks > lo) & (kinks < hi)]
                at_edges.append(quad(arrived, lo, hi, points=inside if len(inside) else None, limit=200,
                                     epsabs=1e-14, epsrel=1e-12)[0] / spread)
        expected += np.diff(at_edges)
    np.testing.assert_allclose(result.bins, expected, rtol=1e-9, atol=1e-13)
    assert result.guards == 0


def test_regroup_pools_the_clock_variance_of_nodes_and_windows():
    # nodes of one cell: masses add, r and t_e are mass means, and the variance of
    # tau = t_e + r/v pools the spread of the node means and the windows w^2/12
    rng = np.random.default_rng(13)
    count, R, speed = 30, 0.216, 0.22
    radii = rng.uniform(3.0, 3.2, count)
    angles = rng.uniform(0.5, 0.9, count)
    clocks = np.where(np.arange(count) < 20, rng.uniform(0.0, 4.0, count), rng.uniform(500.0, 504.0, count))
    spreads = rng.uniform(0.0, 3.0, count)
    moments = rng.normal(size=(count, 2, 10))
    masses = rng.uniform(0.5, 1.5, count)
    grid = CellGrid(R=R, speed_ref=speed, radial_log_step=1.0, clock_step=100.0, theta_min=0.01,
                    log_theta_ratio=np.log1p(100.0))
    cells = FilledTable(_empty_table(expected=1, field_columns=10), 0)
    for p in range(count):  # every node comes from a group of its own
        node = GroupNodes(radii=radii[p:p + 1], angles=angles[p:p + 1], clocks=clocks[p:p + 1],
                          spreads=spreads[p:p + 1], moments=moments[p:p + 1], masses=masses[p:p + 1])
        cells = _add_nodes(cells, node, 1, grid)
    nodes = _cell_means(cells, R, shape_samples=0)
    assert len(nodes.radii) == 2
    for group, members in enumerate([slice(0, 20), slice(20, count)]):
        mass = masses[members]
        tau = clocks[members] + radii[members] / speed
        variance = (np.average((tau - np.average(tau, weights=mass)) ** 2, weights=mass)
                    + np.average(spreads[members] ** 2 / 12, weights=mass))
        assert nodes.radii[group] == pytest.approx(np.average(radii[members], weights=mass), rel=1e-13)
        assert nodes.angles[group] == pytest.approx(np.average(angles[members], weights=mass), rel=1e-12)
        assert nodes.clocks[group] == pytest.approx(np.average(clocks[members], weights=mass), rel=1e-13)
        assert nodes.spreads[group] == pytest.approx(np.sqrt(12 * variance), rel=1e-10)
        np.testing.assert_allclose(nodes.moments[group], moments[members].sum(axis=0), rtol=1e-12, atol=1e-13)


def test_panel_cdf_is_the_window_mean_of_the_quadratic_panel():
    # P(y) = A y + B y^2, y = (t - t0)/h clipped to [0, 1], averaged over a uniform window
    start, h, A, B = 2.0, 3.0, 0.7, 0.3

    def arrived(t):
        y = min(1.0, max(0.0, (t - start) / h))
        return A * y + B * y * y

    for spread in [0.0, 0.5, 2.0, 7.0]:
        for t in [0.0, 1.9, 2.1, 3.0, 4.6, 5.2, 9.0]:
            expected = arrived(t) if spread == 0 else quad(arrived, t - spread / 2, t + spread / 2,
                                                           points=[start, start + h], limit=200)[0] / spread
            actual = panel_cdf(t=t, start=start, h=h, spread=spread, A=A, B=B)
            assert actual == pytest.approx(expected, rel=1e-12, abs=1e-14)


def test_band_paths_and_fold_match_numpy():
    r, R, g, maximum, excess = 3.0, 0.216, 0.9, 6.0, 10.0
    for hit, count in [(True, 9), (False, 33)]:
        for j in [0, 4, count - 1]:
            x = j / (count - 1)
            alpha = np.arcsin(R / r)
            theta = (np.arcsin(R / r * np.sin(np.pi * x / 2)) if hit else
                     alpha + R / r * np.sinh(x * np.arcsinh(r / R * (np.pi - alpha))))
            width = R + 0.5 * r * np.sin(theta) * (1 - g) / (1 + g) + 0.25 * r * (1 - np.cos(theta))
            extent = np.sqrt(r * r - R * R) if hit else r + R * excess
            expected = np.minimum(extent, r - R + width * np.sinh(np.linspace(0, maximum, 16)))
            np.testing.assert_allclose(node_paths(r=r, R=R, hit=hit, j=j, count=count, g=g, maximum=maximum,
                                                  nodes=16, excess=excess), expected, rtol=1e-12)

    # the fold is exact for a profile D uniform in S inside every panel
    paths = np.array([2.8, 2.9, 3.3, 4.0, 6.0])
    raw = np.cumsum(np.random.default_rng(10).uniform(size=(5, 10)), axis=0)
    mu = np.array([0.0, 0.1, 2.0])
    folded = fold_row(raw=raw, paths=paths, mu=mu, front=2.784)
    for band, attenuation in enumerate(mu):
        density = np.diff(raw, axis=0) / np.diff(paths)[:, None]
        expected = np.zeros((5, 10))
        for k in range(1, 5):
            weight = quad(lambda s: np.exp(-attenuation * (s - 2.784)), paths[k - 1], paths[k])[0]
            expected[k] = expected[k - 1] + weight * density[k - 1]
        np.testing.assert_allclose(folded[band], expected, rtol=1e-10, atol=1e-14)


def test_segment_nodes_lie_on_the_cone_and_carry_the_segment_light():
    ax, aw = np.polynomial.legendre.leggauss(4)
    gx, gw = np.polynomial.legendre.leggauss(6)
    cone = 1 / 1.35
    for receiver in [np.array([3.2, 0.0, 0.0]), np.array([1.0, 0.5, 2.0]), np.array([0.0, 0.0, 5.0])]:
        start, axis = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
        segment = Segment(start=start, axis=axis, length=2.0, density=1.3, cone=cone, t0=0.4, dtda=3.4)
        quadrature = SegmentQuadrature(front_width=2.5, grade_ratio=0.3, grade_min=1e-4, max_relative=0.5,
                                       phi_panel=1.0, phi_uniform=16, max_breaks=20000, ax=ax, aw=aw, gx=gx, gw=gw)
        pencils = segment_pencils(receiver=receiver, origin=0.1, R=0.216, speed=0.22, segment=segment,
                                  quadrature=quadrature)
        assert pencils.weights.sum() == pytest.approx(1.3 * 2.0, rel=1e-12)
        np.testing.assert_allclose(pencils.directions @ axis, cone, rtol=1e-12)
        # the emission point of a node is fixed by its distance and clock
        along = (pencils.clocks - 0.4 + 0.1) / 3.4
        points = start + along[:, None] * axis
        to_om = receiver - points
        np.testing.assert_allclose(np.linalg.norm(to_om, axis=1), pencils.radii, rtol=1e-12)
        cosine = np.einsum('ni,ni->n', pencils.directions, to_om) / pencils.radii
        np.testing.assert_allclose(np.cos(pencils.angles), cosine, atol=1e-12)
        np.testing.assert_allclose(np.einsum('ni,ni->n', pencils.basis_x, pencils.directions), 0.0, atol=1e-12)

    # panel edges: from 0 to L, increasing, no panel longer than max_relative times the distance
    frame = axis_frame(np.array([1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
    edges = segment_panel_edges(frame, segment, FrontClock(dtda=3.4, inv_v_lo=1 / 0.21, inv_v_hi=1 / 0.22),
                                quadrature._replace(front_width=0.5, grade_ratio=0.5, grade_min=0.01,
                                                    max_relative=0.2, max_breaks=512))
    assert edges[0] == 0.0 and edges[-1] == 2.0 and np.all(np.diff(edges) > 0)
    distance = np.hypot(1.0, 1.0 - edges)
    assert np.all(np.diff(edges) <= 0.2 * np.minimum(distance[:-1], distance[1:]) + 1e-12)


def test_fold_row_attenuates_each_panel_by_its_mean_survival_and_keeps_the_limit_without_attenuation():
    """F_k = sum e^(-mu_t (S_k' - 1 - S_f)) (1 - e^-z)/z dD over the panels, and 1 for mu_t = 0 (step 2)."""
    paths = np.array([1.0, 1.5, 2.5, 4.0])
    raw = np.outer(np.array([0.0, 0.2, 0.7, 1.0]), np.arange(1.0, 11.0))
    mu_t = np.array([0.0, 0.3])
    folded = fold_row(raw=raw, paths=paths, mu=mu_t, front=1.0)
    np.testing.assert_allclose(folded[0], raw, rtol=1e-14)
    expected = np.zeros_like(raw)
    for k in range(1, len(paths)):
        z = 0.3 * (paths[k] - paths[k - 1])
        factor = np.exp(-0.3 * (paths[k - 1] - 1.0)) * (1 - np.exp(-z)) / z
        expected[k] = expected[k - 1] + factor * (raw[k] - raw[k - 1])
    np.testing.assert_allclose(folded[1], expected, rtol=1e-13)


def test_node_paths_start_at_the_front_and_stop_at_the_tangent_length_or_the_excess():
    """S_0 = r - R; S_max = sqrt(r^2 - R^2) for a hit row and r + R eps_max for a miss row (step 1)."""
    r, R = 3.0, 0.216
    hit = node_paths(r=r, R=R, hit=True, j=2, count=9, g=0.9, maximum=6.0, nodes=40, excess=10.0)
    miss = node_paths(r=r, R=R, hit=False, j=2, count=33, g=0.9, maximum=6.0, nodes=40, excess=10.0)
    assert hit[0] == r - R == miss[0]
    assert hit[-1] == np.sqrt((r - R) * (r + R))
    assert miss[-1] <= r + R * 10.0
    assert np.all(np.diff(hit) >= 0.0) and np.all(np.diff(miss) >= 0.0)


def test_profile_primitive_is_the_integral_of_the_piecewise_linear_profile_times_cosh_u():
    """P_k = int_0^u_k F cosh u du for F linear in u on each panel (step 4)."""
    from lighthit._receiver_band_first import profile_primitive
    nodes = 6
    u = np.linspace(0.0, 4.0, nodes)
    du = u[1] - u[0]
    profile = np.array([0.0, 0.3, 0.9, 1.2, 1.2, 2.0])
    sinh_step = np.diff(np.sinh(u))
    linear_step = (du * np.sinh(u[1:]) - np.cosh(u[1:]) + np.cosh(u[:-1])) / du
    primitive = np.empty(nodes)
    profile_primitive(primitive=primitive, profile=profile, nodes=nodes, sinh_step=sinh_step,
                      linear_step=linear_step)
    for k in range(1, nodes):
        value = quad(lambda x: np.interp(x, u, profile) * np.cosh(x), 0.0, u[k], points=list(u[1:k]))[0]
        assert primitive[k] == pytest.approx(value, rel=1e-10)


def test_time_cdf_rows_are_the_rows_of_the_cells_that_the_window_test_keeps():
    """The rows a group reads are the rows i, i + 1 of its branch; a group beyond the bins reads none."""
    from lighthit._receiver_first_lookup import time_cdf_rows
    log_radii = np.log(np.array([2.0, 3.0, 4.0]))
    kwargs = dict(angles=np.zeros(1), clocks=np.zeros(1), spreads=np.zeros(1), log_radii=log_radii, R=0.216,
                  g=0.9, speed=0.22, maximum=4.0)
    near = time_cdf_rows(radii=np.array([3.5]), edges=np.array([0.0, 400.0]), **kwargs)
    assert near.tolist() == [[False, True, True], [False, False, False]]
    late = time_cdf_rows(radii=np.array([3.5]), edges=np.array([0.0, 1.0]), **kwargs)
    assert not late.any()


def test_cdf_at_edge_of_a_window_over_a_profile_that_returns_to_its_end_value_is_the_window_mean():
    """Every node of the window is compared: a profile that returns to its end value is not constant.

    Comparing only the end nodes ``cdf[k_lo] == cdf[k_hi + 1]`` returned 0 here, where the mean is 0.88.
    """
    from lighthit._receiver_first_lookup import cdf_at_edge
    cdf = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    maximum = 5.0
    # I_k / w at the nodes, summed panel by panel from the formula of the module docstring
    u = np.linspace(0.0, maximum, len(cdf))
    step = u[1] - u[0]
    panels = (cdf[:-1] * (np.sinh(u[1:]) - np.sinh(u[:-1]))
              + np.diff(cdf) / step * (step * np.sinh(u[1:]) - np.cosh(u[1:]) + np.cosh(u[:-1])))
    integral = np.concatenate([[0.0], np.cumsum(panels)])
    lo, hi = 1.0, 1.0 + np.sinh(4.5)
    kwargs = dict(front=1.0, width=1.0, maximum=maximum, cdf=cdf)
    mean = local_cdf_average(lo=lo, hi=hi, **kwargs)
    value = cdf_at_edge(time=(lo + hi) / 2, clock=0.0, spread=hi - lo, integral=integral, **kwargs)
    assert mean == pytest.approx(0.881, abs=1e-3)
    assert value == pytest.approx(mean, rel=1e-9)


def _unit_tables_call(radius, theta):
    moments = np.zeros((1, 2, 10))
    moments[0, 0, 0] = 1.0
    groups = GroupColumns(radii=np.array([radius]), angles=np.array([theta]), clocks=np.zeros(1),
                          spreads=np.zeros(1), moments=moments)
    hit, miss = np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10))
    return groups, SpectrumCharge(log_radii=np.log(np.array([2.0, 4.0])), R=0.216, g=0.9, mu=np.array([0.1]),
                                  mus=np.array([0.02]), s0w=np.ones(1), s2w=np.zeros(1), speed_max=0.22,
                                  hit_charge=hit, miss_charge=miss, hit_error=hit, miss_error=miss)


@pytest.mark.parametrize("radius, theta", [(float("nan"), 0.5), (3.0, -0.1), (3.0, 3.2), (0.1, 0.5), (5.0, 0.5)])
def test_charge_groups_refuses_geometry_outside_the_tables(radius, theta):
    """A NaN radius, an angle outside [0, pi], a radius inside the glass or beyond the rows raise."""
    with pytest.raises(ValueError, match="outside the order-1 tables"):
        charge_groups(*_unit_tables_call(radius, theta))


def test_profile_at_clips_at_last_node():
    """At u_max the last panel is read with fraction 1: the value is the last node."""
    from lighthit._receiver_first_lookup import profile_at
    cdf = np.linspace(0.0, 1.0, 5)
    assert profile_at(u=2.0, step=0.5, cdf=cdf) == 1.0
    assert profile_at(u=0.0, step=0.5, cdf=cdf) == 0.0


def test_light_after_the_window_shares_one_clock_cell(water_tables):
    # pencils of one direction emitted from 0 to 2000 ns: those that arrive after the bins keep their
    # charge in one group; the groups inside the window, the bins and the charge stay as they were
    count = 400
    pencils = narrow_pencils(np.repeat([[np.sin(0.7), 0.0, np.cos(0.7)]], count, axis=0))
    pencils["time"] = np.linspace(0.0, 2000.0, count)
    receiver, look = np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, 1.0])
    acceptance = np.array([1.0, 0.0, 0.0, 0.0])
    edges = np.arange(0.0, 401.0, 5.0)
    every, windowed = (water_tables.pencil_groups(dict(pencils), receiver, look, acceptance, PromptConfig(),
                                                  window_end_ns=end).groups for end in (np.inf, edges[-1]))
    inside = np.count_nonzero(every.clocks + every.radii / 0.22 < edges[-1] + LATE_MARGIN_NS)
    assert len(every.radii) == count and len(windowed.radii) == inside + 1
    np.testing.assert_array_equal(windowed.clocks[:inside], every.clocks[:inside])
    before, after = (water_tables.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads,
                                             groups.moments, edges) for groups in (every, windowed))
    np.testing.assert_allclose(after.bins, before.bins, rtol=1e-12)
    assert after.charge == pytest.approx(before.charge, rel=1e-12)
