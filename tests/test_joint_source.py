"""The joint source of a packet: exact cone moments, thresholds, conservation, clocks and poses."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import eval_legendre

from lighthit.axial_fast import harmonic_layout
from lighthit.axial_source import AxisFrame, real_spherical_harmonics
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon.joint_source import (ChordNodes, JointCells, accumulate_cone_moments, cell_centroids,
                                        chord_nodes, compile_joint_source, direction_harmonics, joint_cells,
                                        payload_bytes)
from lighthit.sources import SpectralLightElements

#: A fine grid of cells for the tests (cells of 0.5 m, 0.1 in cosine, 0.1 ns, 5 cm).
GRID = dict(z_step_m=.5, mu_step=.1, tau_step_ns=.1, transverse_step_m=.05)


def source():
    direction = np.array([[0., 0., 1.], [.6, 0., .8], [0., -.8, .6], [0., 0., 1.]])
    beta = np.array([1., .76, .72, .5])
    c0 = np.array([2., 3., 4., 5.])
    return SpectralLightElements(np.array([[0., 0., 0.], [.02, .01, .1], [-.02, -.01, .2], [0., 0., .3]]),
                                 direction, np.array([.03, .02, .01, .02]), c0, -c0/beta**2, beta,
                                 np.array([0., .3, .7, 1.]), np.array([.1, .4, .8, 1.1]),
                                 np.arange(4), np.arange(4), cone_model='spectral')


def frame():
    return AxisFrame(np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))


def light_per_nm(s, wavelength, phase):
    """(N, B) light of every step at every node above its threshold."""
    return np.where(s.beta[:, None]*phase > 1,
                    np.maximum(0., s.coefficient0[:, None]+s.coefficient2[:, None]/phase**2), 0.)/wavelength**2


def test_one_step_is_its_light_times_legendre_of_the_cone_times_the_harmonics_of_its_direction():
    # A_lm = Y P_l(1/(beta n)) Y_lm(u) at n above the threshold, 0 below
    one = source().subset(np.array([False, True, False, False]))
    wavelength, phase = np.array([400., 500.]), np.array([1.4, 1.3])
    assert one.beta[0]*phase[0] > 1 > one.beta[0]*phase[1]
    joint = compile_joint_source(one, wavelength, phase, frame=frame(), degree=6, azimuthal_degree=6,
                                 **dict(GRID, z_step_m=10., tau_step_ns=10., transverse_step_m=np.inf))
    assert joint.angular.shape == (2, 1, 49)
    light = light_per_nm(one, wavelength, phase)[0]
    ell = harmonic_layout(6, 6).channel_degree
    expected = light[0]*eval_legendre(ell, 1/(one.beta[0]*phase[0]))*real_spherical_harmonics(6, one.direction, 6)[0]
    np.testing.assert_allclose(joint.angular[0, 0], expected, rtol=1e-13, atol=1e-18)
    np.testing.assert_allclose(joint.photons_per_nm[0, 0], light[0], rtol=1e-15)
    np.testing.assert_array_equal(joint.angular[1], 0.)
    np.testing.assert_array_equal(joint.photons_per_nm[1], 0.)


def test_the_sum_over_cells_conserves_the_light_of_every_band():
    s = source()
    wavelength, phase = np.array([400., 450., 500.]), np.array([1.3, 1.35, 1.4])
    for grid in [GRID, dict(GRID, transverse_step_m=np.inf), dict(z_step_m=.01, mu_step=.01, tau_step_ns=.01,
                                                                  transverse_step_m=.001)]:
        joint = compile_joint_source(s, wavelength, phase, frame=frame(), degree=3, azimuthal_degree=1, **grid)
        np.testing.assert_allclose(joint.photons_per_nm.sum(axis=1), light_per_nm(s, wavelength, phase).sum(0),
                                   rtol=1e-15)
        np.testing.assert_allclose(joint.coefficient0_weight.sum(), s.coefficient0[s.beta*1.4 > 1].sum(),
                                   rtol=1e-15)


def test_mass_and_exact_variable_beta_cone_moments():
    s = source(); wl = np.array([400., 500.]); phase = np.array([1.3, 1.4])
    result = compile_joint_source(s, wl, phase, frame=frame(), degree=5, azimuthal_degree=3, chunk=2, **GRID)
    physical = light_per_nm(s, wl, phase)
    np.testing.assert_allclose(result.photons_per_nm.sum(axis=1), physical.sum(axis=0), rtol=2e-15)
    ell = harmonic_layout(5, 3).channel_degree
    y = real_spherical_harmonics(5, s.direction, 3)
    expected = np.stack([np.sum(physical[:, band, None]*y
                         * eval_legendre(ell[None, :], 1/(s.beta[:, None]*phase[band])), axis=0)
                         for band in range(2)])
    np.testing.assert_allclose(result.angular.sum(axis=1), expected, rtol=2e-13, atol=1e-19)
    np.testing.assert_allclose(result.angular[:, :, 0]*np.sqrt(4*np.pi), result.photons_per_nm, rtol=2e-15)
    assert result.summary['emitting_rows'] == 3
    assert not result.summary['azimuth_symmetry_assumed']
    # The slower third element emits at 1.4 but not at 1.3; no mean-beta model.
    assert physical[2, 0] == 0 and physical[2, 1] > 0


def test_two_chord_nodes_give_the_centroid_and_spread_of_a_uniform_step():
    # mean l/2 and variance l^2/12 along a step of length l
    s = source().subset(np.array([True, False, False, False]))
    s = replace(s, length_m=np.array([.6]))
    nodes = chord_nodes(s, np.array([0]), frame=frame(), reference_ns=0., chord_order=2)
    assert np.isclose(np.sum(nodes.weight), 1.)
    joint = compile_joint_source(s, [450.], [1.35], frame=frame(), degree=1, azimuthal_degree=0,
                                 **dict(GRID, z_step_m=10., tau_step_ns=10.))
    np.testing.assert_allclose(joint.points_m[0], [0., 0., .3], atol=1e-15)
    np.testing.assert_allclose(joint.local_covariance_m2[0, 2, 2], .6**2/12, rtol=1e-14)
    np.testing.assert_allclose(joint.times_ns[0], .05, rtol=1e-14)


def test_global_clock_shift_and_pose_invariance():
    s = source(); options = dict(degree=4, azimuthal_degree=4, chunk=3, **GRID)
    a = compile_joint_source(s, [400., 500.], [1.3, 1.4], frame=frame(), **options)
    shift = 1e6
    b = compile_joint_source(replace(s, start_ns=s.start_ns+shift, end_ns=s.end_ns+shift),
                             [400., 500.], [1.3, 1.4], frame=frame(), **options)
    np.testing.assert_array_equal(a.keys, b.keys)
    np.testing.assert_allclose(a.angular, b.angular, rtol=1e-14, atol=1e-18)
    np.testing.assert_allclose(b.times_ns-shift, a.times_ns, atol=2e-10)
    rng = np.random.default_rng(1); rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    translation = np.array([500., -100., 17.]); f = frame()
    moved_frame = AxisFrame(translation, rotation @ f.axis, rotation @ f.first, rotation @ f.second)
    moved = replace(s, start_m=s.start_m @ rotation.T+translation, direction=s.direction @ rotation.T)
    c = compile_joint_source(moved, [400., 500.], [1.3, 1.4], frame=moved_frame, **options)
    np.testing.assert_array_equal(a.keys, c.keys)
    np.testing.assert_allclose(a.angular, c.angular, rtol=2e-12, atol=1e-18)
    np.testing.assert_allclose(c.points_m, a.points_m @ rotation.T+translation, atol=1e-12)
    np.testing.assert_allclose(c.times_ns, a.times_ns, atol=1e-12)


def test_front_zero_residual_and_joint_correlation():
    s = source(); beta = np.ones(4); length = np.full(4, .01)
    position = np.array([[0., 0., z] for z in [0., 1., 2., 3.]])
    start = position[:, 2]/C_VACUUM_M_PER_NS
    s = replace(s, start_m=position, direction=np.tile([0., 0., 1.], (4, 1)), length_m=length,
                beta=beta, coefficient2=-s.coefficient0, start_ns=start,
                end_ns=start+length/C_VACUUM_M_PER_NS)
    result = compile_joint_source(s, [450.], [1.35], frame=frame(), degree=32, azimuthal_degree=4,
                                  **dict(GRID, tau_step_ns=.05))
    assert np.all(result.keys[:, 2] == 0)
    assert np.max(result.residual_variance_ns2) < 1e-28
    np.testing.assert_allclose(result.times_ns, result.points_m[:, 2]/C_VACUUM_M_PER_NS, atol=2e-15)
    # Equal z with opposite mu and time stay two cells of the joint grid.
    paired = replace(s, start_m=np.zeros((4, 3)), direction=np.array([[0., 0., 1.], [0., 0., -1.]]*2),
                     start_ns=np.array([0., 2., 0., 2.]), end_ns=np.array([.03, 2.03, .03, 2.03]))
    joint = compile_joint_source(paired, [450.], [1.35], frame=frame(), chord_order=1, degree=32,
                                 azimuthal_degree=4, **GRID)
    assert len(joint.keys) == 2
    assert joint.keys[0, 1]*joint.keys[1, 1] < 0
    assert joint.keys[0, 2] != joint.keys[1, 2]


def test_no_tail_clipping_and_empty_dark_source():
    s = source(); s = replace(s, start_ns=np.array([0., .3, 6e5, 1.]), end_ns=np.array([.1, .4, 6e5+.1, 1.1]))
    result = compile_joint_source(s, [450.], [1.4], frame=frame(), degree=2, azimuthal_degree=4, **GRID)
    assert result.times_ns.max() > 5e5
    dark = compile_joint_source(s, [450.], [.99], frame=frame(), degree=2, azimuthal_degree=4, **GRID)
    assert dark.angular.shape == (1, 0, 9)
    assert dark.points_m.shape == (0, 3)


@pytest.mark.parametrize('bad', [dict(mu_step=0), dict(tau_step_ns=np.inf), dict(degree=True), dict(chunk=0)])
def test_invalid_grids_fail(bad):
    with pytest.raises(ValueError):
        compile_joint_source(source(), [450.], [1.35], frame=frame(), **{**GRID, 'degree': 4,
                                                                          'azimuthal_degree': 2, **bad})


def test_payload_budget_prevents_dense_source_allocation():
    with pytest.raises(ValueError, match='payload'):
        compile_joint_source(source(), [450.], [1.35], frame=frame(), degree=4, azimuthal_degree=2,
                             max_payload_bytes=1, **GRID)


def test_the_payload_is_the_size_of_the_fields_of_the_cells():
    joint = compile_joint_source(source(), [450., 500.], [1.35, 1.34], frame=frame(), degree=4, azimuthal_degree=2,
                                 **GRID)
    fields = [joint.angular, joint.photons_per_nm, joint.keys, joint.points_m, joint.times_ns,
              joint.local_covariance_m2, joint.residual_variance_ns2, joint.coefficient0_weight]
    assert joint.summary.payload_bytes == sum(field.nbytes for field in fields)
    assert joint.summary['payload_bytes'] == payload_bytes(count=len(joint.keys), bands=2, channels=len(joint.kept))


def test_a_quotient_above_two_to_the_52_is_refused():
    nodes = chord_nodes(source(), np.arange(1), frame=frame(), reference_ns=0., chord_order=2)
    with pytest.raises(ValueError, match='integer capacity'):
        joint_cells(nodes, np.array([1e-20, np.inf, 1., np.inf, np.inf]))


@pytest.mark.parametrize('degree,m', [(5, 0), (11, 4), (11, 11)])
def test_compiled_moments_equal_the_numpy_sum(degree, m):
    # the Numba kernels against real_spherical_harmonics, eval_legendre and np.add.at
    rng = np.random.default_rng(8)
    vectors = rng.normal(size=(257, 3)); vectors /= np.linalg.norm(vectors, axis=1)[:, None]
    layout = harmonic_layout(degree, m)
    cones = rng.uniform(.65, 1., (9, len(vectors)))
    weights = rng.uniform(0., 20., cones.shape); weights[rng.random(weights.shape) < .2] = 0.
    cell = rng.integers(0, 19, len(vectors), dtype=np.int64)
    harmonics = real_spherical_harmonics(degree, vectors, m)
    expected = np.zeros((9, 19, len(layout.kept))); expected_mass = np.zeros((9, 19))
    for band in range(9):
        legendre = eval_legendre(layout.channel_degree[None, :], cones[band][:, None])
        np.add.at(expected[band], cell, harmonics*legendre*weights[band, :, None])
        np.add.at(expected_mass[band], cell, weights[band])
    computed = direction_harmonics(vectors, layout.degree_start, layout.recurrence_a, layout.recurrence_b, m)
    np.testing.assert_allclose(computed, harmonics, rtol=1e-12, atol=1e-13)
    actual = np.zeros_like(expected); actual_mass = np.zeros_like(expected_mass)
    accumulate_cone_moments(computed, cones, weights, cell, layout.degree_start, actual, actual_mass)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=1e-11)
    np.testing.assert_array_equal(actual_mass, expected_mass)


def nodes_of(local_m, *, rows=None, weight=None, tau_ns=None, direction=None):
    """Chord nodes with given positions in the frame (all other fields simple)."""
    local_m = np.asarray(local_m, float)
    count = len(local_m)
    return ChordNodes(rows=np.zeros(count, int) if rows is None else np.asarray(rows),
                      weight=np.full(count, .5) if weight is None else np.asarray(weight, float),
                      local_m=local_m, clock_ns=np.zeros(count) if tau_ns is None else np.asarray(tau_ns, float),
                      tau_ns=np.zeros(count) if tau_ns is None else np.asarray(tau_ns, float),
                      direction=np.tile([0., 0., 1.], (count, 1)) if direction is None else np.asarray(direction))


def test_a_cell_is_the_nearest_integer_of_every_coordinate_over_its_step():
    # k = floor(x/Delta + 1/2): -0.5 -> 0, 0.49 -> 0, 0.5 -> 1, 1.49 -> 1, -0.51 -> -1 (Delta_z = 1 m)
    z = np.array([-.5, .49, .5, 1.49, -.51])
    nodes = nodes_of(np.column_stack((np.zeros(5), np.zeros(5), z)))
    cells = joint_cells(nodes, np.array([1., np.inf, 1., np.inf, np.inf]))
    assert cells.keys[:, 0].tolist() == [-1, 0, 1]
    assert cells.keys[cells.cell, 0].tolist() == [0, 0, 1, 1, -1]
    # every |u'_z| <= 1 is in the cosine cell 0 for Delta_mu = inf and for any Delta_mu > 2
    tilted = nodes_of(np.zeros((3, 3)), direction=np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.]]))
    for mu_step in (np.inf, np.nextafter(2., 3.)):
        assert joint_cells(tilted, np.array([1., mu_step, 1., np.inf, np.inf])).keys.tolist() == [[0] * 5]


def test_the_centroid_and_spreads_of_a_cell_are_its_light_weighted_moments():
    # two nodes of equal c_0 with w = 1/4 and 3/4 at xi = (0, 0, 0) and (0, 0, 4) m, tau = 0 and 8 ns:
    # mean 3 m and 6 ns, variance 0.25 * 9 + 0.75 * 1 = 3 m^2 and 12 ns^2
    s = source()
    nodes = nodes_of([[0., 0., 0.], [0., 0., 4.]], rows=[0, 0], weight=[.25, .75], tau_ns=[0., 8.])
    centroids = cell_centroids(s, nodes, JointCells(keys=np.zeros((1, 5), int), cell=np.zeros(2, int)))
    np.testing.assert_allclose(centroids.weight, [s.coefficient0[0]], rtol=1e-15)
    np.testing.assert_allclose(centroids.local_m, [[0., 0., 3.]], rtol=1e-15)
    np.testing.assert_allclose(centroids.clock_ns, [6.], rtol=1e-15)
    expected = np.zeros((3, 3))
    expected[2, 2] = 3.
    np.testing.assert_allclose(centroids.covariance_m2[0], expected, rtol=1e-15, atol=0.)
    np.testing.assert_allclose(centroids.tau_variance_ns2, [12.], rtol=1e-15)
