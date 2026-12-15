"""The disk atlas of order >= 2: exact at its nodes, bounded memory, validated region, compiled = reference."""
import json

import numpy as np
import pytest

from lighthit.muon.track_ge2_atlas import (
    DiskTrackGe2Atlas, front_time, lagrange_weights, row_bracket, write_disk_atlas, write_example_atlas)
from lighthit.muon.track_ge2_primitive import (
    SegmentPrimitive, build_track_ge2_orientation_row, cone_point_evaluator, orientation_basis_looks,
    track_ge2_axial_edges, uniform_ge2_bundle)

OMEGA = np.array([0., .15, .4])
RADII = np.array([4., 6., 9., 13.])
WINDOW = (2., 40.)
OPTICS = dict(alpha=np.array([4 * np.pi, 1., .2, .05]), wavelength_nm=[400., 500.], wavelength_weight_nm=[60., 40.],
              phase_index=[1.35, 1.34], efficiency=[.3, .2], backend='fused-looks')


def free_bundle():
    """Free spreading with absorption: a response with a closed form (uniform_ge2_bundle)."""
    return uniform_ge2_bundle(absorption_per_m=np.array([.03, .05]), speed_m_per_ns=np.array([.22, .21]),
                              omega_per_ns=OMEGA, radial_window_m=WINDOW)


def cone_atlas(directory):
    """Rows of the closed-form cone response at RADII on the panels of track_ge2_axial_edges."""
    bundle = free_bundle()
    looks = orientation_basis_looks()
    rows = [build_track_ge2_orientation_row(cone_point_evaluator(bundle, impact_m=rho, look=looks, **OPTICS),
                                            track_ge2_axial_edges(rho, WINDOW[1]), OMEGA)
            for rho in RADII]
    front = float(np.sqrt(1 / .215**2 - (1 / .299792458)**2))
    write_disk_atlas(directory, rows, impact_nodes_m=RADII, omega_per_ns=OMEGA, front_ns_per_m=front,
                     metadata=dict(clock_ns_per_m=1 / .299792458, radius_window_m=list(WINDOW)))
    return DiskTrackGe2Atlas(directory), bundle


def test_atlas_at_its_nodes_equals_the_direct_primitive(tmp_path):
    """At rho = rho_r, L_r = delta: the atlas is the direct primitive of that radius, any look and piece."""
    atlas, bundle = cone_atlas(tmp_path)
    look = np.array([.3, -.4, np.sqrt(.75)])
    for rho in RADII[[0, 2]]:
        direct = SegmentPrimitive.build(cone_point_evaluator(bundle, impact_m=rho, look=look, **OPTICS),
                                        track_ge2_axial_edges(rho, WINDOW[1]), OMEGA)
        for start, end in [(7.3, -5.8), (30., 2.), (-1., -20.)]:
            expected = direct.segment(start, end, closest_time_ns=3., coefficient0_per_m=2.)
            np.testing.assert_allclose(atlas.segment(rho, look, start, end, closest_time_ns=3.,
                                                     coefficient0_per_m=2.), expected, rtol=1e-12, atol=1e-25)
            assert atlas.segment_charge(rho, look, start, end, coefficient0_per_m=2.) == \
                pytest.approx(expected[0].real, rel=1e-12)


def test_atlas_between_nodes_follows_the_direct_primitive(tmp_path):
    """Between nodes the interpolated charge stays within 1 % of the direct one (the tolerance of the builder)."""
    atlas, bundle = cone_atlas(tmp_path)
    look = np.array([.6, 0., .8])
    for rho in [5., 7.5, 11.]:
        direct = SegmentPrimitive.build(cone_point_evaluator(bundle, impact_m=rho, look=look, **OPTICS),
                                        track_ge2_axial_edges(rho, WINDOW[1]), OMEGA)
        expected = direct.segment(20., -20.)[0].real
        assert atlas.segment_charge(rho, look, 20., -20.) == pytest.approx(expected, rel=1e-2)


def test_compiled_queries_equal_the_numpy_reference(tmp_path):
    """segment_many (ge2_bracket) and segment_charge_many (charge_pairs) against segment and segment_charge."""
    atlas, _ = cone_atlas(tmp_path)
    rng = np.random.default_rng(5)
    rho = rng.uniform(RADII[0], RADII[-1], 12)
    look = rng.normal(size=(12, 3))
    look /= np.linalg.norm(look, axis=1)[:, None]
    start = rng.uniform(-10., 30., 12)
    end = start - rng.uniform(.5, 20., 12)
    closest = rng.uniform(-5., 5., 12)
    spectra = atlas.segment_many(rho, look, start, end, closest_time_ns=closest)
    reference = np.array([atlas.segment(*args, closest_time_ns=t) for *args, t in zip(rho, look, start, end, closest)])
    np.testing.assert_allclose(spectra, reference, rtol=1e-11, atol=1e-12 * abs(reference).max())
    charges = atlas.segment_charge_many(rho, look, start, end)
    np.testing.assert_allclose(charges, [atlas.segment_charge(*args) for args in zip(rho, look, start, end)],
                               rtol=1e-12)
    np.testing.assert_allclose(charges, spectra[:, 0].real, rtol=1e-11)


def test_lagrange_weights_and_bracket():
    """L_r sum to 1 and reproduce a quadratic; the bracket stays inside the nodes."""
    nodes = np.array([1., 2., 4., 8., 9.])
    for rho in [1., 3., 8.5, 9.]:
        bracket = row_bracket(nodes, rho)
        assert len(bracket.rows) == 3 and bracket.rows[-1] < len(nodes)
        assert bracket.weights.sum() == pytest.approx(1., abs=1e-14)
        assert bracket.weights @ (bracket.nodes_m**2 - 3 * bracket.nodes_m) == pytest.approx(rho**2 - 3 * rho)
    np.testing.assert_allclose(lagrange_weights(np.array([2., 4., 8.]), 4.), [0., 1., 0.], atol=0)


def test_front_time_minimum_and_large_u():
    """T(u; R) is continuous at u = R kappa / phi and equals R phi beyond."""
    kappa, phi, radius = 3.3356, 3.107, 20.
    stationary = radius * kappa / phi
    values = front_time(np.array([stationary - 1e-9, stationary, 100.]), radius_m=radius, low_m=-200., high_m=200.,
                        clock_ns_per_m=kappa, front_ns_per_m=phi)
    np.testing.assert_allclose(values, radius * phi, rtol=1e-12)
    assert front_time(np.array(-5.), radius_m=radius, low_m=-200., high_m=200., clock_ns_per_m=kappa,
                      front_ns_per_m=phi) > radius * phi


def test_charge_query_does_not_load_frequency_rows(tmp_path):
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    look = np.array([.6, 0, .8])
    charge = atlas.segment_charge(5.5, look, 3., -2.)
    assert atlas.full_row_loads == 0
    full = atlas.segment(5.5, look, 3., -2.)
    assert charge == pytest.approx(full[0].real, rel=1e-14)
    assert atlas.full_row_loads == 3
    assert atlas.segment_charge(5.5, look, 3., -2., closest_time_ns=50.) == charge


def test_lru_and_no_extrapolation(tmp_path):
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    look = np.array([0., 0., 1.])
    atlas.segment(4.2, look, 3., -2.)
    atlas.segment(7.8, look, 3., -2.)
    assert atlas.full_row_loads == 5
    assert atlas.resident_bytes == sum(r.integrated_coefficients.nbytes + r.prefix.nbytes + r.edges_m.nbytes
                                       for r in atlas.charge_rows) + 3 * (20 * 9 * 20 * 16 + 21 * 20 * 16 + 21 * 8)
    with pytest.raises(ValueError, match='fallback'):
        atlas.segment_charge(3.9, look, 3., -2.)
    with pytest.raises(ValueError, match='at least'):
        DiskTrackGe2Atlas(tmp_path, max_loaded_rows=2)


def test_incomplete_manifest_and_corrupted_row_rejected(tmp_path):
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    manifest = json.loads((tmp_path / 'manifest.json').read_text())
    manifest['status'] = 'building'
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='incomplete'):
        DiskTrackGe2Atlas(tmp_path)
    with (tmp_path / 'full0.npz').open('ab') as stream:
        stream.write(b'corruption')
    with pytest.raises(ValueError, match='checksum'):
        atlas.segment(4.2, np.array([0., 0., 1.]), 3., -2.)


def test_weak_backward_region_falls_back_without_disabling_charge(tmp_path):
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    for item in atlas.manifest['validation']:
        item.update(front_passed=True, charge_passed=True, backward_passed=False)
    look = np.array([0., 0., 1.])
    assert atlas.query_supported(5.5, 2., -3.)
    assert not atlas.query_supported(5.5, -1., -3.)
    assert atlas.query_supported(5.5, -1., -3., charge_only=True)
    assert atlas.query_supported(5., -1., -3.)
    np.testing.assert_array_equal(atlas.query_supported_many(np.array([5.5, 5.5, 5.]), np.array([2., -1., -1.]),
                                                             np.array([-3., -3., -3.])), [True, False, True])
    with pytest.raises(ValueError, match='region failed validation'):
        atlas.segment(5.5, look, -1., -3.)
    assert np.isfinite(atlas.segment_charge(5.5, look, -1., -3.))


def test_charge_pairs_example_runs_and_equals_the_reference(tmp_path):
    """The compiled kernel's docstring example gives its answer, and the kernel equals segment_charge."""
    import doctest

    from lighthit.muon.track_ge2_atlas import charge_pairs
    parser = doctest.DocTestParser()
    namespace = dict(np=np, DiskTrackGe2Atlas=DiskTrackGe2Atlas, write_example_atlas=write_example_atlas,
                     charge_pairs=charge_pairs)
    test = parser.get_doctest(charge_pairs.py_func.__doc__, namespace, 'charge_pairs', None, 0)
    assert doctest.DocTestRunner().run(test).failed == 0

    atlas, _ = cone_atlas(tmp_path)
    rng = np.random.default_rng(3)
    rho = rng.uniform(RADII[0], RADII[-1], 6)
    looks = rng.normal(size=(6, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    end = rng.uniform(-8., 4., 6)
    start = end + rng.uniform(0.5, 6., 6)
    density = rng.uniform(0.5, 2., 6)
    many = atlas.segment_charge_many(rho, looks, start, end, coefficient0_per_m=density)
    scalar = [atlas.segment_charge(r, v, a, b, coefficient0_per_m=d)
              for r, v, a, b, d in zip(rho, looks, start, end, density)]
    np.testing.assert_allclose(many, scalar, rtol=1e-11, atol=1e-14)


def test_bracket_start_clamps_at_both_ends():
    """Below the first node the bracket starts at 0; above the last node at R - 3."""
    from lighthit.muon.track_ge2_atlas import bracket_start
    nodes = np.array([1., 2., 4., 8., 16.])
    assert bracket_start(nodes, np.array([0.1, 1.0, 3.0, 16.0, 20.0])).tolist() == [0, 0, 1, 2, 2]


def test_example_atlas_charge_is_length_times_response(tmp_path):
    """Example atlas, look z: h = 1 + 3 + 6 + 10 = 20, so the charge of [u_e, u_s] is 20 (u_s - u_e) at any rho."""
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    for rho in (4.0, 5.3, 7.9):
        charge = atlas.segment_charge(rho, np.array([0., 0., 1.]), 3.0, -2.0)
        assert charge == pytest.approx(100.0, rel=1e-12)


def test_atlas_rejects_bad_queries_and_settings(tmp_path):
    """Too few loaded rows, reversed endpoints, a look that is not unit, an unknown alignment."""
    directory = write_example_atlas(tmp_path)
    with pytest.raises(ValueError, match='max_loaded_rows must be at least'):
        DiskTrackGe2Atlas(directory, max_loaded_rows=2)
    atlas = DiskTrackGe2Atlas(directory)
    unit = np.array([0., 0., 1.])
    with pytest.raises(ValueError, match='reversed endpoints'):
        atlas.segment_charge(5.0, unit, -2.0, 3.0)
    with pytest.raises(ValueError, match='look must be unit'):
        atlas.segment_charge(5.0, 2 * unit, 3.0, -2.0)
    with pytest.raises(ValueError, match='unknown alignment'):
        atlas.segment_charge(5.0, unit, 3.0, -2.0, alignment='other')
    with pytest.raises(ValueError, match='only alignment'):
        atlas.segment_charge_many(np.array([5.0]), unit[None], np.array([3.0]), np.array([-2.0]), alignment='raw')


def test_io_statistics_count_the_full_row_reads(tmp_path):
    """A spectrum reads three full rows; the statistics and the log count them, a charge reads none."""
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    unit = np.array([0., 0., 1.])
    atlas.segment_charge(5.0, unit, 3.0, -2.0)
    assert atlas.io_statistics['read_bytes'] == 0
    atlas.segment(5.0, unit, 3.0, -2.0)
    assert atlas.full_row_loads == len(atlas.row_io_log) == 3
    assert atlas.io_statistics['read_bytes'] == sum(item['read_bytes'] for item in atlas.row_io_log) > 0


def test_many_queries_refuse_what_the_scalar_queries_refuse(tmp_path):
    """segment_many and segment_charge_many share one input check: look, range, endpoints, validation."""
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    unit = np.array([[0., 0., 1.]])
    rho, start, end = np.array([5.0]), np.array([3.0]), np.array([-2.0])
    for many, kwargs in ((atlas.segment_many, {}), (atlas.segment_charge_many, {})):
        with pytest.raises(ValueError, match='one unit look'):
            many(rho, 2 * unit, start, end, **kwargs)
        with pytest.raises(ValueError, match='impact outside'):
            many(np.array([3.5]), unit, start, end, **kwargs)
        with pytest.raises(ValueError, match='reversed endpoints'):
            many(rho, unit, end, start, **kwargs)
        with pytest.raises(ValueError, match='invalid endpoints'):
            many(rho, unit, np.array([np.nan]), end, **kwargs)
    with pytest.raises(ValueError, match='unknown alignment'):
        atlas.segment_many(rho, unit, start, end, alignment='other')


def test_lagrange_weights_reproduce_a_quadratic_exactly():
    """Three-point interpolation is exact for a quadratic: sum_r L_r f(rho_r) = f(rho)."""
    nodes = np.array([1.0, 2.5, 4.0])
    rho = 3.2
    weights = lagrange_weights(nodes, rho)
    for f in (lambda x: 1 + 0 * x, lambda x: x, lambda x: x * x):
        assert weights @ f(nodes) == pytest.approx(f(rho), rel=1e-14)


def test_store_keeps_the_cache_bounded_and_counts_reads(tmp_path):
    """The store reads a full row once while it is resident, and drops the least recently used."""
    from lighthit.muon.track_ge2_atlas import TrackGe2RowStore
    store = TrackGe2RowStore(write_example_atlas(tmp_path), max_loaded_rows=3)
    for index in (0, 1, 2, 0, 3):
        store.row(index, charge_only=False)
    assert store.full_row_loads == 4
    store.row(1, charge_only=False)
    assert store.full_row_loads == 5
    assert store.row(2, charge_only=True) is store.charge_rows[2]
    assert store.full_row_loads == 5
