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
