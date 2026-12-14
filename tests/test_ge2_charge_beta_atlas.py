"""Order >= 2 charge of slow pieces: exact at beta = 1, the direct cone between, refused outside."""
import hashlib
import json

import numpy as np
import pytest

from lighthit.muon.ge2_beta_response import cone_beta_quadratic
from lighthit.muon.ge2_charge_beta_atlas import Ge2ChargeBetaAtlas, example_beta_atlas, ge2_beta_payload
from lighthit.muon.track_ge2_primitive import (
    SegmentPrimitive, build_track_ge2_orientation_row, cone_point_evaluator, orientation_basis_looks,
    track_ge2_axial_edges)
from test_track_ge2_disk_atlas import OPTICS, RADII, WINDOW, cone_atlas

BETA_MIN = 0.99


def cone_beta_model(directory):
    """Modes of the closed-form cone on the rows of cone_atlas, as tools/tables/build_ge2_beta_charge.py builds them."""
    base, bundle = cone_atlas(directory / 'atlas')
    charge_bundle = dict(bundle, omega=bundle['omega'][:1], coefficients=bundle['coefficients'][..., :1])
    modes = cone_beta_quadratic(OPTICS['wavelength_nm'], OPTICS['phase_index'], bundle['degree'], BETA_MIN)
    coefficients, prefix = [[], []], [[], []]
    for i, (rho, row) in enumerate(zip(base.impact_nodes_m, base.charge_rows)):
        for mode in (1, 2):
            evaluator = cone_point_evaluator(charge_bundle, impact_m=float(rho), look=orientation_basis_looks(),
                                             source_harmonics=modes[mode], **OPTICS)
            mode_row = build_track_ge2_orientation_row(evaluator, row.edges_m, np.array([0.]),
                                                       order=row.integrated_coefficients.shape[1] - 1)
            normalization = base.manifest['rows'][i]['normalization']
            coefficients[mode - 1].append(mode_row.integrated_coefficients.real / normalization)
            prefix[mode - 1].append(mode_row.prefix.real / normalization)
    metadata = dict(beta_min=BETA_MIN, synthetic_validation_passed=True, optics_fingerprint=None,
                    base_manifest_sha256=hashlib.sha256((base.directory / 'manifest.json').read_bytes()).hexdigest())
    np.savez(directory / 'beta.npz', **ge2_beta_payload(base, coefficients=coefficients, prefix=prefix,
                                                         metadata=metadata))
    return Ge2ChargeBetaAtlas(directory / 'beta.npz', base), bundle


def test_beta_one_is_the_base_atlas_exactly(tmp_path):
    model, _ = cone_beta_model(tmp_path)
    rho = np.array([4.5, 6., 11.])
    looks = np.tile([.6, 0., .8], (3, 1))
    a, b = np.array([10., 3., 0.]), np.array([-10., -4., -6.])
    np.testing.assert_array_equal(model.segment_charge_many(rho, looks, a, b, np.ones(3)),
                                  model.base.segment_charge_many(rho, looks, a, b))
    assert model.base.full_row_loads == 0


@pytest.mark.parametrize('beta', [0.997, BETA_MIN])
def test_modes_follow_the_direct_cone_inside_the_range(tmp_path, beta):
    """At radius nodes the atlas is the direct primitive of the exact cone of beta, to the parabola in delta."""
    model, bundle = cone_beta_model(tmp_path)
    look = np.array([.3, -.4, np.sqrt(.75)])
    for rho in RADII[[0, 2]]:
        direct = SegmentPrimitive.build(cone_point_evaluator(bundle, impact_m=rho, look=look, beta=beta, **OPTICS),
                                        track_ge2_axial_edges(rho, WINDOW[1]), bundle['omega'])
        expected = direct.segment(20., -15.)[0].real
        charge = model.segment_charge_many(np.array([rho]), look[None], np.array([20.]), np.array([-15.]),
                                           np.array([beta]))[0]
        assert charge == pytest.approx(expected, rel=1e-6)


def test_outside_the_range_is_refused(tmp_path):
    model, _ = cone_beta_model(tmp_path)
    look = np.array([[0., 0., 1.]])
    assert model.supports_many(np.array([5., 5., 5., 14.]), np.array([.995, .98, 1.001, 1.]), 0., -1.).tolist() == \
        [True, False, False, False]
    with pytest.raises(ValueError, match='beta outside'):
        model.segment_charge_many(np.array([5.]), look, np.array([3.]), np.array([-2.]), np.array([.98]))
    with pytest.raises(ValueError, match='impact parameter'):
        model.segment_charge_many(np.array([3.]), look, np.array([3.]), np.array([-2.]), np.array([1.]))


def test_signed_modes_integrate_as_polynomial(tmp_path):
    """Example modes 2q and -3q: q (1 + 2 delta - 3 delta^2) with c_0' per piece."""
    model = example_beta_atlas(tmp_path)
    rho = np.array([4.2, 5.5, 7.8])
    looks = np.tile([0., 0., 1.], (3, 1))
    a = np.array([3., 2., 1.])
    beta = np.array([1., .999, .99])
    density = np.array([1., 2., 3.])
    delta = 1 / beta - 1
    expected = model.base.segment_charge_many(rho, looks, a, -a, coefficient0_per_m=density) * (1 + 2 * delta
                                                                                               - 3 * delta**2)
    np.testing.assert_allclose(model.segment_charge_many(rho, looks, a, -a, beta, coefficient0_per_m=density),
                               expected, rtol=1e-13)


def test_modified_base_manifest_rejected(tmp_path):
    model = example_beta_atlas(tmp_path)
    manifest = model.base.directory / 'manifest.json'
    manifest.write_text(manifest.read_text() + ' ')
    with pytest.raises(ValueError, match='another base'):
        Ge2ChargeBetaAtlas(tmp_path / 'beta.npz', model.base)
    metadata = json.loads(str(np.load(tmp_path / 'beta.npz')['metadata']))
    assert metadata['beta_min'] == .99
