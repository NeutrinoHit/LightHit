"""The two checks of the recipe: the wavelength rule on the glass and the time response between two speeds."""
from argparse import Namespace
from dataclasses import replace
from pathlib import Path
import importlib
import json

import numpy as np
import pytest

from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.examples.glass_tables import example_glass_kernel
from lighthit.muon.optics_contract import primary_spectral_quadrature
from lighthit.muon.response_cubature import ResponseCubature, fit_response_cubature
from lighthit.muon.track_first_atlas import AtlasQuery, example_atlas

SCRIPTS = Path(__file__).resolve().parents[1] / 'tools/tables'


@pytest.fixture
def cubature(monkeypatch):
    """The module ``validate_receiver_cubature``."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module('validate_receiver_cubature')


@pytest.fixture
def time_beta(monkeypatch):
    """The module ``validate_receiver_time_beta``."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module('validate_receiver_time_beta')


@pytest.fixture(scope='module')
def kernel():
    """One OM in the synthetic water, with an efficiency that has no breakpoints."""
    kernel = example_glass_kernel([[5., 0., 0.]])
    kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    return kernel


@pytest.fixture(scope='module')
def native(kernel):
    """The full wavelength rule of the model."""
    return primary_spectral_quadrature(kernel.medium, kernel.detector, order=2)


class FixedAtlas:
    """An atlas that gives the same charge and bins for every piece."""

    def __init__(self, charge_pe, bins_pe):
        self.answer = AtlasQuery(charge_pe=charge_pe, bins_pe=np.array(bins_pe))

    def query(self, *piece, radial_time_origin_ns):
        return self.answer


@pytest.mark.parametrize('waveform', [False, True])
def test_a_rule_agrees_with_itself_and_not_with_a_scaled_one(cubature, kernel, native, waveform):
    """The error of the full rule is 0; weights larger by 2 % give an error of 2 % in the charge and in the bins."""
    state = cubature.SegmentState(rho_m=5., beta=1., cut='root')
    same = cubature.check_state(kernel, state, native=native, reduced=native, waveform=waveform)
    assert same['relative_error'] == [0., 0., 0.] and min(same['reference']) > 0
    scaled = replace(native, weight_nm=1.02 * native.weight_nm)
    other = cubature.check_state(kernel, state, native=native, reduced=scaled, waveform=waveform)
    np.testing.assert_allclose(other['relative_error'], .02, rtol=1e-9)
    assert ('bins_relative_l1' in other) == waveform
    if waveform:
        np.testing.assert_allclose(other['bins_relative_l1'], .02, rtol=1e-9)


def test_the_largest_error_decides(cubature, tmp_path):
    """One look of one state beyond 1 % refuses the rule, in the charge or in the bins."""
    (tmp_path / 'file').write_bytes(b'')
    args = Namespace(waveform=True, rule=tmp_path / 'file', model=tmp_path / 'file')

    def passed(charge, bins):
        good = dict(relative_error=[0., .001], bins_relative_l1=[.002, 0.])
        return cubature.summary([good, dict(relative_error=[0., charge], bins_relative_l1=[bins, 0.])], args)['passed']

    assert passed(.01, .01)
    assert not passed(.0101, 0.) and not passed(0., .0101)


def test_published_rule_keeps_its_nodes_and_is_reused_for_the_same_question_only(cubature, kernel, native, tmp_path):
    """The nodes and weights are those of the fit; another state, rule or model is refused."""
    model = tmp_path / 'model.npz'
    model.write_bytes(b'model')
    responses = np.random.default_rng(1).uniform(1, 2, size=(4, len(native.weight_nm)))
    rule = fit_response_cubature(native, responses, 2, metadata=dict(optics_fingerprint='of the fit'))
    cubature.check_nodes(rule, native)
    source = tmp_path / 'basis-rank2.npz'
    source.write_bytes(b'rule')
    args = Namespace(waveform=True, rule=source, model=model, output=tmp_path / 'surface-rule.npz')
    grid = cubature.ResponseGrid(radii_m=[5.], betas=[1.], cuts=['root'])
    check = dict(radius_m=5., beta=1., cut='root', relative_error=[0.], bins_relative_l1=[0.])
    report = cubature.summary([check], args)
    args.output.with_suffix('.json').write_text(json.dumps(report))
    cubature.publish_rule(args.output, rule=rule, kernel=kernel, grid=grid, report=report)

    published = ResponseCubature.load(args.output)
    np.testing.assert_array_equal(published.quadrature.weight_nm, rule.quadrature.weight_nm)
    np.testing.assert_array_equal(published.selected_indices, rule.selected_indices)
    assert published.metadata['original_optics_fingerprint'] == 'of the fit'
    cubature.check_published(args, kernel, grid)
    with pytest.raises(ValueError, match='different validation inputs'):
        cubature.check_published(args, kernel, replace(grid, radii_m=[5., 80.]))
    source.write_bytes(b'another rule')
    with pytest.raises(ValueError, match='different validation inputs'):
        cubature.check_published(args, kernel, grid)


def test_nodes_of_another_model_are_refused(cubature, native):
    """The fitted nodes must be nodes of the full rule."""
    rule = fit_response_cubature(native, np.random.default_rng(1).uniform(1, 2, size=(4, len(native.weight_nm))), 2)
    moved = replace(native, wavelength_nm=native.wavelength_nm + .1)
    with pytest.raises(ValueError, match='original rule nodes differ'):
        cubature.check_nodes(rule, moved)


def test_interpolation_ends_at_the_atlases_and_is_linear_between(time_beta):
    """Weight 0 is the atlas at beta = 1, weight 1 the anchor, 1/4 their weighted mean."""
    piece = time_beta.Piece(radius_m=5., look=np.array([0., 0., 1.]), u_edges_m=np.array([0., 1.]),
                            time_edges_ns=np.array([0., 5., 10.]))

    def answer(weight):
        atlases = time_beta.Atlases(base=FixedAtlas(4., [4., 0.]), anchor=FixedAtlas(8., [0., 8.]), weight=weight,
                                    time_origin_ns=0.)
        charge_pe, bins_pe = time_beta.interpolated(atlases, piece)
        return charge_pe, bins_pe.tolist()

    assert answer(0.) == (4., [4., 0.]) and answer(1.) == (8., [0., 8.])
    assert answer(.25) == (5., [3., 2.])


def test_an_unfinished_anchor_answers_at_its_rows(time_beta, tmp_path):
    """A row read alone gives the charge and the bins that the finished atlas gives at its radius."""
    atlas = example_atlas()
    radius_m = float(atlas.radii_m[0])
    arrays = {name: getattr(atlas, name)[0] for name in ('charge_left', 'charge_right', 'cdf_left', 'cdf_right')}
    np.savez(tmp_path / 'row.npz', **arrays)
    (tmp_path / 'manifest.json').write_text(json.dumps(dict(
        status='building', physics=dict(beta=.999), rows=[dict(rho_m=radius_m, file='row.npz')],
        x_edges=atlas.x_edges.tolist(), time_over_rho_edges=atlas.time_over_rho_edges.tolist(),
        powers=atlas.powers.tolist())))
    anchor = time_beta.Anchor.open(tmp_path)
    assert anchor.store is None and anchor.beta == .999
    piece = (radius_m, np.array([0., 0., 1.]), -radius_m, radius_m, radius_m * np.array([0., 1., 2.]))
    alone = anchor.queries(radius_m).query(*piece)
    expected = atlas.query(*piece)
    assert alone.charge_pe == pytest.approx(expected.charge_pe) and expected.charge_pe > 0
    np.testing.assert_allclose(alone.bins_pe, expected.bins_pe)


def test_faint_light_is_judged_against_the_floor(time_beta):
    """Below 1e-5 pe the error is absolute; a dark reference has no relative error."""
    faint_pe = time_beta.CHARGE_FLOOR_PE / time_beta.SOURCE_NM_PER_M / 10
    faint = AtlasQuery(charge_pe=faint_pe, bins_pe=np.array([faint_pe]))
    dark = AtlasQuery(charge_pe=0., bins_pe=np.zeros(1))
    found = time_beta.errors(faint, dark)
    assert found['charge_scaled'] == pytest.approx(.1) and found['bins_l1_scaled'] == pytest.approx(.1)
    assert found['charge_relative'] is None and found['bins_l1_relative'] is None


def test_the_frank_tamm_factor_is_that_of_the_package_to_rounding(time_beta):
    """The two published numbers, alpha and 1/alpha, agree to their last digit."""
    assert time_beta.SOURCE_NM_PER_M == pytest.approx(FRANK_TAMM_PREFACTOR_NM_PER_M, rel=1e-11)
