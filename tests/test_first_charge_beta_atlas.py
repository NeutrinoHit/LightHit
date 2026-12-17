"""Order-1 charge of slow pieces: exact yield, a line in s, exact at beta = 1, refused outside."""
import numpy as np
import pytest

from lighthit.muon.first_charge_beta_atlas import (
    FirstChargeBetaAtlas,
    _radial_stencil,
    example_first_beta_atlas,
    s_from_beta,
    yield_ratio,
)


def closed_form(rho, beta, density):
    """Charge of [-rho, 2 rho] in example_first_beta_atlas: 3 A(rho) r(s) (1 + 0.2 s) c_0'."""
    s = 1 / beta**2 - 1
    return density * np.exp(-.1 * rho - .002 * rho**2) * 3 * yield_ratio(beta, .8) * (1 + .2 * s)


def test_beta_one_gives_no_correction(tmp_path):
    """At s = 0 the mode drops out: any mode gives the base charge, bit for bit."""
    import json
    model = example_first_beta_atlas(tmp_path)
    rng = np.random.default_rng(3)
    with np.load(tmp_path / 'beta.npz') as data:
        np.savez(tmp_path / 'other.npz', schema=data['schema'], metadata=data['metadata'],
                 left=rng.normal(size=data['left'].shape), right=rng.normal(size=data['right'].shape))
    other = FirstChargeBetaAtlas(tmp_path / 'other.npz', model.base)
    pieces = dict(rho=np.array([4., 7.]), look=np.array([[0., 0., 1.], [.6, 0., .8]]), lo=np.array([-4., -7.]),
                  hi=np.array([8., 14.]), beta=np.ones(2))
    np.testing.assert_array_equal(other.query_charge_many(**pieces), model.query_charge_many(**pieces))
    assert json.loads(str(np.load(tmp_path / 'other.npz')['metadata']))['anchor'] == .999


def test_mode_follows_the_closed_form_at_two_betas_and_the_anchor(tmp_path):
    model = example_first_beta_atlas(tmp_path)
    rho = np.array([4., 7., 10., 7.])
    beta = np.array([1., .9999, .9995, .999])
    density = np.array([1., 2., 3., 1.])
    look = np.array([[0., 0., 1.], [.6, 0., .8], [0., 0., -1.], [.6, 0., .8]])
    charge = model.query_charge_many(rho=rho, look=look, lo=-rho, hi=2 * rho, beta=beta, coefficient0_per_m=density)
    np.testing.assert_allclose(charge, closed_form(rho, beta, density), rtol=1e-12)


def test_radial_stencil_reproduces_quadratic_and_selects_exact_nodes():
    radii_m = np.array([3., 5., 8., 12.])
    rho_m = np.array([3., 4., 5., 8., 10., 12.])
    stencil = _radial_stencil(rho_m=rho_m, radii_m=radii_m)
    selected_m = radii_m[stencil.first_node + np.arange(3)[:, None]]
    node_values = 1 + 3 * selected_m - selected_m**2
    np.testing.assert_allclose(
        np.sum(stencil.weights * node_values, axis=0),
        1 + 3 * rho_m - rho_m**2,
    )
    np.testing.assert_array_equal(
        stencil.weights[:, [0, 2, 3, 5]],
        [[1., 0., 0., 0.], [0., 1., 1., 0.], [0., 0., 0., 1.]],
    )


def test_positive_subnormal_node_charge_is_kept(tmp_path, monkeypatch):
    """A positive charge below the smallest normal number is a valid charge, not the floor."""
    model = example_first_beta_atlas(tmp_path)
    subnormal = 1e-310
    assert 0 < subnormal < np.finfo(float).tiny
    monkeypatch.setattr(model, '_charge_at_node', lambda cubics, *, node, cuts: np.full(len(node), subnormal))
    # At the node rho = 5 m the stencil weights are (1, 0, 0), and beta = 1 gives r = 1, s = 0.
    charge = model.query_charge_many(rho=np.array([5.]), look=np.array([[0., 0., 1.]]), lo=np.array([-5.]),
                                     hi=np.array([10.]), beta=np.ones(1))
    np.testing.assert_allclose(charge, [subnormal], rtol=1e-9)


def test_outside_the_range_is_refused(tmp_path):
    model = example_first_beta_atlas(tmp_path)
    inside = model.supports_many(rho=np.array([4., 4., 4., 2., 4.]), beta=np.array([.999, .998, 1., 1., 1.0001]),
                                 lo=np.array([-4., -4., 0., -2., -4.]), hi=np.array([8., 8., .01, 4., 8.]))
    assert inside.tolist() == [True, False, False, False, False]
    piece = dict(rho=np.array([4.]), look=np.array([[0., 0., 1.]]), lo=np.array([0.]))
    with pytest.raises(ValueError, match='narrower'):
        model.query_charge_many(**piece, hi=np.array([.01]), beta=np.array([1.]))
    with pytest.raises(ValueError, match='beta outside'):
        model.query_charge_many(**piece, hi=np.array([1.]), beta=np.array([.99]))


def test_beta_above_one_is_refused(tmp_path):
    """beta > 1 is outside [beta_min, 1]: refused by supports_many and by the query."""
    model = example_first_beta_atlas(tmp_path)
    beta = np.array([1.0, np.nextafter(1.0, 2.0), 1.5])
    inside = model.supports_many(rho=np.full(3, 4.), beta=beta, lo=np.full(3, -4.), hi=np.full(3, 8.))
    assert inside.tolist() == [True, False, False]
    with pytest.raises(ValueError, match='beta outside'):
        model.query_charge_many(rho=np.array([4.]), look=np.array([[0., 0., 1.]]), lo=np.array([-4.]),
                                hi=np.array([8.]), beta=np.array([1.5]))


def test_beta_mode_requires_three_increasing_radii(tmp_path):
    model = example_first_beta_atlas(tmp_path)
    for radii in ([3., 5.], [3., 5., 5., 12.]):
        model.base.radii_m = np.array(radii)
        with pytest.raises(ValueError, match='3 increasing radii'):
            FirstChargeBetaAtlas(tmp_path / 'beta.npz', model.base)


def test_changed_base_rejected(tmp_path):
    model = example_first_beta_atlas(tmp_path)
    (tmp_path / 'manifest.json').write_text('different optical test')
    with pytest.raises(ValueError, match='another base'):
        FirstChargeBetaAtlas(tmp_path / 'beta.npz', model.base)


def test_s_from_beta_vanishes_at_one_and_matches_the_formula():
    """s = 1/beta^2 - 1: zero at beta = 1, 3 at beta = 1/2."""
    np.testing.assert_array_equal(s_from_beta(np.array([1., .5])), [0., 3.])
