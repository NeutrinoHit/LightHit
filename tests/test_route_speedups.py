"""Exact rewrites behind the faster shower and muon routes, and their settings."""
import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")


def test_cell_index_orders_cells_as_numpy_unique():
    from lighthit.emission_cells import _cell_index
    rng = np.random.default_rng(3)
    key = np.stack([rng.integers(-3, 4, 5000), rng.integers(0, 2, 5000),
                    rng.integers(-2**40, 2**40, 5000) // 2**38,   # wide range: no packing
                    rng.integers(0, 3, 5000)], axis=1).astype(np.int64)
    expected = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    np.testing.assert_array_equal(_cell_index(key), expected)


def test_rotation_moments_without_allocation_are_the_same():
    from lighthit._receiver_first_groups import _rotate_weights, _rotate_weights_into
    rng = np.random.default_rng(5)
    raw = rng.normal(size=(2, 20))
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    for polynomial in (np.array([0.3, 0.2, 0.1, 0.05]), np.array([0.3, 0.2, 0.1, 0.0])):
        out = np.empty((2, 10))
        _rotate_weights_into(out, raw, q, polynomial, 0.37)
        np.testing.assert_allclose(out, 0.37 * _rotate_weights(raw, q, polynomial),
                                   rtol=1e-14, atol=1e-15)


def test_deposit_does_not_depend_on_the_channel_blocks():
    from lighthit._shower_basis import _deposit_elements
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 6, (40, 3)).astype(np.int64)
    weights, factors = rng.normal(size=(40, 3)), rng.normal(size=(40, 4))
    harmonics = rng.normal(size=(40, 37))
    results = []
    for blocks in (1, 2, 5):
        out = np.zeros((6, 4, 37))
        _deposit_elements(rows, weights, factors, harmonics, out, blocks)
        results.append(out)
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(results[0], results[2])


def test_order1_and_muon_settings_are_checked():
    from lighthit.muon import MuonConfig
    with pytest.raises(ValueError):
        lh.PromptConfig(fine_parent_pixel_face=-1)
    with pytest.raises(ValueError):
        lh.PromptConfig(fine_covariance_tolerance=0.0)
    with pytest.raises(ValueError):
        lh.PromptConfig(fine_parent_time_spread_ns=-1.0)
    with pytest.raises(ValueError):
        MuonConfig(ballistic_method="bad")
    with pytest.raises(ValueError):
        MuonConfig(ge2_fold_tolerance=0.0)


def test_muon_route_settings_and_missing_fold():
    from lighthit.muon.api import route_config
    from lighthit.muon.joint_muon import secondary_fold
    config = route_config()
    assert config.ballistic_method == "ring" and config.ge2_fold
    assert (config.first_source, config.first_axial_m, config.first_axial_family_GeV) == ("axial", 100.0, 1.0)
    assert config.first_prompt.fine_parent_pixel_face == 16
    assert 64 % config.first_prompt.fine_parent_pixel_face == 0      # fused muon pencils
    assert secondary_fold(object(), None, {}) == (None, "no prepared band fold")


def test_shower_route_order1_settings():
    from lighthit.shower import ShowerConfig
    prompt = ShowerConfig().prompt
    assert prompt.fine_covariance_tolerance == 1e-3
    assert prompt.fused_pixel_face % prompt.fine_parent_pixel_face == 0
