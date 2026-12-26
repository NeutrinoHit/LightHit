"""Exact rewrites behind the faster shower and muon routes, and their settings."""
import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")


def test_cell_index_orders_cells_as_numpy_unique():
    from lighthit.cell_numbering import cell_index
    rng = np.random.default_rng(3)
    key = np.stack([rng.integers(-3, 4, 5000), rng.integers(0, 2, 5000),
                    rng.integers(-2**40, 2**40, 5000) // 2**38,   # wide range: no packing
                    rng.integers(0, 3, 5000)], axis=1).astype(np.int64)
    expected = np.unique(key, axis=0, return_inverse=True)[1].ravel()
    np.testing.assert_array_equal(cell_index(key), expected)


def test_deposit_does_not_depend_on_the_channel_blocks():
    from lighthit.slice_channels import deposit_on_rows
    rng = np.random.default_rng(7)
    rows = rng.integers(0, 6, (40, 3)).astype(np.int64)
    weights, factors = rng.normal(size=(40, 3)), rng.normal(size=(40, 4))
    harmonics = rng.normal(size=(40, 37))
    results = []
    for blocks in (1, 2, 5):
        out = np.zeros((6, 4, 37))
        deposit_on_rows(rows, weights, factors, harmonics, out, blocks)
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
        MuonConfig(ge2_fold_tolerance=0.0)


def test_muon_route_settings_and_missing_fold():
    from lighthit.muon.api import route_config
    from lighthit.muon.joint_muon import secondary_fold
    config = route_config()
    assert config.ge2_fold
    assert (config.first_source, config.first_axial_m, config.first_axial_family_GeV) == ("axial", 100.0, 1.0)
    assert config.first_halo_GeV == 1.0
    assert config.primary_cone_line
    # the parents tile the pixels of both units
    assert config.first_prompt.fused_pixel_face % config.first_prompt.fine_parent_pixel_face == 0
    assert config.first_prompt.pixel_face % config.first_prompt.fine_parent_pixel_face == 0
    missing = secondary_fold(object(), None, {})
    assert (missing.bundle, missing.fold, missing.reason) == (None, None, "no prepared band fold")


def test_shower_route_order1_settings():
    from lighthit.prompt import ROUTE_PENCILS
    from lighthit.shower import ShowerConfig
    prompt = ShowerConfig().prompt
    assert {name: getattr(prompt, name) for name in ROUTE_PENCILS} == dict(ROUTE_PENCILS)
    assert prompt.fused_pixel_face % prompt.fine_parent_pixel_face == 0
