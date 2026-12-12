"""Order 1 of a spectral cone: units of one frozen cone each, the screen of the OMs and its check."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit.prompt import PromptConfig
from lighthit.receiver_prompt import SCREEN_LEVEL
from lighthit.receiver_segment import FULL_LEVEL
from test_prompt import config, detector, spectral_medium

pytest.importorskip("numba")
from lighthit.prompt_units import band_units  # noqa: E402


def test_fused_unit_takes_the_elements_above_threshold_everywhere_at_the_mean_index():
    # n_bar = sum_b s0_b n_b / sum_b s0_b; every band keeps a unit of its other elements
    tables = dict(wavelength_nm=np.array([400., 500., 600.]), phase_index=np.array([1.35, 1.34, 1.33]),
                  s0w=np.array([3., 2., 1.]))
    valid = [np.array([True, True, True]), np.array([True, True, False]), np.array([True, False, False])]
    units = band_units(tables, valid, fuse=True)
    assert units[0].fused and units[0].bands == [0, 1, 2]
    assert units[0].valid.tolist() == [True, False, False]
    assert units[0].cone_index == pytest.approx((3 * 1.35 + 2 * 1.34 + 1 * 1.33) / 6, rel=1e-15)
    assert [unit.valid.tolist() for unit in units[1:]] == [[False, True, True], [False, True, False],
                                                          [False, False, False]]
    assert [unit.cone_index for unit in units[1:]] == [1.35, 1.34, 1.33]


@pytest.mark.parametrize("cone_model", ["frozen", "spectral"])
def test_screen_keeps_every_om_above_the_threshold(tmp_path, prompt_glass, cone_model):
    # without screen every OM gets the fine pass; with it an OM gets only the
    # coarse charge when q0 + qe + m max(q1~ + eps, 0) < T, and every OM whose
    # fine charge reaches T keeps the fine pass and its charge. The frozen
    # cone is screened inside grouped_order1, the spectral cone over its units
    # (spectral_order1)
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=48, seed=3)
    source = replace(shower.elements, cone_model=cone_model)
    settings = PromptConfig(element_method="grouped")
    oms = detector(count=40, seed=2)
    full = lh.TransportKernel(spectral_medium(), oms, config(
        tmp_path / "full", first_entry_tables=prompt_glass)).transport_prompt(
        source, replace(settings, screen=False), selection_extra_charge=np.zeros(40))
    total = full.charge_pe
    threshold = float(np.quantile(total, 0.6))
    kernel = lh.TransportKernel(spectral_medium(), oms, config(
        tmp_path / "screened", first_entry_tables=prompt_glass, threshold_pe=threshold))
    screened = kernel.transport_prompt(source, settings, selection_extra_charge=np.zeros(40))
    level = np.asarray(screened.metadata["order1_level"])
    assert np.any(level == SCREEN_LEVEL) and np.any(level == FULL_LEVEL)
    above = total >= threshold
    assert np.all(level[above] == FULL_LEVEL)
    np.testing.assert_allclose(screened.charge_pe[above], total[above], rtol=1e-12)
    dropped = level == SCREEN_LEVEL
    q0, coarse = screened.charge_orders_pe[dropped, 0], screened.charge_orders_pe[dropped, 1]
    assert np.all(q0 + settings.screen_margin * np.maximum(coarse, 0.) < threshold)
    assert np.all(total[dropped] < threshold)
