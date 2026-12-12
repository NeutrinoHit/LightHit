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


# --------------------------------------------- the check of the screen

def screen_case(coarse_pe, true_pe, *, margin):
    """The check of the screen on OM 0 computed fine and the others left at the screen, T = 1 pe, q0 + qe = 0."""
    from lighthit.receiver_prompt import check_screen
    count = len(coarse_pe)
    computed = []

    def fine_pass(oms):
        computed.append(oms.tolist())
        return np.asarray(true_pe, float)[oms]

    level = np.full(count, SCREEN_LEVEL)
    level[0] = FULL_LEVEL
    fine_pe = np.zeros(count)
    fine_pe[0] = true_pe[0]
    check = check_screen(coarse_pe=np.asarray(coarse_pe, float), fine_pe=fine_pe, fine=np.array([0]),
                         work=np.arange(count), level=level, base_pe=np.zeros(count), tolerance_pe=0.0,
                         margin=margin, threshold_pe=1.0, fine_pass=fine_pass)
    return check, computed


def test_check_of_the_screen_iterates_until_no_om_is_added():
    # xi = 1/2 on OM 0, so with m = 1.5 the selection was too narrow. The
    # first pass adds OM 1 (0.6/0.5 >= 1); its ratio 0.6/2.4 = 1/4 makes the
    # second pass add OM 2 (0.3/0.25 >= 1), which one pass with 1/xi = 2
    # would have left (0.3 * 2 < 1); OM 3 stays (0.2/0.25 < 1)
    check, computed = screen_case([1.0, 0.6, 0.3, 0.2], [2.0, 2.4, 0.6, 0.4], margin=1.5)
    assert computed == [[1], [2]]
    assert check.widened.tolist() == [1, 2]
    assert check.smallest_ratio == 0.25


def test_check_of_the_screen_stops_at_once_when_the_margin_covers_the_ratio():
    # xi m = 0.5 * 3 >= 1: every OM left has q1 <= q1~/xi <= m q1~ < T
    check, computed = screen_case([1.0, 0.3, 0.2], [2.0, 0.6, 0.4], margin=3.0)
    assert check.widened is None and computed == []
    assert check.smallest_ratio == 0.5
    # xi m < 1, but no OM left reaches T with 1/xi: the check adds none
    check, computed = screen_case([1.0, 0.3, 0.2], [2.0, 0.6, 0.4], margin=1.5)
    assert check.widened.tolist() == [] and computed == []


def test_check_of_the_screen_with_a_zero_ratio_computes_every_om_left():
    # a fine OM with light but no screened charge gives xi = 0: no OM left
    # at the screen is bounded, not even one with q1~ = 0
    check, computed = screen_case([0.0, 0.01, 0.0], [2.0, 0.5, 0.1], margin=3.0)
    assert computed == [[1, 2]]
    assert check.widened.tolist() == [1, 2]
    assert check.smallest_ratio == 0.0


def test_smallest_screen_ratio_leaves_out_fine_oms_without_light():
    from lighthit.receiver_prompt import smallest_screen_ratio
    coarse, fine = np.array([1.0, 0.3, 0.5]), np.array([2.0, 0.4, 0.0])
    assert smallest_screen_ratio(coarse_pe=coarse, fine_pe=fine, fine=np.arange(3)) == 0.5
    assert smallest_screen_ratio(coarse_pe=coarse, fine_pe=fine, fine=np.array([2])) == np.inf
    assert smallest_screen_ratio(coarse_pe=-coarse, fine_pe=fine, fine=np.arange(3)) == 0.0
