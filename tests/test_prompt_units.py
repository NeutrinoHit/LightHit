"""Order 1 of a spectral cone: units of one frozen cone each, the screen of the OMs and its check."""
import math
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit.prompt import PromptConfig
from lighthit.receiver_prompt import SCREEN_LEVEL
from lighthit.receiver_segment import FULL_LEVEL
from test_prompt import config, detector, spectral_medium

pytest.importorskip("numba")
from lighthit.prompt_units import SHARED_CONE_PATH_M, band_units, shared_cone_index  # noqa: E402


def test_shared_cone_opens_at_the_mean_index_of_the_light_that_the_water_let_through():
    # n_bar = sum_b s0_b exp(-mua_b L) n_b / sum_b s0_b exp(-mua_b L), summed here node by node
    tables = dict(phase_index=np.array([1.35, 1.34, 1.33]), s0w=np.array([3., 2., 1.]), mua=np.array([.08, .04, .05]))
    arriving = [s0 * math.exp(-mua * SHARED_CONE_PATH_M) for s0, mua in zip(tables["s0w"], tables["mua"])]
    expected = sum(light * n for light, n in zip(arriving, tables["phase_index"])) / sum(arriving)
    assert shared_cone_index(tables) == pytest.approx(expected, rel=1e-14)
    # a node behind opaque water does not count: the index of the only clear one is left
    tables["mua"] = np.array([1e3, .04, 1e3])
    assert shared_cone_index(tables) == pytest.approx(1.34, rel=1e-15)
    # an absorption common to all nodes changes no index, even where all the light is gone
    tables["mua"] = np.full(3, 1e3)
    assert shared_cone_index(tables) == pytest.approx((3 * 1.35 + 2 * 1.34 + 1 * 1.33) / 6, rel=1e-15)


def test_fused_unit_takes_the_elements_above_threshold_everywhere_at_the_mean_index():
    # equal absorption: n_bar = sum_b s0_b n_b / sum_b s0_b; every band keeps a unit of its other elements
    tables = dict(wavelength_nm=np.array([400., 500., 600.]), phase_index=np.array([1.35, 1.34, 1.33]),
                  s0w=np.array([3., 2., 1.]), mua=np.full(3, .05))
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
    # fine charge reaches T keeps the fine pass and its charge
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

def screen_case(coarse_pe, true_pe, *, margin, base_pe=None, tolerance_pe=0.0):
    """The checks of the screen, T = 1 pe: OM 0 is computed fine first, then the OMs that every check misses."""
    from lighthit.receiver_prompt import check_screen
    true_pe = np.asarray(true_pe, float)
    fine_pe, level = np.zeros(len(true_pe)), np.full(len(true_pe), SCREEN_LEVEL)
    fine, computed = np.array([0]), []
    while fine is not None and len(fine):
        fine_pe[fine], level[fine] = true_pe[fine], FULL_LEVEL
        computed.append(fine.tolist())
        check = check_screen(coarse_pe=np.asarray(coarse_pe, float), fine_pe=fine_pe, level=level,
                             base_pe=np.zeros(len(true_pe)) if base_pe is None else np.asarray(base_pe, float),
                             tolerance_pe=tolerance_pe, margin=margin, threshold_pe=1.0)
        fine = check.missed
    return check, computed[1:]


def test_check_of_the_screen_iterates_until_no_om_is_added():
    # xi = 1/2 on OM 0, so with m = 1.5 the selection was too narrow. The
    # first pass adds OM 1 (0.6/0.5 >= 1); its ratio 0.6/2.4 = 1/4 makes the
    # second pass add OM 2 (0.3/0.25 >= 1), which one pass with 1/xi = 2
    # would have left (0.3 * 2 < 1); OM 3 stays (0.2/0.25 < 1)
    check, computed = screen_case([1.0, 0.6, 0.3, 0.2], [2.0, 2.4, 0.6, 0.4], margin=1.5)
    assert computed == [[1], [2]]
    assert check.missed.tolist() == []
    assert check.smallest_ratio == 0.25


def test_check_of_the_screen_stops_at_once_when_the_margin_covers_the_ratio():
    # xi m = 0.5 * 3 >= 1: every OM left has q1 <= q1~/xi <= m q1~ < T
    check, computed = screen_case([1.0, 0.3, 0.2], [2.0, 0.6, 0.4], margin=3.0)
    assert check.missed is None and computed == []
    assert check.smallest_ratio == 0.5
    # xi m < 1, but no OM left reaches T with 1/xi: the check adds none
    check, computed = screen_case([1.0, 0.3, 0.2], [2.0, 0.6, 0.4], margin=1.5)
    assert check.missed.tolist() == [] and computed == []


def test_check_of_the_screen_with_a_zero_ratio_computes_every_om_left():
    # a fine OM with light but no screened charge gives xi = 0: no OM left
    # at the screen is bounded, not even one with q1~ = 0
    check, computed = screen_case([0.0, 0.01, 0.0], [2.0, 0.5, 0.1], margin=3.0)
    assert computed == [[1, 2]]
    assert check.smallest_ratio == 0.0


def test_smallest_screen_ratio_leaves_out_fine_oms_without_light():
    from lighthit.receiver_prompt import smallest_screen_ratio
    coarse, fine = np.array([1.0, 0.3, 0.5]), np.array([2.0, 0.4, 0.0])
    assert smallest_screen_ratio(coarse_pe=coarse, fine_pe=fine, fine=np.arange(3)) == 0.5
    assert smallest_screen_ratio(coarse_pe=coarse, fine_pe=fine, fine=np.array([2])) == np.inf
    assert smallest_screen_ratio(coarse_pe=-coarse, fine_pe=fine, fine=np.arange(3)) == 0.0


def test_check_of_the_screen_refuses_charges_that_are_not_finite():
    # a NaN gives no ratio and no bound
    from lighthit.receiver_prompt import smallest_screen_ratio
    with pytest.raises(ValueError, match="finite"):
        screen_case([np.nan, 0.6, 0.3], [2.0, 2.4, 0.6], margin=1.5)
    with pytest.raises(ValueError, match="finite"):
        screen_case([1.0, np.nan, 0.3], [2.0, 2.4, 0.6], margin=1.5)
    with pytest.raises(ValueError, match="finite"):
        screen_case([1.0, 0.6, 0.3], [np.nan, 2.4, 0.6], margin=1.5)
    # a fine pass that returns NaN
    with pytest.raises(ValueError, match="finite"):
        screen_case([1.0, 0.6, 0.3], [2.0, np.nan, 0.6], margin=1.5)
    with pytest.raises(ValueError, match="finite"):
        smallest_screen_ratio(coarse_pe=np.array([1.0]), fine_pe=np.array([np.inf]), fine=np.array([0]))


def test_check_of_the_screen_without_fine_oms_adds_none():
    # no fine OM: no ratio was measured, xi = inf, xi m >= 1
    from lighthit.receiver_prompt import check_screen
    check = check_screen(coarse_pe=np.array([0.6, 0.3]), fine_pe=np.zeros(2), level=np.full(2, SCREEN_LEVEL),
                         base_pe=np.zeros(2), tolerance_pe=0.0, margin=1.5, threshold_pe=1.0)
    assert check.missed is None and check.smallest_ratio == np.inf


def test_check_of_the_screen_adds_the_tolerance_and_q0_plus_qe():
    # xi = 1/2 on OM 0; OM 1 has q1~/xi = 0.8 < T = 1 alone, and reaches T
    # with eps = 0.1 ((0.4 + 0.1)/0.5 = 1) or with q0 + qe = 0.2 (0.2 + 0.8 = 1)
    case = dict(coarse_pe=[1.0, 0.4], true_pe=[2.0, 0.9], margin=1.5)
    assert screen_case(**case)[1] == []
    assert screen_case(**case, tolerance_pe=0.1)[1] == [[1]]
    assert screen_case(**case, base_pe=[0.0, 0.2])[1] == [[1]]


def test_spectral_check_stores_no_ratio_when_no_fine_om_has_light(tmp_path, prompt_glass, monkeypatch):
    # xi = inf has no JSON number: the metadata keep None
    import json

    from lighthit import prompt_units
    from lighthit.receiver_prompt import ScreenCheck
    monkeypatch.setattr(prompt_units, "check_screen",
                        lambda **_: ScreenCheck(smallest_ratio=float("inf"), missed=None))
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=48, seed=3)
    source = replace(shower.elements, cone_model="spectral")
    oms = detector(count=40, seed=2)
    settings = PromptConfig(element_method="grouped")
    full = lh.TransportKernel(spectral_medium(), oms, config(
        tmp_path / "full", first_entry_tables=prompt_glass)).transport_prompt(
        source, replace(settings, screen=False), selection_extra_charge=np.zeros(40))
    kernel = lh.TransportKernel(spectral_medium(), oms, config(
        tmp_path / "screened", first_entry_tables=prompt_glass,
        threshold_pe=float(np.quantile(full.charge_pe, 0.6))))
    result = kernel.transport_prompt(source, settings, selection_extra_charge=np.zeros(40))
    screen = result.metadata["order1_global_screen"]
    assert screen["coarse_over_fine_ratio_min"] is None
    json.dumps(screen, allow_nan=False)


def test_without_fusion_every_band_is_its_own_unit_at_its_own_index():
    tables = dict(wavelength_nm=np.array([400., 500.]), phase_index=np.array([1.35, 1.34]), s0w=np.array([3., 1.]))
    valid = [np.array([True, False]), np.array([True, True])]
    units = band_units(tables, valid, fuse=False)
    assert [unit.bands for unit in units] == [[0], [1]]
    assert [unit.fused for unit in units] == [False, False]
    assert [unit.cone_index for unit in units] == [1.35, 1.34]
    assert [unit.valid.tolist() for unit in units] == [[True, False], [True, True]]


def test_screen_record_counts_the_levels_and_the_check_keeps_json_values():
    from lighthit.prompt_units import Order1Screen, screen_record
    from lighthit.receiver_prompt import ScreenCheck
    screen = Order1Screen(coarse_pe=np.ones(6), base_pe=np.zeros(6), work=np.arange(5), fine=np.array([0]),
                          margin=3., tolerance_pe=0., threshold_pe=1., timings={})
    level = np.array([2, 2, 1, 1, 1, 0])
    assert screen_record(screen, None, level) == {"enabled": True, "fine_modules": 2, "coarse_only_modules": 3,
                                                  "margin": 3.}
    record = screen_record(screen, ScreenCheck(smallest_ratio=float("inf"), missed=np.empty(0, int)), level)
    assert record["coarse_over_fine_ratio_min"] is None and record["widened_modules"] == 1


def test_a_widened_om_gets_the_fine_charge_of_a_run_without_screen(tmp_path, prompt_glass, monkeypatch):
    # the first selection is cut to one OM and the check asks for the rest: the two passes together give the
    # charge, bins and numerics of one pass over all OMs, for both cone models
    from lighthit import prompt_units
    select = prompt_units.screen_units

    def one_om(*args, **options):
        screen = select(*args, **options)
        return replace(screen, fine=screen.fine[:1])

    shower = lh.SyntheticShower.gaussian(lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=48, seed=3)
    settings = PromptConfig(element_method="grouped", screen_margin=1e6)
    kernel = lh.TransportKernel(spectral_medium(), detector(count=6, seed=2), config(
        tmp_path / "widened", first_entry_tables=prompt_glass, threshold_pe=1e-12))
    for cone_model in ("frozen", "spectral"):
        source = replace(shower.elements, cone_model=cone_model)
        whole = kernel.transport_prompt(source, replace(settings, screen=False), selection_extra_charge=np.zeros(6))
        with monkeypatch.context() as patch:
            patch.setattr(prompt_units, "screen_units", one_om)
            patch.setattr(prompt_units, "check_screen", widen_to_every_om)
            widened = kernel.transport_prompt(source, settings, selection_extra_charge=np.zeros(6))
        assert widened.metadata["order1_global_screen"]["widened_modules"] == 5
        np.testing.assert_array_equal(widened.charge_orders_pe, whole.charge_orders_pe)
        np.testing.assert_array_equal(widened.bins_orders_pe, whole.bins_orders_pe)
        numerics = widened.metadata["order1_by_wavelength"][0] if cone_model == "spectral" else widened.metadata
        assert sorted(numerics["order1_surface_numerics"]) == list("012345")


def widen_to_every_om(*, level, **_):
    """A check of the screen that sends every OM left at the screen to the fine pass."""
    from lighthit.receiver_prompt import ScreenCheck
    return ScreenCheck(smallest_ratio=0.5, missed=np.flatnonzero(level == SCREEN_LEVEL))


def test_band_time_budget_is_a_thousandth_of_the_full_spectrum_charge_per_band_and_area():
    from lighthit.receiver_prompt import band_time_budget
    budget = band_time_budget(np.array([-100., 100., 0.]), 32, np.array([0.5, 0., 0.5]))
    np.testing.assert_allclose(budget, [1e-3 * 100. / (32 * 0.5), 0., 0.], rtol=1e-15)


def test_covariance_tolerance_is_the_inverse_square_of_the_smoothing_factor():
    from lighthit.receiver_prompt import covariance_tolerance
    assert covariance_tolerance(6.) == pytest.approx(1 / 36, rel=1e-15)
    assert covariance_tolerance(1.) == 1.


@pytest.mark.parametrize("look,position", [([0., 0., 1. + 1e-9], 0.), ([0., 0., 1.], np.nan)])
def test_receivers_need_finite_geometry_and_unit_looks(look, position):
    from lighthit.receiver_prompt import check_receivers
    with pytest.raises(ValueError, match="unit propagation looks"):
        check_receivers(np.full((1, 3), position), np.array([look]), np.zeros(1), np.ones(4))
    check_receivers(np.zeros((1, 3)), np.array([[0., 0., 1. + 1e-13]]), np.zeros(1), np.ones(4))


@pytest.mark.parametrize("fuse_bands", [True, False])
def test_unit_tolerances_sum_to_at_most_the_batch_tolerance(fuse_bands):
    # the example of spectral_units: 300 elements emit on all 32 nodes, 100 slow ones on 14
    from lighthit import prompt
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.prompt_units import spectral_units
    kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 25.0, -10.0]])
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0),
                                         charged_track_length_m=5.0, elements=400, seed=5)
    beta = np.where(np.arange(400) % 4 == 0, 0.745, shower.elements.beta)
    elements = replace(shower.elements, cone_model="spectral", beta=beta)
    settings = PromptConfig(fuse_bands=fuse_bands, batch_charge_tolerance_pe=0.32)
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel, np.zeros(2))
    prepared = prompt.prepare_source(kernel, elements, settings, tables=tables, positions_m=oms.positions_m)
    units = spectral_units(prepared, settings, tables=tables).units
    total_pe = sum(unit.config.batch_charge_tolerance_pe for unit in units)
    # the selection of screen_units adds a single eps for all units together
    assert total_pe <= 0.32 + 1e-15
