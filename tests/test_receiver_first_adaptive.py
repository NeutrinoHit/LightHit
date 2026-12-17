"""The coarse time grid and the band tables: checks of inputs, bounds, records and files."""
import numpy as np
import pytest

from lighthit.receiver import SphereSurface
from lighthit.receiver_first_adaptive import (COARSE_QUADRATIC, FINE_EXACT, FINE_QUADRATIC, AdaptiveFirstEntry,
                                              RefinementRecord, time_grid_error)
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_spectral import (SpectralFirstEntry, SpectralFirstEntryConfig,
                                              SpectralRefinementRecord, bin_budget, checked_edges, checked_groups,
                                              checked_tolerances, coarse_fold)
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from lighthit.receiver_time import time_levels

TABLES = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])


@pytest.fixture(scope='module')
def atlas():
    config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
    return FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
                                 tables=TABLES, config=config)


@pytest.fixture(scope='module')
def geometry():
    config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    return ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0, config=config)


def groups_of(count=3):
    moments = np.zeros((count, 2, 10))
    moments[:, 0, 0] = 1.0
    return dict(radii=np.full(count, 2.5), angles=np.full(count, 1.0), clocks=np.zeros(count),
                spreads=np.zeros(count), moments=moments)


def test_level_constants_are_the_levels_of_time_levels():
    coarse = np.array([5.0, 3.0, 5.0])
    fine = np.array([1.0, 3.0, 6.0])
    assert np.all(time_levels(coarse=coarse, fine=fine, budget=100.0).level == COARSE_QUADRATIC)
    # moving group 0 (gain 4) takes the sum of the bounds from 13 to 9
    assert time_levels(coarse=coarse, fine=fine, budget=9.0).level.tolist() == [FINE_QUADRATIC, 0, 0]
    assert COARSE_QUADRATIC not in time_levels(coarse=coarse, fine=fine, budget=0.0).level.tolist()
    assert FINE_EXACT in time_levels(coarse=coarse, fine=fine, budget=0.0).level.tolist()


def test_budget_is_absolute_plus_relative_to_the_modulus_of_the_charge():
    assert bin_budget(charge=-10.0, relative_tolerance=0.01, absolute_tolerance=0.5) == pytest.approx(0.6)
    assert bin_budget(charge=0.0, relative_tolerance=0.01, absolute_tolerance=0.0) == 0.0


def test_time_grid_error_is_zero_for_a_profile_linear_in_the_node_index():
    k = np.arange(9.0)[None, None, :, None, None] * np.ones((2, 3, 9, 2, 10))
    assert np.all(time_grid_error(k, 4) == 0.0)


def test_time_grid_error_of_a_parabola_is_twice_its_largest_deviation_per_panel():
    k = np.arange(9.0)[None, None, :, None, None] * np.ones((1, 1, 9, 2, 10))
    # two panels of 4 intervals; on each max |k^2 - linear| = 4, the total variation is twice that
    assert time_grid_error(k**2, 4)[0, 0, 0, 0] == pytest.approx(2 * 2 * 4)


def test_coarse_fold_of_a_parabola_is_twice_its_largest_deviation():
    k = np.arange(9.0)[None, :, None] * np.ones((1, 9, 10))
    folded = coarse_fold(k**2, 8)
    assert folded.error[0, 0] == pytest.approx(32.0)
    assert folded.coarse.shape == (1, 2, 10)


@pytest.mark.parametrize('stride', [0, 3, True, 2.0])
def test_stride_must_divide_the_fine_intervals(atlas, stride):
    with pytest.raises(ValueError, match='stride'):
        AdaptiveFirstEntry.of(atlas, stride=stride)


def test_cells_are_shared_between_the_coarse_and_the_fine_atlas(atlas):
    assert AdaptiveFirstEntry.of(atlas, stride=2).shares_cells


def test_group_inputs_are_checked():
    good = groups_of(2)
    bad_moments = dict(good, moments=np.zeros((2, 2, 9)))
    with pytest.raises(ValueError, match='finite group geometry'):
        checked_groups(**bad_moments)
    with pytest.raises(ValueError, match='finite group geometry'):
        checked_groups(**dict(good, spreads=np.array([0.0, -1.0])))
    with pytest.raises(ValueError, match=r'pencil angles must lie in \[0, pi\]'):
        checked_groups(**dict(good, angles=np.array([0.0, 4.0])))
    assert len(checked_groups(**dict(good, angles=np.array([0.0, 4.0])), angle_range=False)) == 2


def test_edges_and_tolerances_are_checked():
    for edges in ([1.0], [2.0, 1.0], [0.0, np.nan]):
        with pytest.raises(ValueError, match='time edges'):
            checked_edges(edges)
    for pair in [(-1.0, 0.0), (0.0, np.inf)]:
        with pytest.raises(ValueError, match='tolerances'):
            checked_tolerances(*pair)


def test_record_keeps_the_fields_that_are_set_in_order():
    record = RefinementRecord(fine_groups=1, coarse_groups=2, exact_groups=0, guard_refinements=0,
                              bin_l1_bound=0.5, bin_l1_budget=1.0, reference_time_nodes=9, coarse_time_nodes=5,
                              quadratic_time=True)
    assert list(record.as_dict()) == ['fine_groups', 'coarse_groups', 'exact_groups', 'guard_refinements',
                                      'bin_l1_bound', 'bin_l1_budget', 'reference_time_nodes',
                                      'coarse_time_nodes', 'quadratic_time']
    assert list(SpectralRefinementRecord(1, 2, 0.5, 1.0).as_dict()) == ['fine_groups', 'coarse_groups',
                                                                       'bin_l1_bound', 'bin_l1_budget']


def test_zero_budget_reads_all_groups_on_the_fine_grid_and_charge_only_has_no_bins(atlas):
    adaptive = AdaptiveFirstEntry.of(atlas, stride=2)
    groups = groups_of(3)
    edges = np.arange(0.0, 60.0, 5.0)
    exact = adaptive.sum_groups(**groups, time_edges_ns=edges, relative_tolerance=0.0)
    assert exact.numerics['fine_groups'] == 3 and exact.numerics['coarse_groups'] == 0
    assert np.array_equal(exact.bins, atlas.sum_groups(**groups, time_edges_ns=edges).bins)
    charge_only = adaptive.sum_groups(**groups)
    assert charge_only.bins.size == 0 and charge_only.numerics == dict(fine_groups=0, coarse_groups=3,
                                                                       bin_l1_bound=0.0)
    assert charge_only.charge == pytest.approx(exact.charge)


def test_save_and_load_return_the_errors_and_refuse_another_fine_atlas(atlas, tmp_path):
    adaptive = AdaptiveFirstEntry.of(atlas, stride=2)
    adaptive.save(tmp_path)
    loaded = AdaptiveFirstEntry.load(tmp_path, fine=atlas)
    assert np.array_equal(loaded.miss_error, adaptive.miss_error)
    assert loaded.uses_quadratic_time == adaptive.uses_quadratic_time
    other = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.8,
                                  tables=TABLES, config=atlas.config)
    with pytest.raises(ValueError, match='another fine'):
        AdaptiveFirstEntry.load(tmp_path, fine=other)


def test_band_tables_keep_quadratic_bounds_through_files_and_check_the_geometry(geometry, tmp_path):
    bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=TABLES,
                                     config=SpectralFirstEntryConfig(time_nodes=9))
    assert bands.quadratic_bounds is None
    bands.save(tmp_path)
    loaded = SpectralFirstEntry.load(tmp_path)
    assert loaded.quadratic_bounds is None
    loaded.prepare_quadratic(geometry, tmp_path)
    assert set(loaded.quadratic_bounds.coarse) == {'hit', 'miss'}
    again = SpectralFirstEntry.load(tmp_path)
    assert np.array_equal(again.quadratic_bounds.fine['hit'], loaded.quadratic_bounds.fine['hit'])
    again.check_geometry(geometry)
    other = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.8, max_excess_unit=50.0,
                                   config=geometry.config)
    with pytest.raises(ValueError, match='original geometry'):
        again.check_geometry(other)


def test_geometry_rows_must_increase(geometry):
    with pytest.raises(ValueError, match='increasing geometry rows'):
        SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=TABLES, geometry_indices=[1, 0],
                                 config=SpectralFirstEntryConfig(time_nodes=9))
    with pytest.raises(ValueError, match='glass radius'):
        SpectralFirstEntry.build(geometry=geometry, radius_m=-1.0, tables=TABLES,
                                 config=SpectralFirstEntryConfig(time_nodes=9))


def test_receiver_group_sums_and_tied_error_budgets():
    """Pairwise charges and both refinement boundaries follow the scalar rules."""
    from lighthit.receiver_time import choose_levels, group_sum

    rng = np.random.default_rng(19)
    values = rng.normal(size=4097)
    for n in [0, 1, 7, 8, 9, 127, 128, 129, 255, 256, 257, len(values)]:
        assert group_sum(values[:n]) == values[:n].sum()

    levels, tied = choose_levels(np.ones(8), np.full(8, .5), 7.5)
    assert tied and np.count_nonzero(levels.level == 1) == 1
    levels, tied = choose_levels(np.ones(8), np.full(8, .5), 3.5)
    assert tied and np.count_nonzero(levels.level == 2) == 1
    levels, tied = choose_levels(np.ones(8), np.full(8, .5), 4.)
    assert not tied and np.all(levels.level == 1)
