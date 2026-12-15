"""The snapshot files and the cone point of the wavelength-rule builder."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools/tables"))

import build_response_cubature as builder  # noqa: E402


def test_stored_snapshot_is_read_back_for_its_state_only(tmp_path):
    first, second = builder.TRAIN_GRID.states()[:2]
    path = tmp_path / "000.npz"
    assert builder.load_snapshot(path, first) is None
    builder.store_snapshot(path, first, np.ones((3, 2)))
    assert builder.load_snapshot(path, first).tolist() == np.ones((3, 2)).tolist()
    with pytest.raises(ValueError, match="state differs"):
        builder.load_snapshot(path, second)


def test_cone_point_at_the_threshold_speed_is_refused():
    with pytest.raises(ValueError, match="no Cherenkov cone"):
        builder.cone_point(beta=1 / 1.3, n_phase=1.3)


def test_spectral_order_is_the_one_of_the_order1_atlas():
    from build_track_first_atlas import NUMERICS
    assert builder.SPECTRAL_ORDER == NUMERICS.spectral_order


def test_docstring_examples_of_the_builder():
    import doctest
    result = doctest.testmod(builder, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.attempted >= 6
    assert result.failed == 0


def test_cuts_at_the_cone_are_shifted_and_absolute_cuts_are_not():
    assert builder.cut_interval('edge', root=2.0) == (1.0, 2.03)
    assert builder.cut_interval('back', root=2.0) == (-6.0, -2.0)


def test_bins_error_is_zero_for_equal_bins_and_finite_for_empty_reference():
    bins = np.array([[1.0, 2.0]])
    assert builder.bins_relative_l1(bins, bins).tolist() == [0.0]
    assert np.isfinite(builder.bins_relative_l1(bins, np.zeros((1, 2)))).all()


def test_select_candidate_takes_the_last_rank_when_none_passes():
    def check(error):
        return builder.RankCheck(rank=0, nodes=0, max_relative_charge_error=error, p95_relative_charge_error=0.,
                                 max_absolute_charge_error=0., worst_state=None, metadata={})
    assert builder.select_candidate([check(1.0), check(0.5)]) == 1
    assert builder.select_candidate([check(1.0), check(builder.CHARGE_TOLERANCE)]) == 1
    assert builder.select_candidate([check(builder.CHARGE_TOLERANCE), check(0.0)]) == 0
