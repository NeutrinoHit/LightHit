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
