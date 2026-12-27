"""When a prepared wavelength fold may replace the kernels of every node."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon.prepared_fold import PreparedFold, prepared_fold  # noqa: E402

FULL = dict(omega=np.array([0., .1]), degree=4)


def reason_for(monkeypatch, *, boundary=True, nodes=8, **changes):
    stored = {**FULL, "band_fold": dict(bands=[1, 5], worst_residual_design=.01), **changes}
    monkeypatch.setattr("lighthit.band_fold.load_folded", lambda directory: stored)
    fold = SimpleNamespace(metadata=lambda: dict(worst_residual_design=.01))
    monkeypatch.setattr("lighthit.band_fold.BandFold", SimpleNamespace(of=lambda kernel, rank, bands: fold))
    kernel = SimpleNamespace(bundle_matches=lambda prepared: boundary,
                             wavelength=SimpleNamespace(wavelength_nm=np.zeros(nodes)))
    return prepared_fold(kernel, "fold", FULL)


def test_without_a_directory_there_is_no_fold():
    missing = prepared_fold(object(), None, {})
    assert (missing.bundle, missing.fold, missing.reason) == (None, None, "no prepared band fold")
    assert missing.node_rows(np.ones((8, 2))) is None


def test_a_fold_of_the_same_kernels_is_used(monkeypatch):
    fold = reason_for(monkeypatch)
    assert fold.reason is None and fold.bundle["degree"] == 4 and fold.fold is not None


@pytest.mark.parametrize("changes, reason", [
    (dict(boundary=False), "receiver boundary"), (dict(degree=5), "degree"),
    (dict(omega=np.array([0., .2])), "frequencies"),
    (dict(subdivide=2), "subdivision"), (dict(nodes=5), "wavelength nodes"),
    (dict(band_fold=dict(bands=[1, 5], worst_residual_design=.011)), "medium or detector")])
def test_a_fold_of_other_kernels_is_refused_with_the_reason(monkeypatch, changes, reason):
    refused = reason_for(monkeypatch, **changes)
    assert refused.bundle is None and refused.fold is None and reason in refused.reason


def test_the_residual_is_linear_between_the_stored_velocities_and_the_rows_are_the_node_bands():
    fold = PreparedFold(bundle={}, fold=SimpleNamespace(residual_beta=np.array([1., .9, .8]),
                                                        residual=np.array([0., .01, .05]), bands=(2, 0)))
    np.testing.assert_allclose(fold.residual(np.array([1., .95, .85, .5])), [0., .005, .03, .05])
    assert fold.node_rows(np.arange(6.).reshape(3, 2)).tolist() == [[4., 5.], [0., 1.]]
