"""One band of a spectral source: its light, kernels and the fused application of bands."""
from types import SimpleNamespace

import numpy as np
import pytest

from lighthit.axial_source import AxisFrame
from lighthit.hybrid_orders import SourcePiece
from lighthit.shower_basis import ShowerBasis
from lighthit.sources import CherenkovTrack
from lighthit import spectral_bands as bands


def _steps():
    return CherenkovTrack([0., 0., 0.], [0., 0., 1.], 2.).to_elements(step_m=.5)


def test_band_light_is_the_frank_tamm_yield_and_follows_the_two_coefficients():
    steps = _steps()
    wavelength, phase = 450., 1.34
    light = bands.band_field(steps, wavelength, phase)
    c0, c2 = steps.coefficient0, steps.coefficient2
    np.testing.assert_allclose(light.photons, c0 / wavelength ** 2 + c2 / (wavelength ** 2 * phase ** 2),
                               rtol=1e-14)
    # beta = 1: c2 = -c0 and Q = c0 (1 - 1/n^2) / lambda^2
    np.testing.assert_allclose(light.photons, c0 * (1 - 1 / phase ** 2) / wavelength ** 2, rtol=1e-12)


def test_band_light_closes_at_the_threshold_beta_n_equal_one():
    steps = CherenkovTrack([0., 0., 0.], [0., 0., 1.], 1., beta=.8).to_elements(step_m=.5)
    assert bands.band_field(steps, 400., 1.25) is None
    assert bands.band_field(steps, 400., 1.2501) is not None


def test_band_bundle_slices_a_run_of_bands():
    bundle = dict(coefficients=np.arange(4)[:, None] * np.ones((4, 2)), absorption=np.arange(4.),
                  speed=10. + np.arange(4.), omega=np.zeros(2))
    one = bands.band_bundle(bundle, 2)
    assert one["coefficients"].shape == (1, 2) and one["speed"].tolist() == [12.]
    run = bands.band_bundle(bundle, 1, last_band=3)
    assert run["absorption"].tolist() == [1., 2., 3.] and run["coefficients"][:, 0].tolist() == [1, 2, 3]
    assert run["omega"] is bundle["omega"]


def test_compile_band_refuses_an_unknown_representation():
    light = bands.band_field(_steps(), 400., 1.34)
    piece = SourcePiece(label="whole source", elements=_steps(), azimuthal_degree=0, cell_m=.25,
                        transverse="stencil")
    with pytest.raises(ValueError, match="'basis' or 'cells'.*'cell'"):
        bands.compile_band(light, piece, frame=AxisFrame.of(light), basis=ShowerBasis(), degree=2,
                           omega_per_ns=np.zeros(1), representation="cell", lattice_cell_m=.5)


def _entry(band, z, source_points=None):
    source = SimpleNamespace(z_m=np.asarray(z, float), channels=np.zeros((len(z), 1, 1)),
                             transverse_m=np.zeros((len(z), 2)))
    source.points_m = lambda: np.column_stack([source.z_m, source.transverse_m])
    return bands.BandSource(band, source, np.ones(1, int))


def _subset(source, select, contiguous):
    return SimpleNamespace(z_m=source.z_m[select], transverse_m=source.transverse_m[select],
                           channels=source.channels[select], points_m=None)


def test_points_equal_in_every_band_are_split_from_the_others(monkeypatch):
    monkeypatch.setattr(bands, "_point_subset", _subset)
    first = _entry(0, [0., 1., 2., 3.])
    second = _entry(1, [0., 1., 2.5, 3.])
    split = bands._split_common_points([first, second])
    assert split.fraction == .75
    assert [len(item.source.z_m) for item in split.shared] == [3, 3]
    assert [item.source.z_m.tolist() for item in split.separate] == [[2.], [2.5]]
    # a single band, or bands with all points equal, are not split
    assert bands._split_common_points([first]) is None
    assert bands._split_common_points([first, _entry(1, [0., 1., 2., 3.])]) is None


def test_a_large_group_is_cut_into_blocks_with_their_sizes(monkeypatch):
    monkeypatch.setattr(bands, "_point_subset", _subset)
    monkeypatch.setattr(bands, "APPLY_POINTS_PER_GROUP", 4)
    blocks = bands._point_blocks([_entry(0, np.arange(10.)), _entry(1, np.arange(10.))])
    assert [size for _, size in blocks] == [4, 4, 2]
    assert blocks[2][0][1].source.z_m.tolist() == [8., 9.]


def test_the_pair_tolerance_shares_of_the_parts_add_up_to_the_tolerance():
    setup = SimpleNamespace(tolerance_pe=.6, pieces=3, weight_nm=np.ones(4))
    # one piece of C = 3, a group of 2 of B = 4 bands holding all points: eps n / (C B) = .6 * 2 / 12
    assert bands._pair_tolerance_pe(setup, 1., 2) == pytest.approx(.1)
    # splitting the points in f and 1 - f does not change the total
    total = bands._pair_tolerance_pe(setup, .25, 2) + bands._pair_tolerance_pe(setup, .75, 2)
    assert total == pytest.approx(.1)


def test_a_spectrum_target_needs_the_active_oms():
    with pytest.raises(ValueError, match="active OMs are required"):
        bands.apply_band_group([_entry(0, [0.])], np.zeros((2, 1), complex), setup=None,
                               counts=bands.FusionCounts(), active=None)
