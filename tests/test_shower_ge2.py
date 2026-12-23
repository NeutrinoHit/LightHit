"""Order >=2 of the shower route (lighthit.shower.ge2): delay groups, node sources, predictor."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
import lighthit.shower.ge2 as ge2  # noqa: E402
from lighthit.axial_source import AxisFrame  # noqa: E402
from lighthit.band_fold import BandFold, fold_bundle, zero_frequency  # noqa: E402
from lighthit.basis_response import response_two_fields  # noqa: E402
from lighthit.shower.ge2 import apply_folded, collapse, delay_groups, delayed_spectra, node_sources  # noqa: E402
from lighthit.spectral_bands import band_bundle, band_field  # noqa: E402

from test_prompt import config, detector, spectral_medium  # noqa: E402


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    return lh.TransportKernel(
        spectral_medium(), detector(count=5),
        config(tmp_path_factory.mktemp("cache"), wavelength_nodes=4,
               omega_per_ns=np.linspace(0., 1.2, 9), scattering_degree=4, source_degree=4,
               azimuthal_degree=2, radial_nodes=16, threshold_pe=0.0))


def steps_at(points_m, start_ns):
    """Short steps along x at the given points and start times."""
    points_m = np.asarray(points_m, float)
    track = lh.CherenkovTrack([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], 1e-3 * len(points_m))
    steps = track.to_elements(step_m=1e-3)
    return replace(steps, start_m=points_m, start_ns=np.asarray(start_ns, float))


def test_delay_groups_on_their_boundaries():
    # all steps at one place: the delay is the start time behind the first
    steps = steps_at(np.zeros((6, 3)), [0.0, 20.0, 20.5, 39.0, 41.0, 500.0])
    groups = delay_groups(steps, prompt_delay_ns=20.0, cell_ns=20.0, window_end_ns=500.0,
                          group_index_max=1.4)
    assert groups.prompt.tolist() == [True, True, False, False, False, False]
    # delay equal to the window end can still reach it
    assert not groups.beyond.any()
    assert [group.mask.nonzero()[0].tolist() for group in groups.delayed] == [[2, 3], [4], [5]]
    assert [group.shift_ns for group in groups.delayed] == [20.5, 41.0, 500.0]
    later = delay_groups(steps, prompt_delay_ns=20.0, cell_ns=20.0, window_end_ns=499.0,
                         group_index_max=1.4)
    assert later.beyond.tolist() == [False] * 5 + [True]


def test_delay_groups_allow_for_the_slowest_light():
    """A step 100 m from the first, 300 ns late, still lights the window when
    (n_g - 1) 100 m / c exceeds 300 ns minus the window end."""
    from lighthit.constants import C_VACUUM_M_PER_NS as c
    steps = steps_at([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]], [0.0, 100.0 / c + 300.0])
    for group_index, beyond in ((1.0, True), (1.4, False)):
        groups = delay_groups(steps, prompt_delay_ns=20.0, cell_ns=20.0, window_end_ns=200.0,
                              group_index_max=group_index)
        assert groups.beyond[1] == beyond


def test_band_field_is_the_frank_tamm_yield_of_the_band():
    steps = lh.CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=0.75).to_elements(
        step_m=0.5)
    light = band_field(steps, 450.0, 1.34)
    first, second = steps.field(0, phase_index=1.34), steps.field(2, phase_index=1.34)
    np.testing.assert_allclose(light.photons, first.photons / 450.0 ** 2
                               - second.photons / (450.0 ** 2 * 1.34 ** 2), rtol=1e-15)
    # beta n = 1 exactly does not emit
    assert band_field(steps, 450.0, 1 / 0.75) is None


def test_node_sources_do_not_depend_on_the_thread_count(kernel, monkeypatch):
    steps = replace(lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=8.0, elements=60, seed=3).elements, cone_model="spectral")
    fold = BandFold.of(kernel, rank=2)
    frame = AxisFrame.of(steps.field(0, phase_index=float(np.max(fold.phase_index))))
    omega = kernel.config.omega_per_ns
    few = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=omega,
                           frame=frame)
    monkeypatch.setattr(ge2, "ELEMENTS_PER_THREAD", 1)
    many = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=omega,
                           frame=frame)
    for one, other in zip(few, many):
        np.testing.assert_array_equal(one.channels, other.channels)
        np.testing.assert_array_equal(one.points_m(), other.points_m())


def test_a_band_below_threshold_gets_zero_channels(kernel):
    fold = BandFold.of(kernel, rank=4)
    phase = np.asarray(fold.phase_index, float)
    # only the bands of the larger phase indices emit
    beta = 2.0 / (phase.min() + phase.max())
    steps = replace(lh.CherenkovTrack([12.0, 3.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=beta)
                    .to_elements(step_m=0.5), cone_model="spectral")
    sources = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=np.zeros(1),
                           frame=AxisFrame.of(steps.field(0, phase_index=float(phase.max()))))
    dark = [band for band in fold.bands if beta * phase[band] <= 1]
    assert dark and len(dark) < len(fold.bands)
    for band, item in zip(fold.bands, sources):
        assert np.all(item.channels == 0) == (band in dark)


def test_collapse_of_coincident_points_is_exact(kernel):
    steps = replace(lh.CherenkovTrack([12.0, 3.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(
        step_m=0.5), cone_model="spectral")
    fold = BandFold.of(kernel, rank=1)
    source = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=np.zeros(1),
                           frame=AxisFrame.of(steps.field(0)))[0]
    one_place = replace(source, z_m=np.full_like(source.z_m, 0.3),
                        transverse_m=np.zeros_like(source.transverse_m))
    reduced = collapse([one_place], cell_m=2.0)[0]
    assert len(reduced.z_m) == 1
    np.testing.assert_array_equal(reduced.z_m, [0.3])
    np.testing.assert_array_equal(reduced.channels[0], one_place.channels.sum(axis=0))


def test_the_predictor_of_a_point_like_shower_is_the_directional_kernel_of_a_point(kernel):
    """1 mm of track: the predictor (one point per cube) equals the exact basis
    and the per-band directional kernels of one point at the frame centre that
    carries all channels of the basis.

    The basis of the step has five points, on the slices within 0.5 m of it
    (cubic axial weights); the predictor moves them to three cube centroids,
    the point to one. Moving a point by dz changes its response at second
    order, (dz/r)^2: with dz <= 0.25 m (centroids) and 0.5 m (point) and the
    OMs at r >= 28 m that is at most 8e-5 and 3e-4; measured 3.4e-5 and
    1.9e-4, hence rtol 1e-4 and 3e-4. The point is checked once more against
    the directional tables themselves, fitted afresh from the cache in double
    precision without the store: they agree to the ``complex64`` rounding of
    the store (measured 3.5e-8)."""
    from lighthit._directional_numba import PreparedDirectionalKernel
    steps = replace(lh.CherenkovTrack.centered([12.0, 3.0, 0.0], [0.3, 0.2, 0.93], 1e-3)
                    .to_elements(step_m=2.5e-4), cone_model="spectral")
    fold = BandFold.of(kernel, rank=4)
    assert fold.bands == (0, 1, 2, 3)
    frame = AxisFrame.of(steps.field(0, phase_index=float(np.max(fold.phase_index))))
    every = np.arange(len(kernel.config.omega_per_ns))
    bundle = kernel.ge2_kernel_store().bundle(kernel, every)
    zero = zero_frequency(fold_bundle(bundle, fold, subdivide=4))
    sources = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=np.zeros(1),
                           frame=frame)
    collapsed = collapse(sources, cell_m=2.0)
    detector_ = kernel.detector
    arguments = dict(receivers_m=detector_.positions_m, look_directions=-detector_.orientations,
                     alpha=kernel.acceptance()["alpha"], area_m2=detector_.effective_area_m2,
                     radial_window_m=kernel.config.radial_range_m)
    predicted = apply_folded(zero, collapsed, **arguments)[0].real
    exact = apply_folded(zero, sources, **arguments)[0].real
    np.testing.assert_allclose(predicted, exact, rtol=1e-4)
    # one point applied band by band with the unfolded kernels
    points = [replace(item, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                      channels=item.channels.sum(axis=0, keepdims=True)) for item in sources]
    point = sum(response_two_fields(
        band_bundle(bundle, band), item, item, receivers_m=detector_.positions_m,
        look_directions=-detector_.orientations, alpha=kernel.acceptance()["alpha"],
        first_scale=np.ones(1), second_scale=np.zeros(1),
        out_scale=np.asarray(detector_.effective_area_m2, float)[None, :],
        frequencies=slice(0, 1))[0].real for band, item in zip(fold.bands, points))
    np.testing.assert_allclose(predicted, point, rtol=3e-4)
    # the same point through the directional tables, without the store
    direct = 0.0
    for band, item in zip(fold.bands, points):
        cache = kernel.directional_cache_for(float(kernel.wavelength.wavelength_nm[band]))
        table = PreparedDirectionalKernel.from_cache(cache, degree=int(kernel.config.source_degree),
                                                     frequency_indices=[0])
        direct = direct + np.asarray(detector_.effective_area_m2, float) * table.apply(
            item, detector_.positions_m, -detector_.orientations, kernel.acceptance()["alpha"],
            source_omega_per_ns=np.zeros(1), ge2_only=True)[0, :, 1].real
    np.testing.assert_allclose(direct, point, rtol=1e-6)


def test_thread_budget_is_one_thread_per_block_of_elements_and_is_restored():
    import numba
    before = numba.get_num_threads()
    with ge2._numba_threads_for(ge2.ELEMENTS_PER_THREAD * 3):
        assert numba.get_num_threads() == min(before, 3)
    assert numba.get_num_threads() == before
    with pytest.raises(RuntimeError):
        with ge2._numba_threads_for(0):
            assert numba.get_num_threads() == 1
            raise RuntimeError
    assert numba.get_num_threads() == before


def test_collapse_of_vanishing_channels_takes_the_plain_mean_of_the_points(kernel):
    steps = replace(lh.CherenkovTrack([12.0, 3.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(
        step_m=0.5), cone_model="spectral")
    fold = BandFold.of(kernel, rank=1)
    source = node_sources(kernel, steps, basis=lh.ShowerBasis(), fold=fold, omega_per_ns=np.zeros(1),
                          frame=AxisFrame.of(steps.field(0)))[0]
    dark = replace(source, z_m=np.array([0.0, 1.0]), transverse_m=np.zeros((2, 2)),
                   channels=np.zeros_like(source.channels[:2]))
    reduced = collapse([dark], cell_m=4.0)[0]
    np.testing.assert_allclose(reduced.z_m, [0.5])


def test_one_band_of_a_folded_bundle_keeps_that_band_only():
    folded = {"omega": np.zeros(2), "coefficients": np.arange(3.0)[:, None],
              "absorption": np.array([1.0, 2.0, 3.0]), "speed": np.array([4.0, 5.0, 6.0])}
    one = ge2._one_band(folded, 1)
    np.testing.assert_array_equal(one["coefficients"], [[1.0]])
    np.testing.assert_array_equal(one["absorption"], [2.0])
    np.testing.assert_array_equal(one["speed"], [5.0])
    assert one["omega"] is folded["omega"]


def test_apply_folded_without_receivers_is_empty():
    folded = {"omega": np.zeros(4)}
    empty = apply_folded(folded, [], receivers_m=np.zeros((0, 3)), look_directions=np.zeros((0, 3)),
                         alpha=np.ones(1), area_m2=np.zeros(0), radial_window_m=(1.0, 10.0))
    assert empty.shape == (4, 0)


def exponential_pulses(tau_ns, omega):
    """Spectra 1/(1 - i omega tau) of unit pulses exp(-t/tau)/tau, one column per tau."""
    return 1.0 / (1.0 - 1j * omega[:, None] * np.asarray(tau_ns)[None, :])


def test_delayed_spectra_keep_every_charge_and_compute_the_bright_pairs():
    # three cells at two OMs; the pulse of cell g at OM d decays with tau[g, d]
    omega = np.linspace(0.0, 0.3, 7)
    shift = np.array([25.0, 60.0, 110.0])
    charge = np.array([[0.002, 0.004], [0.5, 0.003], [0.001, 0.005]])
    tau = np.array([[10.0, 20.0], [15.0, 12.0], [30.0, 16.0]])
    own = np.array([charge[g] * exponential_pulses(tau[g], omega) for g in range(3)])
    clock = np.exp(1j * omega[None, :] * shift[:, None])[:, :, None]
    asked = []

    def exact(g, oms):
        asked.append((g, oms.tolist()))
        return (own * clock)[g][:, oms]
    cells = delayed_spectra(charge, together=own.sum(axis=0), shift_ns=shift, omega_per_ns=omega,
                            exact_pe=0.01, exact=exact)
    # only the bright pair is computed by itself
    assert asked == [(1, [0])] and cells.exact.tolist() == [[False, False], [True, False], [False, False]]
    np.testing.assert_allclose(cells.spectra[1][:, 0], (own * clock)[1][:, 0], rtol=1e-12)
    # the charge of every cell, and the light of all cells on their own clocks, are kept
    np.testing.assert_allclose(cells.spectra[:, 0].real, charge, rtol=1e-12)
    np.testing.assert_allclose((cells.spectra * np.conj(clock)).sum(axis=0), own.sum(axis=0), rtol=1e-12)
    # with a zero limit every pair is computed
    every = delayed_spectra(charge, together=own.sum(axis=0), shift_ns=shift, omega_per_ns=omega,
                            exact_pe=0.0, exact=exact)
    assert every.exact.all()
    np.testing.assert_allclose(every.spectra, own * clock, rtol=1e-12)


def test_delayed_spectra_of_an_om_without_dim_light_are_computed():
    # rounding may leave a cell a charge of zero or below: no common shape exists there
    omega = np.linspace(0.0, 0.3, 4)
    cells = delayed_spectra(np.array([[0.0], [-1e-9]]), together=np.zeros((4, 1), complex), shift_ns=np.zeros(2),
                            omega_per_ns=omega, exact_pe=0.01, exact=lambda g, oms: np.zeros((4, len(oms)), complex))
    assert cells.exact.all() and not cells.spectra.any()
