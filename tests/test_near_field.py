"""Order >=2 of source points closer than the radial minimum (near-field clamp)."""
from types import SimpleNamespace
import warnings

import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh
from lighthit import near_field
from lighthit.muon.track_ge2_primitive import cone_point_evaluator


def _bundle(bands=1, omega=(0., .3, .6), seed=3):
    rng = np.random.default_rng(seed)
    shape = (bands, 2, 3, 3, 4, len(omega))
    coefficients = (rng.normal(size=shape) + 1j * rng.normal(size=shape)).astype(np.complex64)
    return dict(degree=2, acceptance_degree=1, omega=np.asarray(omega),
                pair_lambda=np.array([0, 1, 1]), pair_mu=np.array([0, 0, 1]),
                log_r=np.log([3., 20., 300.]), coefficients=coefficients,
                absorption=np.full(bands, .03), speed=np.full(bands, .22), phase="flight")


def _evaluator(bundle, impact, look, near):
    return cone_point_evaluator(
        bundle, impact_m=impact, look=look, alpha=np.array([4 * np.pi, 1.]),
        wavelength_nm=np.array([480.]), wavelength_weight_nm=np.ones(1),
        phase_index=np.array([1.35]), efficiency=np.ones(1), effective_area_m2=.05,
        backend="fused-looks", near_field=near)


def test_clamp_takes_the_amplitude_at_the_radial_minimum_along_the_same_direction():
    bundle = _bundle()
    look = np.array([.3, .4, np.sqrt(1 - .25)])
    impact, u = .6, np.array([-1.2, .8])
    radius = np.hypot(impact, u)
    near = _evaluator(bundle, impact, look, True)(u)
    # The same directions at 3 m: scale the points along their rays.
    at = 3 * (1 + 1e-9)          # just inside the tables
    outer = np.array([_evaluator(bundle, impact * at / r, look, False)(np.array([x * at / r]))[0]
                      for x, r in zip(u, radius)])
    # Only the flight phase keeps the actual distance.
    phase = np.exp(1j * bundle["omega"][None, :] * (radius[:, None] - at) / .22)
    np.testing.assert_allclose(near, outer * phase, rtol=1e-7)


def test_without_near_field_points_inside_the_radial_minimum_raise():
    with pytest.raises(ValueError, match="radial minimum"):
        _evaluator(_bundle(), .6, np.array([0., 0., 1.]), False)(np.array([-1.]))


def test_near_portions_are_the_parts_of_elements_inside_the_radius():
    source = lh.SpectralLightElements(
        np.array([[0., 0., -10.], [0., 0., 0.], [50., 0., 0.]]), np.tile([0., 0., 1.], (3, 1)),
        np.array([20., 1., 1.]), np.ones(3), -np.ones(3), np.ones(3), np.zeros(3), np.ones(3),
        np.arange(3), np.zeros(3, int), cone_model="spectral")
    portions = near_field.near_portions(np.array([[1., 0., 0.], [0., 0., 100.]]), source, 3.)
    assert list(portions) == [0]
    (first, s0, s1), (second, t0, t1) = sorted(portions[0])
    half = np.sqrt(9 - 1)
    assert first == 0 and (s0, s1) == pytest.approx((10 - half, 10 + half))
    assert second == 1 and (t0, t1) == pytest.approx((0., 1.))


def _fake_response(n=3, bins=4, omega=(0., .3, .6)):
    from lighthit.transport import HybridTransportResponse
    omega = np.asarray(omega)
    return HybridTransportResponse(
        None, omega, np.linspace(0., 16., bins + 1), np.zeros((len(omega), n), complex),
        np.zeros((n, bins, 3)), np.ones((n, 3)), np.array([5., 6., 7.]),
        np.array([True, False, True]), "test", {"fine_charge_mask": [True, True, False]})


def test_added_near_field_is_recorded_warned_and_kept_to_computed_oms(monkeypatch):
    omega = np.array([0., .3, .6])
    spectrum = np.zeros((3, 3), complex)
    spectrum[:, :] = np.exp(1j * omega * 10.)[:, None] * np.array([.2, .3, .4])
    fake = near_field.NearFieldGe2(np.array([0, 1, 2]), np.array([.2, .3, .4]), spectrum,
                                   dict(radius_m=3., charge_pe=[.2, .3, .4]))
    monkeypatch.setattr(near_field, "near_field_ge2", lambda *a, **k: fake)
    kernel = SimpleNamespace(config=SimpleNamespace(readout_omega_per_ns=None),
                             detector=SimpleNamespace(identifiers={"uid": [11, 12, 13]}))
    response = _fake_response()
    with pytest.warns(RuntimeWarning, match=r"uid \[11, 12, 13\]"):
        near_field.add_near_field(response, kernel, None, dict(omega=omega), label="muon")
    # OM 2 has only a coarse charge (fine_charge_mask): nothing is added there.
    np.testing.assert_allclose(response.charge_components_pe[:, 2], [1.2, 1.3, 1.])
    np.testing.assert_allclose(response.charge_components_pe[:, :2], 1.)
    # Bins only for the active OM 0; the stored spectrum is on the absolute clock.
    assert np.any(response.components_pe[0, :, 2]) and not np.any(response.components_pe[1:, :, 2])
    np.testing.assert_allclose(response.spectrum_ge2_pe[:, 1],
                               .3 * np.exp(1j * omega * (10. + 6.)))
    record, = response.metadata["near_field"]
    assert record["label"] == "muon" and record["charge_added_oms"] == [0, 1]
    assert record["bins_added_oms"] == [0]


def test_no_near_point_leaves_the_response_unchanged(monkeypatch):
    fake = near_field.NearFieldGe2(np.zeros(0, int), np.zeros(3), np.zeros((3, 3), complex), {})
    monkeypatch.setattr(near_field, "near_field_ge2", lambda *a, **k: fake)
    response = _fake_response()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        near_field.add_near_field(response, None, None, dict(omega=np.array([0., .3, .6])))
    assert "near_field" not in response.metadata
    np.testing.assert_array_equal(response.charge_components_pe, 1.)


def _kernel_and_bundle():
    medium = lh.SpectralMedium([350., 610.], [.05, .05], [.03, .03], [1.35, 1.35], [1.4, 1.4])
    def efficiency(w):
        return np.ones_like(w) * .2
    detector = lh.DetectorArray([[1., 0., 0.]], [[0., 0., -1.]], .05,
                                lambda x: np.ones_like(x), efficiency)
    kernel = lh.TransportKernel(medium, detector, lh.KernelConfig(omega_per_ns=np.linspace(0, .6, 3)))
    bands = len(kernel.wavelength.wavelength_nm)
    bundle = _bundle(bands)
    bundle["absorption"] = kernel.medium.sample(kernel.wavelength.wavelength_nm)["absorption_per_m"]
    return kernel, bundle


def _track(length, start_z=-2., start_ns=0.):
    return lh.SpectralLightElements(
        np.array([[0., 0., start_z]]), np.array([[0., 0., 1.]]), np.array([length]),
        np.array([1e4 * length]), np.array([-1e4 * length]), np.ones(1),
        np.array([start_ns]), np.array([start_ns + length / .299792458]),
        np.zeros(1, int), np.zeros(1, int), cone_model="spectral")


def test_near_field_is_additive_over_element_splits_and_follows_the_clock():
    kernel, bundle = _kernel_and_bundle()
    whole = near_field.near_field_ge2(kernel, _track(4.), bundle, time_origin_ns=np.zeros(1))
    assert whole.oms.tolist() == [0] and whole.charge_pe[0] != 0
    # The second half starts 2 m later on the same clock.
    second = near_field.near_field_ge2(kernel, _track(2., 0., 2 / .299792458), bundle,
                                       time_origin_ns=np.zeros(1)).spectrum_pe
    first = near_field.near_field_ge2(kernel, _track(2., -2.), bundle,
                                      time_origin_ns=np.zeros(1)).spectrum_pe
    np.testing.assert_allclose(first + second, whole.spectrum_pe, rtol=1e-9)
    shifted = near_field.near_field_ge2(kernel, _track(4.), bundle, time_origin_ns=np.array([7.]))
    np.testing.assert_allclose(shifted.spectrum_pe,
                               whole.spectrum_pe * np.exp(-1j * bundle["omega"][:, None] * 7.),
                               rtol=1e-12)


def test_batched_portions_equal_one_evaluator_per_element():
    from lighthit.muon.track_ge2_primitive import cone_point_evaluator
    kernel, bundle = _kernel_and_bundle()
    rng = np.random.default_rng(3)
    count = 7
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(.05, 1.5, count)
    start = np.array([1., 0., 0.]) + rng.uniform(-1.5, 1.5, (count, 3)) - .5 * length[:, None] * direction
    beta = rng.uniform(.8, 1., count)
    source = lh.SpectralLightElements(start, direction, length, 1e4 * length, -1e4 * length / beta ** 2,
                                      beta, np.zeros(count), length / (beta * .299792458),
                                      np.zeros(count, int), np.zeros(count, int), cone_model="spectral")
    got = near_field.near_field_ge2(kernel, source, bundle, time_origin_ns=np.array([-3.]))
    # the former loop: one evaluator per element portion
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    nodes, weights = np.polynomial.legendre.leggauss(6)
    omega = np.asarray(bundle["omega"], float)
    expected = np.zeros(len(omega), complex)
    position, normal = kernel.detector.positions_m[0], kernel.detector.orientations[0]
    for _, index, s0, s1 in [(0, *p) for p in near_field.near_portions(kernel.detector.positions_m, source, 3.).get(0, [])]:
        axis = source.direction[index]
        delta = position - source.start_m[index]
        z = float(delta @ axis)
        radial = delta - z * axis
        rho = float(np.linalg.norm(radial))
        ex = radial / rho
        ey = np.cross(axis, ex)
        look = -np.array([normal @ ex, normal @ ey, normal @ axis])
        harmonics = near_field._harmonics(source, index, wave.wavelength_nm, sample["phase_index"],
                                          int(bundle["degree"]))[0]
        n = max(1, int(np.ceil((s1 - s0) / .05)))
        edges = np.linspace(z - s1, z - s0, n + 1)
        half = np.diff(edges) / 2
        u = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
        w = (half[:, None] * weights).ravel()
        values = cone_point_evaluator(
            bundle, impact_m=rho, look=look, beta=float(beta[index]), alpha=kernel.acceptance()["alpha"],
            wavelength_nm=wave.wavelength_nm, wavelength_weight_nm=wave.weight_nm,
            phase_index=sample["phase_index"], efficiency=kernel.detector.spectral_weight(wave.wavelength_nm),
            effective_area_m2=float(kernel.detector.effective_area_m2[0]), backend="fused-looks",
            source_harmonics=harmonics, near_field=True)(u)
        clock = float(source.end_ns[index] - source.start_ns[index]) / length[index]
        closest = z * clock + 3.
        expected += source.coefficient0[index] / length[index] * np.exp(1j * omega * closest) * (
            (w[:, None] * values * np.exp(-1j * u[:, None] * clock * omega)).sum(0))
    assert got.metadata["elements"] >= 3
    np.testing.assert_allclose(got.spectrum_pe[:, 0], expected, rtol=1e-11, atol=1e-14 * np.abs(expected).max())


def test_clamp_error_bound_vanishes_at_radial_minimum():
    """At r = R the two radial evaluations coincide, including the phase at every frequency."""
    bundle = _bundle()
    radius_m = np.exp(bundle["log_r"][0])
    look = np.array([0., 0., 1.])
    point_m = np.zeros(1)
    exact = _evaluator(bundle, radius_m, look, False)(point_m)
    clamped = _evaluator(bundle, radius_m, look, True)(point_m)
    assert np.any(abs(exact) > 0)
    np.testing.assert_array_equal(clamped, exact)
    assert not near_field.near_portions(np.array([[radius_m, 0., 0.]]), _track(4.), radius_m)


def _step_source(beta=1., c0=1., c2=-1., cone_model="spectral"):
    return SimpleNamespace(beta=[beta], coefficient0=[c0], coefficient2=[c2], cone_model=cone_model,
                           reference_phase_index=1.36)


def test_cone_harmonics_are_frank_tamm_times_legendre_and_close_below_threshold():
    from scipy.special import eval_legendre
    wavelength, phase = np.array([400., 500.]), np.array([1.34, 1.30])
    beta, c0, c2 = .9, 2., -2. / .9 ** 2
    h = near_field._harmonics(_step_source(beta, c0, c2), 0, wavelength, phase, degree=3)[0]
    ell = np.arange(4)
    for band in range(2):
        yield_ = (1 + c2 / c0 / phase[band] ** 2) / wavelength[band] ** 2
        expected = np.sqrt((2 * ell + 1) / (4 * np.pi)) * eval_legendre(ell, 1 / (beta * phase[band])) * yield_
        np.testing.assert_allclose(h[band], expected, rtol=1e-14)
    # beta n <= 1: no cone, no light
    assert not np.any(near_field._harmonics(_step_source(.7), 0, wavelength, phase, 2))
    # c0 = 0: no division by zero; the ratio c2/c0 is taken as 0, the harmonics are those of c2 = 0
    with np.errstate(all="raise"):
        dark = near_field._harmonics(_step_source(c0=0., c2=0.), 0, wavelength, phase, 2)
    np.testing.assert_array_equal(dark, near_field._harmonics(_step_source(c0=1., c2=0.), 0, wavelength, phase, 2))


def test_frozen_cone_uses_the_reference_index_in_both_factors():
    frozen = near_field._harmonics(_step_source(cone_model="frozen"), 0, np.array([400.]), np.array([1.5]), 1)
    reference = near_field._harmonics(_step_source(), 0, np.array([400.]), np.array([1.36]), 1)
    np.testing.assert_array_equal(frozen, reference)


def test_portions_are_clipped_to_the_element_and_a_grazing_line_has_none():
    source = lh.SpectralLightElements(
        np.array([[0., 0., 0.]]), np.array([[0., 0., 1.]]), np.array([4.]), np.ones(1), -np.ones(1),
        np.ones(1), np.zeros(1), np.ones(1), np.zeros(1, int), np.zeros(1, int), cone_model="spectral")
    near_end = near_field.near_portions(np.array([[0., 0., 3.5]]), source, 1.)[0][0]
    assert (near_end.start_m, near_end.end_m) == (2.5, 4.)
    assert not near_field.near_portions(np.array([[1., 0., 2.]]), source, 1.)


def test_the_frame_of_a_line_through_the_om_is_displaced_by_the_axial_limit():
    kernel, _ = _kernel_and_bundle()
    source = _track(4.)
    rows = near_field._Radiating(om=np.zeros(2, int), element=np.zeros(2, int), start_m=np.zeros(2),
                                 end_m=np.ones(2), harmonics=np.zeros((2, 1, 1)))
    detector = SimpleNamespace(positions_m=np.array([[0., 0., 1.]]), orientations=np.array([[0., 0., -1.]]))
    frame = near_field._frame(rows, source, detector)
    np.testing.assert_allclose(frame.z_m, 3.)
    np.testing.assert_allclose(frame.rho_m, near_field.RULE.axial_m)
    np.testing.assert_allclose(np.linalg.norm(frame.looks, axis=1), 1.)
    np.testing.assert_allclose(frame.looks, [[0., 0., 1.]] * 2, atol=1e-15)


def test_the_gauss_panels_integrate_a_polynomial_over_the_portion_exactly():
    rows = near_field._Radiating(om=np.zeros(1, int), element=np.zeros(1, int), start_m=np.array([.3]),
                                 end_m=np.array([1.1]), harmonics=np.zeros((1, 1, 1)))
    z_m = np.array([2.])
    nodes = near_field._nodes(rows, z_m, panel_m=.25, orders=np.array([4]))
    # 0.8 m in panels of at most 0.25 m: 4 panels of 4 nodes
    assert nodes.first.tolist() == [0, 16]
    u, w = nodes.u_m, nodes.weights_m
    # the integral of u^5 over u in [z - s1, z - s0]
    exact = ((z_m[0] - .3) ** 6 - (z_m[0] - 1.1) ** 6) / 6
    np.testing.assert_allclose((w * u ** 5).sum(), exact, rtol=1e-13)
    np.testing.assert_allclose(w.sum(), .8, rtol=1e-14)


def test_input_checks_name_the_problem():
    kernel, bundle = _kernel_and_bundle()
    with pytest.raises(ValueError, match="one finite time origin per OM"):
        near_field.near_field_ge2(kernel, _track(4.), bundle, time_origin_ns=np.zeros(2))
    with pytest.raises(ValueError, match="one finite time origin per OM"):
        near_field.near_field_ge2(kernel, _track(4.), bundle, time_origin_ns=np.array([np.nan]))
    short = dict(bundle, absorption=bundle["absorption"][:1])
    with pytest.raises(ValueError, match="do not match cache"):
        near_field.near_field_ge2(kernel, _track(4.), short, time_origin_ns=np.zeros(1))
    with pytest.raises(ValueError, match="orientations must be unit vectors"):
        near_field._frame(near_field._Radiating(np.zeros(1, int), np.zeros(1, int), np.zeros(1), np.ones(1),
                                                np.zeros((1, 1, 1))), _track(4.),
                          SimpleNamespace(positions_m=np.array([[1., 0., 0.]]),
                                          orientations=np.array([[0., 0., -2.]])))


def test_the_charge_is_the_real_part_of_the_spectrum_at_zero_frequency():
    kernel, bundle = _kernel_and_bundle()
    near = near_field.near_field_ge2(kernel, _track(4.), bundle, time_origin_ns=np.zeros(1))
    assert bundle["omega"][0] == 0.
    np.testing.assert_array_equal(near.charge_pe, near.spectrum_pe[0].real)


def test_points_of_many_lines_equal_the_evaluator_of_each_line():
    from lighthit.muon.track_ge2_primitive import cone_harmonics, cone_points
    bundle = dict(_bundle(), phase="unphased")
    rng = np.random.default_rng(11)
    impact, u = rng.uniform(3.1, 30., 40), rng.uniform(-60., 60., 40)
    impact[0], u[0] = 400., 0.          # beyond the tables: no light
    looks = rng.normal(size=(40, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    h = cone_harmonics(np.array([480.]), np.array([1.35]), beta=1., degree=2)
    got = cone_points(bundle, impact_m=impact, u_m=u, looks=looks, harmonics=np.repeat(h, 40, axis=0),
                      weight=.05, alpha=np.array([4 * np.pi, 1.]))
    assert not got[0].any()
    for i in range(1, 40):
        np.testing.assert_allclose(got[i], _evaluator(bundle, impact[i], looks[i], False)(u[i:i + 1])[0], rtol=1e-11)
    with pytest.raises(ValueError, match="radial minimum"):
        cone_points(bundle, impact_m=np.ones(1), u_m=np.zeros(1), looks=looks[:1], harmonics=h, weight=1.,
                    alpha=np.array([4 * np.pi, 1.]))


def test_short_steps_with_fewer_nodes_give_the_same_spectrum(monkeypatch):
    from dataclasses import replace
    kernel, bundle = _kernel_and_bundle()
    steps = [_track(length, z, z / .299792458) for length, z in ((.002, -.3), (.01, -.1), (.04, .2), (.5, .4))]
    short = [near_field.near_field_ge2(kernel, step, bundle, time_origin_ns=np.zeros(1)).spectrum_pe for step in steps]
    monkeypatch.setattr(near_field, "RULE", replace(near_field.RULE, node_error=0.))
    for step, spectrum in zip(steps, short):
        full = near_field.near_field_ge2(kernel, step, bundle, time_origin_ns=np.zeros(1)).spectrum_pe
        np.testing.assert_allclose(spectrum, full, rtol=2e-8)
