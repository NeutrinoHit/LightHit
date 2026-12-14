"""Prompt orders: the order-1 reference, order 1 in y = tan(chi/2), the settings and the selection of the OMs.

The kernels and helpers here are shared by the first-entry prompt tests
(``test_receiver_prompt.py``); measured G4/BGVD accuracy is in docs/accuracy.md.
"""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit.medium import Medium
from lighthit.prompt import PromptConfig
from lighthit.prompt_reference import (pencil_geometry, pencil_order1_bins,
                                       pencil_order1_monte_carlo)
from lighthit.receiver_vertex import ReceiverVertexConfig
from lighthit.single import single_bins, single_spectrum

pytest.importorskip("numba")

BGVD_LIKE_ALPHA = np.array([4.70363, 2.14654, 0.33227, -0.03527])
ISOTROPIC_ALPHA = np.array([4 * np.pi])
GLASS = lh.SphereSurface(0.216)
SMALL_VERTEX = ReceiverVertexConfig(angular_pairs=8, radial_nodes=32,
                                    return_angle_nodes=8, return_path_nodes=16)


def cubic_acceptance(x):
    x = np.asarray(x, float)
    return 0.3082 + 0.54192 * x + 0.19831 * x ** 2 - 0.04912 * x ** 3


def spectral_medium(scattering=(0.03, 0.02)):
    return lh.SpectralMedium([350., 610.], [0.08, 0.05], list(scattering),
                             [1.35, 1.335], [1.40, 1.35], g=0.9,
                             provenance="prompt test medium")


def detector(count=12, seed=0, acceptance=cubic_acceptance):
    rng = np.random.default_rng(seed)
    positions = rng.uniform(-40, 40, size=(count, 3))
    positions[:, 0] += 12.0
    return lh.DetectorArray(positions, rng.normal(size=(count, 3)), 0.05,
                            acceptance,
                            lambda w: 0.25 * np.ones_like(np.asarray(w, float)),
                            receiver_surface=GLASS)


def config(tmp_path, **changes):
    base = dict(wavelength_nodes=2, omega_per_ns=np.linspace(0., 1.2, 81),
                relative_time_edges_ns=np.arange(-20., 300., 5.),
                scattering_degree=6, source_degree=6, azimuthal_degree=2,
                cell_m=0.5, k_max_per_m=2., k_panel_per_m=0.1, k_order=6,
                radial_range_m=(1., 200.), radial_nodes=24, threshold_pe=0.0,
                cache_directory=tmp_path, receiver_vertex=SMALL_VERTEX)
    base.update(changes)
    return lh.KernelConfig(**base)


def track():
    return lh.CherenkovTrack.centered([12., 3., 0.], [0.3, 0.2, 0.93], 40., beta=1.0)


def shower():
    return lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=20., elements=48, seed=3)


# ------------------------------------------------------- order-1 reference

def test_reference_formula_is_the_single_py_directed_limit():
    medium = Medium(absorption_per_m=0.05, scattering_per_m=0.03, g=0.9, group_index=1.37, wavelength_nm=450.)
    edges = np.arange(-10., 200., 5.)
    for radius, cosine in ((20., 0.3), (15., 0.98), (30., -0.5)):
        theta = np.arccos(cosine)
        charge, bins = pencil_order1_bins(
            r=radius, theta=theta, c1=0.0, c3=0.0, medium=medium, alpha=ISOTROPIC_ALPHA, relative_edges_ns=edges,
            time_origin_ns=radius / medium.speed_m_per_ns)
        reference = single_bins(edges_ns=edges + radius / medium.speed_m_per_ns, radius_m=radius,
                                cosine=cosine, medium=medium, backend="numpy")
        spectrum = single_spectrum(omega_per_ns=np.array([0.]), radius_m=radius, cosine=cosine, medium=medium,
                                   backend="numpy").spectrum
        assert charge == pytest.approx(spectrum[0].real, rel=1e-9)
        np.testing.assert_allclose(bins, reference, rtol=1e-8, atol=1e-12 * charge)


@pytest.mark.parametrize("direction, message", [([0, 0, 1], "exactly at the module"),
                                                ([0, 0, -1], "exactly away from the module")])
def test_aimed_pencil_message_names_its_side(direction, message):
    """theta = 0 and theta = pi are refused with different reasons."""
    with pytest.raises(ValueError, match=message):
        pencil_geometry(position_m=[0, 0, 0], direction=direction, receiver_m=[0, 0, 5.], look=[0, 0, 1])


def test_reference_directional_acceptance_against_monte_carlo():
    medium = Medium(absorption_per_m=0.05, scattering_per_m=0.03, g=0.9, group_index=1.37, wavelength_nm=450.)
    receiver, direction, look = [14., -6., 9.], [0.2, 0.3, 0.93], [0.1, -0.8, 0.59]
    r, theta, c1, c3, _ = pencil_geometry(position_m=[0, 0, 0], direction=direction, receiver_m=receiver,
                                          look=look)
    charge, _ = pencil_order1_bins(r=r, theta=theta, c1=c1, c3=c3, medium=medium, alpha=BGVD_LIKE_ALPHA,
                                   relative_edges_ns=np.array([0., 1.]))
    mean, error = pencil_order1_monte_carlo(position_m=[0, 0, 0], direction=direction, receiver_m=receiver,
                                            look=look, medium=medium, alpha=BGVD_LIKE_ALPHA,
                                            samples=400_000, seed=4)
    assert abs(charge - mean) < 4 * error


# ------------------------------------------------------- public semantics

@pytest.mark.parametrize("field,value", [
    ("max_a_breaks", 2), ("max_a_breaks", 3.5),
    ("screen_refine_factor", 0), ("screen_refine_factor", 1.5),
    ("screen_refine_factor", True),
    ("screen_pixel_face", 0), ("screen_pixel_face", 1.5),
    ("screen_ring_nodes", 0), ("screen_ring_nodes", 1.5),
    ("screen_cell_m", 0), ("screen_cell_m", np.inf),
    ("screen_margin", 0.9), ("screen_margin", np.nan),
    ("batch_charge_tolerance_pe", -1), ("batch_charge_tolerance_pe", np.inf),
    ("batch_charge_tolerance_pe", np.nan),
    ("min_distance_m", -1), ("min_distance_m", np.inf),
    ("max_distance_m", 0), ("max_distance_m", np.inf),
])
def test_prompt_config_rejects_invalid_controls(field, value):
    with pytest.raises(ValueError, match=field):
        PromptConfig(**{field: value})


def test_prompt_requires_numba_before_preparing_source(tmp_path, monkeypatch):
    from lighthit import prompt

    kernel = lh.TransportKernel(spectral_medium(), detector(), config(tmp_path))
    monkeypatch.setattr(prompt, "find_spec", lambda name: None)
    with pytest.raises(ImportError, match=r"transport_prompt.*lighthit\[accelerate\]"):
        kernel.transport_prompt(track())



def test_oms_beyond_max_distance_with_light_are_computed_up_to_the_reach_of_the_tables(tmp_path, prompt_glass):
    # with T = 0 the estimate of every OM beyond max_distance_m reaches the
    # threshold; the grouped algorithm reads the glass tables up to 200 m, so
    # the OMs between 20 m and 200 m are computed (extended), and order 1
    # reaches them
    from lighthit import prompt
    kernel = lh.TransportKernel(spectral_medium(), detector(), config(
        tmp_path, first_entry_tables=prompt_glass, radial_range_m=(1., 20.)))
    settings = PromptConfig(element_method="grouped")
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    prepared = prompt.prepare_source(kernel, shower(), settings, tables=tables, positions_m=oms.positions_m)
    selection = prompt.select_oms(kernel, prepared, settings, tables=tables, oms=oms)
    beyond = selection.distance_m > 20.
    assert np.any(beyond) and np.all(selection.distance_m < 200.)
    np.testing.assert_array_equal(selection.extended, beyond)
    assert np.all(selection.computed)
    response = kernel.transport_prompt(shower(), settings)
    assert response.metadata["computed_beyond_max_distance"] == int(beyond.sum())
    assert np.all(response.charge_orders_pe[beyond, 1] > 0)
    # the segment algorithm and an explicit max_distance_m do not reach beyond it
    for refused in (PromptConfig(element_method="segment"), replace(settings, max_distance_m=20.)):
        with pytest.raises(ValueError, match="increase max_distance_m"):
            kernel.transport_prompt(shower(), refused)


# ------------------------------------------------- order 1 in y = tan(chi/2)

def integral_in_y(*, r_m, theta, medium, look_along=0.0, look_across=0.0, polynomial=(1.0,)):
    """The integral of prompt.order1_integrand from tan(theta/2) to infinity."""
    from scipy.integrate import quad

    from lighthit.prompt import order1_integrand

    def integrand(y):
        return float(order1_integrand(np.array([y]), r_m=r_m, theta=theta, medium=medium,
                                      look_along=look_along, look_across=look_across,
                                      polynomial=polynomial)[0])

    start = np.tan(theta / 2)
    near = quad(integrand, start, start + 1.0, epsabs=0, epsrel=1e-11, limit=400)[0]
    return near + quad(integrand, start + 1.0, np.inf, epsabs=0, epsrel=1e-11, limit=400)[0]


@pytest.mark.parametrize("r_m,theta", [(20.0, 0.3), (15.0, 1.2), (30.0, 2.6)])
def test_order1_in_y_is_the_directed_single_scattering_fluence(r_m, theta):
    # both integrate the same fluence to 1e-11; measured within 3e-15
    medium = Medium(absorption_per_m=0.05, scattering_per_m=0.03, g=0.9, group_index=1.37, wavelength_nm=450.)
    spectrum = single_spectrum(omega_per_ns=np.array([0.]), radius_m=r_m, cosine=np.cos(theta), medium=medium,
                               backend="numpy").spectrum
    assert integral_in_y(r_m=r_m, theta=theta, medium=medium) == pytest.approx(spectrum[0].real, rel=1e-12)


def test_order1_in_y_with_acceptance_is_the_reference_in_chi():
    from lighthit.prompt import acceptance_polynomial
    medium = Medium(absorption_per_m=0.05, scattering_per_m=0.03, g=0.9, group_index=1.37, wavelength_nm=450.)
    r, theta, c1, c3, _ = pencil_geometry(position_m=[0, 0, 0], direction=[0.2, 0.3, 0.93],
                                          receiver_m=[14., -6., 9.], look=[0.1, -0.8, 0.59])
    charge, _ = pencil_order1_bins(r=r, theta=theta, c1=c1, c3=c3, medium=medium, alpha=BGVD_LIKE_ALPHA,
                                   relative_edges_ns=np.array([0., 1.]))
    value = integral_in_y(r_m=r, theta=theta, medium=medium, look_along=c1, look_across=c3,
                          polynomial=acceptance_polynomial(BGVD_LIKE_ALPHA))
    # the reference integrates in chi to 1e-10, this in y to 1e-11; measured within 6e-16
    assert value == pytest.approx(charge, rel=1e-12)


def test_acceptance_polynomial_is_the_legendre_series():
    from lighthit.prompt import acceptance_polynomial
    x = np.linspace(-1, 1, 11)
    series = np.polynomial.legendre.legval(
        x, BGVD_LIKE_ALPHA * (2 * np.arange(4) + 1) / (4 * np.pi))
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(x, acceptance_polynomial(BGVD_LIKE_ALPHA)),
                               series, rtol=0, atol=1e-15)


# --------------------------------------------- order 1 of a point element

@pytest.fixture(scope="module")
def point_kernel(tmp_path_factory):
    """Three OMs with a glass of 1 cm, 2.2-2.5 m from a point element, and their tables.

    R/r < 0.005, so the light entering the glass is the fluence at the OM
    centre times pi R^2 (tests/test_order1.py); 129 angular nodes as there.
    """
    from lighthit.examples.glass_tables import build_first_entry_tables
    from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
    from lighthit.receiver_geometry import ReceiverGeometryConfig
    root = tmp_path_factory.mktemp("point-glass")
    radius_m = 0.01
    oms = replace(detector(count=3), positions_m=np.array([[0., 0., 2.5], [2., 0., 1.], [-1.5, 0.5, -1.8]]),
                  orientations=np.array([[0., 0., 1.], [-1., 0., 0.], [0., 0., -1.]]),
                  receiver_surface=lh.SphereSurface(radius_m), effective_area_m2=np.full(3, np.pi * radius_m ** 2))
    # the front of the first OM lies in the middle of a bin: the glass is entered R/v = 0.05 ns early
    kernel = lh.TransportKernel(spectral_medium(), oms, config(root / "cache", first_entry_tables=root,
                                                               relative_time_edges_ns=np.arange(-4.5, 60., 1.)))
    build_first_entry_tables(
        kernel, root, np.geomspace(1.5, 4.0, 8),
        atlas=FirstEntryAtlasConfig(hit_nodes=9, miss_nodes=129, time_nodes=129, path_nodes=64),
        geometry=ReceiverGeometryConfig(hit_nodes=9, miss_nodes=129, path_grid_nodes=129, path_nodes=64))
    return kernel


POINT_LENGTH_M = 0.02


def point_element():
    """One frozen-cone element of 2 cm, one photon nm in each field, at the origin."""
    direction = np.array([[0.3, 0., 0.954]]) / np.linalg.norm([0.3, 0., 0.954])
    return lh.SpectralLightElements(
        start_m=np.array([[0., 0., -POINT_LENGTH_M / 2]]), direction=direction,
        length_m=np.array([POINT_LENGTH_M]), coefficient0=np.array([1.0]), coefficient2=np.array([-1.0]),
        beta=np.array([1.0]), start_ns=np.array([0.]), end_ns=np.array([POINT_LENGTH_M / 0.299792458]),
        row_index=np.array([0]), uid=np.array([0]), cone_model="frozen")


def ring_reference(kernel, element, om, *, relative_edges_ns, time_origin_ns, phi_nodes):
    r"""Order 1 of the element as a point ring at its middle, :math:`A \sum_b (c_0 s_{0,b} + c_2 s_{2,b}) N_{1,b}`."""
    from lighthit.prompt import spectral_tables
    from lighthit.prompt_reference import ring_order1_bins
    tables = spectral_tables(kernel)
    middle = element.start_m[0] + 0.5 * POINT_LENGTH_M * element.direction[0]
    charge, bins = 0.0, 0.0
    for band, wavelength in enumerate(tables["wavelength_nm"]):
        photons = (element.coefficient0[0] * tables["s0w"][band] + element.coefficient2[0] * tables["s2w"][band])
        band_charge, band_bins = ring_order1_bins(
            position_m=middle, axis=element.direction[0], cone_cosine=1 / element.reference_phase_index,
            receiver_m=kernel.detector.positions_m[om], look=-kernel.detector.orientations[om],
            medium=kernel.medium.band(float(wavelength)), alpha=kernel.acceptance()["alpha"],
            relative_edges_ns=relative_edges_ns, emission_time_ns=0.5 * float(element.end_ns[0]),
            time_origin_ns=time_origin_ns, phi_nodes=phi_nodes)
        charge = charge + photons * band_charge
        bins = bins + photons * band_bins
    area = kernel.detector.effective_area_m2[om]
    return area * charge, area * bins


@pytest.mark.parametrize("algorithm", ["segment", "grouped"])
def test_order1_of_a_point_element_is_the_ring_reference(point_kernel, algorithm):
    # measured: charge within 0.6 % of the reference at all three OMs for both
    # algorithms, bins of the second OM within 2.1 % (segment) and 1.4 %
    # (grouped) in L1; the bounds are about twice that. The reference is the
    # ring of a point at the middle of the element, read at the OM centre;
    # the routes read the tables of the glass, interpolated between 129
    # angular nodes, for an element of 2 cm and a glass of 1 cm. With 65
    # nodes the charge differs by up to 2.3 %: the difference is the angular
    # interpolation of the tables (docs/order1.md, "Checks").
    element = point_element()
    response = point_kernel.transport_prompt(element, PromptConfig(element_method=algorithm),
                                             compute_bins_for_all=True)
    assert response.metadata["prompt_algorithm"] == algorithm
    for om in range(3):
        charge, _ = ring_reference(point_kernel, element, om, relative_edges_ns=np.array([0., 1.]),
                                   time_origin_ns=0.0, phi_nodes=256)
        assert response.charge_orders_pe[om, 1] == pytest.approx(charge, rel=0.012)
    edges = point_kernel.config.relative_time_edges_ns
    charge, bins = ring_reference(point_kernel, element, 1, relative_edges_ns=edges,
                                  time_origin_ns=response.time_origin_ns[1], phi_nodes=64)
    assert np.abs(response.bins_orders_pe[1, :, 1] - bins).sum() < 0.04 * bins.sum()


def test_clock_origins_of_elements_are_the_earliest_group_flight():
    from lighthit.direct_ring import example_kernel
    from lighthit.prompt import clock_origins

    kernel = example_kernel([[3.0, 0.0, 0.0]])
    track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, time_ns=7.0)
    elements = track.to_elements(step_m=1.0)
    positions_m = np.array([[3.0, 0.0, 0.0]])
    origins = clock_origins(kernel, elements, elements, positions_m=positions_m,
                            fastest_group_index=1.36)
    first_start_m = elements.start_m[np.argmin(elements.start_ns)]
    expected_ns = float(elements.start_ns.min()) + np.linalg.norm(positions_m[0] - first_start_m) * 1.36 / 0.299792458
    assert origins.description == "earliest element start and fastest group flight"
    assert origins.origins_ns[0] == pytest.approx(expected_ns, rel=1e-12)


def test_clock_origins_given_by_the_caller_must_be_finite_per_om():
    from lighthit.direct_ring import example_kernel
    from lighthit.prompt import clock_origins

    kernel = example_kernel([[3.0, 0.0, 0.0]])
    track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
    with pytest.raises(ValueError, match="one value per OM"):
        clock_origins(kernel, track, track.to_elements(step_m=1.0), positions_m=np.zeros((1, 3)),
                      fastest_group_index=1.36, time_origin_ns=np.array([0.0, 1.0]))


def test_near_threshold_is_off_without_tolerance_or_threshold():
    from lighthit.direct_ring import example_kernel
    from lighthit.prompt import PromptOMs, near_threshold

    oms = PromptOMs.of(example_kernel([[3.0, 0.0, 0.0]]))
    charge = np.array([[4.0, 0.9]])
    tolerance = PromptConfig(batch_charge_tolerance_pe=0.2)
    assert near_threshold(charge, replace(oms, threshold_pe=5.0), tolerance)
    assert not near_threshold(charge, replace(oms, threshold_pe=5.0), PromptConfig())
    assert not near_threshold(charge, replace(oms, threshold_pe=0.0), tolerance)
    assert not near_threshold(charge, replace(oms, threshold_pe=6.0), tolerance)


@pytest.mark.parametrize("threshold_pe", [0.01, 0.1])
def test_frozen_screen_without_extra_charge_leaves_no_active_om_at_the_screen(threshold_pe):
    # an OM left at the screen has q_0 + m max(q~_1, 0) < T with m >= 1, so q_0 + q~_1 < T:
    # it cannot be active, and the check of step 7 is not needed without selection_extra_charge
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.prompt import transport_prompt
    from lighthit.receiver_segment import FULL_LEVEL
    example = example_glass_kernel([[3., 0., 0.], [0., 25., -10.], [0., 12., -4.], [6., 6., 6.],
                                    [-8., 2., 15.], [2., -18., 3.]])
    kernel = lh.TransportKernel(medium=example.medium, detector=example.detector,
                                config=replace(example.config, threshold_pe=threshold_pe))
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [0., 0., 1.], 0.),
                                         charged_track_length_m=5., elements=400, seed=5)
    response = transport_prompt(kernel, shower, PromptConfig())
    level = np.asarray(response.metadata["order1_level"])
    assert np.any(level < FULL_LEVEL)  # the screen left some OMs
    assert np.all(level[response.active] == FULL_LEVEL)


@pytest.mark.parametrize("sine", [1e-6, 1e-11, 1e-13, 2e-14])
def test_pencil_aimed_almost_away_matches_the_backward_limit(sine):
    # at theta = pi every scattering turns the photon back: chi = pi, rho = r + l, S = r + 2 l
    from scipy.integrate import quad
    from lighthit.single import hg_phase
    medium = Medium(absorption_per_m=0.02, scattering_per_m=0.03, g=0.9, group_index=1.36)
    r = 5.0
    backward = (medium.scattering_per_m * float(hg_phase(-1.0, medium.g))
                * quad(lambda l: np.exp(-medium.extinction_per_m * (r + 2 * l)) / (r + l) ** 2,
                       0, np.inf, epsrel=1e-12)[0])
    theta = np.pi - np.arcsin(sine)
    charge, bins = pencil_order1_bins(r, theta, 0.0, 1.0, medium, [4 * np.pi], [0.0, 1e5])
    assert charge == pytest.approx(backward, rel=1e-8)
    assert bins[0] == pytest.approx(charge, rel=1e-8)
