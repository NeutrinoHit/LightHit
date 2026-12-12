"""Prompt transport: the order-1 reference, the controls and the pencil compression.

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
from lighthit import _prompt_numba as kernels  # noqa: E402
from lighthit._prompt_screen import PENCIL_KEYS  # noqa: E402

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
    medium = Medium(0.05, 0.03, 0.9, 1.37, 450.)
    edges = np.arange(-10., 200., 5.)
    for radius, cosine in ((20., 0.3), (15., 0.98), (30., -0.5)):
        theta = np.arccos(cosine)
        charge, bins = pencil_order1_bins(
            radius, theta, 0.0, 0.0, medium, ISOTROPIC_ALPHA, edges,
            time_origin_ns=radius / medium.speed_m_per_ns)
        reference = single_bins(edges + radius / medium.speed_m_per_ns, radius,
                                cosine, medium, backend="numpy")
        spectrum, _ = single_spectrum(np.array([0.]), radius, cosine, medium,
                                      backend="numpy")
        assert charge == pytest.approx(spectrum[0].real, rel=1e-9)
        np.testing.assert_allclose(bins, reference, rtol=1e-8, atol=1e-12 * charge)


def test_reference_directional_acceptance_against_monte_carlo():
    medium = Medium(0.05, 0.03, 0.9, 1.37, 450.)
    receiver, direction, look = [14., -6., 9.], [0.2, 0.3, 0.93], [0.1, -0.8, 0.59]
    r, theta, c1, c3, _ = pencil_geometry([0, 0, 0], direction, receiver, look)
    charge, _ = pencil_order1_bins(r, theta, c1, c3, medium, BGVD_LIKE_ALPHA,
                                   np.array([0., 1.]))
    mean, error = pencil_order1_monte_carlo([0, 0, 0], direction, receiver, look,
                                            medium, BGVD_LIKE_ALPHA,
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


# ------------------------------------------------------ pencil compression


def test_compression_does_not_depend_on_its_cell_ranges(monkeypatch):
    from lighthit import prompt
    elements = lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=20., elements=400, seed=5).elements
    segments = prompt.Segments.of_elements(elements)
    settings = PromptConfig(pixel_face=16, ring_nodes=48)
    whole = prompt.compress(elements, cone_cosine=segments.cone_cosine, config=settings)
    # one cell per range at most: many ranges, run in parallel
    monkeypatch.setattr(prompt, "COMPRESS_RANGE_NODES", settings.ring_nodes)
    split = prompt.compress(elements, cone_cosine=segments.cone_cosine, config=settings)
    for name in PENCIL_KEYS:
        np.testing.assert_array_equal(split[name], whole[name])
    # a single table filled in element order gives the same pencils
    start = np.ascontiguousarray(elements.start_m, float)
    direction = np.ascontiguousarray(elements.direction, float)
    length = np.asarray(elements.length_m, float)
    ends = start + length[:, None] * direction
    origin = np.minimum(start.min(0), ends.min(0)) - settings.cell_m
    high = np.maximum(start.max(0), ends.max(0)) + settings.cell_m
    dims = np.ceil((high - origin) / settings.cell_m).astype(np.int64) + 1
    start_ns = np.asarray(elements.start_ns, float)
    end_ns = np.asarray(elements.end_ns, float)
    a_step = 0.5 * settings.cell_m
    pieces = kernels.subsegment_cells(start=start, direction=direction, length=length, start_ns=start_ns,
                                      end_ns=end_ns, cell_m=settings.cell_m, a_step=a_step, origin_m=origin,
                                      dims=dims)
    binned = kernels.compress_subsegments(
        start=start, direction=direction, length=length,
        coefficient0=np.asarray(elements.coefficient0, float), coefficient2=np.asarray(elements.coefficient2, float),
        cone_cosine=np.asarray(segments.cone_cosine, float), start_ns=start_ns, end_ns=end_ns,
        cell_m=settings.cell_m, face_pixels=settings.pixel_face, ring_nodes=settings.ring_nodes, a_step=a_step,
        origin_m=origin, dims=dims, element=pieces.element, sub=pieces.sub, capacity=1 << 16)
    single = kernels.finish_pencils(binned.keys, binned.moments, np.argsort(binned.keys))
    for name, field in PENCIL_KEYS.items():
        np.testing.assert_array_equal(whole[name], getattr(single, field))
    assert np.sum(whole["w0"]) == pytest.approx(np.sum(elements.coefficient0), rel=1e-12)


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
    medium = Medium(0.05, 0.03, 0.9, 1.37, 450.)
    spectrum, _ = single_spectrum(np.array([0.]), r_m, np.cos(theta), medium, backend="numpy")
    assert integral_in_y(r_m=r_m, theta=theta, medium=medium) == pytest.approx(spectrum[0].real, rel=1e-8)


def test_order1_in_y_with_acceptance_is_the_reference_in_chi():
    from lighthit.prompt import acceptance_polynomial
    medium = Medium(0.05, 0.03, 0.9, 1.37, 450.)
    r, theta, c1, c3, _ = pencil_geometry([0, 0, 0], [0.2, 0.3, 0.93], [14., -6., 9.], [0.1, -0.8, 0.59])
    charge, _ = pencil_order1_bins(r, theta, c1, c3, medium, BGVD_LIKE_ALPHA, np.array([0., 1.]))
    value = integral_in_y(r_m=r, theta=theta, medium=medium, look_along=c1, look_across=c3,
                          polynomial=acceptance_polynomial(BGVD_LIKE_ALPHA))
    assert value == pytest.approx(charge, rel=1e-8)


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
    from glass_tables import build_first_entry_tables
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
            middle, element.direction[0], 1 / element.reference_phase_index, kernel.detector.positions_m[om],
            -kernel.detector.orientations[om], kernel.medium.band(float(wavelength)), kernel.acceptance()["alpha"],
            relative_edges_ns, emission_time_ns=0.5 * float(element.end_ns[0]), time_origin_ns=time_origin_ns,
            phi_nodes=phi_nodes)
        charge = charge + photons * band_charge
        bins = bins + photons * band_bins
    area = kernel.detector.effective_area_m2[om]
    return area * charge, area * bins


@pytest.mark.parametrize("algorithm", ["segment", "grouped"])
def test_order1_of_a_point_element_is_the_ring_reference(point_kernel, algorithm):
    # measured: charge within 0.6 % of the reference at all three OMs for both
    # algorithms, bins of the second OM within 2.1 % (segment) and 1.4 %
    # (grouped) in L1; the bounds are about twice that.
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


# ------------------------------------------------ order 0 of a straight track

def test_order0_of_a_track_is_the_closed_form(tmp_path):
    # Phi_0 = dN/dx e^{-mu_t d*} / (2 pi rho sin theta_c) A(s.n) on every
    # wavelength node, d* = rho / sin theta_c, for OMs 2-14 m off the middle of a 40 m track
    from lighthit import prompt
    from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
    oms = detector(count=4)
    centre = np.array([12., 3., 0.])
    axis = np.array([0.3, 0.2, 0.93]) / np.linalg.norm([0.3, 0.2, 0.93])
    across = np.cross(axis, [1., 0., 0.])
    across /= np.linalg.norm(across)
    oms = replace(oms, positions_m=centre + np.array([2., 5., 9., 14.])[:, None] * across + 3. * axis)
    kernel = lh.TransportKernel(spectral_medium(), oms, config(tmp_path))
    source = lh.CherenkovTrack.centered(centre, axis, 40., beta=1.0)
    settings = PromptConfig()
    tables = prompt.spectral_tables(kernel)
    alpha = kernel.acceptance()["alpha"]
    om_set = prompt.PromptOMs.of(kernel)
    prepared = prompt.prepare_source(kernel, source, settings, tables=tables, positions_m=om_set.positions_m)
    charge = prompt.order0_charge(kernel, prepared, settings, tables=tables, oms=om_set,
                                  work=np.arange(4), alpha=alpha)

    cone = 1 / source.reference_phase_index
    sine = np.sqrt(1 - cone ** 2)
    expected = np.zeros(4)
    for om, position in enumerate(oms.positions_m):
        offset = position - centre
        rho = np.linalg.norm(offset - (offset @ axis) * axis)
        direction = cone * axis + sine * (offset - (offset @ axis) * axis) / rho
        acceptance = cubic_acceptance(direction @ -oms.orientations[om] / np.linalg.norm(oms.orientations[om]))
        for band, wavelength in enumerate(tables["wavelength_nm"]):
            per_m_nm = FRANK_TAMM_PREFACTOR_NM_PER_M / wavelength ** 2 * (1 - 1 / tables["phase_index"][band] ** 2)
            expected[om] += (tables["weight_nm"][band] * tables["efficiency"][band] * oms.effective_area_m2[om]
                             * per_m_nm * np.exp(-tables["mut"][band] * rho / sine)
                             / (2 * np.pi * rho * sine) * acceptance)
    # the cone root of every OM lies inside one element: the two differ only by rounding (2.5e-13 measured)
    np.testing.assert_allclose(charge, expected, rtol=1e-10)


# ----------------------------------------------------------------- screen

def test_screen_keeps_every_om_above_the_threshold(tmp_path, prompt_glass):
    # without screen every OM gets the fine pass; with it an OM gets only the
    # coarse charge when q0 + qe + m max(q1~ + eps, 0) < T, and every OM whose
    # fine charge reaches T keeps the fine pass and its charge
    from lighthit.receiver_prompt import SCREEN_LEVEL
    from lighthit.receiver_segment import FULL_LEVEL
    source = lh.SyntheticShower.gaussian(lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=48, seed=3)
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

