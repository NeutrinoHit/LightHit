"""Prompt transport: the order-1 reference, the controls and the pencil compression.

The kernels and helpers here are shared by the first-entry prompt tests
(``test_receiver_prompt.py``); measured G4/BGVD accuracy is in docs/accuracy.md.
"""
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

PENCIL_FIELDS = ("position", "direction", "w0", "w2", "time", "major",
                 "var_major", "var_minor", "pos_cov")


def test_compression_does_not_depend_on_its_cell_ranges(monkeypatch):
    from lighthit import prompt
    elements = lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=20., elements=400, seed=5).elements
    segments = prompt._element_segments(elements)
    settings = PromptConfig(pixel_face=16, ring_nodes=48)
    whole = prompt.compress(elements, segments, settings)
    # one cell per range at most: many ranges, run in parallel
    monkeypatch.setattr(prompt, "_COMPRESS_RANGE_NODES", settings.ring_nodes)
    split = prompt.compress(elements, segments, settings)
    for name in PENCIL_FIELDS:
        np.testing.assert_array_equal(split[name], whole[name])
    # a single table filled in element order gives the same pencils
    start = np.ascontiguousarray(elements.start_m, float)
    direction = np.ascontiguousarray(elements.direction, float)
    length = np.asarray(elements.length_m, float)
    ends = start + length[:, None] * direction
    origin = np.minimum(start.min(0), ends.min(0)) - settings.cell_m
    high = np.maximum(start.max(0), ends.max(0)) + settings.cell_m
    dims = np.ceil((high - origin) / settings.cell_m).astype(np.int64) + 1
    arrays = (start, direction, length, np.asarray(elements.coefficient0, float),
              np.asarray(elements.coefficient2, float), np.asarray(segments.cone, float),
              np.asarray(elements.start_ns, float), np.asarray(elements.end_ns, float))
    a_step = 0.5 * settings.cell_m
    _, element, sub = kernels.subsegment_cells(start, direction, length, arrays[6], arrays[7],
                                               settings.cell_m, a_step, origin, dims)
    keys, rows = kernels.compress_subsegments(
        *arrays, settings.cell_m, settings.pixel_face, settings.ring_nodes, a_step, origin,
        dims, element, sub, 1 << 16)
    single = kernels.finish_pencils(keys, rows, np.argsort(keys))
    for name, value in zip(PENCIL_FIELDS, single):
        np.testing.assert_array_equal(whole[name], value)
    assert np.sum(whole["w0"]) == pytest.approx(np.sum(elements.coefficient0), rel=1e-12)
