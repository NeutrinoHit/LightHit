"""Axial and time weights, the lattice, the rows and the centroid path of the axial-slice basis."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.axial_slices import (TimeLattice, align_to_geometry_reference,  # noqa: E402
                                   chord_order, chord_point_factors, compile_axial_slices,
                                   lagrange_weights, slice_tick_links, time_lattice, time_rows)
from lighthit.axial_source import AxisCoordinates  # noqa: E402

REFERENCE = Path(__file__).parent / "data" / "centroid_stencil_reference.npz"


def interpolate(function, z, spacing, order):
    """sum_r w_r(xi) f(z_{b+r}) on the nodes j * spacing."""
    base = np.floor(z / spacing)
    weights = lagrange_weights(z / spacing - base, order)
    return sum(w * function((base + shift) * spacing)
               for shift, w in zip(weights.shifts, weights.weights))


@pytest.mark.parametrize("order", [1, 3])
def test_lagrange_weights_are_exact_for_polynomials_of_their_order(order):
    rng = np.random.default_rng(2)
    coefficients = rng.normal(size=order + 1)
    polynomial = np.polynomial.Polynomial(coefficients)
    z = rng.uniform(-3.0, 3.0, 200)
    np.testing.assert_allclose(interpolate(polynomial, z, 0.25, order), polynomial(z),
                               rtol=1e-12, atol=1e-12)
    weights = lagrange_weights(rng.uniform(0, 1, 50), order)
    np.testing.assert_allclose(sum(weights.weights), 1.0, rtol=0, atol=1e-15)


@pytest.mark.parametrize("order,ratio", [(1, 4.0), (3, 16.0)])
def test_halving_the_spacing_divides_the_error_by_4_and_16(order, ratio):
    z = np.linspace(-1.0, 1.0, 2001)
    errors = [np.abs(interpolate(np.sin, z, spacing, order) - np.sin(z)).max()
              for spacing in (0.1, 0.05)]
    assert abs(errors[0] / errors[1] / ratio - 1) < 0.05


@pytest.mark.parametrize("order", [1, 3])
def test_the_error_is_within_its_bound(order):
    # |f''| <= 1 and |f''''| <= 1 for sin: bounds h^2/8 and 3 h^4/128
    spacing = 0.2
    z = np.linspace(-1.0, 1.0, 4001)
    error = np.abs(interpolate(np.sin, z, spacing, order) - np.sin(z)).max()
    bound = spacing ** 2 / 8 if order == 1 else 3 * spacing ** 4 / 128
    assert bound / 2 < error <= bound


def coordinates(z_m, time_ns):
    count = len(z_m)
    return AxisCoordinates(z_m=np.asarray(z_m, float), offset_m=np.zeros((count, 3)),
                           cosine=np.ones(count), time_ns=np.asarray(time_ns, float))


@pytest.mark.parametrize("deposit,ticks", [("nearest", 1), ("linear", 2), ("cubic", 4)])
def test_every_time_weight_falls_on_the_lattice(deposit, ticks):
    rng = np.random.default_rng(3)
    times = rng.uniform(1.0, 9.0, 500)
    point = coordinates(np.zeros(500), times)
    lattice = time_lattice([point], start_ns=times - 0.5, z_origin_m=-1.0, time_step_ns=0.1,
                           time_deposit=deposit, charge_only=False, axial_clock_ns_per_m=0.0)
    links = slice_tick_links(point, lattice.clock_ns[0], z_origin_m=-1.0, cell_m=0.25,
                             axial_order=1, lattice=lattice, time_step_ns=0.1,
                             time_deposit=deposit)
    tick = links.keys % lattice.ticks
    assert links.keys.shape == (500, 2 * ticks)
    assert tick.min() >= 0 and tick.max() < lattice.ticks
    # the links of one point stay in its two slices
    assert np.all(links.keys // lattice.ticks - np.floor(4 * (point.z_m + 1.0))[:, None] >= 0)


def test_the_time_weights_interpolate_the_phase_within_their_bounds():
    omega, step = 1.2, 0.1
    times = np.linspace(0.0, 3.0, 3001)
    point = coordinates(np.zeros(len(times)), times)
    for deposit, bound in (("linear", (omega * step) ** 2 / 8),
                           ("cubic", 3 * (omega * step) ** 4 / 128)):
        lattice = time_lattice([point], start_ns=times, z_origin_m=-1.0, time_step_ns=step,
                               time_deposit=deposit, charge_only=False, axial_clock_ns_per_m=0.0)
        links = slice_tick_links(point, lattice.clock_ns[0], z_origin_m=-1.0, cell_m=1.0,
                                 axial_order=1, lattice=lattice, time_step_ns=step,
                                 time_deposit=deposit)
        tick = links.keys % lattice.ticks
        # only the first axial shift: its weight is 1 at z = z_0 + h
        half = links.keys.shape[1] // 2
        phase = np.sum(links.weights[:, :half]
                       * np.exp(1j * omega * (lattice.reference_ns + tick[:, :half] * step)), axis=1)
        assert np.abs(phase - np.exp(1j * omega * times)).max() <= bound


def test_charge_needs_one_tick():
    point = coordinates([0.0, 0.3], [0.0, 50.0])
    lattice = time_lattice([point], start_ns=np.zeros(2), z_origin_m=-1.0, time_step_ns=0.02,
                           time_deposit="cubic", charge_only=True, axial_clock_ns_per_m=0.0)
    assert lattice == TimeLattice(reference_ns=0.0, ticks=1, clock_ns=lattice.clock_ns,
                                  charge_only=True)


def test_dense_and_sorted_keys_give_the_same_rows():
    rng = np.random.default_rng(4)
    keys = rng.integers(0, 40, (30, 4))
    dense = time_rows(keys, 5)
    # a key space above 8 keys per link takes the sorted path
    sparse = time_rows(np.where(keys == keys.max(), 10 ** 6, keys), 5)
    assert np.array_equal(dense.rows[keys != keys.max()], sparse.rows[keys != keys.max()])
    assert np.all(np.diff(dense.slice_of_row * 5 + dense.tick_of_row) > 0)


def test_the_geometry_reference_refuses_a_moved_chord():
    from lighthit.sources import CherenkovTrack
    reference = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(
        step_m=0.5).field(0)
    moved = replace(reference, start_m=reference.start_m + 0.01)
    with pytest.raises(ValueError, match="start_m"):
        align_to_geometry_reference([moved], reference)


def test_the_centroid_path_is_the_recorded_one_to_rounding():
    """The centroid stencil and the geometry reference against tests/data, recorded at f297e98.

    The recording was made on macOS arm64, where the arrays agree bit for bit;
    on Linux x86-64 they differ by 3.6e-15 of the largest value of an array.
    """
    import importlib.util
    script = Path(__file__).parents[1] / "scripts" / "shower_basis" / "record_centroid_reference.py"
    spec = importlib.util.spec_from_file_location("record_centroid_reference", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded = np.load(REFERENCE)
    actual = module.record("lighthit.axial_slices")
    assert sorted(actual) == sorted(recorded.files)
    for name in recorded.files:
        largest = np.abs(recorded[name]).max(initial=0)
        np.testing.assert_allclose(actual[name], recorded[name], rtol=0, atol=1e-13 * largest, err_msg=name)


def test_a_single_field_gives_a_single_source():
    from lighthit.sources import CherenkovTrack
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
        step_m=0.25).field(0)
    single = compile_axial_slices(elements, 2, [0.0, 0.5], azimuthal_degree=1,
                                  stencil_threshold_m=0.0)
    both = compile_axial_slices([elements, elements], 2, [0.0, 0.5], azimuthal_degree=1,
                                stencil_threshold_m=0.0)
    np.testing.assert_array_equal(single.channels, both[1].channels)
    with pytest.raises(ValueError, match="axial_order"):
        compile_axial_slices(elements, 2, [0.0], axial_order=2, stencil_threshold_m=0.0)


def shower_elements():
    """A Gaussian shower of 300 elements along z, 0.08 m wide."""
    import lighthit as lh
    pose = lh.SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0)
    return lh.SyntheticShower.gaussian(pose, charged_track_length_m=3.0, elements=300,
                                       seed=7).elements.field(0)


def test_a_thin_slice_keeps_the_light_and_centroid_of_field_0():
    """One point per slice at (M_x/M_0, M_y/M_0) with light M_0, by the linear weights of the midpoints."""
    from lighthit.axial_source import AxisFrame
    elements = shower_elements()
    frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                      first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    cell_m = 0.25
    source = compile_axial_slices(elements, 2, [0.0], stencil_threshold_m=10.0, azimuthal_degree=0,
                                  cell_m=cell_m, axial_order=1, element_order=1, frame=frame)
    assert source.summary["stencil_slices"] == 0
    midpoint = elements.start_m + 0.5 * elements.length_m[:, None] * elements.direction
    light = np.sqrt(4 * np.pi) * source.channels[:, 0, 0].real
    assert len(np.unique(source.z_m)) == len(source.z_m)
    for point, z_r in enumerate(source.z_m):
        # the linear weight of slice r: 1 - |z - z_r| / h within one spacing
        weight = elements.photons * np.clip(1.0 - np.abs(midpoint[:, 2] - z_r) / cell_m, 0.0, None)
        moment_0 = weight.sum()
        np.testing.assert_allclose(light[point], moment_0, rtol=1e-12, atol=1e-12 * light.max())
        if moment_0 > 1e-6 * light.max():
            np.testing.assert_allclose(source.transverse_m[point],
                                       weight @ midpoint[:, :2] / moment_0, rtol=0, atol=1e-12)


def test_the_nearest_tick_has_mean_phase_error_omega_dt_squared_over_24():
    """<e^(i omega delta)> = sinc(omega dt / 2) = 1 - (omega dt)^2 / 24 + O((omega dt)^4)."""
    omega, step = 1.2, 0.1
    # an irrational stride: the offsets from the nearest tick fill a tick evenly, never a tie
    times = np.arange(300_000) * step * (np.sqrt(2.0) - 1.0) / 37
    point = coordinates(np.zeros(len(times)), times)
    lattice = time_lattice([point], start_ns=times, z_origin_m=-1.0, time_step_ns=step,
                           time_deposit="nearest", charge_only=False, axial_clock_ns_per_m=0.0)
    links = slice_tick_links(point, lattice.clock_ns[0], z_origin_m=-1.0, cell_m=1.0,
                             axial_order=1, lattice=lattice, time_step_ns=step,
                             time_deposit="nearest")
    tick = links.keys[:, 0] % lattice.ticks
    ratio = np.exp(1j * omega * (lattice.reference_ns + tick * step - times))
    expected = (omega * step) ** 2 / 24
    # the next term of 1 - sinc(x / 2) is x^4 / 1920, 6e-7 relative to x^2 / 24 here
    assert abs(1.0 - ratio.mean().real - expected) <= 1e-3 * expected
    # <sin(omega delta)> is zero for a uniform delta; here only the discrepancy of the finite set
    assert abs(ratio.mean().imag) <= 1e-2 * expected


def test_a_long_chord_reaches_a_negative_slice():
    """A chord longer than h / 0.289 along the axis puts a Gauss node below z_0 + h."""
    from lighthit.sources import CherenkovTrack
    cell_m = 0.25
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 5 * cell_m).to_elements(
        step_m=5 * cell_m).field(0)
    assert len(elements) == 1
    source = compile_axial_slices(elements, 2, [0.0, 0.5], stencil_threshold_m=0.0,
                                  azimuthal_degree=0, cell_m=cell_m, axial_order=3)
    z_origin = float(source.frame.coordinates(elements).z_m.min()) - 2 * cell_m
    assert np.round((source.z_m.min() - z_origin) / cell_m) < 0
    # the light of the chord is that of the basis
    light = np.sqrt(4 * np.pi) * source.channels[:, 0, 0].real.sum()
    np.testing.assert_allclose(light, elements.photons.sum(), rtol=1e-12)


def test_lagrange_weights_refuse_an_order_other_than_1_or_3():
    with pytest.raises(ValueError, match="1 or 3, got 2"):
        lagrange_weights(np.array([0.5]), 2)


def test_the_cubic_lattice_starts_one_tick_before_the_earliest_time():
    """t_ref = min(start) - dt for the cubic deposit; with kappa != 0 the earliest clock replaces it."""
    point = coordinates([0.0, 1.0], [2.0, 3.0])
    cubic = time_lattice([point], start_ns=np.array([2.0, 3.0]), z_origin_m=0.0, time_step_ns=0.5,
                         time_deposit="cubic", charge_only=False, axial_clock_ns_per_m=0.0)
    assert cubic.reference_ns == 1.5
    # (t_max - t_ref) / dt = (3 - 1.5) / 0.5 = 3 ticks, and two to spare
    assert cubic.ticks == 3 + 3
    # clock = t - kappa z = (2, 3 - 2) with kappa = 2: the earliest clock is 1
    travelling = time_lattice([point], start_ns=np.array([2.0, 3.0]), z_origin_m=0.0,
                              time_step_ns=0.5, time_deposit="linear", charge_only=False,
                              axial_clock_ns_per_m=2.0)
    assert travelling.reference_ns == 1.0


def test_the_midpoint_is_taken_for_short_chords_only():
    from lighthit.sources import CherenkovTrack
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
        step_m=0.1).field(0)
    # the chords are 0.1 m: 0.1 <= 0.1 * 1.0 is a midpoint, 0.1 > 0.1 * 0.5 is not
    assert chord_order(elements, cell_m=1.0, element_order="auto") == 1
    assert chord_order(elements, cell_m=0.5, element_order="auto") == 2
    assert chord_order(elements, cell_m=0.5, element_order=3) == 3
    with pytest.raises(ValueError, match="element_order"):
        chord_order(elements, cell_m=0.5, element_order=0)


def test_chord_point_factors_order_the_columns_by_field_then_moment():
    photons = np.array([[1.0, 2.0], [10.0, 20.0]])
    moments = np.array([[1.0, 5.0], [1.0, 7.0]])
    factors = chord_point_factors(photons, moments, 0.5)
    np.testing.assert_array_equal(factors, 0.5 * np.array([[1.0, 5.0, 10.0, 50.0],
                                                           [2.0, 14.0, 20.0, 140.0]]))


@pytest.mark.parametrize("name", ["length_m", "start_ns", "end_ns", "direction", "start_m"])
def test_fields_with_other_chords_or_times_are_refused(name):
    from lighthit.sources import CherenkovTrack
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
        step_m=0.25).field(0)
    other = replace(elements, **{name: getattr(elements, name) * 1.01})
    with pytest.raises(ValueError, match=name):
        compile_axial_slices([elements, other], 2, [0.0], stencil_threshold_m=0.0)


def test_a_setting_out_of_range_is_named_with_its_value():
    from lighthit.sources import CherenkovTrack
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
        step_m=0.25).field(0)
    with pytest.raises(ValueError, match="stencil_threshold_m must be >= 0, got -0.1"):
        compile_axial_slices(elements, 2, [0.0], stencil_threshold_m=-0.1)
    with pytest.raises(ValueError, match="cell_m must be positive, got 0"):
        compile_axial_slices(elements, 2, [0.0], stencil_threshold_m=0.0, cell_m=0.0)
    with pytest.raises(ValueError, match="requires stencil_center='centroid'"):
        compile_axial_slices(elements, 2, [0.0], stencil_threshold_m=0.0,
                             geometry_reference=elements)
