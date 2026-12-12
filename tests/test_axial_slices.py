"""Axial and time weights, the lattice, the rows and the centroid path of the axial-slice basis."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.axial_slices import (TimeLattice, align_to_geometry_reference,  # noqa: E402
                                   compile_axial_slices, lagrange_weights, slice_tick_links,
                                   time_lattice, time_rows)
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


def test_the_centroid_path_is_bit_for_bit_the_recorded_one():
    """The centroid stencil and the geometry reference against tests/data, recorded at f297e98."""
    import importlib.util
    script = Path(__file__).parents[1] / "scripts" / "shower_basis" / "record_centroid_reference.py"
    spec = importlib.util.spec_from_file_location("record_centroid_reference", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    recorded = np.load(REFERENCE)
    actual = module.record("lighthit.axial_slices")
    assert sorted(actual) == sorted(recorded.files)
    for name in recorded.files:
        np.testing.assert_array_equal(actual[name], recorded[name], err_msg=name)


def test_a_single_field_gives_a_single_source():
    from lighthit.sources import CherenkovTrack
    elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
        step_m=0.25).field(0)
    single = compile_axial_slices(elements, 2, [0.0, 0.5], azimuthal_degree=1)
    both = compile_axial_slices([elements, elements], 2, [0.0, 0.5], azimuthal_degree=1)
    np.testing.assert_array_equal(single.channels, both[1].channels)
    with pytest.raises(ValueError, match="axial_order"):
        compile_axial_slices(elements, 2, [0.0], axial_order=2)
