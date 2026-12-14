"""The order >=2 kernel store (lighthit.ge2_kernel_store): table values, packs, subsets."""
import numpy as np
import pytest

import lighthit as lh
from lighthit.ge2_kernel_store import Ge2KernelStore, MIN_FREQUENCY_NODES, frequency_indices

pytest.importorskip("numba")
from lighthit._directional_numba import flight_phase, reference_amplitude  # noqa: E402

from test_prompt import config, detector, spectral_medium  # noqa: E402


@pytest.fixture(scope="module")
def kernel(tmp_path_factory):
    return lh.TransportKernel(
        spectral_medium(), detector(count=3),
        config(tmp_path_factory.mktemp("cache"), omega_per_ns=np.linspace(0., 1.2, 9),
               scattering_degree=4, source_degree=4, azimuthal_degree=2, radial_nodes=12))


def test_the_store_holds_the_directional_table_at_every_grid_node(kernel):
    """At tau = 0 the spline is c^(3) = t e^{-i omega r / v} / s(r), order >=2."""
    every = np.arange(len(kernel.config.omega_per_ns))
    bundle = Ge2KernelStore(dtype=np.complex128).bundle(kernel, every)
    for band, wavelength in enumerate(kernel.wavelength.wavelength_nm):
        cache = kernel.directional_cache_for(float(wavelength))
        radii = np.asarray(cache.grid.radii_m, float)
        # t / s, flight phase divided out
        table = (cache.coefficients[:, :, :bundle["degree"] + 1, :, 1]
                 / reference_amplitude(radii, cache.medium.absorption_per_m)[None, :, None, None]
                 * flight_phase(np.asarray(cache.grid.omega_per_ns), radii,
                                cache.medium.speed_m_per_ns, inverse=True)[:, :, None, None])
        stored = bundle["coefficients"][band, :, :, :, 3, :]
        np.testing.assert_allclose(np.moveaxis(stored, -1, 0), table[:, :-1],
                                   rtol=1e-12, atol=1e-14 * np.abs(table).max())
        # the last node closes the last interval
        tau = bundle["log_r"][-1] - bundle["log_r"][-2]
        last = sum(bundle["coefficients"][band, -1, :, :, power, :] * tau ** (3 - power)
                   for power in range(4))
        np.testing.assert_allclose(np.moveaxis(last, -1, 0), table[:, -1],
                                   rtol=1e-10, atol=1e-12 * np.abs(table).max())
        assert bundle["absorption"][band] == cache.medium.absorption_per_m
        assert bundle["speed"][band] == cache.medium.speed_m_per_ns


def test_single_precision_store_is_the_double_fit_rounded(kernel):
    every = np.arange(len(kernel.config.omega_per_ns))
    double = Ge2KernelStore(dtype=np.complex128).bundle(kernel, every)["coefficients"]
    single = Ge2KernelStore().bundle(kernel, every)["coefficients"]
    assert single.dtype == np.complex64
    np.testing.assert_array_equal(single, double.astype(np.complex64))


def test_memory_mapped_and_in_memory_packs_agree_bit_for_bit(kernel, tmp_path):
    every = np.arange(len(kernel.config.omega_per_ns))
    store = Ge2KernelStore()
    made = store.bundle(kernel, every)
    store.save(tmp_path / "pack")
    mapped = Ge2KernelStore.load(tmp_path / "pack")
    loaded = Ge2KernelStore.load(tmp_path / "pack", mmap=False)
    assert isinstance(mapped.find(kernel, every)["coefficients"], np.memmap)
    assert not isinstance(loaded.find(kernel, every)["coefficients"], np.memmap)
    for other in (mapped, loaded):
        bundle = other.bundle(kernel, every)
        assert set(bundle) == set(made)
        np.testing.assert_array_equal(bundle["coefficients"], made["coefficients"])
        for name in ("omega", "log_r", "absorption", "speed", "pair_lambda", "pair_mu"):
            np.testing.assert_array_equal(bundle[name], made[name])
        assert not bundle["coefficients"].flags.writeable


def test_frequency_subsets_are_views_when_evenly_spaced(kernel):
    every = np.arange(len(kernel.config.omega_per_ns))
    store = Ge2KernelStore()
    dense = store.bundle(kernel, every)
    strided = store.bundle(kernel, every[::2])
    picked = store.bundle(kernel, np.array([0, 1, 5]))
    assert np.shares_memory(strided["coefficients"], dense["coefficients"])
    assert not np.shares_memory(picked["coefficients"], dense["coefficients"])
    np.testing.assert_array_equal(strided["coefficients"], dense["coefficients"][..., ::2])
    np.testing.assert_array_equal(picked["coefficients"], dense["coefficients"][..., [0, 1, 5]])
    assert store.nbytes == dense["coefficients"].nbytes + picked["coefficients"].nbytes
    assert len(store) == 3


def test_one_band_kernel_is_a_view_of_the_bundle(kernel):
    every = np.arange(len(kernel.config.omega_per_ns))
    store = Ge2KernelStore()
    bundle = store.bundle(kernel, every)
    prepared = store.kernel(kernel, kernel.wavelength.wavelength_nm[1], every)
    np.testing.assert_array_equal(prepared.coefficients[:, :, :, :, 0, :], bundle["coefficients"][1])
    np.testing.assert_array_equal(prepared.coefficients[:, :, :, :, 1, :], bundle["coefficients"][1])
    assert np.shares_memory(prepared.coefficients, bundle["coefficients"])


def test_frequency_indices_cover_the_stated_range():
    omega = np.linspace(0., 1.2, 65)
    np.testing.assert_array_equal(frequency_indices(omega, 65), np.arange(65))
    np.testing.assert_array_equal(frequency_indices(omega, 33), np.arange(0, 65, 2))
    assert len(frequency_indices(omega, MIN_FREQUENCY_NODES)) == MIN_FREQUENCY_NODES
    with pytest.raises(ValueError):
        frequency_indices(omega, MIN_FREQUENCY_NODES - 1)
    with pytest.raises(ValueError):
        frequency_indices(omega, 66)


def test_key_is_a_named_tuple_equal_to_the_plain_tuple(kernel):
    from lighthit.ge2_kernel_store import Ge2BundleKey
    key = Ge2KernelStore.key(kernel, [0, 4, 8])
    assert isinstance(key, Ge2BundleKey)
    assert key == (key.table_names, 4, (0, 4, 8))
    assert key.source_degree == kernel.config.source_degree
    assert len(key.table_names) == len(kernel.wavelength.wavelength_nm)


def test_a_wavelength_that_is_not_a_node_is_refused_by_name(kernel):
    every = np.arange(len(kernel.config.omega_per_ns))
    with pytest.raises(ValueError, match="not a wavelength node"):
        Ge2KernelStore().kernel(kernel, 12345.0, every)


def test_the_order_axis_of_a_prepared_kernel_repeats_the_stored_order(kernel):
    from lighthit.ge2_kernel_store import ORDER_GE2_SLOT
    every = np.arange(len(kernel.config.omega_per_ns))
    store = Ge2KernelStore()
    bundle = store.bundle(kernel, every)
    prepared = store.kernel(kernel, kernel.wavelength.wavelength_nm[0], every)
    assert prepared.coefficients.strides[4] == 0
    assert not prepared.coefficients.flags.writeable
    np.testing.assert_array_equal(prepared.coefficients[..., ORDER_GE2_SLOT, :], bundle["coefficients"][0])


def test_frequency_nodes_outside_the_range_say_what_was_received():
    omega = np.linspace(0., 1.2, 9)
    with pytest.raises(ValueError, match="got 3"):
        frequency_indices(omega, 3)
    with pytest.raises(TypeError):
        frequency_indices(omega, 5.0)


def test_a_pack_survives_its_own_json(kernel, tmp_path):
    import json
    every = np.arange(len(kernel.config.omega_per_ns))
    store = Ge2KernelStore()
    store.bundle(kernel, every)
    store.save(tmp_path / "pack")
    header = json.loads((tmp_path / "pack" / "pack.json").read_text())
    assert header["bundles"][0]["key"][2] == list(every)
    assert "_norm_cache" not in header["bundles"][0]["meta"]
    assert list(Ge2KernelStore.load(tmp_path / "pack").bundles) == [Ge2KernelStore.key(kernel, every)]


def test_frequency_indices_are_distinct_at_the_range_limits():
    grid = np.linspace(0., 1.2, 9)
    assert frequency_indices(grid, 9).tolist() == list(range(9))
    assert frequency_indices(grid, MIN_FREQUENCY_NODES).tolist() == [0, 3, 5, 8]
    for nodes in (MIN_FREQUENCY_NODES - 1, len(grid) + 1):
        with pytest.raises(ValueError):
            frequency_indices(grid, nodes)


def test_a_node_with_another_radial_grid_is_named_in_the_error():
    from types import SimpleNamespace

    from lighthit.ge2_kernel_store import _check_same_radial_grid
    shared = dict(log_r=np.zeros(3), phase="flight")
    with pytest.raises(ValueError, match="450.0 nm has another radial grid"):
        _check_same_radial_grid(shared, SimpleNamespace(log_r=np.ones(3), radial_phase="flight"), 450.0)
    with pytest.raises(ValueError, match="radial_phase='none'"):
        _check_same_radial_grid(shared, SimpleNamespace(log_r=np.zeros(3), radial_phase="none"), 450.0)
