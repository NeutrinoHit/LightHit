"""Shower route (lighthit.shower) and band-folded order >=2 kernels.

Synthetic inputs only.
"""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.band_fold import BandFold, fold_bundle, load_folded, save_folded  # noqa: E402
from lighthit.shower import ShowerConfig, transport_shower  # noqa: E402
from lighthit.shower.ge2 import apply_folded, node_sources  # noqa: E402

from test_prompt import config, detector, spectral_medium  # noqa: E402
from test_hybrid_basis import hybrid  # noqa: E402


def shower(elements=80, length=10.0, seed=3):
    source = lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=length, elements=elements, seed=seed)
    return replace(source.elements, cone_model="spectral")


@pytest.fixture(scope="module")
def kernel4(tmp_path_factory, prompt_glass_four):
    return lh.TransportKernel(
        spectral_medium(), detector(count=5),
        config(tmp_path_factory.mktemp("cache"), wavelength_nodes=4,
               first_entry_tables=prompt_glass_four,
               omega_per_ns=np.linspace(0., 1.2, 9), scattering_degree=4, source_degree=4,
               azimuthal_degree=2, radial_nodes=16, threshold_pe=0.0))


def test_band_fold_interpolation_keeps_node_bands_exact(kernel4):
    fold = BandFold.of(kernel4, rank=2)
    nodes = list(fold.bands)
    for ell in range(fold.interpolation.shape[0]):
        np.testing.assert_allclose(fold.interpolation[ell][nodes], np.eye(2), atol=1e-9)
    assert fold.residual.max() <= 1.0 + 1e-12
    # a full-rank fold interpolates nothing
    full = BandFold.of(kernel4, rank=4)
    assert full.residual.max() < 1e-8


def test_band_fold_grows_bands_greedily_beyond_the_exhaustive_limit(kernel4, monkeypatch):
    import lighthit.band_fold as band_fold
    best = BandFold.of(kernel4, rank=1)
    monkeypatch.setattr(band_fold, "EXHAUSTIVE_SUBSETS", 1)
    assert BandFold.of(kernel4, rank=1).bands == best.bands   # the first step is exhaustive
    greedy = BandFold.of(kernel4, rank=3)
    assert list(greedy.bands) == sorted(set(greedy.bands)) and len(greedy.bands) == 3
    assert set(best.bands) <= set(greedy.bands)
    assert BandFold.of(kernel4, rank=4).bands == (0, 1, 2, 3)


def test_prepared_fold_is_reused_only_for_its_own_settings(kernel4, tmp_path):
    import json
    from lighthit.shower import ShowerTransport
    from lighthit.shower.data import ShowerData
    every = np.arange(len(kernel4.config.omega_per_ns))
    store = kernel4.ge2_kernel_store()
    bundle = store.bundle(kernel4, every)
    store.save(tmp_path / "pack")
    optimal = BandFold.of(kernel4, rank=2).bands
    bands = (0, 3) if optimal != (0, 3) else (1, 2)
    save_folded(fold_bundle(bundle, BandFold.of(kernel4, rank=2, bands=bands)), tmp_path / "fold")
    data = ShowerData.of(kernel4.config.cache_directory, tmp_path / "pack", tmp_path / "fold")

    def tables(rank, frequencies=len(every)):
        route = object.__new__(ShowerTransport)
        route.data, route.kernel, route.threads, route._tables, route._compiled = (
            data, kernel4, None, None, {})
        route.config = ShowerConfig(frequency_nodes=frequencies, band_rank=rank)
        return route.tables()

    assert tables(2)["fold"].bands == bands                         # prepared: its bands
    assert tables(3)["fold"].bands == BandFold.of(kernel4, rank=3).bands   # other rank: in memory
    fewer = tables(2, frequencies=5)                                 # other frequencies: in memory
    assert fewer["fold"].bands == optimal and len(fewer["folded"]["omega"]) == 5
    meta = json.loads((tmp_path / "fold" / "folded.json").read_text())
    meta["band_fold"]["worst_residual_design"] *= 1.5
    (tmp_path / "fold" / "folded.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="another medium or detector"):
        tables(2)


def _per_band(kernel, elements, sources_by_band, positions, looks, area):
    from lighthit.basis_response import response_two_fields
    bundle = kernel.ge2_kernel_store().bundle(kernel, np.arange(len(kernel.config.omega_per_ns)))
    alpha = kernel.acceptance()["alpha"]
    total = 0
    for lam, item in enumerate(sources_by_band):
        band = dict(bundle, coefficients=bundle["coefficients"][lam:lam + 1],
                    absorption=bundle["absorption"][lam:lam + 1], speed=bundle["speed"][lam:lam + 1])
        total = total + response_two_fields(band, item, item, positions, looks, alpha, np.ones(1),
                                    np.zeros(1), (item.summary["band_scale"] * area)[None, :])
    return total


def test_full_rank_fold_converges_to_the_per_band_apply(kernel4, tmp_path):
    """Full rank interpolates nothing: only the cubic re-fit of the folded
    radial kernels remains, converging at fourth order with subdivision
    (this test grid has 16 radial nodes; the production cache has 220)."""
    from lighthit.axial_source import AxisFrame
    elements = shower()
    fold = BandFold.of(kernel4, rank=4)
    omega = kernel4.config.omega_per_ns
    phase_max = float(np.max(fold.phase_index))
    geometry = elements.field(0, phase_index=phase_max)
    frame = AxisFrame.of(geometry)
    basis = lh.ShowerBasis(cell_m=0.5)
    nodes = node_sources(kernel4, elements, basis=basis, fold=fold, omega_per_ns=omega, frame=frame)
    unscaled = []
    for band, item in zip(fold.bands, nodes):
        item = replace(item, channels=item.channels / fold.scale[band])
        item.summary["band_scale"] = fold.scale[band]
        unscaled.append(item)
    order = np.argsort(fold.bands)
    positions = kernel4.detector.positions_m
    looks = -kernel4.detector.orientations
    area = kernel4.detector.effective_area_m2
    reference = _per_band(kernel4, elements, [unscaled[i] for i in order], positions, looks, area)
    bundle = kernel4.ge2_kernel_store().bundle(kernel4, np.arange(len(omega)))
    scale = np.max(np.abs(reference))
    errors = []
    for subdivide in (1, 2, 4):
        folded = fold_bundle(bundle, fold, subdivide=subdivide)
        result = apply_folded(folded, nodes, receivers_m=positions, look_directions=looks,
                              alpha=kernel4.acceptance()["alpha"], area_m2=area,
                              radial_window_m=kernel4.config.radial_range_m)
        errors.append(np.max(np.abs(result - reference)) / scale)
    assert errors[1] < errors[0] / 8 and errors[2] < errors[1] / 8
    assert errors[2] < 2e-4
    save_folded(folded, tmp_path / "fold")
    again = load_folded(tmp_path / "fold")
    np.testing.assert_array_equal(np.asarray(again["coefficients"]), folded["coefficients"])
    assert again["band_fold"]["bands"] == list(fold.bands)


def test_shower_route_matches_the_per_band_basis_route(kernel4):
    elements = shower()
    prompt = lh.PromptConfig(screen=False)
    reference = hybrid(kernel4, elements, frequency_nodes=9,
                                         ge2_basis=lh.ShowerBasis(cell_m=0.5),
                                         prompt_config=prompt)
    route = transport_shower(kernel4, elements, config=ShowerConfig(
        basis=lh.ShowerBasis(cell_m=0.5), prompt=prompt, frequency_nodes=9, band_rank=4,
        fold_subdivide=8))
    np.testing.assert_array_equal(route.charge_components_pe[:, :2],
                                  reference.charge_components_pe[:, :2])
    np.testing.assert_array_equal(route.active, reference.active)
    q = reference.charge_components_pe[:, 2]
    assert np.all(np.abs(route.charge_components_pe[:, 2] - q) <= 0.02 * np.abs(q) + 1e-12)
    bins = reference.components_pe[:, :, 2]
    assert (np.abs(route.components_pe[:, :, 2] - bins).sum() <= 0.05 * np.abs(bins).sum())
    assert route.metadata["route"] == "lighthit.shower"
    assert route.metadata["ge2_predictor"]["fallback_to_exact"] is False


def test_one_step_is_the_sum_of_the_three_orders(kernel4):
    from lighthit.axial_source import AxisFrame
    from lighthit.direct_ring import direct_ring, example_step
    from lighthit.readout import inverse_bins

    kernel = kernel4
    omega = kernel.config.omega_per_ns
    edges = kernel.config.relative_time_edges_ns
    origins = np.zeros(len(kernel.detector.positions_m))
    settings = ShowerConfig(cells=None, frequency_nodes=len(omega), band_rank=4,
                            prompt=lh.PromptConfig(ballistic_method="external", screen=False))
    fold = BandFold.of(kernel, rank=settings.band_rank)

    # Aim the cone in a node band through the centre of the first receiver.
    vertex = np.array([12., 3., 0.])
    ray = kernel.detector.positions_m[0] - vertex
    ray /= np.linalg.norm(ray)
    tangent = np.cross(ray, [0., 0., 1.])
    tangent /= np.linalg.norm(tangent)
    cosine = 1 / fold.phase_index[fold.bands[0]]
    direction = cosine * ray + np.sqrt(1 - cosine**2) * tangent
    step = example_step(vertex, direction)

    direct_pe, direct_bins, _ = direct_ring(
        kernel, step, time_origin_ns=origins, relative_edges_ns=edges, config=settings.ring)
    first = kernel.transport_prompt(step, settings.prompt, time_origin_ns=origins,
                                    compute_bins_for_all=True)
    store = kernel.ge2_kernel_store()
    folded = fold_bundle(store.bundle(kernel, np.arange(len(omega))), fold)
    frame = AxisFrame.of(step.field(0, phase_index=float(fold.phase_index.max())))
    sources = node_sources(kernel, step, basis=settings.basis, fold=fold,
                           omega_per_ns=omega, frame=frame)
    multiple = apply_folded(
        folded, sources, receivers_m=kernel.detector.positions_m,
        look_directions=-kernel.detector.orientations, alpha=kernel.acceptance()["alpha"],
        area_m2=kernel.detector.effective_area_m2, radial_window_m=kernel.config.radial_range_m)
    multiple_bins = inverse_bins(omega, multiple, edges)

    route = transport_shower(kernel, step, config=settings, time_origin_ns=origins)
    charge = np.column_stack((direct_pe, first.charge_orders_pe[:, 1], multiple[0].real))
    bins = np.stack((direct_bins, first.bins_orders_pe[:, :, 1], multiple_bins), axis=2)
    assert np.all(np.any(charge > 0, axis=0))
    np.testing.assert_allclose(route.charge_components_pe, charge, rtol=1e-12)
    np.testing.assert_allclose(route.components_pe, bins, rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(route.bins_pe, bins.sum(axis=2), rtol=1e-12, atol=1e-18)


def test_pure_electron_stream_matches_the_same_stored_steps(kernel4):
    from lighthit.constants import C_VACUUM_M_PER_NS
    from lighthit.g4_source import ROW_COLUMNS
    from lighthit.streamed import StreamPlan, StreamedMuon, StreamedShower, stream_elements, streamed_sources

    rows = np.zeros(2, dtype=[(name, float) for name in ROW_COLUMNS] + [("pdgid", int)])
    rows["uid"] = 1
    rows["pdgid"] = 11
    rows["x_m"], rows["y_m"] = 12.0, 3.0
    rows["z_m"] = [0.0, 0.01]
    rows["beta"] = 1.0
    rows["t_ns"] = rows["z_m"] / C_VACUUM_M_PER_NS
    rows["step_length_m"] = [0.0, rows["z_m"][1] - rows["z_m"][0]]
    steps = replace(lh.G4Shower.from_rows(rows).elements, cone_model="spectral")
    assert len(steps) == 1

    plan = StreamPlan.of(kernel4, steps.start_m[0], axis=steps.direction[0])
    streamed, = streamed_sources(plan, stream_elements(plan, steps))
    assert isinstance(streamed, StreamedShower) and not isinstance(streamed, StreamedMuon)
    settings = ShowerConfig(cells=None, frequency_nodes=len(kernel4.config.omega_per_ns), band_rank=4,
                            prompt=lh.PromptConfig(ballistic_method="external", screen=False))
    plain = transport_shower(kernel4, steps, config=settings, time_origin_ns=streamed.time_origin_ns)
    result = transport_shower(kernel4, streamed, config=settings)
    np.testing.assert_array_equal(result.time_origin_ns, plain.time_origin_ns)
    np.testing.assert_array_equal(result.active, plain.active)
    # Recovering the centroid and direction from cell moments rounds once more.
    np.testing.assert_allclose(result.charge_components_pe, plain.charge_components_pe, rtol=1e-10, atol=1e-17)
    np.testing.assert_allclose(result.components_pe, plain.components_pe, rtol=1e-10, atol=1e-17)


def test_predicted_charge_never_activates_an_om(kernel4, monkeypatch):
    import lighthit.shower.ge2 as ge2
    original = ge2.collapse

    def tiny(sources, pieces):
        return [replace(item, channels=item.channels * 1e-6) for item in original(sources, pieces)]
    monkeypatch.setattr(ge2, "collapse", tiny)
    kernel = lh.TransportKernel(kernel4.medium, kernel4.detector,
                                replace(kernel4.config, threshold_pe=1e-6))
    elements = shower()
    route = transport_shower(kernel, elements, config=ShowerConfig(
        basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(), frequency_nodes=9,
        band_rank=2))
    predictor = route.metadata["ge2_predictor"]
    # a prediction 1e6 too small fails its margin: every reachable OM is exact
    assert predictor["fallback_to_exact"] is True
    levels = np.asarray(route.metadata["ge2_charge_level"])
    assert np.all(levels[levels > 0] == 2)


def test_an_om_activated_by_the_fallback_has_the_charge_of_its_bins(kernel4, monkeypatch):
    """The screen of order 1 drops an OM, the exact order >=2 brings it back: its order 1 is then the exact one."""
    import lighthit.shower.ge2 as ge2
    original = ge2.collapse
    settings = ShowerConfig(basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(), frequency_nodes=9,
                            band_rank=2)
    elements = shower(elements=2000)
    exact = transport_shower(kernel4, elements, config=replace(settings, prompt=lh.PromptConfig(screen=False)))
    charge_pe = exact.charge_components_pe
    # one OM reaches the threshold with order 1, where the prediction fails; the other with its order >=2 only
    bright = np.argmax(charge_pe[:, 1])
    threshold_pe = 0.5 * charge_pe[bright, 1]
    om = np.argmax(np.where(charge_pe[:, 1] < threshold_pe, charge_pe[:, 2], 0.0))
    assert charge_pe[om, 2] > threshold_pe
    kernel = lh.TransportKernel(kernel4.medium, kernel4.detector, replace(kernel4.config, threshold_pe=threshold_pe))
    monkeypatch.setattr(ge2, "collapse", lambda sources, pieces: [
        replace(item, channels=item.channels * 1e-6) for item in original(sources, pieces)])
    route = transport_shower(kernel, elements, config=settings)
    assert route.metadata["ge2_predictor"]["fallback_to_exact"] is True and route.active[om]
    np.testing.assert_allclose(route.charge_components_pe[om, 1], charge_pe[om, 1], rtol=1e-12)
    np.testing.assert_allclose(route.components_pe[om, :, 1], exact.components_pe[om, :, 1], rtol=1e-12)


def test_narrow_bins_add_up_to_wide_ones(kernel4):
    """Bins of 1.25 ns: the charge of the 5 ns bins, order by order, and their content when summed by four."""
    from lighthit.readout import window_edges_ns
    settings = ShowerConfig(basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(screen=False), frequency_nodes=9,
                            band_rank=2)
    wide, narrow = (
        transport_shower(lh.TransportKernel(kernel4.medium, kernel4.detector, replace(
            kernel4.config, relative_time_edges_ns=window_edges_ns(bin_ns))), shower(), config=settings)
        for bin_ns in (5.0, 1.25))
    np.testing.assert_allclose(narrow.charge_components_pe, wide.charge_components_pe, rtol=1e-12)
    by_four = narrow.components_pe.reshape(len(kernel4.detector), -1, 4, 3).sum(axis=2)
    np.testing.assert_allclose(by_four, wide.components_pe, atol=1e-10 * wide.charge_pe.max())


def test_fused_prompt_bands_keep_direct_light_and_stay_close(kernel4):
    elements = shower(elements=200)
    plain = kernel4.transport_prompt(elements, lh.PromptConfig(screen=False, element_method="grouped"))
    fused = kernel4.transport_prompt(elements, lh.PromptConfig(screen=False, element_method="grouped",
                                                               fuse_bands=True))
    np.testing.assert_array_equal(fused.charge_orders_pe[:, 0], plain.charge_orders_pe[:, 0])
    q1, f1 = plain.charge_orders_pe[:, 1], fused.charge_orders_pe[:, 1]
    assert np.abs(f1.sum() - q1.sum()) <= 0.05 * q1.sum()
    assert fused.metadata["order1_fused_bands"]["pixel_face"] == lh.PromptConfig().fused_pixel_face
    assert plain.metadata["order1_fused_bands"] is None


def test_shower_config_rejects_track_and_pair_options():
    with pytest.raises(ValueError):
        ShowerConfig(basis=lh.ShowerBasis(track_uid=0))
    with pytest.raises(ValueError):
        ShowerConfig(band_rank=0)


def test_delayed_copy_is_the_same_light_on_a_shifted_clock(kernel4):
    """A copy of the source emitted 250 ns later (50 bins of 5 ns) adds the
    same >=2 waveform shifted by exactly 50 bins, read on its own clock."""
    first = shower()
    late = replace(first, start_ns=first.start_ns + 250.0, end_ns=first.end_ns + 250.0,
                   row_index=first.row_index + len(first))
    names = ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta",
             "start_ns", "end_ns", "row_index", "uid")
    both = replace(first, **{name: np.concatenate([getattr(first, name), getattr(late, name)])
                             for name in names})
    config = ShowerConfig(basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(screen=False),
                          frequency_nodes=9, band_rank=2, delayed_cell_ns=100.0)
    alone = transport_shower(kernel4, first, config=config)
    pair = transport_shower(kernel4, both, config=config, time_origin_ns=alone.time_origin_ns)
    assert pair.metadata["delayed_light"]["groups_in_window"] == 1
    np.testing.assert_allclose(pair.charge_components_pe[:, 2], 2 * alone.charge_components_pe[:, 2],
                               rtol=1e-6, atol=1e-15)
    # The copy's absolute spectrum is A's times exp(i w 250): demodulated by
    # origin + 250 it is A's, read on the edges seen 250 ns later.
    from lighthit.readout import inverse_bins
    relative = alone.spectrum_ge2_pe * np.exp(-1j * alone.omega_per_ns[:, None]
                                              * alone.time_origin_ns[None, :])
    copy = inverse_bins(alone.omega_per_ns, relative, kernel4.config.relative_time_edges_ns - 250.0)
    expected = alone.components_pe[:, :, 2] + copy
    scale = np.abs(expected).max()
    # Away from the window start the copy is the original shifted by 50 bins.
    np.testing.assert_allclose(copy[:, 50:], alone.components_pe[:, :-50, 2], rtol=1e-9,
                               atol=1e-12 * scale)
    assert np.max(np.abs(pair.components_pe[:, :, 2] - expected)) <= 1e-6 * scale


def test_late_steps_that_emit_in_no_node_band_add_no_folded_light(kernel4):
    """A late step above the threshold at the shortest wavelength only: a cell without orders >= 2."""
    config = ShowerConfig(basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(screen=False),
                          frequency_nodes=9, band_rank=1, delayed_cell_ns=100.0)
    fold = BandFold.of(kernel4, rank=1)
    phase_index = fold.phase_index
    node_index = max(fold.phase_index[band] for band in fold.bands)
    assert node_index < phase_index.max()
    beta = 2 / (node_index + phase_index.max())
    first = shower()
    slow = replace(first.subset(np.arange(len(first)) == 0), beta=np.array([beta]),
                   start_ns=first.start_ns[:1] + 250.0, end_ns=first.end_ns[:1] + 250.0)
    both = replace(first, **{name: np.concatenate([getattr(first, name), getattr(slow, name)])
                             for name in ("start_m", "direction", "length_m", "coefficient0", "coefficient2",
                                          "beta", "start_ns", "end_ns", "row_index", "uid")})
    alone = transport_shower(kernel4, first, config=config)
    pair = transport_shower(kernel4, both, config=config, time_origin_ns=alone.time_origin_ns)
    assert pair.metadata["delayed_light"]["groups_in_window"] == 0
    np.testing.assert_allclose(pair.charge_components_pe[:, 2], alone.charge_components_pe[:, 2], rtol=1e-12)


def test_build_prepares_a_saveable_ge2_pack(tmp_path, prompt_glass_four):
    """build() fills the >=2 pack, so the saved pack is complete and reusable."""
    from lighthit.ge2_kernel_store import Ge2KernelStore

    def kernel():
        return lh.TransportKernel(
            spectral_medium(), detector(count=5),
            config(tmp_path / "cache", wavelength_nodes=4, omega_per_ns=np.linspace(0., 1.2, 9),
                   first_entry_tables=prompt_glass_four,
                   scattering_degree=4, source_degree=4, azimuthal_degree=2,
                   radial_nodes=16, threshold_pe=0.0))

    source = shower()
    built = kernel().build(source=source)
    assert len(built.ge2_kernel_store()) == 1
    built.ge2_kernel_store().save(tmp_path / "pack")
    loaded = Ge2KernelStore.load(tmp_path / "pack")
    assert len(loaded) == 1
    settings = ShowerConfig(frequency_nodes=9)
    first = transport_shower(built, source, config=settings)
    again = transport_shower(kernel(), source, config=settings, store=loaded)
    np.testing.assert_allclose(again.bins_pe, first.bins_pe, rtol=1e-12, atol=1e-15)
    flash = lh.IsotropicFlash.monochromatic([12., 3., 0.], 1e6, 450.)
    assert len(kernel().build(source=flash).ge2_kernel_store()) == 0   # one line: no pack


def test_shower_transport_object_and_detail_threshold(tmp_path, prompt_glass_four):
    """ShowerTransport on prepared tables; detail_threshold_pe keeps active at threshold_pe."""
    from lighthit.shower import ShowerData, ShowerTransport
    from lighthit.readout import READOUT_PER_NS, UNIFORM_FREQUENCIES_PER_NS

    def kernel(**changes):
        return lh.TransportKernel(
            spectral_medium(), detector(count=5),
            config(tmp_path / "cache", wavelength_nodes=4, omega_per_ns=UNIFORM_FREQUENCIES_PER_NS,
                   first_entry_tables=prompt_glass_four,
                   readout_omega_per_ns=READOUT_PER_NS, scattering_degree=4, source_degree=4,
                   azimuthal_degree=2, radial_nodes=16, **changes))

    source = shower()
    built = kernel(threshold_pe=0.0).build(source=source)
    built.ge2_kernel_store().save(tmp_path / "pack")
    data = ShowerData.of(tmp_path / "cache", tmp_path / "pack")
    settings = ShowerConfig(band_rank=2)
    direct = transport_shower(built, source, config=settings)
    route = ShowerTransport(kernel(threshold_pe=0.0), data, config=settings)
    np.testing.assert_allclose(route(source).bins_pe, direct.bins_pe, rtol=1e-12, atol=1e-15)
    charge = np.asarray(direct.charge_pe)
    threshold = float(np.quantile(charge[charge > 0], 0.6))
    plain = ShowerTransport(kernel(threshold_pe=threshold), data, config=settings)(source)
    lowered = ShowerTransport(kernel(threshold_pe=threshold, detail_threshold_pe=0.0),
                              data, config=settings)(source)
    np.testing.assert_array_equal(lowered.active, np.asarray(lowered.charge_pe) >= threshold)
    assert lowered.metadata["detail_threshold_pe"] == 0.0
    levels = lambda r: np.asarray(r.metadata["ge2_charge_level"])
    assert np.count_nonzero(levels(lowered) == 2) >= np.count_nonzero(levels(plain) == 2)


def test_order0_on_shower_nodes_leaves_the_scattered_orders(kernel4):
    """The wiring: order 0 is the direct ring of the nodes, orders 1 and >=2 stay as they were
    (the accuracy of the nodes is in test_shower_nodes)."""
    from lighthit.direct_ring import direct_ring
    from lighthit.shower.api import order0_nodes
    from lighthit.shower_nodes import NodeConfig
    from test_shower_nodes import synthetic_shower
    kernel = kernel4
    steps = synthetic_shower(size=4000).moved(translation=[12.0, 3.0, 0.0])
    base = ShowerConfig(basis=lh.ShowerBasis(cell_m=0.5), prompt=lh.PromptConfig(screen=False),
                        frequency_nodes=9, band_rank=2)
    origins = np.linalg.norm(kernel.detector.positions_m - [12.0, 3.0, 0.0], axis=1) * 1.4 / 0.3 - 20.0
    plain = transport_shower(kernel, steps, config=base, time_origin_ns=origins)
    nodes = transport_shower(kernel, steps, config=replace(base, nodes=NodeConfig()), time_origin_ns=origins)
    info = nodes.metadata["direct"]["nodes"]
    assert info["nodes"] < len(steps) / 4 and info["steps"] == len(steps)
    np.testing.assert_array_equal(nodes.charge_components_pe[:, 1:], plain.charge_components_pe[:, 1:])
    source, _ = order0_nodes(kernel, steps, NodeConfig())
    charge, bins, _ = direct_ring(kernel, source, origins, kernel.config.relative_time_edges_ns,
                                  config=base.ring)
    np.testing.assert_allclose(nodes.charge_components_pe[:, 0], charge, rtol=1e-12)
    np.testing.assert_allclose(nodes.components_pe[:, :, 0], bins, rtol=1e-12, atol=1e-30)


def test_selection_threshold_zero_takes_every_reachable_module():
    from lighthit.shower.api import _candidates

    used = np.array([True, False, True])
    zeros = np.zeros(3)
    candidate = _candidates(used, prompt_charge=zeros, predicted=zeros, late_charge=zeros,
                            extra=zeros, threshold=0.0, safety=2.0)
    assert np.array_equal(candidate, used)


def test_selection_adds_delayed_and_other_charge_to_the_criterion():
    from lighthit.shower.api import _candidates

    used = np.array([True, True, True])
    kwargs = dict(prompt_charge=np.full(3, 0.2), predicted=np.full(3, -0.1),
                  threshold=1.0, safety=2.0)
    base = _candidates(used, late_charge=np.zeros(3), extra=np.zeros(3), **kwargs)
    late = _candidates(used, late_charge=np.array([0.0, 0.6, 0.0]), extra=np.array([0.0, 0.0, 0.6]),
                       **kwargs)
    negative = _candidates(used, late_charge=np.array([0.0, -0.6, 0.0]), extra=np.zeros(3), **kwargs)
    assert not base.any()
    assert np.array_equal(late, [False, True, True])
    # the delayed charge counts by its modulus: a negative one does not hide an OM
    assert np.array_equal(negative, [False, True, False])


def test_cherenkov_weight_equals_c0_plus_c2_over_n_squared():
    from types import SimpleNamespace

    from lighthit.shower.api import _cherenkov_weight

    beta, n, c0 = np.array([0.99, 0.9, 0.6]), 1.34, np.array([3.0, 2.0, 1.0])
    c2 = -c0 / beta ** 2
    steps = SimpleNamespace(beta=beta, coefficient0=c0)
    expected = np.clip(c0 + c2 / n ** 2, 0, None)
    assert np.allclose(_cherenkov_weight(steps, n), expected, rtol=1e-12, atol=0)
    assert expected[2] == 0.0


def test_charge_level_legend_covers_every_level():
    from lighthit.shower.api import _CHARGE_LEVEL_LEGEND, _ChargeLevel

    assert set(_CHARGE_LEVEL_LEGEND) == set(_ChargeLevel)
    assert [int(level) for level in _ChargeLevel] == [0, 1, 2]


def test_clock_description_names_its_source():
    from lighthit.shower.api import _Clock

    origins = np.zeros(1)
    make = lambda **flags: _Clock(origins, origins, pass_to_prompt=False, **flags).description
    assert make(local=True, supplied=True, streamed=True).startswith("supplied")
    assert make(local=True, supplied=False, streamed=True).startswith("streamed")
    assert make(local=True, supplied=False, streamed=False).startswith("earliest local")
    assert make(local=False, supplied=False, streamed=False).startswith("earliest element")


def test_config_rejects_band_rank_outside_the_limit():
    import pytest

    with pytest.raises(ValueError, match="band_rank"):
        ShowerConfig(band_rank=10)
    with pytest.raises(ValueError, match="predictor_safety"):
        ShowerConfig(predictor_safety=0.5)


def test_relative_spectrum_interpolates_a_readout_grid_of_the_same_length():
    # S(omega) = omega on 0..1 rad/ns, read on a grid of the same length up to 0.5 rad/ns
    from lighthit.shower.api import _ShowerTables, _relative_spectrum
    omega = np.linspace(0.0, 1.0, 5)
    readout = np.linspace(0.0, 0.5, 5)
    tables = _ShowerTables(None, None, omega, readout, None, None, None)
    spectrum = (omega + 0j)[:, None]
    np.testing.assert_allclose(_relative_spectrum(spectrum, np.zeros(1), tables).real[:, 0], readout,
                               rtol=0, atol=1e-15)


def test_band_rank_limit_is_named_in_the_message():
    from lighthit.shower.api import MAX_BAND_RANK

    with pytest.raises(ValueError, match=f"1..{MAX_BAND_RANK} "):
        ShowerConfig(band_rank=MAX_BAND_RANK + 1)
    assert ShowerConfig(band_rank=MAX_BAND_RANK).band_rank == MAX_BAND_RANK


def test_order0_nodes_result_has_named_fields():
    from lighthit.direct_ring import example_kernel, example_step
    from lighthit.shower.api import order0_nodes
    from lighthit.shower_nodes import NodeConfig

    result = order0_nodes(example_kernel([[30., 0., 0.]]), example_step(), NodeConfig())
    assert result.metadata["basis"] == NodeConfig().basis.name
    assert len(result.elements) >= 1
