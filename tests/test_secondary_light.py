"""Orders 1 and >=2 of the secondaries of a muon together, against the separate calls of their parts."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import secondary_light as light  # noqa: E402
from lighthit.muon.settings import JointMuonConfig  # noqa: E402


class IsotropicPointStore:
    """Free spreading with absorption in the isotropic channel."""

    def bundle(self, kernel, indices):
        from lighthit.constants import C_VACUUM_M_PER_NS
        from lighthit.muon.track_ge2_primitive import uniform_ge2_bundle

        water = kernel.medium.sample(kernel.wavelength.wavelength_nm)
        return uniform_ge2_bundle(
            absorption_per_m=water['absorption_per_m'],
            speed_m_per_ns=C_VACUUM_M_PER_NS / water['group_index'],
            omega_per_ns=kernel.config.omega_per_ns[indices],
            acceptance_degree=len(kernel.acceptance()['alpha']) - 1,
            radial_window_m=kernel.config.radial_range_m)


def test_one_joint_packet_equals_separate_order_calls(tmp_path, secondary_glass):
    from lighthit.axial_source import AxisFrame
    from lighthit.muon.joint_source import compile_joint_source
    from lighthit.muon.muon_packets import PacketConfig, SourcePacket, example_muon_event
    from lighthit.muon.point_ge2 import apply_point_spectral
    from lighthit.muon.secondary_first import evaluate_secondary_first
    from lighthit.readout import inverse_bins
    from test_secondary_first import case

    kernel, _, _ = case(tmp_path, secondary_glass)
    event, ancestry = example_muon_event()
    selected = ancestry['element_family'] <= 2
    event = event.subset(selected)
    ancestry = dict(ancestry, element_family=ancestry['element_family'][selected])
    # Include the delayed step in the same packet so the route must use this partition.
    packet_settings = PacketConfig(prompt_delay_ns=float(event.start_ns.max()))
    settings = JointMuonConfig(
        primary_uid=1, packet_config=packet_settings, first_skip_epsilon=0., ge2_skip_epsilon=0.,
        ge2_operator='scalar', ge2_batch_points=0, ge2_blas_precision='float64')
    primary = SourcePacket('primary', np.flatnonzero(event.uid == 1), 1)
    shower = SourcePacket(kind='shower', indices=np.flatnonzero(event.uid != 1),
                          family_uid=2, root_energy_GeV=5.)
    ids, origins = np.array([1, 0]), np.array([.7, -.3])
    store = IsotropicPointStore()
    result = light.secondary_joint_transport(
        kernel=kernel, source=event, ancestry=ancestry, receiver_indices=ids,
        time_origin_ns=origins, ge2_store=store, config=settings)

    first = evaluate_secondary_first(
        kernel=kernel, full_source=event, packets=[primary, shower], receiver_indices=ids,
        time_origin_ns=origins, config=settings.first_prompt, radius_m=settings.prompt_radius_m,
        fuse_bands=settings.first_fuse_bands)
    waves = kernel.wavelength
    phase = kernel.medium.sample(waves.wavelength_nm)['phase_index']
    part = shower.source(event)
    frame = AxisFrame.of(part.field(0, phase_index=phase.max()))
    omega = kernel.config.omega_per_ns
    bundle = store.bundle(kernel, np.arange(len(omega)))
    source = compile_joint_source(
        part, waves.wavelength_nm, phase, frame=frame, degree=bundle['degree'],
        azimuthal_degree=kernel.config.azimuthal_degree, z_step_m=settings.ge2_z_step_m, mu_step=np.inf,
        tau_step_ns=settings.ge2_tau_step_ns, transverse_step_m=settings.ge2_transverse_step_m)
    scale = (waves.weight_nm[:, None] * kernel.detector.spectral_weight(waves.wavelength_nm)[:, None]
             * kernel.detector.effective_area_m2[ids][None, :])
    spectrum = apply_point_spectral(
        bundle=bundle, frame=frame, points_m=source.points_m, angular=source.angular,
        times_ns=source.times_ns, receivers_m=kernel.detector.positions_m[ids],
        looks=-kernel.detector.orientations[ids], alpha=kernel.acceptance()['alpha'], out_scale=scale,
        azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=kernel.config.radial_range_m,
        backend=settings.ge2_operator)
    bins = inverse_bins(omega, spectrum * np.exp(-1j * omega[:, None] * origins),
                        kernel.config.relative_time_edges_ns)

    assert len(result.metadata['packets']) == 1
    assert np.any(first.charge_pe > 0.) and np.all(spectrum[0].real > 0.)
    np.testing.assert_array_equal(result.first_charge_pe, first.charge_pe)
    np.testing.assert_array_equal(result.first_bins_pe, first.bins_pe)
    np.testing.assert_array_equal(result.spectrum_ge2_pe, spectrum)
    np.testing.assert_array_equal(result.ge2_charge_pe, spectrum[0].real)
    np.testing.assert_array_equal(result.ge2_bins_pe, bins)


def test_require_zero_frequency_refuses_a_grid_not_starting_at_zero():
    bad = SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([.1, .2])))
    with pytest.raises(ValueError, match='omega_per_ns'):
        light.require_zero_frequency(bad)


def test_the_bins_of_a_flash_hold_its_charge_on_the_clock_of_each_om():
    """S = q exp(i omega t0): all the charge is in the window of an OM whose clock starts just before t0."""
    omega = np.linspace(0., 1.2, 129)
    config = SimpleNamespace(omega_per_ns=omega, readout_omega_per_ns=None,
                             relative_time_edges_ns=np.array([-60., 20., 60.]))
    spectrum_pe = 2. * np.exp(1j * omega[:, None] * 500.) * np.exp(-(omega[:, None] * 5.)**2 / 2) * np.ones((1, 2))
    bins_pe = light.spectrum_bins(SimpleNamespace(config=config), spectrum_pe, np.array([500., 460.]))
    np.testing.assert_allclose(bins_pe, [[2., 0.], [0., 2.]], atol=1e-3)


def test_a_fold_of_another_precision_is_refused_with_its_reason(monkeypatch):
    from lighthit.muon.prepared_fold import PreparedFold
    wide = PreparedFold(bundle=dict(coefficients=np.zeros(2, complex)), fold=object())
    monkeypatch.setattr(light, "prepared_fold", lambda kernel, directory, bundle: wide)
    single = light.usable_fold(None, "fold", {}, config=JointMuonConfig(ge2_fold=True, ge2_blas_precision="float32"))
    assert single.bundle is None and "complex64" in single.reason
    double = JointMuonConfig(ge2_fold=True, ge2_blas_precision="float64")
    assert light.usable_fold(None, "fold", {}, config=double) is wide
