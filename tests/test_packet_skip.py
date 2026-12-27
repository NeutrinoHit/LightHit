"""Certified packet-receiver omission for grouped secondary Q1."""
from types import SimpleNamespace

import numpy as np
import pytest

from lighthit import prompt
from lighthit.phase_functions import HenyeyGreenstein
from lighthit.muon.packet_skip import (bound_constants, packet_first_bounds,
                                               seed_packets, select_skips)
from lighthit.muon.secondary_first import evaluate_secondary_first
from lighthit.muon.track_first_bounds import combined_first_scattering_segment_bounds
from lighthit.sources import SpectralLightElements
from test_secondary_first import case as secondary_case
from test_track_first_bounds import case as bound_case


def test_numba_bound_reproduces_combined_python_bound_for_one_band():
    kernel, _ = bound_case()
    rng = np.random.default_rng(4)
    n = 7
    direction = rng.normal(size=(n, 3)); direction /= np.linalg.norm(direction, axis=1)[:, None]
    beta = np.array([1., .999, .9, .8, 1., .75, .95])
    c0 = rng.uniform(1., 3., n)
    source = SpectralLightElements(rng.uniform(-5., 5., (n, 3)), direction,
        rng.uniform(.05, 4., n), c0, -c0/beta**2, beta, np.zeros(n), np.ones(n),
        np.arange(n), np.arange(n), cone_model='spectral')
    receivers = np.array([[30., 0., 0.], [0., 80., 10.], [-150., 20., -40.], [3., 2., 250.]])
    tables = prompt.spectral_tables(kernel)
    radius = kernel.receiver_contract()['radius_m']
    fast = packet_first_bounds(source, receivers, np.ones(len(receivers)), tables,
                               bound_constants(kernel), azimuth_nodes=0, receiver_radius_m=radius)
    refined = packet_first_bounds(source, receivers, np.ones(len(receivers)), tables,
                                  bound_constants(kernel), azimuth_nodes=16, receiver_radius_m=radius)
    assert np.all(refined <= fast)
    assert fast.shape == (1, len(receivers))
    for j, receiver in enumerate(receivers):
        slow, _ = combined_first_scattering_segment_bounds(kernel, source, receiver)
        np.testing.assert_allclose(fast[0, j], slow.sum(), rtol=1e-10)
        assert fast[0, j] >= slow.sum()


def test_selection_respects_certificate_seeds_and_unsupported_pairs():
    rng = np.random.default_rng(1)
    bounds = rng.lognormal(-8., 4., (40, 6))
    bounds[3, 2] = np.inf
    bounds[5, :] = 0.
    seed = seed_packets(bounds, .5)
    assert seed[3, 2] and not seed[5].any()
    assert np.all(seed[np.argmax(np.where(np.isfinite(bounds), bounds, 0.), axis=0), np.arange(6)])
    charge = rng.uniform(1e-3, 1., 6)
    skip = select_skips(bounds, rng.uniform(1., 100., 40), seed, charge, 1e-3)
    assert not (skip & seed).any() and not skip[3, 2] and skip[5].all()
    omitted = np.where(skip, bounds, 0.).sum(0)
    assert np.all(omitted <= 1e-3*charge)
    assert skip.sum() > 6


def test_computed_pairs_with_infinite_bounds_keep_a_finite_certificate(tmp_path,monkeypatch, secondary_glass):
    import lighthit.muon.secondary_skip as bounds_module
    kernel,source,packets=secondary_case(tmp_path, secondary_glass)
    def unsupported(elements,*,receivers_m,tables,**options):
        return np.full((len(tables['mut']),len(receivers_m)),np.inf)
    monkeypatch.setattr(bounds_module,'packet_first_bounds',unsupported)
    ids=np.array([0,1]);origins=np.zeros(2)
    expected,bins,_=evaluate_secondary_first(kernel,source,packets,ids,origins)
    with np.errstate(invalid='raise'):
        q,b,metadata=evaluate_secondary_first(kernel,source,packets,ids,origins,
            skip_epsilon=.001,skip_seed_fraction=.5)
    np.testing.assert_allclose(q,expected,rtol=3e-15)
    np.testing.assert_allclose(b,bins,rtol=3e-14,atol=1e-25)
    for row in metadata['packet_skip']['bands']:
        assert row['skipped_pairs']==0
        assert row['max_omitted_bound_over_seed_charge']==0.
        np.testing.assert_array_equal(row['omitted_bound_pe'],0.)


@pytest.mark.parametrize('epsilon', [1e-3, .5])
@pytest.mark.parametrize('fuse_bands',[False,True])
def test_skipping_route_is_certified_against_full_secondary_q1(tmp_path, epsilon,fuse_bands, secondary_glass):
    kernel, source, packets = secondary_case(tmp_path, secondary_glass)
    # A weak packet 250 m below both near modules, emitting away from them.
    far = SpectralLightElements(np.array([[11., 4., -250.]]), np.array([[0., 0., -1.]]),
        np.array([.15]), np.array([1e6]), np.array([-1e6]), np.array([1.]),
        np.array([5.]), np.array([5.5]), np.array([6]), np.array([4]), cone_model='spectral')
    source = SpectralLightElements(**{name: np.concatenate([getattr(source, name), getattr(far, name)])
        for name in ('start_m', 'direction', 'length_m', 'coefficient0', 'coefficient2', 'beta',
                     'start_ns', 'end_ns', 'row_index', 'uid')}, cone_model='spectral')
    from lighthit.muon.muon_packets import SourcePacket
    packets = packets + [SourcePacket('general', np.array([6]), 4)]
    ids = np.array([1, 0, 2]); origins = np.array([.7, -.3, 0.])
    import lighthit as lh
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=1e-6)
    q0, b0, _ = evaluate_secondary_first(kernel, source, packets, ids, origins, config=settings,fuse_bands=fuse_bands)
    q, b, meta = evaluate_secondary_first(kernel, source, packets, ids, origins, config=settings,
                                          skip_epsilon=epsilon, skip_seed_fraction=.3,fuse_bands=fuse_bands)
    skip = meta['packet_skip']
    assert skip['epsilon'] == epsilon and len(skip['bands']) > 0
    if not fuse_bands:assert len(skip['bands'])==9
    for band in skip['bands']:
        assert band['max_omitted_bound_over_seed_charge'] <= epsilon*(1+1e-9)
    # Omitted grouped Q1 is nonnegative mass below epsilon times the computed charge.
    assert np.all(q <= q0*(1+1e-12)+1e-30)
    assert np.all(q0-q <= epsilon*q*(1+1e-9)+1e-30)
    # Bins cover a finite window: their omitted L1 is bounded by the all-time
    # computed charge, not by the computed in-window bin sum.
    l1 = np.abs(b-b0).sum(1)
    assert np.all(l1 <= epsilon*q*(1+1e-9)+1e-30)
    if epsilon == .5:
        assert sum(band['skipped_pairs'] for band in skip['bands']) > 0


def test_remainder_bounds_do_not_depend_on_brightness_of_the_fused_source(tmp_path,monkeypatch, secondary_glass):
    from dataclasses import replace
    import lighthit.muon.secondary_skip as skip_module
    kernel,source,packets=secondary_case(tmp_path, secondary_glass)
    recorded=[];select=skip_module.select_skips
    def capture(*,bounds,**arguments):
        recorded.append(bounds.copy())
        return select(bounds=bounds,**arguments)
    monkeypatch.setattr(skip_module,'select_skips',capture)
    options=dict(fuse_bands=True,skip_epsilon=.001)
    evaluate_secondary_first(kernel,source,[packets[1]],np.array([0]),np.zeros(1),**options)
    before=recorded.copy();recorded.clear()
    c0=source.coefficient0.copy();c2=source.coefficient2.copy()
    c0[1]*=1000;c2[1]*=1000
    changed=replace(source,coefficient0=c0,coefficient2=c2)
    evaluate_secondary_first(kernel,changed,[packets[1]],np.array([0]),np.zeros(1),**options)
    assert len(before)==len(recorded)>1
    assert np.any(recorded[0]>100*before[0])
    for a,b in zip(before[1:],recorded[1:]):np.testing.assert_array_equal(a,b)


@pytest.mark.parametrize('rho',[3.,30.])
def test_visible_cap_line_bound_exceeds_independent_sphere_entry_integral(rho):
    from lighthit.muon.packet_skip import _yukawa_upper
    # Uniform track, isotropic scattering, unit area/acceptance. Integrate
    # emission position, cone azimuth, first flight and the visible sphere cap.
    n=1.34;R=.216;mu=.05;mus=.02;length=100.;sine=np.sqrt(1-1/n**2)
    c0=length/(1-1/n**2)
    source=SpectralLightElements(np.array([[0.,0.,-length/2]]),np.array([[0.,0.,1.]]),
        np.array([length]),np.array([c0]),np.array([-c0]),np.ones(1),np.zeros(1),
        np.array([length/.299792458]),np.zeros(1,int),np.zeros(1,int),cone_model='spectral')
    tables=dict(wavelength_nm=np.array([450.]),phase_index=np.array([n]),mut=np.array([mu]),
        mus=np.array([mus]),s0w=np.ones(1),s2w=np.array([1/n**2]))
    bound=packet_first_bounds(source,np.array([[rho,0.,0.]]),np.ones(1),tables,(0.,1.,1/(4*np.pi)),receiver_radius_m=R)[0,0]
    previous=4*mus/(8*np.pi*sine)*_yukawa_upper(rho-R,mu/sine,mu)
    assert bound<previous
    ax,aw=np.polynomial.legendre.leggauss(32);fx,fw=np.polynomial.legendre.leggauss(192)
    cx,cw=np.polynomial.legendre.leggauss(8);cap_t=(cx+1)/2;cap_w=cw/2
    phi=2*np.pi*(np.arange(64)+.5)/64
    directions=np.column_stack((sine*np.cos(phi),sine*np.sin(phi),np.full(len(phi),1/n)))
    t=(fx+1)/2;ell=rho*t/(1-t);lw=fw/2*rho/(1-t)**2
    result=0.
    for a,w in zip(ax*length/2,aw*length/2):
        target=np.array([rho,0.,-a]);along=directions@target
        discriminant=along**2-(target@target-R*R)
        entry=np.where((along>0)&(discriminant>=0),along-np.sqrt(np.maximum(0.,discriminant)),np.inf)
        delta=target-directions[:,None,:]*ell[None,:,None];distance=np.linalg.norm(delta,axis=2)
        outside=(distance>R)&(ell[None,:]<entry[:,None])
        d=np.maximum(distance,R);x=(R/d)**2
        width=x/(1+np.sqrt(np.maximum(0.,1-x)))
        u=1-width[:,:,None]*(1-cap_t)
        flight=d[:,:,None]*u-np.sqrt(np.maximum(0.,R*R-d[:,:,None]**2*(1-u)*(1+u)))
        probability=.5*width*np.sum(cap_w*np.exp(-mu*flight),axis=2)
        result+=w*np.sum(lw[None,:]*mus*np.exp(-mu*ell)[None,:]*probability*outside)/len(phi)/(np.pi*R*R)
    assert 0<result<=bound


def test_packet_bounds_exceed_each_packet_q1_on_spectral_kernel(tmp_path, secondary_glass):
    kernel, source, packets = secondary_case(tmp_path, secondary_glass)
    import lighthit as lh
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=0.)
    ids = np.array([1, 0]); origins = np.zeros(2)
    tables = prompt.spectral_tables(kernel)
    common = source.beta*tables['phase_index'].max() > 1.
    positions = kernel.detector.positions_m[ids]; areas = kernel.detector.effective_area_m2[ids]
    for packet in packets[1:]:
        q, _, _ = evaluate_secondary_first(kernel, source, [packet], ids, origins, config=settings)
        selected = np.sort(packet.indices[common[packet.indices]])
        bound = packet_first_bounds(source.subset(np.isin(np.arange(len(source)), selected)),
                                    positions, areas, tables, bound_constants(kernel),
                                    receiver_radius_m=kernel.receiver_contract()['radius_m']).sum(0)
        assert np.all(q <= bound)


@pytest.mark.parametrize('receiver', [[40., 0., 20.], [180., 0., -50.], [20., 0., 100.],
                                      [0., 60., 52.], [-30., 25., 5.], [3., 1., 300.]])
@pytest.mark.parametrize('frozen_phase',[None,1.2])
def test_azimuth_bound_exceeds_independent_single_scattering_integral(receiver,frozen_phase):
    # Independent quadrature over segment position, Cherenkov azimuth and the
    # first flight; HG, exact attenuation and constant unit acceptance.
    from dataclasses import replace
    kernel, source = bound_case()
    source = replace(source, start_m=np.zeros((1, 3)), length_m=np.array([.2]),
                     coefficient0=np.array([.2]), coefficient2=np.array([-.2]))
    if frozen_phase is not None:source=replace(source,cone_model='frozen',reference_phase_index=frozen_phase)
    tables = prompt.spectral_tables(kernel)
    mus, mut, g = tables['mus'][0], tables['mut'][0], .9
    photons = .2*tables['s0w'][0]-.2*tables['s2w'][0]
    cone = 1/(1.34 if frozen_phase is None else frozen_phase); sincone = np.sqrt(1-cone**2)
    px, pw = np.polynomial.legendre.leggauss(256); phi = np.pi*(px+1); pw = pw/2
    ax, aw = np.polynomial.legendre.leggauss(8)
    y, v = np.polynomial.legendre.leggauss(400); t = (y+1)/2
    ell = 40*t/(1-t)**2; lw = v/2*40*(1+t)/(1-t)**3
    directions = np.column_stack((sincone*np.cos(phi), sincone*np.sin(phi), np.full(len(phi), cone)))
    value = 0.
    for a, w in zip((ax+1)*.1, aw*.1/.2):
        R = np.array(receiver)-np.array([0., 0., a])
        last = R-directions[:, None, :]*ell[None, :, None]
        d = np.linalg.norm(last, axis=2)
        chi = np.sum(directions[:, None, :]*last, axis=2)/d
        p = (1-g*g)/(4*np.pi*(1+g*g-2*g*chi)**1.5)
        value += w*np.sum(pw[:, None]*lw[None, :]*mus*np.exp(-mut*(ell[None, :]+d))*p/d**2)
    value *= photons
    bound = packet_first_bounds(source, np.array([receiver]), np.ones(1), tables,
                                bound_constants(kernel), azimuth_nodes=16)[0, 0]
    old = packet_first_bounds(source, np.array([receiver]), np.ones(1), tables,
                              bound_constants(kernel), azimuth_nodes=0)[0, 0]
    assert bound >= value and bound <= old


def test_joint_config_skip_options_are_validated():
    from lighthit.muon.joint_muon import JointMuonConfig
    JointMuonConfig(first_skip_epsilon=1e-3,
                    ge2_backend='joint', ge2_skip_epsilon=1e-3, ge2_skip_safety=3.)
    assert JointMuonConfig().ge2_blas_precision == 'float32'
    for options in [dict(first_skip_epsilon=1.),
                    dict(ge2_backend='basis', ge2_skip_epsilon=1e-3),
                    dict(ge2_backend='joint', ge2_skip_epsilon=1e-3, ge2_skip_safety=.5),
                    dict(ge2_backend='joint', ge2_skip_epsilon=-1e-3)]:
        with pytest.raises(ValueError):
            JointMuonConfig(**options)


@pytest.mark.parametrize('epsilon', [0., 1e-3])
def test_band_fusion_route_runs_and_reports_units(tmp_path, epsilon, secondary_glass):
    import lighthit as lh
    kernel, source, packets = secondary_case(tmp_path, secondary_glass)
    ids = np.array([1, 0, 2]); origins = np.array([.7, -.3, 0.])
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=1e-6)
    q0, b0, _ = evaluate_secondary_first(kernel, source, packets, ids, origins, config=settings)
    q, b, meta = evaluate_secondary_first(kernel, source, packets, ids, origins, config=settings,
                                          fuse_bands=True, skip_epsilon=epsilon)
    assert meta['fused_bands']['bands'] == list(range(9))
    assert np.all(np.isfinite(q)) and np.all(np.isfinite(b))
    # Fusion is an approximation; it must stay close on this small case.
    near = q0 > 1e-3*q0.max()
    np.testing.assert_allclose(q[near], q0[near], rtol=.1)
    if epsilon:
        assert all(row['max_omitted_bound_over_seed_charge'] <= epsilon*(1+1e-9)
                   for row in meta['packet_skip']['bands'])


def test_ge2_batch_options_are_validated():
    from lighthit.muon.joint_muon import JointMuonConfig
    JointMuonConfig(ge2_backend='joint', ge2_operator='blas', ge2_batch_points=2000, ge2_blas_precision='float32')
    for options in [dict(ge2_backend='joint', ge2_operator='scalar', ge2_batch_points=100),
                    dict(ge2_backend='joint', ge2_operator='blas', ge2_batch_points=-1),
                    dict(ge2_backend='joint', ge2_operator='blas', ge2_blas_precision='half')]:
        with pytest.raises(ValueError):
            JointMuonConfig(**options)


def test_multi_source_blas_equals_sum_of_single_calls():
    # Synthetic pack: random coefficients on a log-radius grid; two frames.
    from lighthit.muon.point_ge2_blas import apply_point_spectral_blas, apply_point_spectral_blas_multi
    rng = np.random.default_rng(7)
    degree, nlam, nfreq = 3, 2, 5
    pair_lambda = np.array([0, 1, 1, 2, 2, 2, 3, 3, 3, 3]); pair_mu = np.array([0, 0, 1, 0, 1, 2, 0, 1, 2, 3])
    log_r = np.linspace(np.log(1.), np.log(400.), 12)
    coefficients = (rng.normal(size=(nlam, 11, degree+1, 10, 4, nfreq))
                    + 1j*rng.normal(size=(nlam, 11, degree+1, 10, 4, nfreq))).astype(np.complex64)
    bundle = dict(degree=degree, acceptance_degree=3, pair_lambda=pair_lambda, pair_mu=pair_mu,
                  omega=np.linspace(0, 1., nfreq), log_r=log_r, phase='flight',
                  absorption=np.array([.02, .03]), speed=np.array([.22, .21]), coefficients=coefficients)
    width = int(np.sum([2*min(l, 2)+1 for l in range(degree+1)]))
    receivers = rng.uniform(-60, 60, (5, 3)); looks = rng.normal(size=(5, 3)); looks /= np.linalg.norm(looks, axis=1)[:, None]
    alpha = np.array([1., .5, .2, .05]); scale = rng.uniform(.5, 1., (nlam, 5))
    items = []
    for shift in (np.zeros(3), np.array([10., -5., 3.])):
        frame = SimpleNamespace(centre_m=shift, rotate=lambda v: np.asarray(v))
        items.append((frame, rng.normal(size=(6, 3))*4+shift, rng.normal(size=(nlam, 6, width)),
                      rng.uniform(0., 50., 6), np.array([0, 2, 3, 4])))
    total = np.zeros((nfreq, 5), complex)
    for frame, pts, ang, clocks, targets in items:
        total[:, targets] += apply_point_spectral_blas(bundle, frame, pts, ang, clocks, receivers[targets], looks[targets],
                                                       alpha, scale[:, targets], azimuthal_degree=2, radial_window_m=(3., 300.))
    for precision, tol in (('float64', 1e-12), ('float32', 1e-5)):
        multi = apply_point_spectral_blas_multi(bundle, items, receivers, looks, alpha, scale, azimuthal_degree=2,
                                                radial_window_m=(3., 300.), precision=precision)
        assert np.abs(multi-total).max() <= tol*np.abs(total).max()


@pytest.mark.parametrize('g', [0., .5, .9])
def test_scalar_kernels_equal_the_numpy_bounds_of_track_first_bounds(g):
    from lighthit.muon.packet_skip import _hg_angle_upper, _yukawa_upper
    from lighthit.muon.track_first_bounds import (hg_angle_integral_over_sine_upper,
                                                  yukawa_convolution_elementary_upper)
    theta = np.array([1e-3, .3, 1.2, np.pi / 2, 3., np.pi - 1e-6, np.pi - 1e-9])
    expected = hg_angle_integral_over_sine_upper(theta, g)
    for t, e in zip(theta, expected):
        np.testing.assert_allclose(_hg_angle_upper(t, g), e, rtol=1e-9)
    assert _hg_angle_upper(0., g) == np.inf
    for rho in (.5, 3., 40.):
        np.testing.assert_allclose(
            _yukawa_upper(rho, .15, .05),
            yukawa_convolution_elementary_upper(np.array(rho), np.array(.15), np.array(.05)),
            rtol=1e-12)
    assert _yukawa_upper(0., .15, .05) == np.inf


@pytest.mark.parametrize('backward', [1.0001e-5, 3e-5, 1e-4, 1e-3, 1e-2])
def test_hg_angle_bound_near_the_antipode_is_within_the_rounding_margin(backward):
    """x/sin(x) with x = pi - theta taken exactly: pi - fl(pi) = sin(fl(pi)) to double precision.
    ``math.pi - theta`` alone misses it and puts H low by 1.2e-16/x relative."""
    from lighthit.muon.packet_skip import ROUNDING_MARGIN, _hg_angle_upper
    g = .9
    theta = np.pi - backward
    x = (np.pi - theta) + np.sin(np.pi)
    v = np.sin(theta / 2)
    d0 = np.sqrt((1 - g) ** 2 + 4 * g * v * v)
    d1 = 1 + g
    exact = (1 - g * g) / (4 * np.pi) * x / np.sin(x) * (1 + v) / (d1 * d0 * (d0 + v * d1))
    assert abs(_hg_angle_upper(theta, g) / exact - 1) < 0.1 * ROUNDING_MARGIN


def test_ray_bound_has_both_candidates_and_closes_at_the_cone():
    from lighthit.muon.packet_skip import _hg_angle_upper, _ray_bound
    g, mu_s, mu_t, delta, r = .9, .02, .06, .4, 25.
    kappa = 1 - np.cos(delta)
    distance = r * np.sin(delta)
    phase = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * np.cos(delta)) ** 1.5)
    first = mu_s * phase * np.exp(-mu_t * r) / (mu_t * kappa * distance ** 2)
    second = mu_s * np.exp(-mu_t * r) / r * _hg_angle_upper(delta, g)
    np.testing.assert_allclose(_ray_bound(delta, r, mu_s, mu_t, g), min(first, second), rtol=1e-14)
    assert _ray_bound(1e-13, r, mu_s, mu_t, g) == np.inf
    assert _ray_bound(delta, 0., mu_s, mu_t, g) == np.inf


def test_frozen_cone_factors_reproduce_the_ray_bound_to_rounding():
    from lighthit.muon.packet_skip import (_element_seen_from_receiver, _frozen_cone,
                                           _ray_bound)
    g, mu_s, mu_t = .9, .02, .06
    seen = _element_seen_from_receiver(np.zeros(3), np.array([0., 0., 1.]), 2.,
                                       np.array([30., 0., 4.]), .2)
    frozen = _frozen_cone(1.34, g, seen)
    assert frozen.separation > 0
    band = mu_s * np.exp(-mu_t * seen.surface_r_min_m) * min(frozen.ray_near_factor / mu_t, frozen.ray_far_factor)
    np.testing.assert_allclose(band, _ray_bound(frozen.separation, seen.surface_r_min_m,
                                                mu_s, mu_t, g), rtol=1e-12)
    assert _frozen_cone(.9, g, seen) == (0., 0., 0., 0., 0.)


def test_element_geometry_of_an_om_beside_and_beyond_the_element():
    from lighthit.muon.packet_skip import _element_seen_from_receiver
    along = np.array([0., 0., 1.])
    beside = _element_seen_from_receiver(np.zeros(3), along, 2., np.array([3., 0., 1.]), 0.)
    assert (beside.rho_m, beside.r_min_m, beside.cap) == (3., 3., 0.)
    beyond = _element_seen_from_receiver(np.zeros(3), along, 2., np.array([3., 0., 6.]), 1.)
    np.testing.assert_allclose(beyond.r_min_m, 5.)
    np.testing.assert_allclose(beyond.surface_r_min_m, 4.)
    np.testing.assert_allclose(beyond.cap, np.arcsin(1 / 5))
    np.testing.assert_allclose(beyond.theta_low, np.arctan2(3., 6.))
    np.testing.assert_allclose(beyond.theta_high, np.arctan2(3., 4.))


def test_bound_constants_and_azimuth_partition():
    from types import SimpleNamespace
    from lighthit.muon.packet_skip import azimuth_partition
    kernel = SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(.9)),
                             acceptance=lambda: {'alpha': [1., -2., .5]})
    constants = bound_constants(kernel)
    np.testing.assert_allclose(constants.acceptance_max, (1 + 3 * 2 + 5 * .5) / (4 * np.pi))
    np.testing.assert_allclose(constants.phase_max, 1.9 / (4 * np.pi * .01))
    backward = SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(-.1)),
                               acceptance=lambda: {'alpha': [1.]})
    with pytest.raises(ValueError, match='0 <= g < 1'):
        bound_constants(backward)
    partition = azimuth_partition(8)
    np.testing.assert_allclose(partition.weight.sum(), 1.)
    assert len(azimuth_partition(0).cos_phi) == 0


def test_a_receiver_on_the_line_of_the_element_has_no_bound_and_input_is_checked():
    from lighthit.sources import SpectralLightElements
    element = SpectralLightElements(np.zeros((1, 3)), np.array([[0., 0., 1.]]), np.ones(1),
        np.ones(1), -np.ones(1), np.ones(1), np.zeros(1), np.ones(1), np.zeros(1, int),
        np.zeros(1, int), cone_model='spectral')
    tables = dict(wavelength_nm=np.array([450.]), phase_index=np.array([1.34]),
                  mus=np.array([.02]), mut=np.array([.05]), s0w=np.ones(1), s2w=np.array([.5]))
    constants = (.9, 1 / (4 * np.pi), 190 / (4 * np.pi))
    bound = packet_first_bounds(element, [[0., 0., 3.]], [1.], tables, constants)
    assert np.isfinite(bound).all()
    on_line = packet_first_bounds(element, [[0., 0., .5]], [1.], tables, constants)
    assert on_line[0, 0] == np.inf
    with pytest.raises(ValueError, match='radii'):
        packet_first_bounds(element, [[3., 0., 0.]], [1.], tables, constants, receiver_radius_m=-1.)


def test_certificate_limits_zero_seed_charge_and_slack():
    from lighthit.muon.secondary_skip import CERTIFICATE_ROUNDOFF, check_certificate
    seed = np.array([10., 0.])
    assert check_certificate(np.array([1., 0.]), seed, epsilon=.1) == pytest.approx(.1)
    # exactly at the bound the roundoff slack lets the check pass; beyond the slack it fails
    assert check_certificate(np.array([1. + 1e-12, 0.]), seed, epsilon=.1) > .1
    with pytest.raises(RuntimeError):
        check_certificate(np.array([1. * (1 + 10 * CERTIFICATE_ROUNDOFF), 0.]), seed, epsilon=.1)
    with pytest.raises(RuntimeError):  # an omitted bound at an OM without a seed charge
        check_certificate(np.array([0., 1e-30]), seed, epsilon=.1)
