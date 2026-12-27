"""Order 1 of the soft secondaries of a muon as one luminous line (``lighthit.muon.halo_line``)."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh  # noqa: E402
from lighthit.muon import halo_line as hl  # noqa: E402
from lighthit.muon.line_light import LineOptics  # noqa: E402
from lighthit.muon.settings import JointMuonConfig  # noqa: E402
from lighthit.muon.muon_packets import axial_packets, example_muon_event, partition_muon  # noqa: E402
from lighthit.muon.secondary_first import evaluate_secondary_first  # noqa: E402
from lighthit.muon.secondary_parts import SecondaryReceivers, secondary_receivers  # noqa: E402
from lighthit.prompt import spectral_tables  # noqa: E402
from lighthit.single import single_spectrum  # noqa: E402
from test_secondary_first import case  # noqa: E402

MEDIUM = lh.Medium(0.04, 0.05, 0.7, 1.35)
OPTICS = dict(mus=np.array([MEDIUM.scattering_per_m]), speed=np.array([MEDIUM.speed_m_per_ns]),
              mut=np.array([MEDIUM.scattering_per_m + MEDIUM.absorption_per_m]))
EDGES = np.arange(0., 4001., 5.)
Z_AXIS = np.array([0., 0., 1.])


def flashes(z_m, light, angular, track=(-200., 200.)):
    """A line along z whose light leaves the points ``z_m``."""
    ends = np.array(track)
    z_m, share = np.asarray(z_m, float), np.cumsum(light) / np.sum(light)
    return hl.HaloLine(axis=Z_AXIS, z_m=ends, points_m=ends[:, None] * Z_AXIS, times_ns=ends / .299792458,
                       light_z_m=np.ravel(np.column_stack((z_m - 1e-6, z_m))),
                       light=np.ravel(np.column_stack((np.r_[0., share[:-1]], share))),
                       photons=np.ones(1), angular=angular)


def oms(positions, looks=None):
    positions = np.atleast_2d(np.asarray(positions, float))
    looks = np.tile(-Z_AXIS, (len(positions), 1)) if looks is None else np.atleast_2d(np.asarray(looks, float))
    return SecondaryReceivers(indices=np.arange(len(positions)), positions_m=positions, looks=looks,
                              areas_m2=np.ones(len(positions)), origins_ns=np.full(len(positions), -1000.))


def optics(acceptance=(1.,), glass_radius_m=1e-4):
    return LineOptics(tables=OPTICS, acceptance=np.array(acceptance), edges_ns=EDGES, phase_function=MEDIUM.phase_function,
                      glass_radius_m=glass_radius_m)


def transport(line, receivers, acceptance=(1.,), refine=1):
    return hl.line_order1(line, receivers, optics(acceptance), reach_m=400., refine=refine)


def order1_of_the_formula(line, om_m, look, optics):
    """Charge of one OM: the formula of step 3 on the nodes of step 4, for a line along z."""
    nodes, radius = hl.halo_nodes(optics.phase_function), optics.glass_radius_m
    # cells of equal eta along the line, their light and their middles
    across = np.hypot(*om_m[:2])
    low, high = np.arcsinh((line.light_z_m[[0, -1]] - om_m[2]) / across)
    cells = int(np.ceil((high - low) / nodes.cell_eta))
    eta = np.linspace(low, high, 2 * cells + 1)
    light = np.diff(np.interp(om_m[2] + across * np.sinh(eta[::2]), line.light_z_m, line.light))
    middles = np.array([0., 0., 1.]) * (om_m[2] + across * np.sinh(eta[1::2]))[:, None]

    charge = 0.
    for source, emitted in zip(middles, light):
        # frame (to the OM, two perpendiculars) and the triangle of every node
        r = np.linalg.norm(om_m - source)
        e = (om_m - source) / r
        side = np.cross(e, Z_AXIS) / np.linalg.norm(np.cross(e, Z_AXIS))
        chi, x, phi = np.meshgrid(nodes.chi_rad, nodes.x, np.arctan2(nodes.sin_phi, nodes.cos_phi), indexing="ij")
        gamma, alpha = .5 * chi * (1. + x), .5 * chi * (1. - x)
        s, rho = r * np.sin(alpha) / np.sin(chi), r * np.sin(gamma) / np.sin(chi)
        normal = np.cos(phi)[..., None] * side + np.sin(phi)[..., None] * np.cross(e, side)
        photon = np.cos(gamma)[..., None] * e + np.sin(gamma)[..., None] * normal
        arrival = np.cos(alpha)[..., None] * e - np.sin(alpha)[..., None] * normal

        mu_nodes = np.linspace(-1., 1., len(line.angular))
        angular = np.interp(photon[..., 2], mu_nodes, line.angular)
        acceptance = np.polynomial.polynomial.polyval(arrival @ look, optics.acceptance)
        blocked = (np.cos(gamma) > 0.) & (r * np.sin(gamma) < radius) & (s > r * np.cos(gamma))
        outside = (rho > radius) & ~blocked
        solid = 2. / (1. + np.sqrt(1. - np.minimum(radius / rho, 1.)**2))
        ring = np.where(outside, angular * acceptance * solid, 0.) * nodes.weight[:, :, None]
        for photons, mus, mut in zip(line.photons, optics.tables["mus"], optics.tables["mut"]):
            charge += emitted / r * photons * mus * np.sum(ring * np.exp(-mut * (s + rho - 2. / 3. * radius)))
    return charge


def test_the_compiled_sum_is_the_formula():
    """The line ends at 10 m along z from the OM: farther the loop counts the azimuth from another direction."""
    angular = hl.ring_distribution(cos_psi=np.linspace(.6, 1., 40), cos_cone=np.full(40, .75), light=np.ones(40))
    line = flashes(np.linspace(-3., 17., 201), np.ones(201), angular)
    om_m, look, water = np.array([3., 4., 7.]), np.array([.6, 0., -.8]), optics((.3, .5, .2), glass_radius_m=.2)
    compiled = hl.line_order1(line, oms(om_m, look), water, reach_m=400.)
    assert compiled.charge_pe[0] == pytest.approx(order1_of_the_formula(line, om_m, look, water), rel=1e-10)


@pytest.mark.parametrize("theta", [.4, 1.3, 2.6])
def test_a_point_of_the_line_is_the_mean_of_directed_pencils(theta):
    """Sum over the emission sphere of the order-1 fluence of one pencil: shares no code with the line."""
    r, mu = 12., np.linspace(-1., 1., hl.ANGULAR_NODES)
    angular = .5 * (1. + .8 * mu)
    x, w = np.polynomial.legendre.leggauss(40)
    gamma, w = .5 * np.pi * (x + 1.), .5 * np.pi * w
    fluence = np.array([single_spectrum([0.], r, np.cos(a), MEDIUM)[0][0].real for a in gamma])
    # the azimuthal mean of a linear W around the direction to the OM
    expected = np.sum(w * np.sin(gamma) * fluence * .5 * (1. + .8 * np.cos(gamma) * np.cos(theta)))
    om = r * np.array([np.sin(theta), 0., np.cos(theta)])
    light = transport(flashes([0.], [1.], angular), oms(om), refine=3)
    assert light.charge_pe[0] == pytest.approx(expected, rel=2e-3)
    assert light.bins_pe[0].sum() == pytest.approx(light.charge_pe[0], rel=1e-12)


def test_the_steps_of_the_integrals_are_converged():
    z = np.linspace(-100., 100., 4001)
    angular = hl.ring_distribution(cos_psi=np.linspace(.5, 1., 50), cos_cone=np.full(50, .75), light=np.ones(50))
    receivers = oms([[2., 0., 0.], [10., 5., 20.], [0., 40., -30.], [80., 0., 130.]])
    line = flashes(z, np.ones(len(z)), angular)
    route, fine = (transport(line, receivers, (.3, .5, .2), refine=n).charge_pe for n in (1, 3))
    np.testing.assert_allclose(route, fine, rtol=1e-2)


def test_the_response_is_linear_in_the_light_along_the_track():
    receivers, angular = oms([[6., 0., 3.], [0., 25., -9.]]), np.full(hl.ANGULAR_NODES, .5)
    one, two = (transport(flashes([z], [1.], angular), receivers).charge_pe for z in (-4., 11.))
    both = transport(flashes([-4., 11.], [1., 3.], angular), receivers, refine=6).charge_pe
    np.testing.assert_allclose(both, .25 * one + .75 * two, rtol=1e-2)


def test_an_om_sees_more_when_it_looks_at_the_track():
    angular = np.full(hl.ANGULAR_NODES, .5)
    towards, away = transport(flashes([0.], [1.], angular), oms([[9., 0., 0.]] * 2, [[1., 0., 0.], [-1., 0., 0.]]),
                              (.5, .5)).charge_pe
    assert towards > 3. * away > 0.


def test_no_light_arrives_before_the_straight_path():
    light = transport(flashes([0.], [1.], np.full(hl.ANGULAR_NODES, .5)), oms([[30., 0., 0.]]))
    first = EDGES[np.flatnonzero(light.bins_pe[0])[0]]
    straight = 30. / MEDIUM.speed_m_per_ns + 1000.
    assert straight - 5. <= first <= straight + 5.


def test_line_keeps_the_light_of_every_band_and_counts_the_threshold(tmp_path):
    kernel, source, _ = case(tmp_path)
    tables, steps = spectral_tables(kernel), np.array([1, 2, 3])
    line = hl.compile_halo_line(source, steps, primary_uid=0, tables=tables)
    expected = [sum(max(tables["s0w"][b] * source.coefficient0[i] + tables["s2w"][b] * source.coefficient2[i], 0.)
                    for i in steps if source.beta[i] * n > 1.) for b, n in enumerate(tables["phase_index"])]
    np.testing.assert_allclose(line.photons, expected, rtol=1e-13)
    assert line.light[0] == 0. and line.light[-1] == 1. and np.all(np.diff(line.light) >= 0.)
    assert np.trapezoid(line.angular, dx=2. / (hl.ANGULAR_NODES - 1)) == pytest.approx(1., rel=1e-13)
    assert hl.compile_halo_line(source, np.array([3]), primary_uid=0, tables=tables) is None      # beta = 0.4


def test_ring_distribution_has_the_mean_cosine_of_the_cones():
    cosine, ring, light = np.array([1., .6, -.2]), np.array([.75, .8, .74]), np.array([1., 2., .5])
    w = hl.ring_distribution(cos_psi=cosine, cos_cone=ring, light=light)
    mu = np.linspace(-1., 1., hl.ANGULAR_NODES)
    assert np.trapezoid(w * mu, mu) == pytest.approx(np.average(cosine * ring, weights=light), abs=1e-3)


def test_line_agrees_with_the_grouped_order1_of_electrons_around_the_muon(tmp_path, secondary_glass):
    """Rings of 48 electrons every 5 cm, through the glass tables and as a line.

    One tilt for all electrons: the sample is then uniform along the track and
    in azimuth, and the two answers differ by their own errors.
    """
    from lighthit.muon.muon_packets import SourcePacket
    kernel, source, _ = case(tmp_path, secondary_glass)
    tilt, per_ring, rings = .8, 48, 1200
    n, ring = per_ring * rings, np.arange(per_ring * rings) // per_ring
    azimuth = 2. * np.pi * (np.arange(n) + .5 * (ring % 2)) / per_ring
    muon = dict(start=np.array([[0., 0., -20.], [0., 0., 10.]]), direction=np.tile(Z_AXIS, (2, 1)))
    direction = np.column_stack((np.sin(tilt) * np.cos(azimuth), np.sin(tilt) * np.sin(azimuth),
                                 np.full(n, np.cos(tilt))))
    start = np.vstack((muon["start"], (-20. + 60. / rings * ring)[:, None] * Z_AXIS))
    time = (start[:, 2] + 20.) / .299792458
    c0, length = np.r_[2e7, 2e7, np.full(n, 1e5)], np.r_[30., 30., np.full(n, .01)]
    event = lh.SpectralLightElements(
        start_m=start, direction=np.vstack((muon["direction"], direction)), length_m=length, coefficient0=c0,
        coefficient2=-c0, beta=np.ones(n + 2), start_ns=time, end_ns=time + length / .299792458,
        row_index=np.arange(n + 2), uid=np.r_[0, 0, np.ones(n, int)], cone_model="spectral")
    halo, ids, origins = np.arange(2, n + 2), np.arange(2), np.zeros(2)
    steps = evaluate_secondary_first(
        kernel, event, [SourcePacket("primary", np.arange(2), 0), SourcePacket("soft", halo)], ids, origins,
        config=lh.PromptConfig(element_method="grouped", screen=False, batch_charge_tolerance_pe=1e-6))
    water = LineOptics.of(kernel)
    edges = water.edges_ns
    line = hl.line_order1(hl.compile_halo_line(event, halo, primary_uid=0, tables=water.tables),
                          secondary_receivers(kernel, ids, origins), water, reach_m=400., refine=3)
    np.testing.assert_allclose(line.charge_pe, steps.charge_pe, rtol=.02)
    assert np.abs(line.bins_pe - steps.bins_pe).sum() < .02 * steps.bins_pe.sum()
    middle = .5 * (edges[1:] + edges[:-1])
    np.testing.assert_allclose(*((light.bins_pe @ middle) / light.bins_pe.sum(axis=1) for light in (line, steps)),
                               atol=.3)


def test_every_secondary_step_is_in_the_line_or_in_one_packet():
    event, ancestry = example_muon_event()
    packets = partition_muon(event, ancestry, primary_uid=1)
    for energy in (0., .5, 10.):
        halo = hl.halo_steps(packets, energy)
        rest = axial_packets(event, packets, primary_uid=1, length_m=5., family_GeV=10., left_out=halo)
        np.testing.assert_array_equal(np.sort(np.r_[halo, np.concatenate([p.indices for p in rest])]),
                                      np.arange(len(event)))
    with pytest.raises(ValueError, match="stay"):
        axial_packets(event, packets, primary_uid=1, length_m=5., family_GeV=1., left_out=hl.halo_steps(packets, 10.))


def test_late_and_hadronic_steps_never_join_the_line():
    event, ancestry = example_muon_event()
    late = {8}
    assert not late & set(hl.halo_steps(partition_muon(event, ancestry, primary_uid=1), np.inf).tolist())
    hadronic = dict(ancestry, pdgid=np.full_like(ancestry["pdgid"], 211))
    assert not len(hl.halo_steps(partition_muon(event, hadronic, primary_uid=1), np.inf))


def stopped_muon(delay_ns):
    """The example event whose last soft electron is born ``delay_ns`` after the front, as from the decay of the muon."""
    event, ancestry = example_muon_event()
    start_ns, end_ns, root_ns = event.start_ns.copy(), event.end_ns.copy(), ancestry["start_ns"].copy()
    for times in (start_ns, end_ns):
        times[10] += delay_ns
    root_ns[2] += delay_ns
    return replace(event, start_ns=start_ns, end_ns=end_ns), dict(ancestry, start_ns=root_ns)


def test_a_family_born_late_never_joins_the_line():
    assert hl.halo_steps(partition_muon(*stopped_muon(9.9), primary_uid=1), 1.).tolist() == [9, 10]
    late = partition_muon(*stopped_muon(2000.), primary_uid=1)
    assert [(p.kind, p.indices.tolist(), p.born_late) for p in late if p.kind == "soft"] == [
        ("soft", [9], False), ("soft", [10], True)]
    assert hl.halo_steps(late, 1.).tolist() == [9]
    # a small shower born late: 0.5 GeV
    event, ancestry = stopped_muon(2000.)
    ancestry = dict(ancestry, energy_GeV=np.array([5., .05, .5]))
    packets = partition_muon(event, ancestry, primary_uid=1)
    assert hl.halo_steps(packets, 1.).tolist() == [9]
    rest = axial_packets(event, packets, primary_uid=1, length_m=5., family_GeV=1., left_out=np.array([9]))
    assert sum((p.indices == 10).sum() for p in rest) == 1      # its light is kept, with its own clock


def test_the_order1_of_a_decay_electron_is_outside_the_prompt_window(tmp_path, secondary_glass):
    """The route puts the electron of a stopped muon at its own time: nothing of it in the bins of the muon."""
    from lighthit.muon.packet_points import SecondaryOptics
    from lighthit.muon.secondary_light import no_progress, secondary_order1
    kernel, _, _ = case(tmp_path, secondary_glass)
    ids, origins_ns = np.arange(2), np.zeros(2)
    optics = SecondaryOptics(ids=ids, origins_ns=origins_ns, positions_m=None, looks=None, alpha=None,
                                 wavelength_nm=None, phase_index=None, scale=None, bundle=None, azimuthal_degree=0, radial_window_m=(3., 300.))
    config = JointMuonConfig(first_source="axial", first_halo_GeV=1., primary_uid=1)

    def order1(delay_ns, steps=slice(None)):
        event, ancestry = stopped_muon(delay_ns)
        chosen = np.zeros(len(event), bool)
        chosen[steps] = True
        event = event.subset(chosen)
        ancestry = dict(ancestry, element_family=ancestry["element_family"][chosen])
        return secondary_order1(kernel, event, partition_muon(event, ancestry, primary_uid=1), optics=optics,
                                    progress=no_progress, config=config)

    late, without, prompt = order1(2000.), order1(2000., slice(0, 10)), order1(0.)
    np.testing.assert_allclose(late.bins_pe, without.bins_pe, rtol=1e-12, atol=0)
    electron_pe = late.charge_pe - without.charge_pe
    assert np.all(electron_pe > 0)                               # the charge of all times keeps its light
    assert np.all((prompt.bins_pe - without.bins_pe).sum(axis=1) > .5 * electron_pe)


def test_route_adds_the_line_to_the_order1_of_the_other_families(tmp_path, secondary_glass):
    from lighthit.muon.packet_points import SecondaryOptics
    from lighthit.muon.secondary_light import no_progress, secondary_order1
    kernel, source, packets = case(tmp_path, secondary_glass)
    packets = [packets[0], replace(packets[1], root_energy_GeV=.5), packets[2], packets[3]]
    optics = SecondaryOptics(ids=np.arange(2), origins_ns=np.zeros(2), positions_m=None, looks=None, alpha=None,
                                 wavelength_nm=None, phase_index=None, scale=None, bundle=None, azimuthal_degree=0, radial_window_m=(3., 300.))
    run = [secondary_order1(kernel, source, packets, optics=optics, progress=no_progress,
                                config=JointMuonConfig(first_source="axial", first_halo_GeV=energy))
           for energy in (0., 1.)]
    without = evaluate_secondary_first(kernel, source, [packets[0], *axial_packets(
        source, packets, primary_uid=0, length_m=100., family_GeV=1., left_out=np.array([1, 2, 3]))[1:]],
        np.arange(2), np.zeros(2), fuse_bands=True)
    assert "halo_line" not in run[0].metadata
    record = run[1].metadata["halo_line"]
    assert record["elements"] == 3 and record["charge_pe"] > 0.
    assert run[1].charge_pe.sum() == pytest.approx(without.charge_pe.sum() + record["charge_pe"], rel=1e-12)


def test_settings_are_checked():
    JointMuonConfig(first_source="axial", first_halo_GeV=.1)
    for options in (dict(first_halo_GeV=.1), dict(first_source="axial", first_halo_GeV=-1.),
                    dict(first_source="axial", first_halo_GeV=2.), dict(first_source="axial", first_halo_GeV=np.nan)):
        with pytest.raises(ValueError, match="first_halo_GeV"):
            JointMuonConfig(**options)
