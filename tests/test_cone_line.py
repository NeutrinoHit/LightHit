"""Order 1 of the muon's own Cherenkov light as a luminous line (``lighthit.muon.cone_line``)."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh  # noqa: E402
from lighthit.muon import cone_line as cl  # noqa: E402
from lighthit.muon.line_light import LineOptics  # noqa: E402
from lighthit.muon.muon_integral import order1_integrals  # noqa: E402
from lighthit.muon.secondary_parts import SecondaryReceivers, secondary_receivers  # noqa: E402
from lighthit.single import single_spectrum  # noqa: E402
from test_secondary_first import case  # noqa: E402

MEDIUM = lh.Medium(0.04, 0.05, 0.7, 1.35)
INDEX = 1.34
CONE = np.arccos(1. / INDEX)
OPTICS = dict(mus=np.array([MEDIUM.scattering_per_m]), speed=np.array([MEDIUM.speed_m_per_ns]),
              mut=np.array([MEDIUM.scattering_per_m + MEDIUM.absorption_per_m]),
              phase_index=np.array([INDEX]), s0w=np.ones(1), s2w=np.zeros(1))
EDGES = np.arange(0., 4001., 5.)
LIGHT_SPEED = .299792458


def track(low=-400., high=400., pieces=1, beta=1.):
    """A muon along z with one photon per metre, in equal pieces."""
    z = np.linspace(low, high, pieces + 1)
    length = np.diff(z)
    return lh.SpectralLightElements(
        start_m=z[:-1, None] * [0., 0., 1.], direction=np.tile([0., 0., 1.], (pieces, 1)), length_m=length,
        coefficient0=length, coefficient2=-length / beta**2, beta=np.full(pieces, beta), start_ns=z[:-1] / LIGHT_SPEED,
        end_ns=z[1:] / LIGHT_SPEED, row_index=np.arange(pieces), uid=np.zeros(pieces, int), cone_model="spectral")


def light_at(positions, muon, *, looks=None, acceptance=(1.,), glass_radius_m=1e-4, tables=OPTICS, refine=1):
    positions = np.atleast_2d(np.asarray(positions, float))
    looks = np.tile([0., 0., -1.], (len(positions), 1)) if looks is None else np.asarray(looks, float)
    receivers = SecondaryReceivers(indices=np.arange(len(positions)), positions_m=positions, looks=looks,
                                   areas_m2=np.ones(len(positions)), origins_ns=np.full(len(positions), -1000.))
    optics = LineOptics(tables=tables, acceptance=np.array(acceptance), edges_ns=EDGES,
                        phase_function=MEDIUM.phase_function, glass_radius_m=glass_radius_m)
    return cl.cone_line_order1([muon] * len(positions), receivers, optics, refine=refine)


def test_the_compiled_sum_is_the_formula():
    """One OM and one piece: the sum over the nodes written with whole arrays."""
    om_m, look, acceptance, radius = np.array([1.5, 0., 4.]), np.array([.6, 0., -.8]), (.3, .5, .2), .2
    nodes = cl.cone_nodes(CONE, MEDIUM.phase_function)
    r, z = om_m[0] * nodes.distance, -om_m[0] * nodes.behind
    s, rho = r * nodes.before, r * nodes.after
    blocked = (nodes.cos_gamma > 0.) & (r * nodes.sin_gamma < radius) & (s > r * nodes.cos_gamma)
    path = s + rho - 2. / 3. * radius
    extinction = OPTICS["mut"][0]
    seen = (rho > radius) & ~blocked & (z >= -20. - om_m[2]) & (z < 30. - om_m[2]) & (extinction * path <= 40.)
    solid = 2. / (1. + np.sqrt(1. - np.minimum(radius / rho, 1.)**2))
    accepted = np.polynomial.polynomial.polyval(nodes.arrival @ look, acceptance)
    expected = OPTICS["mus"][0] * np.sum((nodes.weight * solid * accepted * np.exp(-extinction * path))[seen])
    light = light_at(om_m, track(-20., 30.), looks=[look], acceptance=acceptance, glass_radius_m=radius)
    assert light.charge_pe[0] == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("low,high", [(-60., -20.), (2., 30.)])
def test_a_piece_is_the_sum_of_directed_pencils(low, high):
    """Order-1 fluence of one pencil, summed over the ring of photons and the piece: shares no code with the line."""
    rho = 10.
    x, w = np.polynomial.legendre.leggauss(16)
    psi = np.pi * (np.arange(32) + .5) / 32
    expected = 0.
    for z, dz in zip(.5 * (high - low) * x + .5 * (high + low), .5 * (high - low) * w):
        r = np.hypot(rho, z)
        cosine = (np.sin(CONE) * rho * np.cos(psi) - np.cos(CONE) * z) / r
        expected += dz * np.mean([single_spectrum([0.], r, c, MEDIUM)[0][0].real for c in cosine])
    light = light_at([rho, 0., 0.], track(low, high), refine=3)
    assert light.charge_pe[0] == pytest.approx(expected, rel=1e-2)


def test_the_steps_of_the_integrals_are_converged():
    positions = [[.5, 0., 0.], [0., 3., 1.], [12., 5., 0.], [0., 60., -30.]]
    looks = [[0., 0., -1.], [1., 0., 0.], [0., .6, .8], [0., 0., 1.]]
    route, fine = (light_at(positions, track(), looks=looks, acceptance=(.5, .5), refine=n) for n in (1, 2))
    np.testing.assert_allclose(route.charge_pe, fine.charge_pe, rtol=1e-2)
    assert np.abs(route.bins_pe - fine.bins_pe).sum() < .03 * fine.charge_pe.sum()


def test_the_cut_of_a_track_into_pieces_changes_nothing():
    positions = [[2., 0., 0.], [0., 30., 5.]]
    one, many = (light_at(positions, track(pieces=n)) for n in (1, 7))
    np.testing.assert_allclose(many.charge_pe, one.charge_pe, rtol=1e-12)
    np.testing.assert_allclose(many.bins_pe, one.bins_pe, atol=1e-9 * one.charge_pe.max())


def test_an_om_sees_more_when_it_looks_at_the_light():
    """The photons fly up the track, at the Cherenkov angle."""
    down, up = light_at([[5., 0., 0.]] * 2, track(), looks=[[0., 0., -1.], [0., 0., 1.]],
                        acceptance=(.5, -.5)).charge_pe
    assert down > 2. * up > 0.


def test_no_light_arrives_before_the_cherenkov_front():
    rho = 30.
    light = light_at([rho, 0., 0.], track(), tables=dict(OPTICS, speed=np.array([LIGHT_SPEED / INDEX])))
    front = 1000. + rho * np.tan(CONE) / LIGHT_SPEED
    first = EDGES[np.flatnonzero(light.bins_pe[0])[0]]
    assert front - 5. <= first <= front + 5.
    assert light.bins_pe[0].sum() == pytest.approx(light.charge_pe[0], rel=1e-12)


def test_line_agrees_with_the_rays_through_the_glass_tables(tmp_path, secondary_glass):
    kernel, _, _ = case(tmp_path, secondary_glass)
    kernel.detector = kernel.detector.subset([0, 1])
    muon = track(-60., 80.)
    muon = replace(muon, coefficient0=1e5 * muon.coefficient0, coefficient2=1e5 * muon.coefficient2,
                   start_ns=muon.start_ns, end_ns=muon.end_ns)
    charge, bins, _ = order1_integrals(kernel, muon, time_origin_ns=np.zeros(2),
                                       config=lh.PromptConfig(element_method="segment", screen=False))
    line = cl.cone_line_order1([muon, muon], secondary_receivers(kernel, np.arange(2), np.zeros(2)),
                               LineOptics.of(kernel))
    np.testing.assert_allclose(line.charge_pe, charge, rtol=.02)
    assert np.abs(line.bins_pe - bins).sum() < .04 * bins.sum()


def test_pieces_that_the_line_refuses():
    index, om = np.array([1.34, 1.36]), np.array([2., 0., 0.])
    two = track(pieces=2)
    slow = replace(two, beta=np.array([1., .97]))
    assert cl.on_line(two, om, index).tolist() == [True, True]
    assert cl.on_line(slow, om, index).tolist() == [True, False]
    assert cl.on_line(two, np.array([.4, 0., 0.]), index).tolist() == [False, False]
    assert cl.on_line(two, np.array([.4, 0., 500.]), index).tolist() == [False, False]      # on the way of the track
    back = replace(two, direction=np.array([[0., 0., 1.], [0., 1., 0.]]))
    assert cl.on_line(back, np.array([2., 0., -9.]), index).tolist() == [True, False]
    for bend_deg, kept in ((.5, True), (2., False)):
        bend = np.radians(bend_deg)
        bent = replace(two, direction=np.array([[0., 0., 1.], [np.sin(bend), 0., np.cos(bend)]]))
        assert cl.on_line(bent, np.array([2., 0., -9.]), index).tolist() == [True, kept]


def test_no_oms_give_no_light():
    light = light_at(np.zeros((0, 3)), track())
    assert light.charge_pe.shape == (0,) and light.bins_pe.shape == (0, len(EDGES) - 1)


@pytest.mark.parametrize("validated", [True, False])
def test_route_gives_the_straight_tail_to_the_line_and_slow_pieces_to_the_rays(monkeypatch, validated):
    """The atlas answers nothing here: one relativistic piece and one slow piece are left over."""
    from types import SimpleNamespace
    import lighthit.muon.universal_primary as route
    from lighthit.model import WavelengthQuadrature
    from lighthit.muon import first_time_beta
    from test_universal_primary import First, Ge2, setup
    kernel, _ = setup()
    kernel.config = replace(kernel.config, threshold_pe=0.)
    pieces, bins = track(0., 50., pieces=2), len(kernel.config.relative_time_edges_ns) - 1
    beta = np.array([.9999, .96])
    pieces = replace(pieces, beta=beta, coefficient2=-pieces.coefficient0 / beta**2)
    cubature = SimpleNamespace(quadrature=WavelengthQuadrature([480.], [260.]), validate_optics=lambda *a, **k: True,
                               metadata=dict(beta_min=.95, first_entry_waveform_validation=dict(
                                   passed=validated, betas=[.95, 1.])))
    monkeypatch.setattr("lighthit.direct_ring.direct_ring", lambda *a, **k: (np.zeros(1), np.zeros((1, bins)), {}))
    monkeypatch.setattr("lighthit.muon.primary_paths.combined_first_scattering_segment_bounds",
                        lambda k, s, *a, **o: (np.ones(len(s)), {}))
    monkeypatch.setattr(route.DirectGe2, "__call__",
                        lambda *a, **k: np.zeros(65, complex) if k["full"] else np.zeros(1, complex))
    monkeypatch.setattr(first_time_beta, "supported_time_part", lambda kernel, part, **k: first_time_beta.TimePart(
        0., np.zeros(bins), (np.arange(len(part)), np.zeros(len(part)), part.length_m), 0))
    rays = []

    def exact(local, part, **options):
        rays.append(part.beta.tolist())
        return np.array([.02 * len(part)]), np.full((1, bins), .02 * len(part) / bins), {}
    monkeypatch.setattr("lighthit.muon.direct_order1.order1_integrals", exact)

    def line(tracks, receivers, optics):
        assert receivers.indices.tolist() == [0] and [t.beta.tolist() for t in tracks] == [[.9999]]
        return cl.LineOrder1(np.array([.03]), np.full((1, bins), .03 / bins))
    monkeypatch.setattr("lighthit.muon.primary_order1.cone_line_order1", line)

    def answer(on):
        rays.clear()
        return route.transport_universal_primary(
            kernel, pieces, first_store=First(0.), ge2_store=Ge2(kernel, 0.), batch_beta_charge=False,
            first_cubature=cubature, first_time_beta_atlas=SimpleNamespace(validate_kernel=lambda k: True), cone_line=on)
    assert answer(False).metadata["q1_cone_line_oms"] == 0 and sum(rays, []) == beta.tolist()
    result = answer(True)
    if not validated:
        assert result.metadata["q1_cone_line_oms"] == 0 and sum(rays, []) == beta.tolist()
        return
    assert result.metadata["q1_cone_line_oms"] == 1 and rays == [[.96]]
    assert result.charge_orders_pe[0, 1] == pytest.approx(.05, rel=1e-12)
    assert result.bins_orders_pe[0, :, 1].sum() == pytest.approx(.05, rel=1e-12)
