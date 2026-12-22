"""The muon light, the bounds of its packets and the Monte Carlo codes with other phase functions than HG."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("numba")

import lighthit as lh  # noqa: E402
from lighthit._phase_function_numba import angle_integral_over_sine_upper, density_upper  # noqa: E402
from lighthit.muon import cone_line as cl  # noqa: E402
from lighthit.muon.line_light import LineOptics  # noqa: E402
from lighthit.muon.muon_integral import order1_integrals  # noqa: E402
from lighthit.muon.packet_skip import bound_constants, packet_first_bounds  # noqa: E402
from lighthit.muon.positive_fluence import photon_endpoints  # noqa: E402
from lighthit.muon.secondary_first import SecondaryReceivers, secondary_receivers  # noqa: E402
from lighthit.muon.track_first_bounds import combined_first_scattering_segment_bounds  # noqa: E402
from lighthit.prompt import spectral_tables  # noqa: E402
from lighthit.single import single_spectrum  # noqa: E402
from test_cone_line import CONE, EDGES, OPTICS, track  # noqa: E402
from test_packet_skip import bound_case  # noqa: E402
from test_secondary_first import case  # noqa: E402

PETZOLD = lh.FournierForand(particle_index=1.10, size_slope=3.5835)
#: Water molecules and particles: a peak forward and a rise backward.
SEA = lh.Mixture([lh.Rayleigh(), PETZOLD], shares=[0.2, 0.8])
#: A bump at 120 degrees, stronger than all the light between 40 and 90 degrees.
BUMP_DEG = np.array([1.0, 10.0, 40.0, 90.0, 110.0, 120.0, 130.0, 180.0])
BUMP = lh.TabulatedPhaseFunction(BUMP_DEG, np.array([30.0, 3.0, 0.1, 0.02, 0.05, 0.4, 0.05, 0.02]),
                                 below_first_angle="constant")
each = pytest.mark.parametrize("phase", [PETZOLD, SEA, BUMP], ids=["petzold", "sea", "bump"])


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------

@each
def test_the_compiled_bounds_cover_the_density_and_its_integral(phase):
    bound = phase.bound()
    fine = np.radians(np.concatenate((np.geomspace(1e-4, 1.0, 400), np.linspace(1.0, 180.0, 4000))))
    density = phase.density(fine)
    for theta in np.radians([1e-4, 0.02, 1.0, 30.0, 89.0, 119.0, 150.0, 179.0, 179.999]):
        beyond = density[fine >= theta]
        largest = density_upper(2 * np.sin(theta / 2) ** 2, bound)
        assert beyond.max() <= largest <= 1.03 * max(beyond.max(), phase.density(theta))
        # H of the largest density, by quadrature over the angle
        integral, _ = quad(lambda chi: phase.largest_beyond(2 * np.sin(chi / 2) ** 2), theta, np.pi, limit=400,
                           points=np.radians([a for a in (1.0, 10.0, 40.0, 120.0) if np.radians(a) > theta]))
        upper = angle_integral_over_sine_upper(theta, bound)
        assert integral / np.sin(theta) * (1 - 1e-3) <= upper <= 1.05 * integral / np.sin(theta)


@pytest.mark.parametrize("receiver", [[40., 0., 20.], [20., 0., 100.], [-30., 25., 5.], [3., 1., 300.]])
@each
def test_the_packet_bounds_exceed_order_one(receiver, phase):
    """The charge of a short piece from its pencils (``single_spectrum``) against both bounds."""
    kernel, source = bound_case()
    kernel.medium.phase_function = phase
    piece = replace(source, start_m=np.zeros((1, 3)), length_m=np.array([.2]),
                    coefficient0=np.array([.2]), coefficient2=np.array([-.2]))
    tables = spectral_tables(kernel)
    band = lh.Medium(.05, .015, phase_function=phase, group_index=1.37)
    photons = .2 * tables["s0w"][0] - .2 * tables["s2w"][0]
    cone = 1 / tables["phase_index"][0]
    to_om = np.array(receiver) - [0., 0., .1]
    r = np.linalg.norm(to_om)
    phi = np.pi * (np.arange(24) + .5) / 24
    # the azimuth of the photons is counted from the direction to the OM
    cosine = (np.sqrt(1 - cone ** 2) * np.hypot(*to_om[:2]) * np.cos(phi) + cone * to_om[2]) / r
    charge = photons * np.mean([single_spectrum([0.], r, c, band)[0][0].real for c in cosine])
    radius_m = kernel.receiver_contract()["radius_m"]
    fast = packet_first_bounds(piece, np.array([receiver]), np.ones(1), tables, bound_constants(kernel),
                               receiver_radius_m=radius_m)[0, 0]
    refined = packet_first_bounds(piece, np.array([receiver]), np.ones(1), tables, bound_constants(kernel),
                                  azimuth_nodes=16, receiver_radius_m=radius_m)[0, 0]
    slow = combined_first_scattering_segment_bounds(kernel, piece, np.array(receiver))[0].sum()
    assert charge <= refined <= fast
    assert fast == pytest.approx(slow, rel=.05)


# ---------------------------------------------------------------------------
# The luminous line
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("low,high", [(-60., -20.), (2., 30.)])
@pytest.mark.parametrize("phase", [PETZOLD, SEA], ids=["petzold", "sea"])
def test_the_cone_line_is_the_sum_of_directed_pencils(low, high, phase):
    medium = lh.Medium(0.04, 0.05, phase_function=phase, group_index=1.35)
    rho = 10.
    x, w = np.polynomial.legendre.leggauss(16)
    psi = np.pi * (np.arange(32) + .5) / 32
    expected = 0.
    for z, dz in zip(.5 * (high - low) * x + .5 * (high + low), .5 * (high - low) * w):
        r = np.hypot(rho, z)
        cosine = (np.sin(CONE) * rho * np.cos(psi) - np.cos(CONE) * z) / r
        expected += dz * np.mean([single_spectrum([0.], r, c, medium)[0][0].real for c in cosine])
    receivers = SecondaryReceivers(indices=np.arange(1), positions_m=np.array([[rho, 0., 0.]]),
                                   looks=np.array([[0., 0., -1.]]), areas_m2=np.ones(1), origins_ns=np.array([-1000.]))
    optics = LineOptics(tables=OPTICS, acceptance=np.array([1.]), edges_ns=EDGES, phase_function=phase,
                        glass_radius_m=1e-4)
    light = cl.cone_line_order1([track(low, high)], receivers, optics, refine=3)
    assert light.charge_pe[0] == pytest.approx(expected, rel=2e-2)


# ---------------------------------------------------------------------------
# The kernel with glass tables
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def sea_kernel(tmp_path_factory):
    """The kernel of ``test_secondary_first.case`` in the water ``SEA`` with its own tables."""
    from lighthit.examples.glass_tables import build_first_entry_tables
    root = tmp_path_factory.mktemp("sea-glass")
    kernel, _, _ = case(tmp_path_factory.mktemp("sea-cache"), root)
    medium = replace(kernel.medium, g=None, phase_function=SEA)
    kernel = lh.TransportKernel(medium, kernel.detector.subset([0, 1]), kernel.config)
    build_first_entry_tables(kernel, root, np.geomspace(3., 200., 24))
    return kernel


def test_the_rays_through_the_glass_tables_agree_with_the_line(sea_kernel):
    muon = track(-60., 80.)
    muon = replace(muon, coefficient0=1e5 * muon.coefficient0, coefficient2=1e5 * muon.coefficient2)
    charge, bins, _ = order1_integrals(sea_kernel, muon, time_origin_ns=np.zeros(2),
                                       config=lh.PromptConfig(element_method="segment", screen=False))
    line = cl.cone_line_order1([muon, muon], secondary_receivers(sea_kernel, np.arange(2), np.zeros(2)),
                               LineOptics.of(sea_kernel))
    np.testing.assert_allclose(line.charge_pe, charge, rtol=.02)
    assert np.abs(line.bins_pe - bins).sum() < .04 * bins.sum()


def test_tables_of_another_phase_function_are_refused(sea_kernel):
    other = replace(sea_kernel.medium, phase_function=PETZOLD)
    kernel = lh.TransportKernel(other, sea_kernel.detector, sea_kernel.config)
    with pytest.raises(ValueError, match="the geometry was built for Mixture"):
        order1_integrals(kernel, track(-60., 80.), time_origin_ns=np.zeros(2),
                         config=lh.PromptConfig(element_method="segment", screen=False))


# ---------------------------------------------------------------------------
# Monte Carlo
# ---------------------------------------------------------------------------

@each
def test_the_paths_of_the_preview_follow_the_phase_function(phase):
    kernel = phase.kernel()
    _, scatterings, directions = photon_endpoints(count=200000, order=2, seed=3, g=kernel.g, table=kernel.table)
    twice = directions[scatterings == 2, 2]
    # the moments of n independent scatterings are the powers of the coefficients
    beta = phase.legendre_coefficients(2)
    assert twice.mean() == pytest.approx(beta[1] ** 2, abs=4 * twice.std() / len(twice) ** .5)
    second = 1.5 * twice ** 2 - .5
    assert second.mean() == pytest.approx(beta[2] ** 2, abs=4 * second.std() / len(second) ** .5)


@pytest.mark.parametrize("isotropic_fraction", [0.0, 0.3])
def test_the_green_function_agrees_with_the_monte_carlo(isotropic_fraction):
    """Orders 1 and >= 2 of a beam in finite cells: the solver of the equation against photon histories."""
    from lighthit.green import SolverSettings
    from lighthit.validation.beam_mc import estimate_cells
    from lighthit.validation.beam_rte import cell_spectra
    from lighthit.validation.cells import AxisymmetricCell
    medium = lh.Medium(0.02, 0.05, phase_function=SEA, group_index=1.37)
    cells = [AxisymmetricCell(18., 22., .7, .9), AxisymmetricCell(18., 22., -.5, .5),
             AxisymmetricCell(18., 22., -1., -.6)]
    solved = cell_spectra(medium, cells, settings=SolverSettings(64, 96, 4., .1, 6))
    counted = estimate_cells(medium, cells, photons_per_batch=20000, batches=20, seed=5,
                             isotropic_fraction=isotropic_fraction)
    error = counted.standard_error()[0, :3, 1:3, 0]
    difference = counted.components[0, :3, 1:3].real - solved.components[0, :3, 1:3].real
    assert np.all(np.abs(difference) < 4 * error)
    assert np.all(error < 0.05 * solved.components[0, :3, 1:3].real)


# ---------------------------------------------------------------------------
# Records of the muon tables
# ---------------------------------------------------------------------------

def test_the_optical_contract_names_the_function(sea_kernel):
    from lighthit.muon.optics_contract import track_first_optical_contract
    sea_kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    values, digest = track_first_optical_contract(sea_kernel)
    assert "g" not in values and values["phase_function"] == SEA.record()
    other = lh.TransportKernel(replace(sea_kernel.medium, phase_function=PETZOLD), sea_kernel.detector,
                               sea_kernel.config)
    assert track_first_optical_contract(other)[1] != digest


def test_a_half_space_solver_refuses_another_function():
    from lighthit.experimental.halfspace import HalfSpaceSolver
    with pytest.raises(ValueError, match="Henyey-Greenstein phase function only"):
        HalfSpaceSolver(lh.Medium(0.02, 0.05, phase_function=SEA, group_index=1.37))
