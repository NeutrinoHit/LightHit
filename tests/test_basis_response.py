"""The response of the axial-slice basis is the directional kernel of its points."""
import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.axial_slices import compile_axial_slices  # noqa: E402
from lighthit.axial_source import AxialSource, AxisFrame, cone_harmonics  # noqa: E402
from lighthit.basis_response import response_per_band, response_two_fields  # noqa: E402
from lighthit.cache import CacheGrid  # noqa: E402
from lighthit.directional import DirectionalCache, directional_response  # noqa: E402
from lighthit.g4_source import LightElements, SourceContract  # noqa: E402
from lighthit.green import SolverSettings  # noqa: E402
from lighthit.medium import Medium  # noqa: E402
from lighthit._directional_numba import PreparedDirectionalKernel  # noqa: E402

DEGREE = 6
OMEGA = np.array([0.0, 0.07, 0.4])
ALPHA = np.array([4 * np.pi, 1.3, -0.5, 0.2])
FRAME = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                  first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))


@pytest.fixture(scope="module")
def cache():
    medium = Medium(0.02, 0.05, 0.9, 1.35, 450.0, "test medium")
    settings = SolverSettings(6, DEGREE, 1.5, 0.1, 6, True)
    return DirectionalCache.build(medium, settings, CacheGrid(np.geomspace(4.0, 30.0, 14), OMEGA),
                                  3, radial_phase="flight")


def bundle_of(prepared: PreparedDirectionalKernel) -> dict:
    """One band of order >= 2, as ``Ge2KernelStore.bundle`` builds it."""
    return dict(degree=prepared.degree, acceptance_degree=prepared.acceptance_degree,
                pair_lambda=prepared.pair_lambda, pair_mu=prepared.pair_mu,
                omega=prepared.omega_per_ns, log_r=prepared.log_r, phase=prepared.radial_phase,
                coefficients=prepared.coefficients[None, :, :, :, :, 1, :],
                absorption=np.array([prepared.absorption_per_m]),
                speed=np.array([prepared.speed_m_per_ns]), _norm_cache={})


def receivers():
    rng = np.random.default_rng(5)
    positions = np.array([[9.0, 4.0, -7.0], [-6.0, 11.0, 3.0], [3.0, -8.0, 12.0]])
    looks = rng.normal(size=(3, 3))
    return positions, looks / np.linalg.norm(looks, axis=1)[:, None]


def test_a_point_on_the_axis_gives_the_directional_kernel_itself(cache):
    # one short chord centred on slice 2 (z = 0) and on tick 1 (t = 0.02 ns)
    direction = np.array([[0.3, -0.2, 0.9]])
    direction /= np.linalg.norm(direction)
    element = LightElements(-0.005 * direction, direction, np.array([0.01]), np.array([3.0]),
                            np.array([0.74]), np.array([0.0]), np.array([0.04]),
                            np.array([0]), np.array([0]), SourceContract(), {})
    compiled = compile_axial_slices(element, DEGREE, OMEGA, azimuthal_degree=2, frame=FRAME,
                                    element_order=1, stencil_threshold_m=0.03)
    # the cubic weights of the slices -1, 0, 1, 2 about slice 2 are 0, 1, 0, 0
    lit = np.flatnonzero(np.any(compiled.channels != 0, axis=(1, 2)))
    assert len(lit) == 1
    np.testing.assert_allclose(compiled.points_m()[lit], np.zeros((1, 3)), atol=1e-17)

    # the same light as an AxialSource by the definition of its channels
    channels = 3.0 * cone_harmonics(DEGREE, local_directions=FRAME.rotate(direction),
                                    cone_cosine=np.array([0.74]), azimuthal_degree=2)
    channels = channels[:, :, None] * np.exp(1j * OMEGA * 0.02)[None, None, :]
    point = AxialSource(frame=FRAME, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                        channels=channels, kept=compiled.kept,
                        channel_degree=compiled.channel_degree, degree=DEGREE,
                        azimuthal_degree=2, reference_ns=0.0, summary={})
    np.testing.assert_allclose(compiled.channels[lit], point.channels, rtol=1e-13, atol=1e-15)

    positions, looks = receivers()
    want = directional_response(cache, point, positions, looks, ALPHA,
                                source_omega_per_ns=OMEGA)[:, :, 1]
    bundle = bundle_of(PreparedDirectionalKernel.from_cache(cache))
    got = response_two_fields(bundle, compiled, compiled, receivers_m=positions,
                              look_directions=looks, alpha=ALPHA, first_scale=np.ones(1),
                              second_scale=np.zeros(1), out_scale=np.ones((1, 3)))
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12 * np.abs(want).max())
    per_band = response_per_band(bundle, [compiled], receivers_m=positions,
                                 look_directions=looks, alpha=ALPHA, out_scale=np.ones((1, 3)),
                                 channel_dtype=np.complex128)
    np.testing.assert_allclose(per_band, want, rtol=1e-11, atol=1e-12 * np.abs(want).max())
