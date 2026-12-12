"""Properties the compact axial source must have.

The identities here are the ones that broke, or nearly broke, while the module
was written: the emission phase must survive the move onto the grid, the
deposit must preserve the photon count and its first moment, and cutting the
azimuthal channels must be exactly an azimuthal average rather than something
that merely resembles one.
"""
import numpy as np
import pytest
from scipy.special import eval_legendre

from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.axial_source import (AxialSource, AxisFrame,
                                   channel_index, real_spherical_harmonics)
from lighthit.g4_source import LightElements, SourceContract



def make_event(count=400, spread=1.2, transverse=0.08, seed=5, omega_span=2.0):
    """A needle: long along z, thin across, with a spread of directions."""
    rng = np.random.default_rng(seed)
    start = np.column_stack((rng.normal(scale=transverse, size=count),
                             rng.normal(scale=transverse, size=count),
                             rng.normal(scale=spread, size=count)))
    direction = rng.normal(scale=0.4, size=(count, 3))
    direction[:, 2] += 1.0
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(0.002, 0.01, count)
    times = (start[:, 2] - start[:, 2].min()) / C_VACUUM_M_PER_NS + rng.uniform(0, omega_span, count)
    return LightElements(start, direction, length, rng.uniform(1.0, 4.0, count),
                         np.full(count, 1 / 1.35), times, times + length / 0.22,
                         np.arange(count), np.zeros(count, np.int64),
                         SourceContract(), {"synthetic": True})


def test_channel_index_counts_the_kept_orders():
    for degree, azimuthal, count in ((8, 0, 9), (8, 1, 25), (8, 8, 81), (32, 4, 277)):
        channels = channel_index(degree, azimuthal)
        assert len(channels.flat_index) == count and len(channels.degree) == count
        assert np.all(np.diff(channels.flat_index) > 0)


def test_axis_frame_coordinate_order_is_transverse_transverse_longitudinal():
    frame = AxisFrame.of(make_event(count=80))
    vectors = np.array([frame.first, frame.second, frame.axis,
                        2 * frame.first - 3 * frame.second + 5 * frame.axis])
    np.testing.assert_allclose(
        frame.rotate(vectors),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [2, -3, 5]], atol=2e-15)


def test_the_emission_phase_survives_the_move_onto_the_grid():
    """The identity that a cell-centred front phase would silently break.

    Moving an element to a cell may change its propagation; it must not change
    when it radiated. Reconstructing the residual time from the cell rather
    than the element shifts the emission by (z_cell - z_i)/c0, which is two
    radians per metre at 0.6 rad/ns.
    """
    event = make_event(count=60, spread=2.0)
    omega = [0.0, 0.6]
    for deposit in ("nearest", "linear"):
        source = AxialSource.of(event, 0, omega, cell_m=1.5, deposit=deposit,
                                element_order=1)
        carried = source.channels[:, 0, :].sum(axis=0) * np.exp(
            1j * np.asarray(omega) * source.reference_ns)
        exact = np.array([(event.photons * np.exp(1j * w * event.midpoint_time_ns())).sum()
                          / np.sqrt(4 * np.pi) for w in omega])
        np.testing.assert_allclose(carried, exact, rtol=1e-12)


def test_the_linear_deposit_keeps_the_count_and_the_first_moment():
    event = make_event(count=500)
    frame = AxisFrame.of(event)
    midpoint = frame.coordinates(event)
    local = np.stack((midpoint.offset_m @ frame.first, midpoint.offset_m @ frame.second,
                      midpoint.z_m), axis=-1)
    mass = event.photons.sum()
    first = (event.photons[:, None] * local).sum(axis=0)
    source = AxialSource.of(event, 0, [0.0], cell_m=0.5, deposit="linear",
                            element_order=1, frame=frame)
    weights = source.channels[:, 0, 0].real * np.sqrt(4 * np.pi)
    got = np.column_stack((source.transverse_m, source.z_m))
    assert weights.sum() == pytest.approx(mass, rel=1e-12)
    np.testing.assert_allclose((weights[:, None] * got).sum(axis=0), first,
                               atol=1e-9 * mass)


def test_the_nearest_deposit_keeps_the_count_but_not_the_moment():
    event = make_event(count=500)
    frame = AxisFrame.of(event)
    z = frame.coordinates(event).z_m
    source = AxialSource.of(event, 0, [0.0], cell_m=0.5, deposit="nearest",
                            element_order=1, frame=frame)
    weights = source.channels[:, 0, 0].real * np.sqrt(4 * np.pi)
    assert weights.sum() == pytest.approx(event.photons.sum(), rel=1e-12)
    moved = abs((weights * source.z_m).sum() - (event.photons * z).sum())
    assert moved > 1e-3 * event.photons.sum()


def test_keeping_m_zero_is_the_azimuthal_average():
    """Not a resemblance: the m=0 channel is the average over the azimuth of the
    emission direction about the axis, and a direct quadrature says so."""
    event = make_event(count=40)
    frame = AxisFrame.of(event)
    source = AxialSource.of(event, 6, [0.0], azimuthal_degree=0, cell_m=10.0,
                            deposit="nearest", element_order=1, frame=frame)
    local = frame.rotate(event.direction)
    angles = 2 * np.pi * np.arange(64) / 64
    cosine, sine = np.cos(angles), np.sin(angles)
    for degree in (0, 2, 5):
        spun = np.concatenate([
            np.stack((v[0] * cosine - v[1] * sine, v[0] * sine + v[1] * cosine,
                      np.full(64, v[2])), axis=-1) for v in local])
        harmonics = real_spherical_harmonics(degree, spun)[:, degree ** 2 + degree]
        averaged = harmonics.reshape(len(local), 64).mean(axis=1)
        expected = float((event.photons
                          * eval_legendre(degree, event.cone_cosine)
                          * averaged).sum())
        index = int(np.flatnonzero(source.kept == degree ** 2 + degree)[0])
        assert source.channels[:, index, 0].real.sum() == pytest.approx(expected, rel=1e-10)


def test_an_unknown_deposit_is_refused():
    with pytest.raises(ValueError):
        AxialSource.of(make_event(count=20), 2, [0.0], deposit="spline")


# ---------------------------------------------------------------------------
# Closed forms
# ---------------------------------------------------------------------------

Z_FRAME = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                    first=np.array([0.0, 1.0, 0.0]), second=np.array([-1.0, 0.0, 0.0]))


def one_element(position, direction, *, photons=5.0, cone_cosine=0.74, time_ns=3.0, length_m=0.0):
    """One element; with zero length it is a point emitter."""
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    return LightElements(start_m=np.array([position], float), direction=direction[None, :],
                         length_m=np.array([length_m]), photons=np.array([photons]),
                         cone_cosine=np.array([cone_cosine]), start_ns=np.array([time_ns]),
                         end_ns=np.array([time_ns + length_m / C_VACUUM_M_PER_NS]),
                         row_index=np.zeros(1, np.int64), uid=np.zeros(1, np.int64),
                         contract=SourceContract(), provenance={})


def test_a_point_source_has_its_cone_harmonics_in_closed_form():
    """A point at x, direction u, cone mu: sum_j A_j,lm = Q P_l(mu) Y_lm(u') e^{i w (t - t_ref)}.

    Y_00 = 1/sqrt(4 pi), (Y_1-1, Y_10, Y_11) = sqrt(3/(4 pi)) (u'_2, u'_3, u'_1) in the
    frame (e1, e2, a); the linear deposit keeps sum_j X_j A_j = x A.
    """
    position, direction = np.array([0.31, -0.12, 0.77]), np.array([0.3, 0.4, 0.866])
    point = one_element(position, direction)
    omega = np.array([0.0, 0.25, 0.6])
    source = AxialSource.of(point, 1, omega, azimuthal_degree=1, cell_m=0.2,
                            frame=Z_FRAME, element_order=1)
    local = Z_FRAME.rotate(direction / np.linalg.norm(direction))
    harmonics = np.r_[1 / np.sqrt(4 * np.pi),
                      np.sqrt(3 / (4 * np.pi)) * np.array([local[1], local[2], local[0]])]
    cone = np.array([1.0, 0.74, 0.74, 0.74])
    expected = (5.0 * cone * harmonics)[:, None] * np.exp(1j * omega * 0.0)[None, :]
    np.testing.assert_allclose(source.channels.sum(axis=0), expected, rtol=1e-13, atol=1e-15)
    assert source.reference_ns == 3.0
    assert len(source.z_m) == 8                        # the 2^3 corners of the point
    moved = (source.points_m() * source.channels[:, 0, 0].real[:, None]).sum(axis=0)
    np.testing.assert_allclose(moved, position * expected[0, 0].real, rtol=1e-12)


def test_a_line_source_on_the_axis_has_the_closed_form_of_its_phase():
    """A track from z = a to b at beta: Q P_l(mu) sqrt((2l+1)/(4 pi)) (e^{i phi} - 1)/(i phi), phi = w H/(beta c).

    The direction is the axis, so only m = 0 is lit; the emission time grows as
    z/(beta c). The chord rule of order 4 on steps of 0.1 m integrates the phase
    to 1e-10.
    """
    from lighthit.sources import CherenkovTrack
    a, length, beta = 1.0, 2.0, 0.95
    track = CherenkovTrack([0.0, 0.0, a], [0.0, 0.0, 1.0], length, beta=beta)
    elements = track.to_elements(step_m=0.1).field(0)
    omega = np.array([0.0, 0.3, 1.0])
    source = AxialSource.of(elements, 3, omega, azimuthal_degree=3, cell_m=0.25,
                            frame=Z_FRAME, element_order=4)
    total = elements.photons.sum()
    mu = elements.cone_cosine[0]
    phi = omega * length / (beta * C_VACUUM_M_PER_NS)
    shape = np.ones(len(omega), complex)
    shape[1:] = (np.exp(1j * phi[1:]) - 1) / (1j * phi[1:])
    summed = source.channels.sum(axis=0)
    for l in range(4):
        expected = total * eval_legendre(l, mu) * np.sqrt((2 * l + 1) / (4 * np.pi)) * shape
        np.testing.assert_allclose(summed[source.kept == l * l + l], expected[None, :], rtol=1e-10)
    off_axis = np.isin(source.kept, [l * l + l for l in range(4)], invert=True)
    assert np.abs(summed[off_axis]).max() < 1e-12 * total
    # the first moment along the axis survives the linear deposit: the middle a + H/2
    light = source.channels[:, 0, 0].real
    assert (light * source.z_m).sum() / light.sum() == pytest.approx(a + length / 2, rel=1e-12)


def test_the_real_harmonics_are_orthonormal_on_a_product_quadrature():
    """Gauss-Legendre in cos(theta) times equally spaced phi integrates Y_lm Y_l'm' exactly."""
    degree = 8
    mu, mu_weight = np.polynomial.legendre.leggauss(degree + 1)
    phi = 2 * np.pi * np.arange(2 * degree + 1) / (2 * degree + 1)
    sine = np.sqrt(1 - mu ** 2)
    vectors = np.stack(np.broadcast_arrays(sine[:, None] * np.cos(phi)[None, :],
                                           sine[:, None] * np.sin(phi)[None, :],
                                           mu[:, None]), axis=-1).reshape(-1, 3)
    weight = np.repeat(mu_weight, len(phi)) * 2 * np.pi / len(phi)
    harmonics = real_spherical_harmonics(degree, vectors)
    gram = harmonics.T @ (weight[:, None] * harmonics)
    np.testing.assert_allclose(gram, np.eye((degree + 1) ** 2), atol=1e-13)


def test_the_linear_corners_keep_the_weight_and_the_position():
    from lighthit.axial_source import lattice_corners
    lattice = np.random.default_rng(2).uniform(-3, 7, size=(50, 3))
    corners = lattice_corners(lattice, deposit="linear", axes=(0, 1, 2), node_weight=0.5)
    assert corners.key.shape == (8, 50, 3) and corners.weight.shape == (8, 50)
    weight = corners.weight.sum(axis=0)
    first = (corners.weight[:, :, None] * corners.key).sum(axis=0)
    np.testing.assert_allclose(weight, 0.5, rtol=1e-14)
    np.testing.assert_allclose(first, 0.5 * lattice, rtol=1e-13, atol=1e-13)


def test_an_axial_grid_without_sizes_lies_on_the_axis_and_refuses_bad_settings():
    from lighthit.axial_source import AxialGrid
    assert AxialGrid().flat and AxialGrid(cell_m=0.1, axial_only=True).flat
    assert not AxialGrid(cell_m=0.1).flat
    with pytest.raises(ValueError):
        AxialGrid(element_order=0)
    with pytest.raises(ValueError):
        AxialSource.of(make_event(count=20), 2, [0.0], cell_m=-1.0)


def earlier_axial_channels(elements, degree, omega, *, azimuthal_degree, cell_m,
                           element_order=2, budget_bytes=192 * 2 ** 20):
    """The table of the earlier AxialSource.of, in its order: node by node, block by block."""
    from itertools import product
    from scipy.sparse import coo_matrix

    frame = AxisFrame.of(elements)
    channels = channel_index(degree, azimuthal_degree)
    kept, channel_degree = channels.flat_index, channels.degree
    photons = np.asarray(elements.photons, float)
    nodes, node_weights = np.polynomial.legendre.leggauss(element_order)
    nodes, node_weights = (nodes + 1) / 2, node_weights / 2
    midpoint = frame.coordinates(elements)
    z = midpoint.z_m
    local = np.stack((midpoint.offset_m @ frame.first,
                      midpoint.offset_m @ frame.second), axis=-1)
    spacing = np.array([cell_m, cell_m, cell_m])
    origin = np.array([z.min() - cell_m, local[:, 0].min() - cell_m, local[:, 1].min() - cell_m])
    geometry = []
    for fraction, node_weight in zip(nodes, node_weights):
        point = frame.coordinates(elements, fraction)
        position = np.stack((point.z_m, point.offset_m @ frame.first,
                             point.offset_m @ frame.second), axis=-1)
        lattice = (position - origin) / spacing
        base = np.floor(lattice).astype(np.int64)
        remainder = lattice - base
        corners = []
        for step in product((0, 1), (0, 1), (0, 1)):
            shift = np.array(step, dtype=np.int64)
            weight = np.full(len(z), float(node_weight))
            for a in range(3):
                weight = weight * (remainder[:, a] if shift[a] else 1 - remainder[:, a])
            corners.append((base + shift[None, :], weight))
        geometry.append((corners, point.time_ns))
    keys = np.concatenate([key for corners, _ in geometry for key, _ in corners], axis=0)
    unique, flat_inverse = np.unique(keys, axis=0, return_inverse=True)
    flat_inverse = flat_inverse.reshape(-1, len(z))
    table = np.zeros((len(unique), len(kept), len(omega)), complex)
    reference = float(np.asarray(elements.start_ns).min())
    chunk = int(np.clip(budget_bytes // max(len(kept) * len(omega) * 16, 1), 256, 20000))
    row = 0
    for corners, time_f in geometry:
        targets = flat_inverse[row:row + len(corners)]
        row += len(corners)
        for begin in range(0, len(elements), chunk):
            piece = slice(begin, begin + chunk)
            size = len(z[piece])
            harmonics = real_spherical_harmonics(degree, frame.rotate(elements.direction[piece]),
                                                 azimuthal_degree)
            cone = eval_legendre(channel_degree[None, :], elements.cone_cosine[piece][:, None])
            angular = cone * harmonics
            phase = np.exp(1j * omega[None, :] * (time_f[piece] - reference)[:, None])
            payload = (angular[:, :, None] * phase[:, None, :]).reshape(size, -1)
            rows = np.concatenate([target[piece] for target in targets])
            columns = np.tile(np.arange(size), len(corners))
            data = np.concatenate([photons[piece] * weight[piece] for _, weight in corners])
            touched, local_rows = np.unique(rows, return_inverse=True)
            spread = coo_matrix((data, (local_rows, columns)), shape=(len(touched), size)).tocsr()
            table[touched] += (spread @ payload).reshape(len(touched), len(kept), len(omega))
    return table


def test_a_large_event_keeps_the_earlier_order_of_the_additions_to_the_last_bit():
    """25000 elements make two blocks of at most 20000 per chord node.

    The golden events do not reach a second block, so this is the check that
    the blocks and their order are those of the earlier code.
    """
    event = make_event(count=25000, seed=11)
    omega = np.linspace(0.0, 1.2, 5)
    source = AxialSource.of(event, 4, omega, azimuthal_degree=1, cell_m=0.3)
    earlier = earlier_axial_channels(event, 4, omega, azimuthal_degree=1, cell_m=0.3)
    assert source.channels.shape == earlier.shape
    assert np.array_equal(source.channels, earlier)
