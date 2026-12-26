r"""Arrival-direction moments of the fluence atlas: the preview charge of an OM with its real orientation.

Why
---
The preview of :mod:`lighthit.muon.preview` selects OMs with the scalar
fluence times the largest value of the OM acceptance, an estimate that does
not depend on where the OM looks. The OMs that the selection leaves out keep
a preview charge in the output, and that charge should use the acceptance in
the direction the light arrives from. For an acceptance that is a cubic
polynomial of the cosine, ten moments of the arrival directions per atlas
cell give this charge exactly (for the photon ensemble of the atlas).

Notation
--------
=========================================  ==================================  ==========
symbol                                     name in the code                    unit
=========================================  ==================================  ==========
:math:`\hat\rho,\ \hat\varphi,\ \hat z`    radial, azimuthal and axial unit    1
                                           vectors at a point beside the
                                           source axis (the meridian frame)
:math:`\hat d = (d_\rho, d_\varphi, d_z)`  direction of an arriving photon     1
                                           (``d_rho``, ``dz``)
:math:`\hat n = (n_\rho, n_\varphi, n_z)`  OM axis, the opposite of its        1
                                           orientation (``radial``,
                                           ``axial``, ``azimuthal_squared``
                                           :math:`= n_\varphi^2`)
:math:`A(c)`                               acceptance of the OM at             1
                                           :math:`c = \hat n\cdot\hat d`
:math:`\alpha_\lambda`                     Legendre coefficients of the        1
                                           acceptance
:math:`a_0..a_3`                           ``polynomial``: power coefficients  1
                                           of :math:`A`
:math:`M_{ij}`                             :math:`\langle d_\rho^i d_z^j       m\ :sup:`-2`
                                           \rangle`-weighted atlas of a        nm\ :sup:`-1`
                                           cell (per unit :math:`C_0`)
=========================================  ==================================  ==========

Method
------
1. **Moments** (:func:`angular_histogram`): with the paths of
   :func:`lighthit.muon.positive_fluence.photon_endpoints` turned onto the
   cone, every endpoint adds :math:`w\,d_\rho^i d_z^j`, :math:`i + j \le 3`,
   to its cell: the ten columns
   :math:`1, d_\rho, d_z, d_\rho^2, d_\rho d_z, d_z^2, d_\rho^3, d_\rho^2 d_z,
   d_\rho d_z^2, d_z^3` (``MOMENT_COUNT``). Column 0 is the scalar
   histogram of :func:`lighthit.muon.positive_fluence.endpoint_histogram`.
2. **Acceptance** (:func:`acceptance_legendre`,
   :func:`acceptance_polynomial`):
   :math:`A(c) = \sum_\lambda \alpha_\lambda \frac{2\lambda+1}{4\pi}
   P_\lambda(c) = a_0 + a_1 c + a_2 c^2 + a_3 c^3`; degree at most 3.
3. **Contraction** (:func:`cubic_response`). An axisymmetric source in a
   homogeneous medium is mirror symmetric about the meridian plane, so the
   odd powers of :math:`d_\varphi` average to zero and
   :math:`d_\varphi^2 = 1 - d_\rho^2 - d_z^2`. With
   :math:`u = n_\rho d_\rho + n_z d_z`:

   .. math::
       \langle c\rangle = n_\rho M_{10} + n_z M_{01},\qquad
       \langle c^2\rangle = \langle u^2\rangle
       + n_\varphi^2 (M_{00} - M_{20} - M_{02}),

   .. math::
       \langle c^3\rangle = \langle u^3\rangle + 3 n_\varphi^2 \big(
       n_\rho (M_{10} - M_{30} - M_{12}) + n_z (M_{01} - M_{21} - M_{03})\big),

   and :math:`\langle A\rangle = a_0 M_{00} + a_1\langle c\rangle
   + a_2\langle c^2\rangle + a_3\langle c^3\rangle`.
4. **On the axis** (:func:`axial_average`): at :math:`\rho = 0` the meridian
   is not defined; the moments are averaged over it,
   :math:`M_{10} = M_{11} = M_{30} = M_{12} = 0`,
   :math:`M_{20} = (M_{00} - M_{02})/2`, :math:`M_{21} = (M_{01} - M_{03})/2`.
5. **Charge** (:func:`query_angular_groups`): for every source group and OM
   the moments are interpolated as the scalar atlas
   (:func:`lighthit.muon.preview.screen_points`) and contracted; the sum
   over groups times :math:`C_0` and the OM area is the charge of orders 1
   and :math:`\ge 2`, photoelectrons.

Tests: ``tests/test_angular_preview.py`` (the contraction against the
weighted photon acceptance of a mirrored ensemble). Documentation:
``docs/muon-preview.md``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from .._jit import njit, prange

from .positive_fluence import MOMENT_COUNT, linear_bracket, onto_cone

if TYPE_CHECKING:
    from .positive_fluence import PositiveFluenceAtlas
    from .preview import Groups

#: Largest degree of the acceptance polynomial that the ten moments contract.
ACCEPTANCE_DEGREE = 3

#: Round-off bound of :func:`cubic_response` relative to
#: :math:`\max_k |a_k|\, M_{00}`: the contraction sums 19 terms (1, 2, 6
#: and 10 for :math:`a_0..a_3`), each at most :math:`3 |a_k| M_{00}`
#: (:math:`|M_{ij}| \le M_{00}`, :math:`|n| \le 1`) and formed with at most
#: 6 roundings, so the error is below :math:`(19 + 6)\,\epsilon \cdot 3
#: \cdot 19 \max_k|a_k|\, M_{00}`. A contracted acceptance below minus this
#: bound is refused as an error of the moments; between it and zero it is
#: set to 0. The bound takes the stored moments as exact: their own
#: summation round-off in the atlas builder is not in it.
NEGATIVE_ROUND_OFF = (19 + 6) * 3 * 19 * np.finfo(float).eps


# ---------------------------------------------------------------------------
# Step 1: moments
# ---------------------------------------------------------------------------

@njit(cache=True)
def angular_histogram(xyz: np.ndarray, directions: np.ndarray, weights: np.ndarray, cone_cos: float,
                      scale: float, rho_edges: np.ndarray,
                      z_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Ten arrival-direction moments :math:`\sum w\,d_\rho^i d_z^j` and :math:`\sum w^2` in every :math:`(\rho, z)` cell (step 1).

    Paths and last directions are turned onto the cone together
    (:func:`lighthit.muon.positive_fluence.onto_cone`).

    Parameters
    ----------
    xyz : (N, 3) array
        Endpoints, mean free paths.
    directions : (N, 3) array
        Last flight directions.
    weights : (N,) array
        :math:`w` of :func:`lighthit.muon.positive_fluence.path_weights`.
    cone_cos : float
        :math:`\cos\theta_c`.
    scale : float
        Mean free path, m.
    rho_edges, z_edges : arrays
        Cell edges, m.

    Returns
    -------
    moments : (A, B, 10) array
        The ten sums, in the order of the module docstring.
    weight_squared_sum : (A, B) array
        :math:`\sum w^2`.

    Example
    -------
    One photon at :math:`\rho = 1` arriving along :math:`+z`:

    >>> moments, squares = angular_histogram(xyz=np.array([[1.0, 0.0, 0.0]]),
    ...     directions=np.array([[0.0, 0.0, 1.0]]), weights=np.array([2.0]), cone_cos=1.0, scale=1.0,
    ...     rho_edges=np.array([0.0, 2.0]), z_edges=np.array([-1.0, 1.0]))
    >>> moments[0, 0].tolist()
    [2.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 2.0]
    """
    moments = np.zeros((len(rho_edges) - 1, len(z_edges) - 1, MOMENT_COUNT))
    weight_squared_sum = np.zeros(moments.shape[:2])
    cone_sin = np.sqrt(max(0., 1 - cone_cos * cone_cos))
    for i in range(len(xyz)):
        x, y, z = onto_cone(x=xyz[i, 0], y=xyz[i, 1], z=xyz[i, 2], cone_cos=cone_cos, cone_sin=cone_sin)
        x, y, z = x * scale, y * scale, z * scale
        rho = np.hypot(x, y)
        a = np.searchsorted(rho_edges, rho) - 1
        b = np.searchsorted(z_edges, z) - 1
        if 0 <= a < moments.shape[0] and 0 <= b < moments.shape[1]:
            dx, dy, dz = onto_cone(x=directions[i, 0], y=directions[i, 1], z=directions[i, 2],
                                   cone_cos=cone_cos, cone_sin=cone_sin)
            # radial component; on the axis the meridian is x
            d_rho = (x * dx + y * dy) / rho if rho > 0. else dx
            w = weights[i]
            row = moments[a, b]
            row[0] += w
            row[1] += w * d_rho
            row[2] += w * dz
            row[3] += w * d_rho * d_rho
            row[4] += w * d_rho * dz
            row[5] += w * dz * dz
            row[6] += w * d_rho * d_rho * d_rho
            row[7] += w * d_rho * d_rho * dz
            row[8] += w * d_rho * dz * dz
            row[9] += w * dz * dz * dz
            weight_squared_sum[a, b] += w * w
    return moments, weight_squared_sum


# ---------------------------------------------------------------------------
# Steps 2-4: acceptance, contraction, axis
# ---------------------------------------------------------------------------

def acceptance_legendre(alpha: np.ndarray) -> np.polynomial.Legendre:
    r"""The OM acceptance :math:`A(c) = \sum_\lambda \alpha_\lambda \frac{2\lambda+1}{4\pi} P_\lambda(c)` as a Legendre series (step 2).

    Parameters
    ----------
    alpha : (L + 1,) array
        :math:`\alpha_\lambda` of :meth:`lighthit.transport.TransportKernel.acceptance`.

    Returns
    -------
    numpy.polynomial.Legendre

    Example
    -------
    >>> acceptance_legendre(4 * np.pi * np.array([1.0, 0.5 / 3]))(1.0)
    np.float64(1.5)
    """
    alpha = np.asarray(alpha, float)
    return np.polynomial.Legendre(alpha * (2 * np.arange(len(alpha)) + 1) / (4 * np.pi))


def acceptance_polynomial(alpha: np.ndarray) -> np.ndarray:
    r"""Power coefficients :math:`a_0..a_3` of the acceptance (step 2).

    Parameters
    ----------
    alpha : (L + 1,) array
        :math:`\alpha_\lambda`, :math:`L \le 3`.

    Returns
    -------
    (4,) array
        :math:`a_0, a_1, a_2, a_3`, zeros above :math:`L`.

    Example
    -------
    :math:`A(c) = 1 + c/2`:

    >>> acceptance_polynomial(4 * np.pi * np.array([1.0, 0.5 / 3])).round(12).tolist()
    [1.0, 0.5, 0.0, 0.0]
    """
    coefficient = acceptance_legendre(alpha).convert(kind=np.polynomial.Polynomial).coef
    if len(coefficient) > ACCEPTANCE_DEGREE + 1:
        raise ValueError('angular preview moments support acceptance degree <= 3')
    polynomial = np.zeros(ACCEPTANCE_DEGREE + 1)
    polynomial[:len(coefficient)] = coefficient
    return polynomial


@njit(cache=True, inline='always')
def cubic_response(row: np.ndarray, radial: float, axial: float, azimuthal_squared: float,
                   polynomial: np.ndarray) -> float:
    r""":math:`\langle A(\hat n\cdot\hat d)\rangle` of one cell from its ten moments, the mirror-symmetric ensemble (step 3).

    Parameters
    ----------
    row : (10,) array
        :math:`M_{00}, M_{10}, M_{01}, M_{20}, M_{11}, M_{02}, M_{30}, M_{21}, M_{12}, M_{03}`.
    radial, axial : float
        :math:`n_\rho`, :math:`n_z`.
    azimuthal_squared : float
        :math:`n_\varphi^2`.
    polynomial : (4,) array
        :math:`a_0..a_3`.

    Returns
    -------
    float
        Same unit as ``row``.

    Example
    -------
    Photons all along :math:`+z`, OM looking along :math:`+z`, :math:`A = c`:

    >>> row = np.array([1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0])
    >>> cubic_response(row=row, radial=0.0, axial=1.0, azimuthal_squared=0.0,
    ...                polynomial=np.array([0.0, 1.0, 0.0, 0.0]))
    1.0
    """
    m0, x, z, xx, xz, zz, xxx, xxz, xzz, zzz = row
    first = radial * x + axial * z
    second = (radial * radial * xx + 2 * radial * axial * xz + axial * axial * zz
              + azimuthal_squared * (m0 - xx - zz))
    third = (radial ** 3 * xxx + 3 * radial * radial * axial * xxz
             + 3 * radial * axial * axial * xzz + axial ** 3 * zzz
             + 3 * azimuthal_squared * (radial * (x - xxx - xzz) + axial * (z - xxz - zzz)))
    return polynomial[0] * m0 + polynomial[1] * first + polynomial[2] * second + polynomial[3] * third


@njit(cache=True, inline='always')
def axial_average(row: np.ndarray) -> np.ndarray:
    r"""The ten moments averaged over the meridian, for a point on the axis (step 4).

    Parameters
    ----------
    row : (10,) array
        Moments in an arbitrary meridian.

    Returns
    -------
    (10,) array
        :math:`M_{10} = M_{11} = M_{30} = M_{12} = 0`,
        :math:`M_{20} = (M_{00} - M_{02})/2`, :math:`M_{21} = (M_{01} - M_{03})/2`,
        the others unchanged.

    Example
    -------
    >>> axial_average(np.arange(10.0)).tolist()
    [0.0, 0.0, 2.0, -2.5, 0.0, 5.0, 0.0, -3.5, 0.0, 9.0]
    """
    axial_row = row.copy()
    axial_row[1], axial_row[4], axial_row[6], axial_row[8] = 0., 0., 0., 0.
    axial_row[3] = .5 * (row[0] - row[5])
    axial_row[7] = .5 * (row[2] - row[9])
    return axial_row


# ---------------------------------------------------------------------------
# Step 5: charge
# ---------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def angular_points(points: np.ndarray, directions: np.ndarray, coefficient0: np.ndarray,
                   beta: np.ndarray, receivers: np.ndarray, looks: np.ndarray, areas: np.ndarray,
                   rho_nodes: np.ndarray, z_edges: np.ndarray, beta_nodes: np.ndarray,
                   moments: np.ndarray, polynomial: np.ndarray) -> np.ndarray:
    r"""Charge of orders 1 and :math:`\ge 2` at every OM from the source groups, with the OM axis (step 5).

    .. math::
        Q_{j,o} = \sum_i C_{0,i}\, S_j \sum_{\text{4 nodes}} w_{\rho} w_{\beta}\,
        \langle A\rangle\big(M_o(\beta, \rho, z_{ij}), \hat n_j\big),

    bilinear in :math:`(\rho, \beta)`, the cell in :math:`z`, as the scalar
    lookup; pairs outside the atlas in :math:`\rho` or :math:`z` add nothing.

    Parameters
    ----------
    points, directions : (G, 3) arrays
        Group positions (m) and unit axes.
    coefficient0, beta : (G,) arrays
        :math:`C_0` and :math:`\beta` of the groups.
    receivers, looks : (R, 3) arrays
        OM positions (m) and axes :math:`\hat n`.
    areas : (R,) array
        OM areas :math:`S_j`, m\ :sup:`2`.
    rho_nodes, z_edges, beta_nodes : arrays
        Atlas axes.
    moments : (K, 2, A, B, 10) array
        Arrival-direction moments.
    polynomial : (4,) array
        :math:`a_0..a_3`.

    Returns
    -------
    (R, 2) array
        Photoelectrons.

    Notes
    -----
    The OMs run in parallel as in :func:`lighthit.muon.preview.screen_points`:
    ``numba.get_num_threads()`` equal blocks of OMs, the groups of one OM
    summed in their order on one thread. A negative contracted response
    beyond the round-off bound :data:`NEGATIVE_ROUND_OFF` marks its OM, and
    the call raises after the loop.

    Time: the three preview lookups of the route (two of
    :func:`lighthit.muon.preview.screen_points`, one of
    :func:`angular_points`) on the golden
    1 TeV and 300 GeV muons, 68.5 and 48.8 million group-OM pairs each:
    8.07 and 7.00 s on one thread, 2.15 and 2.06 s on four (x3.76 and
    x3.40), equal byte for byte (``scripts/muon_preview/preview_threads.txt``).

    Example
    -------
    See :func:`query_angular_groups`.
    """
    charge = np.zeros((len(receivers), 2))
    negative = np.zeros(len(receivers), np.bool_)
    largest = np.max(np.abs(polynomial))
    for j in prange(len(receivers)):
        for i in range(len(points)):
            dx = receivers[j, 0] - points[i, 0]
            dy = receivers[j, 1] - points[i, 1]
            dz = receivers[j, 2] - points[i, 2]
            ux, uy, uz = directions[i]
            z = dx * ux + dy * uy + dz * uz
            px, py, pz = dx - z * ux, dy - z * uy, dz - z * uz
            rho = np.sqrt(px * px + py * py + pz * pz)
            if rho > rho_nodes[-1] or z < z_edges[0] or z >= z_edges[-1]:
                continue
            # OM axis in the meridian frame of the pair
            axial = looks[j, 0] * ux + looks[j, 1] * uy + looks[j, 2] * uz
            radial = (looks[j, 0] * px + looks[j, 1] * py + looks[j, 2] * pz) / rho if rho > 0. else 0.
            azimuthal_squared = max(1. - radial * radial - axial * axial, 0.)
            a, u = linear_bracket(rho_nodes, rho)
            b, v = linear_bracket(beta_nodes, beta[i])
            cell = min(np.searchsorted(z_edges, z, side='right') - 1, len(z_edges) - 2)
            for db in range(2):
                for da in range(2):
                    weight = (v if db else 1 - v) * (u if da else 1 - u) * coefficient0[i] * areas[j]
                    for order in range(2):
                        row = moments[b + db, order, a + da, cell]
                        if rho == 0.:
                            row = axial_average(row)
                        value = cubic_response(row=row, radial=radial, axial=axial,
                                               azimuthal_squared=azimuthal_squared, polynomial=polynomial)
                        if value < -NEGATIVE_ROUND_OFF * largest * max(row[0], np.finfo(np.float64).tiny):
                            negative[j] = True
                        charge[j, order] += weight * max(value, 0.)
    if negative.any():
        raise ValueError('negative angular fluence response')
    return charge


def query_angular_groups(atlas: PositiveFluenceAtlas, groups: Groups, detector: object,
                         alpha: np.ndarray) -> np.ndarray:
    r"""Preview charge of orders 1 and :math:`\ge 2` at every OM with its real acceptance and orientation (step 5).

    Parameters
    ----------
    atlas : PositiveFluenceAtlas
        With ``angular_moments``.
    groups : lighthit.muon.preview.Groups
        Source groups.
    detector : DetectorArray
        ``positions_m``, ``orientations`` (the OM axis is
        :math:`\hat n = -`orientation) and ``effective_area_m2``.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance, :math:`L \le 3`.

    Returns
    -------
    (R, 2) array
        Photoelectrons.

    Example
    -------
    One group on the axis of a cell with all photons along :math:`+z`; an
    OM of area 1 looking along :math:`+z` with :math:`A = 1 + c/2`:

    >>> from types import SimpleNamespace
    >>> from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    >>> moments = np.zeros((2, 2, 2, 1, 10))
    >>> moments[..., [0, 2, 5, 9]] = 1.0
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-1.0, 1.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=moments[..., 0].copy(),
    ...     sigma=np.zeros((2, 2, 2, 1)), metadata={}, angular_moments=moments)
    >>> groups = SimpleNamespace(points=np.zeros((1, 3)), directions=np.array([[0.0, 0.0, 1.0]]),
    ...                          coefficient0=np.ones(1), beta=np.array([0.9]))
    >>> detector = SimpleNamespace(positions_m=np.array([[0.0, 0.0, 0.5]]),
    ...     orientations=np.array([[0.0, 0.0, -1.0]]), effective_area_m2=np.ones(1))
    >>> query_angular_groups(atlas=atlas, groups=groups, detector=detector,
    ...                      alpha=4 * np.pi * np.array([1.0, 0.5 / 3])).round(12)
    array([[1.5, 1.5]])
    """
    polynomial = acceptance_polynomial(alpha)
    return angular_points(points=groups.points, directions=groups.directions,
                          coefficient0=groups.coefficient0, beta=groups.beta,
                          receivers=np.ascontiguousarray(detector.positions_m),
                          looks=np.ascontiguousarray(-detector.orientations),
                          areas=np.ascontiguousarray(detector.effective_area_m2),
                          rho_nodes=atlas.rho_nodes, z_edges=atlas.z_edges_m, beta_nodes=atlas.beta_nodes,
                          moments=atlas.angular_moments, polynomial=polynomial)
