r"""Independent references for the directional-OM kernel.

Why
---
Two general references check different parts of the production calculation.
An axial special case checks the reduction to one angular variable.

``khat_quadrature_response`` keeps the azimuthal-block solve of
:mod:`lighthit.angular` and replaces everything above it -- the
Clebsch-Gordan contraction, the parity rule, the collapse into the ``r_hat``
frame -- by an explicit numerical integral over the direction of ``k``, with
the source and the module axis rotated into each node's own frame by hand.
It is the check of the *factorisation*.

``dense_angular_reference`` goes further and drops the blocks as well. It
builds the streaming operator ``<Y_lm| s |Y_l'm'>`` once by quadrature over the
photon direction, assembles the full lab-frame matrix for every ``(k, k_hat)``
and inverts it. Nothing in it knows that the problem separates in ``m``, that
``a_lm = sqrt((l^2-m^2)/(4l^2-1))``, or that a parity rule exists. It is
affordable only at small degree, which is exactly where it is wanted.

``axisymmetric_reference`` covers the special case in which the source axis,
the module axis and the displacement all coincide: the azimuthal integral is
then trivial and the whole response is a one-dimensional quadrature.

None of these is a production path and none is optimised.

Notation
--------
============================  ======================  ==============  ================================
Symbol                        Code                    Unit            Meaning
============================  ======================  ==============  ================================
:math:`k`                     ``k_per_m``             inverse metre   wave number of the Fourier transform
:math:`\hat k`                ``nodes``               unit vector     direction of the wave vector
:math:`d\hat k`               ``node_weights``        steradian       weight of one direction node
:math:`\mathbf r`             ``displacement_m``      metre           receiver minus source
:math:`\omega`                ``omega_per_ns``        radian/ns       modulation frequency of the source
:math:`v`                     ``speed_m_per_ns``      metre/ns        group speed of light in the medium
:math:`\mu_t,\ \mu_s`         ``extinction_per_m``,   inverse metre   extinction and scattering coefficients
                              ``scattering_per_m``
:math:`g`                     ``g``                   dimensionless   Henyey-Greenstein anisotropy
:math:`L`                     ``scattering_degree``   dimensionless   highest Legendre degree of scattering
:math:`J`                     ``source_degree``       dimensionless   highest degree of the source moments
:math:`L_A`                   ``acceptance_degree``   dimensionless   highest degree of the module acceptance
:math:`S_{\ell m}`            ``moments``             dimensionless   real lab-frame moments of the emission
:math:`\alpha_\lambda`        ``alpha``               dimensionless   Legendre coefficients of the module
                                                                      acceptance in the angle to its axis
:math:`\hat d`                ``look_direction``      unit vector     axis of the module (direction it looks)
:math:`\nu`                   ``nu``                  dimensionless   signed azimuthal order in a node frame
:math:`B_{|\nu|\lambda\ell}`  ``block``               metre           row :math:`\lambda` of the resolvent block
                                                                      of order :math:`|\nu|`, from
                                                                      :func:`~lighthit.angular.resolvent_rows`
:math:`M_{\ell 0}`            ``moments_m0``          dimensionless   axial moments of the emission
============================  ======================  ==============  ================================

Method
------
The response of a module at displacement :math:`\mathbf r` is, for each of the two
scattered orders (the first finite-:math:`L` order and all higher orders),

.. math::
    R = \int \frac{k^2\,dk}{(2\pi)^3} \int d\hat k\; e^{+ik\,\hat k\cdot\mathbf r}
        \sum_{\lambda\mu} \alpha_\lambda\, Y_{\lambda\mu}(\hat d)\,
        G^{\rm order}_{\lambda\mu}(k,\hat k),

with :math:`G` the angular resolvent applied to the source moments :math:`M = S`.
The three routes differ in how :math:`G` is obtained at one :math:`(k,\hat k)`.

1. Prepare source and receiver moments and the radial Fourier rule
   :math:`k_i, dk_i` of ``SolverSettings.quadrature``; the radial weight is
   :math:`dk\,k^2/(2\pi)^3`.
2. Form either the rotated azimuthal blocks or the dense streaming matrices.

   (a) Blocks: rotate :math:`S_{\ell m}` and :math:`Y_{\lambda\mu}(\hat d)` into the
       frame whose polar axis is :math:`\hat k`; the order-:math:`\nu` part of
       :math:`G` is then :math:`\sum_\ell B_{|\nu|\lambda\ell}(k)\, S'_{\ell\nu}`.
   (b) Dense: :math:`D_0 = (\mu_t - i\omega/v)\,I + ik\,\hat k\cdot\mathbf S`, with
       :math:`\mathbf S` the streaming operator and
       :math:`\Gamma_{\ell m,\ell m} = \mu_s g^\ell` for :math:`\ell \le L`, else 0.
       Solve :math:`G_0 = D_0^{-1}M`, :math:`G_1 = D_0^{-1}\Gamma G_0` and
       :math:`G = (D_0-\Gamma)^{-1}M`.
3. Contract with the receiver moments :math:`\alpha_\lambda Y_{\lambda\mu}(\hat d)`
   and integrate with :math:`k^2\,dk\,d\hat k / (2\pi)^3`: order one uses
   :math:`G_1`, the higher orders :math:`G - G_0 - G_1`.

Quadrature sizes
----------------
The defaults of ``polar_order`` (40, 24 and 400 in the three routes) and of
``quadrature_order`` (64) are working values, not derived. Gauss-Legendre of
order :math:`P` is exact for polynomials of degree :math:`2P-1`; the integrand in
:math:`\hat k` is the plane wave :math:`e^{ik\hat k\cdot\mathbf r}`, whose harmonic
content grows like :math:`k_{\max}|\mathbf r|`, times harmonics up to degree
:math:`J + L_A`. Doubling ``polar_order`` and comparing the answers is the
check; ``tests/test_directional.py`` uses 24 to 30 and
``scripts/probe_bipolar_identity.py`` takes ``polar_order`` as an argument.

See the directional checks in ``docs/experimental.md``.
"""
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import roots_legendre

from ..phase_functions import required_asymmetry
from ..angular import ResolventRows, check_degree, resolvent_rows
from ..cache import MOMENT_ORDERS
from ..axial_source import real_spherical_harmonics
from ..green import SolverSettings
from ..medium import Medium
from ..rotation import components_in_frame, real_rotation_rows

__all__ = ["SphericalRule", "spherical_quadrature", "khat_quadrature_response",
           "dense_angular_reference", "axisymmetric_reference"]


@dataclass(frozen=True)
class SphericalRule:
    """Nodes and weights of a quadrature on the unit sphere.

    ``rule`` unpacks as ``directions, solid_angle_sr = rule``.

    Attributes
    ----------
    directions : (n, 3) array
        Unit vectors of the nodes.
    solid_angle_sr : (n,) array
        Weight of each node, steradian; the weights sum to :math:`4\\pi`.
    """
    directions: np.ndarray
    solid_angle_sr: np.ndarray

    def __iter__(self) -> Iterator[np.ndarray]:
        yield self.directions
        yield self.solid_angle_sr


@dataclass(frozen=True)
class NodeAngles:
    """Polar axis of a node frame.

    Attributes
    ----------
    cos_theta : (n,) array
        Cosine of the angle to +z.
    phi : (n,) array
        Azimuth from +x toward +y, radian.
    """
    cos_theta: np.ndarray
    phi: np.ndarray


@dataclass(frozen=True)
class NodeFrameMoments:
    r"""Source and receiver expressed in the frame of each node.

    Attributes
    ----------
    rotated_source : (n, J + 1, 2 L_A + 1) array
        :math:`S'_{\ell\nu}` at node ``i``, index ``[i, l, nu + L_A]``.
    receiver_harmonics : (n, (L_A + 1)**2) array
        :math:`Y_{\lambda\nu}(\hat d')` of the module axis in the same frame,
        index ``[i, lam*lam + lam + nu]``.
    """
    rotated_source: np.ndarray
    receiver_harmonics: np.ndarray


def spherical_quadrature(polar_order: int = 32,
                         azimuth_count: int | None = None) -> SphericalRule:
    r"""Gauss-Legendre in cos(theta) times the uniform rule in azimuth.

    The nodes are :math:`\hat k_{ij} = (\sin\theta_i\cos\varphi_j,
    \sin\theta_i\sin\varphi_j, x_i)` with :math:`x_i=\cos\theta_i` the
    Gauss-Legendre roots of order ``polar_order`` and
    :math:`\varphi_j = 2\pi(j+\tfrac12)/n_\varphi`; the weights are
    :math:`w_i\,2\pi/n_\varphi`.

    The midpoint azimuth rule integrates the constant and annihilates Fourier
    modes with 0 < \|m\| < azimuth_count. The remaining m = 0 harmonics are
    Legendre polynomials, exact through degree 2*polar_order - 1. The default
    azimuth count, ``2 * polar_order + 1``, resolves all their orders. A
    tabulated Lebedev rule could use fewer nodes for a given degree, but the
    reference can afford the product rule.

    Parameters
    ----------
    polar_order : int
        Number of Gauss-Legendre nodes in cos(theta), at least 1. The default
        32 integrates polynomials of the direction through degree 63 exactly;
        it is the size used for the rotation of source moments in the tests.
    azimuth_count : int, optional
        Number of azimuth nodes, at least 1; default ``2 * polar_order + 1``.

    Returns
    -------
    SphericalRule
        ``polar_order * azimuth_count`` unit vectors and their weights, sr.

    Limits
    ------
    The weights always sum to :math:`4\pi`; the sum of
    :math:`w\,z^2` is :math:`4\pi/3`.

    Example
    -------
    >>> nodes, solid_angles = spherical_quadrature(polar_order=2)
    >>> nodes.shape
    (10, 3)
    >>> bool(np.isclose(solid_angles.sum(), 4 * np.pi))
    True
    >>> bool(np.isclose(solid_angles @ nodes[:, 2] ** 2, 4 * np.pi / 3))
    True
    """
    polar_order = check_degree(polar_order, "polar_order")
    if polar_order < 1:
        raise ValueError("polar_order must be positive")
    azimuth_nodes = 2 * polar_order + 1 if azimuth_count is None else int(azimuth_count)
    if azimuth_nodes < 1:
        raise ValueError("azimuth_count must be positive")
    cos_theta, polar_weights = roots_legendre(polar_order)
    phi = 2 * np.pi * (np.arange(azimuth_nodes) + 0.5) / azimuth_nodes
    sin_theta = np.sqrt(np.clip(1 - cos_theta * cos_theta, 0, None))
    directions = np.stack(
        (np.outer(sin_theta, np.cos(phi)).ravel(),
         np.outer(sin_theta, np.sin(phi)).ravel(),
         np.repeat(cos_theta, azimuth_nodes)), axis=1)
    solid_angle_sr = np.repeat(polar_weights, azimuth_nodes) * (2 * np.pi / azimuth_nodes)
    return SphericalRule(directions=directions, solid_angle_sr=solid_angle_sr)


def _radial_weights(k_per_m: np.ndarray, dk_per_m: np.ndarray) -> np.ndarray:
    r"""Weights :math:`dk\,k^2/(2\pi)^3` of the radial Fourier rule."""
    return (dk_per_m * k_per_m * k_per_m) / (2 * np.pi) ** 3


def _signed_orders(m: int) -> tuple[int, ...]:
    r"""Orders :math:`\nu = \pm m` of the block :math:`|\nu| = m` (one for ``m = 0``)."""
    return (0,) if m == 0 else (+m, -m)


@dataclass(frozen=True)
class _AngularInput:
    """Validated input of the block and dense routes.

    Attributes
    ----------
    moments : (n,) array
        Real lab-frame source moments :math:`S_{\\ell m}`, flat in the
        ``l*l + l + m`` order, ``n = (source_degree + 1)**2``.
    source_degree : int
        :math:`J`.
    acceptance_degree : int
        :math:`L_A`.
    alpha : (>= L_A + 1,) array
        :math:`\\alpha_\\lambda`, dimensionless.
    displacement_m : (3,) array
        Receiver minus source, metre.
    look_direction : (3,) array
        Unit vector along the module axis.
    k_per_m, dk_per_m : (K,) arrays
        Nodes and weights of the radial rule, 1/m.
    """
    moments: np.ndarray
    source_degree: int
    acceptance_degree: int
    alpha: np.ndarray
    displacement_m: np.ndarray
    look_direction: np.ndarray
    k_per_m: np.ndarray
    dk_per_m: np.ndarray

    @property
    def radial_weights(self) -> np.ndarray:
        return _radial_weights(self.k_per_m, self.dk_per_m)


def _prepare_angular(settings: SolverSettings, source_moments: ArrayLike,
                     displacement_m: ArrayLike, look_direction: ArrayLike,
                     alpha: ArrayLike, acceptance_degree: int | None) -> _AngularInput:
    moments = np.asarray(source_moments, float)
    size = int(round(np.sqrt(len(moments))))
    if size * size != len(moments):
        raise ValueError("source_moments must have length (degree+1)**2")
    source_degree = size - 1
    if acceptance_degree is None:
        acceptance_degree = source_degree
    else:
        acceptance_degree = check_degree(acceptance_degree, "acceptance_degree")
    look = np.asarray(look_direction, float)
    k_per_m, dk_per_m = settings.quadrature()
    return _AngularInput(moments=moments, source_degree=source_degree,
                         acceptance_degree=acceptance_degree,
                         alpha=np.asarray(alpha, float),
                         displacement_m=np.asarray(displacement_m, float),
                         look_direction=look / np.linalg.norm(look),
                         k_per_m=k_per_m, dk_per_m=dk_per_m)


def _node_angles(nodes: np.ndarray) -> NodeAngles:
    """Cosine to +z and azimuth from +x toward +y of each node."""
    radius = np.linalg.norm(nodes, axis=1)
    cos_theta = np.clip(nodes[:, 2] / radius, -1.0, 1.0)
    return NodeAngles(cos_theta=cos_theta, phi=np.arctan2(nodes[:, 1], nodes[:, 0]))


def _rotate_moments(inputs: _AngularInput, nodes: np.ndarray) -> NodeFrameMoments:
    r"""Express source moments and receiver harmonics in the frame of each node.

    The module axis and the source moments must be expressed in ONE frame per
    node: the sum over :math:`\nu` is invariant under the choice of transverse
    axes, but only if both factors use the same choice. The source moments
    turn by the rows :math:`E^\ell_{\nu m}` of
    :func:`~lighthit.rotation.real_rotation_rows`,

    .. math::
        S'_{\ell\nu} = \sum_m E^\ell_{\nu m}\, S_{\ell m},

    and the module axis by :func:`~lighthit.rotation.components_in_frame`.
    """
    degree = inputs.source_degree
    acceptance_degree = inputs.acceptance_degree
    angles = _node_angles(nodes)
    look_in_node_frame = components_in_frame(
        vectors=np.broadcast_to(inputs.look_direction, (len(nodes), 3)),
        cos_theta=angles.cos_theta, phi=angles.phi)
    receiver_harmonics = real_spherical_harmonics(acceptance_degree, look_in_node_frame)
    rows = real_rotation_rows(degree=degree, max_out=acceptance_degree, max_in=degree,
                              cos_theta=angles.cos_theta, phi=angles.phi)
    rotated_source = np.zeros((len(nodes), degree + 1, 2 * acceptance_degree + 1))
    for l in range(degree + 1):
        source_block = inputs.moments[l * l:(l + 1) * (l + 1)]
        rotated_source[:, l] = rows[:, l, :, degree - l:degree + l + 1] @ source_block
    return NodeFrameMoments(rotated_source=rotated_source,
                            receiver_harmonics=receiver_harmonics)


def _contract_blocks(orders: ResolventRows, radial_weights: np.ndarray,
                     direction_weights: np.ndarray, fourier_phase: np.ndarray,
                     alpha: np.ndarray, node_frame: NodeFrameMoments,
                     source_degree: int, acceptance_degree: int) -> np.ndarray:
    r"""Sum receiver degree and signed azimuthal orders in each node frame.

    For each scattered order the response is

    .. math::
        R = \sum_{k,\hat k} \frac{dk\,k^2}{(2\pi)^3}\, d\hat k\;
            e^{+ik\,\hat k\cdot\mathbf r}
            \sum_{\lambda,\nu} \alpha_\lambda Y_{\lambda\nu}(\hat d')
            \sum_{\ell\le J} B_{|\nu|\lambda\ell}(k)\, S'_{\ell\nu},

    with :math:`B_{|\nu|\lambda\ell}(k)` the block rows of
    :func:`~lighthit.angular.resolvent_rows` and :math:`\hat d'` the module
    axis in the frame of :math:`\hat k`. Rotation into the same frame gives
    both factors the same signed order :math:`\nu`. The block itself depends
    on :math:`|\nu|` only, and :math:`|\nu|\le\lambda`.

    Parameters
    ----------
    orders : ResolventRows
        The two scattered orders, ``(m, lam) -> (K, J + 1)`` blocks.
    radial_weights : (K,) array
        :math:`dk\,k^2/(2\pi)^3`.
    direction_weights : (n,) array
        :math:`d\hat k` of each node, sr (with any trivial azimuth factor).
    fourier_phase : (K, n) array
        :math:`e^{ik\,\hat k\cdot\mathbf r}`.
    alpha : (>= L_A + 1,) array
        :math:`\alpha_\lambda`.
    node_frame : NodeFrameMoments
        Source moments and module harmonics in each node frame.
    source_degree, acceptance_degree : int
        :math:`J` and :math:`L_A`.

    Returns
    -------
    (2,) complex array
        The two scattered orders of :data:`~lighthit.cache.MOMENT_ORDERS`.
    """
    total = np.zeros(len(MOMENT_ORDERS), complex)
    node_weights = radial_weights[:, None] * direction_weights[None, :]
    for order_index, rows_by_block in enumerate(orders):
        integrand = np.zeros(fourier_phase.shape, complex)
        for (m, lam), block in rows_by_block.items():
            for nu in _signed_orders(m):
                if abs(nu) > lam:
                    continue
                source_term = (block[:, :source_degree + 1]
                               @ node_frame.rotated_source[:, :, nu + acceptance_degree].T)
                receiver_term = (alpha[lam]
                                 * node_frame.receiver_harmonics[:, lam * lam + lam + nu])
                integrand += receiver_term[None, :] * source_term
        total[order_index] = np.sum(node_weights * fourier_phase * integrand)
    return total


def khat_quadrature_response(medium: Medium, settings: SolverSettings, omega_per_ns: float,
                             source_moments: ArrayLike, displacement_m: ArrayLike,
                             look_direction: ArrayLike, alpha: ArrayLike, *,
                             acceptance_degree: int | None = None, polar_order: int = 40,
                             backend: str = "numpy") -> np.ndarray:
    r"""Response of one point source at the origin, by explicit ``k_hat`` quadrature.

    ``source_moments`` are the real lab-frame moments ``S_lm`` of the emission
    distribution, flat in the ``l*l + l + m`` order of
    :func:`~lighthit.axial_source.real_spherical_harmonics`.
    Returns the two scattered orders of :data:`~lighthit.cache.MOMENT_ORDERS`.
    The integral is the formula of :func:`_contract_blocks`, summed over
    :func:`spherical_quadrature` nodes with ``polar_order`` Gauss-Legendre
    nodes in :math:`\cos\theta`.

    Parameters
    ----------
    medium : Medium
    settings : SolverSettings
        Radial Fourier rule and scattering degree :math:`L`.
    omega_per_ns : float
        Modulation frequency :math:`\omega`, rad/ns.
    source_moments : ((J + 1)**2,) array
        :math:`S_{\ell m}`, dimensionless.
    displacement_m : (3,) array
        Receiver minus source, metre.
    look_direction : (3,) array
        Axis of the module; normalised here.
    alpha : (>= L_A + 1,) array
        :math:`\alpha_\lambda`, dimensionless.
    acceptance_degree : int, optional
        :math:`L_A \le L`; default :math:`J`.
    polar_order : int
        Gauss-Legendre nodes in :math:`\cos\hat k_z` (see the module
        docstring on quadrature sizes).
    backend : {"numpy", "numba"}
        Backend of the free ratios in :func:`~lighthit.angular.resolvent_rows`.

    Returns
    -------
    (2,) complex array
        Order one (finite :math:`L`) and orders two and higher.

    Limits
    ------
    The two scattered orders vanish in a purely absorbing medium
    (:math:`\mu_s = 0`, so :math:`\Gamma = 0`).

    Example
    -------
    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> absorbing = Medium(absorption_per_m=1., scattering_per_m=0., g=0.,
    ...                    group_index=1.)
    >>> kwargs = dict(settings=settings, omega_per_ns=0.,
    ...               source_moments=[1.], displacement_m=[0., 0., 1.],
    ...               look_direction=[0., 0., 1.], alpha=[1.], polar_order=2)
    >>> np.allclose(khat_quadrature_response(medium=absorbing, **kwargs), [0., 0.])
    True

    With scattering the answer is not zero. The dense route, which shares
    nothing with the blocks but the physics, truncates streaming at its basis
    degree, so the isotropic source is padded with zeros to degree 8; then both
    give the same two numbers (to 3e-9 here):

    >>> scattering = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.,
    ...                     group_index=1.)
    >>> padded = np.zeros(9 ** 2)
    >>> padded[0] = 1.
    >>> kwargs.update(source_moments=padded, acceptance_degree=0, polar_order=4)
    >>> by_blocks = khat_quadrature_response(medium=scattering, **kwargs)
    >>> by_dense = dense_angular_reference(medium=scattering, quadrature_order=16, **kwargs)
    >>> bool(abs(by_blocks[0]) > 0)
    True
    >>> bool(np.allclose(by_blocks, by_dense, rtol=1e-7, atol=0))
    True
    """
    # 1. Prepare the lab moments and radial rule.
    inputs = _prepare_angular(settings=settings, source_moments=source_moments,
                              displacement_m=displacement_m, look_direction=look_direction,
                              alpha=alpha, acceptance_degree=acceptance_degree)
    # 2. Solve the azimuthal blocks and rotate both factors into the node frame.
    orders = resolvent_rows(k_per_m=inputs.k_per_m, omega_per_ns=omega_per_ns,
                            medium=medium, scattering_degree=settings.scattering_degree,
                            output_degree=inputs.source_degree,
                            acceptance_degree=inputs.acceptance_degree, backend=backend)
    rule = spherical_quadrature(polar_order)
    node_frame = _rotate_moments(inputs, rule.directions)
    # 3. Contract each block and integrate over k and its direction.
    fourier_phase = np.exp(1j * inputs.k_per_m[:, None]
                           * (rule.directions @ inputs.displacement_m)[None, :])
    return _contract_blocks(orders=orders, radial_weights=inputs.radial_weights,
                            direction_weights=rule.solid_angle_sr,
                            fourier_phase=fourier_phase, alpha=inputs.alpha,
                            node_frame=node_frame, source_degree=inputs.source_degree,
                            acceptance_degree=inputs.acceptance_degree)


def _batched_solve(matrices: np.ndarray, vectors: ArrayLike) -> np.ndarray:
    """Solve each (..., n, n) matrix against its broadcast (..., n) vector."""
    rhs = np.broadcast_to(np.asarray(vectors, complex),
                          matrices.shape[:-1])[..., None]
    return np.linalg.solve(matrices, rhs)[..., 0]


def _direction_operator(degree: int, quadrature_order: int = 64) -> np.ndarray:
    r""":math:`\langle Y_{\ell m}|\,\hat s_a\,|Y_{\ell' m'}\rangle` for :math:`a = x, y, z`.

    Built by quadrature over the sphere, without any recurrence coefficient, so
    a reference that uses it knows nothing about :math:`a_{\ell m}`.

    The integrand :math:`Y_{\ell m}\,s_a\,Y_{\ell' m'}` is a polynomial of
    degree :math:`\le 2N+1` in the direction (:math:`N` = ``degree``).
    :func:`spherical_quadrature` of order :math:`P` is exact through degree
    :math:`2P-1`, so the operator is exact for :math:`N \le P-1`; a larger
    ``degree`` is refused.

    Returns
    -------
    (3, (N+1)**2, (N+1)**2) array
        Index ``[a, i, j]`` with ``i, j`` in the ``l*l + l + m`` order.

    Example
    -------
    :math:`\langle Y_{00}|z|Y_{10}\rangle = \frac{\sqrt3}{4\pi}\int\cos^2\theta\,d\Omega
    = 1/\sqrt3` (``Y_10`` is flat index 2):

    >>> operator = _direction_operator(degree=1, quadrature_order=4)
    >>> bool(np.isclose(operator[2, 0, 2], 1 / np.sqrt(3)))
    True
    """
    if degree > quadrature_order - 1:
        raise ValueError(f"quadrature_order {quadrature_order} is exact only for "
                         f"degree <= {quadrature_order - 1}, got degree {degree}")
    rule = spherical_quadrature(quadrature_order)
    harmonics = real_spherical_harmonics(degree, rule.directions)
    return np.einsum("na,ni,nj->aij", rule.directions * rule.solid_angle_sr[:, None],
                     harmonics, harmonics, optimize=True)


def _padded_moments(inputs: _AngularInput, basis_degree: int) -> np.ndarray:
    """Source moments :math:`M`, zero above the source degree, up to ``basis_degree``."""
    padded = np.zeros((basis_degree + 1) ** 2)
    padded[:len(inputs.moments)] = inputs.moments
    return padded


def _degree_of_each_moment(basis_degree: int) -> np.ndarray:
    """The degree :math:`\\ell` of each flat index ``l*l + l + m``."""
    return np.concatenate([np.full(2 * l + 1, l) for l in range(basis_degree + 1)])


def _scattering_diagonal(medium: Medium, scattering_degree: int,
                         basis_degree: int) -> np.ndarray:
    r"""Diagonal of :math:`\Gamma`: :math:`\mu_s g^\ell` for :math:`\ell \le L`, else 0.

    :math:`g^\ell` is the Henyey-Greenstein Legendre coefficient of the phase
    function.
    """
    ell = _degree_of_each_moment(basis_degree)
    g = required_asymmetry(medium, "the directional reference")
    return np.where(ell <= scattering_degree,
                    medium.scattering_per_m * g ** ell, 0.0)


def _detector_vector(inputs: _AngularInput, basis_degree: int) -> np.ndarray:
    r"""Receiver weights :math:`\alpha_\lambda Y_{\lambda\mu}(\hat d)` in the basis, 0 above :math:`L_A`."""
    acceptance_degree = inputs.acceptance_degree
    look_harmonics = real_spherical_harmonics(acceptance_degree,
                                              inputs.look_direction[None, :])[0]
    detector = np.zeros((basis_degree + 1) ** 2)
    for lam in range(acceptance_degree + 1):
        for mu in range(-lam, lam + 1):
            flat = lam * lam + lam + mu
            detector[flat] = inputs.alpha[lam] * look_harmonics[flat]
    return detector


@dataclass(frozen=True)
class _DenseOrders:
    r"""Resolvents at all :math:`k` for one direction :math:`\hat k`.

    Attributes
    ----------
    first : (K, n) complex array
        :math:`G_1 = D_0^{-1}\Gamma G_0`.
    multiple : (K, n) complex array
        :math:`G - G_0 - G_1`, the orders two and higher.
    """
    first: np.ndarray
    multiple: np.ndarray


def _dense_orders_at_node(node: np.ndarray, operator: np.ndarray, k_per_m: np.ndarray,
                          free_diagonal: np.ndarray, scattering: np.ndarray,
                          moments: np.ndarray) -> _DenseOrders:
    r"""Solve the three dense systems at one direction :math:`\hat k`, all :math:`k`.

    .. math::
        D_0 = (\mu_t - i\omega/v) I + ik\,\hat k\cdot\mathbf S, \quad
        G_0 = D_0^{-1} M, \quad G_1 = D_0^{-1}\Gamma G_0, \quad
        G = (D_0-\Gamma)^{-1} M .

    ``free_diagonal`` is :math:`\mu_t - i\omega/v` as a matrix and ``scattering``
    the diagonal of :math:`\Gamma`.
    """
    streaming = np.einsum("a,aij->ij", node, operator)
    streaming_term = 1j * k_per_m[:, None, None] * streaming[None, :, :]
    free = free_diagonal[None, :, :] + streaming_term
    full = (free_diagonal - np.diag(scattering).astype(complex))[None, :, :] + streaming_term
    g0 = _batched_solve(free, moments)
    first = _batched_solve(free, scattering[None, :] * g0)
    g = _batched_solve(full, moments)
    return _DenseOrders(first=first, multiple=g - g0 - first)


def _integrate_dense(inputs: _AngularInput, medium: Medium, settings: SolverSettings,
                     omega_per_ns: float, operator: np.ndarray, rule: SphericalRule,
                     basis_degree: int) -> np.ndarray:
    r"""Sum :math:`\sum_{k,\hat k} (dk\,k^2/(2\pi)^3)\,d\hat k\,e^{ik\hat k\cdot\mathbf r}\,
    (\alpha Y)\cdot G` over the radial and direction nodes."""
    k_per_m = inputs.k_per_m
    moments = _padded_moments(inputs, basis_degree)
    scattering = _scattering_diagonal(medium, settings.scattering_degree, basis_degree)
    detector = _detector_vector(inputs, basis_degree)
    free_value = medium.extinction_per_m - 1j * omega_per_ns / medium.speed_m_per_ns
    free_diagonal = np.diag(free_value * np.ones(len(moments))).astype(complex)
    radial_weights = inputs.radial_weights
    total = np.zeros(len(MOMENT_ORDERS), complex)
    for node, solid_angle_sr in zip(rule.directions, rule.solid_angle_sr):
        orders = _dense_orders_at_node(node=node, operator=operator, k_per_m=k_per_m,
                                       free_diagonal=free_diagonal, scattering=scattering,
                                       moments=moments)
        phase = np.exp(1j * k_per_m * float(node @ inputs.displacement_m))
        weight = radial_weights * solid_angle_sr * phase
        total[0] += np.sum(weight * (orders.first @ detector))
        total[1] += np.sum(weight * (orders.multiple @ detector))
    return total


def dense_angular_reference(medium: Medium, settings: SolverSettings, omega_per_ns: float,
                            source_moments: ArrayLike, displacement_m: ArrayLike,
                            look_direction: ArrayLike, alpha: ArrayLike, *,
                            acceptance_degree: int | None = None, polar_order: int = 24,
                            quadrature_order: int = 64) -> np.ndarray:
    r"""Full lab-frame dense solve from quadrature of the streaming operator.

    Only for small degrees: the cost is one dense solve per (k, k_hat) node
    of size (N+1)**2. The basis keeps the degrees up to
    :math:`N=\max(L, J)`, the scattering degree and the source degree, so
    that every scattered degree and the receiver expansion fit in it; the
    acceptance degree must not exceed :math:`L`, as in
    :func:`~lighthit.angular.resolvent_rows`. Streaming above :math:`N` is
    truncated here, while the blocks carry it exactly by their free tail
    ratios; to raise :math:`N`, pad ``source_moments`` with zeros. For a source
    of degree 1 with :math:`L=4`, :math:`L_A=3`
    (``tests/test_directional.py::test_dense_basis_reaches_the_scattering_degree``),
    the two scattered orders differ from the blocks by 4 % and 20 % at
    :math:`N=1` (:math:`L_A=1`), by :math:`1.4\cdot10^{-4}` at :math:`N=4`,
    :math:`2.5\cdot10^{-6}` at 6, :math:`4.9\cdot10^{-8}` at 8 and
    :math:`1.0\cdot10^{-9}` at 10 (largest difference over the largest value).
    The same test makes the :math:`N=1` comparison; for :math:`N\ge4` repeat its
    ``dense_angular_reference`` call with ``source_moments`` padded with zeros
    to ``(N + 1)**2`` entries, ``polar_order=24``, ``quadrature_order=32``,
    on its ``strongly attenuating`` medium at :math:`\omega=0`.

    With :math:`D_0=(\mu_t-i\omega/v)I+ik\,\hat k\cdot\mathbf S` and diagonal
    scattering matrix :math:`\Gamma_{\ell m,\ell m}=\mu_s g^\ell` for
    :math:`\ell\le L` and 0 above (the Henyey-Greenstein Legendre coefficient),
    solve :math:`G_0=D_0^{-1}M`, :math:`G_1=D_0^{-1}\Gamma G_0` and
    :math:`G=(D_0-\Gamma)^{-1}M`. Here
    :math:`\mathbf S_{\ell m,\ell'm'}=\langle Y_{\ell m}|\hat{\mathbf s}|Y_{\ell'm'}\rangle`
    is the streaming operator of :func:`_direction_operator` and :math:`M` the
    source moments padded with zeros to degree :math:`N`. The two integrated
    contributions use :math:`G_1` and :math:`G-G_0-G_1`, contracted with
    :math:`\alpha_\lambda Y_{\lambda\mu}(\hat d)`.

    Parameters
    ----------
    medium : Medium
    settings : SolverSettings
        Radial Fourier rule and scattering degree :math:`L`.
    omega_per_ns : float
        Modulation frequency :math:`\omega`, rad/ns.
    source_moments : ((J + 1)**2,) array
        :math:`S_{\ell m}`, dimensionless.
    displacement_m : (3,) array
        Receiver minus source, metre.
    look_direction : (3,) array
        Axis of the module; normalised here.
    alpha : (>= L_A + 1,) array
        :math:`\alpha_\lambda`, dimensionless.
    acceptance_degree : int, optional
        :math:`L_A \le L`; default :math:`J`. A larger value is refused.
    polar_order : int
        Gauss-Legendre nodes of the direction rule of :math:`\hat k`.
    quadrature_order : int
        Order of the rule that builds the streaming operator; it must exceed
        :math:`N` (see :func:`_direction_operator`).

    Returns
    -------
    (2,) complex array
        Order one (finite :math:`L`) and orders two and higher.

    Limits
    ------
    The two scattered orders vanish in a purely absorbing medium.

    Example
    -------
    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> kwargs = dict(medium=Medium(absorption_per_m=1., scattering_per_m=0., g=0.,
    ...                             group_index=1.),
    ...               settings=settings, omega_per_ns=0.,
    ...               source_moments=[1.], displacement_m=[0., 0., 1.],
    ...               look_direction=[0., 0., 1.], alpha=[1.], polar_order=2)
    >>> np.allclose(dense_angular_reference(quadrature_order=2, **kwargs), [0., 0.])
    True
    """
    # 1. Prepare the lab moments and radial rule.
    inputs = _prepare_angular(settings=settings, source_moments=source_moments,
                              displacement_m=displacement_m, look_direction=look_direction,
                              alpha=alpha, acceptance_degree=acceptance_degree)
    scattering_degree = settings.scattering_degree
    if inputs.acceptance_degree > scattering_degree:
        raise ValueError("acceptance_degree must not exceed scattering_degree")
    basis_degree = max(scattering_degree, inputs.source_degree)
    # 2. Integrate each Cartesian streaming matrix element in the basis N = max(L, J).
    operator = _direction_operator(basis_degree, quadrature_order)
    rule = spherical_quadrature(polar_order)
    # 3. Solve and contract in the lab frame for each node.
    return _integrate_dense(inputs=inputs, medium=medium, settings=settings,
                            omega_per_ns=omega_per_ns, operator=operator,
                            rule=rule, basis_degree=basis_degree)


def _axisymmetric_node_frame(moments_m0: np.ndarray, acceptance_degree: int,
                             cos_theta: np.ndarray) -> NodeFrameMoments:
    r"""Rotated source moments and module harmonics for coincident axes.

    The common axis is the lab :math:`z`. Seen from the frame whose polar axis
    is :math:`\hat k` with :math:`\hat k\cdot\hat z = x`, the lab :math:`z`
    has components :math:`(-\sqrt{1-x^2}, 0, x)`. The rotated source moment
    and the module harmonic are

    .. math::
        S'_{\ell\nu}(x) = M_{\ell 0}\sqrt{\frac{4\pi}{2\ell+1}}\,
            Y_{\ell\nu}(-\sqrt{1-x^2},0,x), \qquad
        Y_{\lambda\nu}(\hat d') = Y_{\lambda\nu}(-\sqrt{1-x^2},0,x),

    zero when :math:`\ell < |\nu|`. The factor :math:`\sqrt{4\pi/(2\ell+1)}`
    turns the real :math:`m=0` moment into the coefficient of the addition
    theorem.
    """
    source_degree = len(moments_m0) - 1
    sin_theta = np.sqrt(np.clip(1 - cos_theta * cos_theta, 0.0, None))
    lab_z_in_node_frame = np.stack((-sin_theta, np.zeros_like(cos_theta), cos_theta), axis=1)
    harmonics = real_spherical_harmonics(max(source_degree, acceptance_degree),
                                         lab_z_in_node_frame)
    ell = np.arange(source_degree + 1)
    scaled_moments = moments_m0 * np.sqrt(4 * np.pi / (2 * ell + 1))
    rotated_source = np.zeros((len(cos_theta), source_degree + 1, 2 * acceptance_degree + 1))
    for nu in range(-acceptance_degree, acceptance_degree + 1):
        by_degree = harmonics[:, ell * ell + ell + nu] * scaled_moments[None, :]
        by_degree[:, ell < abs(nu)] = 0.0
        rotated_source[:, :, nu + acceptance_degree] = by_degree
    receiver_harmonics = harmonics[:, :(acceptance_degree + 1) ** 2]
    return NodeFrameMoments(rotated_source=rotated_source,
                            receiver_harmonics=receiver_harmonics)


def axisymmetric_reference(medium: Medium, settings: SolverSettings, omega_per_ns: float,
                           moments_m0: ArrayLike, radius_m: float, alpha: ArrayLike, *,
                           acceptance_degree: int | None = None, polar_order: int = 400,
                           backend: str = "numpy") -> np.ndarray:
    r"""Source axis, module axis and displacement all along one line.

    ``moments_m0[l]`` is the real ``m = 0`` moment of the emission distribution
    about that common axis, and the module looks along the same axis (toward
    +z of that axis). The receiver sits at ``radius_m`` along +z of the same
    axis. Every node frame then differs from the lab frame by a single polar
    angle, the azimuthal integral over ``k_hat`` is exactly ``2 pi``, and the
    response becomes a product of two one-dimensional quadratures:

    .. math::
        R = 2\pi \sum_{k,x} \frac{dk\,k^2}{(2\pi)^3}\, w_x\, e^{ikrx}
            \sum_{\lambda,\nu} \alpha_\lambda Y_{\lambda\nu}(\hat d')
            \sum_\ell B_{|\nu|\lambda\ell}(k)\, S'_{\ell\nu}(x),

    with :math:`x = \hat k\cdot\hat z` on a Gauss-Legendre rule of order
    ``polar_order`` and :math:`r` = ``radius_m``.

    Note what does *not* simplify: the azimuthal blocks ``nu != 0`` still
    contribute, because the polar axis of each node frame is ``k_hat`` and not
    the symmetry axis. A reference that dropped them would be wrong, and the
    test that uses this function checks this contribution. The rotated source
    moment at node :math:`x=\hat{k}\cdot\hat{z}` is
    :math:`S'_{\ell\nu}(x) = M_{\ell 0}\sqrt{4\pi/(2\ell+1)}\,
    Y_{\ell\nu}(-\sqrt{1-x^2},0,x)`.

    Parameters
    ----------
    medium : Medium
    settings : SolverSettings
        Radial Fourier rule and scattering degree :math:`L`.
    omega_per_ns : float
        Modulation frequency :math:`\omega`, rad/ns.
    moments_m0 : (J + 1,) array
        :math:`M_{\ell 0}`, dimensionless.
    radius_m : float
        Distance of the receiver from the source along the axis, metre.
    alpha : (>= L_A + 1,) array
        :math:`\alpha_\lambda`, dimensionless.
    acceptance_degree : int, optional
        :math:`L_A \le L`; default :math:`J`.
    polar_order : int
        Gauss-Legendre nodes in :math:`x`.
    backend : {"numpy", "numba"}
        Backend of the free ratios in :func:`~lighthit.angular.resolvent_rows`.

    Returns
    -------
    (2,) complex array
        Order one (finite :math:`L`) and orders two and higher.

    Limits
    ------
    The two scattered orders vanish in a purely absorbing medium. For an
    isotropic source (``moments_m0 = [1.]``) it equals
    :func:`khat_quadrature_response` with ``displacement_m = [0, 0, radius_m]``.

    Example
    -------
    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> orders = axisymmetric_reference(
    ...     medium=Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.),
    ...     settings=settings, omega_per_ns=0., moments_m0=[1.], radius_m=1.,
    ...     alpha=[1.], polar_order=2)
    >>> np.allclose(orders, [0., 0.])
    True

    With scattering, the line route and the general route agree:

    >>> scattering = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.,
    ...                     group_index=1.)
    >>> on_axis = axisymmetric_reference(
    ...     medium=scattering, settings=settings, omega_per_ns=0., moments_m0=[1.],
    ...     radius_m=1., alpha=[1.], polar_order=8)
    >>> general = khat_quadrature_response(
    ...     medium=scattering, settings=settings, omega_per_ns=0., source_moments=[1.],
    ...     displacement_m=[0., 0., 1.], look_direction=[0., 0., 1.], alpha=[1.],
    ...     polar_order=8)
    >>> bool(np.allclose(on_axis, general, rtol=1e-8, atol=0))
    True
    """
    # 1. Prepare the moments, the radial rule and the polar rule in x = k_hat . z.
    moments = np.asarray(moments_m0, float)
    source_degree = len(moments) - 1
    if acceptance_degree is None:
        acceptance_degree = source_degree
    else:
        acceptance_degree = check_degree(acceptance_degree, "acceptance_degree")
    k_per_m, dk_per_m = settings.quadrature()
    x, polar_weights = roots_legendre(int(polar_order))
    # 2. Solve the azimuthal blocks and rotate both factors into the node frame.
    orders = resolvent_rows(k_per_m=k_per_m, omega_per_ns=omega_per_ns,
                            medium=medium, scattering_degree=settings.scattering_degree,
                            output_degree=source_degree,
                            acceptance_degree=acceptance_degree, backend=backend)
    node_frame = _axisymmetric_node_frame(moments, acceptance_degree, cos_theta=x)
    # 3. Contract each block; the azimuthal integral over k_hat is 2 pi.
    fourier_phase = np.exp(1j * k_per_m[:, None] * radius_m * x[None, :])
    return _contract_blocks(orders=orders,
                            radial_weights=_radial_weights(k_per_m, dk_per_m),
                            direction_weights=2 * np.pi * polar_weights,
                            fourier_phase=fourier_phase, alpha=np.asarray(alpha, float),
                            node_frame=node_frame, source_degree=source_degree,
                            acceptance_degree=acceptance_degree)
