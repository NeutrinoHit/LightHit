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
========================  ======================  ==============
Symbol                    Code                    Unit
========================  ======================  ==============
\(k\)                     ``k_per_m``             inverse metre
\(\hat k\)                ``nodes``               unit vector
\(\mathbf r\)             ``displacement_m``      metre
\(S_{\ell m}\)            ``moments``             dimensionless
\(\alpha_\lambda\)        ``alpha``               dimensionless
\(d\hat k\)               ``node_weights``        steradian
========================  ======================  ==============

Method
------
1. Prepare source and receiver moments and the radial Fourier rule.
2. Form either the rotated azimuthal blocks or the dense streaming matrices.
3. Contract the first-order and multiple-scattering solutions with the
   receiver moments and integrate with \(k^2\,dk\,d\hat k / (2\pi)^3\).

See the directional checks in ``docs/experimental.md``.
"""
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import roots_legendre

from ..angular import check_degree, resolvent_rows
from ..cache import MOMENT_ORDERS
from ..axial_source import real_spherical_harmonics
from ..green import SolverSettings
from ..medium import Medium
from ..rotation import components_in_frame, real_rotation_rows

__all__ = ["spherical_quadrature", "khat_quadrature_response",
           "dense_angular_reference", "axisymmetric_reference"]


def spherical_quadrature(polar_order: int = 32,
                         azimuth_count: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre in cos(theta) times the uniform rule in azimuth.

    The midpoint azimuth rule integrates the constant and annihilates Fourier
    modes with 0 < |m| < azimuth_count. The remaining m = 0 harmonics are
    Legendre polynomials, exact through degree 2*polar_order - 1. The default
    azimuth count resolves all their orders. A tabulated Lebedev rule could
    use fewer nodes for a given degree, but the reference can afford the
    product rule.

    >>> nodes, solid_angles = spherical_quadrature(polar_order=2)
    >>> nodes.shape
    (10, 3)
    >>> bool(np.isclose(solid_angles.sum(), 4 * np.pi))
    True
    """
    polar_order = check_degree(polar_order, "polar_order")
    if polar_order < 1:
        raise ValueError("polar_order must be positive")
    azimuth = 2 * polar_order + 1 if azimuth_count is None else int(azimuth_count)
    if azimuth < 1:
        raise ValueError("azimuth_count must be positive")
    x, w = roots_legendre(polar_order)
    phi = 2 * np.pi * (np.arange(azimuth) + 0.5) / azimuth
    sine = np.sqrt(np.clip(1 - x * x, 0, None))
    nodes = np.stack(
        (np.outer(sine, np.cos(phi)).ravel(),
         np.outer(sine, np.sin(phi)).ravel(),
         np.repeat(x, azimuth)), axis=1)
    weights = np.repeat(w, azimuth) * (2 * np.pi / azimuth)
    return nodes, weights


@dataclass(frozen=True)
class _AngularInput:
    moments: np.ndarray
    source_degree: int
    acceptance_degree: int
    alpha: np.ndarray
    displacement_m: np.ndarray
    look: np.ndarray
    k_per_m: np.ndarray
    dk_per_m: np.ndarray

    @property
    def radial_weights(self) -> np.ndarray:
        return (self.dk_per_m * self.k_per_m * self.k_per_m) / (2 * np.pi) ** 3


def _prepare_angular(settings, source_moments, displacement_m, look_direction, alpha,
                     acceptance_degree):
    moments = np.asarray(source_moments, float)
    size = int(round(np.sqrt(len(moments))))
    if size * size != len(moments):
        raise ValueError("source_moments must have length (degree+1)**2")
    degree = size - 1
    L_A = degree if acceptance_degree is None else check_degree(acceptance_degree,
                                                           "acceptance_degree")
    alpha = np.asarray(alpha, float)
    displacement = np.asarray(displacement_m, float)
    look = np.asarray(look_direction, float)
    look = look / np.linalg.norm(look)
    k_per_m, dk_per_m = settings.quadrature()
    return _AngularInput(moments=moments, source_degree=degree,
                         acceptance_degree=L_A, alpha=alpha,
                         displacement_m=displacement, look=look,
                         k_per_m=k_per_m, dk_per_m=dk_per_m)


def _rotate_moments(inputs, nodes):
    """Express both source moments and receiver harmonics in each node frame."""
    # The module axis and the source moments must be expressed in ONE frame per
    # node -- the sum over nu is invariant under the choice of transverse axes,
    # but only if both factors use the same choice.
    degree = inputs.source_degree
    L_A = inputs.acceptance_degree
    cosine, phi = _node_angles(nodes)
    look_local = components_in_frame(
        vectors=np.broadcast_to(inputs.look, (len(nodes), 3)),
        cos_theta=cosine, phi=phi)
    look_harmonics = real_spherical_harmonics(L_A, look_local)
    # rotate the source moments into each node frame: S'_lnu = sum_m E_lnu_m S_lm
    rows = real_rotation_rows(degree=degree, max_out=L_A, max_in=degree,
                              cos_theta=cosine, phi=phi)
    rotated = np.zeros((len(nodes), degree + 1, 2 * L_A + 1))
    for l in range(degree + 1):
        block = inputs.moments[l * l:(l + 1) * (l + 1)]
        rotated[:, l] = rows[:, l, :, degree - l:degree + l + 1] @ block
    return rotated, look_harmonics


def _contract_blocks(inputs, nodes, weights, rotated, look_harmonics, orders):
    r"""Sum receiver degree and signed azimuthal orders in each node frame.

    At fixed \(k,\hat k\) the response is
    \(\sum_{\lambda,\nu} \alpha_\lambda Y_{\lambda\nu}(\hat d')
    \sum_\ell B_{|\nu|,\lambda,\ell}(k) S'_{\ell\nu}\).
    Rotation into the same frame gives both factors the same signed order
    \(\nu\). The block itself depends on \(|\nu|\).
    """
    k = inputs.k_per_m
    degree = inputs.source_degree
    L_A = inputs.acceptance_degree
    carrier = np.exp(1j * k[:, None] * (nodes @ inputs.displacement_m)[None, :])
    total = np.zeros(len(MOMENT_ORDERS), complex)
    weight = inputs.radial_weights
    for axis, rows_by_block in enumerate(orders):
        value = np.zeros((len(k), len(nodes)), complex)
        for (m, lam), block in rows_by_block.items():
            for sign in ((0,) if m == 0 else (+1, -1)):
                nu = sign * m
                if abs(nu) > lam:
                    continue
                contribution = (block[:, :degree + 1]
                                @ rotated[:, :, nu + L_A].T)   # (k, nodes)
                value += (inputs.alpha[lam] * look_harmonics[:, lam * lam + lam + nu]
                          [None, :] * contribution)
        total[axis] = np.sum(weight[:, None] * weights[None, :] * carrier * value)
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

    The two scattered orders vanish in a purely absorbing medium.

    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> kwargs = dict(medium=Medium(1., 0., g=0., group_index=1.), settings=settings, omega_per_ns=0.,
    ...               source_moments=[1.], displacement_m=[0., 0., 1.],
    ...               look_direction=[0., 0., 1.], alpha=[1.], polar_order=2)
    >>> np.allclose(khat_quadrature_response(**kwargs), [0., 0.])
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
    nodes, weights = spherical_quadrature(polar_order)
    rotated, look_harmonics = _rotate_moments(inputs, nodes)
    # 3. Contract each block and integrate over k and its direction.
    return _contract_blocks(inputs=inputs, nodes=nodes, weights=weights,
                            rotated=rotated, look_harmonics=look_harmonics, orders=orders)


def _node_angles(nodes):
    """Return the cosine to +z and the azimuth from +x toward +y."""
    radius = np.linalg.norm(nodes, axis=1)
    cosine = np.clip(nodes[:, 2] / radius, -1.0, 1.0)
    return cosine, np.arctan2(nodes[:, 1], nodes[:, 0])


def _batched_solve(matrices, vectors):
    """Solve each (..., n, n) matrix against its broadcast (..., n) vector."""
    rhs = np.broadcast_to(np.asarray(vectors, complex),
                          matrices.shape[:-1])[..., None]
    return np.linalg.solve(matrices, rhs)[..., 0]


def _direction_operator(degree, quadrature_order=64):
    """``<Yreal_lm | s_a | Yreal_l'm'>`` for ``a = x, y, z``, by quadrature.

    Built without any recurrence coefficient, so a reference that uses it knows
    nothing about ``a_lm``.
    """
    nodes, weights = spherical_quadrature(quadrature_order)
    harmonics = real_spherical_harmonics(degree, nodes)
    return np.einsum("na,ni,nj->aij", nodes * weights[:, None], harmonics,
                     harmonics, optimize=True)


def dense_angular_reference(medium: Medium, settings: SolverSettings, omega_per_ns: float,
                            source_moments: ArrayLike, displacement_m: ArrayLike,
                            look_direction: ArrayLike, alpha: ArrayLike, *,
                            acceptance_degree: int | None = None, polar_order: int = 24,
                            quadrature_order: int = 64) -> np.ndarray:
    r"""Full lab-frame dense solve from quadrature of the streaming operator.

    Only for small degrees: the cost is one dense solve per (k, k_hat) node
    of size (N+1)**2. The basis keeps the degrees up to
    \(N=\max(L, J)\), the scattering degree and the source degree, so
    that every scattered degree and the receiver expansion fit in it; the
    acceptance degree must not exceed \(L\), as in
    :func:`~lighthit.angular.resolvent_rows`. Streaming above \(N\) is
    truncated here, while the blocks carry it exactly by their free tail
    ratios; to raise \(N\), pad ``source_moments`` with zeros. For a source
    of degree 1 with \(L=4\), \(L_A=3\) (``test_directional.py``), the two
    scattered orders differ from the blocks by 4 % and 20 % at \(N=1\)
    (\(L_A=1\)), by \(1.4\cdot10^{-4}\) at \(N=4\),
    \(2.5\cdot10^{-6}\) at 6, \(4.9\cdot10^{-8}\) at 8 and
    \(1.0\cdot10^{-9}\) at 10 (largest difference over the largest value).

    With \(D_0=(\mu_t-i\omega/v)I+ik\,\hat k\cdot S\) and diagonal
    scattering matrix \(\Gamma\), solve \(G_0=D_0^{-1}M\),
    \(G_1=D_0^{-1}\Gamma G_0\) and \(G=(D_0-\Gamma)^{-1}M\).
    The two integrated contributions use \(G_1\) and \(G-G_0-G_1\).

    The two scattered orders vanish in a purely absorbing medium.

    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> kwargs = dict(medium=Medium(1., 0., g=0., group_index=1.), settings=settings, omega_per_ns=0.,
    ...               source_moments=[1.], displacement_m=[0., 0., 1.],
    ...               look_direction=[0., 0., 1.], alpha=[1.], polar_order=2)
    >>> np.allclose(dense_angular_reference(quadrature_order=2, **kwargs), [0., 0.])
    True
    """
    # 1. Prepare the lab moments and radial rule.
    inputs = _prepare_angular(settings=settings, source_moments=source_moments,
                              displacement_m=displacement_m, look_direction=look_direction,
                              alpha=alpha, acceptance_degree=acceptance_degree)
    L = settings.scattering_degree
    if inputs.acceptance_degree > L:
        raise ValueError("acceptance_degree must not exceed scattering_degree")
    basis_degree = max(L, inputs.source_degree)
    # 2. Integrate each Cartesian streaming matrix element in the basis N = max(L, J).
    operator = _direction_operator(basis_degree, quadrature_order)
    nodes, node_weights = spherical_quadrature(polar_order)
    # 3. Solve and contract in the lab frame for each node.
    return _integrate_dense(inputs=inputs, medium=medium, settings=settings,
                            omega_per_ns=omega_per_ns, operator=operator,
                            nodes=nodes, node_weights=node_weights,
                            basis_degree=basis_degree)


def _integrate_dense(inputs, medium, settings, omega_per_ns, operator, nodes, node_weights,
                     basis_degree):
    k = inputs.k_per_m
    degree, L_A = basis_degree, inputs.acceptance_degree
    # The source has no moments above its own degree J.
    moments = np.zeros((degree + 1) ** 2)
    moments[:len(inputs.moments)] = inputs.moments
    d0 = medium.extinction_per_m - 1j * omega_per_ns / medium.speed_m_per_ns
    ell = np.concatenate([np.full(2 * l + 1, l) for l in range(degree + 1)])
    gamma = np.where(ell <= settings.scattering_degree,
                     medium.scattering_per_m * medium.g ** ell, 0.0)
    look_harmonics = real_spherical_harmonics(L_A, inputs.look[None, :])[0]
    detector = np.zeros(len(moments))
    for lam in range(L_A + 1):
        for mu in range(-lam, lam + 1):
            detector[lam * lam + lam + mu] = inputs.alpha[lam] * look_harmonics[
                lam * lam + lam + mu]
    weight = inputs.radial_weights
    total = np.zeros(len(MOMENT_ORDERS), complex)
    free_diag = np.diag(d0 * np.ones(len(moments))).astype(complex)
    full_diag = np.diag(d0 - gamma).astype(complex)
    for index, node in enumerate(nodes):
        streaming = np.einsum("a,aij->ij", node, operator)
        phase = np.exp(1j * k * float(node @ inputs.displacement_m))
        stack = 1j * k[:, None, None] * streaming[None, :, :]
        free = free_diag[None, :, :] + stack
        full = full_diag[None, :, :] + stack
        g0 = _batched_solve(free, moments)
        first = _batched_solve(free, gamma[None, :] * g0)
        g = _batched_solve(full, moments)
        rest = g - g0 - first
        scale = weight * node_weights[index] * phase
        total[0] += np.sum(scale * (first @ detector))
        total[1] += np.sum(scale * (rest @ detector))
    return total


def axisymmetric_reference(medium: Medium, settings: SolverSettings, omega_per_ns: float,
                           moments_m0: ArrayLike, radius_m: float, alpha: ArrayLike, *,
                           acceptance_degree: int | None = None, polar_order: int = 400,
                           backend: str = "numpy") -> np.ndarray:
    r"""Source axis, module axis and displacement all along one line.

    ``moments_m0[l]`` is the real ``m = 0`` moment of the emission distribution
    about that common axis, and the module looks along the same axis. Every
    node frame then differs from the lab frame by a single polar angle, the
    azimuthal integral over ``k_hat`` is exactly ``2 pi``, and the response
    becomes a product of two one-dimensional quadratures.

    Note what does *not* simplify: the azimuthal blocks ``nu != 0`` still
    contribute, because the polar axis of each node frame is ``k_hat`` and not
    the symmetry axis. A reference that dropped them would be wrong, and the
    test that uses this function checks this contribution. The rotated source
    moment at node \(x=\hat{k}\cdot\hat{z}\) is
    \(M_{\ell 0}\sqrt{4\pi/(2\ell+1)}Y_{\ell
u}(-\sqrt{1-x^2},0,x)\).

    >>> settings = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
    ...                           k_panel_per_m=0.5, k_order=2)
    >>> orders = axisymmetric_reference(medium=Medium(1., 0., g=0., group_index=1.), settings=settings,
    ...                                  omega_per_ns=0., moments_m0=[1.], radius_m=1.,
    ...                                  alpha=[1.], polar_order=2)
    >>> np.allclose(orders, [0., 0.])
    True
    """
    moments = np.asarray(moments_m0, float)
    degree = len(moments) - 1
    L_A = degree if acceptance_degree is None else check_degree(acceptance_degree,
                                                           "acceptance_degree")
    alpha = np.asarray(alpha, float)
    k, kw = settings.quadrature()
    first, multiple = resolvent_rows(k_per_m=k, omega_per_ns=omega_per_ns,
                                     medium=medium, scattering_degree=settings.scattering_degree,
                                     output_degree=degree, acceptance_degree=L_A,
                                     backend=backend)
    x, w = roots_legendre(int(polar_order))
    sine = np.sqrt(np.clip(1 - x * x, 0.0, None))
    # z of the lab frame, as seen in the node frame: (-sin theta, 0, cos theta)
    seen = np.stack((-sine, np.zeros_like(x), x), axis=1)
    harmonics = real_spherical_harmonics(max(degree, L_A), seen)
    ell = np.arange(degree + 1)
    scale = np.sqrt(4 * np.pi / (2 * ell + 1))
    total = np.zeros(len(MOMENT_ORDERS), complex)
    weight = (kw * k * k) / (2 * np.pi) ** 3
    phase = np.exp(1j * k[:, None] * radius_m * x[None, :])
    for axis, rows in enumerate((first, multiple)):
        value = np.zeros((len(k), len(x)), complex)
        for (m, lam), block in rows.items():
            for sign in ((0,) if m == 0 else (+1, -1)):
                nu = sign * m
                if abs(nu) > lam:
                    continue
                source_nodes = (harmonics[:, ell * ell + ell + nu]
                                * (moments * scale)[None, :])
                source_nodes[:, ell < abs(nu)] = 0.0
                value += (alpha[lam] * harmonics[:, lam * lam + lam + nu][None, :]
                          * (block[:, :degree + 1] @ source_nodes.T))
        total[axis] = 2 * np.pi * np.sum(
            weight[:, None] * w[None, :] * phase * value)
    return total
