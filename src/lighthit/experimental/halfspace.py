r"""Discrete-ordinate half-space reference with analytic collimated sources.

Why
---
Surface sources and receivers need the reflected and scattered flux from a
homogeneous half-space with a dielectric interface.

At fixed transverse wavevector and temporal frequency, the radiance obeys

.. math::

   \mu\,\partial_z I +
   (\mu_t-i\omega/v+i\Omega_\perp\cdot q)I
   = \mu_s\int p(\Omega\cdot\Omega')I(z,\Omega')\,d\Omega'.

Spatial transform: integral exp(-i q.rho) I d rho. Temporal inverse:
exp(-i omega t). No depth truncation or depth mesh is used. Only decaying
homogeneous modes are retained; the driven solution is integrated exactly
in depth. The scattering phase is the explicitly configured finite HG
Legendre expansion. The angular error is set by ``polar_nodes``,
``azimuth_nodes`` and ``phase_degree``; the inversion error is set by
``q_max_per_m`` and ``q_nodes``. Each is checked independently, see the
convergence section of ``docs/halfspace.md``.

Notation
--------
=====================  ==========================  ==========================================
Symbol                 Code                        Meaning
=====================  ==========================  ==========================================
:math:`q`              ``q_per_m``                 transverse wavevector, rad/m
:math:`\omega`         ``omega_per_ns``            temporal angular frequency, rad/ns
:math:`v`              ``medium.speed_m_per_ns``   group speed, m/ns
:math:`\mu_t`          ``extinction_per_m``        extinction coefficient, 1/m
:math:`\mu`            ``mu``                      signed inward cosine of each direction
:math:`z`              ``depths_m``                depth, m
:math:`W`              ``weight``                  angular quadrature weight
:math:`S`              ``scatter``                 weighted scattering matrix, 1/m
:math:`R`              ``reflection``              Fresnel reflectance of each downward cosine
:math:`U`              ``sqrt_weight * radiance``  scattered radiance times :math:`\sqrt W`
:math:`U_+, U_-`       ``U[:half], U[half:]``      inward (:math:`\mu>0`) and outward halves
:math:`V`              ``stable, unstable``        eigenvectors, decaying modes first
:math:`\lambda`        ``lam``                     modal inverse depth, 1/m
:math:`r`              ``rate``                    beam inverse depth, 1/m
:math:`F`              ``forcing``                 collision source of the beam
:math:`f`              ``forcing_stable/_unstable``  modal coordinates of :math:`F/\mu`
:math:`c`              ``stable_amplitudes``       homogeneous amplitudes of the decaying modes
=====================  ==========================  ==========================================

Method
------
1. Refract the exterior flux rays with Snell's law. A transmitted ray of
   weight :math:`wT` drives a beam of amplitude :math:`wT/\mu` and rate
   :math:`r=(\mu_t-i\omega/v+i\Omega_\perp\cdot q)/\mu`.
2. Solve the angular pencil :math:`A V = \operatorname{diag}(\mu) V\lambda`,
   with :math:`A=\operatorname{diag}(\mu_t-i\omega/v+i\Omega_\perp\cdot q)-S`
   and :math:`S` the weighted scattering matrix. Sort decaying modes first.
3. Project the exponential forcing :math:`F` onto the modal coordinates
   :math:`f=V^{-1}(F/\mu)`. A stable mode uses the difference of exponentials,
   :math:`f\,(e^{-rz}-e^{-\lambda z})/(\lambda-r)`. An unstable mode keeps
   just the driven coefficient :math:`f/(\lambda-r)`.
4. At the surface, impose :math:`U_+=R U_-` on the scattered field to find
   the stable homogeneous amplitudes :math:`c`. Reconstruct the field, or
   integrate along an upward ray and collect its transmitted flux.

The quadrature and Fourier inversions, including both angular representations,
are described in ``docs/halfspace.md``.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eig, lapack, lu_factor, lu_solve
from scipy.special import eval_legendre, j0, jv, roots_legendre

from ..medium import Medium
from ..readout import inverse_bins
from .halfspace_boundary import HalfSpaceBoundary

#: Largest accepted eigenpair residual
#: ``|A V - diag(mu) V lambda| / max(1, |A|)`` of the angular pencil.
#: Measured on the test grids of ``tests/test_halfspace.py``: roundoff,
#: about 1e-13; the bound leaves three orders of margin for large pencils.
EIGEN_RESIDUAL_TOLERANCE = 1e-10
#: Largest accepted ``|sum_k p(Omega . Omega_k) W_k - 1|``: the quadrature
#: must integrate the finite HG phase to unity. Measured roundoff is below 1e-14.
PHASE_NORMALIZATION_TOLERANCE = 2e-12
#: Most negative accepted value of the finite HG series; truncation of a
#: forward-peaked phase can dip below zero by more than roundoff.
PHASE_MINIMUM_TOLERANCE = -1e-13
#: A root of dp/dx counts as real if its imaginary part is below this.
PHASE_ROOT_IMAGINARY_TOLERANCE = 1e-10
#: Unit-norm and direction-match tolerance of ports and rays, set by roundoff
#: of a sum of a few thousand ``float64`` terms.
DIRECTION_TOLERANCE = 1e-12
#: Equality tolerance of the flux weights of mirror ray pairs.
MIRROR_WEIGHT_TOLERANCE = 1e-14


def _integer(value, name, minimum):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _depths(value):
    z = np.atleast_1d(np.asarray(value, float))
    if z.ndim != 1 or not np.isfinite(z).all() or np.any(z < 0):
        raise ValueError("depths must be a finite nonnegative vector in metres")
    return z


def _phase(cosine, g, degree):
    r"""Finite HG series :math:`p(x)=\sum_{\ell=0}^L(2\ell+1)g^\ell P_\ell(x)/(4\pi)`."""
    x = np.clip(cosine, -1., 1.)
    result = np.zeros_like(x, dtype=float)
    for ell in range(degree + 1):
        result += (2 * ell + 1) * g**ell * eval_legendre(ell, x)
    return result / (4 * np.pi)


def _hg_legendre_coefficients(g, degree):
    r"""Coefficients :math:`(2\ell+1)g^\ell/(4\pi)` of the finite HG series, :math:`\ell=0..L`."""
    ell = np.arange(degree + 1)
    return (2 * ell + 1) * g**ell / (4 * np.pi)


def _hankel_footprint_weight(q, quadrature_weight, variance_m2):
    r"""Hankel inversion weight :math:`w\,q/(2\pi)\,e^{-\sigma^2q^2/2}` of one transverse node, with :math:`\sigma^2` = ``variance_m2``.

    :math:`q\,dq/(2\pi)` comes from the azimuth integral
    :math:`\int e^{iqr\cos\phi}d\phi=2\pi J_0(qr)`; the exponential is the
    Fourier transform of a normalized Gaussian footprint of width
    :math:`\sigma`, m. Footprints multiply, so variances add.

    Example
    -------
    >>> round(float(_hankel_footprint_weight(2., 0.5, 0.)), 12)
    0.159154943092
    """
    return quadrature_weight * q / (2 * np.pi) * np.exp(-q*q * variance_m2 / 2)


def _complex_eig(matrix):
    """Right eigenpairs of a complex matrix by LAPACK zgeev, minimal workspace.

    The minimal workspace keeps the unblocked Hessenberg reduction. With the
    optimal (blocked) workspace some platform LAPACK builds return wrong
    eigenvectors above about 128 unknowns. See the LAPACK comparison in
    ``docs/halfspace.md`` and ``test_complex_eigensolver_is_accurate_above_128_unknowns``
    in ``tests/test_halfspace.py``. Callers check the eigenpair residual.
    """
    n = len(matrix)
    lam, _, vectors, info = lapack.zgeev(matrix, compute_vl=0, lwork=max(1, 2*n))
    if info != 0:
        raise ArithmeticError(f"complex eigensolver failed (info={info})")
    return lam, vectors


def _normalized_legendre(x, degree, order):
    """Spherical-harmonic normalized associated Legendre functions.

    Returns P[m, l, i] = sqrt((2l+1)/(4 pi) (l-m)!/(l+m)!) P_l^m(x_i) for
    0 <= m <= order and m <= l <= degree (zero for l < m), without the
    Condon-Shortley sign; only products of equal order m are used.

    Starting at 1/sqrt(4 pi), the diagonal at m is the previous diagonal
    times sqrt((2m+1)/(2m)) sqrt(1-x^2). For l=m+1, multiply by x sqrt(2m+3).
    Higher terms are a (x P[l-1] - P[l-2]/b), where
    a = sqrt((4l^2-1)/(l^2-m^2)) and b is the same factor at l-1.
    """
    x = np.asarray(x, float)
    sine = np.sqrt(np.maximum(0., (1 - x) * (1 + x)))
    result = np.zeros((order + 1, degree + 1, len(x)))
    diagonal = np.full(len(x), 1 / math.sqrt(4 * np.pi))
    for m in range(order + 1):
        if m:
            diagonal = math.sqrt((2 * m + 1) / (2 * m)) * sine * diagonal
        if m > degree:
            break
        result[m, m] = diagonal
        if m + 1 <= degree:
            result[m, m + 1] = math.sqrt(2 * m + 3) * x * diagonal
        for ell in range(m + 2, degree + 1):
            a = math.sqrt((4 * ell * ell - 1) / (ell * ell - m * m))
            b = math.sqrt((4 * (ell - 1)**2 - 1) / ((ell - 1)**2 - m * m))
            result[m, ell] = a * (x * result[m, ell - 1] - result[m, ell - 2] / b)
    return result


def _driven_exponential(lam, rate, z):
    r"""Driven depth profile :math:`(e^{-rz}-e^{-\lambda z})/(\lambda-r)`, including equal rates.

    Axes of the result: mode, beam ray, depth. At :math:`\lambda=r` the limit
    is :math:`z\,e^{-rz}`.

    Example
    -------
    >>> value = _driven_exponential(np.array([2. + 0j]), np.array([1. + 0j]), np.array([1.]))
    >>> bool(np.isclose(value[0, 0, 0], np.exp(-1.) - np.exp(-2.)))
    True
    >>> bool(np.isclose(_driven_exponential(np.array([1. + 0j]), np.array([1. + 0j]),
    ...                                     np.array([2.]))[0, 0, 0], 2 * np.exp(-2.)))
    True
    """
    # Factor out the more slowly decaying exponential. This leaves
    # expm1 with a nonpositive real argument, including at large depth.
    lam_mode, rate_beam = lam[:, None, None], rate[None, :, None]
    difference = lam_mode - rate_beam
    positive = difference.real >= 0
    base = np.where(positive, rate_beam, lam_mode)
    argument = np.where(positive, -difference, difference) * z
    numerator = np.where(positive, -1., 1.) * np.exp(-base * z) * np.expm1(argument)
    limit = np.array(z * np.exp(-base * z), dtype=complex, copy=True)
    return np.divide(numerator, difference, out=limit, where=difference != 0)


class InternalRays(NamedTuple):
    """Refracted unit directions, exterior flux weights and entry transmission."""
    directions: np.ndarray
    flux_weights: np.ndarray
    transmission: np.ndarray


@dataclass(frozen=True)
class _AngularPencil:
    """Eigenpairs of the angular pencil A V = diag(mu) V lambda, decaying modes first.

    ``diagonal`` is mu_t - i omega/v + i Omega_perp.q per ordinate, ``lam`` the
    modal inverse depths, ``vectors`` the eigenvectors V and ``residual`` the
    relative eigenpair residual.
    """
    diagonal: np.ndarray
    lam: np.ndarray
    vectors: np.ndarray
    residual: float


@dataclass(frozen=True)
class _Modes:
    """Cached modal solution at one (q, omega): V split into stable and unstable
    halves, LU factors of V and of the surface matrix V_stable,+ - R V_stable,-."""
    diagonal: np.ndarray
    lam: np.ndarray
    stable: np.ndarray
    unstable: np.ndarray
    vector_lu: tuple[np.ndarray, np.ndarray]
    boundary_lu: tuple[np.ndarray, np.ndarray]
    residual: float


@dataclass(frozen=True)
class SurfacePort:
    """An exterior angular port, represented by normalized incident-flux rays.

    Directions point into z>0 in the exterior medium. A receiver observes
    their exact reversed directions. ``collection_factor`` converts its
    weighted mean radiance to collected flux per surface area. For a pencil
    port this factor is one by convention: the receiver is differential in
    direction. Spatial footprints and source-detector offsets are separate.
    """
    directions_external: np.ndarray
    flux_weights: np.ndarray
    collection_factor: float = 1.
    axisymmetric: bool = False

    def __post_init__(self) -> None:
        direction = np.array(self.directions_external, dtype=float, copy=True)
        weight = np.array(self.flux_weights, dtype=float, copy=True)
        factor = float(self.collection_factor)
        if (direction.ndim != 2 or direction.shape[1] != 3 or not len(direction)
                or weight.shape != (len(direction),) or not np.isfinite(direction).all()
                or not np.isfinite(weight).all() or np.any(weight < 0)
                or not np.isclose(weight.sum(), 1., rtol=0, atol=DIRECTION_TOLERANCE)
                or not np.allclose(np.linalg.norm(direction, axis=1), 1., rtol=0, atol=DIRECTION_TOLERANCE)
                or np.any(direction[:, 2] <= 0) or not math.isfinite(factor) or factor <= 0):
            raise ValueError("a port needs unit inward directions, nonnegative unit-sum flux weights and positive collection_factor")
        direction.setflags(write=False)
        weight.setflags(write=False)
        object.__setattr__(self, "directions_external", direction)
        object.__setattr__(self, "flux_weights", weight)
        object.__setattr__(self, "collection_factor", factor)

    @classmethod
    def pencil(cls, direction: ArrayLike = (0., 0., 1.)) -> SurfacePort:
        """One inward exterior unit ray with unit flux.

        Example
        -------
        >>> SurfacePort.pencil().directions_external.tolist()
        [[0.0, 0.0, 1.0]]
        """
        direction = np.asarray(direction, float)
        return cls(direction[None, :], np.ones(1), axisymmetric=bool(np.all(direction[:2] == 0)))

    @classmethod
    def aperture(cls, half_angle_rad: float = np.pi / 2, *,
                 polar_nodes: int = 6, azimuth_nodes: int = 12) -> SurfacePort:
        r"""Exterior cone of half-angle :math:`\alpha` with projected-solid-angle quadrature.

        The quadrature weights for :math:`\mu\,d\mu\,d\phi` are normalized by
        their sum. Their continuum integral is
        :math:`2\pi\int_{\cos\alpha}^1\mu\,d\mu=\pi\sin^2\alpha`; this value
        is the ``collection_factor``. Here :math:`\alpha` is ``half_angle_rad``.

        Parameters
        ----------
        half_angle_rad
            Cone half-angle :math:`\alpha` in rad, in :math:`(0, \pi/2]`.
        polar_nodes
            Gauss-Legendre nodes in :math:`\mu\in[\cos\alpha, 1]`, at least 1.
        azimuth_nodes
            Uniform azimuth nodes on :math:`[0, 2\pi)`, at least 2.

        Example
        -------
        The full hemisphere has :math:`\pi\sin^2(\pi/2)=\pi`:

        >>> SurfacePort.aperture().collection_factor == np.pi
        True
        >>> round(SurfacePort.aperture(np.pi / 6).collection_factor, 12)
        0.785398163397
        """
        angle = float(half_angle_rad)
        if not math.isfinite(angle) or not 0 < angle <= np.pi / 2:
            raise ValueError("aperture half-angle must lie in (0, pi/2]")
        polar_nodes = _integer(polar_nodes, "polar_nodes", 1)
        azimuth_nodes = _integer(azimuth_nodes, "azimuth_nodes", 2)
        x, w = roots_legendre(polar_nodes)
        low = max(0., math.cos(angle))
        mu = low + (x + 1) * (1 - low) / 2
        phi = 2 * np.pi * (np.arange(azimuth_nodes) + .5) / azimuth_nodes
        sine = np.sqrt((1 - mu) * (1 + mu))[:, None]
        direction = np.stack(np.broadcast_arrays(sine * np.cos(phi), sine * np.sin(phi),
                                                 mu[:, None]), axis=-1).reshape(-1, 3)
        weight = np.repeat(w * (1 - low) / 2 * mu * (2 * np.pi / azimuth_nodes), azimuth_nodes)
        factor = np.pi * math.sin(angle)**2
        return cls(directions_external=direction, flux_weights=weight / weight.sum(),
                   collection_factor=factor, axisymmetric=True)

    def internal_rays(self, boundary: HalfSpaceBoundary) -> InternalRays:
        """Refract through the interface and retain rays with positive inward flux.

        Tangential optical momentum is continuous, so the two tangential
        direction components divide by the inside to outside phase-index ratio.

        Example
        -------
        >>> SurfacePort.pencil().internal_rays(HalfSpaceBoundary()).transmission.tolist()
        [1.0]
        """
        c = boundary.coefficients(self.directions_external[:, 2], incidence="outside")
        direction = self.directions_external.copy()
        direction[:, :2] /= boundary.n
        direction[:, 2] = c.transmitted_cosine
        keep = (c.transmission > 0) & (direction[:, 2] > 0)
        return InternalRays(directions=direction[keep], flux_weights=self.flux_weights[keep],
                            transmission=c.transmission[keep])


@dataclass(frozen=True)
class HalfSpaceSettings:
    """Angular discretization.

    By default the volume field uses discrete ordinates on a uniform azimuth
    grid. ``azimuth_harmonics=M`` instead expands the volume field in the
    azimuthal cosine moments m=0..M about the transverse wavevector. Then
    ``azimuth_nodes`` is only the uniform readout grid used to interpolate
    the beam/diffuse cross terms of ``banana()``.
    """
    #: Positive-cosine Gauss nodes per interval (two intervals when the
    #: interface has n > 1). The defaults 6, 12 and 8 are the working point
    #: of the convergence study in ``docs/halfspace.md``; the phase must
    #: normalize to 1e-12 (``PHASE_NORMALIZATION_TOLERANCE``) on this grid.
    polar_nodes: int = 6
    #: Uniform azimuth count, including reversed directions.
    azimuth_nodes: int = 12
    #: Highest retained Legendre degree of the phase function.
    phase_degree: int = 8
    #: Maximum number of recent Fourier mode systems to retain.
    mode_cache_size: int = 8
    #: Keep only the azimuthal mean (q = 0, axisymmetric ports); one azimuth node.
    plane_parallel: bool = False
    #: Highest cosine moment M of the volume field; ``None`` selects discrete ordinates.
    azimuth_harmonics: int | None = None

    def __post_init__(self) -> None:
        _integer(self.polar_nodes, "polar_nodes", 2)
        _integer(self.azimuth_nodes, "azimuth_nodes", 1 if self.plane_parallel else 4)
        _integer(self.phase_degree, "phase_degree", 0)
        _integer(self.mode_cache_size, "mode_cache_size", 0)
        if self.azimuth_harmonics is not None:
            harmonics = _integer(self.azimuth_harmonics, "azimuth_harmonics", 0)
            if self.plane_parallel:
                raise ValueError("plane_parallel and azimuth_harmonics are exclusive")
            if self.azimuth_nodes % 2 or self.azimuth_nodes < 2 * (harmonics + 1):
                raise ValueError("azimuth_nodes must be even and at least 2*(azimuth_harmonics+1)")
            if self.phase_degree >= 2 * self.polar_nodes:
                raise ValueError("phase_degree must be below 2*polar_nodes")
            return
        if self.plane_parallel and self.azimuth_nodes != 1:
            raise ValueError("plane_parallel requires azimuth_nodes=1")
        if not self.plane_parallel and self.azimuth_nodes % 2:
            raise ValueError("azimuth_nodes must be even for exact direction reversal")
        limit = 2*self.polar_nodes if self.plane_parallel else min(2*self.polar_nodes, self.azimuth_nodes)
        if self.phase_degree >= limit:
            condition = "2*polar_nodes" if self.plane_parallel else "both 2*polar_nodes and azimuth_nodes"
            raise ValueError(f"phase_degree must be below {condition}")


@dataclass(frozen=True)
class _UpwardReadout:
    """Directions of the readout azimuth grid at each exit cosine, with the
    row of the grid and the azimuth (rad) of every requested ray."""
    grid: np.ndarray
    polar_index: np.ndarray
    azimuth_rad: np.ndarray


@dataclass(frozen=True)
class _SensitivityGeometry:
    """Validated map points (N, 3) m, port centers (2,) m, footprint widths
    (source, detector) m and the transverse cutoff, rad/m."""
    points_m: np.ndarray
    source_xy_m: np.ndarray
    detector_xy_m: np.ndarray
    sigma_m: np.ndarray
    q_max_per_m: float


@dataclass(frozen=True)
class _SensitivityReadout:
    """Azimuth grid ``phi``, cosine orders ``degree``, projection ``basis``
    (degree, phi) onto cosine moments, unique depths and each point's depth row."""
    phi: np.ndarray
    degree: np.ndarray
    basis: np.ndarray
    depths_m: np.ndarray
    depth_index: np.ndarray


@dataclass(frozen=True)
class _SensitivityBuffers:
    """Accumulators of the transverse sum in ``banana`` and the upward grids of both ports.

    ``forward``/``adjoint`` hold the diffuse fields of the source and detector
    ports; ``forward_up``/``adjoint_up`` hold their radiance along the reversed
    rays of the other port, with a leading axis for (once-scattered, all) orders.
    """
    forward: np.ndarray
    adjoint: np.ndarray
    forward_up: np.ndarray
    adjoint_up: np.ndarray
    cross_s: _UpwardReadout
    cross_d: _UpwardReadout


@dataclass(frozen=True)
class _SensitivityLeg:
    """Inverted diffuse field and upward radiance of one port at one transverse node."""
    diffuse: np.ndarray
    upward: np.ndarray


@dataclass(frozen=True)
class _UpwardRadiance:
    """Upward radiance (depth, direction): once-scattered ``first`` and all-orders ``total``."""
    first: np.ndarray
    total: np.ndarray | None


class HalfSpaceSolver:
    """Monochromatic reciprocal RTE reference, independent of production routes."""
    def __init__(self, medium: Medium, boundary: HalfSpaceBoundary | None = None,
                 settings: HalfSpaceSettings | None = None) -> None:
        self.medium = medium
        self.boundary = HalfSpaceBoundary() if boundary is None else boundary
        self.settings = HalfSpaceSettings() if settings is None else settings
        mu, weight = self._polar_quadrature()
        self.harmonics = self.settings.azimuth_harmonics
        if self.harmonics is not None:
            self._init_harmonics(mu, np.asarray(weight))
            return
        self._init_ordinates(mu, weight)

    def _polar_quadrature(self) -> tuple[np.ndarray, np.ndarray]:
        """Gauss quadrature on each side of the total-reflection threshold."""
        x, w = roots_legendre(self.settings.polar_nodes)
        cuts = [0., 1.]
        # Snell critical cosine separates smooth Fresnel pieces.
        if self.boundary.n > 1:
            cuts.insert(1, math.sqrt(1 - 1 / self.boundary.n**2))
        positive, weight = [], []
        for low, high in zip(cuts[:-1], cuts[1:]):
            positive.extend(low + (x + 1) * (high - low) / 2)
            weight.extend(w * (high - low) / 2)
        return np.asarray(positive), np.asarray(weight)

    def _init_ordinates(self, mu: np.ndarray, weight: np.ndarray) -> None:
        """Build directions, Fresnel factors and the weighted scattering matrix."""
        nphi = self.settings.azimuth_nodes
        phi = 2 * np.pi * (np.arange(nphi) + .5) / nphi
        sine = np.sqrt((1 - mu) * (1 + mu))[:, None]
        down = np.stack(np.broadcast_arrays(sine * np.cos(phi), sine * np.sin(phi),
                                            mu[:, None]), axis=-1).reshape(-1, 3)
        up = down.copy()
        up[:, 2] *= -1
        self.direction = np.concatenate([down, up])
        self.half = len(down)
        self.weight = np.tile(np.repeat(np.asarray(weight) * (2 * np.pi / nphi), nphi), 2)
        self.sqrt_weight = np.sqrt(self.weight)
        self.mu = self.direction[:, 2]
        self.reflection = self.boundary.coefficients(down[:, 2]).reflection
        self.transmission = self.boundary.coefficients(down[:, 2]).transmission
        index = np.arange(self.half).reshape(len(mu), nphi)
        phi_reverse = np.roll(index, nphi // 2, axis=1).ravel()
        self.reverse = np.concatenate([phi_reverse + self.half, phi_reverse])
        phase = self.angular_phase(self.direction, self.direction)
        self.phase_normalization_error = float(np.max(np.abs(phase @ self.weight - 1)))
        if self.phase_normalization_error > PHASE_NORMALIZATION_TOLERANCE:
            raise ValueError("angular quadrature does not normalize the configured phase function")
        self._check_phase_minimum()
        self.scatter = self.medium.scattering_per_m * (self.sqrt_weight[:, None] * phase
                                                  * self.sqrt_weight[None, :])
        self.reverse_sign = np.ones(len(self.mu))
        self._cache = OrderedDict()

    def _check_phase_minimum(self):
        medium = self.medium
        coefficient = _hg_legendre_coefficients(medium.g, self.settings.phase_degree)
        polynomial = np.polynomial.legendre.Legendre(coefficient)
        roots = polynomial.deriv().roots()
        roots = roots.real[(np.abs(roots.imag) < PHASE_ROOT_IMAGINARY_TOLERANCE) & (roots.real >= -1) & (roots.real <= 1)]
        self.phase_minimum = float(np.min(polynomial(np.r_[-1., roots, 1.])))
        if medium.scattering_per_m > 0 and self.phase_minimum < PHASE_MINIMUM_TOLERANCE:
            raise ValueError("the finite HG phase is negative; increase phase_degree and angular quadrature")

    def _init_harmonics(self, mu, weight):
        """Azimuthal cosine-moment basis about the transverse wavevector.

        Unknown (u, m) is sqrt(w_u) times the coefficient of the orthonormal
        function c_m(phi) = cos(m phi)/sqrt(pi) (c_0 = 1/sqrt(2 pi)), with
        polar node u (downward nodes first). Scattering is diagonal in m and
        is given by the Legendre addition theorem; streaming i q.Omega
        couples m to m+-1. On a uniform grid of 2(M+1) or more azimuths, with
        phase_degree <= azimuth_nodes/2, the discrete-ordinate equations for
        a field even about the wavevector are the same equations.
        """
        medium, harmonics = self.medium, self.harmonics
        degree = self.settings.phase_degree
        polar = np.r_[mu, -mu]
        self.polar_cosine = polar
        self.polar_weight = np.r_[weight, weight]
        self.polar_half = len(mu)
        count = harmonics + 1
        self.harmonic = np.tile(np.arange(count), len(polar))
        self.mu = np.repeat(polar, count)
        self.half = len(mu) * count
        self.weight = np.repeat(self.polar_weight, count)
        self.sqrt_weight = np.sqrt(self.weight)
        self.direction = None
        self.reflection = np.repeat(self.boundary.coefficients(mu).reflection, count)
        self.transmission = np.repeat(self.boundary.coefficients(mu).transmission, count)
        index = np.arange(self.half)
        self.reverse = np.concatenate([index + self.half, index])
        self.reverse_sign = np.where(self.harmonic % 2, -1., 1.)
        self.integral_weight = np.where(self.harmonic == 0, np.sqrt(2*np.pi*self.weight), 0.)
        self._legendre_scale = medium.g**np.arange(degree+1)
        self._node_legendre = _normalized_legendre(polar, degree, harmonics)
        # Kernel K[m, u, v] = 2 pi sum_l g^l P_l^m(mu_u) P_l^m(mu_v).
        kernel = 2*np.pi*np.einsum('mlu,l,mlv->muv', self._node_legendre,
                                   self._legendre_scale, self._node_legendre)
        self.phase_normalization_error = float(np.max(np.abs(kernel[0] @ self.polar_weight - 1)))
        if self.phase_normalization_error > PHASE_NORMALIZATION_TOLERANCE:
            raise ValueError("angular quadrature does not normalize the configured phase function")
        self._check_phase_minimum()
        root = np.sqrt(self.polar_weight)
        blocks = medium.scattering_per_m * root[None, :, None] * kernel * root[None, None, :]
        size = len(self.mu)
        scatter = np.zeros((len(polar), count, len(polar), count))
        for m in range(count):
            scatter[:, m, :, m] = blocks[m]
        self.scatter = scatter.reshape(size, size)
        # <c_m|cos(phi)|c_m+1>: 1/sqrt(2) for m=0, 1/2 otherwise.
        coupling = np.where(np.arange(harmonics) == 0, 1/math.sqrt(2), .5)
        stream = np.zeros((len(polar), count, count))
        sine = np.sqrt((1 - polar) * (1 + polar))
        stream[:, np.arange(harmonics), np.arange(1, count)] = sine[:, None] * coupling
        stream[:, np.arange(1, count), np.arange(harmonics)] = sine[:, None] * coupling
        self._stream = np.zeros((size, size))
        for u in range(len(polar)):
            block = slice(u*count, (u+1)*count)
            self._stream[block, block] = stream[u]
        self._cache = OrderedDict()

    @staticmethod
    def _axis(q):
        """Canonical line through q: angle in (-pi/2, pi/2] and signed |q|."""
        if not np.any(q):
            return 0., 0.
        angle = math.atan2(q[1], q[0])
        if angle <= -np.pi/2:
            angle += np.pi
        elif angle > np.pi/2:
            angle -= np.pi
        return angle, float(q[0]*math.cos(angle) + q[1]*math.sin(angle))

    def _check_even(self, port, angle):
        """A cosine-moment field needs a port even about the wavevector line."""
        rays, weights = port.directions_external, port.flux_weights
        c, s = math.cos(2*angle), math.sin(2*angle)
        mirror = np.column_stack([c*rays[:, 0] + s*rays[:, 1], s*rays[:, 0] - c*rays[:, 1], rays[:, 2]])
        distance = np.linalg.norm(mirror[:, None, :] - rays[None, :, :], axis=2)
        partner = np.argmin(distance, axis=1)
        if (np.max(distance[np.arange(len(rays)), partner]) > DIRECTION_TOLERANCE
                or np.max(np.abs(weights[partner] - weights)) > MIRROR_WEIGHT_TOLERANCE):
            raise ValueError("azimuth_harmonics requires a port mirror-symmetric about the wavevector")

    def basis_phase(self, directions: ArrayLike, axis: float = 0.) -> np.ndarray:
        """Matrix whose product with U is the collision integral in directions.

        Row d is p(Omega_d . Omega_k) sqrt(W_k) for discrete ordinates and
        K_m(mu_d, mu_u) c_m(phi_d - axis) sqrt(w_u) for cosine moments.
        Directions are rows of unit vectors and axis is an azimuth in radians.

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
        >>> np.allclose(solver.basis_phase([[0., 0., 1.]]) * (4 * np.pi), solver.sqrt_weight)
        True
        """
        direction = np.asarray(directions, float)
        if self.harmonics is None:
            return self.angular_phase(direction, self.direction) * self.sqrt_weight
        legendre = _normalized_legendre(direction[:, 2], self.settings.phase_degree, self.harmonics)
        kernel = 2*np.pi*np.einsum('mld,l,mlu->dum', legendre, self._legendre_scale, self._node_legendre)
        order = np.arange(self.harmonics + 1)
        azimuth = np.arctan2(direction[:, 1], direction[:, 0]) - axis
        moment = np.cos(order * azimuth[:, None]) / math.sqrt(np.pi)
        moment[:, 0] = 1 / math.sqrt(2*np.pi)
        result = kernel * moment[:, None, :] * np.sqrt(self.polar_weight)[None, :, None]
        return result.reshape(len(direction), -1)

    def phase(self, cosine: ArrayLike) -> np.ndarray:
        """Finite Legendre phase density at the scattering cosine, per steradian.

        Example
        -------
        >>> float(HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).phase(1.) * (4 * np.pi))
        1.0
        """
        return _phase(cosine, self.medium.g, self.settings.phase_degree)

    def angular_phase(self, outgoing: np.ndarray, incoming: np.ndarray) -> np.ndarray:
        """Angular scattering matrix, with analytic m=0 averaging when requested.

        At q=0, axial sources and receivers see only the azimuthal mean.
        The addition theorem gives its exact finite-HG kernel as the product
        of Legendre polynomials of the two normal cosines. No isotropic
        source replacement or reduced-scattering substitution is involved.

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
        >>> normal = np.array([[0., 0., 1.]])
        >>> np.allclose(solver.angular_phase(normal, -normal), 1 / (4 * np.pi))
        True
        """
        if not self.settings.plane_parallel:
            return self.phase(outgoing @ incoming.T)
        degree = self.settings.phase_degree
        left = np.polynomial.legendre.legvander(outgoing[:, 2], degree)
        right = np.polynomial.legendre.legvander(incoming[:, 2], degree)
        return (left * _hg_legendre_coefficients(self.medium.g, degree)) @ right.T

    def _order_modes(self, lam, vectors):
        if not np.isfinite(lam).all() or not np.isfinite(vectors).all():
            raise ArithmeticError("half-space eigenmodes are not finite")
        positive = lam.real > 0
        if np.count_nonzero(positive) != self.half:
            raise ArithmeticError("the half-space stable subspace has the wrong dimension")
        order = np.r_[np.flatnonzero(positive), np.flatnonzero(~positive)]
        return lam[order], vectors[:, order]

    def _modes(self, q, omega):
        """Build decaying modes and factor the surface matrix V_down - R V_up."""
        key = (*q, omega)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        base = self.medium.extinction_per_m - 1j * omega / self.medium.speed_m_per_ns
        if self.harmonics is None:
            pencil = self._ordinate_pencil(base, q)
        else:
            pencil = self._harmonic_pencil(base=base, q=q, omega=omega)
        diagonal, lam, vectors, residual = pencil.diagonal, pencil.lam, pencil.vectors, pencil.residual
        if not np.isfinite(residual) or residual > EIGEN_RESIDUAL_TOLERANCE:
            raise ArithmeticError("half-space eigenmode residual exceeds tolerance")
        stable, unstable = vectors[:, :self.half], vectors[:, self.half:]
        match = stable[:self.half] - self.reflection[:, None] * stable[self.half:]
        data = _Modes(diagonal=diagonal, lam=lam, stable=stable, unstable=unstable,
                      vector_lu=lu_factor(vectors), boundary_lu=lu_factor(match), residual=residual)
        if self.settings.mode_cache_size:
            self._cache[key] = data
            while len(self._cache) > self.settings.mode_cache_size:
                self._cache.popitem(last=False)
        return data

    def _ordinate_pencil(self, base, q):
        """Solve A V = diag(mu) V Lambda on the discrete directions."""
        diagonal = base + 1j * self.direction[:, :2] @ q
        operator = np.diag(diagonal) - self.scatter
        lam, vectors = eig(operator, np.diag(self.mu), check_finite=False)
        lam, vectors = self._order_modes(lam, vectors)
        residual = np.linalg.norm(operator @ vectors - self.mu[:, None] * vectors * lam) / max(1., np.linalg.norm(operator))
        return _AngularPencil(diagonal=diagonal, lam=lam, vectors=vectors, residual=residual)

    def _harmonic_pencil(self, *, base, q, omega):
        r"""Solve the same pencil in the rotated cosine-moment basis.

        With :math:`D=\operatorname{diag}(i^m)`, :math:`A'=D^{-1}AD` is real
        up to the scalar :math:`-i\omega/v`: the streaming term
        :math:`i q\sin\theta\,\langle c_m|\cos\phi|c_{m\pm1}\rangle`
        becomes :math:`+q\sin\theta\langle\cdot\rangle` below the diagonal
        and :math:`-q\sin\theta\langle\cdot\rangle` above it, because
        :math:`i^{-(m+1)}\,i\,i^{m}=1` and :math:`i^{-m}\,i\,i^{m+1}=-1`.
        The pencil :math:`(A', M)` has the eigenvalues of :math:`(A, M)`;
        eigenvectors map back by :math:`D`. :math:`M^{-1}A'` is solved as a
        standard problem: real at :math:`\omega=0`, complex otherwise.
        """
        _, along = self._axis(q)
        diagonal = np.full(len(self.mu), base)
        stream = along*(np.tril(self._stream) - np.triu(self._stream))
        if omega == 0:
            operator = self.medium.extinction_per_m*np.eye(len(self.mu)) - self.scatter + stream
            lam, vectors = eig(operator / self.mu[:, None], check_finite=False)
            lam, vectors = self._order_modes(lam, vectors)
            # The operator is real: apply it to the parts separately, in real arithmetic.
            image = operator @ vectors.real + 1j*(operator @ vectors.imag)
        else:
            operator = base*np.eye(len(self.mu)) - self.scatter + stream
            lam, vectors = _complex_eig(operator / self.mu[:, None])
            lam, vectors = self._order_modes(lam, vectors)
            image = operator @ vectors
        residual = np.linalg.norm(image - self.mu[:, None] * vectors * lam) / max(1., np.linalg.norm(operator))
        i_power = np.array([1., 1j, -1., -1j])[self.harmonic % 4]  # D = i^m, exact
        vectors = i_power[:, None] * vectors
        return _AngularPencil(diagonal=diagonal, lam=lam, vectors=vectors, residual=residual)

    def solve(self, source: SurfacePort | None = None, *, q_per_m: ArrayLike = (0., 0.),
              omega_per_ns: float = 0.) -> HalfSpaceSolution:
        """Solve for an exterior source at one transverse and temporal frequency.

        Parameters
        ----------
        source
            Exterior port; ``None`` is a normal pencil.
        q_per_m
            Transverse wavevector (2,), rad/m.
        omega_per_ns
            Temporal angular frequency, rad/ns.

        Returns
        -------
        HalfSpaceSolution
            Beam, modes and surface amplitudes at this (q, omega).

        Example
        -------
        A normal pencil enters a matched interface with unit flux.
        >>> HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve().entered_fraction
        1.0

        A mismatched interface reflects :math:`((n-1)/(n+1))^2` at normal incidence:

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=.1, scattering_per_m=.9, g=.5, group_index=1.),
        ...                          boundary=HalfSpaceBoundary(n=1.33))
        >>> bool(np.isclose(solver.solve().entered_fraction, 1 - (.33 / 2.33)**2))
        True
        """
        q = np.asarray(q_per_m, float)
        omega = float(omega_per_ns)
        if q.shape != (2,) or not np.isfinite(q).all() or not math.isfinite(omega):
            raise ValueError("q_per_m must be a finite two-vector and omega_per_ns finite")
        source = SurfacePort.pencil() if source is None else source
        if self.settings.plane_parallel and (np.any(q != 0) or not source.axisymmetric):
            raise ValueError("plane_parallel supports q=0 and axisymmetric source ports only")
        if self.harmonics is not None:
            self._check_even(source, self._axis(q)[0])
        return HalfSpaceSolution(solver=self, source=source, q=q, omega=omega)

    def response(self, source: SurfacePort, detector: SurfacePort, *,
                 q_per_m: ArrayLike = (0., 0.), omega_per_ns: float = 0.) -> np.ndarray:
        """Collect escaped flux at a Fourier node in volume orders 0, 1 and >=2.

        Parameters
        ----------
        source, detector
            Exterior ports of the incident beam and of the receiver.
        q_per_m
            Transverse wavevector (2,), rad/m.
        omega_per_ns
            Temporal angular frequency, rad/ns.

        Returns
        -------
        ndarray, shape (3,), complex
            Escaped flux per surface area, per incident photon, at (q, omega):
            volume orders 0, 1 and >=2.

        Example
        -------
        Pure absorption has no upward volume return.
        >>> port = SurfacePort.pencil()
        >>> HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).response(port, port)
        array([0.+0.j, 0.+0.j, 0.+0.j])
        """
        return self.solve(source, q_per_m=q_per_m, omega_per_ns=omega_per_ns).response(detector)

    def time_bins(self, source: SurfacePort, detector: SurfacePort,
                  omega_per_ns: ArrayLike, edges_ns: ArrayLike, *,
                  sigma_ns: float = 0.) -> np.ndarray:
        """Laterally integrated escaped flux per bin, in orders 0/1/>=2.

        Finite frequency range and spacing require independent convergence
        checks. Values are neither clipped nor renormalized. The pulse is
        emitted at exterior surface entry, at t=0. An optional Gaussian
        timing response has standard deviation sigma_ns.

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
        >>> port = SurfacePort.pencil()
        >>> counts = solver.time_bins(port, port, omega_per_ns=[0., 1., 2.], edges_ns=[0., 1.])
        >>> float(counts.sum())
        0.0
        """
        omega = np.asarray(omega_per_ns, float)
        if omega.ndim != 1 or not np.isfinite(omega).all():
            raise ValueError("omega_per_ns must be a finite vector")
        spectrum = np.array([self.response(source, detector, omega_per_ns=o) for o in omega])
        return inverse_bins(omega_per_ns=omega, spectrum=spectrum, edges_ns=edges_ns,
                            sigma_ns=sigma_ns).T

    def depth_sensitivity(self, source: SurfacePort, detector: SurfacePort, depths_m: ArrayLike,
                          *, q_per_m: ArrayLike = (0., 0.),
                          omega_per_ns: float = 0.) -> np.ndarray:
        r"""Absorption derivative per depth for a laterally uniform perturbation.

        Returns d(response)/d(mu_a(z)), including the two analytic
        beam/diffuse cross terms:

        .. math::

           \frac{\partial D}{\partial\mu_a(z)} = -\frac{C}{n^2}\Big[
           \int I(z,\Omega)\,I^\dagger(z,-\Omega)\,d\Omega
           +\sum_b B_b(z)\,I^\dagger(z,-\Omega_b)
           +\sum_b B^\dagger_b(z)\,I(z,-\Omega_b)\Big],

        with :math:`C` the detector ``collection_factor``, :math:`B` the
        uncollided beams and :math:`I^\dagger` the reversed detector field. This is the depth projection of the banana,
        not a spatially localized three-dimensional sensitivity map.
        Direction reversal pairs the forward field at q with the reciprocal
        detector field at -q. Absorption enters the transport operator as
        +mu_a, so its derivative gives minus this pairing. The detector's
        conversion to exterior flux contributes collection_factor/n².

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
        >>> port = SurfacePort.pencil()
        >>> np.allclose(solver.depth_sensitivity(port, port, depths_m=[0., 1.]), 0.)
        True
        """
        z = _depths(depths_m)
        q = np.asarray(q_per_m, float)
        forward = self.solve(source, q_per_m=q, omega_per_ns=omega_per_ns)
        reverse = self.solve(detector, q_per_m=-q, omega_per_ns=omega_per_ns)
        forward_radiance, reverse_radiance = forward.field(z), reverse.field(z)
        pairing = np.sum(forward_radiance * reverse_radiance[:, self.reverse]
                         * self.weight * self.reverse_sign, axis=1)
        if len(forward.rays):
            cross = reverse.upward_field(-forward.rays, z)
            pairing += np.sum(forward.beam(z) * cross, axis=1)
        if len(reverse.rays):
            cross = forward.upward_field(-reverse.rays, z)
            pairing += np.sum(reverse.beam(z) * cross, axis=1)
        return -detector.collection_factor / self.boundary.n**2 * pairing

    def radial_response(self, source: SurfacePort, detector: SurfacePort, radii_m: ArrayLike,
                        *, q_max_per_m: float, q_nodes: int = 48, omega_per_ns: float = 0.,
                        source_sigma_m: float = 0., detector_sigma_m: float = 0.) -> np.ndarray:
        """Hankel inversion for axial ports and circular Gaussian footprints.

        Result: (radius, order) escaped photons/m^2 per exterior incident
        photon. The detector footprint is a normalized spatial averaging
        weight; multiply by its physical collection area separately.
        Check q cutoff, quadrature and angular resolution independently.
        The azimuth integral of exp(i q r cos(phi)) is 2π J0(q r), leaving
        q dq/(2π). The product of the two Fourier Gaussian footprints is
        exp(-q² (source_sigma_m² + detector_sigma_m²)/2).

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
        >>> port = SurfacePort.pencil()
        >>> np.allclose(solver.radial_response(port, port, radii_m=[0., 1.],
        ...                                    q_max_per_m=1., q_nodes=4), 0.)
        True
        """
        if self.settings.plane_parallel:
            raise ValueError("plane_parallel does not provide spatial inversion")
        radius = np.atleast_1d(np.asarray(radii_m, float))
        if not source.axisymmetric or not detector.axisymmetric:
            raise ValueError("Hankel inversion requires axisymmetric source and detector ports")
        qmax = float(q_max_per_m)
        if radius.ndim != 1 or not np.isfinite(radius).all() or np.any(radius < 0):
            raise ValueError("radii_m must be finite and nonnegative")
        if not math.isfinite(qmax) or qmax <= 0:
            raise ValueError("q_max_per_m must be positive")
        sigmas = np.asarray([source_sigma_m, detector_sigma_m], float)
        if not np.isfinite(sigmas).all() or np.any(sigmas < 0):
            raise ValueError("footprint sigmas must be finite and nonnegative")
        x, w = roots_legendre(_integer(q_nodes, "q_nodes", 4))
        q, weight = (x + 1) * qmax / 2, w * qmax / 2
        spectrum = np.array([self.response(source, detector, q_per_m=(k, 0.),
                                          omega_per_ns=omega_per_ns) for k in q])
        factor = _hankel_footprint_weight(q, weight, np.sum(sigmas**2))
        return (j0(radius[:, None] * q) * factor) @ spectrum

    def banana(self, source: SurfacePort, detector: SurfacePort, points_m: ArrayLike, *,
               source_xy_m: ArrayLike = (0., 0.), detector_xy_m: ArrayLike = (1., 0.),
               source_sigma_m: float, detector_sigma_m: float, q_max_per_m: float,
               q_nodes: int = 48, omega_per_ns: float = 0.,
               by_order: bool = False) -> np.ndarray:
        """Local absorption derivative dD/dmu_a(r), in m^-4 per incident photon.

        Both spatial ports have normalized circular Gaussian footprints and
        retain their prescribed angular shapes. The detector result is flux
        density averaged over its footprint. Integrating K(r)*delta_mu_a(r)
        over volume gives its first-order variation. For axial angular
        ports, azimuthal cosine moments are inverted with Bessel functions.
        With ``by_order`` the result has columns for detected volume orders
        (0, 1, >=2): order 1 pairs an uncollided leg with a once-scattered
        leg. Check transverse cutoff, quadrature and angular resolution.
        1. Prepare the Gaussian footprints and transverse quadrature.
        2. Invert the diffuse fields. The inverse Fourier integral sends
           azimuthal cosine order m to i**m J_m(q radius), with q dq/(2π)
           and one Gaussian per port.
        3. Pair the forward and direction-reversed detector radiances at
           each point, adding the ballistic cross terms in physical space.

        >>> solver = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), settings=HalfSpaceSettings(
        ...     polar_nodes=2, azimuth_nodes=4, phase_degree=0))
        >>> port = SurfacePort.pencil()
        >>> np.allclose(solver.banana(port, port, points_m=[[0., 0., 1.]],
        ...                          source_sigma_m=0.1, detector_sigma_m=0.1,
        ...                          q_max_per_m=1., q_nodes=4), 0.)
        True
        """
        # 1. Prepare the map geometry and transverse quadrature.
        geometry = self._sensitivity_geometry(
            source=source, detector=detector, points_m=points_m,
            source_xy_m=source_xy_m, detector_xy_m=detector_xy_m,
            source_sigma_m=source_sigma_m, detector_sigma_m=detector_sigma_m,
            q_max_per_m=q_max_per_m)
        point, q_max = geometry.points_m, geometry.q_max_per_m
        source_xy, detector_xy = geometry.source_xy_m, geometry.detector_xy_m
        sigmas = geometry.sigma_m
        readout = self._sensitivity_readout(point)
        x, w = roots_legendre(_integer(q_nodes, "q_nodes", 4))
        waves, weights = (x+1)*q_max/2, w*q_max/2
        buffers = self._sensitivity_buffers(source=source, detector=detector,
                                            n_points=len(point), readout=readout, by_order=by_order)
        forward, adjoint = buffers.forward, buffers.adjoint
        forward_up, adjoint_up = buffers.forward_up, buffers.adjoint_up
        cross_s, cross_d = buffers.cross_s, buffers.cross_d

        # 2. Invert the two ports at every transverse node.
        for q, weight in zip(waves, weights):
            forward_solution = self.solve(source, q_per_m=(q, 0.), omega_per_ns=omega_per_ns)
            adjoint_solution = self.solve(detector, q_per_m=(q, 0.), omega_per_ns=omega_per_ns)
            forward_leg = self._invert_sensitivity_leg(
                solution=forward_solution, center=source_xy, cross=cross_d, q=q,
                point=point, readout=readout, by_order=by_order)
            adjoint_leg = self._invert_sensitivity_leg(
                solution=adjoint_solution, center=detector_xy, cross=cross_s, q=q,
                point=point, readout=readout, by_order=by_order)
            factor_s = _hankel_footprint_weight(q, weight, sigmas[0]**2)
            factor_d = _hankel_footprint_weight(q, weight, sigmas[1]**2)
            forward += factor_s*forward_leg.diffuse
            forward_up += factor_s*forward_leg.upward
            adjoint += factor_d*adjoint_leg.diffuse
            adjoint_up += factor_d*adjoint_leg.upward

        # 3. Pair the diffuse and ballistic legs with direction reversal.
        return self._pair_sensitivity_legs(
            source=source, detector=detector, geometry=geometry,
            forward=forward, adjoint=adjoint, forward_up=forward_up,
            adjoint_up=adjoint_up, omega_per_ns=omega_per_ns, by_order=by_order)

    def _sensitivity_buffers(self, *, source, detector, n_points, readout, by_order):
        """Zeroed transverse-sum accumulators and the upward readout grids of both ports."""
        rays_s = source.internal_rays(self.boundary).directions
        rays_d = detector.internal_rays(self.boundary).directions
        if self.harmonics is not None:
            moments = self.harmonics + 1
            forward = np.zeros((n_points, len(self.polar_cosine), moments), complex)
        else:
            forward = np.zeros((n_points, len(self.mu)), complex)
        parts = 2 if by_order else 1
        return _SensitivityBuffers(
            forward=forward, adjoint=np.zeros_like(forward),
            forward_up=np.zeros((parts, n_points, len(rays_d)), complex),
            adjoint_up=np.zeros((parts, n_points, len(rays_s)), complex),
            cross_s=self._upward_readout_grid(-rays_s, readout.phi),
            cross_d=self._upward_readout_grid(-rays_d, readout.phi))

    def _sensitivity_geometry(self, *, source, detector, points_m, source_xy_m,
                              detector_xy_m, source_sigma_m, detector_sigma_m, q_max_per_m):
        """Validate both Gaussian footprints and the interior map points."""
        if self.settings.plane_parallel:
            raise ValueError("plane_parallel does not provide spatial inversion")
        point = np.asarray(points_m, float)
        xy_s, xy_d = np.asarray(source_xy_m, float), np.asarray(detector_xy_m, float)
        sigmas = np.asarray([source_sigma_m, detector_sigma_m], float)
        qmax = float(q_max_per_m)
        if not source.axisymmetric or not detector.axisymmetric:
            raise ValueError("the Fourier-Bessel banana requires axisymmetric ports")
        if (point.ndim != 2 or point.shape[1] != 3 or not len(point)
                or not np.isfinite(point).all() or np.any(point[:, 2] < 0)
                or xy_s.shape != (2,) or xy_d.shape != (2,)
                or not np.isfinite(xy_s).all() or not np.isfinite(xy_d).all()
                or not np.isfinite(sigmas).all() or np.any(sigmas <= 0)
                or not math.isfinite(qmax) or qmax <= 0):
            raise ValueError("finite interior points, two surface positions, positive Gaussian sigmas and q cutoff are required")
        return _SensitivityGeometry(points_m=point, source_xy_m=xy_s, detector_xy_m=xy_d,
                                    sigma_m=sigmas, q_max_per_m=qmax)

    def _sensitivity_readout(self, point):
        """Build the cosine projection on the azimuth grid at each depth."""
        z, inverse = np.unique(point[:, 2], return_inverse=True)
        nphi = self.settings.azimuth_nodes
        phi = 2*np.pi*(np.arange(nphi)+.5)/nphi
        degree = np.arange(nphi//2)
        basis = np.cos(degree[:, None]*phi)
        basis *= np.where(degree == 0, 1., 2.)[:, None]/nphi
        return _SensitivityReadout(phi=phi, degree=degree, basis=basis,
                                   depths_m=z, depth_index=inverse)

    def _pair_sensitivity_legs(self, *, source, detector, geometry, forward,
                               adjoint, forward_up, adjoint_up, omega_per_ns, by_order):
        """Pair the direction-reversed diffuse fields and their beam cross terms."""
        base = self.medium.extinction_per_m - 1j*omega_per_ns/self.medium.speed_m_per_ns

        # Pair the two diffuse fields and the two beam-diffuse cross terms.
        point = geometry.points_m
        xy_s, xy_d = geometry.source_xy_m, geometry.detector_xy_m
        sigmas = geometry.sigma_m
        if self.harmonics is not None:
            volume_degree = np.arange(self.harmonics + 1)
            source_offset_m = point[:, :2] - xy_s
            detector_offset_m = point[:, :2] - xy_d
            difference = (np.arctan2(source_offset_m[:, 1], source_offset_m[:, 0])
                          - np.arctan2(detector_offset_m[:, 1], detector_offset_m[:, 0]))
            # Integral over azimuth of c_m(phi-a_s) c_m(phi+pi-a_d).
            angle = np.cos(volume_degree*difference[:, None]) * np.where(volume_degree % 2, -1., 1.)
            reverse = np.roll(np.arange(len(self.polar_cosine)), -self.polar_half)
            diffuse = np.einsum('pum,pum,u,pm->p', forward, adjoint[:, reverse], self.polar_weight, angle)
        else:
            diffuse = np.sum(forward * adjoint[:, self.reverse] * self.weight, axis=1)
        beam_s = self._ballistic_on_map(port=source, xy=xy_s, sigma=sigmas[0], point=point, base=base)
        beam_d = self._ballistic_on_map(port=detector, xy=xy_d, sigma=sigmas[1], point=point, base=base)
        scale = -detector.collection_factor / self.boundary.n**2
        if not by_order:
            pairing = diffuse + np.sum(beam_s * adjoint_up[0], axis=1)
            pairing += np.sum(beam_d * forward_up[0], axis=1)
            return scale * pairing
        # One volume collision: an uncollided leg times a once-scattered leg.
        first = np.sum(beam_s * adjoint_up[0], axis=1) + np.sum(beam_d * forward_up[0], axis=1)
        total = diffuse + np.sum(beam_s * adjoint_up[1], axis=1) + np.sum(beam_d * forward_up[1], axis=1)
        return scale * np.column_stack([np.zeros_like(first), first, total - first])

    def _upward_readout_grid(self, directions, phi):
        """Use the same azimuth grid at each needed exit cosine."""
        mu, pick = np.unique(-directions[:, 2], return_inverse=True)
        sine = np.sqrt((1-mu)*(1+mu))[:, None]
        grid = np.stack(np.broadcast_arrays(sine*np.cos(phi), sine*np.sin(phi),
                                             -mu[:, None]), axis=-1).reshape(-1, 3)
        return _UpwardReadout(grid=grid, polar_index=pick,
                              azimuth_rad=np.arctan2(directions[:, 1], directions[:, 0]))

    def _invert_sensitivity_leg(self, *, solution, center, cross, q, point, readout, by_order):
        """Invert the diffuse and upward fields for one port at one q node."""
        phi, degree, basis = readout.phi, readout.degree, readout.basis
        z, inverse = readout.depths_m, readout.depth_index
        nphi = len(phi)
        displacement = point[:, :2]-center
        radius = np.linalg.norm(displacement, axis=1)
        azimuth = np.arctan2(displacement[:, 1], displacement[:, 0])
        radial = jv(degree[None, :], q*radius[:, None])*(1j**degree)
        if self.harmonics is not None:
            volume_degree = np.arange(self.harmonics + 1)
            # Jacobi-Anger: moment m inverts with i^m J_m(q rho) about azimuth.
            coefficient = solution.field(z).reshape(len(z), -1, len(volume_degree))[inverse]
            field = coefficient * (jv(volume_degree[None, :], q*radius[:, None])
                                   * (1j**volume_degree))[:, None, :]
        else:
            regular = solution.field(z).reshape(len(z), -1, nphi)
            coefficient = np.einsum('zup,mp->zum', regular, basis)[inverse]
            angular = np.cos((phi[None, :, None]-azimuth[:, None, None])*degree)
            field = np.einsum('pum,pvm,pm->puv', coefficient, angular, radial).reshape(len(point), -1)
        grid, pick, target_phi = cross.grid, cross.polar_index, cross.azimuth_rad
        angular_up = np.cos((target_phi[None, :, None]-azimuth[:, None, None])*degree)
        upward = []
        upward_radiance = solution._upward_parts(grid, z)
        fields = (upward_radiance.first, upward_radiance.total) if by_order else (upward_radiance.total,)
        for values in fields:
            regular_up = values.reshape(len(z), -1, nphi)
            coefficient_up = np.einsum('zup,mp->zum', regular_up, basis)[inverse][:, pick]
            upward.append(np.sum(coefficient_up*angular_up*radial[:, None, :], axis=2))
        return _SensitivityLeg(diffuse=field, upward=np.array(upward))

    def _ballistic_on_map(self, *, port, xy, sigma, point, base):
        r"""Uncollided interior beam of a Gaussian footprint at map points, per ray.

        .. math::

           B_b(\mathbf r) = \frac{w_b T_b}{\mu_b}\,
           \frac{1}{2\pi\sigma^2}
           \exp\!\Big(-\frac{|\boldsymbol\rho-\boldsymbol\rho_0
           -z\,\Omega_{b\perp}/\mu_b|^2}{2\sigma^2}\Big)\,
           e^{-z(\mu_t-i\omega/v)/\mu_b}

        ``base`` is :math:`\mu_t-i\omega/v`; the shift :math:`z\Omega_\perp/\mu`
        is the lateral drift of the refracted ray. Shape (point, ray).
        No angular modes are needed.
        """
        internal = port.internal_rays(self.boundary)
        rays = internal.directions
        amplitude = internal.flux_weights * internal.transmission / rays[:, 2]
        displacement = (point[:, None, :2] - xy
                        - point[:, None, 2:] * rays[None, :, :2] / rays[None, :, 2:])
        gaussian = np.exp(-np.sum(displacement**2, axis=2)/(2*sigma*sigma)) / (2*np.pi*sigma*sigma)
        return np.exp(-point[:, 2, None] * (base / rays[:, 2])) * amplitude * gaussian


class HalfSpaceSolution:
    """One source at one transverse wavevector and temporal frequency."""
    def __init__(self, solver: HalfSpaceSolver, source: SurfacePort,
                 q: np.ndarray, omega: float) -> None:
        self.solver = solver
        self.source = source
        self.q = q
        self.omega = omega

        # 1. Refracted, uncollided beam.
        self._enter_beam()

        # 2. Angular pencil and stable surface matching matrix.
        modes = solver._modes(q, omega)
        self.diagonal = modes.diagonal
        self.lam = modes.lam
        self.stable = modes.stable
        self.unstable = modes.unstable
        self.eigen_residual = modes.residual

        # 3. Driven coordinates in the modal basis.
        self._project_forcing(modes)

        # 4. Homogeneous stable amplitudes from the boundary condition.
        self._match_surface(modes)

    def _enter_beam(self) -> None:
        """Compute wT/mu and the depth rate of every transmitted ray."""
        solver = self.solver
        rays = self.source.internal_rays(solver.boundary)
        self.rays = rays.directions
        self.entry_transmission = rays.transmission
        self.entered_fraction = float(rays.flux_weights @ self.entry_transmission)
        self.specular_fraction = 1 - self.entered_fraction
        self.amplitude = rays.flux_weights * self.entry_transmission / self.rays[:, 2]
        self.base = solver.medium.extinction_per_m - 1j * self.omega / solver.medium.speed_m_per_ns
        self.rate = (self.base + 1j * self.rays[:, :2] @ self.q) / self.rays[:, 2]

    def _project_forcing(self, modes: _Modes) -> None:
        """Project F/mu onto the modes and retain bounded unstable coordinates."""
        solver = self.solver
        self.axis = solver._axis(self.q)[0]
        if solver.harmonics is None:
            self.forcing = (solver.medium.scattering_per_m * solver.sqrt_weight[:, None]
                            * solver.angular_phase(solver.direction, self.rays) * self.amplitude)
        else:
            self.forcing = (solver.medium.scattering_per_m
                            * solver.basis_phase(self.rays, self.axis).T * self.amplitude)
        projected = lu_solve(modes.vector_lu, self.forcing / solver.mu[:, None])
        self.forcing_stable = projected[:solver.half]
        self.forcing_unstable = projected[solver.half:]
        self.driven_unstable = self.forcing_unstable / (self.lam[solver.half:, None] - self.rate)

    def _match_surface(self, modes: _Modes) -> None:
        """Solve B c = -mismatch with B = V_stable,+ - R V_stable,-."""
        solver = self.solver
        driven_boundary = self.unstable @ self.driven_unstable.sum(axis=1)
        mismatch = (driven_boundary[:solver.half]
                    - solver.reflection * driven_boundary[solver.half:])
        self.stable_amplitudes = lu_solve(modes.boundary_lu, -mismatch)
        self.surface_weighted = self.stable @ self.stable_amplitudes + driven_boundary

    def beam(self, depths_m: ArrayLike) -> np.ndarray:
        r"""Uncollided beam amplitudes times exp(-depth * rate), indexed by depth and ray.

        Example
        -------
        >>> HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve().beam([0.])
        array([[1.+0.j]])

        A normal pencil decays as :math:`e^{-\mu_t z}` with :math:`\mu_t=1` /m:

        >>> solution = HalfSpaceSolver(Medium(absorption_per_m=.1, scattering_per_m=.9, g=.5, group_index=1.)).solve()
        >>> round(float(solution.beam([1.])[0, 0].real), 12)
        0.367879441171
        """
        z = _depths(depths_m)
        return np.exp(-z[:, None] * self.rate) * self.amplitude

    def _coordinates(self, z):
        """Modal coordinates (stable, unstable) at depths ``z``: homogeneous plus driven parts."""
        half = self.solver.half
        stable = np.exp(-self.lam[:half, None] * z) * self.stable_amplitudes[:, None]
        stable += np.sum(self.forcing_stable[:, :, None] * _driven_exponential(self.lam[:half], self.rate, z), axis=1)
        unstable = self.driven_unstable @ np.exp(-self.rate[:, None] * z)
        return stable, unstable

    def field(self, depths_m: ArrayLike) -> np.ndarray:
        """Scattered physical angular radiance, shape (depth, direction).

        The uncollided angular delta beams are returned separately by beam().
        In plane_parallel mode this is the azimuthal mean at each cosine.
        With azimuth_harmonics these are the cosine-moment coefficients:
        radiance(mu_u, phi) = sum_m field[:, (u, m)] c_m(phi - axis).
        After recombining the stable and unstable modes, dividing by
        sqrt(W) converts the ordinate state back to radiance.

        >>> solution = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve()
        >>> np.allclose(solution.field([0., 1.]), 0.)
        True
        """
        z = _depths(depths_m)
        stable, unstable = self._coordinates(z)
        return ((self.stable @ stable + self.unstable @ unstable)
                / self.solver.sqrt_weight[:, None]).T

    def first_field(self, depths_m: ArrayLike) -> np.ndarray:
        """One volume collision, including subsequent specular reflection.

        Without scattering between ordinates, each ray's depth equation is
        mu U' + diagonal U = forcing exp(-rate z). The upward coefficient
        is forcing/(diagonal - mu rate). The downward ray adds the reflected
        surface amplitude to the downward driven solution. For cosine
        moments this implementation requires q=0.

        >>> solution = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve()
        >>> np.allclose(solution.first_field([0., 1.]), 0.)
        True
        """
        if self.solver.harmonics is not None and np.any(self.q != 0):
            raise ValueError("first_field with azimuth_harmonics requires q=0")
        z = _depths(depths_m)
        solver, half = self.solver, self.solver.half
        upward = np.zeros((half, len(z)), complex)
        for k, rate in enumerate(self.rate):
            upward += (self.forcing[half:, k] / (self.diagonal[half:] - solver.mu[half:] * rate))[:, None] * np.exp(-rate * z)
        downward = np.sum((self.forcing[:half] / solver.mu[:half, None])[:, :, None]
                      * _driven_exponential(self.diagonal[:half] / solver.mu[:half], self.rate, z), axis=1)
        upward_at_surface = np.sum(self.forcing[half:] / (self.diagonal[half:, None] - solver.mu[half:, None] * self.rate), axis=1)
        downward += (solver.reflection * upward_at_surface)[:, None] * np.exp(-(self.diagonal[:half] / solver.mu[:half])[:, None] * z)
        return (np.concatenate([downward, upward]) / solver.sqrt_weight[:, None]).T

    def upward_field(self, directions: ArrayLike, depths_m: ArrayLike, *,
                     first_only: bool = False) -> np.ndarray:
        """Scattered radiance in arbitrary upward unit directions.

        Evaluated from the collision integral, without angular interpolation.
        Along an upward ray with normal cosine -mu, the Laplace depth rate
        is b = (mu_t - i omega/v + i direction_xy.q)/mu (``ray_rate``). Each exponential
        with rate r contributes 1/(b+r) times its value at the query depth.

        >>> solution = HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve()
        >>> np.allclose(solution.upward_field([[0., 0., -1.]], [0., 1.]), 0.)
        True
        """
        radiance = self._upward_parts(directions, depths_m, first_only=first_only)
        return radiance.first if first_only else radiance.total

    def _upward_parts(self, directions, depths_m, *, first_only=False):
        """(once-scattered, all scattered) upward radiance, shape (depth, direction)."""
        direction = np.asarray(directions, float)
        if (direction.ndim != 2 or direction.shape[1] != 3
                or not np.isfinite(direction).all() or np.any(direction[:, 2] >= 0)
                or not np.allclose(np.linalg.norm(direction, axis=1), 1., rtol=0, atol=DIRECTION_TOLERANCE)):
            raise ValueError("directions must be upward unit vectors")
        z = _depths(depths_m)
        solver, half = self.solver, self.solver.half
        mu = -direction[:, 2]
        attenuation = self.base + 1j * direction[:, :2] @ self.q
        ray_rate = attenuation / mu
        beam_phase = solver.angular_phase(direction, self.rays)
        exponent = np.exp(-self.rate[:, None] * z)
        first = solver.medium.scattering_per_m * (
            (beam_phase * self.amplitude / (attenuation[:, None] + mu[:, None] * self.rate)) @ exponent).T
        if first_only:
            return _UpwardRadiance(first=first, total=None)
        # Laplace transforms of the modal coordinates along each upward ray,
        # contracted with the collision kernel before the depth sum.
        stable_coord, _ = self._coordinates(z)
        phase = solver.basis_phase(direction, self.axis)
        phase_stable = (phase @ self.stable) / (ray_rate[:, None] + self.lam[None, :half])
        phase_unstable = phase @ self.unstable
        rates = (phase_stable @ self.forcing_stable + phase_unstable @ self.driven_unstable) / (ray_rate[:, None] + self.rate[None, :])
        laplace = phase_stable @ stable_coord + rates @ exponent
        total = first + (solver.medium.scattering_per_m / mu[:, None] * laplace).T
        return _UpwardRadiance(first=first, total=total)

    def response(self, detector: SurfacePort) -> np.ndarray:
        """Exterior collected flux spectrum in volume orders (0,1,>=2).

        Direct exterior specular reflection is separate in specular_fraction.
        Divide by detector.collection_factor for the reciprocal port response.
        The incident beam travels inward, so the order-zero volume return is
        zero. The collection factor of each ray is flux weight times its
        transmission times collection_factor/n**2.

        The factor 1/n**2 follows from conservation of the basic radiance
        L/n**2 across the interface: the exterior radiance is
        T L_inside/n**2, with n the inside/outside phase-index ratio.

        Example
        -------
        >>> HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve().response(SurfacePort.pencil())
        array([0.+0.j, 0.+0.j, 0.+0.j])
        """
        if self.solver.settings.plane_parallel and not detector.axisymmetric:
            raise ValueError("plane_parallel requires an axisymmetric detector port")
        rays, weight, transmission = detector.internal_rays(self.solver.boundary)
        output = np.zeros(3, complex)
        if not len(rays):
            return output
        factor = detector.collection_factor * weight * transmission / self.solver.boundary.n**2
        radiance = self._upward_parts(-rays, [0.])
        first, total = radiance.first[0], radiance.total[0]
        output[1] = factor @ first
        output[2] = factor @ (total - first)
        return output

    def photon_balance(self) -> dict[str, float]:
        """All-time, laterally integrated absorption/escape/specular balance.

        Entered flux equals absorbed plus escaped flux. Absorption is mu_a
        times the depth integral of total fluence, including the beam.
        The residual reports absorbed + escaped - entered.

        Example
        -------
        >>> HalfSpaceSolver(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)).solve().photon_balance()["absorbed"]
        1.0

        With scattering (albedo 0.9) absorbed plus escaped equals entered:

        >>> balance = HalfSpaceSolver(Medium(absorption_per_m=.1, scattering_per_m=.9, g=.5, group_index=1.)).solve().photon_balance()
        >>> abs(balance["residual"]) < 1e-12
        True
        """
        if np.any(self.q != 0) or self.omega != 0:
            raise ValueError("photon balance requires q=0 and omega=0")
        solver, half = self.solver, self.solver.half
        integral_stable = self.stable_amplitudes / self.lam[:half] + np.sum(self.forcing_stable / self.rate / self.lam[:half, None], axis=1)
        integral_unstable = np.sum(self.driven_unstable / self.rate, axis=1)
        integral = self.stable @ integral_stable + self.unstable @ integral_unstable
        if solver.harmonics is None:
            fluence = np.sum(self.amplitude / self.rate) + solver.sqrt_weight @ integral
            outgoing = self.surface_weighted[half:] / solver.sqrt_weight[half:]
            escaped = np.sum(solver.weight[half:] * (-solver.mu[half:]) * solver.transmission * outgoing)
        else:
            fluence = np.sum(self.amplitude / self.rate) + solver.integral_weight @ integral
            escaped = np.sum(solver.integral_weight[half:] * (-solver.mu[half:]) * solver.transmission
                             * self.surface_weighted[half:])
        absorbed = solver.medium.absorption_per_m * fluence
        return {"specular": self.specular_fraction, "entered": self.entered_fraction,
                "absorbed": float(absorbed.real), "escaped": float(escaped.real),
                "residual": float((absorbed + escaped).real - self.entered_fraction)}
