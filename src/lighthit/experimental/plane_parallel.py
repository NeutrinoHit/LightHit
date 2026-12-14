r"""Stationary P_N eigenmodes, collimated plane source in an infinite medium.

Why
---
This reference gives the diffuse attenuation and irradiance of a plane source
without a Fourier inversion in depth.

Geometry. A horizontally uniform collimated beam of unit flux (1 W m^-2, or one
photon s^-1 m^-2) crosses the plane z = 0 along +z (z is depth, mu the cosine
of the angle to +z). The medium (mu_a, mu_s, Henyey-Greenstein g) fills all z:
there is no boundary at z = 0, so light scattered to z < 0 travels on in the
same medium. The field depends on z and mu only. Everything is per unit
injected flux; multiply by the incident spectral flux for absolute values.

Order 0 is exact: the unscattered beam has flux exp(-mu_t z) for z >= 0,
mu_t = mu_a + mu_s, radiance exp(-mu_t z) delta(Omega - z_hat).

Scattered field. With phi_l(z) = int L P_l(mu) dOmega,
L = sum_l (2l+1)/(4 pi) phi_l P_l and the HG moments g^l, the transport equation
mu dL/dz + mu_t L = mu_s int p L dOmega' + mu_s exp(-mu_t z) H(z) p(mu)
(first-collision source of the beam) projects onto P_k as

    (k+1) phi'_{k+1} + k phi'_{k-1} + (2k+1) A_k phi_k = (2k+1) q_k(z),
    A_k = mu_t - mu_s g^k,   q_k = mu_s g^k exp(-mu_t z) H(z),

k = 0..N with phi_{N+1} = 0 (P_N closure). In matrix form T phi' + M phi = D q,
T symmetric tridiagonal with T_{j-1,j} = j, M = diag((2k+1) A_k), D = diag(2k+1).
With phi = M^{-1/2} U c and S = M^{-1/2} T M^{-1/2} = U diag(lambda) U^T,

    S_{j-1,j} = j / sqrt((4 j^2 - 1) A_{j-1} A_j),

the same tridiagonal matrix as ``stationary_modes`` (its point-source
eigen-lengths are these lambda). Each mode obeys lambda_j c_j' + c_j = s_j(z),
s_j = sigma_j exp(-mu_t z) H(z), sigma_j = mu_s sum_k U_kj sqrt((2k+1)/A_k) g^k:
the projection of the collimated source onto the modes. The bounded
infinite-medium solution is explicit:

    lambda > 0, z >= 0:  c = sigma (exp(-mu_t z) - exp(-z/lambda)) / (1 - mu_t lambda)
                           = sigma (z/lambda) exp(-a z) E(d z),
                         a = min(mu_t, 1/lambda), d = |mu_t - 1/lambda|,
                         E(x) = (1 - exp(-x))/x;   c = 0 for z < 0;
    lambda = -l < 0:     c = sigma exp(-mu_t z) / (1 + mu_t l)   (z >= 0),
                         c = sigma exp(z/l) / (1 + mu_t l)       (z < 0);
    lambda = 0 (only when N+1 is odd): c = s(z), a local term.

All terms of one mode are products of non-negative factors (expm1 form), so no
difference of nearly equal exponentials is formed; at depth one mode carries
the field and its relative precision is that of its own exponential (1e-15
relative and far below the surface value). The only sums of mixed sign are the
sums over modes; ``cancellation`` reports sum|term| / |sum| so that this is
measured, not assumed. A Fourier inversion in z would instead be limited by
its absolute error relative to the surface value.

The quoted 1e-15 is an indicative relative precision for the dominant
exponential. Argument rounding, underflow and cancellation between modes
can limit the accuracy of a particular observable.

The slowest mode lambda_max gives K_inf = 1/lambda_max, identical to
``StationaryModes.leading_attenuation_per_m`` at the same degree; its angular
shape is the asymptotic radiance distribution. Integrating the k = 0 equation
over all z gives mu_a int E_0 dz = 1 (beam included): every injected photon is
absorbed somewhere. Use odd N (an even number of moments, no lambda = 0 local
term) and check convergence in N.

Sources. The P_N eigenvalues are the zeros of the Chandrasekhar polynomial
g_{N+1}, obtained as the eigenvalues of a tridiagonal matrix, and those outside
[-1, 1] approach the discrete eigenvalues of the transport equation as N grows:
R. D. M. Garcia, C. E. Siewert, On discrete spectrum calculations in radiative
transfer, J. Quant. Spectrosc. Radiat. Transfer 42, 385-394 (1989), Secs. 2-3.
A particular solution of the P_N equations for a general inhomogeneous source
that is isotropic (thermal emission): C. E. Siewert, J. R. Thomas, Jr.,
A particular solution for the P_N method in radiative transfer, J. Quant.
Spectrosc. Radiat. Transfer 43, 433-436 (1990); the anisotropic beam source
above is instead projected onto the modes. Existence of an asymptotic radiance
distribution at depth in homogeneous water: R. W. Preisendorfer, Theoretical
proof of the existence of characteristic diffuse light in natural waters,
J. Mar. Res. 18(1) (1959).

Notation
--------
=================  =================  =================================
Symbol             Code               Meaning
=================  =================  =================================
:math:`A_k`        ``removal_per_m``  Removal rate of moment k, 1/m
:math:`\lambda_j`  ``lengths_m``      Signed modal length, m
:math:`V`          ``vectors``        Moment vectors, :math:`M^{-1/2}U`
:math:`\sigma_j`   ``source``         Modal source per unit beam flux
:math:`c_j(z)`     ``amplitudes``     Modal amplitude at depth z, m
=================  =================  =================================

Method
------
1. Compute :math:`A_k=\mu_t-\mu_s g^k`.
2. Diagonalize the symmetric length matrix :math:`S`; recover :math:`V`.
3. Project the collimated beam onto :math:`\sigma_j`.
4. Project moments onto half-range flux weights and evaluate the
   amplitudes above and below the source plane.

See ``docs/experimental.md`` for convergence and comparison with point modes.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import NamedTuple
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre
from ..medium import Medium
from ..angular import check_degree


# Round-off scale for the local term at lambda = 0. See StationaryModes
# for the test separating this scale from the nonzero eigenvalues.
from .stationary_modes import ZERO_EIGENVALUE_FACTOR


@dataclass(frozen=True)
class _EigenLengths:
    lengths_m: np.ndarray
    orthogonal_vectors: np.ndarray


def _eigen_lengths(ell, removal_per_m):
    """Diagonalize the zero-diagonal symmetric tridiagonal S."""
    j = ell[1:]
    off_diagonal = j / np.sqrt(4.0 * j * j - 1) / np.sqrt(removal_per_m[:-1] * removal_per_m[1:])
    lengths_m, u = eigh_tridiagonal(np.zeros(len(ell)), off_diagonal)
    small = np.abs(lengths_m) <= ZERO_EIGENVALUE_FACTOR * np.finfo(float).eps * np.max(np.abs(lengths_m))
    return _EigenLengths(np.where(small, 0.0, lengths_m), u)


@dataclass(frozen=True)
class _HalfRangeWeights:
    downward: np.ndarray
    upward: np.ndarray


def _half_range_weights(degree, ell):
    """Project mu P_l(mu) on [0,1] and use Legendre parity on [-1,0]."""
    # mu P_l has degree <= N+1 and an n-point Gauss rule integrates
    # degree 2n-1 exactly. N//2 + 2 therefore suffices.
    node, weight = roots_legendre(degree // 2 + 2)
    node = (node + 1) / 2
    weight = weight / 2
    integral = _legendre(degree, node) @ (weight * node)
    downward = (2 * ell + 1) / 2 * integral
    return _HalfRangeWeights(downward, downward * np.where(ell % 2 == 0, 1.0, -1.0))


def _legendre(degree, mu):
    """P_0..P_degree at mu, shape (degree+1, len(mu)), upward recurrence."""
    mu = np.asarray(mu, float)
    p = np.empty((degree + 1, mu.size))
    p[0] = 1.0
    if degree:
        p[1] = mu
    for n in range(1, degree):
        p[n + 1] = ((2 * n + 1) * mu * p[n] - n * p[n - 1]) / (n + 1)
    return p


def _depths(depth_m):
    z = np.atleast_1d(np.asarray(depth_m, float))
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("depth_m must be finite and one-dimensional")
    return z


def _relative_expm1(x):
    """(1 - exp(-x)) / x for x >= 0, equal to 1 at x = 0."""
    out = np.ones_like(x)
    np.divide(-np.expm1(-x), x, out=out, where=x > 0)
    return out


@dataclass(frozen=True)
class Irradiance:
    """Per unit injected flux. ``*_scattered`` excludes the unscattered beam."""
    depth_m: np.ndarray
    unscattered: np.ndarray
    downward_scattered: np.ndarray
    upward_scattered: np.ndarray
    scalar_scattered: np.ndarray

    @property
    def downward(self) -> np.ndarray:
        """Downward hemispheric irradiance, including the beam.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).downward
        array([1.])
        """
        return self.downward_scattered + self.unscattered

    @property
    def upward(self) -> np.ndarray:
        """Upward hemispheric irradiance, positive for light travelling up.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).upward
        array([0.])
        """
        return self.upward_scattered

    @property
    def scalar(self) -> np.ndarray:
        """Scalar irradiance, the direction integral including the beam.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).scalar
        array([1.])
        """
        return self.scalar_scattered + self.unscattered

    @property
    def net(self) -> np.ndarray:
        """Irradiance through a horizontal plane, positive downwards.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).net
        array([1.])
        """
        return self.downward - self.upward


class IntegratedScalar(NamedTuple):
    """Depth integrals over all z and over z < 0, in metres per unit flux."""
    total_m: float
    above_plane_m: float


@dataclass(frozen=True)
class PlaneParallelModes:
    """Signed lengths and their moment, beam and flux projections.

    Attributes
    ----------
    lengths_m : ndarray
        In metres, shape (modes,). Zero denotes a local term.
    vectors : ndarray
        Moment vectors V with shape (degree + 1, modes).
    source : ndarray
        Beam projection sigma_j per unit incident flux, shape (modes,).
    downward_weights, upward_weights : ndarray
        Integral of |mu| times the modal angular basis over the corresponding
        hemisphere, shape (modes,). Irradiance is the amplitude vector dotted
        with these weights.
    build_seconds : float
        Time to construct and project the eigensystem, in seconds.
    """

    medium: Medium
    degree: int
    lengths_m: np.ndarray       # signed eigen-lengths lambda_j (m); 0 for a local term
    vectors: np.ndarray         # phi_l per unit c_j: (degree+1, modes)
    source: np.ndarray          # sigma_j, per unit injected flux
    downward_weights: np.ndarray
    upward_weights: np.ndarray
    build_seconds: float

    @classmethod
    def build(cls, medium: Medium, degree: int = 255) -> PlaneParallelModes:
        """Diagonalize S = M^-1/2 T M^-1/2 and project the beam source.

        The default is odd, so the even-sized moment matrix has no local
        mode. Convergence with degree depends on the optical coefficients
        and the depth at which the field is evaluated.

        Example
        -------
        For isotropic scattering the degree-one length is 1/sqrt(3 mu_a mu_t).
        >>> modes = PlaneParallelModes.build(Medium(1., 1., g=0., group_index=1.), degree=1)
        >>> round(modes.leading_attenuation_per_m**2, 12)
        6.0
        """
        degree = check_degree(degree, "degree")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        t0 = perf_counter()

        # 1. Moment removal.
        ell = np.arange(degree + 1)
        removal_per_m = medium.extinction_per_m - medium.scattering_per_m * medium.g ** ell

        # 2. Signed lengths and moment vectors.
        eigen = _eigen_lengths(ell, removal_per_m)
        u = eigen.orthogonal_vectors
        vectors = u / np.sqrt((2 * ell + 1) * removal_per_m)[:, None]

        # 3. Projection of the incident beam.
        source = medium.scattering_per_m * (
            (np.sqrt((2 * ell + 1) / removal_per_m) * medium.g ** ell) @ u)

        # 4. Half-range flux projections.
        weights = _half_range_weights(degree, ell)
        return cls(medium=medium, degree=degree, lengths_m=eigen.lengths_m,
                   vectors=vectors, source=source, downward_weights=weights.downward @ vectors,
                   upward_weights=weights.upward @ vectors, build_seconds=perf_counter() - t0)

    # ----- modes -------------------------------------------------------
    @property
    def leading_attenuation_per_m(self) -> float:
        """K_inf = 1/lambda_max, using the StationaryModes matrix at this degree.

        In degree one without scattering, the two lengths are
        ±1 / (sqrt(3) * extinction_per_m).

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> bool(np.isclose(modes.leading_attenuation_per_m, np.sqrt(3)))
        True
        """
        return float(1 / np.max(self.lengths_m))

    @property
    def leading_index(self) -> int:
        """Index of the largest signed length in the sorted eigenvalues.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.leading_index
        1
        """
        return int(np.argmax(self.lengths_m))

    def amplitudes(self, depth_m: ArrayLike) -> np.ndarray:
        """c_j(z), shape (depth, modes); every entry is >= 0 times sigma_j.

        For a positive length, let nu = 1/lambda, slow = min(mu_t, nu)
        and gap = abs(mu_t - nu). The beam convolution on z ≥ 0 is
        sigma_j nu z exp(-slow z) times (1-exp(-gap z))/(gap z).
        The last factor tends to one at the repeated rate.
        A negative length samples the beam ahead along the ray, giving
        sigma_j exp(-mu_t z)/(1+mu_t |lambda|) on z ≥ 0 and a decaying
        exponential toward z = -∞ above the entry plane.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.amplitudes([-1., 0., 1.]), 0.)
        True
        """
        z = _depths(depth_m)
        lam = self.lengths_m
        mu_t = self.medium.extinction_per_m
        positive_z = np.maximum(z, 0.0)[:, None]
        amplitudes = np.zeros((len(z), len(lam)))
        positive, negative, local = lam > 0, lam < 0, lam == 0
        if positive.any():
            nu = 1 / lam[positive]
            slow = np.minimum(mu_t, nu)
            gap = np.abs(mu_t - nu)
            amplitudes[:, positive] = (positive_z * nu * np.exp(-slow * positive_z)
                                       * _relative_expm1(gap * positive_z))
        if negative.any():
            ell = -lam[negative]
            negative_modes = np.outer(np.exp(-mu_t * positive_z[:, 0]), 1 / (1 + mu_t * ell))
            above = z < 0
            if above.any():
                negative_modes[above] = np.exp(z[above, None] / ell) / (1 + mu_t * ell)
            amplitudes[:, negative] = negative_modes
        if local.any():
            beam = np.where(z >= 0, np.exp(-mu_t * positive_z[:, 0]), 0.0)
            amplitudes[:, local] = beam[:, None]
        return amplitudes * self.source[None, :]

    def amplitude_derivatives(self, depth_m: ArrayLike,
                              amplitudes: np.ndarray | None = None) -> np.ndarray:
        """dc_j/dz, shape (depth, modes); ``amplitudes`` may pass c_j(z).

        Positive lengths obey c' = (-c + s)/lambda. Negative lengths
        above the plane give c' = c/(-lambda). Below the plane the
        negative and local terms follow the beam, giving c' = -mu_t*c.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.amplitude_derivatives([0., 1.]), 0.)
        True
        """
        z = _depths(depth_m)
        c = self.amplitudes(z) if amplitudes is None else amplitudes
        lam = self.lengths_m
        mut = self.medium.extinction_per_m
        out = -mut * c
        pos, neg = lam > 0, lam < 0
        beam = np.where(z >= 0, np.exp(-mut * np.maximum(z, 0.0)), 0.0)
        out[:, pos] = (-c[:, pos] + np.outer(beam, self.source[pos])) / lam[pos]
        above = z < 0
        if above.any() and neg.any():
            above_negative = np.ix_(above, neg)
            out[above_negative] = c[above_negative] / (-lam[neg])
        return out

    # ----- observables -------------------------------------------------
    def unscattered(self, depth_m: ArrayLike) -> np.ndarray:
        """Beam flux exp(-mu_t z) at z >= 0 and zero above the plane.

        Example
        -------
        >>> PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1).unscattered([-1., 0.])
        array([0., 1.])
        """
        z = _depths(depth_m)
        return np.where(z >= 0, np.exp(-self.medium.extinction_per_m * np.maximum(z, 0)), 0.0)

    def moments(self, depth_m: ArrayLike) -> np.ndarray:
        """phi_l(z) = int L_scattered P_l dOmega, shape (depth, degree+1).

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.moments([0.]), 0.)
        True
        """
        return self.amplitudes(depth_m) @ self.vectors.T

    def irradiance(self, depth_m: ArrayLike) -> Irradiance:
        """Project modes onto down, up and scalar irradiance per unit beam flux.

        Example
        -------
        >>> PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1).irradiance([0.]).net
        array([1.])
        """
        z = _depths(depth_m)
        c = self.amplitudes(z)
        return Irradiance(depth_m=z, unscattered=self.unscattered(z),
                          downward_scattered=c @ self.downward_weights,
                          upward_scattered=c @ self.upward_weights, scalar_scattered=c @ self.vectors[0])

    def cancellation(self, depth_m: ArrayLike) -> dict[str, np.ndarray]:
        """sum|terms|/|sum| of the mode sums for E_d, E_u, E_0 (scattered).

        With all contributions zero the ratio is undefined.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> bool(np.isnan(modes.cancellation([0.])["scalar"]).all())
        True
        """
        c = self.amplitudes(depth_m)
        out = {}
        for name, w in (("downward", self.downward_weights), ("upward", self.upward_weights),
                        ("scalar", self.vectors[0])):
            t = c * w[None, :]
            with np.errstate(divide="ignore", invalid="ignore"):
                out[name] = np.abs(t).sum(1) / np.abs(t.sum(1))
        return out

    def diffuse_attenuation(self, depth_m: ArrayLike) -> np.ndarray:
        """K_d(z) = -d ln E_d / dz of the total downward irradiance (beam included).

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.diffuse_attenuation([0., 1.])
        array([1., 1.])
        """
        z = _depths(depth_m)
        c = self.amplitudes(z)
        dc = self.amplitude_derivatives(z, c)
        un = self.unscattered(z)
        ed = c @ self.downward_weights + un
        ded = dc @ self.downward_weights - self.medium.extinction_per_m * un
        return -ded / ed

    def angular_basis(self, mu: ArrayLike) -> np.ndarray:
        """r_j(mu) = sum_l (2l+1)/(4 pi) V_lj P_l(mu), shape (len(mu), modes).

        At mu = 0 only degree zero contributes to a degree-one basis.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.angular_basis([0.])[0] * (4 * np.pi), modes.vectors[0])
        True
        """
        mu = np.atleast_1d(np.asarray(mu, float))
        if np.any(np.abs(mu) > 1):
            raise ValueError("mu must lie in [-1, 1]")
        ell = np.arange(self.degree + 1)
        return (_legendre(self.degree, mu).T * ((2 * ell + 1) / (4 * np.pi))) @ self.vectors

    def radiance(self, depth_m: ArrayLike, mu: ArrayLike, *,
                 basis: np.ndarray | None = None) -> np.ndarray:
        """Scattered radiance per unit flux (sr^-1), shape (depth, len(mu)).

        The unscattered beam is a delta along mu = 1 (``unscattered``).
        ``basis`` may pass a precomputed ``angular_basis(mu)``.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> modes.radiance([1.], [0.])
        array([[0.]])
        """
        r = self.angular_basis(mu) if basis is None else basis
        return self.amplitudes(depth_m) @ r.T

    def asymptotic_radiance(self, mu: ArrayLike) -> np.ndarray:
        """Shape of the slowest mode, normalised to unit scalar irradiance.

        At the equator the degree-one term vanishes.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.asymptotic_radiance([0.]), 1 / (4 * np.pi))
        True
        """
        k = self.leading_index
        return self.angular_basis(mu)[:, k] / self.vectors[0, k]

    @property
    def asymptotic_mean_cosine(self) -> float:
        """E_net/E_0 of the slowest mode, equal to mu_a lambda_max.

        The degree-zero moment equation gives this ratio even if the beam
        does not excite the mode. In degree one without scattering it is
        1 / sqrt(3).

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> bool(np.isclose(modes.asymptotic_mean_cosine, 1 / np.sqrt(3)))
        True
        """
        k = self.leading_index
        return float(self.vectors[1, k] / self.vectors[0, k])

    def integrated_scalar(self) -> IntegratedScalar:
        """Analytic int E_0 dz over all z (m * per unit flux): beam and scattered.

        Every mode integrates to sigma_j/mu_t, so mu_a times this is 1 when the
        mode algebra is consistent. Also returns the part at z < 0.

        >>> modes = PlaneParallelModes.build(Medium(1., 0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.integrated_scalar(), [1., 0.])
        True
        """
        mut = self.medium.extinction_per_m
        total = 1 / mut + (self.source / mut) @ self.vectors[0]
        neg = self.lengths_m < 0
        ell = -self.lengths_m[neg]
        above = (self.source[neg] * ell / (1 + mut * ell)) @ self.vectors[0, neg]
        return IntegratedScalar(float(total), float(above))


def henyey_greenstein(mu: ArrayLike, g: float) -> np.ndarray:
    """Phase density (1-g^2)/(4 pi (1+g^2-2g mu)^1.5) per steradian.

    Example
    -------
    >>> float(4 * np.pi * henyey_greenstein(0., 0.))
    1.0
    """
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * np.asarray(mu, float)) ** 1.5)


def _once_scattered_downward(z, mu, extinction_per_m):
    """Downward attenuated flight integral in the relative-exponential form."""
    depth_m = np.maximum(z, 0)
    safe_mu = np.where(mu > 0, mu, 1)
    x = np.where(mu > 0, extinction_per_m * depth_m * (1 - mu) / safe_mu, 0.0)
    return (np.exp(-extinction_per_m * depth_m) * depth_m * extinction_per_m / safe_mu
            * _relative_expm1(x) / extinction_per_m)


def _once_scattered_upward(z, mu, extinction_per_m):
    """Upward path integral below and above the source plane."""
    safe_mu = np.abs(np.where(mu < 0, mu, -1))
    below = np.exp(-extinction_per_m * np.maximum(z, 0))
    above = np.exp(-extinction_per_m * np.abs(np.minimum(z, 0)) / safe_mu)
    return np.where(z >= 0, below, above) / (extinction_per_m * (1 + np.abs(mu)))


def single_scattered_radiance(depth_m: ArrayLike, mu: ArrayLike, medium: Medium) -> np.ndarray:
    """Exact once-scattered radiance of the collimated beam (sr^-1, per unit flux).

    Independent of the modes: mu_s p(mu) times the attenuated path integral,
    mu > 0, z >= 0: exp(-mu_t z) (1 - exp(-mu_t z (1-mu)/mu)) / (mu_t (1-mu));
    mu < 0: exp(-mu_t z) / (mu_t (1+|mu|)) for z >= 0 and
            exp(-mu_t |z|/|mu|) / (mu_t (1+|mu|)) for z < 0.

    The downward expression uses exp(-mu_t z) * z * mu_t / mu * E(x) / mu_t
    with x = mu_t z (1-mu)/mu and E(x) = -expm1(-x)/x. At mu=1, E(0)=1.
    Exactly horizontal directions return zero by convention.

    Example
    -------
    At z=0 and mu=-1, isotropic scattering gives mu_s/(8 pi mu_t).
    >>> field = single_scattered_radiance(depth_m=0., mu=-1., medium=Medium(1., 1., g=0., group_index=1.))
    >>> float(field[0, 0] * (16 * np.pi))
    1.0
    """
    z = _depths(depth_m)[:, None]
    mu = np.atleast_1d(np.asarray(mu, float))[None, :]
    extinction_per_m = medium.extinction_per_m
    phase_per_m_sr = henyey_greenstein(mu, medium.g) * medium.scattering_per_m
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        downward = _once_scattered_downward(z=z, mu=mu, extinction_per_m=extinction_per_m)
        upward = _once_scattered_upward(z=z, mu=mu, extinction_per_m=extinction_per_m)
    value = np.where(mu > 0, np.where(z >= 0, downward, 0.0), np.where(mu < 0, upward, 0.0))
    return value * phase_per_m_sr
