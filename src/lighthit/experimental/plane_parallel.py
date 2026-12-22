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
of Method is instead projected onto the modes. Existence of an asymptotic
radiance distribution at depth in homogeneous water: R. W. Preisendorfer,
Theoretical proof of the existence of characteristic diffuse light in natural
waters, J. Mar. Res. 18(1) (1959).

Notation
--------
======================  ==============================  ==========================================
Symbol                  Code                            Meaning
======================  ==============================  ==========================================
:math:`\mu_t`           ``extinction_per_m``            Extinction coefficient, 1/m
:math:`\mu_s`           ``scattering_per_m``            Scattering coefficient, 1/m
:math:`\mu_a`           ``absorption_per_m``            Absorption coefficient, 1/m
:math:`g`               ``medium.g``                    Henyey-Greenstein asymmetry, 1
:math:`A_k`             ``removal_per_m``               Removal rate of moment k, 1/m
:math:`\lambda_j`       ``lengths_m``                   Signed modal length, m
:math:`V`               ``vectors``                     Moment vectors, :math:`M^{-1/2}U`
:math:`\sigma_j`        ``source``                      Modal source per unit beam flux, m^-1/2
:math:`c_j(z)`          ``amplitudes``                  Modal amplitude at depth z, m^-1/2
:math:`\phi_l(z)`       ``moments``                     Scattered angular moment l, per unit flux
:math:`E_d, E_u, E_0`   ``Irradiance.downward_...``     Scattered irradiances, per unit flux
:math:`K_d`             ``diffuse_attenuation``         Diffuse attenuation of :math:`E_d`, 1/m
======================  ==============================  ==========================================

Method
------
1. Moment equations. With :math:`\phi_l(z)=\int L P_l(\mu)\,d\Omega`,
   :math:`L=\sum_l \frac{2l+1}{4\pi}\phi_l P_l` and the Henyey-Greenstein
   moments :math:`g^l`, the transport equation

   .. math::
      \mu\,\partial_z L + \mu_t L
      = \mu_s\!\int p\,L\,d\Omega' + \mu_s e^{-\mu_t z}H(z)\,p(\mu)

   (the last term is the first-collision source of the beam) projects onto
   :math:`P_k` as

   .. math::
      (k+1)\phi'_{k+1} + k\,\phi'_{k-1} + (2k+1)A_k\phi_k = (2k+1)q_k(z),
      \quad A_k=\mu_t-\mu_s g^k,\quad q_k=\mu_s g^k e^{-\mu_t z}H(z),

   for :math:`k=0..N` with :math:`\phi_{N+1}=0` (P_N closure). In matrix form
   :math:`T\phi' + M\phi = Dq`, with :math:`T` symmetric tridiagonal,
   :math:`T_{j-1,j}=j`, :math:`M=\mathrm{diag}((2k+1)A_k)` and
   :math:`D=\mathrm{diag}(2k+1)`.

2. Modes. With :math:`\phi=M^{-1/2}Uc` and
   :math:`S=M^{-1/2}TM^{-1/2}=U\,\mathrm{diag}(\lambda)\,U^T`,

   .. math::
      S_{j-1,j} = \frac{j}{\sqrt{(4j^2-1)A_{j-1}A_j}},
      \qquad V = M^{-1/2}U,

   the same tridiagonal matrix as ``stationary_modes`` (its point-source
   eigen-lengths are these :math:`\lambda`). Each mode obeys
   :math:`\lambda_j c_j' + c_j = s_j(z)`.

3. Beam source of the modes,
   :math:`s_j=\sigma_j e^{-\mu_t z}H(z)` with

   .. math::
      \sigma_j = \mu_s\sum_k U_{kj}\sqrt{\frac{2k+1}{A_k}}\,g^k,

   the projection of the collimated source onto the modes.

4. Half-range flux weights. With :math:`P_l(-\mu)=(-1)^lP_l(\mu)`,

   .. math::
      E_d = \sum_l \tfrac{2l+1}{2}\,\phi_l\int_0^1\!\mu P_l\,d\mu,
      \qquad
      E_u = \sum_l \tfrac{2l+1}{2}\,(-1)^l\phi_l\int_0^1\!\mu P_l\,d\mu,

   and :math:`E_0=\phi_0`. Dotted with :math:`V` they give one weight per mode.

5. Modal amplitudes. The bounded infinite-medium solution is explicit,

   .. math::
      \lambda>0,\ z\ge0:\quad
      c = \sigma\,\frac{e^{-\mu_t z}-e^{-z/\lambda}}{1-\mu_t\lambda}
        = \sigma\,\frac{z}{\lambda}\,e^{-a z}\,E(d z),

   with :math:`a=\min(\mu_t,1/\lambda)`, :math:`d=|\mu_t-1/\lambda|`,
   :math:`E(x)=(1-e^{-x})/x`, and :math:`c=0` for :math:`z<0`;

   .. math::
      \lambda=-l<0:\quad
      c=\frac{\sigma\,e^{-\mu_t z}}{1+\mu_t l}\ (z\ge0),\qquad
      c=\frac{\sigma\,e^{z/l}}{1+\mu_t l}\ (z<0);

   and :math:`\lambda=0` (only when :math:`N+1` is odd): :math:`c=s(z)`, a
   local term.

All terms of one mode are products of non-negative factors (expm1 form), so no
difference of nearly equal exponentials is formed; at depth one mode carries
the field and its relative precision is that of its own exponential, a few
times the double-precision epsilon 2.2e-16 of one ``exp`` evaluation (the
relative sizes of 1e-15 or less are far below the surface value). The only
sums of mixed sign are the sums over modes; ``cancellation`` reports
``sum|term| / |sum|`` so that this is measured, not assumed. A Fourier inversion
in z would instead be limited by its absolute error relative to the surface
value. Argument rounding, underflow and cancellation between modes can limit
the accuracy of a particular observable.

See ``docs/experimental.md`` for convergence and comparison with point modes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre

from ..phase_functions import required_asymmetry
from ..medium import Medium
from ..angular import check_degree


# Round-off scale for the local term at lambda = 0. See StationaryModes
# for the test separating this scale from the nonzero eigenvalues.
from .stationary_modes import ZERO_EIGENVALUE_FACTOR


#: Default degree N of the P_N closure. Odd, so that the (N+1)-sized moment
#: matrix has no lambda = 0 local term. Measured by
#: ``tests/test_plane_parallel.py::test_degree_convergence`` (``python -m pytest
#: tests/test_plane_parallel.py -k degree_convergence``): on the synthetic
#: medium, N = 127 and N = 255 agree to 2e-7 in E_d, E_u and E_0 at 3-1000 m
#: and to 1e-5 at 0.5 m, where the upward light converges slowest.
DEFAULT_DEGREE = 255


@dataclass(frozen=True)
class _EigenLengths:
    """Eigenpairs of the symmetric tridiagonal matrix S.

    Attributes
    ----------
    lengths_m : ndarray
        Signed lengths lambda_j in metres, shape (degree+1,), ascending;
        round-off zeros are set to exactly 0.
    orthogonal_vectors : ndarray
        Columns U_.j of S = U diag(lambda) U^T, shape (degree+1, degree+1).
    """
    lengths_m: np.ndarray
    orthogonal_vectors: np.ndarray


def _eigen_lengths(ell: np.ndarray, removal_per_m: np.ndarray) -> _EigenLengths:
    """Diagonalize the zero-diagonal symmetric tridiagonal S.

    The off-diagonal is S_{j-1,j} = j / sqrt((4 j^2 - 1) A_{j-1} A_j), written
    as j / sqrt(4 j^2 - 1) / sqrt(A_{j-1} A_j). Eigenvalues within
    ZERO_EIGENVALUE_FACTOR double-precision epsilons (relative to the largest)
    of zero are the lambda = 0 local term and are returned as exactly 0.

    Example
    -------
    For A_0 = 1, A_1 = 2: S_{01} = 1/sqrt(3 * 1 * 2), lambda = ±1/sqrt(6).
    >>> eigen = _eigen_lengths(np.arange(2), np.array([1., 2.]))
    >>> np.round(eigen.lengths_m * np.sqrt(6), 12)
    array([-1.,  1.])
    """
    j = ell[1:]
    off_diagonal = j / np.sqrt(4.0 * j * j - 1) / np.sqrt(removal_per_m[:-1] * removal_per_m[1:])
    lengths_m, orthogonal_vectors = eigh_tridiagonal(np.zeros(len(ell)), off_diagonal)
    is_round_off_zero = np.abs(lengths_m) <= (
        ZERO_EIGENVALUE_FACTOR * np.finfo(float).eps * np.max(np.abs(lengths_m)))
    return _EigenLengths(lengths_m=np.where(is_round_off_zero, 0.0, lengths_m),
                         orthogonal_vectors=orthogonal_vectors)


@dataclass(frozen=True)
class _HalfRangeWeights:
    """Weight per moment l of the half-range flux sums, shape (degree+1,).

    Attributes
    ----------
    downward : ndarray
        (2l+1)/2 int_0^1 mu P_l dmu, so that E_d = sum_l downward_l phi_l.
    upward : ndarray
        (-1)^l times ``downward``, so that E_u = sum_l upward_l phi_l.
    """
    downward: np.ndarray
    upward: np.ndarray


def _half_range_weights(degree: int, ell: np.ndarray) -> _HalfRangeWeights:
    r"""Weights of phi_l in the downward and upward hemispheric irradiance.

    .. math::
       E_d = 2\pi\int_0^1 \mu L\,d\mu
           = \sum_l \tfrac{2l+1}{2}\,\phi_l\int_0^1 \mu P_l\,d\mu,
       \qquad
       E_u = \sum_l \tfrac{2l+1}{2}\,(-1)^l\phi_l\int_0^1 \mu P_l\,d\mu,

    using :math:`P_l(-\mu)=(-1)^lP_l(\mu)` for the upward half.

    Returns the downward and upward weight per moment, shape (degree+1,).

    Example
    -------
    P_0 = 1 and P_1 = mu give int_0^1 mu dmu = 1/2 and int_0^1 mu^2 dmu = 1/3,
    so the weights are 1/4 and 1/2 downward, 1/4 and -1/2 upward.
    >>> weights = _half_range_weights(1, np.arange(2))
    >>> np.round(weights.downward, 12), np.round(weights.upward, 12)
    (array([0.25, 0.5 ]), array([ 0.25, -0.5 ]))
    """
    # mu P_l has degree <= N+1 and an n-point Gauss rule integrates
    # degree 2n-1 exactly. N//2 + 2 therefore suffices.
    node, weight = roots_legendre(degree // 2 + 2)
    node = (node + 1) / 2
    weight = weight / 2
    integral = _legendre(degree, node) @ (weight * node)
    downward = (2 * ell + 1) / 2 * integral
    return _HalfRangeWeights(downward=downward,
                             upward=downward * np.where(ell % 2 == 0, 1.0, -1.0))


def _legendre(degree: int, mu: ArrayLike) -> np.ndarray:
    """P_0..P_degree at mu, shape (degree+1, len(mu)), upward recurrence.

    (n+1) P_{n+1} = (2n+1) mu P_n - n P_{n-1}.

    Example
    -------
    P_2(mu) = (3 mu^2 - 1)/2 equals 1 at mu = 1 and -1/2 at mu = 0.
    >>> _legendre(2, [0., 1.])
    array([[ 1. ,  1. ],
           [ 0. ,  1. ],
           [-0.5,  1. ]])
    """
    mu = np.asarray(mu, float)
    polynomials = np.empty((degree + 1, mu.size))
    polynomials[0] = 1.0
    if degree:
        polynomials[1] = mu
    for n in range(1, degree):
        polynomials[n + 1] = ((2 * n + 1) * mu * polynomials[n] - n * polynomials[n - 1]) / (n + 1)
    return polynomials


def _depths(depth_m: ArrayLike) -> np.ndarray:
    """Depths as a finite one-dimensional float array, in metres.

    Example
    -------
    >>> _depths(2.)
    array([2.])
    """
    z = np.atleast_1d(np.asarray(depth_m, float))
    if z.ndim != 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("depth_m must be finite and one-dimensional")
    return z


def _relative_expm1(x: np.ndarray) -> np.ndarray:
    """E(x) = (1 - exp(-x)) / x for x >= 0, equal to 1 at x = 0.

    Example
    -------
    >>> _relative_expm1(np.array([0., 1.]))
    array([1.        , 0.63212056])
    """
    out = np.ones_like(x)
    np.divide(-np.expm1(-x), x, out=out, where=x > 0)
    return out


def _sum_abs_over_abs_sum(terms: np.ndarray) -> np.ndarray:
    """sum_j |t_j| / |sum_j t_j| along the last axis; NaN if all t_j vanish."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.abs(terms).sum(1) / np.abs(terms.sum(1))


@dataclass(frozen=True)
class Irradiance:
    """Hemispheric and scalar irradiance of the plane beam at depths z, per unit injected flux.

    Attributes
    ----------
    depth_m : ndarray
        Depths z in metres, shape (depth,).
    unscattered : ndarray
        Beam flux exp(-mu_t z) H(z), shape (depth,).
    downward_scattered, upward_scattered : ndarray
        E_d and E_u of the scattered field, shape (depth,).
    scalar_scattered : ndarray
        E_0 = phi_0 of the scattered field, shape (depth,).

    All irradiances are dimensionless per unit injected flux;
    ``*_scattered`` excludes the unscattered beam.
    """
    depth_m: np.ndarray
    unscattered: np.ndarray
    downward_scattered: np.ndarray
    upward_scattered: np.ndarray
    scalar_scattered: np.ndarray

    @property
    def downward(self) -> np.ndarray:
        """Downward hemispheric irradiance, including the beam.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).downward
        array([1.])
        """
        return self.downward_scattered + self.unscattered

    @property
    def upward(self) -> np.ndarray:
        """Upward hemispheric irradiance, positive for light travelling up.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).upward
        array([0.])
        """
        return self.upward_scattered

    @property
    def scalar(self) -> np.ndarray:
        """Scalar irradiance, the direction integral including the beam.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).scalar
        array([1.])
        """
        return self.scalar_scattered + self.unscattered

    @property
    def net(self) -> np.ndarray:
        """Irradiance through a horizontal plane, positive downwards.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.irradiance([0.]).net
        array([1.])
        """
        return self.downward - self.upward


@dataclass(frozen=True)
class ModeCancellation:
    """Cancellation of the mode sums, ``sum_j |c_j w_j| / |sum_j c_j w_j|``.

    Each field has shape (depth,) and is at least 1 (NaN where every term
    vanishes); a large value means the sum over modes loses digits.

    Attributes
    ----------
    downward, upward, scalar : ndarray
        Ratio for E_d, E_u and E_0 of the scattered field, with the weights
        ``downward_weights``, ``upward_weights`` and ``vectors[0]``.
    """
    downward: np.ndarray
    upward: np.ndarray
    scalar: np.ndarray


class IntegratedScalar(NamedTuple):
    """Depth integrals of E_0, in metres per unit flux.

    A named tuple so that ``total, above = modes.integrated_scalar()`` works.

    Attributes
    ----------
    total_m : float
        int E_0 dz over all z, beam included.
    above_plane_m : float
        The part of it at z < 0.
    """
    total_m: float
    above_plane_m: float


@dataclass(frozen=True)
class PlaneParallelModes:
    """Signed lengths and their moment, beam and flux projections.

    Attributes
    ----------
    medium : Medium
        Optical coefficients and Henyey-Greenstein g.
    degree : int
        Degree N of the P_N closure.
    lengths_m : ndarray
        Signed eigen-lengths lambda_j in metres, shape (modes,). Zero denotes
        a local term.
    vectors : ndarray
        Moment vectors V (phi_l per unit c_j), shape (degree + 1, modes).
    source : ndarray
        Beam projection sigma_j per unit incident flux, shape (modes,).
    downward_weights, upward_weights : ndarray
        Integral of ``|mu|`` times the modal angular basis over the corresponding
        hemisphere, shape (modes,). Irradiance is the amplitude vector dotted
        with these weights.
    """

    medium: Medium
    degree: int
    lengths_m: np.ndarray
    vectors: np.ndarray
    source: np.ndarray
    downward_weights: np.ndarray
    upward_weights: np.ndarray

    @classmethod
    def build(cls, medium: Medium, degree: int = DEFAULT_DEGREE) -> PlaneParallelModes:
        """Diagonalize S = M^-1/2 T M^-1/2 and project the beam source.

        The default (``DEFAULT_DEGREE``) is odd, so the even-sized moment
        matrix has no local mode. Convergence with degree depends on the
        optical coefficients and the depth at which the field is evaluated.

        Example
        -------
        For isotropic scattering the degree-one length is 1/sqrt(3 mu_a mu_t).
        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.), degree=1)
        >>> round(modes.leading_attenuation_per_m**2, 12)
        6.0
        """
        degree = check_degree(degree, "degree")
        if degree < 1:
            raise ValueError("degree must be at least 1")

        # 1. Moment removal.
        ell = np.arange(degree + 1)
        g = required_asymmetry(medium, "the plane-parallel solution")
        removal_per_m = medium.extinction_per_m - medium.scattering_per_m * g ** ell

        # 2. Signed lengths and moment vectors.
        eigen = _eigen_lengths(ell, removal_per_m)
        orthogonal_vectors = eigen.orthogonal_vectors
        vectors = orthogonal_vectors / np.sqrt((2 * ell + 1) * removal_per_m)[:, None]

        # 3. Projection of the incident beam.
        source = medium.scattering_per_m * (
            (np.sqrt((2 * ell + 1) / removal_per_m) * g ** ell) @ orthogonal_vectors)

        # 4. Half-range flux projections.
        weights = _half_range_weights(degree, ell)
        return cls(medium=medium, degree=degree, lengths_m=eigen.lengths_m,
                   vectors=vectors, source=source,
                   downward_weights=weights.downward @ vectors,
                   upward_weights=weights.upward @ vectors)

    # ----- modes -------------------------------------------------------
    @property
    def leading_attenuation_per_m(self) -> float:
        """K_inf = 1/lambda_max.

        Equals ``StationaryModes.leading_attenuation_per_m`` at the same
        degree, because S is the same matrix. In degree one without
        scattering, the two lengths are ±1 / (sqrt(3) * extinction_per_m).

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> bool(np.isclose(modes.leading_attenuation_per_m, np.sqrt(3)))
        True
        """
        return float(1 / np.max(self.lengths_m))

    @property
    def leading_index(self) -> int:
        """Index of the largest signed length in the sorted eigenvalues.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.leading_index
        1
        """
        return int(np.argmax(self.lengths_m))

    def amplitudes(self, depth_m: ArrayLike) -> np.ndarray:
        r"""c_j(z), shape (depth, modes); every entry is >= 0 times sigma_j.

        With a = min(mu_t, 1/lambda), d = ``|mu_t - 1/lambda|`` and
        E(x) = (1 - exp(-x))/x, a positive length gives, on z >= 0,

            c_j = sigma_j (z/lambda) exp(-a z) E(d z),

        the beam convolution; E tends to one at the repeated rate d = 0.
        A negative length lambda = -l samples the beam ahead along the ray,
        giving sigma_j exp(-mu_t z)/(1+mu_t l) on z >= 0 and
        sigma_j exp(z/l)/(1+mu_t l), a decaying exponential toward
        z = -infinity, above the entry plane. A zero length follows the beam,
        c_j = sigma_j exp(-mu_t z) H(z).

        Example
        -------
        Isotropic scattering, degree one: lambda = ±1/sqrt(6) m, mu_t = 2/m and
        sigma_j = U_0j = ±1/sqrt(2) (the sign of an eigenvector is free).
        The positive mode starts at zero; the negative mode starts at
        sigma/(1 + 2/sqrt(6)).
        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.), degree=1)
        >>> c = np.abs(modes.amplitudes([0.]))[0]
        >>> np.round(c * np.sqrt(2) * (1 + 2 / np.sqrt(6)), 12)
        array([1., 0.])
        >>> c_above = np.abs(modes.amplitudes([-1 / np.sqrt(6)]))[0]
        >>> bool(np.round(c_above[0] / c[0], 12) == round(float(np.exp(-1)), 12))
        True
        """
        z = _depths(depth_m)
        lengths_m = self.lengths_m
        mu_t = self.medium.extinction_per_m
        depth_below_plane_m = np.maximum(z, 0.0)[:, None]
        amplitudes = np.zeros((len(z), len(lengths_m)))
        positive, negative, local = lengths_m > 0, lengths_m < 0, lengths_m == 0
        if positive.any():
            amplitudes[:, positive] = _positive_length_amplitudes(
                depth_m=depth_below_plane_m, lengths_m=lengths_m[positive], mu_t=mu_t)
        if negative.any():
            amplitudes[:, negative] = _negative_length_amplitudes(
                z=z, lengths_m=lengths_m[negative], mu_t=mu_t)
        if local.any():
            beam = np.where(z >= 0, np.exp(-mu_t * depth_below_plane_m[:, 0]), 0.0)
            amplitudes[:, local] = beam[:, None]
        return amplitudes * self.source[None, :]

    def amplitude_derivatives(self, depth_m: ArrayLike,
                              amplitudes: np.ndarray | None = None) -> np.ndarray:
        """dc_j/dz, shape (depth, modes); ``amplitudes`` may pass c_j(z).

        Positive lengths obey c' = (-c + s)/lambda. Negative lengths
        above the plane give c' = c/(-lambda). Below the plane the
        negative and local terms follow the beam, giving c' = -mu_t*c.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> np.allclose(modes.amplitude_derivatives([0., 1.]), 0.)
        True
        """
        z = _depths(depth_m)
        c = self.amplitudes(z) if amplitudes is None else amplitudes
        lengths_m = self.lengths_m
        mu_t = self.medium.extinction_per_m
        derivatives = -mu_t * c
        positive, negative = lengths_m > 0, lengths_m < 0
        beam = np.where(z >= 0, np.exp(-mu_t * np.maximum(z, 0.0)), 0.0)
        derivatives[:, positive] = (
            (-c[:, positive] + np.outer(beam, self.source[positive])) / lengths_m[positive])
        above = z < 0
        if above.any() and negative.any():
            above_negative = np.ix_(above, negative)
            derivatives[above_negative] = c[above_negative] / (-lengths_m[negative])
        return derivatives

    # ----- observables -------------------------------------------------
    def unscattered(self, depth_m: ArrayLike) -> np.ndarray:
        """Beam flux exp(-mu_t z) at z >= 0 and zero above the plane.

        Example
        -------
        >>> PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1).unscattered([-1., 0.])
        array([0., 1.])
        """
        z = _depths(depth_m)
        return np.where(z >= 0, np.exp(-self.medium.extinction_per_m * np.maximum(z, 0)), 0.0)

    def moments(self, depth_m: ArrayLike) -> np.ndarray:
        """phi_l(z) = int L_scattered P_l dOmega, shape (depth, degree+1).

        Example
        -------
        Isotropic scattering, degree one: phi_0 = E_0 (scattered) at z = 0 is
        (1/2)/(1 + 2/sqrt(6)) = sqrt(6)/(2 sqrt(6) + 4), see ``amplitudes``.
        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.), degree=1)
        >>> phi = modes.moments([0.])
        >>> round(float(phi[0, 0]), 12) == round(float(np.sqrt(6) / (2 * np.sqrt(6) + 4)), 12)
        True
        """
        return self.amplitudes(depth_m) @ self.vectors.T

    def irradiance(self, depth_m: ArrayLike) -> Irradiance:
        """Project modes onto down, up and scalar irradiance per unit beam flux.

        Example
        -------
        >>> PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1).irradiance([0.]).net
        array([1.])
        """
        z = _depths(depth_m)
        c = self.amplitudes(z)
        return Irradiance(depth_m=z, unscattered=self.unscattered(z),
                          downward_scattered=c @ self.downward_weights,
                          upward_scattered=c @ self.upward_weights,
                          scalar_scattered=c @ self.vectors[0])

    def cancellation(self, depth_m: ArrayLike) -> ModeCancellation:
        """``sum|terms|/|sum|`` of the mode sums for E_d, E_u, E_0 (scattered).

        With all contributions zero the ratio is undefined.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> bool(np.isnan(modes.cancellation([0.]).scalar).all())
        True
        """
        c = self.amplitudes(depth_m)
        return ModeCancellation(
            downward=_sum_abs_over_abs_sum(c * self.downward_weights[None, :]),
            upward=_sum_abs_over_abs_sum(c * self.upward_weights[None, :]),
            scalar=_sum_abs_over_abs_sum(c * self.vectors[0][None, :]))

    def diffuse_attenuation(self, depth_m: ArrayLike) -> np.ndarray:
        """K_d(z) = -d ln E_d / dz of the total downward irradiance (beam included).

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.diffuse_attenuation([0., 1.])
        array([1., 1.])
        """
        z = _depths(depth_m)
        c = self.amplitudes(z)
        dc_dz = self.amplitude_derivatives(z, c)
        unscattered = self.unscattered(z)
        e_d = c @ self.downward_weights + unscattered
        de_d_dz = dc_dz @ self.downward_weights - self.medium.extinction_per_m * unscattered
        return -de_d_dz / e_d

    def angular_basis(self, mu: ArrayLike) -> np.ndarray:
        """r_j(mu) = sum_l (2l+1)/(4 pi) V_lj P_l(mu), shape (len(mu), modes).

        At mu = 0 only degree zero contributes to a degree-one basis.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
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

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> modes.radiance([1.], [0.])
        array([[0.]])
        """
        r = self.angular_basis(mu) if basis is None else basis
        return self.amplitudes(depth_m) @ r.T

    def asymptotic_radiance(self, mu: ArrayLike) -> np.ndarray:
        """Shape of the slowest mode, normalised to unit scalar irradiance.

        At the equator the degree-one term vanishes.

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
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

        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1)
        >>> bool(np.isclose(modes.asymptotic_mean_cosine, 1 / np.sqrt(3)))
        True
        """
        k = self.leading_index
        return float(self.vectors[1, k] / self.vectors[0, k])

    def integrated_scalar(self) -> IntegratedScalar:
        """Analytic int E_0 dz over all z (m * per unit flux): beam and scattered.

        Every mode integrates to sigma_j/mu_t, so mu_a times this is 1 when the
        mode algebra is consistent. Also returns the part at z < 0, where a
        mode with lambda = -l contributes sigma_j l/(1 + mu_t l).

        Example
        -------
        Isotropic scattering, degree one, mu_a = 1/m: the total is 1/mu_a = 1 m.
        >>> modes = PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.), degree=1)
        >>> round(modes.integrated_scalar().total_m, 12)
        1.0
        >>> np.allclose(PlaneParallelModes.build(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.), degree=1).integrated_scalar(), [1., 0.])
        True
        """
        mu_t = self.medium.extinction_per_m
        total_m = 1 / mu_t + (self.source / mu_t) @ self.vectors[0]
        negative = self.lengths_m < 0
        minus_lambda_m = -self.lengths_m[negative]
        above_plane_m = ((self.source[negative] * minus_lambda_m / (1 + mu_t * minus_lambda_m))
                         @ self.vectors[0, negative])
        return IntegratedScalar(total_m=float(total_m), above_plane_m=float(above_plane_m))


def _positive_length_amplitudes(depth_m: np.ndarray, lengths_m: np.ndarray,
                                mu_t: float) -> np.ndarray:
    """c/sigma = (z/lambda) exp(-a z) E(d z) for lambda > 0 and z >= 0.

    ``depth_m`` has shape (depth, 1) and holds max(z, 0); the result has shape
    (depth, len(lengths_m)). With a = min(mu_t, 1/lambda) and
    d = |mu_t - 1/lambda|, all factors are non-negative; E(d z) -> 1 at d = 0.
    The code multiplies by 1/lambda instead of dividing z by lambda.

    Example
    -------
    lambda = 1 m, mu_t = 1/m is the repeated rate: c/sigma = z exp(-z).
    >>> bool(_positive_length_amplitudes(np.array([[2.]]), np.array([1.]), 1.)[0, 0] == 2 * np.exp(-2))
    True
    """
    inverse_length_per_m = 1 / lengths_m
    rate_a_per_m = np.minimum(mu_t, inverse_length_per_m)
    rate_d_per_m = np.abs(mu_t - inverse_length_per_m)
    return (depth_m * inverse_length_per_m * np.exp(-rate_a_per_m * depth_m)
            * _relative_expm1(rate_d_per_m * depth_m))


def _negative_length_amplitudes(z: np.ndarray, lengths_m: np.ndarray, mu_t: float) -> np.ndarray:
    """c/sigma for lambda = -l < 0: exp(-mu_t z)/(1 + mu_t l), or exp(z/l)/(1 + mu_t l) at z < 0.

    ``z`` has shape (depth,); the result has shape (depth, len(lengths_m)).

    Example
    -------
    l = 1 m, mu_t = 1/m: 1/2 at z = 0, exp(-1)/2 at z = -1 m.
    >>> np.round(_negative_length_amplitudes(np.array([0., -1.]), np.array([-1.]), 1.)[:, 0], 12)
    array([0.5       , 0.18393972])
    """
    minus_lambda_m = -lengths_m
    amplitudes = np.outer(np.exp(-mu_t * np.maximum(z, 0.0)), 1 / (1 + mu_t * minus_lambda_m))
    above = z < 0
    if above.any():
        amplitudes[above] = np.exp(z[above, None] / minus_lambda_m) / (1 + mu_t * minus_lambda_m)
    return amplitudes


def henyey_greenstein(mu: ArrayLike, g: float) -> np.ndarray:
    """Phase density (1-g^2)/(4 pi (1+g^2-2g mu)^1.5) per steradian.

    Example
    -------
    >>> float(4 * np.pi * henyey_greenstein(0., 0.))
    1.0
    """
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * np.asarray(mu, float)) ** 1.5)


def _once_scattered_downward(z: np.ndarray, mu: np.ndarray, extinction_per_m: float) -> np.ndarray:
    """Downward attenuated flight integral in the relative-exponential form.

    For mu > 0 and z >= 0 the path integral is
    exp(-mu_t z) (1 - exp(-x)) / (mu_t (1 - mu)), x = mu_t z (1 - mu)/mu.
    Since 1 - exp(-x) = x E(x), the factor mu_t (1 - mu) cancels:

        exp(-mu_t z) (z/mu) E(x),    E(x) = (1 - exp(-x))/x.

    Example
    -------
    At mu = 1, x = 0 and E(0) = 1, so the value is z exp(-mu_t z).
    >>> bool(_once_scattered_downward(np.array([2.]), np.array([1.]), 1.)[0] == 2 * np.exp(-2))
    True
    """
    depth_m = np.maximum(z, 0)
    # The placeholder 1 only avoids a division by zero in the entries
    # (mu <= 0) that the caller discards.
    mu_down = np.where(mu > 0, mu, 1)
    x = np.where(mu > 0, extinction_per_m * depth_m * (1 - mu) / mu_down, 0.0)
    return np.exp(-extinction_per_m * depth_m) * (depth_m / mu_down) * _relative_expm1(x)


def _once_scattered_upward(z: np.ndarray, mu: np.ndarray, extinction_per_m: float) -> np.ndarray:
    """Upward path integral below and above the source plane.

    exp(-mu_t z)/(mu_t (1+|mu|)) for z >= 0 and
    exp(-mu_t |z|/|mu|)/(mu_t (1+|mu|)) for z < 0, with mu < 0.

    Example
    -------
    At z = 0 and mu = -1 the value is 1/(2 mu_t).
    >>> float(_once_scattered_upward(np.array([0.]), np.array([-1.]), 2.)[0]) == 0.25
    True
    """
    # The placeholder -1 only avoids a division by zero in the entries
    # (mu >= 0) that the caller discards.
    abs_mu = np.abs(np.where(mu < 0, mu, -1))
    below = np.exp(-extinction_per_m * np.maximum(z, 0))
    above = np.exp(-extinction_per_m * np.abs(np.minimum(z, 0)) / abs_mu)
    return np.where(z >= 0, below, above) / (extinction_per_m * (1 + np.abs(mu)))


def single_scattered_radiance(depth_m: ArrayLike, mu: ArrayLike, medium: Medium) -> np.ndarray:
    """Exact once-scattered radiance of the collimated beam (sr^-1, per unit flux).

    Independent of the modes: mu_s p(mu) times the attenuated path integral,
    mu > 0, z >= 0: exp(-mu_t z) (1 - exp(-mu_t z (1-mu)/mu)) / (mu_t (1-mu));
    mu < 0: ``exp(-mu_t z) / (mu_t (1+|mu|))`` for z >= 0 and
    ``exp(-mu_t |z|/|mu|) / (mu_t (1+|mu|))`` for z < 0.

    The downward expression is evaluated as exp(-mu_t z) (z/mu) E(x) with
    x = mu_t z (1-mu)/mu and E(x) = -expm1(-x)/x (see
    ``_once_scattered_downward``). At mu=1, E(0)=1.
    Exactly horizontal directions return zero by convention.

    Example
    -------
    At z=0 and mu=-1, isotropic scattering gives mu_s/(8 pi mu_t).
    >>> field = single_scattered_radiance(depth_m=0., mu=-1., medium=Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.))
    >>> float(field[0, 0] * (16 * np.pi))
    1.0
    """
    z = _depths(depth_m)[:, None]
    mu = np.atleast_1d(np.asarray(mu, float))[None, :]
    extinction_per_m = medium.extinction_per_m
    g = required_asymmetry(medium, "the plane-parallel solution")
    phase_per_m_sr = henyey_greenstein(mu, g) * medium.scattering_per_m
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        downward = _once_scattered_downward(z=z, mu=mu, extinction_per_m=extinction_per_m)
        upward = _once_scattered_upward(z=z, mu=mu, extinction_per_m=extinction_per_m)
    value = np.where(mu > 0, np.where(z >= 0, downward, 0.0), np.where(mu < 0, upward, 0.0))
    return value * phase_per_m_sr
