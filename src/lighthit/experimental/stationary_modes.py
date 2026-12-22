r"""Stationary :math:`P_N` eigenmodes: fluence and current of an isotropic point flash.

Why
---
An independent check of the time-integrated light of an isotropic point
flash in an infinite homogeneous medium. The angular system is truncated at
degree :math:`N` (the :math:`P_N` method), a discretisation different from
that of :mod:`lighthit.angular`. Its eigenmodes turn the fluence into a sum
of decaying exponentials, one per positive eigenvalue, so no oscillatory
radial Fourier integral is needed. The order 1 is computed separately in
coordinate space, and :func:`collision_components` splits the total into the
orders 0, 1 and :math:`\ge 2`. On the synthetic medium the degrees 128 and
256 give the same fluence to :math:`4.1\cdot10^{-9}` relative (record
``directionality`` of ``experiments/ideas/directional-om-kernel.toml``,
2026-10-16; ``tests/test_stationary_modes.py`` checks :math:`2\cdot10^{-8}`
at 11-800 m), the default 129 and 255 to :math:`3.6\cdot10^{-9}`
(:data:`DEFAULT_DEGREE`). The result is the fluence and the radial current, not a time
profile or a full angular distribution.

Notation
--------
=================================  ============================  =================================
symbol                             name in the code              meaning, unit
=================================  ============================  =================================
:math:`r`                          ``r``, ``radius_m``           distance from the flash, m
:math:`\mu_a,\ \mu_s,\ \mu_t`      ``medium``                    absorption, scattering,
                                                                 extinction, 1/m
:math:`g`                          ``g``                         mean scattering cosine
:math:`N`                          ``degree``                    highest Legendre degree kept
:math:`A_\ell`                     ``a_l``                       :math:`\mu_t - \mu_s g^\ell`, 1/m
:math:`S`                          ``off_diagonal``              symmetric moment matrix, m
:math:`\lambda_n`                  ``lengths_m``                 positive eigenvalues of
                                                                 :math:`S`, m
:math:`w_n`                        ``weights``                   :math:`U_{0n}^2`, 1
:math:`Q(r)`                       ``fluence_per_m2``            time-integrated fluence per
                                                                 emitted photon, m\ :sup:`-2`
:math:`F(r)`                       ``current_per_m2``            outward radial current per
                                                                 emitted photon, m\ :sup:`-2`
:math:`Q_k,\ F_k`                  columns of                    order :math:`k` of collisions
                                   :func:`collision_components`
=================================  ============================  =================================

For a stationary source of one photon per second the same numbers are the
fluence rate and the current density, in m\ :sup:`-2` s\ :sup:`-1`.

Method
------
Let :math:`L(\mathbf x, \hat\Omega)` be the time-integrated radiance of a
flash of one photon at the origin. In Fourier space,
:math:`\tilde L(\mathbf k) = \int L\, e^{-i\mathbf k\cdot\mathbf x}\,d^3x`,
the transport equation reads, with :math:`\mu = \hat k\cdot\hat\Omega`,

.. math::
    (\mu_t + i k\mu)\,\tilde L = \mu_s \int p\,\tilde L\,d\Omega' + \frac{1}{4\pi}.

The moments :math:`\phi_\ell = \int \tilde L P_\ell(\mu)\,d\Omega`, with
:math:`(2\ell+1)\mu P_\ell = (\ell+1)P_{\ell+1} + \ell P_{\ell-1}` and the
Henyey-Greenstein moments :math:`g^\ell`, obey

.. math::
    i k\,\big[(\ell+1)\phi_{\ell+1} + \ell\phi_{\ell-1}\big]
    + (2\ell+1) A_\ell\,\phi_\ell = \delta_{\ell 0},
    \qquad A_\ell = \mu_t - \mu_s g^\ell,

for :math:`\ell = 0..N` with :math:`\phi_{N+1} = 0` (the :math:`P_N`
closure). In matrix form :math:`(ikT + M)\phi = e_0` with :math:`T` symmetric
tridiagonal, :math:`T_{\ell-1,\ell} = \ell`, and
:math:`M = \mathrm{diag}((2\ell+1)A_\ell)`.

1. **Symmetric matrix** (:func:`symmetric_off_diagonal`):
   :math:`S = M^{-1/2} T M^{-1/2}` has a zero diagonal and

   .. math::
       S_{\ell-1,\ell} = \frac{\ell}{\sqrt{(4\ell^2 - 1)\,A_{\ell-1} A_\ell}},

   in metres. The same matrix is used by
   :mod:`lighthit.experimental.plane_parallel`.

2. **Eigenmodes** (:func:`positive_modes`): :math:`S = U\,\mathrm{diag}(\lambda)\,U^T`
   and :math:`\phi = M^{-1/2}(1 + ikS)^{-1}M^{-1/2}e_0`, so with
   :math:`M_{00} = A_0 = \mu_a`

   .. math::
       \phi_0(k) = \frac{1}{\mu_a}\sum_n \frac{U_{0n}^2}{1 + ik\lambda_n}.

   The spectrum is symmetric: with :math:`D = \mathrm{diag}((-1)^\ell)`,
   :math:`DSD = -S`, so :math:`-\lambda_n` has the eigenvector
   :math:`DU_{\cdot n}` with the same :math:`U_{0n}^2`. A pair
   :math:`\pm\lambda_n` gives :math:`2/(1 + k^2\lambda_n^2)`, and only the
   positive eigenvalues :math:`\lambda_n` with weights
   :math:`w_n = U_{0n}^2` are kept. A zero eigenvalue (an odd number of
   moments, :math:`N` even) is constant in :math:`k`: a term
   :math:`w_0\,\delta(\mathbf x)/\mu_a` at the origin, outside every
   :math:`r > 0`.

3. **Fluence** (:meth:`StationaryModes.scalar_current`): with the inverse
   transform :math:`\int e^{i\mathbf k\cdot\mathbf x}/(k^2 + \lambda^{-2})\,
   d^3k/(2\pi)^3 = e^{-r/\lambda}/(4\pi r)`,

   .. math::
       Q(r) = \sum_n Q_n(r), \qquad
       Q_n(r) = \frac{w_n\,e^{-r/\lambda_n}}{2\pi\,\mu_a\,r\,\lambda_n^2}.

4. **Current** (:meth:`StationaryModes.scalar_current`): the moment
   :math:`\ell = 0` in coordinate space is the photon balance
   :math:`\nabla\cdot\mathbf F + \mu_a Q = \delta(\mathbf x)`; outside the
   origin :math:`r^{-2}\,d(r^2 F)/dr = -\mu_a Q`. Each mode is solved by

   .. math::
       F_n(r) = \mu_a\lambda_n\Big(1 + \frac{\lambda_n}{r}\Big)\,Q_n(r):
       \qquad \frac{d}{dr}\big[r^2 F_n\big]
       = \frac{d}{dr}\Big[\frac{w_n (r + \lambda_n)\,e^{-r/\lambda_n}}{2\pi\lambda_n}\Big]
       = -\frac{w_n\, r\, e^{-r/\lambda_n}}{2\pi\lambda_n^2} = -\mu_a r^2 Q_n ;

   the homogeneous solution :math:`C/r^2` is excluded because :math:`F`
   decays like :math:`Q` as :math:`r \to \infty`. At the origin
   :math:`4\pi r^2 F \to 2\sum_n w_n = 1 - w_0`, the photons that leave it.
   At large :math:`r` the longest length :math:`\lambda_{max}` remains and
   :math:`F/Q \to \mu_a\lambda_{max}`.

5. **Order 1** (:func:`single_scalar_current`), in coordinate space; derived
   in that function.

6. **Orders** (:func:`collision_components`): the unscattered light is
   radial, :math:`Q_0 = F_0 = e^{-\mu_t r}/(4\pi r^2)`; the rest is
   :math:`Q_{\ge2} = Q - Q_0 - Q_1`, :math:`F_{\ge2} = F - F_0 - F_1`.

Limits. At :math:`N = 1` step 3 is the diffusion fluence
:math:`e^{-r/\lambda}/(4\pi D r)` with :math:`D = 1/(3(\mu_a + \mu_s(1-g)))`
and :math:`\lambda = \sqrt{D/\mu_a}`, and step 4 is Fick's law
:math:`F = -D\,dQ/dr`. Without scattering :math:`Q` and :math:`F` tend to
:math:`e^{-\mu_a r}/(4\pi r^2)` as :math:`N` grows. Convergence in :math:`N`
is slowest within a few metres of the flash; use odd :math:`N` when the
balance at the origin matters.

Sources. The :math:`P_N` eigenvalues and their approach to the discrete
eigenvalues of the transport equation: R. D. M. Garcia, C. E. Siewert, On
discrete spectrum calculations in radiative transfer, J. Quant. Spectrosc.
Radiat. Transfer 42, 385-394 (1989), Secs. 2-3. The transport continuum of
the point-source problem starts at :math:`1/\lambda = \mu_t`; a mode with
:math:`1/\lambda < \mu_t` is a discrete one (:attr:`StationaryModes.isolated_leading_mode`).
Documentation: ``docs/experimental.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad_vec
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_legendre

from ..phase_functions import required_asymmetry
from ..angular import check_degree
from ..medium import Medium

#: Factor of :math:`\epsilon \max|\lambda|` below which an eigenvalue counts
#: as zero (step 2). LAPACK returns the zero eigenvalue of an odd-size matrix
#: at :math:`0.3\,\epsilon\max|\lambda|` (:math:`N = 128`) and
#: :math:`0.12\,\epsilon\max|\lambda|` (:math:`N = 256`), the smallest
#: nonzero one at :math:`2\cdot10^{13}\,\epsilon\max|\lambda|` or more
#: (synthetic medium, :math:`N = 127, 128, 255, 256`); every factor between
#: gives the same modes (``tests/test_stationary_modes.py``,
#: ``test_zero_eigenvalue_is_separated``). The value 100 itself is not
#: derived.
ZERO_EIGENVALUE_FACTOR = 100
#: Default :math:`N` of :meth:`StationaryModes.build`. Odd, so that the
#: number of moments is even and there is no zero mode: an even :math:`N`
#: keeps a term :math:`w_0\,\delta(\mathbf x)/\mu_a` at the origin, and
#: :math:`4\pi r^2 F \to 1 - w_0` there, with :math:`w_0 = 0.94\,\%` at
#: :math:`N = 128` on the synthetic medium; at :math:`N = 129` the limit is 1 to
#: :math:`10^{-14}` (``test_default_degree_keeps_every_photon_off_the_origin``).
#: At 11-800 m, :math:`N = 129` and :math:`N = 255` give the same fluence to
#: :math:`3.6\cdot10^{-9}` and current to :math:`7\cdot10^{-11}` relative,
#: 128 against 256 to :math:`4.1\cdot10^{-9}` and :math:`9.5\cdot10^{-11}`
#: (both measured with :meth:`StationaryModes.scalar_current`).
DEFAULT_DEGREE = 129
#: Relative margin below :math:`\mu_t` of :attr:`StationaryModes.isolated_leading_mode`,
#: so that an eigenvalue at the edge of the continuum within round-off is not
#: called isolated. The value is not derived.
CONTINUUM_EDGE_MARGIN = 1e-10
#: Upper limit of the excess path :math:`\varepsilon` in units of
#: :math:`1/\mu_t` (step 5). The integrand carries the factor
#: :math:`e^{-\mu_t\varepsilon}`, :math:`e^{-40} = 4.2\cdot10^{-18}` at the
#: cut, below double precision; the limit 80 gives the same :math:`Q_1` and
#: :math:`F_1` to the bit at 1-400 m on the synthetic medium
#: (``tests/test_stationary_modes.py``, ``test_first_order_quadrature_is_converged``).
EXCESS_PATH_CUT = 40
#: Fewest Gauss-Legendre nodes in :math:`y` accepted by
#: :func:`single_scalar_current`. A guard against a nearly empty rule; the
#: value is not derived.
MIN_ANGULAR_ORDER = 4
#: Absolute and relative tolerance and the subinterval limit of
#: ``scipy.integrate.quad_vec`` over :math:`\varepsilon` (step 5). With them
#: the integral differs from that with ``epsabs = 0``, ``epsrel = 1e-13`` by
#: at most :math:`1.6\cdot10^{-12}` relative at 1-400 m on the synthetic
#: medium (``tests/test_stationary_modes.py``,
#: ``test_first_order_quadrature_is_converged``).
EXCESS_PATH_ABSOLUTE_TOLERANCE = 1e-13
EXCESS_PATH_RELATIVE_TOLERANCE = 2e-10
EXCESS_PATH_SUBINTERVALS = 1000


class FluenceAndCurrent(NamedTuple):
    r"""Fluence :math:`Q` and outward radial current :math:`F` per emitted photon.

    Unpacks as ``fluence, current = ...``.

    Attributes
    ----------
    fluence_per_m2 : float or array
        :math:`Q`, m\ :sup:`-2`.
    current_per_m2 : float or array
        :math:`F`, m\ :sup:`-2`; :math:`F/Q` is the mean cosine of the light
        to the outward radius.
    """
    fluence_per_m2: float | np.ndarray
    current_per_m2: float | np.ndarray


# ---------------------------------------------------------------------------
# Steps 1-2: the matrix and its modes
# ---------------------------------------------------------------------------

def symmetric_off_diagonal(medium: Medium, degree: int) -> np.ndarray:
    r"""The off-diagonal :math:`S_{\ell-1,\ell} = \ell/\sqrt{(4\ell^2-1)A_{\ell-1}A_\ell}` of the moment matrix (step 1).

    Parameters
    ----------
    medium : Medium
        :math:`\mu_t`, :math:`\mu_s`, :math:`g`.
    degree : int
        :math:`N \ge 1`.

    Returns
    -------
    (N,) array
        :math:`S_{\ell-1,\ell}` for :math:`\ell = 1..N`, m.

    Example
    -------
    At :math:`N = 1`, :math:`A_0 = \mu_a = 0.1` and
    :math:`A_1 = \mu_t - \mu_s g = 0.4`, so
    :math:`S_{01} = 1/\sqrt{3 \cdot 0.04} = 1/\sqrt{0.12} = 2.886751` m:

    >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
    >>> symmetric_off_diagonal(medium, 1).round(6)
    array([2.886751])
    """
    ell = np.arange(degree + 1)
    g = required_asymmetry(medium, "the stationary modes")
    a_l = medium.extinction_per_m - medium.scattering_per_m * g ** ell
    j = np.arange(1, degree + 1)
    return (j / np.sqrt(4 * j * j - 1)
            / np.sqrt(a_l[:-1] * a_l[1:]))


def positive_modes(off_diagonal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""The positive eigenvalues :math:`\lambda_n` of :math:`S` and their weights :math:`w_n = U_{0n}^2` (step 2).

    The eigenvalues come in pairs :math:`\pm\lambda_n` with equal
    :math:`U_{0n}^2`; the pair is counted once by the factor 2 of step 3.
    A zero eigenvalue (below ``ZERO_EIGENVALUE_FACTOR`` times
    :math:`\epsilon\max|\lambda|`) is a term at the origin and is dropped.

    Parameters
    ----------
    off_diagonal : (N,) array
        :func:`symmetric_off_diagonal`, m.

    Returns
    -------
    lengths_m : (K,) array
        :math:`\lambda_n > 0`, ascending, m.
    weights : (K,) array
        :math:`w_n`.

    Example
    -------
    The matrix :math:`\begin{pmatrix}0 & 2\\ 2 & 0\end{pmatrix}` has the
    eigenvalues :math:`\pm 2` with :math:`U_{0n}^2 = 1/2`:

    >>> lengths_m, weights = positive_modes(np.array([2.0]))
    >>> lengths_m.tolist(), weights.round(12).tolist()
    ([2.0], [0.5])
    """
    length, vectors = eigh_tridiagonal(np.zeros(len(off_diagonal) + 1), off_diagonal)
    keep = length > ZERO_EIGENVALUE_FACTOR * np.finfo(float).eps * np.max(np.abs(length))
    return length[keep], vectors[0, keep]**2


@dataclass(frozen=True)
class StationaryModes:
    r"""The positive :math:`P_N` eigenmodes of a medium.

    Attributes
    ----------
    medium : Medium
        The medium.
    degree : int
        :math:`N`, the highest Legendre degree kept.
    lengths_m : (K,) array
        :math:`\lambda_n > 0`, ascending, m.
    weights : (K,) array
        :math:`w_n = U_{0n}^2`; :math:`2\sum_n w_n = 1 - w_0`.
    build_seconds : float
        Time of :meth:`build`, s (metadata, not physics).
    """
    medium: Medium
    degree: int
    lengths_m: np.ndarray
    weights: np.ndarray
    build_seconds: float

    @classmethod
    def build(cls, medium: Medium, degree: int = DEFAULT_DEGREE) -> StationaryModes:
        r"""Diagonalise :math:`S = M^{-1/2} T M^{-1/2}`, :math:`A_\ell = \mu_t - \mu_s g^\ell` (steps 1-2).

        Parameters
        ----------
        medium : Medium
        degree : int
            :math:`N \ge 1`. The default :data:`DEFAULT_DEGREE` = 129 is odd,
            so no photons stay in a zero mode at the origin, and agrees with
            255 to :math:`3.6\cdot10^{-9}` in the fluence on the synthetic
            medium.

        Returns
        -------
        StationaryModes

        Example
        -------
        At :math:`N = 1` the one mode is the diffusion length
        :math:`\lambda = 1/\sqrt{3\mu_a(\mu_a + \mu_s(1-g))}`; for
        :math:`\mu_a = 0.1`, :math:`\mu_s = 0.5`, :math:`g = 0.4` it is
        :math:`1/\sqrt{0.12} = 2.886751` m, with :math:`w = 1/2`:

        >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
        >>> modes = StationaryModes.build(medium, 1)
        >>> modes.lengths_m.round(6).tolist(), modes.weights.round(12).tolist()
        ([2.886751], [0.5])
        """
        degree = check_degree(degree, "degree")
        if degree < 1:
            raise ValueError("degree must be at least 1")
        start = perf_counter()
        lengths_m, weights = positive_modes(symmetric_off_diagonal(medium, degree))
        return cls(medium=medium, degree=degree, lengths_m=lengths_m, weights=weights,
                   build_seconds=perf_counter() - start)

    # -----------------------------------------------------------------------
    # Steps 3-4: fluence and current
    # -----------------------------------------------------------------------

    def scalar_current(self, radii_m: ArrayLike, *, leading_only: bool = False) -> FluenceAndCurrent:
        r"""Fluence :math:`Q(r)` and outward radial current :math:`F(r)` of the flash (steps 3-4).

        .. math::
            Q(r) = \sum_n \frac{w_n\,e^{-r/\lambda_n}}{2\pi\,\mu_a\,r\,\lambda_n^2},
            \qquad
            F(r) = \sum_n \mu_a\lambda_n\Big(1 + \frac{\lambda_n}{r}\Big)\,Q_n(r),

        derived in the module docstring; :math:`F` solves the photon balance
        :math:`r^{-2}\,d(r^2F)/dr = -\mu_a Q`.

        Parameters
        ----------
        radii_m : array_like
            :math:`r > 0`, finite, one-dimensional, m.
        leading_only : bool
            Keep only the longest length :math:`\lambda_{max}`, the
            asymptotic term; it is not the scattered light.

        Returns
        -------
        FluenceAndCurrent
            Arrays of shape (R,), m\ :sup:`-2` per emitted photon.

        Example
        -------
        At :math:`N = 1` these are the diffusion fluence
        :math:`e^{-r/\lambda}/(4\pi D r)` with
        :math:`D = 1/(3(\mu_a + \mu_s(1-g))) = 1/1.2` m and Fick's current
        :math:`D(1/\lambda + 1/r)\,Q`:

        >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
        >>> fluence, current = StationaryModes.build(medium, 1).scalar_current([2.0])
        >>> diffusion, length = 1 / 1.2, 1 / np.sqrt(0.12)
        >>> exact = np.exp(-2.0 / length) / (4 * np.pi * diffusion * 2.0)
        >>> bool(np.isclose(fluence[0], exact)), bool(np.isclose(current[0], diffusion * (1 / length + 0.5) * exact))
        (True, True)
        """
        r = checked_radii(radii_m)
        length = self.lengths_m[-1:] if leading_only else self.lengths_m
        weight = self.weights[-1:] if leading_only else self.weights
        # Q_n = w_n exp(-r/lambda_n) / (2 pi mu_a r lambda_n^2)
        terms = (weight / length**2)[None, :] * np.exp(-r[:, None] / length)
        terms /= 2 * np.pi * self.medium.absorption_per_m * r[:, None]
        fluence = terms.sum(axis=1)
        # F = sum_n mu_a lambda_n (1 + lambda_n / r) Q_n
        current = (terms * (self.medium.absorption_per_m * length)[None, :]
                   * (1 + length[None, :] / r[:, None])).sum(axis=1)
        return FluenceAndCurrent(fluence_per_m2=fluence, current_per_m2=current)

    @property
    def leading_attenuation_per_m(self) -> float:
        r"""The slowest decay :math:`1/\lambda_{max}` of the fluence at large :math:`r`, 1/m.

        Example
        -------
        >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
        >>> round(StationaryModes.build(medium, 1).leading_attenuation_per_m ** 2, 12)
        0.12
        """
        return float(1 / self.lengths_m[-1])

    @property
    def leading_mean_cosine(self) -> float:
        r"""The large-:math:`r` limit of :math:`F/Q`, :math:`\mu_a\lambda_{max}` (step 4).

        Example
        -------
        At :math:`N = 1`, :math:`\mu_a\lambda = 0.1/\sqrt{0.12} = 0.288675`:

        >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
        >>> round(StationaryModes.build(medium, 1).leading_mean_cosine, 6)
        0.288675
        """
        return self.medium.absorption_per_m / self.leading_attenuation_per_m

    @property
    def isolated_leading_mode(self) -> bool:
        r"""Whether :math:`1/\lambda_{max}` lies below the transport continuum, :math:`1/\lambda_{max} < \mu_t`.

        The continuum of the point-source problem starts at
        :math:`1/\lambda = \mu_t`, the decay of the unscattered light; a mode
        below it is a discrete one. At finite :math:`N` this is a necessary,
        not sufficient, indicator of an isolated pole of the
        :math:`N \to \infty` limit. ``CONTINUUM_EDGE_MARGIN`` keeps a value
        at the edge within round-off out.

        Example
        -------
        The diffusion mode above decays at :math:`0.346` per m, slower than
        :math:`\mu_t = 0.6` per m:

        >>> medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
        >>> StationaryModes.build(medium, 1).isolated_leading_mode
        True
        """
        return self.leading_attenuation_per_m < self.medium.extinction_per_m * (1 - CONTINUUM_EDGE_MARGIN)


# ---------------------------------------------------------------------------
# Step 5: order 1 in coordinate space
# ---------------------------------------------------------------------------

def single_scalar_current(radius_m: float, medium: Medium, angular_order: int = 96) -> FluenceAndCurrent:
    r"""Fluence :math:`Q_1` and radial current :math:`F_1` of the once-scattered light of the flash (step 5).

    Independent of :mod:`lighthit.cache`, :mod:`lighthit.angular` and of
    any Fourier inversion. A photon flies :math:`a` to the scattering point
    :math:`\mathbf x` and :math:`b` from it to the receiver at distance
    :math:`r`:

    .. math::
        Q_1(r) = \int d^3x\;\frac{e^{-\mu_t a}}{4\pi a^2}\;\mu_s\,p(\cos\theta_s)\;
                 \frac{e^{-\mu_t b}}{b^2},
        \qquad p(\cos\theta_s) = \frac{1 - g^2}{4\pi(1 + g^2 - 2g\cos\theta_s)^{3/2}}

    (Henyey-Greenstein per steradian). Prolate coordinates about the flash
    and the receiver, :math:`S = a + b \ge r`, :math:`D = a - b = S\tanh y`,
    azimuth :math:`\varphi`, have
    :math:`d^3x = (S^2 - D^2)\,dS\,dD\,d\varphi/(8r)` and :math:`ab = (S^2 - D^2)/4`,
    so :math:`d^3x/(a^2b^2) = dS\,dD\,d\varphi/(2rab)` and
    :math:`dD/(S^2 - D^2) = dy/S`. The law of cosines gives the scattering
    cosine, even in :math:`y`,

    .. math::
        \cos\theta_s = \frac{r^2 - a^2 - b^2}{2ab} = 1 - 2\delta\cosh^2 y,
        \qquad \delta = 1 - \frac{r^2}{S^2} = \frac{\varepsilon(2r + \varepsilon)}{S^2},

    with the excess path :math:`\varepsilon = S - r`. Integrating
    :math:`\varphi` and folding :math:`y \to -y`:

    .. math::
        Q_1(r) = e^{-\mu_t r}\int_0^\infty d\varepsilon\;
                 \frac{2\mu_s\,e^{-\mu_t\varepsilon}}{rS}\int_0^{y_{max}} p\,dy,
        \qquad y_{max} = \operatorname{atanh}\frac{r}{S} = \tfrac12\ln\!\Big(1 + \frac{2r}{\varepsilon}\Big).

    :math:`F_1` has in addition the cosine of the arrival direction to
    :math:`\hat r`, :math:`(r^2 - SD)/(r(S - D))`; its mean over
    :math:`\pm y` is :math:`(S/r)(1 - \delta\cosh^2 y)`.

    The inner integral uses Gauss-Legendre on :math:`[0, 1]`,
    :math:`y = y_{max}t`, so it is :math:`y_{max}\sum_i w_i p(y_{max}t_i)`;
    the outer one ``quad_vec`` up to ``EXCESS_PATH_CUT``:math:`/\mu_t`.

    Parameters
    ----------
    radius_m : float
        :math:`r > 0`, m.
    medium : Medium
    angular_order : int
        Gauss-Legendre nodes in :math:`y`, at least ``MIN_ANGULAR_ORDER``.
        96 and 48 agree to :math:`10^{-15}` relative on the synthetic medium
        (``tests/test_stationary_modes.py``, ``test_first_order_quadrature_is_converged``).

    Returns
    -------
    FluenceAndCurrent
        Floats, m\ :sup:`-2` per emitted photon; zero without scattering.

    Example
    -------
    Without scattering there is no order 1:

    >>> single_scalar_current(10.0, Medium(absorption_per_m=0.04, scattering_per_m=0.0, g=0.7,
    ...                                    group_index=1.35))
    FluenceAndCurrent(fluence_per_m2=0.0, current_per_m2=0.0)
    """
    r = float(radius_m)
    if not np.isfinite(r) or r <= 0:
        raise ValueError("radius_m must be finite and positive")
    angular_order = check_degree(angular_order, "angular_order")
    if angular_order < MIN_ANGULAR_ORDER:
        raise ValueError(f"angular_order must be at least {MIN_ANGULAR_ORDER}")
    if medium.scattering_per_m == 0:
        return FluenceAndCurrent(fluence_per_m2=0.0, current_per_m2=0.0)
    node, weight = gauss_legendre_unit_interval(angular_order)
    mu_t = medium.extinction_per_m
    mu_s = medium.scattering_per_m
    g = required_asymmetry(medium, "the stationary modes")

    def integrand(excess):
        S = r + excess
        y_max = 0.5 * np.log1p(2 * r / excess)
        delta = excess * (2 * r + excess) / S**2
        # z = delta cosh^2 y at the nodes y = y_max t
        z = delta * np.cosh(y_max * node)**2
        cos_scatter = np.clip(1 - 2 * z, -1, 1)
        phase_per_sr = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * cos_scatter)**1.5)
        mu_arrival = S / r * (1 - z)
        common = 2 * mu_s * np.exp(-mu_t * excess) * y_max / (r * S)
        return common * np.array([weight @ phase_per_sr, weight @ (phase_per_sr * mu_arrival)])

    value, _ = quad_vec(integrand, 0, EXCESS_PATH_CUT / mu_t,
                        epsabs=EXCESS_PATH_ABSOLUTE_TOLERANCE,
                        epsrel=EXCESS_PATH_RELATIVE_TOLERANCE, limit=EXCESS_PATH_SUBINTERVALS)
    fluence, current = value * np.exp(-mu_t * r)
    return FluenceAndCurrent(fluence_per_m2=float(fluence), current_per_m2=float(current))


def gauss_legendre_unit_interval(order: int) -> tuple[np.ndarray, np.ndarray]:
    r"""Gauss-Legendre nodes and weights on :math:`[0, 1]`: :math:`t = (x + 1)/2`, :math:`w \to w/2`.

    Parameters
    ----------
    order : int
        Number of nodes.

    Returns
    -------
    node, weight : (order,) arrays

    Example
    -------
    Two nodes integrate :math:`t^3` exactly, :math:`1/4`:

    >>> node, weight = gauss_legendre_unit_interval(2)
    >>> round(float(weight @ node**3), 15)
    0.25
    """
    node, weight = roots_legendre(order)
    return (node + 1) / 2, weight / 2


# ---------------------------------------------------------------------------
# Step 6: orders 0, 1 and >= 2
# ---------------------------------------------------------------------------

def collision_components(radii_m: ArrayLike, modes: StationaryModes) -> FluenceAndCurrent:
    r"""Fluence and current split into the orders 0, 1 and :math:`\ge 2` (step 6).

    .. math::
        Q_0 = F_0 = \frac{e^{-\mu_t r}}{4\pi r^2}, \qquad
        Q_{\ge2} = Q - Q_0 - Q_1, \qquad F_{\ge2} = F - F_0 - F_1,

    :math:`F_0 = Q_0` because the unscattered light is radial; :math:`Q_1`,
    :math:`F_1` from :func:`single_scalar_current`. The order
    :math:`\ge 2` is a difference: where it is a small residual of the
    total, check it against a larger :math:`N` and a method that does not
    subtract before using it.

    Parameters
    ----------
    radii_m : array_like
        :math:`r > 0`, m.
    modes : StationaryModes

    Returns
    -------
    FluenceAndCurrent
        Arrays of shape (R, 3), columns the orders 0, 1, :math:`\ge 2`,
        m\ :sup:`-2` per emitted photon.

    Example
    -------
    Without scattering only the order 0 is left; the :math:`P_N` sum at
    :math:`N = 512` gives it to :math:`10^{-7}`:

    >>> medium = Medium(absorption_per_m=0.04, scattering_per_m=0.0, g=0.7, group_index=1.35)
    >>> fluence, current = collision_components([20.0], StationaryModes.build(medium, 512))
    >>> (fluence[0] / (np.exp(-0.8) / (4 * np.pi * 400))).round(6).tolist()
    [1.0, 0.0, 0.0]
    """
    r = np.atleast_1d(np.asarray(radii_m, float))
    total_fluence, total_current = modes.scalar_current(r)
    order0 = np.exp(-modes.medium.extinction_per_m * r) / (4 * np.pi * r * r)
    order1 = np.array([single_scalar_current(radius, modes.medium) for radius in r])
    fluence = np.column_stack([order0, order1[:, 0], total_fluence - order0 - order1[:, 0]])
    current = np.column_stack([order0, order1[:, 1], total_current - order0 - order1[:, 1]])
    return FluenceAndCurrent(fluence_per_m2=fluence, current_per_m2=current)


def checked_radii(radii_m: ArrayLike) -> np.ndarray:
    """Radii as a one-dimensional array, refused unless finite and positive.

    Parameters
    ----------
    radii_m : array_like
        m.

    Returns
    -------
    (R,) array

    Example
    -------
    >>> checked_radii(2.0).tolist()
    [2.0]
    """
    r = np.atleast_1d(np.asarray(radii_m, float))
    if r.ndim != 1 or not len(r) or not np.isfinite(r).all() or np.any(r <= 0):
        raise ValueError("radii_m must be finite, positive and one-dimensional")
    return r
