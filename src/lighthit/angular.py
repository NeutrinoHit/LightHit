r"""The angular system of the radiative transfer equation in frequency and k-space.

Why
---
The light scattered two and more times is the solution of the radiative
transfer equation (RTE). In frequency and in the spatial Fourier variable
:math:`\mathbf k` the RTE of a point source in an infinite homogeneous medium
becomes, for every :math:`(\omega, k)`, a tridiagonal linear system in the
Legendre degree :math:`\ell` of the photon direction. This module builds and
solves that system. One frequency of the default point solver
(:class:`lighthit.green.SolverSettings`: 1200 nodes in :math:`k`,
:math:`L = 96`, :math:`J = 160`) takes about 13 ms with the NumPy backend
(``PYTHONPATH=src python scripts/time_green_kernels.py``, on a loaded 14-core
Mac, 2026-12-12).
The point solver (:mod:`lighthit.green`) and the tables of the routes
(:mod:`lighthit.directional`, :mod:`lighthit.receiver_vertex`) are built on it.

Notation
--------
===========================  ==========================  =========================
symbol                       name in the code            unit
===========================  ==========================  =========================
:math:`\omega`               ``omega_per_ns``            rad/ns
:math:`k`                    ``k_per_m``                 1/m
:math:`\mu_a,\mu_s,\mu_t`    absorption, scattering,     1/m
                             extinction of ``medium``
:math:`g`                    ``medium.g``                1
:math:`v`                    ``medium.speed_m_per_ns``   m/ns
:math:`d_0`                  ``d0_per_m``                1/m (complex)
:math:`\mu`                  cosine between photon       1
                             and :math:`\hat k`
:math:`p_\ell(\mu)`          normalised Legendre         1
                             polynomial
:math:`b_\ell`               ``free.moments``            m (complex)
:math:`R_\ell`               ``free.ratios``             1 (complex)
:math:`z`                    ``z``                       1 (complex)
:math:`\rho,\ \eta`          ``rho``, ``eta``            1
:math:`\gamma_\ell`          ``gamma``                   1/m
:math:`a_{\ell m}`           ``coupling``                1
:math:`L`                    ``scattering_degree``       truncation of
                                                         :math:`\gamma_\ell`
:math:`J`                    ``output_degree``           highest returned
                                                         :math:`\ell`
:math:`N`                    ``degree``, the largest     highest computed
                             of :math:`L` and :math:`J`  :math:`\ell`
:math:`h_\ell`               ``AngularOrders`` fields    m (complex)
===========================  ==========================  =========================

Method
------
1. **RTE in frequency and k-space.** The radiance :math:`u(\mathbf x,\hat s,t)`
   of one photon emitted at the origin at :math:`t = 0` in the direction
   :math:`\hat s_0` obeys

   .. math::
       \Big(\frac{1}{v}\partial_t + \hat s\cdot\nabla + \mu_t\Big) u
       = \mu_s \int p(\hat s\cdot\hat s')\, u(\hat s')\, d\Omega'
       + \delta(\mathbf x)\,\delta(t)\,\delta(\hat s - \hat s_0),

   with the Henyey-Greenstein phase function :math:`p` (:mod:`lighthit.medium`).
   With :math:`U(\omega) = \int u(t)\, e^{+i\omega t} dt` and
   :math:`u(\mathbf x) = \int \frac{d^3k}{(2\pi)^3} e^{i\mathbf k\cdot\mathbf x}
   \tilde u(\mathbf k)` the derivatives become numbers,
   :math:`\partial_t \to -i\omega`, :math:`\hat s\cdot\nabla \to i k\mu`, and

   .. math::
       (d_0 + i k\mu)\,\tilde u = \mu_s \int p\, \tilde u\, d\Omega'
       + \delta(\hat s - \hat s_0),
       \qquad d_0 = \mu_t - \frac{i\omega}{v}
       \quad (:func:`complex_extinction`).

2. **The scalar detector and reciprocity.** A point detector that counts every
   photon whatever its direction measures the fluence
   :math:`\tilde\Phi = \int \tilde u\, d\Omega`. The operator
   :math:`A = d_0 + ik\mu - \mu_s P` is complex symmetric (multiplication by
   :math:`\mu` and the kernel :math:`p(\hat s\cdot\hat s')` are symmetric), so
   :math:`\tilde\Phi(\mathbf k, \hat s_0) = \langle 1, A^{-1}\delta_{\hat s_0}\rangle
   = w(\mu_0)` with :math:`A w = 1` and :math:`\mu_0 = \hat s_0\cdot\hat k`.
   The source of :math:`w` is uniform, so :math:`w` has no azimuth about
   :math:`\hat k` (:math:`m = 0`) and is expanded in the orthonormal Legendre
   polynomials :math:`p_\ell = \sqrt{(2\ell+1)/2}\,P_\ell`,
   :math:`w = \sum_\ell h_\ell\, p_\ell(\mu)`.
3. **The tridiagonal system.** HG scattering is diagonal,
   :math:`\int p\, p_\ell\, d\Omega' = g^\ell p_\ell`, and Bonnet's recurrence
   gives :math:`\mu p_\ell = a_{\ell+1} p_{\ell+1} + a_\ell p_{\ell-1}`,
   :math:`a_\ell = \ell/\sqrt{4\ell^2 - 1}`. Then

   .. math::
       (d_0 - \gamma_\ell)\, h_\ell + i k\,(a_\ell h_{\ell-1} + a_{\ell+1} h_{\ell+1})
       = f_\ell, \qquad \gamma_\ell = \mu_s g^\ell\ (\ell \le L),
       \quad \gamma_\ell = 0\ (\ell > L)

   (:func:`scattering_eigenvalues`). The source :math:`1 = \sqrt2\, p_0`
   gives :math:`f_\ell = \sqrt2\,\delta_{\ell 0}`.
4. **Free moments** (:func:`free_moments_and_ratios`): without scattering
   :math:`w = 1/(d_0 + ik\mu)` and

   .. math::
       b_\ell = \int_{-1}^{1} \frac{p_\ell(\mu)\, d\mu}{d_0 + ik\mu},
       \qquad b_0 = \sqrt2\,\frac{\arctan(k/d_0)}{k}.

   With :math:`z = i d_0/k` and :math:`F_\ell = \int P_\ell/(d_0 + ik\mu)\,d\mu`,
   Bonnet's recurrence gives
   :math:`(\ell+1) F_{\ell+1} = (2\ell+1)\, z F_\ell - \ell F_{\ell-1}`,
   :math:`F_1 = z F_0 + 2/(ik)`. :math:`F_\ell` is the solution of this
   recurrence that decays with :math:`\ell` (minimal) as
   :math:`\rho^\ell`, :math:`\rho = 1/(z + \sqrt{z-1}\sqrt{z+1})`,
   :math:`|\rho| < 1` (:func:`minimal_solution_decay`).
5. **Exact tail closure** (:func:`solve_tail_system`): above :math:`L` the
   system is the free recurrence with zero right-hand side, so
   :math:`h_{\ell+1} = R_\ell h_\ell` with the free ratios
   :math:`R_\ell = b_{\ell+1}/b_\ell`. Row :math:`L` then closes with the extra
   diagonal term :math:`ik\,a_{L+1} R_L`, the exact Schur complement of all
   degrees above :math:`L`. The streaming is not truncated; only the
   scattering is. The degrees :math:`L < \ell \le J` are
   :math:`h_\ell = h_L \prod R` (:func:`extend_above_truncation`).
6. **Orders of scattering** (:func:`angular_components`): the free solution
   is :math:`b`; one scattering :math:`h^{(1)}` solves the free system with
   :math:`f = \gamma b`; two and more :math:`h^{(\ge 2)}` solve the full
   system with :math:`f = \gamma h^{(1)}`. Each order has its own right-hand
   side, so no nearly equal fields are subtracted.
7. **Azimuthal blocks** (:func:`resolvent_rows`): an OM with an angular
   acceptance needs the blocks :math:`m \ne 0`. In the frame of
   :math:`\hat k` each :math:`m` is a separate system with
   :math:`a_{\ell m} = \sqrt{(\ell^2 - m^2)/(4\ell^2-1)}`, :math:`\ell \ge |m|`
   (:func:`coupling_coefficients`), closed by the free ratios
   :math:`R^{(m)}_\ell` (:func:`free_tail_ratios_m`).

The time and space inversion of :math:`h_\ell` is in :mod:`lighthit.green` and
:mod:`lighthit.readout`. Derivations and figures: ``docs/green-function.md``.

Approximations: infinite homogeneous medium; HG scattering truncated at
degree :math:`L` (the free streaming is exact to every degree).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre, roots_legendre

if TYPE_CHECKING:
    from .medium import Medium


#: The forward recurrence of step 4 is used where :math:`\eta\,(N+3) <` this.
#: The rounding error of a forward run grows against the minimal solution as
#: :math:`|\rho|^{-2\ell} = e^{2\eta\ell}`, so up to degree :math:`N+1` it is
#: amplified by less than :math:`e^{6} \approx 400`.
FORWARD_DECAY_LIMIT = 3

#: Smallest number of extra degrees above :math:`N + 1` at which the backward
#: (Miller) recurrence starts. It keeps the start away from the stored degrees
#: when :math:`\eta` is large, where :data:`MILLER_DAMPING` alone would give a
#: start right above them; the extra degrees cost nothing measurable.
MILLER_MIN_EXTRA = 32

#: The backward recurrence starts :math:`\lceil 28/\eta\rceil` degrees above
#: :math:`N + 1`. The error of its starting ratio is damped as
#: :math:`|\rho|^{2(\mathrm{start}-\ell)}`, i.e. by at least
#: :math:`e^{-56} \approx 5\times10^{-25}` at the stored degrees.
MILLER_DAMPING = 28

#: Deepest start of :func:`tail_ratios_continued_fraction` when no depth is given.
CONTINUED_FRACTION_DEPTH_CAP = 200000

#: Lower bound on :math:`\eta` and on the magnitudes compared in
#: :func:`raise_azimuthal_order`; it only avoids a division by zero.
TINY = 1e-300

#: Relative size of the raising denominator :math:`v^{(m)}_\ell` below which
#: :func:`free_tail_ratios_m` recomputes a node by the continued fraction.
RAISING_GUARD = 1e-6


class MinimalSolution(NamedTuple):
    r"""Decay of the minimal solution of the free recurrence (step 4).

    Attributes
    ----------
    rho : complex array
        :math:`\rho`, :math:`|\rho| < 1`.
    eta : float array
        :math:`\eta = -\ln|\rho|`.
    """
    rho: np.ndarray
    eta: np.ndarray


class FreeRecurrence(NamedTuple):
    r"""Start of the free recurrences of step 4 (:func:`free_recurrence`).

    Attributes
    ----------
    moments, ratios : (K, N + 1) complex arrays
        Fortran-ordered and zero, except :math:`b_0 = \sqrt2/d_0` at
        :math:`k = 0`.
    positive : (K,) bool array
        The nodes with :math:`k > 0`, which need the recurrences.
    k_per_m : (K',) array
        Their wave numbers, 1/m.
    z, rho : (K',) complex arrays
        :math:`z = i d_0/k` and :math:`\rho` of :func:`minimal_solution_decay`.
    eta : (K',) array
        :math:`\eta = -\ln|\rho|`.
    f0 : (K',) complex array
        :math:`F_0 = 2\arctan(k/d_0)/k`, m.
    """
    moments: np.ndarray
    ratios: np.ndarray
    positive: np.ndarray
    k_per_m: np.ndarray
    z: np.ndarray
    rho: np.ndarray
    eta: np.ndarray
    f0: np.ndarray


class LegendreNorms(NamedTuple):
    r"""Factors from :math:`F_\ell` to the orthonormal moments (:func:`legendre_norms`).

    Attributes
    ----------
    moment : (N + 1,) array
        :math:`\sqrt{(2\ell+1)/2}`, so that :math:`b_\ell = \sqrt{(2\ell+1)/2}\,F_\ell`.
    ratio : (N + 1,) array
        :math:`\sqrt{(2\ell+3)/(2\ell+1)}`, so that
        :math:`R_\ell = \sqrt{(2\ell+3)/(2\ell+1)}\,F_{\ell+1}/F_\ell`.
    """
    moment: np.ndarray
    ratio: np.ndarray


class FreeMoments(NamedTuple):
    r"""Free moments and their ratios (step 4).

    Attributes
    ----------
    moments : (K, N + 1) complex array
        :math:`b_\ell`, m.
    ratios : (K, N + 1) complex array
        :math:`R_\ell = b_{\ell+1}/b_\ell`; zero at :math:`k = 0`.
    """
    moments: np.ndarray
    ratios: np.ndarray


class AngularOrders(NamedTuple):
    r"""Legendre coefficients :math:`h_\ell` of the three orders (step 6).

    Each field is a ``(K, max(L, J) + 1)`` complex array, m.

    Attributes
    ----------
    free : array
        :math:`b_\ell`, no scattering.
    first : array
        :math:`h^{(1)}_\ell`, exactly one scattering.
    multiple : array
        :math:`h^{(\ge2)}_\ell`, two and more.
    """
    free: np.ndarray
    first: np.ndarray
    multiple: np.ndarray


class ResolventRows(NamedTuple):
    r"""Rows of the scattered resolvents in the azimuthal blocks (step 7).

    Attributes
    ----------
    first : dict
        ``(m, lam) -> (K, J + 1)`` complex array: row :math:`\lambda` of
        :math:`G_0\Gamma G_0` in block :math:`m`, indexed by the source degree.
    multiple : dict
        The same for :math:`G\,\Gamma G_0\Gamma G_0`.
    """
    first: dict
    multiple: dict


class RaisedRatios(NamedTuple):
    r"""Free ratios of block :math:`m + 1` from those of block :math:`m`.

    Attributes
    ----------
    ratios : (K, N + 1) complex array
        :math:`R^{(m+1)}_\ell`.
    singular : (K, N + 1) bool array
        Nodes where the raising step is near a zero of its denominator.
    """
    ratios: np.ndarray
    singular: np.ndarray


# ---------------------------------------------------------------------------
# Checks of the inputs
# ---------------------------------------------------------------------------

def check_degree(value: int, name: str) -> int:
    """A nonnegative integer degree, or a ``ValueError`` naming ``name``.

    Parameters
    ----------
    value : int
        Degree to check; ``bool`` is refused.
    name : str
        Name of the setting, used in the message.

    Returns
    -------
    int

    Example
    -------
    >>> check_degree(np.int64(4), "scattering_degree")
    4
    """
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return int(value)


def check_angular_backend(backend: str) -> str:
    """The name of the backend of :func:`free_moments_and_ratios`: ``numpy`` or ``numba``.

    Parameters
    ----------
    backend : str

    Returns
    -------
    str
        ``backend`` itself.

    Example
    -------
    >>> check_angular_backend("numpy")
    'numpy'
    """
    if backend not in ("numpy", "numba"):
        raise ValueError("angular_backend must be 'numpy' or 'numba'")
    return backend


def _checked_wavenumbers(k_per_m, d0_per_m):
    """``k`` as a nonempty 1-D float array of finite k >= 0 and ``d0`` with Re d0 > 0."""
    k_per_m = np.asarray(k_per_m, dtype=float)
    d0_per_m = complex(d0_per_m)
    if (k_per_m.ndim != 1 or not len(k_per_m) or not np.isfinite(k_per_m).all()
            or np.any(k_per_m < 0)):
        raise ValueError("k must be a nonempty 1-D array of finite nonnegative wave numbers")
    if not np.isfinite(d0_per_m) or d0_per_m.real <= 0:
        raise ValueError("d0 must be finite with positive real part")
    return k_per_m, d0_per_m


# ---------------------------------------------------------------------------
# Steps 1-3: the coefficients of the system
# ---------------------------------------------------------------------------

def complex_extinction(medium: Medium, omega_per_ns: float) -> complex:
    r"""The complex extinction :math:`d_0 = \mu_t - i\omega/v` of step 1, 1/m.

    Parameters
    ----------
    medium : lighthit.medium.Medium
    omega_per_ns : float
        Angular frequency :math:`\omega`, rad/ns.

    Returns
    -------
    complex

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> complex_extinction(synthetic_medium(), 0.0)
    (0.092+0j)
    """
    return medium.extinction_per_m - 1j * omega_per_ns / medium.speed_m_per_ns


def scattering_eigenvalues(medium: Medium, scattering_degree: int) -> np.ndarray:
    r"""Scattering rates :math:`\gamma_\ell = \mu_s \beta_\ell` for :math:`\ell = 0..L`, 1/m.

    :math:`\beta_\ell` are the Legendre coefficients of the phase function
    (:meth:`lighthit.phase_functions.PhaseFunction.legendre_coefficients`),
    :math:`g^\ell` for Henyey-Greenstein. The scattering operator is
    diagonal in :math:`\ell` with these eigenvalues.

    Parameters
    ----------
    medium : lighthit.medium.Medium
    scattering_degree : int
        :math:`L`.

    Returns
    -------
    (L + 1,) array

    Example
    -------
    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.05, scattering_per_m=0.1, g=0.5, group_index=1.35)
    >>> scattering_eigenvalues(medium, 2)
    array([0.1  , 0.05 , 0.025])
    """
    return medium.scattering_per_m * medium.phase_function.legendre_coefficients(scattering_degree)


def legendre_coupling(degree: int) -> np.ndarray:
    r"""Coupling :math:`a_\ell = \ell/\sqrt{4\ell^2-1}` of the block :math:`m = 0`, :math:`\ell = 0..` ``degree``.

    Bonnet's recurrence for the orthonormal polynomials,
    :math:`\mu\, p_\ell = a_{\ell+1} p_{\ell+1} + a_\ell p_{\ell-1}`;
    :math:`a_0 = 0`.

    Notes
    -----
    :func:`coupling_coefficients` with :math:`m = 0` is the same number
    written as :math:`\sqrt{\ell^2/(4\ell^2-1)}`; the two differ in the last
    bit. Each solver keeps its own form, so its recorded outputs stay
    unchanged.

    Parameters
    ----------
    degree : int
        Highest :math:`\ell`.

    Returns
    -------
    (degree + 1,) array

    Example
    -------
    >>> legendre_coupling(2)
    array([0.        , 0.57735027, 0.51639778])
    """
    coupling = np.zeros(degree + 1)
    ell = np.arange(1, degree + 1)
    coupling[1:] = ell / np.sqrt(4 * ell * ell - 1)
    return coupling


def coupling_coefficients(degree: int, m: int) -> np.ndarray:
    r"""Coupling :math:`a_{\ell m} = \sqrt{(\ell^2 - m^2)/(4\ell^2-1)}` of block :math:`m`, :math:`\ell = 0..` ``degree``.

    In the frame of :math:`\hat k`, multiplication by :math:`\mu` couples the
    associated Legendre functions of one :math:`m`:
    :math:`\mu\, Y_{\ell m} = a_{\ell+1,m} Y_{\ell+1,m} + a_{\ell m} Y_{\ell-1,m}`.
    Three properties used downstream follow from the formula: the block
    starts at :math:`\ell = |m|` because :math:`a_{|m|,m} = 0`; it depends on
    :math:`m^2` only, so :math:`G^{(m)} = G^{(-m)}`; and the matrix of the
    block is complex symmetric, so a column of its resolvent is also a row.
    Zero where :math:`\ell < \max(|m|, 1)`.

    Parameters
    ----------
    degree : int
        Highest :math:`\ell`.
    m : int
        Azimuthal order; its sign does not matter.

    Returns
    -------
    (degree + 1,) array

    Example
    -------
    >>> coupling_coefficients(3, 1)
    array([0.        , 0.        , 0.4472136 , 0.47809144])
    """
    degree = check_degree(degree, "degree")
    m = abs(int(m))
    ell = np.arange(degree + 1)
    value = np.zeros(degree + 1)
    high = ell >= max(m, 1)
    value[high] = np.sqrt((ell[high] ** 2 - m * m) / (4 * ell[high] ** 2 - 1))
    return value


# ---------------------------------------------------------------------------
# Step 4: free moments and the minimal solution
# ---------------------------------------------------------------------------

def minimal_solution_decay(z: np.ndarray) -> MinimalSolution:
    r"""Ratio :math:`\rho` of the minimal solution of the free recurrence and its rate :math:`\eta`.

    For large :math:`\ell` the recurrence
    :math:`(\ell+1)F_{\ell+1} = (2\ell+1) z F_\ell - \ell F_{\ell-1}` has the
    two solutions :math:`\rho^{\pm\ell}`, with :math:`\rho` a root of
    :math:`\rho^2 - 2z\rho + 1 = 0`. The decaying one has

    .. math::
        \rho = \frac{1}{z + \sqrt{z-1}\sqrt{z+1}}
        \ \text{or its inverse, whichever has}\ |\rho| < 1,
        \qquad \eta = -\ln|\rho| .

    :math:`\eta` is small where :math:`z` is near the cut :math:`[-1, 1]`,
    i.e. where :math:`k \gg |d_0|`.

    Parameters
    ----------
    z : complex array
        :math:`z = i d_0/k`.

    Returns
    -------
    MinimalSolution

    Example
    -------
    >>> rho, eta = minimal_solution_decay(np.array([2.0 + 0j]))
    >>> round(float(rho[0].real), 6), round(float(eta[0]), 6)
    (0.267949, 1.316958)
    """
    root = np.sqrt(z - 1) * np.sqrt(z + 1)
    rho = 1 / (z + root)
    rho = np.where(abs(rho) > 1, 1 / rho, rho)
    return MinimalSolution(rho, -np.log(np.abs(rho)))


def miller_start_degree(eta: np.ndarray, degree: int) -> np.ndarray:
    r"""Start degree of the backward recurrence, :math:`N + 1 + \max(32, \lceil 28/\eta\rceil)`.

    The error of the start value is damped as :math:`|\rho|^{2(\text{start} - \ell)}
    = e^{-2\eta(\text{start} - \ell)}`, so :math:`\lceil 28/\eta\rceil` extra
    degrees damp it by :math:`e^{-56}` at :math:`\ell = N + 1`
    (:data:`MILLER_DAMPING`); at least :data:`MILLER_MIN_EXTRA` extra degrees.

    Parameters
    ----------
    eta : array
        :math:`\eta > 0`.
    degree : int
        :math:`N`.

    Returns
    -------
    float array
        Integer-valued start degrees.

    Example
    -------
    >>> miller_start_degree(np.array([0.1, 2.0]), 10).tolist()
    [291.0, 43.0]
    """
    return degree + 1 + np.maximum(MILLER_MIN_EXTRA, np.ceil(MILLER_DAMPING / eta))


def legendre_norms(degree: int) -> LegendreNorms:
    r"""Normalisation of :math:`F_\ell` and of its ratios to the orthonormal :math:`p_\ell`, :math:`\ell = 0..N`.

    Parameters
    ----------
    degree : int
        :math:`N`.

    Returns
    -------
    LegendreNorms

    Example
    -------
    >>> norms = legendre_norms(1)
    >>> norms.moment ** 2, norms.ratio ** 2
    (array([0.5, 1.5]), array([3.        , 1.66666667]))
    """
    ell = np.arange(degree + 1)
    return LegendreNorms(np.sqrt((2 * ell + 1) / 2), np.sqrt((2 * ell + 3) / (2 * ell + 1)))


def free_recurrence(k_per_m: np.ndarray, d0_per_m: complex, degree: int) -> FreeRecurrence:
    r"""Arrays and starting values of the free recurrences of step 4.

    At :math:`k = 0` the free solution :math:`w = 1/d_0 = (\sqrt2/d_0)\,p_0`
    has only :math:`b_0`; the other nodes get :math:`z = i d_0/k`, the decay
    :math:`\rho, \eta` of the minimal solution and
    :math:`F_0 = \int_{-1}^{1} d\mu/(d_0 + ik\mu) = 2\arctan(k/d_0)/k`.

    Parameters
    ----------
    k_per_m : (K,) array
        Checked wave numbers :math:`k \ge 0`, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    degree : int
        :math:`N`.

    Returns
    -------
    FreeRecurrence

    Example
    -------
    >>> start = free_recurrence(np.array([0.0, 1.0]), 1.0 + 0j, 2)
    >>> complex(start.moments[0, 0]), start.positive.tolist(), np.round(start.f0, 6)
    ((1.4142135623730951+0j), [False, True], array([1.570796+0.j]))
    """
    N = degree
    moments = np.zeros((len(k_per_m), N + 1), dtype=complex, order="F")
    ratios = np.zeros((len(k_per_m), N + 1), dtype=complex, order="F")
    positive = k_per_m > 0
    moments[~positive, 0] = np.sqrt(2) / d0_per_m
    k_positive_per_m = k_per_m[positive]
    z = 1j * d0_per_m / k_positive_per_m
    rho, eta = minimal_solution_decay(z)
    f0 = 2 * np.arctan(k_positive_per_m / d0_per_m) / k_positive_per_m
    return FreeRecurrence(moments, ratios, positive, k_positive_per_m, z, rho, eta, f0)


def free_moments_and_ratios(k_per_m: ArrayLike, d0_per_m: complex, degree: int, *,
                            backend: str = "numpy") -> FreeMoments:
    r"""Free moments :math:`b_\ell` and ratios :math:`R_\ell` for :math:`\ell = 0..N` (step 4).

    .. math::
        b_\ell = \int_{-1}^1 \frac{p_\ell(\mu)\,d\mu}{d_0 + ik\mu}
        = \sqrt{\tfrac{2\ell+1}{2}}\, F_\ell, \qquad
        R_\ell = \frac{b_{\ell+1}}{b_\ell}
        = \sqrt{\tfrac{2\ell+3}{2\ell+1}}\,\frac{F_{\ell+1}}{F_\ell} .

    At :math:`k = 0` only :math:`b_0 = \sqrt2/d_0` is nonzero and
    :math:`R = 0`. For :math:`k > 0`, :math:`F_0 = 2\arctan(k/d_0)/k`,
    then for every node either

    * the forward recurrence (:func:`forward_recurrence`), where
      :math:`\eta\,(N+3) <` :data:`FORWARD_DECAY_LIMIT`: the minimal solution
      decays slowly and a forward run loses little; or
    * the backward (Miller) recurrence of the ratios
      (:func:`miller_ratios`), then :math:`F_\ell = F_0\prod R`. The ratios
      are formed before :math:`F_\ell` can underflow, so no two underflowing
      numbers are divided. Backward runs select the minimal solution by
      themselves (Pincherle's theorem; W. Gautschi, SIAM Review 9 (1967) 24).

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers :math:`k \ge 0`, 1/m.
    d0_per_m : complex
        :math:`d_0`, Re :math:`d_0 > 0`, 1/m.
    degree : int
        :math:`N`.
    backend : {"numpy", "numba"}
        ``numba`` runs the same recurrences per node in
        :mod:`lighthit._angular_numba` (the ``accelerate`` extra).

    Returns
    -------
    FreeMoments
        Fortran-ordered ``(K, N + 1)`` arrays.

    Example
    -------
    >>> free = free_moments_and_ratios([0.0, 0.1], 0.1, 2)
    >>> np.round(free.moments[:, 0], 6)
    array([14.142136+0.j, 11.107207+0.j])
    """
    check_angular_backend(backend)
    if backend == "numpy":
        return free_moments_numpy(k_per_m, d0_per_m, degree)
    degree = check_degree(degree, "degree")
    k_per_m, d0_per_m = _checked_wavenumbers(k_per_m, d0_per_m)
    try:
        from ._angular_numba import free_moments_numba
    except ModuleNotFoundError as exc:
        if exc.name == "numba":
            raise ImportError(
                "The numba backend requires the optional accelerate extra: "
                "python -m pip install 'lighthit[accelerate]'"
            ) from exc
        raise
    return free_moments_numba(k_per_m, d0_per_m, degree)


def free_moments_numpy(k_per_m: ArrayLike, d0_per_m: complex, degree: int) -> FreeMoments:
    r"""NumPy version of :func:`free_moments_and_ratios`: all nodes of one branch together.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    degree : int
        :math:`N`.

    Returns
    -------
    FreeMoments

    Example
    -------
    >>> free = free_moments_numpy([1.0], 0.1, 3)
    >>> np.round(np.abs(free.ratios[0]), 4)
    array([1.0042, 0.9198, 0.91  , 0.9073])
    """
    N = check_degree(degree, "degree")
    k_per_m, d0_per_m = _checked_wavenumbers(k_per_m, d0_per_m)
    start = free_recurrence(k_per_m, d0_per_m, N)
    moments, ratios, positive = start.moments, start.ratios, start.positive
    if not np.any(positive):
        return FreeMoments(moments, ratios)
    k_positive_per_m, z, rho, eta, f0 = start.k_per_m, start.z, start.rho, start.eta, start.f0

    # F_l and F_(l+1)/F_l by the branch of each node
    legendre_f = np.zeros((len(k_positive_per_m), N + 2), dtype=complex, order="F")
    legendre_f[:, 0] = f0
    f_ratio = np.zeros((len(k_positive_per_m), N + 1), dtype=complex)
    forward = eta * (N + 3) < FORWARD_DECAY_LIMIT
    if np.any(forward):
        legendre_f[forward] = forward_recurrence(f0=f0[forward], z=z[forward],
                                                 k_per_m=k_positive_per_m[forward], degree=N)
        f_ratio[forward] = legendre_f[forward, 1:] / legendre_f[forward, :-1]
    if np.any(~forward):
        backward = np.flatnonzero(~forward)
        ratio = miller_ratios(z=z[backward], rho=rho[backward], eta=eta[backward], degree=N)
        legendre_f[backward, 1:] = legendre_f[backward, :1] * np.cumprod(ratio, axis=1)
        f_ratio[backward] = ratio

    # normalise: b_l = sqrt((2l+1)/2) F_l, R_l = sqrt((2l+3)/(2l+1)) F_(l+1)/F_l
    norms = legendre_norms(N)
    moments[positive] = legendre_f[:, :N + 1] * norms.moment
    ratios[positive] = norms.ratio * f_ratio
    return FreeMoments(moments, ratios)


def forward_recurrence(*, f0: np.ndarray, z: np.ndarray, k_per_m: np.ndarray,
                       degree: int) -> np.ndarray:
    r""":math:`F_\ell` for :math:`\ell = 0..N+1` by the forward recurrence.

    .. math::
        F_1 = z F_0 + \frac{2}{ik}, \qquad
        F_{\ell+1} = \frac{(2\ell+1)\, z F_\ell - \ell F_{\ell-1}}{\ell+1} .

    Both follow from :math:`\mu = (d_0 + ik\mu - d_0)/(ik)` and Bonnet's
    recurrence :math:`(\ell+1)P_{\ell+1} = (2\ell+1)\mu P_\ell - \ell P_{\ell-1}`
    under the integral :math:`\int P_\ell/(d_0 + ik\mu)\,d\mu`.

    Parameters
    ----------
    f0 : (K,) complex array
        :math:`F_0 = 2\arctan(k/d_0)/k`, m.
    z : (K,) complex array
        :math:`i d_0/k`.
    k_per_m : (K,) array
        :math:`k > 0`, 1/m.
    degree : int
        :math:`N`.

    Returns
    -------
    (K, N + 2) complex array
        :math:`F_\ell`, m.

    Example
    -------
    Against the integrals by Gauss-Legendre quadrature:

    >>> k_per_m, d0 = np.array([1.0]), 1.0
    >>> f = forward_recurrence(f0=2 * np.arctan(k_per_m / d0) / k_per_m, z=1j * d0 / k_per_m,
    ...                        k_per_m=k_per_m, degree=2)
    >>> mu, weight = np.polynomial.legendre.leggauss(60)
    >>> direct = [weight @ (np.polynomial.legendre.Legendre.basis(ell)(mu) / (d0 + 1j * mu))
    ...           for ell in range(4)]
    >>> bool(np.allclose(f[0], direct, rtol=1e-12))
    True
    """
    legendre_f = np.zeros((len(f0), degree + 2), dtype=complex, order="F")
    legendre_f[:, 0] = f0
    legendre_f[:, 1] = z * legendre_f[:, 0] + 2 / (1j * k_per_m)
    for ell in range(1, degree + 1):
        legendre_f[:, ell + 1] = (
            (2 * ell + 1) * z * legendre_f[:, ell]
            - ell * legendre_f[:, ell - 1]
        ) / (ell + 1)
    return legendre_f


def miller_ratios(*, z: np.ndarray, rho: np.ndarray, eta: np.ndarray,
                  degree: int) -> np.ndarray:
    r"""Ratios :math:`F_{\ell+1}/F_\ell`, :math:`\ell = 0..N`, by the backward (Miller) recurrence.

    The recurrence of :func:`forward_recurrence` solved for the ratio of
    degree :math:`\ell` reads

    .. math::
        \frac{F_\ell}{F_{\ell-1}} = \frac{\ell}{(2\ell+1)\,z - (\ell+1)\, F_{\ell+1}/F_\ell} .

    It is run downward from the start degree
    :math:`N + 1 + \max(32, \lceil 28/\eta\rceil)`
    (:data:`MILLER_MIN_EXTRA`, :data:`MILLER_DAMPING`), each node from its own
    start. The start value is the large-:math:`\ell` ratio of the minimal
    solution, :math:`F_{\ell+1}/F_\ell \approx \rho\,(1 - \tfrac{1}{2(\ell+1)})`
    (from :math:`F_\ell \propto \rho^{\ell}/\sqrt{\ell}`); its error is damped
    as :math:`|\rho|^{2(\text{start} - \ell)}`.

    The nodes are sorted by start degree, so the nodes still inactive at a
    degree form a suffix, and one downward loop visits every node only over
    its own depth. One common start for all nodes would charge every node the
    depth of the slowest one, at the forward/backward threshold about
    :math:`9.3 N` extra degrees.

    Parameters
    ----------
    z, rho : (K,) complex arrays
        :math:`z` and :math:`\rho` of the nodes.
    eta : (K,) array
        :math:`\eta = -\ln|\rho| > 0`.
    degree : int
        :math:`N`.

    Returns
    -------
    (K, N + 1) complex array
        :math:`F_{\ell+1}/F_\ell`, in the order of the input nodes.

    Example
    -------
    At :math:`z = 2` the ratios grow slowly towards :math:`\rho = 2 - \sqrt3 \approx 0.268`:

    >>> rho, eta = minimal_solution_decay(np.array([2.0 + 0j]))
    >>> np.round(miller_ratios(z=np.array([2.0 + 0j]), rho=rho, eta=eta, degree=3).real, 4)
    array([[0.1795, 0.2148, 0.2299, 0.2384]])
    """
    N = degree
    depth = miller_start_degree(eta, N).astype(np.int64)
    order = np.argsort(-depth, kind="stable")
    depth_sorted = depth[order]
    top = int(depth_sorted[0])
    z_sorted = z[order]
    ratio = rho[order] * (1 - 0.5 / (depth_sorted + 1))
    ratios = np.empty((len(z_sorted), N + 1), dtype=complex)

    # active[l] = number of leading nodes whose start is at least l; every node
    # is active once l <= N + 1, since the lowest start is N + 1 + 32
    active = np.searchsorted(-depth_sorted, -np.arange(top + 2), side="right")
    for ell in range(top, N + 1, -1):
        view = slice(0, active[ell])
        ratio[view] = ell / ((2 * ell + 1) * z_sorted[view] - (ell + 1) * ratio[view])
    for ell in range(N + 1, 0, -1):
        ratio = ell / ((2 * ell + 1) * z_sorted - (ell + 1) * ratio)
        ratios[:, ell - 1] = ratio

    # back to the order of the input
    in_input_order = np.empty_like(ratios)
    in_input_order[order] = ratios
    return in_input_order


# ---------------------------------------------------------------------------
# Step 5: the tridiagonal solve with the exact tail
# ---------------------------------------------------------------------------

def _checked_system(k_per_m, tail, gamma, rhs):
    """The arrays of a tail-closed system, checked for shape and finiteness."""
    k_per_m = np.asarray(k_per_m, dtype=float)
    rhs = np.asarray(rhs, dtype=complex)
    gamma = np.asarray(gamma, dtype=float)
    tail = np.asarray(tail, dtype=complex)
    if rhs.ndim != 2 or rhs.shape != (len(k_per_m), len(gamma)) or tail.shape != k_per_m.shape:
        raise ValueError("Incompatible k, gamma, tail, rhs shapes")
    if not np.isfinite(rhs).all() or not np.isfinite(gamma).all():
        raise ValueError("Nonfinite linear-system data")
    return k_per_m, tail, gamma, rhs


def solve_tail_closed(*, k_per_m: np.ndarray, d0_per_m: complex, tail: np.ndarray,
                      gamma: np.ndarray, rhs: np.ndarray, coupling: np.ndarray) -> np.ndarray:
    r"""Solve one block :math:`A h = f` of :math:`n` degrees, closed by the free tail; one system per :math:`k`.

    .. math::
        A_{ii} = d_0 - \gamma_i, \qquad
        A_{i-1,i} = A_{i,i-1} = ik\,c_i, \qquad
        A_{n-1,n-1} \mathrel{+}= ik\,c_n R,

    with the coupling :math:`c_i` of the block (``coupling[i]`` couples rows
    :math:`i-1` and :math:`i`) and the free ratio :math:`R` above the last
    row (step 5 of the module docstring). Thomas elimination over the degree,
    for all :math:`k` at once; the columns are contiguous (Fortran order),
    which is much faster than C order for large batches.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    tail : (K,) complex array
        :math:`R` at the last degree of the block.
    gamma : (n,) array
        :math:`\gamma_i`, 1/m.
    rhs : (K, n) complex array
        :math:`f`, zero above the block.
    coupling : (n + 1,) array
        :math:`c_0..c_n` (:math:`c_0` unused).

    Returns
    -------
    (K, n) complex array
        :math:`h`.

    Example
    -------
    Without coupling the system is diagonal, :math:`h = f/(d_0 - \gamma)`:

    >>> solve_tail_closed(k_per_m=np.zeros(1), d0_per_m=0.1 + 0j, tail=np.zeros(1),
    ...                   gamma=np.array([0.05]), rhs=np.ones((1, 1)), coupling=np.zeros(2))
    array([[20.+0.j]])
    """
    k_per_m, tail, gamma, rhs = _checked_system(k_per_m=k_per_m, tail=tail, gamma=gamma,
                                                rhs=rhs)
    n = rhs.shape[1]
    off = np.asfortranarray(1j * k_per_m[:, None] * coupling[None, 1:n])
    diagonal = np.array(np.broadcast_to(d0_per_m - gamma[None, :], rhs.shape),
                        order="F", copy=True)
    diagonal[:, -1] += 1j * k_per_m * coupling[n] * tail

    # elimination of the lower diagonal, degree by degree
    r = np.array(rhs, order="F", copy=True)
    for i in range(1, n):
        multiplier = off[:, i - 1] / diagonal[:, i - 1]
        diagonal[:, i] -= multiplier * off[:, i - 1]
        r[:, i] -= multiplier * r[:, i - 1]

    # back substitution
    h = np.empty_like(r, order="F")
    h[:, -1] = r[:, -1] / diagonal[:, -1]
    for i in range(n - 2, -1, -1):
        h[:, i] = (r[:, i] - off[:, i] * h[:, i + 1]) / diagonal[:, i]
    if not np.isfinite(h).all():
        raise FloatingPointError("Nonfinite angular solution")
    return h


def solve_tail_system(k_per_m: ArrayLike, d0_per_m: complex, tail: ArrayLike, gamma: ArrayLike,
                      rhs: ArrayLike) -> np.ndarray:
    r"""Solve the block :math:`m = 0`, :math:`\ell = 0..N`, closed by the free tail (step 5).

    :func:`solve_tail_closed` with the coupling of :func:`legendre_coupling`;
    the last diagonal carries :math:`ik\,a_{N+1} R_N`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    tail : (K,) complex array
        :math:`R_N`.
    gamma : (N + 1,) array
        :math:`\gamma_\ell`, 1/m.
    rhs : (K, N + 1) complex array

    Returns
    -------
    (K, N + 1) complex array
        :math:`h_\ell`.

    Example
    -------
    At :math:`k = 0` the degrees decouple, :math:`h_0 = f_0/(d_0 - \mu_s)`:

    >>> solve_tail_system(k_per_m=[0.0], d0_per_m=0.1 + 0j, tail=[0j], gamma=[0.05, 0.02],
    ...                   rhs=[[1.0, 0.0]])
    array([[20.+0.j,  0.+0.j]])
    """
    gamma = np.asarray(gamma, dtype=float)
    return solve_tail_closed(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail, gamma=gamma,
                             rhs=rhs, coupling=legendre_coupling(len(gamma)))


def solve_tail_system_m(k_per_m: ArrayLike, d0_per_m: complex, tail: ArrayLike,
                        gamma: ArrayLike, rhs: ArrayLike, m: int) -> np.ndarray:
    r"""Solve the block :math:`m`, :math:`\ell = |m|..|m|+n-1`, closed by the free tail (step 7).

    :func:`solve_tail_closed` with :math:`a_{\ell m}` of
    :func:`coupling_coefficients`; the last diagonal carries
    :math:`ik\,a_{|m|+n,m} R^{(m)}`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    tail : (K,) complex array
        :math:`R^{(m)}` at the last degree.
    gamma : (n,) array
        :math:`\gamma_\ell` at :math:`\ell = |m|..|m|+n-1`, 1/m.
    rhs : (K, n) complex array
    m : int
        Azimuthal order; its sign does not matter.

    Returns
    -------
    (K, n) complex array

    Example
    -------
    >>> solve_tail_system_m(k_per_m=[0.0], d0_per_m=0.1 + 0j, tail=[0j], gamma=[0.05],
    ...                     rhs=[[1.0]], m=2)
    array([[20.+0.j]])
    """
    m = abs(int(m))
    n = np.asarray(rhs).shape[-1]
    return solve_tail_closed(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail, gamma=gamma,
                             rhs=rhs, coupling=coupling_coefficients(m + n, m)[m:])


def extend_above_truncation(low: np.ndarray, ratios: np.ndarray, *, scattering_degree: int,
                            highest_degree: int) -> np.ndarray:
    r"""Degrees :math:`L < \ell \le N` of a solution from its value at :math:`L` and the free ratios.

    Above :math:`L` the right-hand sides vanish and the solution is the free
    minimal one, :math:`h_\ell = h_L \prod_{j=L}^{\ell-1} R_j`.

    Parameters
    ----------
    low : (K, n) complex array
        The solution up to degree :math:`L` (its last column).
    ratios : (K, >= N) complex array
        :math:`R_j` of the block.
    scattering_degree : int
        :math:`L`.
    highest_degree : int
        :math:`N = \max(L, J)`, the last degree computed.

    Returns
    -------
    (K, N - L) complex array

    Example
    -------
    >>> extend_above_truncation(np.array([[1.0, 2.0]]), np.full((1, 4), 0.5),
    ...                         scattering_degree=1, highest_degree=3)
    array([[1. , 0.5]])
    """
    extension = np.cumprod(ratios[:, scattering_degree:highest_degree], axis=1)
    return low[:, -1:] * extension


# ---------------------------------------------------------------------------
# Step 6: the orders of scattering
# ---------------------------------------------------------------------------

def angular_components(k_per_m: ArrayLike, omega_per_ns: float, medium: Medium, scattering_degree: int,
                       output_degree: int, *, backend: str = "numpy") -> AngularOrders:
    r"""Legendre coefficients of the free, once and multiply scattered solutions (steps 1-6).

    .. math::
        h^{(0)} = b, \qquad
        A_0\, h^{(1)} = \gamma\, b, \qquad
        A\, h^{(\ge2)} = \gamma\, h^{(1)},

    where :math:`A_0` is the free and :math:`A` the full tail-closed system of
    degree :math:`L`; the degrees above :math:`L` follow from the free ratios.
    The sum of the three is the coefficient vector of
    :math:`w = \tilde\Phi(\mathbf k, \hat s_0)` for the uniform source
    :math:`\sqrt2\,p_0`, in the :math:`e^{+i\omega t}` convention.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers :math:`k \ge 0`, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : lighthit.medium.Medium
    scattering_degree : int
        :math:`L`, highest degree of the HG scattering kept.
    output_degree : int
        :math:`J`, highest degree returned (the spatial inversion needs it).
    backend : {"numpy", "numba"}
        Backend of the free moments.

    Returns
    -------
    AngularOrders
        Arrays of shape ``(K, max(L, J) + 1)``, m.

    Example
    -------
    At :math:`k = 0` the orders are the geometric series of
    :math:`\mu_s/d_0`: :math:`h^{(1)}_0 = \sqrt2\,\mu_s/d_0^2`.

    >>> from lighthit.medium import synthetic_medium
    >>> orders = angular_components([0.0], 0.0, synthetic_medium(),
    ...                             scattering_degree=2, output_degree=2)
    >>> round(float(orders.first[0, 0].real), 6), round(2 ** 0.5 * 0.022 / 0.092 ** 2, 6)
    (3.675886, 3.675886)
    """
    L = check_degree(scattering_degree, "scattering_degree")
    J = check_degree(output_degree, "output_degree")
    if not np.isfinite(omega_per_ns):
        raise ValueError("Frequency must be finite")
    N = max(L, J)

    # 4. d0 and the free moments b_l, R_l up to N
    d0_per_m = complex_extinction(medium, omega_per_ns)
    free = free_moments_and_ratios(k_per_m, d0_per_m, N, backend=backend)
    b, ratios = free.moments, free.ratios
    gamma = scattering_eigenvalues(medium, L)

    # 6. one scattering, A0 h1 = gamma b, and two and more, A h2 = gamma h1, up to L,
    #    each closed by the free tail of step 5 right above L, whatever J
    tail = ratios[:, L]
    first_low = solve_tail_system(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail,
                                  gamma=np.zeros(L + 1), rhs=b[:, :L + 1] * gamma)
    multiple_low = solve_tail_system(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail,
                                     gamma=gamma, rhs=first_low * gamma)
    if N == L:
        return AngularOrders(b, first_low, multiple_low)

    # 5. degrees L < l <= N from the free ratios
    first = np.empty_like(b, order="F")
    multiple = np.empty_like(b, order="F")
    first[:, :L + 1] = first_low
    multiple[:, :L + 1] = multiple_low
    first[:, L + 1:] = extend_above_truncation(first_low, ratios, scattering_degree=L,
                                               highest_degree=N)
    multiple[:, L + 1:] = extend_above_truncation(multiple_low, ratios, scattering_degree=L,
                                                  highest_degree=N)
    return AngularOrders(b, first, multiple)


def dense_finite_rank_reference(k_per_m: float, omega_per_ns: float, medium: Medium,
                                scattering_degree: int, output_degree: int,
                                quadrature_order: int = 1024) -> np.ndarray:
    r"""Sum of the three orders of :func:`angular_components` by direct quadrature in :math:`\mu`, for tests.

    Independent of the recurrences and the tail closure. With
    :math:`D = d_0 + ik\mu`, the equation :math:`D w = 1 + \Gamma w` and
    :math:`c_\ell = \gamma_\ell w_\ell` (:math:`\ell \le L`) give
    :math:`w = (1 + \sum_\ell c_\ell p_\ell)/D`; projecting on :math:`p_\ell`,

    .. math::
        (I - \gamma B)\, c = \gamma\, b, \qquad
        B_{\ell\ell'} = \int \frac{p_\ell\, p_{\ell'}}{D}\, d\mu, \quad
        b_\ell = \int \frac{p_\ell}{D}\, d\mu,

    and :math:`h_\ell = \int p_\ell\, w\, d\mu`, all integrals by Gauss-Legendre
    quadrature.

    Parameters
    ----------
    k_per_m : float
        One wave number, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : lighthit.medium.Medium
    scattering_degree : int
        :math:`L`.
    output_degree : int
        :math:`J`.
    quadrature_order : int
        Gauss-Legendre nodes in :math:`\mu`. :math:`1/D` has a pole at the
        distance :math:`\mu_t/k` from :math:`[-1, 1]`; large :math:`k/\mu_t`
        needs more nodes (the tests use 1500 for :math:`k \le 1` /m).

    Returns
    -------
    (J + 1,) complex array
        :math:`h_\ell`, m.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> h = dense_finite_rank_reference(0.1, 0.0, synthetic_medium(), scattering_degree=2,
    ...                                 output_degree=1, quadrature_order=200)
    >>> orders = angular_components([0.1], 0.0, synthetic_medium(), scattering_degree=2,
    ...                             output_degree=1)
    >>> bool(np.allclose(h, sum(orders)[0, :2], rtol=1e-6))
    True
    """
    L = check_degree(scattering_degree, "scattering_degree")
    J = check_degree(output_degree, "output_degree")
    mu, weight = roots_legendre(quadrature_order)
    degrees = np.arange(max(L, J) + 1)
    p = eval_legendre(degrees[:, None], mu) * np.sqrt((2 * degrees + 1) / 2)[:, None]
    D = complex_extinction(medium, omega_per_ns) + 1j * k_per_m * mu
    b = p[:L + 1] @ (weight / D)
    B = (p[:L + 1] * (weight / D)) @ p[:L + 1].T
    gamma = scattering_eigenvalues(medium, L)
    c = np.linalg.solve(np.eye(L + 1) - gamma[:, None] * B, gamma * b)
    field = (1 + c @ p[:L + 1]) / D
    return p[:J + 1] @ (weight * field)


# ---------------------------------------------------------------------------
# Step 7: the azimuthal blocks m != 0
# ---------------------------------------------------------------------------

def tail_ratios_continued_fraction(k_per_m: ArrayLike, d0_per_m: complex, degree: int, m: int, *,
                                   depth: int | None = None,
                                   depth_cap: int = CONTINUED_FRACTION_DEPTH_CAP) -> np.ndarray:
    r"""Free ratios :math:`R^{(m)}_\ell = y_{\ell+1}/y_\ell` of block :math:`m` by a continued fraction.

    The free equations of the block, :math:`z\, y_\ell = a_{\ell m} y_{\ell-1}
    + a_{\ell+1,m} y_{\ell+1}` with :math:`z = i d_0/k`, solved for the ratio:

    .. math::
        R_{\ell-1} = \frac{a_{\ell m}}{z - a_{\ell+1,m} R_\ell},

    run downward from :math:`R = 0` at ``depth``. The minimal solution is
    the stable fixed point of this map (Pincherle), so the iteration selects
    it, and the error of the start is damped as
    :math:`|\rho|^{2(\text{depth}-\ell)}`. This is the reference closure,
    independent of the :math:`m = 0` recurrences and of the raising relation
    of :func:`free_tail_ratios_m`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    degree : int
        :math:`N`.
    m : int
        Azimuthal order.
    depth : int, optional
        Start degree; by default
        :math:`N + 1 + \max(32, \lceil 28/\eta\rceil)` of the slowest node,
        at most ``depth_cap``.
    depth_cap : int
        Upper bound of the default depth.

    Returns
    -------
    (K, N + 1) complex array
        Zero below :math:`|m|` and at :math:`k = 0`.

    Example
    -------
    For :math:`m = 0` the ratios equal those of :func:`free_moments_and_ratios`:

    >>> a = tail_ratios_continued_fraction([1.0], 0.1, degree=3, m=0)
    >>> b = free_moments_and_ratios([1.0], 0.1, 3).ratios
    >>> bool(np.allclose(a[0, :3], b[0, :3], rtol=1e-12))
    True
    """
    N = check_degree(degree, "degree")
    m = abs(int(m))
    k_per_m, d0_per_m = _checked_wavenumbers(k_per_m, d0_per_m)
    out = np.zeros((len(k_per_m), N + 1), dtype=complex)
    positive = k_per_m > 0
    if not np.any(positive):
        return out
    z = 1j * d0_per_m / k_per_m[positive]
    _, eta = minimal_solution_decay(z)
    if depth is None:
        need = miller_start_degree(np.maximum(eta, TINY), N)
        top = int(min(depth_cap, np.max(need)))
    else:
        top = int(depth)
    if top <= N:
        raise ValueError("continued-fraction depth must exceed the degree")
    a = coupling_coefficients(top + 1, m)
    ratio = np.zeros(len(z), dtype=complex)
    block = np.zeros((len(z), N + 1), dtype=complex)
    for ell in range(top, m, -1):
        ratio = a[ell] / (z - a[ell + 1] * ratio)
        if ell - 1 <= N:
            block[:, ell - 1] = ratio
    out[positive] = block
    return out


def raise_azimuthal_order(previous: np.ndarray, z: np.ndarray, m: int,
                          guard: float = RAISING_GUARD) -> RaisedRatios:
    r"""Free ratios of block :math:`m + 1` from those of block :math:`m`.

    The raising relation of the associated Legendre functions, written in
    ratios only:

    .. math::
        v^{(m)}_\ell = (\ell - m)\, z - \frac{(\ell + m)\, s_\ell}{R^{(m)}_{\ell-1}},
        \qquad s_\ell = \sqrt{\frac{(2\ell+1)(\ell-m)}{(2\ell-1)(\ell+m)}},

    .. math::
        R^{(m+1)}_\ell = \sqrt{\frac{(\ell-m)(\ell+m+1)}{(\ell+1-m)(\ell+m+2)}}\;
        \frac{v^{(m)}_{\ell+1}}{v^{(m)}_\ell}\; R^{(m)}_\ell .

    Derivation. The free solution of block :math:`m` is
    :math:`y_\ell = c^m_\ell\, Q^m_\ell(z)`, with Hobson's function of the
    second kind (the minimal solution in :math:`\ell`) and the orthonormal
    factor :math:`c^m_\ell = \sqrt{\tfrac{2\ell+1}{2}\tfrac{(\ell-m)!}{(\ell+m)!}}`:
    the recurrence :math:`(\ell-m+1)Q^m_{\ell+1} = (2\ell+1)zQ^m_\ell - (\ell+m)Q^m_{\ell-1}`
    (DLMF 14.10.3) becomes the free equation
    :math:`z y_\ell = a_{\ell m} y_{\ell-1} + a_{\ell+1,m} y_{\ell+1}`.
    DLMF 14.10.7,
    :math:`(z^2-1)^{1/2} Q^{m+1}_\ell = (\ell-m+1)Q^m_{\ell+1} - (\ell+m+1)zQ^m_\ell`,
    with 14.10.3 eliminating :math:`Q^m_{\ell+1}`, gives the raising relation

    .. math::
        (z^2-1)^{1/2}\, Q^{m+1}_\ell = (\ell-m)\, z Q^m_\ell - (\ell+m)\, Q^m_{\ell-1}

    (DLMF states both for :math:`Q^\mu_\nu`; ``tests/test_angular_m_blocks.py``
    checks the result against the continued fraction). Since
    :math:`s_\ell = c^m_\ell/c^m_{\ell-1}`,
    :math:`s_\ell/R^{(m)}_{\ell-1} = Q^m_{\ell-1}/Q^m_\ell`, so
    :math:`v^{(m)}_\ell = (z^2-1)^{1/2} Q^{m+1}_\ell/Q^m_\ell`. Then
    :math:`R^{(m+1)}_\ell = (c^{m+1}_{\ell+1}/c^{m+1}_\ell)\,
    Q^{m+1}_{\ell+1}/Q^{m+1}_\ell` is the formula above: the square root is
    :math:`c^{m+1}_{\ell+1} c^m_\ell / (c^{m+1}_\ell c^m_{\ell+1})`, and
    :math:`(z^2-1)^{1/2}` cancels in :math:`v_{\ell+1}/v_\ell`.

    Ratios go in, ratios come out: no two underflowing moments are divided.
    The step is singular at a zero of :math:`v`; such nodes are flagged
    where :math:`|v|` is below ``guard`` times the larger of its two terms.

    Parameters
    ----------
    previous : (K, N + 1) complex array
        :math:`R^{(m)}_\ell`.
    z : (K, 1) complex array
        :math:`i d_0/k`.
    m : int
        Order of ``previous``.
    guard : float
        Relative threshold of a singular node.

    Returns
    -------
    RaisedRatios

    Example
    -------
    >>> m0 = tail_ratios_continued_fraction([1.0], 0.1, degree=6, m=0)
    >>> raised = raise_azimuthal_order(m0, np.array([[0.1j]]), 0)
    >>> m1 = tail_ratios_continued_fraction([1.0], 0.1, degree=6, m=1)
    >>> bool(np.allclose(raised.ratios[0, 1:5], m1[0, 1:5], rtol=1e-10))
    True
    """
    extended = previous.shape[1] - 1
    ell = np.arange(extended + 1)
    usable = ell >= m + 1
    s = np.zeros(extended + 1)
    s[usable] = np.sqrt((2 * ell[usable] + 1) * (ell[usable] - m)
                        / ((2 * ell[usable] - 1) * (ell[usable] + m)))

    # v_l = (l - m) z - (l + m) s_l / R_(l-1)
    first = (ell[None, :] - m) * z
    second = np.zeros_like(first)
    with np.errstate(divide="ignore", invalid="ignore"):
        second[:, usable] = ((ell[usable] + m) * s[usable])[None, :] \
            / previous[:, np.asarray(usable).nonzero()[0] - 1]
    v = first - second
    reference = np.maximum(np.abs(first), np.abs(second))
    singular = usable[None, :] & (np.abs(v) <= guard * np.maximum(reference, TINY))

    # R^(m+1)_l = step_l v_(l+1)/v_l R^(m)_l
    step = np.zeros(extended + 1)
    index = np.asarray(usable & (ell <= extended - 1)).nonzero()[0]
    step[index] = np.sqrt((index - m) * (index + m + 1)
                          / ((index + 1 - m) * (index + m + 2)))
    raised = np.zeros_like(previous)
    with np.errstate(divide="ignore", invalid="ignore"):
        raised[:, index] = (step[index][None, :] * v[:, index + 1]
                            / v[:, index] * previous[:, index])
    raised[:, :m + 1] = 0.0
    return RaisedRatios(raised, singular)


def free_tail_ratios_m(k_per_m: ArrayLike, d0_per_m: complex, degree: int, max_m: int, *,
                       backend: str = "numpy", guard: float = RAISING_GUARD,
                       report: dict | None = None) -> np.ndarray:
    r"""Free ratios :math:`R^{(m)}_\ell` of the blocks :math:`m = 0..` ``max_m``.

    :math:`m = 0` comes from :func:`free_moments_and_ratios`; every higher
    block from the one below by :func:`raise_azimuthal_order`, computed up to
    degree :math:`N + m_{max} + 1` because raising uses
    :math:`R^{(m)}_{\ell+1}`. Rows with a singular node, or with a nonfinite
    result, are recomputed by :func:`tail_ratios_continued_fraction`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    d0_per_m : complex
        :math:`d_0`, 1/m.
    degree : int
        :math:`N`.
    max_m : int
        Highest azimuthal order.
    backend : {"numpy", "numba"}
        Backend of the :math:`m = 0` ratios.
    guard : float
        Threshold of :func:`raise_azimuthal_order`.
    report : dict, optional
        Receives ``tail_raise_fallback_nodes``, the number of singular nodes.

    Returns
    -------
    (K, max_m + 1, N + 1) complex array

    Example
    -------
    >>> ratios = free_tail_ratios_m([0.0, 1.0], 0.1, degree=4, max_m=2)
    >>> ratios.shape, bool(np.all(ratios[0] == 0))
    ((2, 3, 5), True)
    """
    N = check_degree(degree, "degree")
    max_m = check_degree(max_m, "max_m")
    k_per_m, d0_per_m = _checked_wavenumbers(k_per_m, d0_per_m)
    if not np.isfinite(guard) or guard < 0:
        raise ValueError("guard must be finite and nonnegative")
    extended = N + max_m + 1
    ratios_m0 = free_moments_and_ratios(k_per_m, d0_per_m, extended, backend=backend).ratios
    out = np.zeros((len(k_per_m), max_m + 1, extended + 1), dtype=complex)
    out[:, 0, :ratios_m0.shape[1]] = ratios_m0
    positive = k_per_m > 0
    fallbacks = 0
    if np.any(positive) and max_m:
        z = (1j * d0_per_m / k_per_m[positive])[:, None]
        for m in range(max_m):
            raised, singular = raise_azimuthal_order(previous=out[positive, m], z=z, m=m,
                                                     guard=guard)
            if np.any(singular) or not np.isfinite(raised[:, m + 1:extended]).all():
                fallbacks += int(np.count_nonzero(singular))
                reference = tail_ratios_continued_fraction(k_per_m=k_per_m[positive],
                                                           d0_per_m=d0_per_m,
                                                           degree=extended, m=m + 1)
                rows = np.any(singular, axis=1) | ~np.isfinite(raised).all(axis=1)
                raised[rows] = reference[rows]
            out[positive, m + 1] = raised
    if report is not None:
        report["tail_raise_fallback_nodes"] = fallbacks
    return np.ascontiguousarray(out[:, :, :N + 1])


def resolvent_rows(k_per_m: ArrayLike, omega_per_ns: float, medium: Medium, scattering_degree: int,
                   output_degree: int, acceptance_degree: int, *, backend: str = "numpy",
                   report: dict | None = None) -> ResolventRows:
    r"""Rows :math:`\lambda \le` ``acceptance_degree`` of the scattered resolvents in the blocks :math:`m` (step 7).

    ``first`` holds row :math:`\lambda` of :math:`G_0 \Gamma G_0` and
    ``multiple`` of :math:`G\,\Gamma G_0 \Gamma G_0` in block :math:`m`, for
    :math:`0 \le m \le \lambda \le` ``acceptance_degree``. Both operators are
    complex symmetric, so the row is the solve with the right-hand side
    :math:`e_\lambda`:

    .. math::
        A_0^{(m)} x = e_\lambda, \quad
        A_0^{(m)} h^{(1)} = \gamma x, \quad
        A^{(m)} h^{(\ge2)} = \gamma h^{(1)} .

    With ``acceptance_degree = 0`` this is the content of
    :func:`angular_components` divided by the source normalisation
    :math:`\sqrt2`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : lighthit.medium.Medium
    scattering_degree : int
        :math:`L`.
    output_degree : int
        :math:`J`.
    acceptance_degree : int
        Highest :math:`\lambda`, at most :math:`L`.
    backend : {"numpy", "numba"}
        Backend of the free ratios.
    report : dict, optional
        Passed to :func:`free_tail_ratios_m`.

    Returns
    -------
    ResolventRows
        Arrays of shape ``(K, max(L, J) + 1)`` indexed by the source degree
        :math:`\ell`; zero for :math:`\ell < m`.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> rows = resolvent_rows([0.1], 0.0, synthetic_medium(), scattering_degree=4,
    ...                       output_degree=4, acceptance_degree=1)
    >>> sorted(rows.first)
    [(0, 0), (0, 1), (1, 1)]
    """
    L = check_degree(scattering_degree, "scattering_degree")
    J = check_degree(output_degree, "output_degree")
    L_A = check_degree(acceptance_degree, "acceptance_degree")
    if L_A > L:
        raise ValueError("acceptance_degree must not exceed scattering_degree")
    if not np.isfinite(omega_per_ns):
        raise ValueError("Frequency must be finite")
    N = max(L, J)
    k_per_m = np.asarray(k_per_m, dtype=float)
    d0_per_m = complex_extinction(medium, omega_per_ns)
    ratios = free_tail_ratios_m(k_per_m=k_per_m, d0_per_m=d0_per_m, degree=N, max_m=L_A,
                                backend=backend, report=report)
    gamma_all = scattering_eigenvalues(medium, L)
    first, multiple = {}, {}
    for m in range(L_A + 1):
        size = L + 1 - m
        gamma = gamma_all[m:]
        tail = ratios[:, m, L]
        no_scattering = np.zeros(size)
        unit = np.zeros((len(k_per_m), size), dtype=complex)
        for lam in range(m, L_A + 1):
            # the three solves of the row lam
            unit[:] = 0.0
            unit[:, lam - m] = 1.0
            free = solve_tail_system_m(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail,
                                       gamma=no_scattering, rhs=unit, m=m)
            low_first = solve_tail_system_m(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail,
                                            gamma=no_scattering, rhs=free * gamma, m=m)
            low_multiple = solve_tail_system_m(k_per_m=k_per_m, d0_per_m=d0_per_m, tail=tail,
                                               gamma=gamma, rhs=low_first * gamma, m=m)

            # degrees above L from the free ratios of the block
            for rows, low in ((first, low_first), (multiple, low_multiple)):
                full = np.zeros((len(k_per_m), N + 1), dtype=complex)
                full[:, m:L + 1] = low
                if N > L:
                    full[:, L + 1:] = extend_above_truncation(
                        low, ratios[:, m], scattering_degree=L, highest_degree=N)
                rows[(m, lam)] = full
    return ResolventRows(first, multiple)
