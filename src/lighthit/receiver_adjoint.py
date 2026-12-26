r"""The OM as a source of importance: adjoint transport outside the glass sphere.

Why
---
The response of an OM to a photon at a point :math:`\mathbf x` moving along
:math:`\hat s` is a function of :math:`(\mathbf x, \hat s)` that obeys the
transport equation with the roles of source and detector exchanged (the
adjoint equation). One solve for the OM gives its response to every source
point and direction; outside the sphere the problem depends on the distance
:math:`r` from the centre only, so the solve is one-dimensional in
:math:`r`. This module solves it by orders of scattering, with the glass as
the boundary where photons stop at their first entry. Its tables
(:func:`first_entry_cache`) have the layout of the point-receiver tables of
:mod:`lighthit.directional` and are an independent construction of orders 1
and :math:`\ge 2` at the glass; the routes use the boundary vertex of
:mod:`lighthit.receiver_vertex`, which reuses the exterior solve of this
module (:func:`solve_exterior`) on the glass only.

Reciprocity
-----------
Let :math:`\psi^\dagger(\mathbf x, \hat s; \omega)` be the expected signal
of the OM (first entries into the glass weighted with the acceptance
:math:`A(\hat s)`, as a spectrum :math:`\int e^{i\omega t}\,dt`) of one
photon at :math:`\mathbf x` moving along :math:`\hat s`. Over a step
:math:`ds` the photon survives with :math:`e^{-\mu_t ds}`, its clock
advances by :math:`ds/v`, or it scatters with the probability
:math:`\mu_s ds`:

.. math::
    \psi^\dagger(\mathbf x, \hat s) = e^{-\sigma_t ds}\,\psi^\dagger(\mathbf x + \hat s\,ds, \hat s)
    + \mu_s ds \int p(\hat s\cdot\hat s')\,\psi^\dagger(\mathbf x, \hat s')\,d\hat s',
    \qquad \sigma_t = \mu_t - \frac{i\omega}{v},

so that

.. math::
    \hat s\cdot\nabla\psi^\dagger = \sigma_t\,\psi^\dagger
    - \mu_s \int p(\hat s\cdot\hat s')\,\psi^\dagger(\hat s')\,d\hat s' ,

with :math:`\psi^\dagger = A(\hat s)` on the glass for a photon moving
inward (it enters now) and :math:`\psi^\dagger \to 0` far away for a photon
moving outward. The signal of any source :math:`q(\mathbf x, \hat s)`
(photons per volume and solid angle) is
:math:`\int q\,\psi^\dagger\,d^3x\,d\hat s`. Reversing every path,
:math:`\psi^\dagger(\mathbf x, \hat s)` is also the radiance at
:math:`\mathbf x` in the direction :math:`-\hat s` of an OM that emits
light with the angular distribution :math:`A` from its glass; this is the
reciprocity that ``tests/test_receiver_adjoint.py`` checks against the
forward pencils of :mod:`lighthit.receiver_first`.

**Normalisation.** :math:`\psi^\dagger` is dimensionless: the expected
signal per photon, with :math:`A` dimensionless on the glass. The stored
moments :math:`h_{mj}` are those of :math:`\psi^\dagger/(\pi R^2)` for the
acceptance :math:`A = \alpha_\lambda Y_\lambda^m`, in m\ :sup:`-2`: the
signal per photon and per unit collection area :math:`\pi R^2`, as the
profiles of :mod:`lighthit.receiver_first`. In the reversed picture
:math:`A` is the radiance that the emitting OM sends out of its glass, so the
photons that cross a glass element per unit area carry the flux
:math:`|\mu|\,A`; this is the vertex :math:`D = |\mu|A` of
:mod:`lighthit.receiver_vertex`.

Notation
--------
=============================  ============================  ===========================================
symbol                         name in the code              unit
=============================  ============================  ===========================================
:math:`R`                      ``glass_radius_m``            m
:math:`r`                      ``radii_m``                   m, from the centre
:math:`\mu,\ \varphi`          direction in the local frame  :math:`\mu = \hat s\cdot\hat r`
:math:`\lambda`                ``acceptance_degree``         degree of the acceptance
:math:`m`                      ``modes[:, 0]``               :math:`0..\lambda`
:math:`j`                      ``modes[:, 1]``               :math:`m..m+2p-1`
:math:`p`                      ``angular_pairs``             1
:math:`\bar P_j^m`             :func:`normalized_legendre`   :math:`\int_{-1}^1 (\bar P_j^m)^2 d\mu = 1`
:math:`h_{mj}(r)`              ``components[:, i, n]``       m\ :sup:`-2`, order :math:`n`
:math:`\mu_t,\ \mu_s,\ \mu_a`  ``medium.extinction_per_m``,  1/m, :math:`\mu_t = \mu_s + \mu_a`
                               ``scattering_per_m``,
                               ``absorption_per_m``
:math:`v`                      ``medium.speed_m_per_ns``     m/ns, the speed of light
:math:`\nu`                    ``incidence_cosine``          1, cosine to the inward normal
:math:`\omega`                 ``omega_per_ns``              rad/ns
:math:`\sigma_t,\ \sigma_a`    ``sigma_t_per_m``,            1/m, :math:`\mu_t - i\omega/v`,
                               ``sigma_a_per_m``             :math:`\mu_a - i\omega/v`
:math:`g`                      ``medium.g``                  1
:math:`\gamma_j`               ``gamma_per_m``               :math:`\mu_s g^j`, 1/m
:math:`\Gamma`                 ``gamma_per_m``               :math:`\mathrm{diag}(\gamma_j)`, 1/m
:math:`c_{\lambda m}`          :func:`rotation_coupling`     1
:math:`M,\ B`                  ``streaming``, ``angular``    Galerkin matrices
:math:`L`                      ``local_matrix``              box-scheme matrix, 1/m
:math:`r_{hi},\ r_{out}`       ``farthest_m``, last radius   m
:math:`\epsilon`               ``exterior_relative_bound``   1, step 1
:math:`\epsilon_c`             ``collision_relative_bound``  1, step 6
=============================  ============================  ===========================================

Method
------
**Local frame.** At :math:`\mathbf x = r\hat r` the direction is
:math:`(\mu, \varphi)` about :math:`\hat r`. An acceptance of degree
:math:`\lambda` is :math:`\alpha_\lambda\sum_m Y_\lambda^m(\hat s)\,Y_\lambda^m(\hat\ell)`
(addition theorem, :math:`\alpha_\lambda = 4\pi/(2\lambda+1)`); by the
rotational symmetry its response has, for every local component
:math:`m = 0..\lambda`, the azimuth :math:`\cos m\varphi`:

.. math::
    \frac{\psi^\dagger(r, \mu, \varphi)}{\pi R^2} = \sum_{m=0}^{\lambda}\sum_{j=m}^{m+2p-1}
    h_{mj}(r)\,\bar P_j^m(\mu)\cos m\varphi .

**Galerkin equations.** Along a straight flight :math:`\mu` changes as
:math:`d\mu/ds = (1-\mu^2)/r`, and the local frame turns, which mixes the
components :math:`m` of the acceptance through the rotation generators of
degree :math:`\lambda`. Projected on :math:`\bar P_i^m`:

.. math::
    M\,h' + \frac{1}{r}\,B\,h - \sigma_t\,h + \Gamma\,h = 0,

.. math::
    M_{(m,i),(m,j)} = \int_{-1}^{1} \mu\,\bar P_i^m \bar P_j^m\,d\mu, \qquad
    B_{(m,i),(m,j)} = \int_{-1}^{1} (1-\mu^2)\,\bar P_i^m\,\frac{d\bar P_j^m}{d\mu}\,d\mu,

.. math::
    B_{(m,i),(m+1,j)} = -c_{\lambda m}\int_{-1}^{1}\sqrt{1-\mu^2}\,\bar P_i^m \bar P_j^{m+1}\,d\mu, \qquad
    B_{(m,i),(m-1,j)} = +c_{\lambda,m-1}\int_{-1}^{1}\sqrt{1-\mu^2}\,\bar P_i^m \bar P_j^{m-1}\,d\mu,

:math:`c_{\lambda m} = \tfrac12\sqrt{(\lambda-m)(\lambda+m+1)}` (times
:math:`\sqrt2` at :math:`m = 0` for real harmonics, in both directions of the
coupling 0-1), and
:math:`\Gamma = \mathrm{diag}(\mu_s g^j)` the HG scattering, diagonal in
Legendre degree (:func:`scattering_eigenvalues`). :func:`galerkin_operators`
builds :math:`M` and :math:`B`; ``tests/test_receiver_adjoint.py`` checks
them on the exact moments of free rays.

*The rotation term.* While the photon moves by :math:`ds`, the radial
direction :math:`\hat r` turns by the angle :math:`\sqrt{1-\mu^2}\,ds/r` (the
transverse part of the motion over the distance to the centre), and with it
the local frame in which :math:`Y_\lambda^m(\hat s)` and the :math:`\cos m\varphi`
are taken. The acceptance :math:`\alpha_\lambda\sum_m Y_\lambda^m(\hat s)Y_\lambda^m(\hat\ell)`
is a function of degree :math:`\lambda`, so the turn mixes its components
:math:`m` by the generator of rotations of that degree. The generator has the
matrix elements :math:`\pm\tfrac12\sqrt{(\lambda-m)(\lambda+m+1)}` between
:math:`m` and :math:`m+1` (half of the ladder-operator elements
:math:`\sqrt{(\lambda-m)(\lambda+m+1)}`, as the generator of a rotation is
:math:`(L_+ - L_-)/2i`); in real harmonics it is antisymmetric and the
elements with :math:`m = 0` carry :math:`\sqrt2`. Multiplying by
:math:`\sqrt{1-\mu^2}/r` and projecting on :math:`\bar P_i^m` gives the
:math:`\sqrt{1-\mu^2}` integrals of :math:`B` (:func:`rotation_coupling`).
The signs are fixed by the free-ray test, which compares :math:`M h' + Bh/r`
with the exact moments of rays.

**Orders.** :math:`\psi^\dagger = \sum_n \psi_n^\dagger` by the number of
scatterings still to come. Order 0 is the direct flight to the glass,
:math:`A(\hat s)\,e^{-\sigma_t\ell}` on the rays that hit it after
:math:`\ell`. Order :math:`n \ge 1` solves the equation without
:math:`\Gamma` and with the source :math:`\Gamma h_{n-1}`, and vanishes on
the glass for inward directions: a photon that is entering scatters no more.
:func:`solve_exterior` runs the steps in this order:

1. **Exterior radius and grid** (:func:`exterior_radius_m`, :func:`radial_grid`). A path from
   :math:`r \le r_{hi}` that reaches :math:`r_{out}` and returns to the
   glass is at least :math:`2r_{out} - r_{hi} - R` long; absorption alone
   suppresses it by :math:`\epsilon` relative to the light
   :math:`R^2 e^{-\mu_a r_{hi}}/(4r_{hi}^2)` of the sphere at :math:`r_{hi}`
   (stricter than the :math:`e^{-\mu_a(r_{hi}-R)}` of step 6 by
   :math:`e^{-\mu_a R}`, so the bound serves both) if

   .. math::
       r_{out} = r_{hi} + \frac R2 + \frac{1}{2\mu_a}\ln\frac{4 r_{hi}^2}{R^2\epsilon} ,

   independently of the scattering. The grid is
   :math:`r_i = R\,(r_{out}/R)^{t_i^{\kappa}}`, :math:`t_i` uniform on
   :math:`[0, 1]`: geometric for :math:`\kappa = 1`, denser at the glass for
   :math:`\kappa > 1`.
2. **Envelope** (:func:`complex_rates`). Every path from :math:`r` to the glass is at least
   :math:`r - R` long, so :math:`h = e^{-\sigma_a (r-R)}\tilde h`; steps 3-6
   work with the slowly varying :math:`\tilde h`, whose equation has
   :math:`-\sigma_a M` added. The factor holds absorption alone: with the
   extinction in it the multiple-scattering envelope would grow
   exponentially in water of high albedo.
3. **Order 0** (:func:`ballistic_moments`, :func:`direct_flight`), exact in angle.
4. **Radial system** (:func:`factor_radial_system`, with
   :func:`scattering_eigenvalues` for :math:`\Gamma`). The box scheme on
   every interval :math:`[r_i, r_{i+1}]`,

   .. math::
       M\,\frac{\tilde h_{i+1} - \tilde h_i}{\Delta_i}
       + \Big(\frac{B}{\bar r_i} + L\Big)\frac{\tilde h_i + \tilde h_{i+1}}{2} = s_{i+1/2},
       \qquad L = -\sigma_a M - \sigma_t + \Gamma_{\text{if summed}},

   closed by the characteristics of :math:`M = U E U^T`: the incoming ones
   (:math:`E < 0`, into the glass) vanish at :math:`R`, the outgoing ones
   at :math:`r_{out}`. Each block of :math:`m` has an even number
   :math:`2p` of degrees, so :math:`M` has no zero eigenvalue and exactly
   half of the conditions sit at each end. The sparse system is factored
   once (SuperLU).
5. **Order 1** (:func:`next_order`): one solve with the source
   :math:`-\Gamma(\tilde h_0(r_i) + \tilde h_0(r_{i+1}))/2`.
6. **Order** :math:`\ge 2` (:func:`collision_terms`,
   :func:`orders_beyond_first`): either the series
   of further solves with the same factor, stopped where the remaining
   orders are below ``collision_relative_bound``, or one solve with
   :math:`\Gamma` in the matrix (a second factorization), whichever costs
   fewer operations. A block-tridiagonal LU with blocks :math:`n \times n`
   costs about :math:`P n^3`, one triangular solve about :math:`P n^2`; the
   series needs :math:`K` solves, so it is cheaper when :math:`K < n`
   (:func:`series_cost_is_lower`).
7. **Back from the envelope**: :math:`h = e^{-\sigma_a(r-R)}\tilde h`,
   unless the caller asks for :math:`\tilde h` (``factored=True``).

Approximations: angular Galerkin truncation at :math:`2p` degrees per
:math:`m`; second-order radial differences; the exterior radius and the
collision series bounded as above. ``docs/receiver-surface.md`` places these
tables among the orders of the routes.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict
from functools import lru_cache
from time import perf_counter
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu

from .cache import CacheGrid
from .directional import CouplingTable, DirectionalCache
from .green import SolverSettings
from .medium import Medium
from .receiver import SphereSurface

#: Column ordering of the sparse LU factorization (scipy's default for ``splu``).
LINEAR_ORDERING = 'COLAMD'

#: Matrix entries below this are quadrature round-off of zero integrals. At
#: the default 96 pairs the Gauss sums of integrals that are zero come out
#: up to 2e-12 (lambda = 3; 7e-13 at lambda = 0), while the smallest entry
#: of the stencil of M is 0.33; so the threshold only cleans the zero
#: integrals and no entry of the stencil is near it. B has entries up to 97
#: (lambda = 3). Measured by the test ``test_round_off_thresholds_sit_in_a_gap``.
ROUND_OFF = 1e-12

#: Entries of the characteristic vectors below this are dropped from the
#: boundary rows. The vectors are the unit eigenvectors of M; their entries
#: are either exactly zero (parity) or above 3.7e-7 (lambda = 3, 96 pairs),
#: so the threshold sits in an empty gap. Measured by the same test.
BOUNDARY_ROUND_OFF = 1e-13


def _is_integer(value: object) -> bool:
    """True for ``int`` and numpy integers, False for ``bool`` and everything else."""
    if isinstance(value, (bool, np.bool_)):
        return False
    return isinstance(value, (int, np.integer))


def _require_integer(name: str, value: object, minimum: int) -> None:
    """Raise ``ValueError`` unless ``value`` is an integer :math:`\\ge` ``minimum``."""
    if not _is_integer(value) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')


def _require_open_unit_interval(name: str, value: float) -> None:
    """Raise ``ValueError`` unless ``value`` is finite and in :math:`(0, 1)`."""
    if not np.isfinite(value) or not 0 < value < 1:
        raise ValueError(f'{name} must be in (0,1)')


def _require_collision_solver(collision_solver: str) -> None:
    """Raise ``ValueError`` unless ``collision_solver`` is ``'auto'``, ``'series'`` or ``'direct'``."""
    if collision_solver not in ('auto', 'series', 'direct'):
        raise ValueError('collision_solver must be auto, series or direct')


@dataclass(frozen=True)
class SphereTransportConfig:
    r"""Resolutions of :func:`first_entry_cache`; none of them is a physical cutoff.

    Attributes
    ----------
    angular_pairs : int
        :math:`p`: :math:`2p` Legendre degrees :math:`m..m+2p-1` for every
        :math:`m`; all HG eigenvalues up to that degree are used. Must
        exceed half the stored source degree.
    radial_nodes : int
        Nodes of the radial grid from :math:`R` to :math:`r_{out}`.
    ballistic_quadrature : int
        Gauss-Legendre nodes over the visible cap in order 0.
    exterior_relative_bound : float
        :math:`\epsilon` of the exterior radius (step 1).
    collision_relative_bound : float
        Bound of the omitted orders of the collision series (step 6).
    collision_solver : str
        ``'series'``, ``'direct'`` or ``'auto'`` (the cheaper one).

    Notes
    -----
    Reasons of the defaults, measured by
    ``PYTHONPATH=src python scripts/glass_entry_settings.py adjoint`` (the
    script scans the pairs 24, 96 and 192 and the radial nodes itself) in the
    synthetic medium (:math:`g = 0.9`) with :math:`R = 0.216` m:

    * ``angular_pairs = 96``: the :math:`2p = 192` degrees keep the HG
      eigenvalues down to :math:`g^{191} = 1.8\times10^{-9}` at
      :math:`g = 0.9`. Against forward pencils (reciprocity, order 1 at
      3 m, ``adjoint``; 64 Gauss nodes in :math:`\mu` on each side of the
      glass cone, which 128 nodes change by 0.01-0.12 %) the moments
      :math:`j \le 3` agree within 0.12-0.57 % at :math:`g = 0`,
      0.015-0.043 % at :math:`g = 0.5` and 0.75-0.88 % at :math:`g = 0.9`.
      With 24 pairs this is 0.3-1.1 %, 0.4-1.5 % and 7.5-11 %, with 192
      pairs 0.05-0.26 %, 0.007-0.024 % and 0.24-0.29 %.
    * ``radial_nodes = 600``: 1200 nodes change orders 1 and :math:`\ge 2`
      by 1 % at 0.3-30 m (96 pairs, ``adjoint``).
    * ``ballistic_quadrature = 64``: 512 nodes change order 0 by
      :math:`3\times10^{-15}` at 0.3-30 m.
    * ``exterior_relative_bound`` and ``collision_relative_bound``
      :math:`= 10^{-10}`: bounds of truncations, set far below the
      discretisation errors above so that they add nothing to them.
    * ``collision_solver = 'auto'`` takes the cheaper of two solvers that
      agree to :math:`10^{-9}` (``tests/test_receiver_adjoint.py``).
    * Next to the glass the response jumps with the angle at the edge of the
      sphere, and a finite Legendre series makes the angular mean of orders 1
      and :math:`\ge 2` negative there (``near_glass``; synthetic medium, 600
      radial nodes): with 24 pairs up to 0.112 and 0.401 m from the glass,
      with 96 pairs up to 0.005 and 0.033 m, with 192 pairs order 1 on the
      glass only. The values are kept as they are, since a cut at zero would
      hide the error and change the sum of the orders;
      :func:`first_entry_cache` warns when a radius of its table lies there.
    * The smallest accepted values (2 angular pairs, 16 radial nodes, 4
      ballistic nodes) are guards, not derived limits: they are the smallest
      grids on which the tests and examples of this module run.

    Example
    -------
    >>> SphereTransportConfig().radial_nodes
    600
    >>> SphereTransportConfig(angular_pairs=1)
    Traceback (most recent call last):
    ValueError: angular_pairs must be an integer >= 2
    """
    angular_pairs: int = 96
    radial_nodes: int = 600
    ballistic_quadrature: int = 64
    exterior_relative_bound: float = 1e-10
    collision_relative_bound: float = 1e-10
    collision_solver: str = 'auto'

    def __post_init__(self) -> None:
        _require_integer('angular_pairs', self.angular_pairs, minimum=2)
        _require_integer('radial_nodes', self.radial_nodes, minimum=16)
        _require_integer('ballistic_quadrature', self.ballistic_quadrature, minimum=4)
        _require_open_unit_interval('exterior_relative_bound', self.exterior_relative_bound)
        _require_open_unit_interval('collision_relative_bound', self.collision_relative_bound)
        _require_collision_solver(self.collision_solver)


@dataclass(frozen=True)
class AngularOperators:
    r"""Galerkin matrices of the streaming operator for one acceptance degree.

    Attributes
    ----------
    modes : (n, 2) int array
        :math:`(m, j)` of every unknown, :math:`m = 0..\lambda`,
        :math:`j = m..m+2p-1`, blocks of :math:`m` in order.
    streaming : (n, n) array
        :math:`M`, block diagonal in :math:`m`, tridiagonal in :math:`j`.
    angular : (n, n) array
        :math:`B`, couples :math:`j \pm 1` and :math:`m, m \pm 1`.
    """
    modes: np.ndarray
    streaming: np.ndarray
    angular: np.ndarray


@dataclass(frozen=True)
class ExteriorSolution:
    r"""The importance outside the glass by order of scattering (:func:`solve_exterior`).

    Attributes
    ----------
    radii_m : (P,) array
        Radial grid :math:`r_i`, from :math:`R` to :math:`r_{out}`, m.
    modes : (n, 2) int array
        :math:`(m, j)` of :class:`AngularOperators`.
    components : (P, n, 3) complex array
        :math:`h_{mj}(r_i)` of orders 0, 1 and :math:`\ge 2`, m\ :sup:`-2`;
        the envelope :math:`\tilde h` if ``factored``.
    report : dict
        ``collision_solver``, ``first_omitted_collision``,
        ``collision_relative_bound`` and the times and sizes of the
        factorizations.
    factored : bool
        ``True`` if ``components`` hold the envelope :math:`\tilde h`
        (without :math:`e^{-\sigma_a(r-R)}`), ``False`` if they hold :math:`h`.
    """
    radii_m: np.ndarray
    modes: np.ndarray
    components: np.ndarray
    report: dict
    factored: bool = False


@dataclass(frozen=True)
class ComplexRates:
    r"""The attenuation rates of a photon whose clock is a phase :math:`e^{i\omega t}`.

    Attributes
    ----------
    sigma_t_per_m : complex
        :math:`\sigma_t = \mu_t - i\omega/v`, 1/m.
    sigma_a_per_m : complex
        :math:`\sigma_a = \mu_a - i\omega/v`, 1/m.
    """
    sigma_t_per_m: complex
    sigma_a_per_m: complex


def complex_rates(medium: Medium, omega_per_ns: float) -> ComplexRates:
    r"""The rates :math:`\sigma_t = \mu_t - i\omega/v` and :math:`\sigma_a = \mu_a - i\omega/v`.

    A photon that advances by :math:`ds` ages by :math:`ds/v`, so the spectrum
    :math:`\int e^{i\omega t}\,dt` multiplies its survival :math:`e^{-\mu_t ds}`
    by :math:`e^{i\omega\,ds/v}`: the extinction acquires the imaginary part
    :math:`-\omega/v`. The envelope of step 2 uses the same shift with the
    absorption alone.

    Parameters
    ----------
    medium : Medium
        The water: :math:`\mu_t`, :math:`\mu_a` and the speed :math:`v`.
    omega_per_ns : float
        :math:`\omega`, rad/ns.

    Returns
    -------
    ComplexRates

    Example
    -------
    At :math:`\omega = 0` the rates are the real attenuation coefficients;
    at :math:`\omega = v` the imaginary part is :math:`-1` per metre:

    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> complex_rates(medium, 0.0).sigma_t_per_m == medium.extinction_per_m
    True
    >>> rates = complex_rates(medium, medium.speed_m_per_ns)
    >>> rates.sigma_a_per_m.imag, rates.sigma_a_per_m.real == medium.absorption_per_m
    (-1.0, True)
    """
    shift_per_m = 1j * omega_per_ns / medium.speed_m_per_ns
    return ComplexRates(sigma_t_per_m=medium.extinction_per_m - shift_per_m,
                        sigma_a_per_m=medium.absorption_per_m - shift_per_m)


def scattering_eigenvalues(medium: Medium, modes: np.ndarray,
                           scattering_degree: int | None = None) -> np.ndarray:
    r"""The HG scattering rates :math:`\gamma_j = \mu_s g^j` of every unknown :math:`(m, j)`.

    The Henyey-Greenstein phase function is diagonal in Legendre degree: its
    eigenvalue at degree :math:`j` is :math:`g^j`, the same for every
    :math:`m`. With ``scattering_degree`` :math:`J` the eigenvalues of
    degrees :math:`j > J` are set to zero, as the point resolvent of
    :mod:`lighthit.angular` does.

    Parameters
    ----------
    medium : Medium
        :math:`\mu_s` and :math:`g`.
    modes : (n, 2) int array
        :math:`(m, j)` of :class:`AngularOperators`.
    scattering_degree : int, optional
        :math:`J`; all degrees are kept if omitted.

    Returns
    -------
    (n,) array
        :math:`\gamma_j`, 1/m.

    Example
    -------
    >>> from dataclasses import replace
    >>> from lighthit.medium import synthetic_medium
    >>> medium = replace(synthetic_medium(), scattering_per_m=0.5, g=0.5)
    >>> modes = np.array([[0, 0], [0, 1], [0, 2], [0, 3]])
    >>> scattering_eigenvalues(medium, modes).tolist()
    [0.5, 0.25, 0.125, 0.0625]
    >>> scattering_eigenvalues(medium, modes, scattering_degree=1).tolist()
    [0.5, 0.25, 0.0, 0.0]
    """
    degree = modes[:, 1]
    coefficients = medium.phase_function.legendre_coefficients(int(degree.max(initial=0)))
    gamma_per_m = medium.scattering_per_m * coefficients[degree]
    if scattering_degree is None:
        return gamma_per_m
    return np.where(modes[:, 1] <= scattering_degree, gamma_per_m, 0.)


def normalized_legendre(mu: np.ndarray, m: int, degrees: np.ndarray) -> np.ndarray:
    r"""Normalised associated Legendre functions :math:`\bar P_j^m(\mu)`, without the Condon-Shortley phase.

    .. math::
        \int_{-1}^{1} \bar P_i^m \bar P_j^m\, d\mu = \delta_{ij}, \qquad
        \bar P_m^m = \frac{1}{\sqrt2}\prod_{i=1}^{m}\sqrt{\frac{2i+1}{2i}}\,(1-\mu^2)^{m/2},

    :math:`\bar P_{m+1}^m = \sqrt{2m+3}\,\mu\,\bar P_m^m` and, for
    :math:`j \ge m+2`,

    .. math::
        \bar P_j^m = a_j\,\mu\,\bar P_{j-1}^m - b_j\,\bar P_{j-2}^m, \quad
        a_j = \sqrt{\frac{4j^2-1}{j^2-m^2}}, \quad
        b_j = \sqrt{\frac{(2j+1)((j-1)^2-m^2)}{(2j-3)(j^2-m^2)}} .

    One recurrence serves all requested degrees: evaluating each degree on
    its own would repeat it quadratically on the large grids of the glass.

    Parameters
    ----------
    mu : (Q,) array
        :math:`\mu \in [-1, 1]`.
    m : int
        Order :math:`m \ge 0`.
    degrees : (D,) int array
        Degrees :math:`j \ge m`.

    Returns
    -------
    (Q, D) array

    Example
    -------
    :math:`\bar P_0^0 = 1/\sqrt2` and :math:`\bar P_1^0 = \sqrt{3/2}\,\mu`, so
    at :math:`\mu = 1/2` the values are 0.707107 and 0.612372:

    >>> np.round(normalized_legendre(np.array([0.5]), 0, np.array([0, 1])), 6).tolist()
    [[0.707107, 0.612372]]

    The functions are orthonormal on :math:`[-1, 1]`:

    >>> x, w = leggauss(8)
    >>> P = normalized_legendre(x, 1, np.arange(1, 4))
    >>> bool(np.allclose(P.T @ (w[:, None] * P), np.eye(3), rtol=0, atol=1e-12))
    True
    """
    mu = np.asarray(mu)
    degrees = np.asarray(degrees, int)
    top = int(degrees.max())
    values = np.empty((len(mu), top - m + 1))
    # j = m: the diagonal P_m^m
    diagonal = np.full(len(mu), 1 / np.sqrt(2.))
    sine = np.sqrt(np.maximum(0., (1 - mu) * (1 + mu)))
    for i in range(1, m + 1):
        diagonal *= np.sqrt((2 * i + 1) / (2 * i)) * sine
    values[:, 0] = diagonal
    # j = m + 1, then the recurrence in j
    if top > m:
        values[:, 1] = np.sqrt(2 * m + 3) * mu * diagonal
    for j in range(m + 2, top + 1):
        a_j = np.sqrt((4 * j * j - 1) / (j * j - m * m))
        b_j = np.sqrt((2 * j + 1) * ((j - 1) ** 2 - m * m) / ((2 * j - 3) * (j * j - m * m)))
        values[:, j - m] = a_j * mu * values[:, j - m - 1] - b_j * values[:, j - m - 2]
    return values[:, degrees - m]


def harmonic_norm(m: int) -> float:
    r"""The norm :math:`N_m` of the azimuth :math:`\cos m\varphi`: :math:`\sqrt{2\pi}` at :math:`m = 0`, :math:`\sqrt\pi` otherwise.

    :math:`\int_0^{2\pi}\cos^2 m\varphi\,d\varphi` is :math:`2\pi` for
    :math:`m = 0` and :math:`\pi` for :math:`m \ge 1`; the real harmonic of
    order :math:`m` is :math:`\bar P_j^m(\mu)\cos m\varphi / N_m`.

    Example
    -------
    >>> round(float(harmonic_norm(0) ** 2 / harmonic_norm(1) ** 2), 12)
    2.0
    """
    return np.sqrt(2 * np.pi) if m == 0 else np.sqrt(np.pi)


def rotation_coupling(acceptance_degree: int) -> np.ndarray:
    r"""The antisymmetric matrix of the frame rotation between the components :math:`m` and :math:`m+1`.

    .. math::
        K_{m,\,m+1} = -c_{\lambda m}, \quad K_{m+1,\,m} = +c_{\lambda m}, \quad
        c_{\lambda m} = \tfrac12\sqrt{(\lambda-m)(\lambda+m+1)}\times
        \begin{cases}\sqrt2 & m = 0\\ 1 & m \ge 1\end{cases}

    Row :math:`m` and column :math:`m'` of :math:`K` is the sign and size
    with which the component :math:`m'` enters the equation of the component
    :math:`m` in :math:`B`. The factor :math:`\tfrac12\sqrt{(\lambda-m)(\lambda+m+1)}`
    is the matrix element of the rotation generator of degree :math:`\lambda`
    (ladder operator over two), and :math:`\sqrt2` at :math:`m = 0` is the
    ratio of the norms of the real harmonics :math:`Y_\lambda^0` and
    :math:`Y_\lambda^1`. The sign is fixed by the free-ray test of
    ``tests/test_receiver_adjoint.py``.

    Parameters
    ----------
    acceptance_degree : int
        :math:`\lambda`.

    Returns
    -------
    (lambda + 1, lambda + 1) array
        :math:`K`; the zero matrix for :math:`\lambda = 0`.

    Example
    -------
    For :math:`\lambda = 1` the only coupling is :math:`c_{10} = \tfrac12\sqrt{1\cdot2}\sqrt2 = 1`:

    >>> rotation_coupling(1).round(12).tolist()
    [[0.0, -1.0], [1.0, 0.0]]
    >>> rotation_coupling(0).tolist()
    [[0.0]]
    """
    degree_lambda = acceptance_degree
    coupling = np.zeros((degree_lambda + 1, degree_lambda + 1))
    for m in range(degree_lambda):
        ladder_element = np.sqrt((degree_lambda - m) * (degree_lambda + m + 1))
        c_lambda_m = .5 * ladder_element * (np.sqrt(2) if m == 0 else 1)
        coupling[m, m + 1] = -c_lambda_m
        coupling[m + 1, m] = c_lambda_m
    return coupling


def _legendre_derivative(basis: np.ndarray, mu: np.ndarray, m: int, pairs: int) -> np.ndarray:
    r""":math:`d\bar P_j^m/d\mu` at the nodes, columns :math:`j = m..m+2p-1` (formula of :func:`galerkin_operators`)."""
    j = np.arange(m, m + 2 * pairs)
    lower = np.zeros_like(basis)
    valid = j > m
    j_valid = j[valid]
    ratio = np.sqrt((2 * j_valid + 1) / (2 * j_valid - 1) * (j_valid - m) / (j_valid + m))
    lower[:, valid] = basis[:, :-1] * ratio
    return ((j + m) * lower - j * mu[:, None] * basis) / (1 - mu[:, None] ** 2)


def _keep_stencil(matrix: np.ndarray, modes: np.ndarray, *, max_delta_m: int) -> None:
    r"""Zero the entries with :math:`|\Delta j| \ne 1` or :math:`|\Delta m| > ` ``max_delta_m``, and the round-off."""
    delta_j = abs(modes[:, 1, None] - modes[None, :, 1])
    delta_m = abs(modes[:, 0, None] - modes[None, :, 0])
    matrix[~((delta_j == 1) & (delta_m <= max_delta_m))] = 0
    matrix[abs(matrix) < ROUND_OFF] = 0


@lru_cache(maxsize=16)
def galerkin_operators(acceptance_degree: int, angular_pairs: int) -> AngularOperators:
    r"""The matrices :math:`M` and :math:`B` of the Galerkin equations (module docstring).

    .. math::
        M_{(m,i),(m,j)} = \int_{-1}^{1} \mu\,\bar P_i^m \bar P_j^m\,d\mu, \qquad
        B_{(m,i),(m,j)} = \int_{-1}^{1} (1-\mu^2)\,\bar P_i^m\,\frac{d\bar P_j^m}{d\mu}\,d\mu,

    .. math::
        B_{(m,i),(m',j)} = K_{m m'}\int_{-1}^{1}\sqrt{1-\mu^2}\,\bar P_i^m \bar P_j^{m'}\,d\mu,
        \quad m' = m \pm 1,

    with :math:`K` of :func:`rotation_coupling`: :math:`-c_{\lambda m}` for
    :math:`m' = m+1` and :math:`+c_{\lambda,m-1}` for :math:`m' = m-1`.

    The integrals use Gauss-Legendre with :math:`4p + 2\lambda + 4` nodes,
    exact for these polynomial integrands. The derivative is

    .. math::
        \frac{d\bar P_j^m}{d\mu} = \frac{(j+m)\,\bar P_{j-1}^m\sqrt{\frac{(2j+1)(j-m)}{(2j-1)(j+m)}}
        - j\mu\,\bar P_j^m}{1-\mu^2} .

    Entries outside the stencil (:math:`|\Delta j| = 1`; :math:`\Delta m = 0`
    for :math:`M`, :math:`|\Delta m| \le 1` for :math:`B`) and entries
    below :data:`ROUND_OFF` are set to zero.

    Parameters
    ----------
    acceptance_degree : int
        :math:`\lambda`.
    angular_pairs : int
        :math:`p`.

    Returns
    -------
    AngularOperators

    Example
    -------
    The eigenvalues of :math:`M` for :math:`m = 0`, :math:`2p = 2` are the
    Gauss nodes :math:`\pm 1/\sqrt3`:

    >>> operators = galerkin_operators(0, 1)
    >>> operators.modes.tolist(), np.round(np.linalg.eigvalsh(operators.streaming), 6).tolist()
    ([[0, 0], [0, 1]], [-0.57735, 0.57735])

    :math:`M_{01} = \int\mu\,\bar P_0^0\bar P_1^0\,d\mu = \sqrt{3}/3`:

    >>> round(float(operators.streaming[0, 1]), 6)
    0.57735
    """
    degree_lambda = acceptance_degree
    pairs = angular_pairs
    block = 2 * pairs
    # 1. unknowns (m, j) and the Gauss rule, exact for the integrands
    modes = np.array([(m, j) for m in range(degree_lambda + 1) for j in range(m, m + block)])
    n = len(modes)
    mu, weights = leggauss(4 * pairs + 2 * degree_lambda + 4)
    # 2. basis P_j^m at the nodes and its derivative d P_j^m/d mu
    basis = {m: normalized_legendre(mu, m, np.arange(m, m + block)) for m in range(degree_lambda + 1)}
    derivative = {m: _legendre_derivative(basis[m], mu, m, pairs) for m in range(degree_lambda + 1)}
    # 3. rotation couplings K[m, m'] between the components m and m' = m +- 1
    coupling = rotation_coupling(degree_lambda)
    # 4. M = int mu P_i P_j, B = int (1-mu^2) P_i dP_j/dmu + rotation terms
    M = np.zeros((n, n))
    B = np.zeros_like(M)
    for m in range(degree_lambda + 1):
        rows = slice(m * block, (m + 1) * block)
        M[rows, rows] = basis[m].T @ ((weights * mu)[:, None] * basis[m])
        B[rows, rows] = basis[m].T @ ((weights * (1 - mu ** 2))[:, None] * derivative[m])
        for m_column in range(degree_lambda + 1):
            if coupling[m, m_column]:
                columns = slice(m_column * block, (m_column + 1) * block)
                sine_overlap = basis[m].T @ ((weights * np.sqrt(1 - mu ** 2))[:, None] * basis[m_column])
                B[rows, columns] += coupling[m, m_column] * sine_overlap
    # 5. keep the stencil |delta j| = 1 and drop round-off
    _keep_stencil(M, modes, max_delta_m=0)
    _keep_stencil(B, modes, max_delta_m=1)
    return AngularOperators(modes=modes, streaming=M, angular=B)


@dataclass(frozen=True)
class DirectFlight:
    r"""The rays from radius :math:`r` that reach the glass, one row per radius and one column per incidence cosine.

    Attributes
    ----------
    mu : (P, V) array
        Direction cosine :math:`\mu = -|\mu|` to the outward radial direction.
    abs_mu : (P, V) array
        :math:`|\mu|`.
    path_m : (P, V) array
        Path :math:`\ell` to the glass, m.
    """
    mu: np.ndarray
    abs_mu: np.ndarray
    path_m: np.ndarray


def direct_flight(radii_m: np.ndarray, incidence_cosine: np.ndarray, *, glass_radius_m: float) -> DirectFlight:
    r"""Direction and path to the glass of the ray that arrives with the incidence cosine :math:`\nu`.

    .. math::
        |\mu| = \sqrt{1 - (R/r)^2 (1 - \nu^2)}, \qquad
        \ell = \frac{r^2 - R^2}{r|\mu| + R \nu}.

    Derivation. A ray from :math:`r` along :math:`\mu = -|\mu|` meets the
    sphere after :math:`\ell` with :math:`r^2 - 2r|\mu|\ell + \ell^2 = R^2`,
    that is :math:`\ell = r|\mu| - \sqrt{R^2 - r^2(1-\mu^2)}`. The cosine of
    its angle to the inward normal at the hit point is
    :math:`\nu = (r|\mu| - \ell)/R = \sqrt{R^2 - r^2(1-\mu^2)}/R`, which gives
    :math:`|\mu|` above. Then :math:`\ell = r|\mu| - R\nu`, and the code uses
    the equal form :math:`(r|\mu| - R\nu)(r|\mu| + R\nu) = r^2 - R^2` that has
    no cancellation at grazing incidence, :math:`\nu \to 0`, nor at
    :math:`r \to R`.

    Parameters
    ----------
    radii_m : (P,) array
        :math:`r \ge R`, m.
    incidence_cosine : (V,) array
        :math:`\nu \in [0, 1]`.
    glass_radius_m : float
        :math:`R`, m.

    Returns
    -------
    DirectFlight
        Arrays of shape ``(P, V)``.

    Example
    -------
    A ray from :math:`r = 2R` that hits the glass head-on (:math:`\nu = 1`)
    goes straight in, :math:`|\mu| = 1` and :math:`\ell = r - R`; one that
    grazes it (:math:`\nu = 0`) has :math:`|\mu| = \sqrt{1 - 1/4}` and
    :math:`\ell = (r^2 - R^2)/(r|\mu|)`:

    >>> flight = direct_flight(np.array([2.0]), np.array([1.0, 0.0]), glass_radius_m=1.0)
    >>> flight.abs_mu.round(6).tolist(), flight.path_m.round(6).tolist()
    ([[1.0, 0.866025]], [[1.0, 1.732051]])
    """
    r = radii_m[:, None]
    R = glass_radius_m
    abs_mu = np.sqrt(1 - (R / r) ** 2 * (1 - incidence_cosine * incidence_cosine))
    path_m = (r ** 2 - R ** 2) / (r * abs_mu + R * incidence_cosine)
    return DirectFlight(mu=-abs_mu, abs_mu=abs_mu, path_m=path_m)


def ballistic_moments(radii_m: np.ndarray, *, glass_radius_m: float, sigma_t_per_m: complex,
                      acceptance_degree: int, modes: np.ndarray,
                      quadrature_order: int = SphereTransportConfig.ballistic_quadrature,
                      sigma_a_per_m: complex | None = None) -> np.ndarray:
    r"""Step 3, order 0: Galerkin moments of the direct flight to the glass, exact in angle.

    A photon at :math:`r` that reaches the glass at the incidence cosine
    :math:`\nu` (to the inward normal) moves at :math:`\mu = -\sqrt{1 - (R/r)^2(1-\nu^2)}`
    and enters after :math:`\ell = (r^2 - R^2)/(r|\mu| + R\nu)`
    (:func:`direct_flight`). With
    :math:`|d\mu| = (R/r)^2\,\nu\,d\nu/|\mu|` and the collection area
    :math:`\pi R^2`,

    .. math::
        h_{mj}(r) = \frac{\alpha_\lambda}{N_m}\int_0^1 \frac{\nu\,d\nu}{|\mu|\,\pi r^2}\,
        e^{-\sigma_t\ell + \sigma_a(r-R)}\,\bar P_\lambda^m(\mu)\,\bar P_j^m(\mu),

    :math:`N_0 = \sqrt{2\pi}`, :math:`N_m = \sqrt\pi` (:func:`harmonic_norm`):
    the response to the acceptance :math:`\alpha_\lambda Y_\lambda^m` of a unit
    :math:`Y_\lambda^m(\hat\ell)`. The factor :math:`e^{\sigma_a(r-R)}` makes
    it the envelope of step 2; :math:`\sigma_a = 0` gives the importance
    itself.

    Parameters
    ----------
    radii_m : (P,) array
        :math:`r \ge R`, m.
    glass_radius_m : float
        :math:`R`, m.
    sigma_t_per_m : complex
        :math:`\sigma_t`, 1/m.
    acceptance_degree : int
        :math:`\lambda`.
    modes : (n, 2) int array
        :math:`(m, j)`.
    quadrature_order : int
        Gauss-Legendre nodes in :math:`\nu`; 512 against the default 64
        change :math:`h` by :math:`3\times10^{-15}`
        (:class:`SphereTransportConfig`).
    sigma_a_per_m : complex, optional
        :math:`\sigma_a` of the envelope; :math:`\sigma_t` if omitted. With
        :math:`\sigma_a = \sigma_t` the envelope :math:`\tilde h` obeys
        :math:`M\tilde h' + B\tilde h/r - \sigma_t(M + 1)\tilde h = 0` for free
        rays (the test of the streaming equation uses this default). The
        importance itself needs ``sigma_a_per_m=0``.

    Returns
    -------
    (P, n) complex array

    Example
    -------
    Without attenuation the moment :math:`h_{00}` of an isotropic
    acceptance is :math:`\sqrt{8\pi}` times the visible solid angle over
    :math:`4\pi \cdot \pi R^2`. For :math:`\lambda = 0` the factor is
    :math:`(\alpha_0/N_0)(\bar P_0^0)^2 = (4\pi/\sqrt{2\pi})/2`, and
    :math:`\int\nu\,d\nu/|\mu| = (r/R)^2\int|d\mu| = (r/R)^2\,\Omega/2\pi`
    with the solid angle :math:`\Omega = 2\pi(1-\sqrt{1-R^2/r^2})` of the
    glass, so :math:`h_{00} = \Omega/(\sqrt{2\pi}\,\pi R^2)
    = \sqrt{8\pi}\,\Omega/(4\pi\cdot\pi R^2)`:

    >>> modes = galerkin_operators(0, 2).modes
    >>> h = ballistic_moments(np.array([2.0]), glass_radius_m=1.0, sigma_t_per_m=0j,
    ...                       acceptance_degree=0, modes=modes)
    >>> solid_angle = 2 * np.pi * (1 - np.sqrt(1 - 1 / 4))
    >>> round(float(h[0, 0].real / np.sqrt(8 * np.pi) / (solid_angle / (4 * np.pi * np.pi))), 12)
    1.0
    """
    r = radii_m
    R = glass_radius_m
    degree_lambda = acceptance_degree
    if sigma_a_per_m is None:
        sigma_a_per_m = sigma_t_per_m
    # 1. Gauss rule in the incidence cosine nu on [0, 1]
    x, weights = leggauss(quadrature_order)
    incidence_cosine = (x + 1) / 2
    weights = weights / 2
    # 2. direction mu and path l to the glass of every (r, nu)
    flight = direct_flight(r, incidence_cosine, glass_radius_m=R)
    # 3. measure nu dnu / (|mu| pi r^2) with the attenuation and the envelope factor
    path_attenuation = np.exp(-sigma_t_per_m * flight.path_m + sigma_a_per_m * (r - R)[:, None])
    measure = ((weights * incidence_cosine)[None, :] / flight.abs_mu
               / (np.pi * r[:, None] ** 2) * path_attenuation)
    # 4. project alpha_lambda P_lambda^m(mu) on P_j^m(mu) for every m
    result = np.zeros((len(r), len(modes)), complex)
    alpha = 4 * np.pi / (2 * degree_lambda + 1)
    mu_flat = flight.mu.ravel()
    for m in range(degree_lambda + 1):
        columns = np.flatnonzero(modes[:, 0] == m)
        degrees = modes[columns, 1]
        basis_legendre = normalized_legendre(mu_flat, m, degrees).reshape(len(r), len(incidence_cosine), -1)
        acceptance_legendre = normalized_legendre(
            mu_flat, m, np.array([degree_lambda])).reshape(len(r), len(incidence_cosine))
        factor = alpha / harmonic_norm(m)
        result[:, columns] = factor * np.einsum('rt,rt,rtn->rn', measure, acceptance_legendre, basis_legendre)
    return result


def exterior_radius_m(*, glass_radius_m: float, farthest_m: float, absorption_per_m: float,
                      exterior_relative_bound: float) -> float:
    r"""Step 1: the radius :math:`r_{out}` beyond which absorption alone makes the return to the glass negligible.

    .. math::
        r_{out} = r_{hi} + \frac R2 + \frac{1}{2\mu_a}\ln\frac{4 r_{hi}^2}{R^2\epsilon}.

    Derivation. A path from :math:`r \le r_{hi}` that reaches :math:`r_{out}`
    and returns to the glass is at least :math:`2r_{out} - r_{hi} - R` long
    and is damped by :math:`e^{-\mu_a(2r_{out} - r_{hi} - R)}`. Requiring
    this to be :math:`\epsilon` times the light :math:`R^2 e^{-\mu_a r_{hi}}/(4r_{hi}^2)`
    of the sphere at :math:`r_{hi}` gives
    :math:`2\mu_a(r_{out} - r_{hi} - R/2) = \ln\,[4r_{hi}^2/(R^2\epsilon)]`.
    The reference light here is deliberately the stricter
    :math:`e^{-\mu_a r_{hi}}` rather than :math:`e^{-\mu_a(r_{hi}-R)}` of
    :func:`collision_terms`: it is smaller by :math:`e^{-\mu_a R}`, so the
    bound holds for both.

    Parameters
    ----------
    glass_radius_m : float
        :math:`R`, m.
    farthest_m : float
        :math:`r_{hi}`, m.
    absorption_per_m : float
        :math:`\mu_a > 0`, 1/m; the radius is infinite for :math:`\mu_a = 0`,
        which is refused with ``ValueError``.
    exterior_relative_bound : float
        :math:`\epsilon`.

    Returns
    -------
    float
        :math:`r_{out}`, m.

    Raises
    ------
    ValueError
        If :math:`\mu_a \le 0`.

    Example
    -------
    With :math:`r_{hi} = R = 1`, :math:`\mu_a = 1` and :math:`\epsilon = 4e^{-2}`
    the logarithm is :math:`\ln e^{2} = 2`, so
    :math:`r_{out} = 1 + 1/2 + 2/2 = 2.5`:

    >>> round(float(exterior_radius_m(glass_radius_m=1.0, farthest_m=1.0, absorption_per_m=1.0,
    ...                               exterior_relative_bound=4 * np.exp(-2))), 12)
    2.5

    Without absorption no radius is large enough:

    >>> exterior_radius_m(glass_radius_m=1.0, farthest_m=1.0, absorption_per_m=0.0,
    ...                   exterior_relative_bound=1e-3)
    Traceback (most recent call last):
    ValueError: the exterior radius needs absorption_per_m > 0, got 0.0
    """
    if not absorption_per_m > 0:
        raise ValueError(f'the exterior radius needs absorption_per_m > 0, got {absorption_per_m}')
    R = glass_radius_m
    r_hi_m = farthest_m
    return r_hi_m + R / 2 + np.log(4 * r_hi_m * r_hi_m / (R * R * exterior_relative_bound)) / (2 * absorption_per_m)


def radial_grid(*, glass_radius_m: float, farthest_m: float, absorption_per_m: float,
                exterior_relative_bound: float, radial_nodes: int,
                radial_grading: float = 1.) -> np.ndarray:
    r"""Step 1: the radial grid from the glass to the exterior radius :math:`r_{out}`.

    .. math::
        r_{out} = r_{hi} + \frac R2 + \frac{1}{2\mu_a}\ln\frac{4 r_{hi}^2}{R^2\epsilon}
        \quad(\text{:func:`exterior_radius_m`}),
        \qquad r_i = R\,(r_{out}/R)^{t_i^{\kappa}} .

    Parameters
    ----------
    glass_radius_m : float
        :math:`R`, m.
    farthest_m : float
        :math:`r_{hi}`, the largest radius where the solution is used, m.
    absorption_per_m : float
        :math:`\mu_a > 0`, 1/m.
    exterior_relative_bound : float
        :math:`\epsilon`.
    radial_nodes : int
        Number of nodes.
    radial_grading : float
        :math:`\kappa \ge 1`; the default 1 is the uniform grid in
        :math:`\ln r` of :func:`first_entry_cache`, the vertex uses 2
        (:class:`lighthit.receiver_vertex.ReceiverVertexConfig`).

    Returns
    -------
    (radial_nodes,) array
        :math:`r_i`, m.

    Example
    -------
    >>> grid = radial_grid(glass_radius_m=0.2, farthest_m=0.2, absorption_per_m=0.05,
    ...                    exterior_relative_bound=1e-10, radial_nodes=5)
    >>> round(float(grid[0]), 12), round(float(grid[-1]), 6)
    (0.2, 244.421453)
    """
    R = glass_radius_m
    outer_m = exterior_radius_m(glass_radius_m=R, farthest_m=farthest_m, absorption_per_m=absorption_per_m,
                                exterior_relative_bound=exterior_relative_bound)
    t = np.linspace(0., 1., radial_nodes)
    return R * np.exp(np.log(outer_m / R) * t ** radial_grading)


def collision_terms(medium: Medium, *, glass_radius_m: float, farthest_m: float,
                    collision_relative_bound: float) -> int | None:
    r"""Step 6: the first order of scattering :math:`K` that the collision series omits.

    .. math::
        K = \max\Big(2, \Big\lceil \frac{\mu_a (r_{hi} - R)/2
        + \ln(4\sqrt{8\pi}\,r_{hi}^2/(R^2\epsilon_c))}{-\ln q} \Big\rceil\Big),
        \qquad q = \frac{\mu_s}{\mu_s + \mu_a/2},

    independently of the angular and radial resolution.

    Derivation. The reference light at :math:`r_{hi}` is that of the sphere
    with its absorption, :math:`R^2 e^{-\mu_a(r_{hi}-R)}/(4r_{hi}^2)`. The
    orders from :math:`K` on are below :math:`\epsilon_c` times it if

    1. :math:`e^{-\mu_a\ell} = e^{-\mu_a\ell/2}\,e^{-\mu_a\ell/2}`; on the
       first half, a path that ends at :math:`r_{hi}` has
       :math:`\ell \ge r_{hi} - R`, so the first half is at most
       :math:`e^{-\mu_a(r_{hi}-R)/2}`;
    2. with the second half added to the extinction, a collision happens with
       probability at most :math:`\mu_s/(\mu_s + \mu_a/2) = q`, so :math:`K`
       more collisions have the probability :math:`q^K`;
    3. a bounded angular response projects to at most :math:`\sqrt{8\pi}` per
       normalised moment. Requiring
       :math:`q^K e^{-\mu_a(r_{hi}-R)/2}\sqrt{8\pi}
       \le \epsilon_c R^2 e^{-\mu_a(r_{hi}-R)}/(4r_{hi}^2)`
       and moving the exponentials to the right gives
       :math:`q^K \sqrt{8\pi} \le \epsilon_c R^2 e^{-\mu_a(r_{hi}-R)/2}/(4r_{hi}^2)`;
       taking :math:`-\ln` and dividing by :math:`-\ln q > 0` gives the formula,
       with the plus sign of the absorption term.

    The series then sums the orders :math:`2 .. K-1`.

    Parameters
    ----------
    medium : Medium
        The water; its :math:`\mu_s` and :math:`\mu_a` set :math:`q`.
    glass_radius_m : float
        :math:`R`, m.
    farthest_m : float
        :math:`r_{hi}`, m.
    collision_relative_bound : float
        :math:`\epsilon_c`.

    Returns
    -------
    int or None
        :math:`K`; ``None`` if :math:`q` is 0 (no scattering) or 1 (no
        absorption), where the series does not bound itself.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> collision_terms(synthetic_medium(), glass_radius_m=0.2, farthest_m=10.0,
    ...                 collision_relative_bound=1e-10)
    36
    >>> from dataclasses import replace
    >>> collision_terms(replace(synthetic_medium(), scattering_per_m=0.), glass_radius_m=0.2,
    ...                 farthest_m=10.0, collision_relative_bound=1e-10) is None
    True
    """
    R = glass_radius_m
    r_hi_m = farthest_m
    q = medium.scattering_per_m / (medium.scattering_per_m + medium.absorption_per_m / 2)
    if not 0 < q < 1:
        return None
    log_bound = (medium.absorption_per_m * (r_hi_m - R) / 2
                 + np.log(4 * np.sqrt(8 * np.pi) * r_hi_m * r_hi_m / (R * R * collision_relative_bound)))
    return max(2, int(np.ceil(log_bound / (-np.log(q)))))


@dataclass
class FactoredSystem:
    r"""The LU factor of the radial system of step 4 and what it cost.

    Attributes
    ----------
    factor : scipy.sparse.linalg.SuperLU
        ``factor.solve(s)`` returns :math:`\tilde h` on the grid, flattened
        ``(P * n,)``.
    report : dict
        ``assembly_seconds``, ``factor_seconds``, ``input_nonzeros``,
        ``factor_nonzeros``, ``ordering``.
    """
    factor: object
    report: dict


@dataclass(frozen=True)
class Characteristics:
    r"""The characteristics of :math:`M = U E U^T`: the rows of :math:`U^T` by the sign of :math:`E`.

    Attributes
    ----------
    incoming : (n/2, n) array
        :math:`U_-^T`, the eigenvectors with :math:`E < 0` (into the glass).
    outgoing : (n/2, n) array
        :math:`U_+^T`, the eigenvectors with :math:`E > 0`.
    """
    incoming: np.ndarray
    outgoing: np.ndarray


@dataclass(frozen=True)
class IntervalBlocks:
    r""":math:`C_i^-` and :math:`C_i^+` of the interval :math:`[r_i, r_{i+1}]`, as sparse matrices."""
    minus: csc_matrix
    plus: csc_matrix


def characteristics_of(streaming: np.ndarray) -> Characteristics:
    r"""Split the eigenvectors of :math:`M = U E U^T` into incoming (:math:`E<0`) and outgoing (:math:`E>0`)."""
    E, U = eigh(streaming)
    return Characteristics(incoming=U[:, E < 0].T, outgoing=U[:, E > 0].T)


def interval_blocks(*, streaming: np.ndarray, angular: np.ndarray, local_matrix: np.ndarray,
                    radii_m: np.ndarray) -> list[IntervalBlocks]:
    r"""The blocks :math:`C_i^\mp = \mp M/\Delta_i + (B/\bar r_i + L)/2` of every interval of the box scheme.

    ``streaming`` is :math:`M`, ``angular`` is :math:`B` and ``local_matrix``
    is :math:`L` of the module docstring.

    Example
    -------
    One interval of width 1 around :math:`\bar r = 1`, with :math:`M = 1`,
    :math:`B = 0` and :math:`L = 0`, has :math:`C^\mp = \mp 1`:

    >>> one = np.ones((1, 1))
    >>> blocks = interval_blocks(streaming=one, angular=0 * one, local_matrix=0 * one,
    ...                          radii_m=np.array([0.5, 1.5]))
    >>> blocks[0].minus.toarray().tolist(), blocks[0].plus.toarray().tolist()
    ([[-1.0]], [[1.0]])
    """
    blocks = []
    for i in range(len(radii_m) - 1):
        midpoint_m = (radii_m[i] + radii_m[i + 1]) / 2
        width_m = radii_m[i + 1] - radii_m[i]
        minus = -streaming / width_m + (angular / midpoint_m + local_matrix) / 2
        plus = streaming / width_m + (angular / midpoint_m + local_matrix) / 2
        blocks.append(IntervalBlocks(minus=csc_matrix(minus), plus=csc_matrix(plus)))
    return blocks


def assemble_radial_system(operators: AngularOperators, radii_m: np.ndarray, *,
                           sigma_t_per_m: complex, sigma_a_per_m: complex,
                           gamma_per_m: np.ndarray, scatter: bool) -> csc_matrix:
    r"""The sparse matrix of the box scheme of step 4 with its characteristic boundary rows (see :func:`factor_radial_system`)."""
    M = operators.streaming
    B = operators.angular
    n = len(operators.modes)
    r = radii_m
    points = len(r)
    # 1. characteristics of M: incoming (E < 0) and outgoing (E > 0)
    characteristics = characteristics_of(M)
    # 2. L = -sigma_a M - sigma_t (+ Gamma when all orders are summed)
    gamma_in_matrix = gamma_per_m if scatter else np.zeros(len(gamma_per_m))
    local_matrix = -sigma_a_per_m * M - sigma_t_per_m * np.eye(n) + np.diag(gamma_in_matrix)
    # 3. the blocks C_i^- and C_i^+ of every interval
    blocks = interval_blocks(streaming=M, angular=B, local_matrix=local_matrix, radii_m=r)
    # 4. COO assembly keeps only the small stencil of every block
    rows = []
    columns = []
    values = []
    for i, interval in enumerate(blocks):
        for node, block in [(i, interval.minus), (i + 1, interval.plus)]:
            block = block.tocoo()
            rows.extend(i * n + block.row)
            columns.extend(node * n + block.col)
            values.extend(block.data)
    # 5. boundary rows: U_-^T h_0 = 0 at the glass, U_+^T h_{P-1} = 0 at r_out
    first_boundary_row = (points - 1) * n
    boundaries = [(0, characteristics.incoming, first_boundary_row),
                  ((points - 1) * n, characteristics.outgoing,
                   first_boundary_row + len(characteristics.incoming))]
    for first_column, rows_of_u, first_row in boundaries:
        row, column = np.nonzero(abs(rows_of_u) > BOUNDARY_ROUND_OFF)
        rows.extend(first_row + row)
        columns.extend(first_column + column)
        values.extend(rows_of_u[row, column])
    return coo_matrix((values, (rows, columns)), shape=(points * n, points * n)).tocsc()


def factor_radial_system(operators: AngularOperators, radii_m: np.ndarray, *,
                         sigma_t_per_m: complex, sigma_a_per_m: complex,
                         gamma_per_m: np.ndarray, scatter: bool) -> FactoredSystem:
    r"""Step 4: assemble and factor the box scheme with its characteristic boundary rows.

    Rows :math:`i n .. (i+1)n - 1` hold the interval :math:`[r_i, r_{i+1}]`:
    :math:`C_i^-\tilde h_i + C_i^+\tilde h_{i+1}` with
    :math:`C_i^\mp = \mp M/\Delta_i + (B/\bar r_i + L)/2`, :math:`\bar r_i`
    the midpoint and :math:`\Delta_i` the width. The last :math:`n` rows are :math:`U_-^T\tilde h_0 = 0` and
    :math:`U_+^T\tilde h_{P-1} = 0`, the characteristics of :math:`M` with
    negative and positive eigenvalue.

    Parameters
    ----------
    operators : AngularOperators
    radii_m : (P,) array
        Grid of step 1, m.
    sigma_t_per_m, sigma_a_per_m : complex
        :math:`\sigma_t` and the envelope's :math:`\sigma_a`, 1/m.
    gamma_per_m : (n,) array
        :math:`\gamma_j`, 1/m.
    scatter : bool
        Put :math:`\Gamma` into :math:`L` (all orders summed) or not (one
        order per solve).

    Returns
    -------
    FactoredSystem

    Example
    -------
    For :math:`\lambda = 0`, :math:`p = 2` there are :math:`n = 4` unknowns
    per radius. :math:`M` has two negative and two positive eigenvalues, so
    the :math:`n` boundary rows are :math:`n/2 = 2` conditions at the glass
    and 2 at :math:`r_{out}`; without a source the solution is zero:

    >>> operators = galerkin_operators(0, 2)
    >>> characteristics = characteristics_of(operators.streaming)
    >>> len(characteristics.incoming), len(characteristics.outgoing)
    (2, 2)
    >>> system = factor_radial_system(operators, np.geomspace(0.2, 20.0, 16), sigma_t_per_m=0.1 + 0j,
    ...                               sigma_a_per_m=0.05 + 0j, gamma_per_m=np.zeros(4), scatter=False)
    >>> bool(system.factor.solve(np.zeros(16 * 4, complex)).any()), system.report['ordering']
    (False, 'COLAMD')
    """
    started = perf_counter()
    sparse = assemble_radial_system(operators, radii_m, sigma_t_per_m=sigma_t_per_m,
                                    sigma_a_per_m=sigma_a_per_m, gamma_per_m=gamma_per_m, scatter=scatter)
    assembled = perf_counter()
    factor = splu(sparse, permc_spec=LINEAR_ORDERING)
    report = dict(assembly_seconds=assembled - started,
                  factor_seconds=perf_counter() - assembled, input_nonzeros=sparse.nnz,
                  factor_nonzeros=factor.L.nnz + factor.U.nnz, ordering=LINEAR_ORDERING)
    return FactoredSystem(factor=factor, report=report)


def collision_source(h: np.ndarray, gamma_per_m: np.ndarray) -> np.ndarray:
    r"""Steps 5-6: the source :math:`-\Gamma(\tilde h_i + \tilde h_{i+1})/2` of the next order, flattened.

    The boundary rows (the last block) have no source.

    Parameters
    ----------
    h : (P, n) complex array
        :math:`\tilde h` of the previous order.
    gamma_per_m : (n,) array
        :math:`\gamma_j`, 1/m.

    Returns
    -------
    (P * n,) complex array

    Example
    -------
    >>> collision_source(np.ones((3, 2), complex), np.array([0.1, 0.05])).real.tolist()
    [-0.1, -0.05, -0.1, -0.05, 0.0, 0.0]
    """
    source = np.zeros(h.shape, complex)
    source[:-1] = -(h[:-1] + h[1:]) / 2 * gamma_per_m
    return source.ravel()


def next_order(free: FactoredSystem, previous: np.ndarray, gamma_per_m: np.ndarray) -> np.ndarray:
    r"""One order of scattering: solve the system without :math:`\Gamma` with the source of the previous order.

    :math:`\tilde h_n` solves the factored system with the right-hand side
    :func:`collision_source` of :math:`\tilde h_{n-1}`.

    Parameters
    ----------
    free : FactoredSystem
        The system of step 4 built with ``scatter=False``.
    previous : (P, n) complex array
        :math:`\tilde h_{n-1}`.
    gamma_per_m : (n,) array
        :math:`\gamma_j`, 1/m.

    Returns
    -------
    (P, n) complex array
        :math:`\tilde h_n`.

    Example
    -------
    Without a source (:math:`\gamma = 0`) the next order is zero:

    >>> operators = galerkin_operators(0, 2)
    >>> radii = np.geomspace(0.2, 20.0, 16)
    >>> free = factor_radial_system(operators, radii, sigma_t_per_m=0.1 + 0j, sigma_a_per_m=0.05 + 0j,
    ...                             gamma_per_m=np.zeros(4), scatter=False)
    >>> float(abs(next_order(free, np.ones((16, 4), complex), np.zeros(4))).max())
    0.0
    """
    return free.factor.solve(collision_source(previous, gamma_per_m)).reshape(previous.shape)


def series_cost_is_lower(first_omitted: int | None, n_unknowns: int) -> bool:
    r"""Step 6: whether the collision series is cheaper than the direct solve with :math:`\Gamma` in the matrix.

    A block-tridiagonal LU with blocks :math:`n \times n` costs about
    :math:`P n^3`, one triangular solve about :math:`P n^2`. The series needs
    :math:`K` solves with the factor that exists already, the direct route
    one more factorization, so the series is cheaper when
    :math:`K n^2 < n^3`, that is :math:`K < n`.

    Example
    -------
    >>> series_cost_is_lower(36, 100), series_cost_is_lower(36, 20), series_cost_is_lower(None, 100)
    (True, False, False)
    """
    return first_omitted is not None and first_omitted < n_unknowns


@dataclass(frozen=True)
class HigherOrders:
    r"""The orders :math:`\ge 2` of the importance and how they were obtained.

    Attributes
    ----------
    h : (P, n) complex array
        :math:`\tilde h` summed over the orders :math:`\ge 2`.
    method : str
        ``'series'`` or ``'direct'``.
    first_omitted : int or None
        :math:`K` of :func:`collision_terms` for the series, ``None`` for the direct solve.
    factorization_reports : list of dict
        Reports of the factorizations made here (none for the series).
    """
    h: np.ndarray
    method: str
    first_omitted: int | None
    factorization_reports: list


def orders_beyond_first(free: FactoredSystem, operators: AngularOperators, radii_m: np.ndarray, *,
                        h1: np.ndarray, rates: ComplexRates, gamma_per_m: np.ndarray,
                        first_omitted: int | None, collision_solver: str) -> HigherOrders:
    r"""Step 6: the orders :math:`\ge 2` of :math:`\tilde h`, by the series or by one solve with :math:`\Gamma`.

    The series is :math:`\tilde h_2 + \dots + \tilde h_{K-1}` with
    :math:`\tilde h_n` = :func:`next_order` of :math:`\tilde h_{n-1}`. The
    direct route factors the system with :math:`\Gamma` in the matrix and
    solves it once with the source of :math:`\tilde h_1`: the sum of all
    orders :math:`\ge 2`. ``'auto'`` takes the series when
    :func:`series_cost_is_lower`.

    Example
    -------
    The two routes sum the same orders, and the series stops where
    the neglected orders are below the bound (here the agreement is
    :math:`10^{-14}` of the largest value, far below the bound
    :math:`\epsilon_c = 10^{-8}`):

    >>> from lighthit.medium import synthetic_medium
    >>> common = dict(angular_pairs=4, radial_nodes=40, farthest_m=5.0, omega_per_ns=0.0,
    ...               exterior_relative_bound=1e-6, collision_relative_bound=1e-8)
    >>> series = solve_exterior(synthetic_medium(), 0.2, 0, collision_solver='series', **common)
    >>> direct = solve_exterior(synthetic_medium(), 0.2, 0, collision_solver='direct', **common)
    >>> series.report['collision_solver'], direct.report['collision_solver']
    ('series', 'direct')
    >>> difference = abs(series.components[..., 2] - direct.components[..., 2]).max()
    >>> bool(difference < 1e-12 * abs(direct.components[..., 2]).max())
    True

    Parameters
    ----------
    free : FactoredSystem
        The system of step 4 without :math:`\Gamma`.
    operators : AngularOperators
    radii_m : (P,) array
    h1 : (P, n) complex array
        :math:`\tilde h_1`.
    rates : ComplexRates
    gamma_per_m : (n,) array
    first_omitted : int or None
        :math:`K` of :func:`collision_terms`.
    collision_solver : str
        ``'series'``, ``'direct'`` or ``'auto'``.

    Returns
    -------
    HigherOrders

    Raises
    ------
    ValueError
        For the series without a bound :math:`K` (no scattering or no absorption).
    """
    n_unknowns = len(operators.modes)
    method = collision_solver
    if method == 'auto':
        method = 'series' if series_cost_is_lower(first_omitted, n_unknowns) else 'direct'
    if method == 'series':
        if first_omitted is None:
            raise ValueError('the collision series needs 0 < mu_s/(mu_s + mu_a/2) < 1 '
                             '(scattering and absorption both nonzero); use direct solver')
        h2 = np.zeros_like(h1)
        previous = h1
        for _ in range(2, first_omitted):
            previous = next_order(free, previous, gamma_per_m)
            h2 += previous
        return HigherOrders(h=h2, method='series', first_omitted=first_omitted, factorization_reports=[])
    full = factor_radial_system(operators, radii_m, sigma_t_per_m=rates.sigma_t_per_m,
                                sigma_a_per_m=rates.sigma_a_per_m, gamma_per_m=gamma_per_m, scatter=True)
    h2 = full.factor.solve(collision_source(h1, gamma_per_m)).reshape(h1.shape)
    return HigherOrders(h=h2, method='direct', first_omitted=None, factorization_reports=[full.report])


def exterior_report(higher: HigherOrders, *, collision_relative_bound: float,
                    free_report: dict) -> dict:
    """The ``report`` of :class:`ExteriorSolution`: how the orders :math:`\\ge 2` were summed and what the factorizations cost."""
    series = higher.method == 'series'
    return dict(collision_solver=higher.method, first_omitted_collision=higher.first_omitted,
                collision_relative_bound=collision_relative_bound if series else 0.,
                factorizations=[free_report] + higher.factorization_reports)


def solve_exterior(medium: Medium, glass_radius_m: float, acceptance_degree: int, *,
                   angular_pairs: int, radial_nodes: int, farthest_m: float, omega_per_ns: float,
                   exterior_relative_bound: float,
                   ballistic_quadrature: int = SphereTransportConfig.ballistic_quadrature,
                   factored: bool = False,
                   collision_relative_bound: float = SphereTransportConfig.collision_relative_bound,
                   collision_solver: str = SphereTransportConfig.collision_solver,
                   scattering_degree: int | None = None,
                   radial_grading: float = 1.) -> ExteriorSolution:
    r"""The importance of degree :math:`\lambda` outside the glass, orders 0, 1 and :math:`\ge 2` (steps 1-7).

    Parameters
    ----------
    medium : Medium
        The water; :math:`\mu_a > 0`.
    glass_radius_m : float
        :math:`R`, m.
    acceptance_degree : int
        :math:`\lambda`.
    angular_pairs : int
        :math:`p`.
    radial_nodes : int
        Nodes of the radial grid.
    farthest_m : float
        :math:`r_{hi}`, m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    exterior_relative_bound : float
        :math:`\epsilon` of step 1.
    ballistic_quadrature : int
        Nodes of order 0 (:func:`ballistic_moments`, where the default is
        measured); the default as in :class:`SphereTransportConfig`.
    factored : bool
        Return the envelope :math:`\tilde h`, without :math:`e^{-\sigma_a(r-R)}`.
    collision_relative_bound : float
        :math:`\epsilon_c` of step 6; the default as in
        :class:`SphereTransportConfig`.
    collision_solver : str
        ``'series'``, ``'direct'`` or ``'auto'`` (the default, the cheaper
        one); checked before anything is computed.
    scattering_degree : int, optional
        Keep the HG eigenvalues up to this degree only, as the point
        resolvent of :mod:`lighthit.angular` does; all if omitted.
    radial_grading : float
        :math:`\kappa` of step 1 (default as in :func:`radial_grid`).

    Returns
    -------
    ExteriorSolution

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> solution = solve_exterior(synthetic_medium(), 0.2, 0, angular_pairs=4, radial_nodes=40,
    ...                           farthest_m=5.0, omega_per_ns=0.0, exterior_relative_bound=1e-6)
    >>> solution.components.shape, solution.report['collision_solver']
    ((40, 8, 3), 'direct')

    Without scattering only order 0 is left, and absorption can only lower
    it below the free-space value :math:`h_{00} = \Omega/(\sqrt{2\pi}\,\pi R^2)`,
    :math:`\Omega = 2\pi(1-\sqrt{1-R^2/r^2})` (:func:`ballistic_moments`):

    >>> import dataclasses
    >>> dark = dataclasses.replace(synthetic_medium(), scattering_per_m=0.0)
    >>> bare = solve_exterior(dark, 0.2, 0, angular_pairs=4, radial_nodes=40,
    ...                       farthest_m=5.0, omega_per_ns=0.0, exterior_relative_bound=1e-6)
    >>> r = bare.radii_m[10]
    >>> solid_angle = 2 * np.pi * (1 - np.sqrt(1 - 0.2 ** 2 / r ** 2))
    >>> bool(0 < bare.components[10, 0, 0].real < solid_angle / (np.sqrt(2 * np.pi) * np.pi * 0.2 ** 2))
    True
    >>> bool(np.any(bare.components[..., 1:]))
    False
    """
    _require_collision_solver(collision_solver)
    R = glass_radius_m
    operators = galerkin_operators(acceptance_degree, angular_pairs)
    modes = operators.modes
    # 1. radial grid up to the exterior radius
    r = radial_grid(glass_radius_m=R, farthest_m=farthest_m, absorption_per_m=medium.absorption_per_m,
                    exterior_relative_bound=exterior_relative_bound, radial_nodes=radial_nodes,
                    radial_grading=radial_grading)
    # 2. envelope: h = exp(-sigma_a (r - R)) h_tilde; steps 3-6 solve for h_tilde
    rates = complex_rates(medium, omega_per_ns)
    # 3. order 0, exact in angle, as the envelope of step 2
    h0 = ballistic_moments(r, glass_radius_m=R, sigma_t_per_m=rates.sigma_t_per_m,
                           acceptance_degree=acceptance_degree, modes=modes,
                           quadrature_order=ballistic_quadrature, sigma_a_per_m=rates.sigma_a_per_m)
    # 4. factor the system without scattering
    gamma_per_m = scattering_eigenvalues(medium, modes, scattering_degree)
    free = factor_radial_system(operators, r, sigma_t_per_m=rates.sigma_t_per_m,
                                sigma_a_per_m=rates.sigma_a_per_m, gamma_per_m=gamma_per_m, scatter=False)
    # 5. order 1
    h1 = next_order(free, h0, gamma_per_m)
    # 6. orders >= 2: series of solves or one solve with scattering in the matrix
    first_omitted = collision_terms(medium, glass_radius_m=R, farthest_m=farthest_m,
                                    collision_relative_bound=collision_relative_bound)
    higher = orders_beyond_first(free, operators, r, h1=h1, rates=rates, gamma_per_m=gamma_per_m,
                                 first_omitted=first_omitted, collision_solver=collision_solver)
    components = np.stack([h0, h1, higher.h], axis=-1)
    report = exterior_report(higher, collision_relative_bound=collision_relative_bound,
                             free_report=free.report)
    # 7. back from the envelope
    if not factored:
        components *= np.exp(-rates.sigma_a_per_m * (r - R))[:, None, None]
    return ExteriorSolution(radii_m=r, modes=modes, components=components, report=report,
                            factored=factored)


def receiver_radius_m(surface: SphereSurface, receiver: int) -> float:
    """The glass radius of OM ``receiver``: the common radius, or the entry of the per-OM array."""
    return float(surface.radius_m if surface.radius_m.ndim == 0 else surface.radius_m[receiver])


def _check_first_entry_inputs(*, grid: CacheGrid, surface: SphereSurface, receiver: int,
                              settings: SolverSettings, config: SphereTransportConfig,
                              acceptance_degree: int, radial_phase: str) -> float:
    """The glass radius of ``receiver``; ``ValueError`` for a non-sphere surface or config, table radii inside the glass, a bad degree, too few angular pairs or a bad phase mode."""
    if not isinstance(surface, SphereSurface):
        raise ValueError('first-entry tables require SphereSurface geometry')
    if not isinstance(config, SphereTransportConfig):
        raise ValueError('config must be SphereTransportConfig')
    glass_radius_m = receiver_radius_m(surface, receiver)
    if grid.radii_m[0] <= glass_radius_m:
        raise ValueError('table sources must lie outside the glass')
    if not _is_integer(acceptance_degree) or acceptance_degree < 0:
        raise ValueError('acceptance_degree must be a nonnegative integer')
    if settings.spatial_degree >= 2 * config.angular_pairs:
        raise ValueError('angular_pairs must cover the stored source degree')
    if radial_phase not in ('none', 'flight'):
        raise ValueError('radial_phase must be none or flight')
    return glass_radius_m


def moments_at_table_radii(solution: ExteriorSolution, *, table_radii_m: np.ndarray,
                           sigma_a_per_m: complex, glass_radius_m: float) -> np.ndarray:
    r""":math:`h` of orders 1 and :math:`\ge 2` at the table radii, interpolated through the envelope :math:`\tilde h`.

    .. math::
        h_{mj}(r) = e^{-\sigma_a(r-R)}\,\tilde h_{mj}(r),

    where :math:`\tilde h` varies slowly with :math:`r` and is interpolated by
    a cubic spline in :math:`\ln r`; the oscillating factor is multiplied
    exactly.

    Parameters
    ----------
    solution : ExteriorSolution
        A ``factored=True`` solve: ``components`` hold :math:`\tilde h`.
        Otherwise ``ValueError``, as the factor would be applied twice.
    table_radii_m : (T,) array
        :math:`r`, m.
    sigma_a_per_m : complex
        :math:`\sigma_a`, 1/m.
    glass_radius_m : float
        :math:`R`, m.

    Returns
    -------
    (T, n, 2) complex array
        :math:`h_{mj}(r)` of orders 1 and :math:`\ge 2`.

    Example
    -------
    A constant envelope with :math:`\sigma_a = 0` stays constant:

    >>> radii = np.array([0.2, 1.0, 5.0])
    >>> components = np.ones((3, 2, 3), complex)
    >>> solution = ExteriorSolution(radii_m=radii, modes=np.array([[0, 0], [0, 1]]),
    ...                             components=components, report={}, factored=True)
    >>> sampled = moments_at_table_radii(solution, table_radii_m=np.array([0.5, 2.0]),
    ...                                   sigma_a_per_m=0j, glass_radius_m=0.2)
    >>> sampled.shape, bool(np.allclose(sampled, 1.0))
    ((2, 2, 2), True)

    With :math:`\tilde h = 1` and :math:`\sigma_a = 1`, :math:`h = e^{-(r-R)}`:

    >>> decaying = moments_at_table_radii(solution, table_radii_m=np.array([1.2]),
    ...                                   sigma_a_per_m=1 + 0j, glass_radius_m=0.2)
    >>> bool(np.allclose(decaying, np.exp(-1.0)))
    True
    """
    if not solution.factored:
        raise ValueError('moments_at_table_radii needs the envelope: solve with factored=True')
    envelope = solution.components[..., 1:]
    sampled = CubicSpline(np.log(solution.radii_m), envelope, axis=0)(np.log(table_radii_m))
    sampled *= np.exp(-sigma_a_per_m * (table_radii_m - glass_radius_m))[:, None, None]
    return sampled


def write_table_entries(values: np.ndarray, *, sampled: np.ndarray, modes: np.ndarray,
                        table: CouplingTable, acceptance_degree: int, spatial_degree: int) -> None:
    r"""Store the table entries :math:`t` of acceptance degree :math:`\lambda` into ``values`` (in place).

    .. math::
        t = (-1)^{n+\lambda}\,\frac{h_{mn}(r)}{\alpha_\lambda/N_m},
        \qquad \alpha_\lambda = \frac{4\pi}{2\lambda+1},

    for every pair :math:`(\lambda, m)` of ``table`` and source degree
    :math:`n = m..` ``spatial_degree``. This is :math:`(-1)^{n+\lambda}
    (N_m/\alpha_\lambda)\,h_{mn}`: the response to the acceptance
    :math:`\bar P_\lambda^m(\mu)\cos m\varphi`, with the parity of the fast
    kernel of :mod:`lighthit.directional`, which runs from the source to the
    OM while the exterior solve runs from the OM to the source: the cosine
    and sine products get :math:`(-1)^{n+\lambda}`.

    Parameters
    ----------
    values : (T, spatial_degree + 1, pairs, 2) complex array
        One frequency of the table; modified in place.
    sampled : (T, n_modes, 2) complex array
        :math:`h_{mj}(r)` of orders 1 and :math:`\ge 2`
        (:func:`moments_at_table_radii`).
    modes : (n_modes, 2) int array
        :math:`(m, j)` of the solution.
    table : CouplingTable
    acceptance_degree : int
        :math:`\lambda`.
    spatial_degree : int
        Highest source degree :math:`n` stored.

    Example
    -------
    For :math:`\lambda = 0`, :math:`m = 0`, :math:`n = 0` the entry is
    :math:`h_{00}\,\sqrt{2\pi}/(4\pi)`:

    >>> table = CouplingTable.build(0, 0)
    >>> values = np.zeros((1, 1, table.pairs, 2), complex)
    >>> sampled = np.ones((1, 1, 2), complex)
    >>> write_table_entries(values, sampled=sampled, modes=np.array([[0, 0]]), table=table,
    ...                     acceptance_degree=0, spatial_degree=0)
    >>> bool(np.allclose(values[0, 0, 0], np.sqrt(2 * np.pi) / (4 * np.pi)))
    True
    """
    degree_lambda = acceptance_degree
    alpha = 4 * np.pi / (2 * degree_lambda + 1)
    for pair in np.flatnonzero(table.pair_lambda == degree_lambda):
        m = int(table.pair_mu[pair])
        one_over_norm = 1 / harmonic_norm(m)
        for n in range(m, spatial_degree + 1):
            mode = np.flatnonzero((modes[:, 0] == m) & (modes[:, 1] == n))[0]
            values[:, n, pair] = (-1.) ** (n + degree_lambda) * sampled[:, mode] / (alpha * one_over_norm)


def warn_near_glass(solution: ExteriorSolution, *, nearest_table_radius_m: float) -> None:
    r"""Warn when the angular mean of order 1 or :math:`\ge 2` is negative at a table radius.

    The angular mean of :math:`\psi^\dagger` is :math:`h_{00}/\sqrt2` times
    :math:`\pi R^2`. The exact one is positive for the acceptance of degree 0
    at :math:`\omega = 0`; a negative one is the error of the finite Legendre
    series next to the glass (:class:`SphereTransportConfig`, Notes).

    Parameters
    ----------
    solution : ExteriorSolution
        The solve of degree :math:`\lambda = 0` at :math:`\omega = 0`.
    nearest_table_radius_m : float
        The smallest radius of the table, m.

    Example
    -------
    >>> radii = np.array([0.2, 0.3, 1.0])
    >>> components = np.array([[[1, -1, 1]], [[1, 1, 1]], [[1, 1, 1]]], complex)
    >>> solution = ExteriorSolution(radii_m=radii, modes=np.array([[0, 0]]), components=components,
    ...                             report={}, factored=True)
    >>> warn_near_glass(solution, nearest_table_radius_m=0.5)
    """
    mean = solution.components[:, 0, 1:].real
    negative = np.flatnonzero((mean < 0).any(axis=1) & (solution.radii_m >= nearest_table_radius_m))
    if len(negative):
        warnings.warn(f"the response of orders 1 and >= 2 is negative up to "
                      f"{solution.radii_m[negative[-1]]:.3f} m from the centre of the OM, and the table starts at "
                      f"{nearest_table_radius_m:.3f} m: raise SphereTransportConfig.angular_pairs or start the "
                      "table farther from the glass", stacklevel=4)


def _fill_entries_at_frequency(values: np.ndarray, *, medium: Medium, radius_m: float,
                               omega_per_ns: float, table: CouplingTable, grid: CacheGrid,
                               settings: SolverSettings, config: SphereTransportConfig,
                               acceptance_degree: int) -> list[dict]:
    r"""Steps 1-7 for every :math:`\lambda = 0..` ``acceptance_degree`` at one frequency.

    For each :math:`\lambda` the exterior problem is solved, its envelope is
    sampled at the table radii and mapped to the table entries
    (:func:`solve_exterior`, :func:`moments_at_table_radii`,
    :func:`write_table_entries`). ``values`` is filled in place;
    ``settings.scattering_degree`` is not used: the solve keeps the
    Henyey-Greenstein eigenvalues :math:`g^j` of all Galerkin degrees
    :math:`j < 2p` (``config.angular_pairs``).

    Returns
    -------
    list of dict
        One solver report per :math:`\lambda`, with the frequency and the degree.
    """
    diagnostics = []
    sigma_a_per_m = complex_rates(medium, omega_per_ns).sigma_a_per_m
    for degree_lambda in range(acceptance_degree + 1):
        solution = solve_exterior(
            medium, radius_m, degree_lambda, angular_pairs=config.angular_pairs,
            radial_nodes=config.radial_nodes, farthest_m=float(grid.radii_m[-1]),
            omega_per_ns=omega_per_ns, exterior_relative_bound=config.exterior_relative_bound,
            ballistic_quadrature=config.ballistic_quadrature, factored=True,
            collision_relative_bound=config.collision_relative_bound,
            collision_solver=config.collision_solver)
        if degree_lambda == 0 and omega_per_ns == 0.0:
            warn_near_glass(solution, nearest_table_radius_m=float(grid.radii_m[0]))
        diagnostics.append(dict(frequency_per_ns=omega_per_ns, acceptance_degree=degree_lambda,
                                **solution.report))
        sampled = moments_at_table_radii(
            solution, table_radii_m=grid.radii_m, glass_radius_m=radius_m,
            sigma_a_per_m=sigma_a_per_m)
        write_table_entries(values, sampled=sampled, modes=solution.modes, table=table,
                            acceptance_degree=degree_lambda, spatial_degree=settings.spatial_degree)
    return diagnostics


def _table_contract(radius_m: float, config: SphereTransportConfig) -> dict:
    """The ``receiver_contract`` stored with the tables: solver, resolutions, no convergence claim."""
    return dict(schema='lighthit/first-entry-sphere/1', radius_m=radius_m,
                solver='exterior-adjoint-galerkin', numerics=asdict(config),
                collision_orders=['1', '>=2'], angular_phase='full-HG-to-Galerkin-degree',
                convergence_verified=False)


def _table_timings(began: float, *, grid: CacheGrid, solver_diagnostics: list[dict]) -> dict:
    """The ``timings_s`` stored with the tables: wall time since ``began`` and the solver reports."""
    return dict(total=perf_counter() - began, frequencies=len(grid.omega_per_ns),
                radii=len(grid.radii_m), collision_solvers=solver_diagnostics)


def first_entry_cache(medium: Medium, settings: SolverSettings, grid: CacheGrid,
                      surface: SphereSurface, acceptance_degree: int, *,
                      config: SphereTransportConfig | None = None, receiver: int = 0,
                      radial_phase: str = 'flight',
                      progress: Callable[[int, int], None] | None = None) -> DirectionalCache:
    r"""Directional table of orders 1 and :math:`\ge 2` at the glass from the exterior solve.

    For every frequency and acceptance degree :math:`\lambda`:
    :func:`solve_exterior` up to the largest table radius; the envelope
    :math:`\tilde h` of orders 1 and :math:`\ge 2` is interpolated by a
    cubic spline in :math:`\ln r` at the table radii and multiplied by
    :math:`e^{-\sigma_a(r-R)}`, which keeps the exact phase and absorption
    (:func:`moments_at_table_radii`).
    The table entry of source degree :math:`n` and pair
    :math:`(\lambda, m)` is

    .. math::
        t = (-1)^{n+\lambda}\,\frac{N_m}{\alpha_\lambda}\,h_{mn}(r)
        = (-1)^{n+\lambda}\,\frac{h_{mn}(r)}{\alpha_\lambda/N_m}
        \quad(\text{:func:`write_table_entries`}):

    the response to the acceptance :math:`\bar P_\lambda^m(\mu)\cos m\varphi`,
    with the parity of the fast kernel of :mod:`lighthit.directional`, which
    runs from the source to the OM while the exterior solve runs from the OM
    to the source.

    Parameters
    ----------
    medium : Medium
        One wavelength.
    settings : SolverSettings
        ``spatial_degree`` is the stored source degree; the :math:`k`
        options are not used. ``scattering_degree`` is not used either: the
        exterior solve keeps the Henyey-Greenstein eigenvalues :math:`g^j` of
        all Galerkin degrees :math:`j < 2p` (``SphereTransportConfig.angular_pairs``).
    grid : CacheGrid
        Table radii (all outside the glass) and frequencies.
    surface : SphereSurface
        The glass.
    acceptance_degree : int
        Highest :math:`\lambda`.
    config : SphereTransportConfig, optional
        Resolutions; the defaults if omitted.
    receiver : int
        OM whose radius is used when ``surface`` has one radius per OM.
    radial_phase : str
        ``'flight'`` or ``'none'``, stored with the table
        (:class:`lighthit.directional.DirectionalCache`).
    progress : callable, optional
        Called as ``progress(done, total)`` after every frequency.

    Returns
    -------
    DirectionalCache
        ``angular_backend`` is ``'spherical-adjoint'``; its
        ``receiver_contract`` records the solver
        ``'exterior-adjoint-galerkin'``, the resolutions and
        ``convergence_verified=False``. Order 0 is not stored: the routes
        compute it with the direct ring. All coefficients are zero when
        :math:`\mu_s = 0` (no orders :math:`\ge 1`).

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=2.0,
    ...                           k_panel_per_m=0.1, k_order=4)
    >>> grid = CacheGrid(np.array([2.0, 5.0]), np.array([0.0]))
    >>> cache = first_entry_cache(medium=synthetic_medium(), settings=settings, grid=grid,
    ...                           surface=SphereSurface(0.2), acceptance_degree=0,
    ...                           config=SphereTransportConfig(angular_pairs=4, radial_nodes=40))
    >>> cache.coefficients.shape, cache.receiver_contract['solver']
    ((1, 2, 5, 1, 2), 'exterior-adjoint-galerkin')
    """
    # 1. check the inputs
    config = config or SphereTransportConfig()
    radius_m = _check_first_entry_inputs(grid=grid, surface=surface, receiver=receiver,
                                         settings=settings, config=config,
                                         acceptance_degree=acceptance_degree, radial_phase=radial_phase)
    began = perf_counter()
    # 2. fill the table entries of every frequency
    table = CouplingTable.build(settings.spatial_degree, acceptance_degree)
    values = np.zeros((len(grid.omega_per_ns), len(grid.radii_m), settings.spatial_degree + 1,
                       table.pairs, 2), complex)
    solver_diagnostics = []
    for frequency, omega in enumerate(grid.omega_per_ns):
        if medium.scattering_per_m != 0:
            solver_diagnostics += _fill_entries_at_frequency(
                values[frequency], medium=medium, radius_m=radius_m, omega_per_ns=float(omega),
                table=table, grid=grid, settings=settings, config=config,
                acceptance_degree=acceptance_degree)
        if progress is not None:
            progress(frequency + 1, len(grid.omega_per_ns))
    # 3. pack the tables with their contract and timings
    return DirectionalCache(
        grid=grid, medium=medium, settings=settings, table=table, coefficients=values,
        timings_s=_table_timings(began, grid=grid, solver_diagnostics=solver_diagnostics),
        angular_backend='spherical-adjoint', radial_phase=radial_phase,
        receiver_contract=_table_contract(radius_m, config))
