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
===========================  ============================  =======================
symbol                       name in the code              unit
===========================  ============================  =======================
:math:`R`                    ``glass_radius_m``            m
:math:`r`                    ``radii_m``                   m, from the centre
:math:`\mu,\ \varphi`        direction in the local frame  :math:`\mu = \hat s\cdot\hat r`
:math:`\lambda`              ``acceptance_degree``         degree of the acceptance
:math:`m`                    ``modes[:, 0]``               :math:`0..\lambda`
:math:`j`                    ``modes[:, 1]``               :math:`m..m+2p-1`
:math:`p`                    ``angular_pairs``             1
:math:`\bar P_j^m`           :func:`normalized_legendre`   :math:`\int_{-1}^1 (\bar P_j^m)^2 d\mu = 1`
:math:`h_{mj}(r)`            ``components[:, i, n]``       m\ :sup:`-2`, order :math:`n`
:math:`\sigma_t,\ \sigma_a`  ``sigma_t_per_m``,            1/m, :math:`\mu - i\omega/v`
                             ``sigma_a_per_m``
:math:`\gamma_j`             ``gamma_per_m``               :math:`\mu_s g^j`, 1/m
:math:`M,\ B`                ``streaming``, ``angular``    Galerkin matrices
:math:`r_{hi},\ r_{out}`     ``farthest_m``, last radius   m
===========================  ============================  =======================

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
    M_{ij} = \int_{-1}^{1} \mu\,\bar P_i^m \bar P_j^m\,d\mu, \qquad
    B_{ij} = \int_{-1}^{1} (1-\mu^2)\,\bar P_i^m\,\frac{d\bar P_j^m}{d\mu}\,d\mu
    \pm c_{\lambda m}\int_{-1}^{1}\sqrt{1-\mu^2}\,\bar P_i^m \bar P_j^{m\pm1}\,d\mu,

:math:`c_{\lambda m} = \tfrac12\sqrt{(\lambda-m)(\lambda+m+1)}` (times
:math:`\sqrt2` at :math:`m = 0` for real harmonics), and
:math:`\Gamma = \mathrm{diag}(\mu_s g^j)` the HG scattering, diagonal in
Legendre degree. :func:`galerkin_operators` builds :math:`M` and :math:`B`;
``tests/test_receiver_adjoint.py`` checks them on the exact moments of free
rays.

**Orders.** :math:`\psi^\dagger = \sum_n \psi_n^\dagger` by the number of
scatterings still to come. Order 0 is the direct flight to the glass,
:math:`A(\hat s)\,e^{-\sigma_t\ell}` on the rays that hit it after
:math:`\ell`. Order :math:`n \ge 1` solves the equation without
:math:`\Gamma` and with the source :math:`\Gamma h_{n-1}`, and vanishes on
the glass for inward directions: a photon that is entering scatters no more.
:func:`solve_exterior` runs the steps in this order:

1. **Exterior radius and grid** (:func:`radial_grid`). A path from
   :math:`r \le r_{hi}` that reaches :math:`r_{out}` and returns to the
   glass is at least :math:`2r_{out} - r_{hi} - R` long; absorption alone
   suppresses it by :math:`\epsilon` relative to the light
   :math:`R^2 e^{-\mu_a r_{hi}}/(4r_{hi}^2)` of the sphere at :math:`r_{hi}` if

   .. math::
       r_{out} = r_{hi} + \frac R2 + \frac{1}{2\mu_a}\ln\frac{4 r_{hi}^2}{R^2\epsilon} ,

   independently of the scattering. The grid is
   :math:`r_i = R\,(r_{out}/R)^{t_i^{\kappa}}`, :math:`t_i` uniform on
   :math:`[0, 1]`: geometric for :math:`\kappa = 1`, denser at the glass for
   :math:`\kappa > 1`.
2. **Envelope.** Every path from :math:`r` to the glass is at least
   :math:`r - R` long, so :math:`h = e^{-\sigma_a (r-R)}\tilde h`; steps 3-6
   work with the slowly varying :math:`\tilde h`, whose equation has
   :math:`-\sigma_a M` added. The factor holds absorption alone: with the
   extinction in it the multiple-scattering envelope would grow
   exponentially in water of high albedo.
3. **Order 0** (:func:`ballistic_moments`), exact in angle.
4. **Radial system** (:func:`factor_radial_system`). The box scheme on
   every interval :math:`[r_i, r_{i+1}]`,

   .. math::
       M\,\frac{\tilde h_{i+1} - \tilde h_i}{\Delta_i}
       + \Big(\frac{B}{\bar r_i} + A\Big)\frac{\tilde h_i + \tilde h_{i+1}}{2} = s_{i+1/2},
       \qquad A = -\sigma_a M - \sigma_t + \Gamma_{\text{if summed}},

   closed by the characteristics of :math:`M = U E U^T`: the incoming ones
   (:math:`E < 0`, into the glass) vanish at :math:`R`, the outgoing ones
   at :math:`r_{out}`. Each block of :math:`m` has an even number
   :math:`2p` of degrees, so :math:`M` has no zero eigenvalue and exactly
   half of the conditions sit at each end. The sparse system is factored
   once (SuperLU).
5. **Order 1**: one solve with the source
   :math:`-\Gamma(\tilde h_0(r_i) + \tilde h_0(r_{i+1}))/2`.
6. **Order** :math:`\ge 2` (:func:`collision_terms`): either the series
   of further solves with the same factor, stopped where the remaining
   orders are below ``collision_relative_bound``, or one solve with
   :math:`\Gamma` in the matrix (a second factorization), whichever costs
   fewer operations.
7. **Back from the envelope**: :math:`h = e^{-\sigma_a(r-R)}\tilde h`,
   unless the caller asks for :math:`\tilde h` (``factored=True``).

Approximations: angular Galerkin truncation at :math:`2p` degrees per
:math:`m`; second-order radial differences; the exterior radius and the
collision series bounded as above. ``docs/receiver-surface.md`` places these
tables among the orders of the routes.
"""
from __future__ import annotations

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

#: Matrix entries below this are quadrature round-off of zero integrals.
ROUND_OFF = 1e-12

#: Entries of the characteristic vectors below this are dropped from the
#: boundary rows.
BOUNDARY_ROUND_OFF = 1e-13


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
    Reasons of the defaults, measured by ``scripts/glass_entry_settings.py``
    in the synthetic medium (:math:`g = 0.9`) with :math:`R = 0.216` m:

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
    """
    angular_pairs: int = 96
    radial_nodes: int = 600
    ballistic_quadrature: int = 64
    exterior_relative_bound: float = 1e-10
    collision_relative_bound: float = 1e-10
    collision_solver: str = 'auto'

    def __post_init__(self):
        for name, minimum in [('angular_pairs',2),('radial_nodes',16),('ballistic_quadrature',4)]:
            value=getattr(self,name)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}')
        if not np.isfinite(self.exterior_relative_bound) or not 0<self.exterior_relative_bound<1:
            raise ValueError('exterior_relative_bound must be in (0,1)')
        if not np.isfinite(self.collision_relative_bound) or not 0<self.collision_relative_bound<1:
            raise ValueError('collision_relative_bound must be in (0,1)')
        if self.collision_solver not in ('auto','series','direct'):
            raise ValueError('collision_solver must be auto, series or direct')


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
        the envelope :math:`\tilde h` if the solve was ``factored``.
    report : dict
        ``collision_solver``, ``first_omitted_collision``,
        ``collision_relative_bound`` and the times and sizes of the
        factorizations.
    """
    radii_m: np.ndarray
    modes: np.ndarray
    components: np.ndarray
    report: dict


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
    >>> x, w = leggauss(8)
    >>> P = normalized_legendre(x, 1, np.arange(1, 4))
    >>> bool(np.allclose(P.T @ (w[:, None] * P), np.eye(3), rtol=0, atol=1e-12))
    True
    """
    mu=np.asarray(mu)
    degrees=np.asarray(degrees,int)
    top=int(degrees.max())
    values=np.empty((len(mu),top-m+1))
    diagonal=np.full(len(mu),1/np.sqrt(2.))
    sine=np.sqrt(np.maximum(0.,(1-mu)*(1+mu)))
    for j in range(1,m+1):
        diagonal*=np.sqrt((2*j+1)/(2*j))*sine
    values[:,0]=diagonal
    if top>m:
        values[:,1]=np.sqrt(2*m+3)*mu*diagonal
    for j in range(m+2,top+1):
        a=np.sqrt((4*j*j-1)/(j*j-m*m))
        b=np.sqrt((2*j+1)*((j-1)**2-m*m)/((2*j-3)*(j*j-m*m)))
        values[:,j-m]=a*mu*values[:,j-m-1]-b*values[:,j-m-2]
    return values[:,degrees-m]


@lru_cache(maxsize=16)
def galerkin_operators(acceptance_degree: int, angular_pairs: int) -> AngularOperators:
    r"""The matrices :math:`M` and :math:`B` of the Galerkin equations (module docstring).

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
    """
    lam=acceptance_degree
    pairs=angular_pairs
    # 1. unknowns (m, j) and the Gauss rule, exact for the integrands
    modes=[(m,j) for m in range(lam+1) for j in range(m,m+2*pairs)]
    n=len(modes)
    mu,weights=leggauss(4*pairs+2*lam+4)
    # 2. basis P_j^m at the nodes and its derivative d P_j^m/d mu
    basis={m:normalized_legendre(mu,m,np.arange(m,m+2*pairs)) for m in range(lam+1)}
    derivative={}
    for m in range(lam+1):
        j=np.arange(m,m+2*pairs)
        lower=np.zeros_like(basis[m])
        valid=j>m
        used=j[valid]
        ratio=np.sqrt((2*used+1)/(2*used-1)*(used-m)/(used+m))
        lower[:,valid]=basis[m][:,:-1]*ratio
        derivative[m]=((j+m)*lower-j*mu[:,None]*basis[m])/(1-mu[:,None]**2)
    # 3. rotation couplings c_{lambda m} between m and m+1 (sqrt 2 at m = 0)
    rotation=np.zeros((lam+1,lam+1))
    for m in range(lam):
        coupling=.5*np.sqrt((lam-m)*(lam+m+1))*(np.sqrt(2) if m==0 else 1)
        rotation[m,m+1]=coupling
        rotation[m+1,m]=-coupling
    # 4. M = int mu P_i P_j, B = int (1-mu^2) P_i dP_j/dmu + rotation terms
    M=np.zeros((n,n))
    B=np.zeros_like(M)
    for m in range(lam+1):
        rows=slice(m*2*pairs,(m+1)*2*pairs)
        M[rows,rows]=basis[m].T@((weights*mu)[:,None]*basis[m])
        B[rows,rows]=basis[m].T@((weights*(1-mu**2))[:,None]*derivative[m])
        for t in range(lam+1):
            if rotation[t,m]:
                columns=slice(t*2*pairs,(t+1)*2*pairs)
                B[rows,columns]+=rotation[t,m]*(basis[m].T@((weights*np.sqrt(1-mu**2))[:,None]*basis[t]))
    # 5. keep the stencil |delta j| = 1 and drop round-off
    mode=np.asarray(modes)
    adjacent=abs(mode[:,1,None]-mode[None,:,1])==1
    M[~(adjacent & (mode[:,0,None]==mode[None,:,0]))]=0
    B[~(adjacent & (abs(mode[:,0,None]-mode[None,:,0])<=1))]=0
    M[abs(M)<ROUND_OFF]=0
    B[abs(B)<ROUND_OFF]=0
    return AngularOperators(modes=np.array(modes), streaming=M, angular=B)


def ballistic_moments(radii_m: np.ndarray, *, glass_radius_m: float, sigma_t_per_m: complex,
                      acceptance_degree: int, modes: np.ndarray, quadrature_order: int = 64,
                      sigma_a_per_m: complex | None = None) -> np.ndarray:
    r"""Step 3, order 0: Galerkin moments of the direct flight to the glass, exact in angle.

    A photon at :math:`r` that reaches the glass at the incidence cosine
    :math:`v` (to the inward normal) moves at :math:`\mu = -\sqrt{1 - (R/r)^2(1-v^2)}`
    and enters after :math:`\ell = (r^2 - R^2)/(r|\mu| + Rv)`. With
    :math:`|d\mu| = (R/r)^2\,v\,dv/|\mu|` and the collection area
    :math:`\pi R^2`,

    .. math::
        h_{mj}(r) = \frac{\alpha_\lambda}{N_m}\int_0^1 \frac{v\,dv}{|\mu|\,\pi r^2}\,
        e^{-\sigma_t\ell + \sigma_a(r-R)}\,\bar P_\lambda^m(\mu)\,\bar P_j^m(\mu),

    :math:`N_0 = \sqrt{2\pi}`, :math:`N_m = \sqrt\pi`: the response to the
    acceptance :math:`\alpha_\lambda Y_\lambda^m` of a unit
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
        Gauss-Legendre nodes in :math:`v`; 512 against the default 64
        change :math:`h` by :math:`3\times10^{-15}`
        (:class:`SphereTransportConfig`).
    sigma_a_per_m : complex, optional
        :math:`\sigma_a` of the envelope; :math:`\sigma_t` if omitted.

    Returns
    -------
    (P, n) complex array

    Example
    -------
    Without attenuation the moment :math:`h_{00}` of an isotropic
    acceptance is :math:`\sqrt{8\pi}` times the visible solid angle over
    :math:`4\pi \cdot \pi R^2`:

    >>> modes = galerkin_operators(0, 2).modes
    >>> h = ballistic_moments(np.array([2.0]), glass_radius_m=1.0, sigma_t_per_m=0j,
    ...                       acceptance_degree=0, modes=modes)
    >>> solid_angle = 2 * np.pi * (1 - np.sqrt(1 - 1 / 4))
    >>> round(float(h[0, 0].real / np.sqrt(8 * np.pi) / (solid_angle / (4 * np.pi * np.pi))), 12)
    1.0
    """
    r=radii_m
    R=glass_radius_m
    lam=acceptance_degree
    # 1. Gauss rule in the incidence cosine v on [0, 1]
    x,weights=leggauss(quadrature_order)
    v=(x+1)/2
    weights=weights/2
    # 2. direction mu and path l to the glass of every (r, v)
    root=np.sqrt(1-(R/r[:,None])**2*(1-v*v))
    mu=-root
    entry=(r[:,None]**2-R**2)/(r[:,None]*root+R*v)
    # 3. measure v dv/(|mu| pi r^2) with the attenuation and the envelope factor
    carrier=sigma_t_per_m if sigma_a_per_m is None else sigma_a_per_m
    measure=(weights*v)[None,:]/root/(np.pi*r[:,None]**2)*np.exp(-sigma_t_per_m*entry+carrier*(r-R)[:,None])
    # 4. project alpha_lambda P_lambda^m(mu) on P_j^m(mu) for every m
    result=np.zeros((len(r),len(modes)),complex)
    alpha=4*np.pi/(2*lam+1)
    for m in range(lam+1):
        pick=np.flatnonzero(modes[:,0]==m)
        degrees=modes[pick,1]
        shape=normalized_legendre(mu.ravel(),m,degrees).reshape(len(r),len(v),-1)
        boundary=normalized_legendre(mu.ravel(),m,np.array([lam])).reshape(len(r),len(v))
        factor=alpha/(np.sqrt(2*np.pi) if m==0 else np.sqrt(np.pi))
        result[:,pick]=factor*np.einsum('rt,rt,rtn->rn',measure,boundary,shape)
    return result


def radial_grid(*, glass_radius_m: float, farthest_m: float, absorption_per_m: float,
                exterior_relative_bound: float, radial_nodes: int,
                radial_grading: float = 1.) -> np.ndarray:
    r"""Step 1: the radial grid from the glass to the exterior radius :math:`r_{out}`.

    .. math::
        r_{out} = r_{hi} + \frac R2 + \frac{1}{2\mu_a}\ln\frac{4 r_{hi}^2}{R^2\epsilon},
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
    R=glass_radius_m
    high=farthest_m
    outer=high+R/2+np.log(4*high*high/(R*R*exterior_relative_bound))/(2*absorption_per_m)
    return R*np.exp(np.log(outer/R)*np.linspace(0.,1.,radial_nodes)**radial_grading)


def collision_terms(medium: Medium, *, glass_radius_m: float, farthest_m: float,
                    collision_relative_bound: float) -> int | None:
    r"""Step 6: the first order of scattering that the collision series omits.

    Half of the absorption bounds the path :math:`\ge r - R`, the other half
    with :math:`\mu_s` the probability of :math:`K` more collisions by
    :math:`q^K`, :math:`q = \mu_s/(\mu_s + \mu_a/2)`. A bounded angular
    response projects to at most :math:`\sqrt{8\pi}` per normalised moment.
    The orders from :math:`K` on are below :math:`\epsilon_c` relative to the
    light of the sphere at :math:`r_{hi}` if

    .. math::
        K = \max\Big(2, \Big\lceil \frac{\mu_a (r_{hi} - R)/2
        + \ln(4\sqrt{8\pi}\,r_{hi}^2/(R^2\epsilon_c))}{-\ln q} \Big\rceil\Big) ,

    independently of the angular and radial resolution.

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
        :math:`K`; ``None`` if :math:`q` is 0 or 1 (no bound).

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> collision_terms(synthetic_medium(), glass_radius_m=0.2, farthest_m=10.0,
    ...                 collision_relative_bound=1e-10)
    36
    """
    R=glass_radius_m
    high=farthest_m
    q=medium.scattering_per_m/(medium.scattering_per_m+medium.absorption_per_m/2)
    if 0<q<1:
        log_bound=(medium.absorption_per_m*(high-R)/2
            +np.log(4*np.sqrt(8*np.pi)*high*high/(R*R*collision_relative_bound)))
        return max(2,int(np.ceil(log_bound/(-np.log(q)))))
    return None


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


def factor_radial_system(operators: AngularOperators, radii_m: np.ndarray, *,
                         sigma_t_per_m: complex, sigma_a_per_m: complex,
                         gamma_per_m: np.ndarray, scatter: bool) -> FactoredSystem:
    r"""Step 4: assemble and factor the box scheme with its characteristic boundary rows.

    Rows :math:`i n .. (i+1)n - 1` hold the interval :math:`[r_i, r_{i+1}]`:
    :math:`C_i^-\tilde h_i + C_i^+\tilde h_{i+1}` with
    :math:`C_i^\mp = \mp M/\Delta_i + (B/\bar r_i + A)/2`, :math:`\bar r_i`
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
        Put :math:`\Gamma` into :math:`A` (all orders summed) or not (one
        order per solve).

    Returns
    -------
    FactoredSystem

    Example
    -------
    >>> operators = galerkin_operators(0, 2)
    >>> system = factor_radial_system(operators, np.geomspace(0.2, 20.0, 16), sigma_t_per_m=0.1 + 0j,
    ...                               sigma_a_per_m=0.05 + 0j, gamma_per_m=np.zeros(4), scatter=False)
    >>> system.report['input_nonzeros'] > 0, system.report['ordering']
    (True, 'COLAMD')
    """
    started=perf_counter()
    M=operators.streaming
    B=operators.angular
    n=len(operators.modes)
    r=radii_m
    points=len(r)
    # 1. characteristics of M = U E U^T: incoming (E < 0) and outgoing (E > 0)
    E,U=eigh(M)
    incoming=U[:,E<0].T
    outgoing=U[:,E>0].T
    # 2. A = -sigma_a M - sigma_t (+ Gamma when all orders are summed)
    n_modes=len(gamma_per_m)
    A= -sigma_a_per_m*M-sigma_t_per_m*np.eye(n)+np.diag(gamma_per_m if scatter else np.zeros(n_modes))
    # 3. the blocks C_i^- and C_i^+ of every interval
    blocks=[]
    for i in range(points-1):
        midpoint=(r[i]+r[i+1])/2
        width=r[i+1]-r[i]
        minus=-M/width+(B/midpoint+A)/2
        plus=M/width+(B/midpoint+A)/2
        blocks.append((csc_matrix(minus),csc_matrix(plus)))
    # 4. COO assembly keeps only the small stencil of every block
    rows=[]
    columns=[]
    values=[]
    for i,(minus,plus) in enumerate(blocks):
        for offset,block in [(i,minus),(i+1,plus)]:
            block=block.tocoo()
            rows.extend(i*n+block.row)
            columns.extend(offset*n+block.col)
            values.extend(block.data)
    # 5. boundary rows: U_-^T h_0 = 0 at the glass, U_+^T h_{P-1} = 0 at r_out
    for offset,characteristics in [(0,incoming),((points-1)*n,outgoing)]:
        row,column=np.nonzero(abs(characteristics)>BOUNDARY_ROUND_OFF)
        start=(points-1)*n+(0 if offset==0 else len(incoming))
        rows.extend(start+row)
        columns.extend(offset+column)
        values.extend(characteristics[row,column])
    # 6. sparse LU factorization
    sparse=coo_matrix((values,(rows,columns)),shape=(points*n,points*n)).tocsc()
    assembled=perf_counter()
    factor=splu(sparse,permc_spec=LINEAR_ORDERING)
    report=dict(assembly_seconds=assembled-started,
        factor_seconds=perf_counter()-assembled,input_nonzeros=sparse.nnz,
        factor_nonzeros=factor.L.nnz+factor.U.nnz,ordering=LINEAR_ORDERING)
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
    source=np.zeros(h.shape,complex)
    source[:-1]=-(h[:-1]+h[1:])/2*gamma_per_m
    return source.ravel()


def solve_exterior(medium: Medium, glass_radius_m: float, acceptance_degree: int, *,
                   angular_pairs: int, radial_nodes: int, farthest_m: float, omega_per_ns: float,
                   exterior_relative_bound: float, ballistic_quadrature: int = 64,
                   factored: bool = False, collision_relative_bound: float = 1e-10,
                   collision_solver: str = 'auto', scattering_degree: int | None = None,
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
        measured).
    factored : bool
        Return the envelope :math:`\tilde h`, without :math:`e^{-\sigma_a(r-R)}`.
    collision_relative_bound : float
        :math:`\epsilon_c` of step 6; the default as in
        :class:`SphereTransportConfig`.
    collision_solver : str
        ``'series'``, ``'direct'`` or ``'auto'`` (the default, the cheaper
        one).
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
    """
    R=glass_radius_m
    high=farthest_m
    operators=galerkin_operators(acceptance_degree,angular_pairs)
    modes=operators.modes
    n=len(modes)
    sigma_t=medium.extinction_per_m-1j*omega_per_ns/medium.speed_m_per_ns
    sigma_a=medium.absorption_per_m-1j*omega_per_ns/medium.speed_m_per_ns
    # 1. radial grid up to the exterior radius
    r=radial_grid(glass_radius_m=R,farthest_m=high,absorption_per_m=medium.absorption_per_m,
                  exterior_relative_bound=exterior_relative_bound,radial_nodes=radial_nodes,
                  radial_grading=radial_grading)
    gamma=medium.scattering_per_m*medium.g**modes[:,1]
    if scattering_degree is not None:
        gamma=np.where(modes[:,1]<=scattering_degree,gamma,0.)
    factorizations=[]
    # 3. order 0, exact in angle, as the envelope of step 2
    h0=ballistic_moments(r,glass_radius_m=R,sigma_t_per_m=sigma_t,acceptance_degree=acceptance_degree,
                         modes=modes,quadrature_order=ballistic_quadrature,sigma_a_per_m=sigma_a)
    # 4. factor the system without scattering
    free=factor_radial_system(operators,r,sigma_t_per_m=sigma_t,sigma_a_per_m=sigma_a,
                              gamma_per_m=gamma,scatter=False)
    factorizations.append(free.report)
    # 5. order 1
    h1=free.factor.solve(collision_source(h0,gamma)).reshape(radial_nodes,n)
    # 6. orders >= 2: series of solves or one solve with scattering in the matrix
    terms=collision_terms(medium,glass_radius_m=R,farthest_m=high,
                          collision_relative_bound=collision_relative_bound)
    method=collision_solver
    if method=='auto':
        # operation count: repeated triangular solves against one more factorization
        method='series' if terms is not None and terms<n else 'direct'
    if method=='series':
        if terms is None:
            raise FloatingPointError('collision-tail bound is not representable; use direct solver')
        h2=np.zeros_like(h1)
        previous=h1
        for _ in range(2,terms):
            previous=free.factor.solve(collision_source(previous,gamma)).reshape(radial_nodes,n)
            h2+=previous
    elif method=='direct':
        full=factor_radial_system(operators,r,sigma_t_per_m=sigma_t,sigma_a_per_m=sigma_a,
                                  gamma_per_m=gamma,scatter=True)
        factorizations.append(full.report)
        h2=full.factor.solve(collision_source(h1,gamma)).reshape(radial_nodes,n)
    else:
        raise ValueError('collision_solver must be auto, series or direct')
    report=dict(collision_solver=method,first_omitted_collision=terms if method=='series' else None,
                collision_relative_bound=collision_relative_bound if method=='series' else 0.,
                factorizations=factorizations)
    result=np.stack([h0,h1,h2],axis=-1)
    # 7. back from the envelope
    if not factored:
        result*=np.exp(-sigma_a*(r-R))[:,None,None]
    return ExteriorSolution(radii_m=r, modes=modes, components=result, report=report)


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
    :math:`e^{-\sigma_a(r-R)}`, which keeps the exact phase and absorption.
    The table entry of source degree :math:`n` and pair
    :math:`(\lambda, m)` is

    .. math::
        t = (-1)^{n+\lambda}\,\frac{N_m}{\alpha_\lambda}\,h_{mn}(r):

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
        options are not used.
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
        Solver ``'spherical-adjoint'``; its ``receiver_contract`` records the
        resolutions and ``convergence_verified=False``. Order 0 is not
        stored: the routes compute it with the direct ring.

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
    if not isinstance(surface,SphereSurface):
        raise ValueError('first-entry tables require SphereSurface geometry')
    config=config or SphereTransportConfig()
    if not isinstance(config,SphereTransportConfig):
        raise ValueError('config must be SphereTransportConfig')
    radius=float(surface.radius_m if surface.radius_m.ndim==0 else surface.radius_m[receiver])
    if grid.radii_m[0]<=radius:
        raise ValueError('table sources must lie outside the glass')
    if isinstance(acceptance_degree,(bool,np.bool_)) or not isinstance(acceptance_degree,(int,np.integer)) or acceptance_degree<0:
        raise ValueError('acceptance_degree must be a nonnegative integer')
    if settings.spatial_degree>=2*config.angular_pairs:
        raise ValueError('angular_pairs must cover the stored source degree')
    if radial_phase not in ('none','flight'):
        raise ValueError('radial_phase must be none or flight')
    began=perf_counter()
    table=CouplingTable.build(settings.spatial_degree,acceptance_degree)
    values=np.zeros((len(grid.omega_per_ns),len(grid.radii_m),settings.spatial_degree+1,table.pairs,2),complex)
    solver_diagnostics=[]
    for frequency,omega in enumerate(grid.omega_per_ns):
        for lam in range(acceptance_degree+1):
            if medium.scattering_per_m==0:
                continue
            solution=solve_exterior(medium,radius,lam,angular_pairs=config.angular_pairs,
                radial_nodes=config.radial_nodes,farthest_m=float(grid.radii_m[-1]),omega_per_ns=float(omega),
                exterior_relative_bound=config.exterior_relative_bound,
                ballistic_quadrature=config.ballistic_quadrature,factored=True,
                collision_relative_bound=config.collision_relative_bound,
                collision_solver=config.collision_solver)
            solver_diagnostics.append(dict(frequency_per_ns=float(omega),acceptance_degree=lam,
                                           **solution.report))
            # interpolate the slow envelope; the exact phase and absorption go back on
            sigma_a=medium.absorption_per_m-1j*omega/medium.speed_m_per_ns
            envelope=solution.components[...,1:]
            sampled=CubicSpline(np.log(solution.radii_m),envelope,axis=0)(np.log(grid.radii_m))
            sampled*=np.exp(-sigma_a*(grid.radii_m-radius))[:,None,None]
            alpha=4*np.pi/(2*lam+1)
            for pair in np.flatnonzero(table.pair_lambda==lam):
                m=int(table.pair_mu[pair])
                normal=1/np.sqrt(2*np.pi if m==0 else np.pi)
                for n in range(m,settings.spatial_degree+1):
                    index=np.flatnonzero((solution.modes[:,0]==m)&(solution.modes[:,1]==n))[0]
                    # OM -> source here, source -> OM in the fast kernel: the
                    # cosine and sine products get (-1)^(source degree + lambda)
                    values[frequency,:,n,pair]=(-1.)**(n+lam)*sampled[:,index]/(alpha*normal)
        if progress is not None:
            progress(frequency+1,len(grid.omega_per_ns))
    contract=dict(schema='lighthit/first-entry-sphere/1',radius_m=radius,
                  solver='exterior-adjoint-galerkin',numerics=asdict(config),
                  collision_orders=['1','>=2'],angular_phase='full-HG-to-Galerkin-degree',
                  convergence_verified=False)
    return DirectionalCache(grid=grid, medium=medium, settings=settings, table=table, coefficients=values,
        timings_s=dict(total=perf_counter()-began,frequencies=len(grid.omega_per_ns),
                       radii=len(grid.radii_m),collision_solvers=solver_diagnostics),
        angular_backend='spherical-adjoint',radial_phase=radial_phase,receiver_contract=contract)
