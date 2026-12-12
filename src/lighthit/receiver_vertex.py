r"""The glass sphere as a vertex of the free-space resolvent: orders 1 and :math:`\ge 2` at the first entry.

Why
---
The directional tables of the routes (:class:`lighthit.directional.DirectionalCache`)
are integrals over the wave number :math:`k` of the free-space angular
resolvent of :mod:`lighthit.angular`, which carries the exact tail above the
truncation degree and is fast. For a point detector the detector enters it as
the unit vector :math:`e_\lambda`. A glass sphere that stops every photon at
its first entry enters it as a *vertex*: a source of importance on the
glass. Only the vertex needs the sphere; the propagation to the distant
sources stays the free-space resolvent. With the defaults of the glass
bundle one frequency of the vertex takes tens of seconds
(``docs/event-and-laser.md``); the propagation is that of the point tables.

The jump
--------
Let :math:`\psi^\dagger` be the importance outside the glass
(:mod:`lighthit.receiver_adjoint`) and :math:`\tilde\psi = \psi^\dagger`
outside, :math:`0` inside. :math:`\tilde\psi` solves the free-space adjoint
equation everywhere except on the glass, where it jumps from 0 to
:math:`\psi^\dagger(R^+, \hat s)` along :math:`\hat s`; the derivative along
:math:`\hat s` of that jump is a surface source

.. math::
    \Big(\sigma_t - \hat s\cdot\nabla - \Gamma\Big)\tilde\psi = V, \qquad
    V(\mathbf x, \hat s) = -(\hat s\cdot\hat n)\,\psi^\dagger(R^+, \hat s)\,\delta(|\mathbf x| - R).

The importance is unique, so :math:`\tilde\psi = G V` with the free-space
resolvent :math:`G`. On the glass

* inward (:math:`\mu = \hat s\cdot\hat n < 0`): :math:`\psi^\dagger = A(\hat s)`,
  the acceptance, known: the inward vertex :math:`D = |\mu|\,A`;
* outward (:math:`\mu > 0`): :math:`\psi^\dagger` is the light that leaves the
  glass and returns after scatterings, order 1 (:math:`B_1`) and
  :math:`\ge 2` (:math:`B_{\ge2}`); the vertex is :math:`-\mu\,\psi^\dagger`.

By orders, with :math:`G_0` the resolvent without scattering,

.. math::
    \psi_0 = G_0 D, \qquad
    \psi_1 = G_0(\Gamma G_0 D - B_1), \qquad
    \psi_{\ge2} = G(\Gamma\psi_1 - B_{\ge2}),

where :math:`B_n` stands for :math:`\mu\,\psi_n^\dagger(R^+)` on the
outward half. Without the outward part, :math:`G_0 D` would count photons
that entered, left the glass and returned as new entries.

Notation
--------
==============================  ===========================  ========================
symbol                          name in the code             unit
==============================  ===========================  ========================
:math:`k`                       ``k``                        1/m
:math:`R`                       ``glass_radius_m``           m
:math:`\lambda,\ m`             pair of the acceptance       ``table.pair_lambda``,
                                                             ``table.pair_mu``
:math:`j`                       velocity degree              1
:math:`J`                       degree of the position on    1
                                the glass
:math:`J_{max}`                 ``vertex_degree``            :func:`plane_wave_degree`
:math:`\ell_{j,(\lambda m),n}`  ``local``                    boundary-frame vertex,
                                                             m\ :sup:`-2`, order
                                                             :math:`n`
:math:`V_{j,(\lambda m),n}(k)`  ``vertex``                   :math:`k`-frame vertex
:math:`\sigma_t`                ``sigma_t``                  :math:`\mu_t - i\omega/v`, 1/m
:math:`\gamma_\ell`             ``gamma``                    :math:`\mu_s g^\ell`, 1/m
==============================  ===========================  ========================

Method
------
1. **Plane-wave degree** (:func:`plane_wave_degree`): the highest position
   degree :math:`J_{max}` that the vertex needs at the largest :math:`kR`.
2. **Inward vertex** (:func:`inward_moments`): the moments
   :math:`\int_{-1}^{0} |\mu|\,\bar P_j^m \bar P_\lambda^m\,d\mu/(\pi R^2)`.
3. **Outward vertex of order** :math:`\ge 2` (:func:`outgoing_flux`): the
   exterior solve on the glass (:func:`lighthit.receiver_adjoint.solve_exterior`
   with :math:`r_{hi} = R`); its outward flux moments are :math:`M h`.
4. **Outward vertex of order 1** (:func:`first_return`): the geometric
   one-scattering return of :mod:`lighthit.receiver_first`, exact with the
   full HG phase function; a half-range ballistic jump would need very many
   Galerkin degrees in step 3.
5. **Wave frame** (:func:`wave_frame_vertex`): the vertex on the sphere in
   the frame of :math:`\hat k`,

   .. math::
       V_{j,(\lambda\mu)}(k) = 4\pi R^2 \sum_{J \le J_{max}} j_J(kR)\;
       i^J c(\lambda, j, J, \mu) \sum_\nu w_\nu\, c(\lambda, j, J, \nu)\,
       \ell_{j,(\lambda\nu)},

   the plane-wave expansion of :math:`e^{i\mathbf k\cdot\mathbf x}` on the
   sphere recoupled with the coefficients :math:`c` of
   :class:`lighthit.directional.CouplingTable` (:math:`w_\nu = 1` at
   :math:`\nu = 0`, 2 otherwise).
6. **Rows** (:func:`receiver_rows`): the three solves of the block
   :math:`m` of the angular system with the free tail, in place of the unit
   vector of the point detector.

``tests/test_receiver_vertex.py`` checks step 5 of the inward vertex against
a direct integral over the visible glass, step 6 with a unit vertex against
the point resolvent, and step 3 against the characteristic flux.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import spherical_jn

from .angular import ResolventRows, free_tail_ratios_m, solve_tail_system_m
from .axial_source import real_spherical_harmonics
from .directional import CouplingTable
from .medium import Medium
from .receiver import SphereSurface
from .receiver_adjoint import normalized_legendre, solve_exterior
from .receiver_first import MOMENT_POWERS, first_entry_profile

#: Highest acceptance degree of the geometric first return: the real
#: harmonics of degree 3 are cubic polynomials of the arrival direction, the
#: highest the ten moments of :mod:`lighthit.receiver_first` hold.
FIRST_RETURN_DEGREE = 3

#: Gauss-Legendre nodes per path interval of the first return (as
#: :func:`lighthit.receiver_first_fold.fold_first_entry`).
RETURN_PATH_ORDER = 8

#: Directions of the least-squares fit of the harmonics in the ten moments:
#: Gauss-Legendre latitudes times equally spaced azimuths, symmetric in
#: :math:`y \to -y`.
FIT_LATITUDES, FIT_AZIMUTHS = 6, 8


@dataclass(frozen=True)
class ReceiverVertexConfig:
    r"""Resolutions of the vertex; none of them is a physical cutoff.

    These fields and their values are part of the contract of a data bundle
    (``kernel_settings.receiver_vertex``): a route uses only tables built
    with the same values.

    Attributes
    ----------
    angular_pairs : int
        :math:`p` of the exterior solve of step 3; must cover the
        scattering degree, :math:`2p - 1 \ge L`.
    radial_nodes : int
        Nodes of its radial grid.
    exterior_relative_bound : float
        :math:`\epsilon` of its exterior radius; also the extent of the
        first return, :math:`e^{-\mu_t S} = \epsilon`.
    collision_relative_bound : float
        Bound of the omitted orders of its collision series.
    plane_wave_tolerance : float
        Bound of the omitted position degrees of step 1.
    radial_grading : float
        :math:`\kappa` of the radial grid, denser at the glass.
    return_angle_nodes : int
        Gauss-Legendre nodes in the outward cosine of the first return.
    return_path_nodes : int
        ``path_nodes`` of its profiles.

    Notes
    -----
    Measured by ``scripts/glass_entry_settings.py vertex``: a directional
    table of the glass (:math:`R = 0.216` m, synthetic medium, 3-30 m,
    :math:`\omega = 0` and 0.1 rad/ns, :math:`\lambda \le 1`) against one
    with 128 pairs and 800 radial nodes. The angular pairs set the error of
    the orders :math:`\ge 2`: 64 pairs (the default) 3 %, 96 pairs (the
    glass data bundle) 0.7 %. At 128 pairs 400 radial nodes give
    :math:`3\times10^{-5}` and 200 nodes :math:`1.4\times10^{-4}`; the
    grading :math:`\kappa = 2` against 1 changes :math:`10^{-6}`. The first
    return sets order 1: 32 angle nodes change it by :math:`3\times10^{-11}`
    and 128 path nodes by :math:`1.4\times10^{-8}`. The two relative bounds
    of :math:`10^{-10}` and the plane-wave tolerance of :math:`10^{-12}` are
    truncations set far below these errors. One frequency of the vertex with
    96 pairs, :math:`\lambda \le 3` and 200 wave numbers takes 36 s
    (14-core Mac under load, 2026-12-12).
    """
    angular_pairs: int = 64
    radial_nodes: int = 400
    exterior_relative_bound: float = 1e-10
    collision_relative_bound: float = 1e-10
    plane_wave_tolerance: float = 1e-12
    radial_grading: float = 2.
    return_angle_nodes: int = 64
    return_path_nodes: int = 256

    def __post_init__(self):
        for key in ('angular_pairs','radial_nodes','return_angle_nodes','return_path_nodes'):
            value=getattr(self,key)
            if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<2:
                raise ValueError(f'{key} must be an integer >=2')
        for key in ('exterior_relative_bound','collision_relative_bound','plane_wave_tolerance'):
            value=getattr(self,key)
            if not np.isfinite(value) or not 0<value<1:
                raise ValueError(f'{key} must lie in (0,1)')
        if not np.isfinite(self.radial_grading) or self.radial_grading<1:
            raise ValueError('radial_grading must be finite and >=1')


class BoundaryVertex(NamedTuple):
    r"""A vertex in the frame of :math:`\hat k` (step 5).

    Attributes
    ----------
    table : CouplingTable
        Pairs :math:`(\lambda, \mu)` and triples of the velocity degree
        :math:`J_{max} + \lambda_{max}`.
    vertex : (K, j_max + 1, pairs, 3) complex array
        :math:`V_{j,(\lambda\mu),n}(k)`, orders :math:`n`: inward
        :math:`D`, outward :math:`B_1`, :math:`B_{\ge2}`.
    """
    table: CouplingTable
    vertex: np.ndarray


class ReturnGeometry(NamedTuple):
    r"""Geometry of the first return to the unit sphere (step 4), shared by all wavelengths.

    Attributes
    ----------
    outward_cosine : (U,) array
        Gauss-Legendre nodes :math:`\mu_u` on :math:`(0, 1)`.
    weights : (U,) array
        Their weights.
    paths : (U, S) array
        Path nodes :math:`s`, glass radii.
    density : (U, S, 10) array
        Quadrature weight times :math:`dF_1/ds` of the profile at the nodes.
    polynomials : (U, 10, 16) array
        Coefficients of the real harmonics :math:`Y_\lambda^m`,
        :math:`\lambda \le 3`, of the arrival direction in the frame of the
        glass normal, in the ten moments of the pencil frame.
    """
    outward_cosine: np.ndarray
    weights: np.ndarray
    paths: np.ndarray
    density: np.ndarray
    polynomials: np.ndarray


def plane_wave_degree(kr: float, tolerance: float) -> int:
    r"""Step 1: the smallest :math:`J` with :math:`\sum_{l > J} (2l+1)\,|j_l(kR)| \le` ``tolerance``.

    With :math:`|j_l(z)| \le z^l/(2l+1)!!` the terms are bounded by
    :math:`b_l = (2l+1)z^l/(2l+1)!! = z^l/(2l-1)!!`; their ratio
    :math:`b_{l+1}/b_l = z/(2l+1)` falls with :math:`l`, so once it is below
    1 the tail is at most :math:`b_{J+1}/(1 - z/(2J+3))`.

    Parameters
    ----------
    kr : float
        :math:`z = kR \ge 0`.
    tolerance : float
        Bound of the omitted sum.

    Returns
    -------
    int

    Example
    -------
    >>> plane_wave_degree(0.0, 1e-12), plane_wave_degree(1.0, 1e-12), plane_wave_degree(5.0, 1e-12)
    (0, 12, 22)
    """
    z=kr
    degree=0
    term=1.
    while True:
        following=term*z/(2*degree+1)
        ratio=z/(2*degree+3)
        if ratio<1 and following/(1-ratio)<=tolerance:
            return degree
        degree+=1
        term=following


def wave_frame_vertex(k: np.ndarray, glass_radius_m: float, *, acceptance_degree: int,
                      vertex_degree: int, local: np.ndarray) -> BoundaryVertex:
    r"""Step 5: the vertex on the glass, given in the frame of the glass normal, in the frame of :math:`\hat k`.

    For every triple :math:`t = (\lambda, j, J)` of
    :class:`lighthit.directional.CouplingTable` with :math:`J \le J_{max}`:

    .. math::
        V_{j,(\lambda\mu)}(k) \mathrel{+}= 4\pi R^2\, j_J(kR)\, \mathrm{pair}_{t,(\lambda\mu)}
        \sum_\nu \mathrm{nu}_{t,\nu}\,\ell_{j,(\lambda\nu)} ,

    with ``pair_weight`` :math:`= i^J c(\lambda, j, J, \mu)` and
    ``nu_weight`` :math:`= w_\nu c(\lambda, j, J, \nu)`.

    Parameters
    ----------
    k : (K,) array
        Wave numbers, 1/m.
    glass_radius_m : float
        :math:`R`, m.
    acceptance_degree : int
        Highest :math:`\lambda`.
    vertex_degree : int
        :math:`J_{max}`.
    local : (j_max + 1, pairs, orders) complex array
        :math:`\ell_{j,(\lambda\nu)}` in the frame of the glass normal,
        :math:`j_{max} = J_{max} + \lambda_{max}`.

    Returns
    -------
    BoundaryVertex

    Example
    -------
    An isotropic acceptance with a constant local vertex at :math:`k = 0`
    gives :math:`4\pi R^2` times it:

    >>> local = np.zeros((1, 1, 1), complex); local[0, 0, 0] = 1.0
    >>> vertex = wave_frame_vertex(np.array([0.0]), 1.0, acceptance_degree=0, vertex_degree=0,
    ...                            local=local)
    >>> round(float(vertex.vertex[0, 0, 0, 0].real / (4 * np.pi)), 12)
    1.0
    """
    R=glass_radius_m
    spatial_degree=vertex_degree
    velocity_degree=spatial_degree+acceptance_degree
    # 1. couplings of the triples (lambda, j, J) and the Bessel functions j_J(kR)
    coupling=CouplingTable.build(velocity_degree,acceptance_degree)
    bessel=spherical_jn(np.arange(spatial_degree+1)[None,:],np.asarray(k)[:,None]*R)
    output=np.zeros((len(k),velocity_degree+1,coupling.pairs,local.shape[-1]),complex)
    for triple,(lam,j,J) in enumerate(zip(coupling.triple_lambda,coupling.triple_l,coupling.triple_J)):
        if J>spatial_degree:
            continue
        pick=np.flatnonzero(coupling.pair_lambda==lam)
        # 2. sum over nu of w_nu c(lambda, j, J, nu) l_{j,(lambda nu)}
        coefficient=np.zeros(local.shape[-1],complex)
        for pair in pick:
            nu=coupling.pair_mu[pair]
            coefficient+=coupling.nu_weight[triple,nu]*local[j,pair]
        # 3. times 4 pi R^2 j_J(kR) i^J c(lambda, j, J, mu) for every mu
        for pair in pick:
            output[:,j,pair]+=4*np.pi*R*R*bessel[:,J,None]*coupling.pair_weight[triple,pair]*coefficient[None,:]
    return BoundaryVertex(table=coupling, vertex=output)


def inward_moments(table: CouplingTable, glass_radius_m: float, *, velocity_degree: int,
                   acceptance_degree: int) -> np.ndarray:
    r"""Step 2: :math:`\ell_{j,(\lambda m),0} = \frac{1}{\pi R^2}\int_{-1}^{0}|\mu|\,\bar P_j^m(\mu)\,\bar P_\lambda^m(\mu)\,d\mu`.

    The inward flux through the glass per unit cross-section, with the
    acceptance :math:`\bar P_\lambda^m`. Gauss-Legendre with
    :math:`\lceil(j_{max} + \lambda_{max} + 2)/2\rceil` nodes on
    :math:`(-1, 0)` is exact for these polynomials.

    Parameters
    ----------
    table : CouplingTable
        Pairs :math:`(\lambda, m)`.
    glass_radius_m : float
        :math:`R`, m.
    velocity_degree : int
        :math:`j_{max}`.
    acceptance_degree : int
        :math:`\lambda_{max}`.

    Returns
    -------
    (j_max + 1, pairs, 3) complex array
        Order 0 filled, orders 1 and :math:`\ge 2` zero.

    Example
    -------
    :math:`\int_{-1}^0 |\mu|\,d\mu/2 = 1/4` for :math:`j = \lambda = 0`:

    >>> local = inward_moments(CouplingTable.build(0, 0), 1.0, velocity_degree=0, acceptance_degree=0)
    >>> round(float(local[0, 0, 0].real * np.pi), 12)
    0.25
    """
    R=glass_radius_m
    order=(velocity_degree+acceptance_degree+3)//2
    x,w=np.polynomial.legendre.leggauss(max(2,order))
    mu=(x-1)/2
    w=w/2
    local=np.zeros((velocity_degree+1,table.pairs,3),complex)
    for p,(lam,m) in enumerate(zip(table.pair_lambda,table.pair_mu)):
        degrees=np.arange(m,velocity_degree+1)
        q=normalized_legendre(mu,m,degrees)
        a=normalized_legendre(mu,m,np.array([lam]))[:,0]
        local[degrees,p,0]=q.T@(w*(-mu)*a)/(np.pi*R*R)
    return local


def incoming_vertex(k: np.ndarray, glass_radius_m: float, acceptance_degree: int, *,
                    spatial_degree: int) -> BoundaryVertex:
    r"""Steps 2 and 5 for the inward part alone: :math:`D` in the frame of :math:`\hat k`.

    This part alone counts also photons that return into the glass again;
    the first-entry vertex is :func:`first_entry_vertex`.

    Parameters
    ----------
    k : (K,) array
        Wave numbers, 1/m.
    glass_radius_m : float
        :math:`R`, m.
    acceptance_degree : int
        Highest :math:`\lambda`.
    spatial_degree : int
        :math:`J_{max}`.

    Returns
    -------
    BoundaryVertex
        Orders 1 and :math:`\ge 2` zero.

    Example
    -------
    At :math:`k = 0` the isotropic inward moment is
    :math:`\frac{1}{\pi R^2}\int_{-1}^0 |\mu|\,(\bar P_0^0)^2\,d\mu
    = \frac{1}{\pi R^2}\cdot\frac12\cdot\frac12 = \frac{1}{4\pi R^2}`
    (:math:`\bar P_0^0 = 1/\sqrt2`), and step 5 multiplies it by the area
    :math:`4\pi R^2 j_0(0)`:

    >>> vertex = incoming_vertex(np.array([0.0]), 0.2, 0, spatial_degree=2)
    >>> round(float(vertex.vertex[0, 0, 0, 0].real), 12)
    1.0
    """
    velocity_degree=spatial_degree+acceptance_degree
    table=CouplingTable.build(velocity_degree,acceptance_degree)
    local=inward_moments(table,glass_radius_m,velocity_degree=velocity_degree,
                         acceptance_degree=acceptance_degree)
    return wave_frame_vertex(k,glass_radius_m,acceptance_degree=acceptance_degree,
                             vertex_degree=spatial_degree,local=local)


def outgoing_flux(returning: np.ndarray, m: int, degree: int) -> np.ndarray:
    r"""Step 3: flux moments :math:`(Mh)_j`, :math:`j = m..` ``degree``, of a field without inward characteristics.

    .. math::
        (Mh)_j = a_{j+1}\,h_{j+1} + a_j\,h_{j-1}, \qquad
        a_j = \sqrt{\frac{j^2 - m^2}{(2j-1)(2j+1)}},

    the recurrence :math:`\mu\bar P_j^m = a_{j+1}\bar P_{j+1}^m + a_j\bar P_{j-1}^m`.
    The inward characteristics of the solved field vanish on the glass, so
    the full-range flux is the outward flux; integrating the reconstructed
    Galerkin polynomial over the outward half only would invent inward
    leakage between the angular nodes.

    Parameters
    ----------
    returning : (D, orders) complex array
        :math:`h_{mj}`, :math:`j = m..m+D-1`, :math:`D > ` ``degree`` :math:`+ 1 - m`.
    m : int
        Order.
    degree : int
        Highest :math:`j` of the result.

    Returns
    -------
    (degree + 1 - m, orders) complex array

    Example
    -------
    :math:`\bar P_0^0` alone has the flux :math:`a_1 = 1/\sqrt3` in degree 1:

    >>> np.round(outgoing_flux(np.array([[1.0], [0.0], [0.0]], complex), 0, 1).real, 6).ravel().tolist()
    [0.0, 0.57735]
    """
    if returning.shape[0]<=degree+1-m:
        raise ValueError('boundary angular grid must cover vertex streaming moments')
    result=np.empty((degree+1-m,returning.shape[1]),complex)
    for j in range(m,degree+1):
        flux=np.sqrt(((j+1)**2-m*m)/((2*j+1)*(2*j+3)))*returning[j+1-m]
        if j>m:
            flux+=np.sqrt((j*j-m*m)/((2*j-1)*(2*j+1)))*returning[j-1-m]
        result[j-m]=flux
    return result


@lru_cache(maxsize=2)
def return_geometry(g: float, extent: float, angle_nodes: int, path_nodes: int) -> ReturnGeometry:
    r"""Step 4, geometry: first-entry profiles of pencils that leave the unit sphere, and the harmonic fit.

    A photon leaves the glass at the outward cosine :math:`\mu_u`: a pencil
    that starts on the sphere with :math:`\cos\theta = -\mu_u` to the centre
    (``outgoing_boundary``). Its profile :math:`F_1(s)` up to the extent is
    differentiated (PCHIP) at :data:`RETURN_PATH_ORDER` Gauss nodes per
    interval. The real harmonics :math:`Y_\lambda^m`, :math:`\lambda \le 3`,
    of the arrival direction in the frame of the normal are cubic
    polynomials of the direction in the pencil frame; their coefficients in
    the ten moments :math:`x^i z^j` (with :math:`y^2 = 1 - x^2 - z^2`) are
    fitted by least squares on :data:`FIT_LATITUDES` :math:`\times`
    :data:`FIT_AZIMUTHS` directions, exact for the harmonics even in
    :math:`y`; the odd ones have zero moments.

    Parameters
    ----------
    g : float
        HG asymmetry.
    extent : float
        Largest path, glass radii.
    angle_nodes : int
        Nodes :math:`\mu_u`.
    path_nodes : int
        ``path_nodes`` of the profiles.

    Returns
    -------
    ReturnGeometry

    Example
    -------
    >>> geometry = return_geometry(0.9, 20.0, angle_nodes=4, path_nodes=16)
    >>> geometry.paths.shape[0], geometry.density.shape[-1], geometry.polynomials.shape
    (4, 10, (4, 10, 16))
    """
    # 1. Gauss rules in the outward cosine and in every path interval
    x,w=np.polynomial.legendre.leggauss(angle_nodes)
    mu=(x+1)/2
    weights=w/2
    gauss_nodes,gauss_weights=np.polynomial.legendre.leggauss(RETURN_PATH_ORDER)
    # 2. directions of the fit, symmetric in y -> -y
    latitude_cosines,_=np.polynomial.legendre.leggauss(FIT_LATITUDES)
    azimuths=np.arange(FIT_AZIMUTHS)*2*np.pi/FIT_AZIMUTHS
    z=np.repeat(latitude_cosines,FIT_AZIMUTHS)
    azimuth=np.tile(azimuths,FIT_LATITUDES)
    directions=np.stack((np.sqrt(1-z*z)*np.cos(azimuth),np.sqrt(1-z*z)*np.sin(azimuth),z),axis=-1)
    design=np.stack([directions[:,0]**i*directions[:,2]**j for i,j in MOMENT_POWERS],axis=-1)
    paths=[]
    density=[]
    polynomials=[]
    for cosine in mu:
        # 3. profile of the pencil that leaves the unit sphere, weighted density at the Gauss nodes
        profile=first_entry_profile(SphereSurface(1.),distance_m=1.,direction_cosine=-cosine,g=g,
            max_path_m=extent,path_nodes=path_nodes,outgoing_boundary=True)
        half_width=np.diff(profile.path_m)/2
        nodes=(profile.path_m[1:]+profile.path_m[:-1])[:,None]/2+half_width[:,None]*gauss_nodes
        paths.append(nodes.ravel())
        derivative=PchipInterpolator(profile.path_m,profile.cumulative_m_inv,axis=0).derivative()
        density.append((half_width[:,None,None]*gauss_weights[None,:,None]*derivative(nodes)).reshape(-1,10))
        sine=np.sqrt((1-cosine)*(1+cosine))
        # 4. harmonics of the fit directions in the frame of the glass normal, fitted in the moments
        rotated=np.stack((cosine*directions[:,0]+sine*directions[:,2],directions[:,1],
                          -sine*directions[:,0]+cosine*directions[:,2]),axis=-1)
        harmonics=real_spherical_harmonics(FIRST_RETURN_DEGREE,rotated)
        polynomials.append(np.linalg.lstsq(design,harmonics,rcond=None)[0])
    return ReturnGeometry(outward_cosine=mu, weights=weights, paths=np.asarray(paths),
                          density=np.asarray(density), polynomials=np.asarray(polynomials))


def first_return(omega_per_ns: float, medium: Medium, *, glass_radius_m: float,
                 table: CouplingTable, velocity_degree: int,
                 config: ReceiverVertexConfig) -> np.ndarray:
    r"""Step 4: outward vertex of order 1, :math:`\mu\,\psi_1^\dagger(R^+)`, with the full HG phase function.

    For the outward cosine :math:`\mu_u` the returning light with the
    acceptance :math:`Y_\lambda^m` is

    .. math::
        \psi_u = \frac{\mu_s}{R}\sum_n e^{-\sigma_t R s_n}\,
        \Delta F_1(s_n)\cdot c_{\lambda m}(\mu_u)\; N_m,

    (:class:`ReturnGeometry`: :math:`\Delta F_1` the weighted density,
    :math:`c` the harmonic fit; :math:`F = F_1/R` on a sphere of radius
    :math:`R`; :math:`N_m` as in :func:`lighthit.receiver_adjoint.ballistic_moments`),
    projected with the outward flux weight:

    .. math::
        \ell_{j,(\lambda m),1} = \sum_u w_u\,\mu_u\,\bar P_j^m(\mu_u)\,\psi_u .

    The extent is :math:`-\ln\epsilon/(\mu_t R)` glass radii.

    Parameters
    ----------
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : Medium
        The water at one wavelength: :math:`\mu_s`, :math:`\mu_t`, :math:`g`
        and the group velocity.
    glass_radius_m : float
        :math:`R`, m.
    table : CouplingTable
        Pairs; acceptance degree at most :data:`FIRST_RETURN_DEGREE`.
    velocity_degree : int
        :math:`j_{max}`.
    config : ReceiverVertexConfig

    Returns
    -------
    (j_max + 1, pairs) complex array

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> local = first_return(0.0, synthetic_medium(), glass_radius_m=0.2,
    ...                      table=CouplingTable.build(2, 0), velocity_degree=2,
    ...                      config=ReceiverVertexConfig(return_angle_nodes=4, return_path_nodes=16))
    >>> local.shape, bool(local[0, 0].real > 0)
    ((3, 1), True)
    """
    if table.acceptance_degree>FIRST_RETURN_DEGREE:
        raise ValueError('geometric return requires acceptance degree <=3')
    R=glass_radius_m
    extent=-np.log(config.exterior_relative_bound)/(medium.extinction_per_m*R)
    geometry=return_geometry(medium.g,extent,angle_nodes=config.return_angle_nodes,
                             path_nodes=config.return_path_nodes)
    folded=medium.scattering_per_m/R*np.einsum('un,unm->um',
        np.exp(-(medium.extinction_per_m-1j*omega_per_ns/medium.speed_m_per_ns)*R*geometry.paths),
        geometry.density)
    result=np.zeros((velocity_degree+1,table.pairs),complex)
    mu=geometry.outward_cosine
    for pair,(lam,m) in enumerate(zip(table.pair_lambda,table.pair_mu)):
        norm=1/np.sqrt(2*np.pi if m==0 else np.pi)
        response=np.sum(folded*geometry.polynomials[:,:,lam*lam+lam+m],axis=1)/norm
        result[m:,pair]=normalized_legendre(mu,m,np.arange(m,velocity_degree+1)).T@(geometry.weights*mu*response)
    return result


def first_entry_vertex(k: np.ndarray, omega_per_ns: float, medium: Medium, surface: SphereSurface,
                       scattering_degree: int, acceptance_degree: int, *,
                       config: ReceiverVertexConfig | None = None, report: dict | None = None,
                       _minimum_return_degree: int = 0) -> BoundaryVertex:
    r"""The first-entry vertex of the glass at one frequency (steps 1-5).

    Parameters
    ----------
    k : (K,) array
        Nonnegative wave numbers, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : Medium
        The water at one wavelength; without scattering only the inward
        vertex is left.
    surface : SphereSurface
        One radius :math:`R`.
    scattering_degree : int
        :math:`L` of the HG scattering, as in the point resolvent.
    acceptance_degree : int
        Highest :math:`\lambda`, at most :data:`FIRST_RETURN_DEGREE` in
        scattering water.
    config : ReceiverVertexConfig, optional
        The defaults if omitted.
    report : dict, optional
        Filled with the degrees, the exterior solves and the receiver
        contract.
    _minimum_return_degree : int
        Skip the exterior solves of :math:`\lambda` below it (their outward
        order :math:`\ge 2` stays zero): the rows of a table built at a lower
        acceptance degree are reused (``DirectionalCache.build``).

    Returns
    -------
    BoundaryVertex

    Example
    -------
    In water that does not scatter only the inward part is left:

    >>> from dataclasses import replace
    >>> from lighthit.medium import synthetic_medium
    >>> clear = replace(synthetic_medium(), scattering_per_m=0.0)
    >>> vertex = first_entry_vertex(k=np.array([0.0, 1.0]), omega_per_ns=0.0, medium=clear,
    ...                             surface=SphereSurface(0.2), scattering_degree=4,
    ...                             acceptance_degree=1)
    >>> bool(np.all(vertex.vertex[..., 1:] == 0)), vertex.table.acceptance_degree
    (True, 1)
    """
    config=config or ReceiverVertexConfig()
    if not isinstance(surface,SphereSurface) or surface.radius_m.ndim!=0:
        raise ValueError('one explicit spherical receiver radius required')
    R=float(surface.radius_m)
    k=np.asarray(k,float)
    if k.ndim!=1 or not len(k) or not np.isfinite(k).all() or np.any(k<0):
        raise ValueError('finite nonnegative wave numbers required')
    if 2*config.angular_pairs-1<scattering_degree:
        raise ValueError('boundary angular grid must cover scattering degree')
    # 1. position degree of the plane wave on the glass
    degree=plane_wave_degree(float(np.max(k)*R),config.plane_wave_tolerance)
    velocity_degree=degree+acceptance_degree
    table=CouplingTable.build(velocity_degree,acceptance_degree)
    # 2. inward vertex
    local=inward_moments(table,R,velocity_degree=velocity_degree,acceptance_degree=acceptance_degree)
    diagnostics=[]
    if medium.scattering_per_m:
        # 3. outward vertex of order >= 2 from the exterior solve on the glass
        for lam in range(_minimum_return_degree,acceptance_degree+1):
            solution=solve_exterior(medium,R,lam,angular_pairs=config.angular_pairs,
                radial_nodes=config.radial_nodes,farthest_m=R,omega_per_ns=omega_per_ns,
                exterior_relative_bound=config.exterior_relative_bound,factored=True,
                collision_relative_bound=config.collision_relative_bound,
                scattering_degree=scattering_degree,radial_grading=config.radial_grading)
            diagnostics.append(solution.report)
            alpha=4*np.pi/(2*lam+1)
            for pair in np.flatnonzero(table.pair_lambda==lam):
                m=int(table.pair_mu[pair])
                pick=np.flatnonzero(solution.modes[:,0]==m)
                norm=alpha/np.sqrt(2*np.pi if m==0 else np.pi)
                local[m:,pair,1:]=outgoing_flux(solution.components[0,pick,1:],m,velocity_degree)/norm
        # 4. outward vertex of order 1, geometric
        local[:,:,1]=first_return(omega_per_ns,medium,glass_radius_m=R,table=table,
                                  velocity_degree=velocity_degree,config=config)
    # 5. into the frame of k
    vertex=wave_frame_vertex(k,R,acceptance_degree=acceptance_degree,vertex_degree=degree,local=local)
    if report is not None:
        report.update(receiver_vertex_degree=degree,receiver_velocity_degree=velocity_degree,
            boundary_solvers=diagnostics,receiver_contract=dict(schema='lighthit/first-entry-sphere/1',
            radius_m=R,solver='boundary-jump-exact-free-tail',numerics=asdict(config),
            scattering_degree=int(scattering_degree),convergence_verified=False))
    return vertex


def receiver_rows(k: np.ndarray, omega_per_ns: float, medium: Medium, scattering_degree: int,
                  source_degree: int, acceptance_degree: int, vertex: np.ndarray,
                  table: CouplingTable, *, backend: str = 'numpy') -> ResolventRows:
    r"""Step 6: rows of the resolvents of orders 1 and :math:`\ge 2` with the vertex in place of :math:`e_\lambda`.

    In the block :math:`m` of the angular system of :mod:`lighthit.angular`,
    closed above :math:`N = \max(L, j_{max})` by its free tail,

    .. math::
        A_0 x = D, \qquad A_0 h^{(1)} = \gamma x - B_1, \qquad
        A\,h^{(\ge2)} = \gamma h^{(1)} - B_{\ge2},

    i.e. :math:`G_0(\Gamma G_0 D - B_1)` and
    :math:`G(\Gamma\psi_1 - B_{\ge2})`. Degrees above :math:`N` follow
    from the free ratios, :math:`h_{\ell+1} = R_\ell h_\ell`. A unit vertex
    gives the rows of the point detector
    (:func:`lighthit.angular.resolvent_rows`).

    Parameters
    ----------
    k : (K,) array
        Wave numbers, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : Medium
        The water at one wavelength: :math:`\sigma_t` and :math:`\gamma_\ell`.
    scattering_degree : int
        :math:`L`.
    source_degree : int
        Highest source degree of the rows.
    acceptance_degree : int
        Highest :math:`\lambda`.
    vertex : (K, j_max + 1, pairs, 3) complex array
        :class:`BoundaryVertex` ``.vertex``.
    table : CouplingTable
        Its pairs.
    backend : str
        Backend of the free ratios, ``'numpy'`` (the default, no compiler
        needed) or ``'numba'``.

    Returns
    -------
    ResolventRows
        ``(m, lambda) -> (K, max(N, source_degree) + 1)`` arrays.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> table = CouplingTable.build(2, 0)
    >>> unit = np.zeros((1, 3, 1, 3), complex); unit[:, 0, 0, 0] = 1.0
    >>> rows = receiver_rows(np.array([0.1]), 0.0, synthetic_medium(), scattering_degree=4,
    ...                      source_degree=4, acceptance_degree=0, vertex=unit, table=table)
    >>> sorted(rows.first), rows.first[(0, 0)].shape
    ([(0, 0)], (1, 5))
    """
    L=int(scattering_degree)
    top_source=int(source_degree)
    top_acceptance=int(acceptance_degree)
    # 1. block size N above which the free tail closes the system
    N=max(L,vertex.shape[1]-1)
    output=max(N,top_source)
    sigma_t=medium.extinction_per_m-1j*omega_per_ns/medium.speed_m_per_ns
    ratios=free_tail_ratios_m(k_per_m=k,d0_per_m=sigma_t,degree=output,max_m=top_acceptance,backend=backend)
    gamma=medium.scattering_per_m*medium.g**np.arange(N+1)
    gamma[np.arange(N+1)>L]=0.
    first={}
    multiple={}
    for pair,(lam,m) in enumerate(zip(table.pair_lambda,table.pair_mu)):
        m=int(m)
        lam=int(lam)
        size=N+1-m
        # 2. the vertex of the pair as the right-hand sides D, B_1, B_>=2
        rhs=np.zeros((len(k),size,3),complex)
        upper=min(vertex.shape[1],N+1)
        rhs[:,:upper-m]=vertex[:,m:upper,pair]
        tail=ratios[:,m,N]
        gamma_m=gamma[m:]
        # 3. G0 D, then G0 (Gamma G0 D - B1), then G (Gamma psi1 - B>=2)
        free=solve_tail_system_m(k_per_m=k,d0_per_m=sigma_t,tail=tail,gamma=np.zeros(size),
                                 rhs=rhs[:,:,0],m=m)
        one=solve_tail_system_m(k_per_m=k,d0_per_m=sigma_t,tail=tail,gamma=np.zeros(size),
                                rhs=free*gamma_m-rhs[:,:,1],m=m)
        many=solve_tail_system_m(k_per_m=k,d0_per_m=sigma_t,tail=tail,gamma=gamma_m,
                                 rhs=one*gamma_m-rhs[:,:,2],m=m)
        # 4. degrees above N from the free ratios
        for target,low in ((first,one),(multiple,many)):
            full=np.zeros((len(k),output+1),complex)
            full[:,m:N+1]=low
            if output>N:
                full[:,N+1:]=low[:,-1:]*np.cumprod(ratios[:,m,N:output],axis=1)
            target[(m,lam)]=full
    return ResolventRows(first=first, multiple=multiple)
