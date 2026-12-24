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
sources stays the free-space resolvent, that of the point tables.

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
The acceptance is :math:`Y_\lambda^m` with the order :math:`m` (the azimuthal
index) everywhere; :math:`\nu` is the summation index of step 5 and
:math:`\mu` always the cosine :math:`\hat s\cdot\hat n`.

==============================  ===============================  ==============================
symbol                          name in the code                 unit
==============================  ===============================  ==============================
:math:`k`                       ``k``                            1/m
:math:`R`                       ``glass_radius_m``               m
:math:`\omega`                  ``omega_per_ns``                 rad/ns
:math:`\lambda,\ m`             ``table.pair_lambda``,           1
                                ``table.pair_mu``
:math:`\mu`                     cosine to the glass normal       1
:math:`j`                       velocity degree                  1
:math:`J`                       degree of the position on        1
                                the glass
:math:`J_{max}`                 ``vertex_degree`` (argument      1
                                ``spatial_degree`` of
                                :func:`incoming_vertex`)
:math:`j_{max}`                 ``velocity_degree``,             1
                                :math:`J_{max} + \lambda_{max}`
:math:`\ell_{j,(\lambda m),n}`  ``local``: vertex in the         m\ :sup:`-2`
                                frame of the glass normal,
                                order :math:`n`
:math:`V_{j,(\lambda m),n}(k)`  ``vertex``: vertex in the        m\ :sup:`-2`
                                frame of :math:`\hat k`
:math:`c(\lambda,j,J,m)`        ``CouplingTable``                1
:math:`w_\nu`                   1 at :math:`\nu = 0`, 2          1
                                otherwise
:math:`N_m`                     ``harmonic_norm``:               1
                                :math:`\sqrt{2\pi}` at
                                :math:`m = 0`, else
                                :math:`\sqrt\pi`
:math:`\alpha_\lambda`          :math:`4\pi/(2\lambda+1)`        1
:math:`h_{mj}`                  solution of the exterior         m\ :sup:`-2`
                                problem
:math:`\epsilon`                ``exterior_relative_bound``      1
:math:`\sigma_t`                ``sigma_t``                      :math:`\mu_t - i\omega/v`, 1/m
:math:`\gamma_\ell`             ``gamma``                        :math:`\mu_s g^\ell`
                                                                 for :math:`\ell \le L`,
                                                                 0 above, 1/m
:math:`\rho_\ell`               ``ratios``: free ratios          1
                                :math:`h_{\ell+1}/h_\ell`
==============================  ===============================  ==============================

Method
------
1. **Plane-wave degree** (:func:`plane_wave_degree`): the highest position
   degree :math:`J_{max}` that the vertex needs at the largest :math:`kR`.
2. **Inward vertex** (:func:`inward_moments`): the moments
   :math:`\int_{-1}^{0} |\mu|\,\bar P_j^m \bar P_\lambda^m\,d\mu/(\pi R^2)`.
3. **Outward vertex of order** :math:`\ge 2`: zero. A photon that leaves the
   glass comes back after two or more scatterings about 60 times more rarely
   than after one (``scripts/glass_return_mc.py``, the numbers in
   :class:`ReceiverVertexConfig`). With ``later_return`` it is solved for
   (:func:`exterior_return`): the exterior solve on the glass (:func:`lighthit.receiver_adjoint.solve_exterior`
   with :math:`r_{hi} = R`) gives :math:`h_{mj}`, the response to the
   acceptance :math:`\alpha_\lambda Y_\lambda^m`, with
   :math:`\alpha_\lambda = 4\pi/(2\lambda+1)` of the addition theorem
   :math:`\sum_m Y_\lambda^m(\hat s) Y_\lambda^m(\hat\ell) = (2\lambda+1)/(4\pi)\,P_\lambda(\hat s\cdot\hat\ell)`
   and :math:`N_m` the norm of the azimuthal factor of
   :math:`Y_\lambda^m` (:func:`harmonic_norm`). Its outward flux moments are
   :math:`M h` (:func:`outgoing_flux`); the vertex for a unit
   :math:`Y_\lambda^m` is

   .. math::
       \ell_{j,(\lambda m),\ge2} = \frac{N_m}{\alpha_\lambda}\,(M h)_j .

4. **Outward vertex of order 1** (:func:`first_return`): the geometric
   one-scattering return of :mod:`lighthit.receiver_first`, exact with the
   full HG phase function; a half-range ballistic jump would need very many
   Galerkin degrees in step 3. It is the only source of the order 1 of the
   vertex.
5. **Wave frame** (:func:`wave_frame_vertex`): the vertex on the sphere in
   the frame of :math:`\hat k`,

   .. math::
       V_{j,(\lambda m)}(k) = 4\pi R^2 \sum_{J \le J_{max}} j_J(kR)\;
       i^J c(\lambda, j, J, m) \sum_\nu w_\nu\, c(\lambda, j, J, \nu)\,
       \ell_{j,(\lambda\nu)},

   the plane-wave expansion of :math:`e^{i\mathbf k\cdot\mathbf x}` on the
   sphere recoupled with the coefficients :math:`c` of
   :class:`lighthit.directional.CouplingTable` (:math:`w_\nu = 1` at
   :math:`\nu = 0`, 2 otherwise).
6. **Rows** (:func:`receiver_rows`): the three solves of the block
   :math:`m` of the angular system with the free tail, in place of the unit
   vector of the point detector.

:func:`first_entry_vertex` runs steps 1-5 for one frequency.
``tests/test_receiver_vertex.py`` checks step 5 of the inward vertex against
a direct integral over the visible glass, step 6 with a unit vertex against
the point resolvent, step 3 against the characteristic flux and step 4
against an independent quadrature of the isotropic return and against a
refinement of the nodes, and the harmonic fit and the rotation of the
return geometry against the harmonics themselves.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import lru_cache
from itertools import product
from typing import NamedTuple

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import spherical_jn

from .angular import ResolventRows, free_tail_ratios_m, solve_tail_system_m
from .axial_source import real_spherical_harmonics
from .directional import CouplingTable, first_entry_contract
from .medium import Medium
from .phase_functions import HenyeyGreenstein, PhaseFunction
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
#: :math:`y \to -y`. The fit needs at least ten independent directions
#: (the ten moments); these give 48. The harmonics even in :math:`y` are cubic
#: polynomials in :math:`(x, z)` and are fitted to round-off
#: (``tests/test_receiver_vertex.py``, ``test_harmonic_fit_...``).
FIT_LATITUDES, FIT_AZIMUTHS = 6, 8

#: Entries of the cache of :func:`return_geometry`: the geometry of one
#: medium (its phase function and extent) and of the one used just before it.
RETURN_GEOMETRY_CACHE = 2


@dataclass(frozen=True)
class ReceiverVertexConfig:
    r"""Resolutions of the vertex; none of them is a physical cutoff.

    These fields and their values are part of the contract of a data bundle
    (``kernel_settings.receiver_vertex``): a route uses only tables built
    with the same values.

    Attributes
    ----------
    later_return : bool
        Solve step 3 for the light that returns to the glass after two and
        more scatterings. Off by default, see the notes. Tables whose
        manifest does not name this field were built with the solve
        (:meth:`from_record`).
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
    angular_extrapolation : bool
        Solve step 3 with :math:`p` and :math:`2p` pairs and combine the two
        vertices as :math:`(4\ell_{2p} - \ell_p)/3`, the combination for an
        error :math:`\propto 1/p^2`. Read for the tables that were built so;
        the notes tell why new ones leave the solve out.

    Raises
    ------
    ValueError
        An integer field below 2 or not an integer; a bound outside
        :math:`(0, 1)`; a grading below 1 or not finite.

    Notes
    -----
    The return after two and more scatterings is small, and the solve of
    step 3 does not reach it. In the synthetic water at 450 nm
    (:math:`R = 0.2` m, :math:`\omega = 0`) the vertex moment
    :math:`\ell` of an isotropic acceptance is

    ==============================================  =====================
    light                                           ``local[0, 0]``, 1/m2
    ==============================================  =====================
    back after one scattering, geometry of step 4   1.1256e-4
    the same, :math:`2\times10^9` photons            (1.1255 +- 0.003)e-4
    back after two and more, the same photons       (1.94 +- 0.04)e-6
    the solve of step 3 with 96 pairs               -1.5e-4
    with 192 pairs                                  -2.1e-5
    both combined by ``angular_extrapolation``      +2.4e-5
    ==============================================  =====================

    The photons are those of ``scripts/glass_return_mc.py``. Zero is
    therefore a better value than the solve, and it costs nothing, while one
    frequency of the solve takes a minute and more.

    The first return sets order 1: 32 angle nodes change it by
    :math:`3\times10^{-11}` and 128 path nodes by :math:`1.4\times10^{-8}`
    (``scripts/glass_entry_settings.py vertex``).

    Example
    -------
    >>> ReceiverVertexConfig().angular_pairs, ReceiverVertexConfig().later_return
    (64, False)
    >>> ReceiverVertexConfig(angular_pairs=1)
    Traceback (most recent call last):
        ...
    ValueError: angular_pairs must be an integer >=2
    """
    angular_pairs: int = 64
    radial_nodes: int = 400
    exterior_relative_bound: float = 1e-10
    collision_relative_bound: float = 1e-10
    plane_wave_tolerance: float = 1e-12
    radial_grading: float = 2.
    return_angle_nodes: int = 64
    return_path_nodes: int = 256
    angular_extrapolation: bool = False
    later_return: bool = False

    def __post_init__(self):
        for key in ('angular_extrapolation', 'later_return'):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f'{key} must be boolean')
        for key in ('angular_pairs', 'radial_nodes', 'return_angle_nodes', 'return_path_nodes'):
            value = getattr(self, key)
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f'{key} must be an integer >=2')
        for key in ('exterior_relative_bound', 'collision_relative_bound', 'plane_wave_tolerance'):
            value = getattr(self, key)
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f'{key} must lie in (0,1)')
        if not np.isfinite(self.radial_grading) or self.radial_grading < 1:
            raise ValueError('radial_grading must be finite and >=1')

    def record(self) -> dict:
        """The fields for a contract or a manifest.

        A field is written only when it differs from what the tables did before
        it existed (``later_return`` on, ``angular_extrapolation`` off), so the
        older tables keep their contract.

        Example
        -------
        >>> ReceiverVertexConfig().record()['later_return']
        False
        >>> sorted(set(ReceiverVertexConfig().record())
        ...        ^ set(ReceiverVertexConfig(later_return=True, angular_extrapolation=True).record()))
        ['angular_extrapolation', 'later_return']
        """
        fields = asdict(self)
        if not self.angular_extrapolation:
            del fields['angular_extrapolation']
        if self.later_return:
            del fields['later_return']
        return fields

    @classmethod
    def from_record(cls, fields: dict) -> 'ReceiverVertexConfig':
        """The settings of a contract or a manifest; one without ``later_return`` comes from a table with the solve.

        Example
        -------
        >>> ReceiverVertexConfig.from_record({'angular_pairs': 96}).later_return
        True
        >>> config = ReceiverVertexConfig(angular_pairs=96)
        >>> ReceiverVertexConfig.from_record(config.record()) == config
        True
        """
        return cls(**{'later_return': True, **fields})

    def angular_rules(self) -> tuple[tuple[int, float], ...]:
        r"""Pairs of the exterior solves of step 3 and the weight of each vertex.

        One solve, or the Richardson pair for an error :math:`\propto 1/p^2`:

        .. math::
            \ell = \frac{4\,\ell_{2p} - \ell_p}{3} .

        Example
        -------
        >>> ReceiverVertexConfig(angular_pairs=96).angular_rules()
        ((96, 1.0),)
        >>> rules = ReceiverVertexConfig(angular_pairs=96, angular_extrapolation=True).angular_rules()
        >>> [pairs for pairs, _ in rules], round(sum(weight for _, weight in rules), 12)
        ([96, 192], 1.0)
        """
        if not self.angular_extrapolation:
            return ((self.angular_pairs, 1.0),)
        return ((self.angular_pairs, -1.0 / 3.0), (2 * self.angular_pairs, 4.0 / 3.0))


class BoundaryVertex(NamedTuple):
    r"""A vertex in the frame of :math:`\hat k` (step 5).

    Attributes
    ----------
    table : CouplingTable
        Pairs :math:`(\lambda, m)` and triples of the velocity degree
        :math:`J_{max} + \lambda_{max}`.
    vertex : (K, j_max + 1, pairs, 3) complex array
        :math:`V_{j,(\lambda m),n}(k)`, orders :math:`n`: inward
        :math:`D`, outward :math:`B_1`, :math:`B_{\ge2}`.
    """
    table: CouplingTable
    vertex: np.ndarray


class ExteriorReturn(NamedTuple):
    r"""Outward vertex of order :math:`\ge 2` of the exterior solves (step 3).

    Attributes
    ----------
    local : (j_max + 1, pairs) complex array
        :math:`\ell_{j,(\lambda m),\ge2}` in the frame of the glass normal.
    reports : list of dict
        ``ExteriorSolution.report`` of the solve of each :math:`\lambda`.
    """
    local: np.ndarray
    reports: list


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


class FitDirections(NamedTuple):
    r"""Directions of the harmonic fit and the moments on them (step 4).

    Attributes
    ----------
    directions : (F, 3) array
        Unit vectors :math:`(x, y, z)` of the pencil frame, symmetric in
        :math:`y \to -y`.
    design : (F, 10) array
        :math:`x^i z^j` for the ten ``MOMENT_POWERS`` :math:`(i, j)`.
    """
    directions: np.ndarray
    design: np.ndarray


def harmonic_norm(m: int) -> float:
    r"""Norm :math:`N_m` of the azimuthal factor of the real harmonic of order :math:`m`.

    :math:`N_0 = \sqrt{2\pi}`, :math:`N_m = \sqrt\pi` for :math:`m \ne 0`:
    the integral of :math:`1`, or of :math:`\cos^2 m\varphi`, over
    :math:`[0, 2\pi]` is :math:`2\pi` or :math:`\pi`.

    Parameters
    ----------
    m : int
        Order of the harmonic.

    Returns
    -------
    float

    Example
    -------
    >>> round(float(harmonic_norm(0) ** 2 / np.pi), 12), round(float(harmonic_norm(3) ** 2 / np.pi), 12)
    (2.0, 1.0)
    """
    return np.sqrt(2 * np.pi if m == 0 else np.pi)


def complex_extinction_per_m(medium: Medium, omega_per_ns: float) -> complex:
    r"""Extinction of a wave of frequency :math:`\omega`: :math:`\sigma_t = \mu_t - i\omega/v`.

    Parameters
    ----------
    medium : Medium
        The water at one wavelength: :math:`\mu_t` and the group speed :math:`v`.
    omega_per_ns : float
        :math:`\omega`, rad/ns.

    Returns
    -------
    complex
        :math:`\sigma_t`, 1/m.

    Example
    -------
    At :math:`\omega = v` (rad/ns, numerically) the imaginary part is :math:`-1`:

    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> sigma_t = complex_extinction_per_m(medium, medium.speed_m_per_ns)
    >>> sigma_t.real == medium.extinction_per_m, sigma_t.imag
    (True, -1.0)
    """
    return medium.extinction_per_m - 1j * omega_per_ns / medium.speed_m_per_ns


def checked_wave_numbers(k: np.ndarray) -> np.ndarray:
    r"""Wave numbers as a float array, after the checks of the vertex.

    Parameters
    ----------
    k : array_like
        Wave numbers, 1/m.

    Returns
    -------
    (K,) array

    Raises
    ------
    ValueError
        If ``k`` is not a non-empty 1-d array of finite numbers :math:`\ge 0`.

    Example
    -------
    >>> checked_wave_numbers([0, 0.5]).tolist()
    [0.0, 0.5]
    >>> checked_wave_numbers([-1.0])
    Traceback (most recent call last):
        ...
    ValueError: finite nonnegative wave numbers required
    """
    k = np.asarray(k, float)
    if k.ndim != 1 or not len(k) or not np.isfinite(k).all() or np.any(k < 0):
        raise ValueError('finite nonnegative wave numbers required')
    return k


def sphere_radius_m(surface: SphereSurface) -> float:
    r"""Radius :math:`R` of a surface of one explicit sphere, m.

    Parameters
    ----------
    surface : SphereSurface
        A surface with one radius.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``surface`` is not a :class:`SphereSurface` or has one radius per OM.

    Example
    -------
    >>> sphere_radius_m(SphereSurface(0.216))
    0.216
    """
    if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
        raise ValueError('one explicit spherical receiver radius required')
    return float(surface.radius_m)


def plane_wave_degree(kr: float, tolerance: float) -> int:
    r"""Step 1: the smallest :math:`J` with :math:`\sum_{l > J} (2l+1)\,|j_l(kR)| \le` ``tolerance``.

    With :math:`|j_l(z)| \le z^l/(2l+1)!!` the terms are bounded by
    :math:`b_l = (2l+1)z^l/(2l+1)!! = z^l/(2l-1)!!`; their ratio
    :math:`b_{l+1}/b_l = z/(2l+1)` falls with :math:`l`, so once it is below
    1 the tail is at most :math:`b_{J+1}/(1 - z/(2J+3))`. The loop runs
    :math:`J = 0, 1, \dots` with :math:`b_{J+1} = b_J\,z/(2J+1)` (``b_next``)
    and the ratio :math:`b_{J+2}/b_{J+1} = z/(2J+3)` (``ratio``).

    For :math:`z = 0` all terms vanish and :math:`J = 0`.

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
    z = kr
    degree = 0
    b = 1.
    while True:
        b_next = b * z / (2 * degree + 1)
        ratio = z / (2 * degree + 3)
        if ratio < 1 and b_next / (1 - ratio) <= tolerance:
            return degree
        degree += 1
        b = b_next


def wave_frame_vertex(k: np.ndarray, glass_radius_m: float, *, acceptance_degree: int,
                      vertex_degree: int, local: np.ndarray) -> BoundaryVertex:
    r"""Step 5: the vertex on the glass, given in the frame of the glass normal, in the frame of :math:`\hat k`.

    For every triple :math:`t = (\lambda, j, J)` of
    :class:`lighthit.directional.CouplingTable` with :math:`J \le J_{max}`:

    .. math::
        V_{j,(\lambda m)}(k) \mathrel{+}= 4\pi R^2\, j_J(kR)\, \mathrm{pair}_{t,(\lambda m)}
        \sum_\nu \mathrm{nu}_{t,\nu}\,\ell_{j,(\lambda\nu)} ,

    with ``pair_weight`` :math:`= i^J c(\lambda, j, J, m)` and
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

    >>> local = np.zeros((1, 1, 1), complex)
    >>> local[0, 0, 0] = 1.0
    >>> vertex = wave_frame_vertex(np.array([0.0]), 1.0, acceptance_degree=0, vertex_degree=0,
    ...                            local=local)
    >>> round(float(vertex.vertex[0, 0, 0, 0].real / (4 * np.pi)), 12)
    1.0
    """
    R = glass_radius_m
    velocity_degree = vertex_degree + acceptance_degree
    # 1. couplings of the triples (lambda, j, J) and the Bessel functions j_J(kR)
    coupling = CouplingTable.build(velocity_degree, acceptance_degree)
    bessel = spherical_jn(np.arange(vertex_degree + 1)[None, :], np.asarray(k)[:, None] * R)
    orders = local.shape[-1]
    output = np.zeros((len(k), velocity_degree + 1, coupling.pairs, orders), complex)
    for triple, (lam, j, J) in enumerate(zip(coupling.triple_lambda, coupling.triple_l, coupling.triple_J)):
        if J > vertex_degree:
            continue
        pairs = np.flatnonzero(coupling.pair_lambda == lam)
        # 2. sum over nu of w_nu c(lambda, j, J, nu) l_{j,(lambda nu)}
        coefficient = np.zeros(orders, complex)
        for pair in pairs:
            nu = coupling.pair_mu[pair]
            coefficient += coupling.nu_weight[triple, nu] * local[j, pair]
        # 3. times 4 pi R^2 j_J(kR) i^J c(lambda, j, J, m) for every m
        for pair in pairs:
            output[:, j, pair] += (4 * np.pi * R * R * bessel[:, J, None] * coupling.pair_weight[triple, pair]
                                   * coefficient[None, :])
    return BoundaryVertex(table=coupling, vertex=output)


def inward_moments(table: CouplingTable, glass_radius_m: float, *, velocity_degree: int,
                   acceptance_degree: int) -> np.ndarray:
    r"""Step 2: :math:`\ell_{j,(\lambda m),0} = \frac{1}{\pi R^2}\int_{-1}^{0}|\mu|\,\bar P_j^m(\mu)\,\bar P_\lambda^m(\mu)\,d\mu`.

    The inward flux through the glass per unit cross-section, with the
    acceptance :math:`\bar P_\lambda^m`. Gauss-Legendre with
    :math:`\lceil(j_{max} + \lambda_{max} + 2)/2\rceil` nodes on
    :math:`(-1, 0)` is exact for these polynomials (the integrand has degree
    :math:`j_{max} + \lambda_{max} + 1`; :math:`n` nodes integrate degree
    :math:`2n - 1`).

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
    R = glass_radius_m
    n_nodes = (velocity_degree + acceptance_degree + 3) // 2
    x, w = np.polynomial.legendre.leggauss(max(2, n_nodes))
    mu = (x - 1) / 2
    w = w / 2
    local = np.zeros((velocity_degree + 1, table.pairs, 3), complex)
    for pair, (lam, m) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        degrees = np.arange(m, velocity_degree + 1)
        p_j = normalized_legendre(mu, m, degrees)
        p_lambda = normalized_legendre(mu, m, np.array([lam]))[:, 0]
        local[degrees, pair, 0] = p_j.T @ (w * (-mu) * p_lambda) / (np.pi * R * R)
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
        :math:`J_{max}` (``vertex_degree`` of :func:`wave_frame_vertex`).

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
    velocity_degree = spatial_degree + acceptance_degree
    table = CouplingTable.build(velocity_degree, acceptance_degree)
    local = inward_moments(table, glass_radius_m, velocity_degree=velocity_degree,
                           acceptance_degree=acceptance_degree)
    return wave_frame_vertex(k, glass_radius_m, acceptance_degree=acceptance_degree,
                             vertex_degree=spatial_degree, local=local)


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

    Raises
    ------
    ValueError
        If ``returning`` has no degree above ``degree`` (the recurrence reads :math:`h_{j+1}`).

    Example
    -------
    :math:`\bar P_0^0` alone has the flux :math:`a_1 = 1/\sqrt3` in degree 1:

    >>> np.round(outgoing_flux(np.array([[1.0], [0.0], [0.0]], complex), 0, 1).real, 6).ravel().tolist()
    [0.0, 0.57735]
    """
    if returning.shape[0] <= degree + 1 - m:
        raise ValueError('boundary angular grid must cover vertex streaming moments')
    result = np.empty((degree + 1 - m, returning.shape[1]), complex)
    for j in range(m, degree + 1):
        flux = np.sqrt(((j + 1) ** 2 - m * m) / ((2 * j + 1) * (2 * j + 3))) * returning[j + 1 - m]
        if j > m:
            flux += np.sqrt((j * j - m * m) / ((2 * j - 1) * (2 * j + 1))) * returning[j - 1 - m]
        result[j - m] = flux
    return result


def exterior_return(medium: Medium, *, glass_radius_m: float, table: CouplingTable, velocity_degree: int,
                    omega_per_ns: float, scattering_degree: int, config: ReceiverVertexConfig,
                    minimum_degree: int = 0) -> ExteriorReturn:
    r"""Step 3: outward vertex of order :math:`\ge 2` from the exterior solve on the glass.

    For every acceptance degree :math:`\lambda \ge` ``minimum_degree`` the
    importance outside the glass is solved
    (:func:`lighthit.receiver_adjoint.solve_exterior`, :math:`r_{hi} = R`,
    ``factored``): :math:`h_{mj}` is the response to :math:`\alpha_\lambda Y_\lambda^m`. For
    every pair :math:`(\lambda, m)` the outward flux of its order :math:`\ge 2`
    (:func:`outgoing_flux`) is rescaled to a unit :math:`Y_\lambda^m`:

    .. math::
        \ell_{j,(\lambda m),\ge2} = \frac{N_m}{\alpha_\lambda}\,(M h)_j,
        \qquad \alpha_\lambda = \frac{4\pi}{2\lambda+1}.

    With ``config.angular_extrapolation`` it is the weighted sum of the
    vertices of two solves (:meth:`ReceiverVertexConfig.angular_rules`).
    Only the order :math:`\ge 2` of the solve is used; the order 1 of the
    vertex is the geometric return of step 4 (:func:`first_return`).

    Parameters
    ----------
    medium : Medium
        The water at one wavelength, with scattering.
    glass_radius_m : float
        :math:`R`, m.
    table : CouplingTable
        Pairs :math:`(\lambda, m)`.
    velocity_degree : int
        :math:`j_{max}`.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    scattering_degree : int
        :math:`L` of the HG scattering.
    config : ReceiverVertexConfig
    minimum_degree : int
        Skip the solves of :math:`\lambda` below it; their rows stay zero.

    Returns
    -------
    ExteriorReturn

    Example
    -------
    A coarse solve; the rows of :math:`\lambda = 0` below ``minimum_degree = 1``
    stay zero:

    >>> from lighthit.medium import synthetic_medium
    >>> result = exterior_return(synthetic_medium(), glass_radius_m=0.2, table=CouplingTable.build(2, 1),
    ...                          velocity_degree=2, omega_per_ns=0.0, scattering_degree=4,
    ...                          config=ReceiverVertexConfig(angular_pairs=4, radial_nodes=32),
    ...                          minimum_degree=1)
    >>> result.local.shape, len(result.reports), bool(np.all(result.local[:, 0] == 0))
    ((3, 3), 1, True)
    """
    R = glass_radius_m
    local = np.zeros((velocity_degree + 1, table.pairs), complex)
    reports = []
    degrees = range(minimum_degree, table.acceptance_degree + 1)
    for lam, (angular_pairs, weight) in product(degrees, config.angular_rules()):
        solution = solve_exterior(medium, R, lam, angular_pairs=angular_pairs,
                                  radial_nodes=config.radial_nodes, farthest_m=R, omega_per_ns=omega_per_ns,
                                  exterior_relative_bound=config.exterior_relative_bound, factored=True,
                                  collision_relative_bound=config.collision_relative_bound,
                                  scattering_degree=scattering_degree, radial_grading=config.radial_grading)
        reports.append(solution.report)
        alpha_lambda = 4 * np.pi / (2 * lam + 1)
        for pair in np.flatnonzero(table.pair_lambda == lam):
            m = int(table.pair_mu[pair])
            modes = np.flatnonzero(solution.modes[:, 0] == m)
            response_scale = alpha_lambda / harmonic_norm(m)
            flux = outgoing_flux(solution.components[0, modes, 2:], m, velocity_degree)
            local[m:, pair] += weight * (flux[:, 0] / response_scale)
    return ExteriorReturn(local=local, reports=reports)


def fit_directions() -> FitDirections:
    r"""Directions of the least-squares fit of the harmonics in the ten moments (step 4).

    ``FIT_LATITUDES`` Gauss-Legendre values of :math:`z = \cos\vartheta` times
    ``FIT_AZIMUTHS`` equally spaced azimuths :math:`\varphi`:
    :math:`(x, y, z) = (\sin\vartheta\cos\varphi, \sin\vartheta\sin\varphi, z)`.
    The moments are :math:`x^i z^j` for the powers of ``MOMENT_POWERS``
    (:math:`y^2 = 1 - x^2 - z^2` is not a separate column).

    Returns
    -------
    FitDirections

    Example
    -------
    >>> fit = fit_directions()
    >>> fit.directions.shape, fit.design.shape, bool(np.allclose(np.linalg.norm(fit.directions, axis=1), 1))
    ((48, 3), (48, 10), True)
    """
    latitude_cosines, _ = np.polynomial.legendre.leggauss(FIT_LATITUDES)
    azimuths = np.arange(FIT_AZIMUTHS) * 2 * np.pi / FIT_AZIMUTHS
    z = np.repeat(latitude_cosines, FIT_AZIMUTHS)
    azimuth = np.tile(azimuths, FIT_LATITUDES)
    sine = np.sqrt(1 - z * z)
    directions = np.stack((sine * np.cos(azimuth), sine * np.sin(azimuth), z), axis=-1)
    design = np.stack([directions[:, 0] ** i * directions[:, 2] ** j for i, j in MOMENT_POWERS], axis=-1)
    return FitDirections(directions=directions, design=design)


def harmonic_fit(outward_cosine: float, fit: FitDirections) -> np.ndarray:
    r"""Coefficients of the real harmonics :math:`Y_\lambda^m`, :math:`\lambda \le 3`, of the arrival direction in the ten moments (step 4).

    A pencil leaves the glass at the outward cosine :math:`\mu_u` and flies
    along the local :math:`z` axis; the centre is seen at
    :math:`\cos\theta = -\mu_u`, on the side of :math:`x` (the pencil frame of
    :class:`lighthit.receiver_first.FirstEntryProfile`). The outward glass
    normal :math:`\hat n` is opposite to the direction to the centre. With
    :math:`s = \sqrt{1 - \mu_u^2}` the direction to the centre is
    :math:`-\mu_u\hat z + s\hat x`, so
    :math:`\hat n = \mu_u\hat z - s\hat x`. The frame of the glass normal has
    :math:`\hat z' = \hat n`, :math:`\hat y' = \hat y` and
    :math:`\hat x' = \hat y'\times\hat z'`, and a direction :math:`(x, y, z)`
    of the pencil frame has the components

    .. math::
        x' = \mu_u x + s z, \qquad y' = y, \qquad z' = -s x + \mu_u z .

    The harmonics :math:`Y_\lambda^m(x', y', z')` of the fit directions,
    :math:`\lambda \le` ``FIRST_RETURN_DEGREE``, are fitted by least squares in
    the moments :math:`x^i z^j`. The harmonics even in :math:`y` are cubic polynomials
    of :math:`(x, z)` and are reproduced to round-off; the odd ones have zero
    moments (:math:`y \to -y` symmetry of the pencil), and the fit gives them
    zero.

    Parameters
    ----------
    outward_cosine : float
        :math:`\mu_u \in (0, 1)`.
    fit : FitDirections

    Returns
    -------
    (10, 16) array
        Column :math:`\lambda^2 + \lambda + m` holds the coefficients of
        :math:`Y_\lambda^m`.

    Example
    -------
    At :math:`\mu_u = 1` the frames coincide: :math:`Y_0^0 = 1/(2\sqrt\pi)`
    is the constant moment and :math:`Y_1^0 = \sqrt{3/(4\pi)}\,z'` is the
    :math:`z` moment:

    >>> coefficients = harmonic_fit(1.0, fit_directions())
    >>> round(float(coefficients[0, 0]), 6), round(float(coefficients[2, 2]), 6)
    (0.282095, 0.488603)
    """
    mu = outward_cosine
    sine = np.sqrt((1 - mu) * (1 + mu))
    d = fit.directions
    rotated = np.stack((mu * d[:, 0] + sine * d[:, 2], d[:, 1], -sine * d[:, 0] + mu * d[:, 2]), axis=-1)
    harmonics = real_spherical_harmonics(FIRST_RETURN_DEGREE, rotated)
    return np.linalg.lstsq(fit.design, harmonics, rcond=None)[0]


def path_density(outward_cosine: float, phase: PhaseFunction, extent: float, path_nodes: int,
                 gauss_nodes: np.ndarray, gauss_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Path nodes :math:`s` and the weighted density :math:`w\,dF_1/ds` of the first return of one pencil (step 4).

    The pencil starts on the unit sphere with :math:`\cos\theta = -\mu_u` to
    the centre (``outgoing_boundary``). Its cumulative profile :math:`F_1(s)`
    up to ``extent`` is differentiated (PCHIP); every path interval
    :math:`[s_a, s_b]` gets the Gauss nodes, with the weights
    :math:`w = \tfrac12(s_b - s_a)\,w_i` (:math:`w_i` the weights on
    :math:`[-1, 1]`).

    Parameters
    ----------
    outward_cosine : float
        :math:`\mu_u`.
    phase : lighthit.phase_functions.PhaseFunction
    extent : float
        Largest path, glass radii.
    path_nodes : int
        ``path_nodes`` of the profile.
    gauss_nodes, gauss_weights : arrays
        Gauss-Legendre nodes and weights on :math:`[-1, 1]` in every interval.

    Returns
    -------
    nodes : (S,) array
        Path nodes, glass radii.
    density : (S, 10) array
        Weight times :math:`dF_1/ds` in the order of ``MOMENT_POWERS``.

    Example
    -------
    The nodes lie between the start and the extent, and carry 10 moments:

    >>> nodes, density = path_density(0.5, HenyeyGreenstein(0.9), 20.0, 16, *np.polynomial.legendre.leggauss(8))
    >>> density.shape[1], bool(0 < nodes.min() and nodes.max() <= 20.0)
    (10, True)
    """
    profile = first_entry_profile(SphereSurface(1.), distance_m=1., direction_cosine=-outward_cosine,
                                  phase_function=phase,
                                  max_path_m=extent, path_nodes=path_nodes, outgoing_boundary=True)
    half_width = np.diff(profile.path_m) / 2
    nodes = (profile.path_m[1:] + profile.path_m[:-1])[:, None] / 2 + half_width[:, None] * gauss_nodes
    derivative = PchipInterpolator(profile.path_m, profile.cumulative_m_inv, axis=0).derivative()
    weight = half_width[:, None, None] * gauss_weights[None, :, None]
    density = (weight * derivative(nodes)).reshape(-1, len(MOMENT_POWERS))
    return nodes.ravel(), density


def build_return_geometry(phase: PhaseFunction, extent: float, angle_nodes: int, path_nodes: int) -> ReturnGeometry:
    r"""Step 4, geometry: first-entry profiles of pencils that leave the unit sphere, and the harmonic fit.

    A photon leaves the glass at the outward cosine :math:`\mu_u`, the nodes
    of a Gauss-Legendre rule on :math:`(0, 1)`. For each node
    :func:`path_density` gives the first-return density of the pencil at
    :data:`RETURN_PATH_ORDER` Gauss nodes per path interval, and
    :func:`harmonic_fit` the coefficients of the real harmonics
    :math:`Y_\lambda^m`, :math:`\lambda \le 3`, of the arrival direction in the
    frame of the normal, in the ten moments :math:`x^i z^j` of the pencil
    frame (with :math:`y^2 = 1 - x^2 - z^2`), fitted on :func:`fit_directions`.

    Parameters
    ----------
    phase : lighthit.phase_functions.PhaseFunction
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
    >>> geometry = build_return_geometry(HenyeyGreenstein(0.9), 20.0, angle_nodes=4, path_nodes=16)
    >>> geometry.paths.shape[0], geometry.density.shape[-1], geometry.polynomials.shape
    (4, 10, (4, 10, 16))
    """
    # 1. Gauss rules in the outward cosine and in every path interval
    x, w = np.polynomial.legendre.leggauss(angle_nodes)
    mu = (x + 1) / 2
    weights = w / 2
    gauss_nodes, gauss_weights = np.polynomial.legendre.leggauss(RETURN_PATH_ORDER)
    # 2. directions of the fit
    fit = fit_directions()
    paths = []
    density = []
    polynomials = []
    for cosine in mu:
        # 3. profile of the pencil that leaves the unit sphere, weighted density at the Gauss nodes
        nodes, weighted = path_density(cosine, phase, extent, path_nodes, gauss_nodes, gauss_weights)
        paths.append(nodes)
        density.append(weighted)
        # 4. harmonics in the frame of the glass normal, fitted in the moments
        polynomials.append(harmonic_fit(cosine, fit))
    return ReturnGeometry(outward_cosine=mu, weights=weights, paths=np.asarray(paths),
                          density=np.asarray(density), polynomials=np.asarray(polynomials))


@lru_cache(maxsize=RETURN_GEOMETRY_CACHE)
def return_geometry(phase: PhaseFunction, extent: float, angle_nodes: int, path_nodes: int) -> ReturnGeometry:
    r"""Step 4, geometry, cached: :func:`build_return_geometry` for repeated frequencies of one medium.

    The geometry depends on the medium only through the phase function and ``extent``, so
    all frequencies of one wavelength share it.

    Parameters
    ----------
    phase : lighthit.phase_functions.PhaseFunction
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
    The second call returns the stored object:

    >>> first = return_geometry(HenyeyGreenstein(0.9), 20.0, angle_nodes=4, path_nodes=16)
    >>> first is return_geometry(HenyeyGreenstein(0.9), 20.0, angle_nodes=4, path_nodes=16)
    True
    """
    return build_return_geometry(phase, extent, angle_nodes, path_nodes)


def first_return(omega_per_ns: float, medium: Medium, *, glass_radius_m: float,
                 table: CouplingTable, velocity_degree: int,
                 config: ReceiverVertexConfig) -> np.ndarray:
    r"""Step 4: outward vertex of order 1, :math:`\mu\,\psi_1^\dagger(R^+)`, with the full phase function.

    For the outward cosine :math:`\mu_u` the returning light with the
    acceptance :math:`Y_\lambda^m` is

    .. math::
        \psi_u = \frac{\mu_s}{R}\sum_n e^{-\sigma_t R s_n}\,
        \Delta F_1(s_n)\cdot c_{\lambda m}(\mu_u)\; N_m,

    (:class:`ReturnGeometry`: :math:`\Delta F_1` the weighted density,
    :math:`c` the harmonic fit; :math:`F = F_1/R` on a sphere of radius
    :math:`R`; :math:`N_m` as in :func:`harmonic_norm`),
    projected with the outward flux weight:

    .. math::
        \ell_{j,(\lambda m),1} = \sum_u w_u\,\mu_u\,\bar P_j^m(\mu_u)\,\psi_u .

    The code divides by :math:`N_m^{-1}` instead of multiplying by :math:`N_m`.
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

    Raises
    ------
    ValueError
        If the acceptance degree of ``table`` exceeds :data:`FIRST_RETURN_DEGREE`.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> local = first_return(0.0, synthetic_medium(), glass_radius_m=0.2,
    ...                      table=CouplingTable.build(2, 0), velocity_degree=2,
    ...                      config=ReceiverVertexConfig(return_angle_nodes=4, return_path_nodes=16))
    >>> local.shape, bool(local[0, 0].real > 0)
    ((3, 1), True)
    """
    if table.acceptance_degree > FIRST_RETURN_DEGREE:
        raise ValueError('geometric return requires acceptance degree <=3')
    R = glass_radius_m
    extent = -np.log(config.exterior_relative_bound) / (medium.extinction_per_m * R)
    geometry = return_geometry(medium.phase_function, extent, angle_nodes=config.return_angle_nodes,
                               path_nodes=config.return_path_nodes)
    sigma_t = complex_extinction_per_m(medium, omega_per_ns)
    attenuation = np.exp(-sigma_t * R * geometry.paths)
    folded = medium.scattering_per_m / R * np.einsum('un,unm->um', attenuation, geometry.density)
    mu = geometry.outward_cosine
    result = np.zeros((velocity_degree + 1, table.pairs), complex)
    for pair, (lam, m) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        n_m_inverse = 1 / harmonic_norm(m)
        response = np.sum(folded * geometry.polynomials[:, :, lam * lam + lam + m], axis=1) / n_m_inverse
        p_j = normalized_legendre(mu, m, np.arange(m, velocity_degree + 1))
        result[m:, pair] = p_j.T @ (geometry.weights * mu * response)
    return result


def receiver_contract(radius_m: float, config: ReceiverVertexConfig, scattering_degree: int) -> dict:
    r"""Contract of the glass boundary that a first-entry table records.

    The schema, the radius, the solver, the numerics of the vertex and
    :math:`L` (:func:`lighthit.directional.first_entry_contract`), with
    ``convergence_verified`` false: a vertex is computed at fixed
    resolutions (:class:`ReceiverVertexConfig`), not iterated to a tolerance.

    Parameters
    ----------
    radius_m : float
        :math:`R`, m.
    config : ReceiverVertexConfig
    scattering_degree : int
        :math:`L`.

    Returns
    -------
    dict

    Example
    -------
    >>> contract = receiver_contract(0.2, ReceiverVertexConfig(), 96)
    >>> contract['radius_m'], contract['scattering_degree'], contract['convergence_verified']
    (0.2, 96, False)
    """
    contract = first_entry_contract(radius_m=radius_m, config=config, scattering_degree=int(scattering_degree))
    return dict(contract, convergence_verified=False)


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
        contract (:func:`receiver_contract`).
    _minimum_return_degree : int
        Skip the exterior solves of :math:`\lambda` below it (their outward
        order :math:`\ge 2` stays zero): the rows of a table built at a lower
        acceptance degree are reused (``DirectionalCache.build``).

    Returns
    -------
    BoundaryVertex

    Raises
    ------
    ValueError
        If ``surface`` is not one sphere, ``k`` is not finite and nonnegative,
        or the angular grid does not cover ``scattering_degree``
        (:math:`2p - 1 < L`).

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
    config = config or ReceiverVertexConfig()
    R = sphere_radius_m(surface)
    k = checked_wave_numbers(k)
    if 2 * config.angular_pairs - 1 < scattering_degree:
        raise ValueError('boundary angular grid must cover scattering degree')
    # 1. position degree of the plane wave on the glass
    vertex_degree = plane_wave_degree(float(np.max(k) * R), config.plane_wave_tolerance)
    velocity_degree = vertex_degree + acceptance_degree
    table = CouplingTable.build(velocity_degree, acceptance_degree)
    # 2. inward vertex
    local = inward_moments(table, R, velocity_degree=velocity_degree, acceptance_degree=acceptance_degree)
    solver_reports = []
    if medium.scattering_per_m:
        # 3. outward vertex of order >= 2, zero unless the exterior solve is asked for
        if config.later_return:
            exterior = exterior_return(medium, glass_radius_m=R, table=table, velocity_degree=velocity_degree,
                                       omega_per_ns=omega_per_ns, scattering_degree=scattering_degree,
                                       config=config, minimum_degree=_minimum_return_degree)
            local[:, :, 2] = exterior.local
            solver_reports = exterior.reports
        # 4. outward vertex of order 1, geometric
        local[:, :, 1] = first_return(omega_per_ns, medium, glass_radius_m=R, table=table,
                                      velocity_degree=velocity_degree, config=config)
    # 5. into the frame of k
    vertex = wave_frame_vertex(k, R, acceptance_degree=acceptance_degree, vertex_degree=vertex_degree,
                               local=local)
    if report is not None:
        report.update(receiver_vertex_degree=vertex_degree, receiver_velocity_degree=velocity_degree,
                      boundary_solvers=solver_reports,
                      receiver_contract=receiver_contract(R, config, scattering_degree))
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
    :math:`G(\Gamma\psi_1 - B_{\ge2})`. Here :math:`\gamma_\ell = \mu_s g^\ell`
    for :math:`\ell \le L` and 0 above, the HG series truncated at :math:`L` as
    in the point resolvent. Degrees above :math:`N` follow from the free
    ratios, :math:`h_{\ell+1} = \rho_\ell h_\ell`. A unit vertex gives the
    rows of the point detector (:func:`lighthit.angular.resolvent_rows`).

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
    >>> unit = np.zeros((1, 3, 1, 3), complex)
    >>> unit[:, 0, 0, 0] = 1.0
    >>> rows = receiver_rows(np.array([0.1]), 0.0, synthetic_medium(), scattering_degree=4,
    ...                      source_degree=4, acceptance_degree=0, vertex=unit, table=table)
    >>> sorted(rows.first), rows.first[(0, 0)].shape
    ([(0, 0)], (1, 5))
    """
    L = int(scattering_degree)
    top_source = int(source_degree)
    top_acceptance = int(acceptance_degree)
    # 1. block size N above which the free tail closes the system
    N = max(L, vertex.shape[1] - 1)
    output_degree = max(N, top_source)
    sigma_t = complex_extinction_per_m(medium, omega_per_ns)
    ratios = free_tail_ratios_m(k_per_m=k, d0_per_m=sigma_t, degree=output_degree, max_m=top_acceptance,
                                backend=backend)
    gamma = medium.scattering_per_m * medium.phase_function.legendre_coefficients(N)
    gamma[L + 1:] = 0.
    first = {}
    multiple = {}
    for pair, (lam, m) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        m = int(m)
        lam = int(lam)
        size = N + 1 - m
        # 2. the vertex of the pair as the right-hand sides D, B_1, B_>=2
        rhs = np.zeros((len(k), size, 3), complex)
        upper = min(vertex.shape[1], N + 1)
        rhs[:, :upper - m] = vertex[:, m:upper, pair]
        tail = ratios[:, m, N]
        gamma_m = gamma[m:]
        # 3. x = G0 D, then h1 = G0 (Gamma x - B1), then h_multiple = G (Gamma h1 - B>=2)
        x = solve_tail_system_m(k_per_m=k, d0_per_m=sigma_t, tail=tail, gamma=np.zeros(size),
                                rhs=rhs[:, :, 0], m=m)
        h_first = solve_tail_system_m(k_per_m=k, d0_per_m=sigma_t, tail=tail, gamma=np.zeros(size),
                                      rhs=x * gamma_m - rhs[:, :, 1], m=m)
        h_multiple = solve_tail_system_m(k_per_m=k, d0_per_m=sigma_t, tail=tail, gamma=gamma_m,
                                         rhs=h_first * gamma_m - rhs[:, :, 2], m=m)
        # 4. degrees above N from the free ratios
        for target, low in ((first, h_first), (multiple, h_multiple)):
            full = np.zeros((len(k), output_degree + 1), complex)
            full[:, m:N + 1] = low
            if output_degree > N:
                full[:, N + 1:] = low[:, -1:] * np.cumprod(ratios[:, m, N:output_degree], axis=1)
            target[(m, lam)] = full
    return ResolventRows(first=first, multiple=multiple)
