r"""Fluence of a point source averaged over probe cells, from the transport equation.

Why
---
The Monte Carlo of :mod:`lighthit.validation.beam_mc` gives the fluence of a
beam (or of an isotropic flash) averaged over finite cells
(:class:`lighthit.validation.cells.AxisymmetricCell`). To compare, the
solution of the radiative transfer equation (RTE) is averaged here over the
same cells, separately for the light that was not scattered (order 0),
scattered once (order 1) and scattered twice or more (order :math:`\ge 2`),
as spectra in the frequency :math:`\omega` of the time transform.

Notation
--------
The source is at the origin; a beam points along :math:`\hat z`.

===========================  ================================  =====================================
symbol                       code                              meaning
===========================  ================================  =====================================
:math:`\omega`               ``omega_per_ns``                  frequency of :math:`\int dt\,e^{i\omega t}`, rad/ns
:math:`\mu_t, \mu_s, \mu_a`  ``medium.extinction_per_m``,      extinction, scattering, absorption, 1/m
                             ``scattering_per_m``,
                             ``absorption_per_m``
:math:`v`                    ``medium.speed_m_per_ns``         group speed, m/ns
:math:`d`                    ``d``                             :math:`\mu_t - i\omega/v`, 1/m
:math:`a`                    ``a``                             :math:`\mu_a - i\omega/v = d - \mu_s`, 1/m
:math:`r, \mu`               cell bounds                       distance (m) and cosine to the axis
:math:`V`                    ``cell.volume_m3``                volume of a cell, m^3
:math:`\bar\Phi_n`           ``components[..., n]``            cell average of the fluence of order
                                                               :math:`n = 0, 1, \ge 2`, 1/m^2 per photon
:math:`k, w_k`               ``k``, ``k_weights``              wave numbers and weights of the inverse
                                                               spatial transform, 1/m
:math:`h_\ell(k)`            ``multiple``                      Legendre coefficients of order
                                                               :math:`\ge 2` in :math:`\mathbf k`, m
:math:`J`                    ``degree``                        highest :math:`\ell` of the spatial expansion
===========================  ================================  =====================================

Method
------
1. **Order 0** (:func:`ballistic_cells`), exact. A photon of a beam stays on
   the axis; its path inside a cell that contains the axis
   (:math:`\mu_{max} = 1`) is the interval :math:`[r_{min}, r_{max}]`, and
   the fluence is the attenuated path length over the volume:

   .. math::
       \bar\Phi_0 = \frac fV \int_{r_{min}}^{r_{max}} e^{-d r}\,dr
       = f\,\frac{e^{-d\,r_{min}}\big(1 - e^{-d (r_{max} - r_{min})}\big)}{d\,V},

   with :math:`f = 1` for a beam and a cell on the axis, :math:`f = 0` for a
   beam and any other cell, and :math:`f = (\mu_{max} - \mu_{min})/2`, the
   fraction of the directions, for an isotropic source.

2. **Order 1** (:func:`first_order_cells`), exact in the scattering: the
   single-scattering spectrum :math:`\Phi_1(r, \mu, \omega)` with the full
   Henyey-Greenstein phase function
   (:func:`lighthit.single.single_spectrum`) is averaged by Gauss-Legendre
   quadrature,

   .. math::
       \bar\Phi_1 = \frac 1V \int 2\pi\,r^2\,dr\,d\mu\;\Phi_1(r, \mu, \omega),
       \qquad d\mu = \sin\theta\,d\theta .

3. **Order** :math:`\ge 2` (:func:`transform_weights`,
   :func:`multiple_order_cells`). The solution of the RTE in
   :math:`\mathbf k` is :math:`\sum_\ell h_\ell(k)\,p_\ell(\hat k\cdot\hat z)`
   with the normalised Legendre polynomials
   :math:`p_\ell = \sqrt{(2\ell + 1)/2}\,P_\ell`
   (:func:`lighthit.angular.angular_components`). Its inverse Fourier
   transform at a point is (:mod:`lighthit.green`, step 2)

   .. math::
       \Phi(\mathbf r) = \int\frac{d^3k}{(2\pi)^3}\,e^{i\mathbf k\cdot\mathbf r}
       \sum_\ell h_\ell\,p_\ell
       = \sum_{\ell\le J}\int\frac{k^2\,dk}{2\pi^2}\,
       \sqrt{\tfrac{2\ell + 1}{2}}\;i^\ell\,j_\ell(kr)\,P_\ell(\mu)\,h_\ell(k) ,

   because :math:`\int d\Omega_k\,e^{i\mathbf k\cdot\mathbf r}
   P_\ell(\hat k\cdot\hat z) = 4\pi\,i^\ell j_\ell(kr) P_\ell(\mu)` (plane-wave
   expansion and addition theorem) and :math:`4\pi/(2\pi)^3 = 1/(2\pi^2)`.
   The volume element :math:`r^2\,dr\,d\mu\,d\varphi` factorises, so the
   average over a cell replaces :math:`j_\ell(kr)` and :math:`P_\ell(\mu)`
   by their averages:

   .. math::
       \bar\Phi_{\ge2} = \sum_{\ell\le J}\sum_k
       \underbrace{\frac{w_k k^2}{2\pi^2}\,\sqrt{\tfrac{2\ell + 1}{2}}\;i^\ell\,
       \langle j_\ell(kr)\rangle_r\,\langle P_\ell\rangle_\mu}_{\text{weight of the cell}}
       \;h^{(\ge2)}_\ell(k),

   .. math::
       \langle j_\ell(kr)\rangle_r = \frac{3}{r_{max}^3 - r_{min}^3}
       \int_{r_{min}}^{r_{max}} r^2 j_\ell(kr)\,dr,
       \qquad
       \langle P_\ell\rangle_\mu = \frac{1}{\mu_{max} - \mu_{min}}
       \int_{\mu_{min}}^{\mu_{max}} P_\ell(\mu)\,d\mu .

   The average over :math:`\mu` is analytic (:func:`legendre_cell_average`);
   the one over :math:`r` uses Gauss-Legendre nodes. An isotropic source is
   the mean over the directions of the beam: only :math:`\ell = 0` remains.

The integral of each order over all space has a closed form
(:func:`global_spectra`), which checks the sum over a set of cells that
covers the space.

Approximations. Orders 0 and 1 are limited by the quadratures only
(``radial_order``, ``polar_order`` and the error reported by
``single_spectrum``). Order :math:`\ge 2` is limited by the truncation of the
scattering at ``settings.scattering_degree``, of the spatial expansion at
``settings.spatial_degree`` and by the grid in :math:`k`.

The experiment that uses this module: ``docs/pencil-validation.md``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, asdict
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre, roots_legendre, spherical_jn

from ..angular import angular_components
from ..green import SolverSettings
from ..single import single_spectrum
from .cells import AxisymmetricCell, cell_arrays

#: Number of components: orders 0, 1 and :math:`\ge 2`.
N_ORDERS = 3


@dataclass
class BeamRTEResult:
    r"""Cell averages of the fluence by order of scattering (:func:`cell_spectra`).

    Attributes
    ----------
    cells : tuple of AxisymmetricCell
        The cells.
    omega_per_ns : (W,) array
        Frequencies :math:`\omega`, rad/ns.
    components : (W, C, 3) complex array
        :math:`\bar\Phi_0`, :math:`\bar\Phi_1`, :math:`\bar\Phi_{\ge2}` of
        every cell, 1/m^2 per emitted photon.
    settings : SolverSettings
        Settings of the solver of order :math:`\ge 2`.
    diagnostics : dict
        ``seconds``, ``radial_order``, ``polar_order``, ``k_nodes``; with
        scattering also ``preparation_seconds`` (orders 0, 1 and the
        weights), ``exact_first_error`` (per cell: the quadrature error of
        order 1 reported by ``single_spectrum``, summed with the weights of
        the cell average), ``source``, ``settings`` and ``angular_backend``.
    """
    cells: tuple
    omega_per_ns: np.ndarray
    components: np.ndarray
    settings: SolverSettings
    diagnostics: dict


def complex_extinction_per_m(medium, omega_per_ns: ArrayLike) -> np.ndarray:
    r"""Extinction of the time transform, :math:`d = \mu_t - i\omega/v`.

    A path of length :math:`s` is attenuated by :math:`e^{-\mu_t s}` and
    takes the time :math:`s/v`, so the transform
    :math:`\int dt\,e^{i\omega t}` turns it into :math:`e^{-d s}`.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Read: ``extinction_per_m``, ``speed_m_per_ns``.
    omega_per_ns : array
        :math:`\omega`, rad/ns.

    Returns
    -------
    complex array
        1/m.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> bool(complex_extinction_per_m(medium, np.array([0.0]))[0] == medium.extinction_per_m)
    True
    """
    omega = np.asarray(omega_per_ns, float)
    return medium.extinction_per_m-1j*omega/medium.speed_m_per_ns


def global_spectra(medium, omega_per_ns: ArrayLike) -> np.ndarray:
    r"""Fluence of each order integrated over all space.

    The integral of the fluence over space is the total path length. A
    photon is on its path at the length :math:`s`, after exactly :math:`n`
    scatterings, with the probability
    :math:`(\mu_s s)^n e^{-\mu_t s}/n!`; with the time :math:`s/v`,

    .. math::
        Q_n = \int_0^\infty \frac{(\mu_s s)^n}{n!}\,e^{-d s}\,ds
            = \frac{\mu_s^n}{d^{\,n+1}},
        \qquad
        Q_0 = \frac 1d,\quad Q_1 = \frac{\mu_s}{d^2},\quad
        Q_{\ge2} = \sum_{n\ge2} Q_n = \frac{\mu_s^2}{d^2\,(d - \mu_s)}
                 = \frac{\mu_s^2}{a\,d^2},

    for any phase function.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.

    Returns
    -------
    (W, 3) complex array
        :math:`[Q_0, Q_1, Q_{\ge2}]`, m per emitted photon.

    Example
    -------
    At :math:`\omega = 0` the three sum to the mean path before absorption,
    :math:`1/\mu_a`: :math:`1/d + \mu_s/d^2 + \mu_s^2/(a d^2) = 1/a`.

    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> total = global_spectra(medium, np.array([0.0])).sum().real
    >>> round(float(total * medium.absorption_per_m), 12)
    1.0
    """
    omega = np.asarray(omega_per_ns, float)
    d = complex_extinction_per_m(medium, omega)
    a = medium.absorption_per_m-1j*omega/medium.speed_m_per_ns
    return np.stack((1/d, medium.scattering_per_m/d**2,
                     medium.scattering_per_m**2/(a*d**2)), axis=-1)


# ---------------------------------------------------------------------------
# Step 1: order 0
# ---------------------------------------------------------------------------

def ballistic_fraction(cell: AxisymmetricCell, source: str) -> float:
    r"""Fraction :math:`f` of the emitted photons whose straight ray crosses the cell (step 1).

    A beam along :math:`+\hat z` crosses the cells with
    :math:`\mu_{max} = 1` (:math:`f = 1`) and no other (:math:`f = 0`). Any
    other ``source`` is taken as isotropic: :math:`f = (\mu_{max} - \mu_{min})/2`.

    Example
    -------
    >>> cap = AxisymmetricCell(1.0, 2.0, 0.5, 1.0)
    >>> ballistic_fraction(cap, "beam"), ballistic_fraction(cap, "isotropic")
    (1.0, 0.25)
    """
    if source == "beam":
        return float(cell.mu_max == 1.)
    return (cell.mu_max-cell.mu_min)/2


def ballistic_cells(medium, cells: Iterable[AxisymmetricCell], omega_per_ns: ArrayLike = (0.,), *,
                    source: str = "beam", emission_time_ns: float = 0.) -> np.ndarray:
    r"""Cell average of the unscattered fluence, exact (step 1).

    .. math::
        \bar\Phi_0 = f\,\frac{e^{-d\,r_{min}}\big(1 - e^{-d (r_{max} - r_{min})}\big)}{d\,V}\;
        e^{i\omega t_e},

    with :math:`f` of :func:`ballistic_fraction`.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    cells : iterable of AxisymmetricCell
        The cells.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    source : {"beam", "isotropic"}
        A beam along :math:`+\hat z` or an isotropic flash.
    emission_time_ns : float
        Emission time :math:`t_e`, ns.

    Returns
    -------
    (W, C) complex array
        1/m^2 per emitted photon.

    Example
    -------
    The path of the beam in a cell from 1 m to 2 m, times the volume:
    :math:`\bar\Phi_0 V = (e^{-\mu_t} - e^{-2\mu_t})/\mu_t`.

    >>> from lighthit.medium import synthetic_medium
    >>> medium, cell = synthetic_medium(), AxisymmetricCell(1.0, 2.0, 0.5, 1.0)
    >>> mu_t = medium.extinction_per_m
    >>> path = ballistic_cells(medium, [cell])[0, 0].real * cell.volume_m3
    >>> round(float(path / ((np.exp(-mu_t) - np.exp(-2 * mu_t)) / mu_t)), 12)
    1.0
    >>> complex(ballistic_cells(medium, [AxisymmetricCell(1.0, 2.0, 0.0, 0.5)])[0, 0])
    0j
    """
    cells, _ = cell_arrays(cells)
    omega = np.asarray(omega_per_ns, float)
    d = complex_extinction_per_m(medium, omega)
    out = np.zeros((len(omega), len(cells)), complex)
    for i, c in enumerate(cells):
        fraction = ballistic_fraction(c, source)
        out[:, i] = (fraction*np.exp(-d*c.r_min_m)*(-np.expm1(-d*(c.r_max_m-c.r_min_m)))
                     /d/c.volume_m3*np.exp(1j*omega*emission_time_ns))
    return out


# ---------------------------------------------------------------------------
# Quadratures of a cell
# ---------------------------------------------------------------------------

def radial_quadrature(cell: AxisymmetricCell, nodes: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Gauss-Legendre nodes and weights on :math:`[r_{min}, r_{max}]` from those on :math:`[-1, 1]`.

    Returns
    -------
    radii, radial_weights : arrays
        m; the weights sum to :math:`r_{max} - r_{min}`.

    Example
    -------
    >>> x, w = roots_legendre(2)
    >>> radii, radial_weights = radial_quadrature(AxisymmetricCell(1.0, 3.0, 0.0, 1.0), x, w)
    >>> radii.round(6), radial_weights
    (array([1.42265, 2.57735]), array([1., 1.]))
    """
    radii = (cell.r_min_m+cell.r_max_m)/2+(cell.r_max_m-cell.r_min_m)/2*nodes
    radial_weights = (cell.r_max_m-cell.r_min_m)/2*weights
    return radii, radial_weights


def polar_quadrature(cell: AxisymmetricCell, nodes: np.ndarray, weights: np.ndarray,
                     source: str) -> tuple[np.ndarray, np.ndarray]:
    r"""Nodes and weights in the polar angle :math:`\theta` of a cell.

    For a beam: Gauss-Legendre on :math:`[\arccos\mu_{max}, \arccos\mu_{min}]`
    (the integrand of step 2 then carries :math:`\sin\theta`). For an
    isotropic source the fluence does not depend on :math:`\theta`: one node
    with the weight :math:`\mu_{max} - \mu_{min}`.

    Returns
    -------
    theta, polar_weights : arrays
        rad.

    Example
    -------
    >>> x, w = roots_legendre(2)
    >>> polar_quadrature(AxisymmetricCell(1.0, 3.0, 0.5, 1.0), x, w, "isotropic")
    (array([0.]), array([0.5]))
    >>> theta, polar_weights = polar_quadrature(AxisymmetricCell(1.0, 3.0, 0.0, 1.0), x, w, "beam")
    >>> round(float(polar_weights.sum() / (np.pi / 2)), 12)
    1.0
    """
    if source == "isotropic":
        return np.array([0.]), np.array([cell.mu_max-cell.mu_min])
    low, high = np.arccos(cell.mu_max), np.arccos(cell.mu_min)
    theta = (low+high)/2+(high-low)/2*nodes
    polar_weights = (high-low)/2*weights
    return theta, polar_weights


# ---------------------------------------------------------------------------
# Step 2: order 1
# ---------------------------------------------------------------------------

def first_order_cells(medium, cells: tuple, omega: np.ndarray, *, source: str, radial_order: int,
                      polar_order: int, single_backend: str) -> tuple[np.ndarray, np.ndarray]:
    r"""Cell average of the once-scattered fluence by quadrature (step 2).

    .. math::
        \bar\Phi_1 = \frac 1V \sum_{r_i}\sum_{\theta_j}
        2\pi\,w_i\,r_i^2\;w_j\sin\theta_j\;\Phi_1(r_i, \cos\theta_j, \omega)

    for a beam; for an isotropic source one node in the angle with the
    weight :math:`\mu_{max} - \mu_{min}` and no :math:`\sin\theta`.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    cells : tuple of AxisymmetricCell
        The cells.
    omega : (W,) array
        :math:`\omega`, rad/ns.
    source : {"beam", "isotropic"}
        Kind of the source.
    radial_order, polar_order : int
        Gauss-Legendre orders in :math:`r` and in :math:`\theta`.
    single_backend : str
        Backend of :func:`lighthit.single.single_spectrum`.

    Returns
    -------
    first : (W, C) complex array
        :math:`\bar\Phi_1`, 1/m^2 per photon.
    first_error : (C,) array
        The errors reported by ``single_spectrum``, summed with the absolute
        weights of the average.
    """
    x, w = roots_legendre(radial_order)
    tx, tw = roots_legendre(polar_order)
    first_values = np.zeros((len(omega), len(cells)), complex)
    first_error = np.zeros(len(cells))
    for i, c in enumerate(cells):
        radii, radial_weights = radial_quadrature(c, x, w)
        theta, polar_weights = polar_quadrature(c, tx, tw, source)
        for r, radial_weight in zip(radii, radial_weights):
            for angle, polar_weight in zip(theta, polar_weights):
                first, error = single_spectrum(omega, float(r),
                    None if source == "isotropic" else float(np.cos(angle)),
                    medium, backend=single_backend)
                # 2 pi r^2 dr dmu / V, with dmu = sin(theta) dtheta for a beam
                measure = (2*np.pi*radial_weight*r*r*polar_weight/c.volume_m3
                           * (1. if source == "isotropic" else np.sin(angle)))
                first_values[:, i] += measure*first
                first_error[i] += abs(measure)*error
    return first_values, first_error


# ---------------------------------------------------------------------------
# Step 3: order >= 2
# ---------------------------------------------------------------------------

def legendre_cell_average(degree: int, mu_min: float, mu_max: float) -> np.ndarray:
    r"""Mean of :math:`P_\ell(\mu)` over :math:`[\mu_{min}, \mu_{max}]` for :math:`\ell = 0 \dots` ``degree`` (step 3).

    From :math:`(2\ell + 1)\,P_\ell = P'_{\ell+1} - P'_{\ell-1}`:

    .. math::
        \langle P_\ell\rangle_\mu = \frac{1}{\mu_{max} - \mu_{min}}
        \left[\frac{P_{\ell+1}(\mu) - P_{\ell-1}(\mu)}{2\ell + 1}\right]_{\mu_{min}}^{\mu_{max}},
        \qquad \langle P_0\rangle_\mu = 1 .

    Parameters
    ----------
    degree : int
        Highest :math:`\ell`.
    mu_min, mu_max : float
        Bounds of the cell in :math:`\mu`.

    Returns
    -------
    (degree + 1,) array

    Example
    -------
    Over the forward hemisphere :math:`\langle P_1\rangle = 1/2` and
    :math:`\langle P_2\rangle = \int_0^1 (3\mu^2 - 1)/2\,d\mu = 0`:

    >>> legendre_cell_average(2, 0.0, 1.0).round(12) + 0.0
    array([1. , 0.5, 0. ])
    """
    out = np.ones(degree+1)
    if degree:
        j = np.arange(1, degree+1)

        def primitive(x):
            return (eval_legendre(j+1, x)-eval_legendre(j-1, x))/(2*j+1)
        out[1:] = (primitive(mu_max)-primitive(mu_min))/(mu_max-mu_min)
    return out


def bessel_cell_average(cell: AxisymmetricCell, k: np.ndarray, ell: np.ndarray, radii: np.ndarray,
                        radial_weights: np.ndarray) -> np.ndarray:
    r"""Mean of :math:`j_\ell(kr)` over the radial extent of a cell, weighted with :math:`r^2` (step 3).

    .. math::
        \langle j_\ell(kr)\rangle_r = \frac{3}{r_{max}^3 - r_{min}^3}
        \sum_i w_i\,r_i^2\,j_\ell(k r_i),

    with :math:`r_{max}^3 - r_{min}^3` written as
    :math:`(r_{max} - r_{min})(r_{max}^2 + r_{max} r_{min} + r_{min}^2)`.

    Parameters
    ----------
    cell : AxisymmetricCell
        The cell.
    k : (K,) array
        Wave numbers, 1/m.
    ell : (J + 1,) int array
        Degrees :math:`0 \dots J`.
    radii, radial_weights : arrays
        Radial quadrature of the cell (:func:`radial_quadrature`).

    Returns
    -------
    (K, J + 1) array

    Example
    -------
    At :math:`k = 0`, :math:`j_0 = 1` and its average is 1:

    >>> cell = AxisymmetricCell(1.0, 3.0, 0.0, 1.0)
    >>> radii, radial_weights = radial_quadrature(cell, *roots_legendre(4))
    >>> bessel_cell_average(cell, np.array([0.0]), np.arange(2), radii, radial_weights).round(12)
    array([[1., 0.]])
    """
    normalization = 3/((cell.r_max_m-cell.r_min_m)*(
        cell.r_max_m**2+cell.r_max_m*cell.r_min_m+cell.r_min_m**2))
    radial = np.zeros((len(k), len(ell)))
    for r, weight in zip(radii, radial_weights):
        radial += weight*r*r*spherical_jn(ell[None, :], k[:, None]*r)
    return radial*normalization


def transform_weights(cells: tuple, k: np.ndarray, k_weights: np.ndarray, degree: int,
                      radial_order: int) -> np.ndarray:
    r"""Weights that turn the Legendre coefficients in :math:`\mathbf k` into cell averages (step 3).

    .. math::
        W_{c,k,\ell} = \langle j_\ell(kr)\rangle_r\,\langle P_\ell\rangle_\mu\;
        i^\ell\,\sqrt{\tfrac{2\ell + 1}{2}}\;\frac{w_k k^2}{2\pi^2},
        \qquad
        \bar\Phi_c = \sum_{k,\ell} W_{c,k,\ell}\,h_\ell(k) .

    The factors: :math:`i^\ell j_\ell P_\ell` from the angular integral of
    the plane wave, :math:`\sqrt{(2\ell + 1)/2}` from the normalised
    polynomials :math:`p_\ell`, :math:`k^2 w_k/(2\pi^2)` from
    :math:`d^3k/(2\pi)^3` (module docstring, step 3).

    Parameters
    ----------
    cells : tuple of AxisymmetricCell
        The cells.
    k, k_weights : (K,) arrays
        Nodes and weights of the integral over :math:`k`, 1/m.
    degree : int
        Highest :math:`\ell`.
    radial_order : int
        Gauss-Legendre order of the radial average.

    Returns
    -------
    (C, K, degree + 1) complex array

    Example
    -------
    For :math:`\ell = 0`, one node :math:`k \to 0` with :math:`w_k = 1`:
    :math:`W = \sqrt{1/2}\,k^2/(2\pi^2)`.

    >>> cell = AxisymmetricCell(1.0, 3.0, 0.0, 1.0)
    >>> W = transform_weights((cell,), np.array([1e-3]), np.array([1.0]), 0, 4)
    >>> round(float(W[0, 0, 0].real / (np.sqrt(0.5) * 1e-6 / (2 * np.pi**2))), 5)
    1.0
    """
    x, w = roots_legendre(radial_order)
    ell = np.arange(degree+1)
    weights = np.empty((len(cells), len(k), degree+1), complex)
    radial_cache = {}
    for i, c in enumerate(cells):
        # cells of one shell share the radial average
        key = (c.r_min_m, c.r_max_m)
        if key not in radial_cache:
            radii, radial_weights = radial_quadrature(c, x, w)
            radial_cache[key] = bessel_cell_average(c, k, ell, radii, radial_weights)
        angular = legendre_cell_average(degree, c.mu_min, c.mu_max)
        weights[i] = (radial_cache[key]*angular[None, :]
                      * (1j)**ell*np.sqrt((2*ell+1)/2)[None, :]
                      * (k_weights*k*k/(2*np.pi**2))[:, None])
    return weights


def multiple_order_cells(medium, weights: np.ndarray, k: np.ndarray, omega: np.ndarray, *,
                         settings: SolverSettings, degree: int, angular_backend: str,
                         progress: Callable[[int, int], None] | None) -> np.ndarray:
    r"""Cell average of the fluence of two and more scatterings (step 3).

    For every :math:`\omega` the angular system gives
    :math:`h^{(\ge2)}_\ell(k)`, and
    :math:`\bar\Phi_c = \sum_{k,\ell} W_{c,k,\ell}\,h^{(\ge2)}_\ell(k)`.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    weights : (C, K, degree + 1) complex array
        :func:`transform_weights`.
    k : (K,) array
        Wave numbers, 1/m.
    omega : (W,) array
        :math:`\omega`, rad/ns.
    settings : SolverSettings
        ``scattering_degree`` is read.
    degree : int
        Highest :math:`\ell` of the spatial expansion.
    angular_backend : str
        Backend of :func:`lighthit.angular.angular_components`.
    progress : callable, optional
        ``progress(done, total)`` after each frequency.

    Returns
    -------
    (W, C) complex array
        1/m^2 per photon.
    """
    values = np.zeros((len(omega), weights.shape[0]), complex)
    for i_omega, omega_i in enumerate(omega):
        _, _, multiple = angular_components(k, omega_i, medium,
            settings.scattering_degree, degree, backend=angular_backend)
        # sum over the k nodes (k) and the degrees (j) for every cell (c)
        values[i_omega] = np.einsum("ckj,kj->c", weights, multiple[:, :degree+1], optimize=False)
        if progress is not None:
            progress(i_omega+1, len(omega))
    return values


# ---------------------------------------------------------------------------
# The three orders
# ---------------------------------------------------------------------------

def _check_inputs(omega_per_ns: ArrayLike, source: str, radial_order: int, polar_order: int) -> np.ndarray:
    """The frequencies as a float array, after the checks listed under Raises of :func:`cell_spectra`."""
    omega = np.asarray(omega_per_ns, float)
    if (omega.ndim != 1 or not len(omega) or not np.isfinite(omega).all()
            or np.any(omega < 0) or np.any(np.diff(omega) <= 0)):
        raise ValueError("frequencies must be finite, nonnegative and increasing")
    if source not in ("beam", "isotropic"):
        raise ValueError("source must be beam or isotropic")
    for value in (radial_order, polar_order):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError("averaging orders must be integers >= 2")
    return omega


def cell_spectra(medium, cells: Iterable[AxisymmetricCell], omega_per_ns: ArrayLike = (0.,), *,
                 settings: SolverSettings | None = None,
                 source: str = "beam", radial_order: int = 8, polar_order: int = 20,
                 angular_backend: str = "numpy", single_backend: str = "auto",
                 progress: Callable[[int, int], None] | None = None) -> BeamRTEResult:
    r"""Fluence of orders 0, 1 and :math:`\ge 2` averaged over the same finite cells as the Monte Carlo.

    The three steps of the module docstring. The truncations
    ``settings.scattering_degree`` and ``settings.spatial_degree``, the grid
    in :math:`k` and the radial and polar quadratures are independent
    numerical resolutions.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    cells : iterable of AxisymmetricCell
        The cells.
    omega_per_ns : (W,) array
        Frequencies :math:`\omega \ge 0`, increasing, rad/ns.
    settings : SolverSettings, optional
        Settings of order :math:`\ge 2`; the defaults if omitted.
    source : {"beam", "isotropic"}
        A beam along :math:`+\hat z` or an isotropic flash.
    radial_order, polar_order : int
        Gauss-Legendre orders of the averages in :math:`r` and in
        :math:`\theta`, at least 2.
    angular_backend : str
        Backend of the angular system of order :math:`\ge 2`.
    single_backend : str
        Backend of the single-scattering spectrum.
    progress : callable, optional
        ``progress(done, total)`` after each frequency of order :math:`\ge 2`.

    Returns
    -------
    BeamRTEResult

    Raises
    ------
    ValueError
        Frequencies that are not finite, non-negative and increasing; a
        source other than ``"beam"`` or ``"isotropic"``; a quadrature order
        that is not an integer of at least 2.

    Example
    -------
    Without scattering only order 0 remains, the closed form of
    :func:`ballistic_cells`:

    >>> from dataclasses import replace
    >>> from lighthit.medium import synthetic_medium
    >>> medium = replace(synthetic_medium(), scattering_per_m=0.0)
    >>> cell = AxisymmetricCell(1.0, 2.0, 0.5, 1.0)
    >>> result = cell_spectra(medium, [cell])
    >>> bool(result.components[0, 0, 0] == ballistic_cells(medium, [cell])[0, 0])
    True
    >>> result.components[0, 0, 1:]
    array([0.+0.j, 0.+0.j])
    """
    cells, _ = cell_arrays(cells)
    omega = _check_inputs(omega_per_ns, source, radial_order, polar_order)
    settings = settings or SolverSettings()
    start = perf_counter()
    values = np.zeros((len(omega), len(cells), N_ORDERS), complex)

    # 1. order 0: the straight ray, exact
    values[:, :, 0] = ballistic_cells(medium, cells, omega, source=source)
    if medium.scattering_per_m == 0.:
        return BeamRTEResult(cells=cells, omega_per_ns=omega, components=values, settings=settings,
                             diagnostics=dict(seconds=perf_counter()-start, radial_order=radial_order,
                                              polar_order=polar_order, k_nodes=0))

    # 2. order 1: the single-scattering spectrum averaged by quadrature
    values[:, :, 1], first_error = first_order_cells(
        medium, cells, omega, source=source, radial_order=radial_order, polar_order=polar_order,
        single_backend=single_backend)

    # 3. order >= 2: the inverse spatial transform averaged over each cell
    k, k_weights = settings.quadrature()
    degree = settings.spatial_degree if source == "beam" else 0
    weights = transform_weights(cells, k, k_weights, degree, radial_order)
    prepared_seconds = perf_counter()-start
    values[:, :, 2] = multiple_order_cells(medium, weights, k, omega, settings=settings, degree=degree,
                                           angular_backend=angular_backend, progress=progress)

    return BeamRTEResult(
        cells=cells, omega_per_ns=omega.copy(), components=values, settings=settings,
        diagnostics=dict(seconds=perf_counter()-start, preparation_seconds=prepared_seconds,
                         radial_order=radial_order, polar_order=polar_order,
                         exact_first_error=first_error.tolist(), k_nodes=len(k),
                         source=source, settings=asdict(settings),
                         angular_backend=angular_backend))


def sphere_ballistic_probability(medium, centre_m: ArrayLike, radius_m: float, *,
                                 direction: ArrayLike = (0., 0., 1.)) -> float:
    r"""Probability that a photon of a beam reaches a glass sphere without interaction.

    .. math::
        P = e^{-\mu_t\,t_{entry}},

    with :math:`t_{entry}` the distance from the source at the origin, along
    ``direction``, to the first entry into the sphere
    (:meth:`lighthit.receiver.SphereSurface.entry_distance`); zero for a ray
    that misses. Unlike the fluence of a cell this is a dimensionless
    probability of first entry. It illustrates order 0 and is no substitute
    for the scattered orders.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        ``extinction_per_m`` is read.
    centre_m : (3,) array
        Centre of the sphere, m.
    radius_m : float
        Radius of the sphere, m; the source is outside.
    direction : (3,) array
        Direction of the beam.

    Returns
    -------
    float

    Example
    -------
    A sphere of 0.5 m centred 3 m ahead is entered after 2.5 m:

    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> probability = sphere_ballistic_probability(medium, [0.0, 0.0, 3.0], 0.5)
    >>> round(float(probability / np.exp(-2.5 * medium.extinction_per_m)), 12)
    1.0
    """
    from ..receiver import SphereSurface  # the receiver layer is needed by this illustration only

    centre = np.asarray(centre_m, float)
    if centre.shape != (3,) or not np.isfinite(centre).all():
        raise ValueError("centre must be a finite 3-vector")
    if np.linalg.norm(centre) <= radius_m:
        raise ValueError("source must be outside the sphere")
    entry = SphereSurface(radius_m).entry_distance(-centre, direction)
    return float(np.exp(-medium.extinction_per_m*entry))
