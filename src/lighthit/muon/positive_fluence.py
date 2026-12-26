r"""Positive fluence atlas of a Cherenkov cone, by order of scattering, for the muon preview.

Why
---
Before the full solve of a muon event the route has to know which OMs can
see light at all (:mod:`lighthit.muon.preview`). The full order 1 and order
:math:`\ge 2` of every source group at every OM costs as much as the solve
itself. The atlas stores, once per water and OM spectrum, the scattered
fluence around a point Cherenkov emitter on a grid of the distance from its
axis, the position along the axis and the velocity :math:`\beta`; one lookup
per (group, OM) then gives an estimate. The atlas is a Monte Carlo histogram:
every cell is nonnegative and carries its sampling spread. A zero cell or a
small spread does not certify that an OM is dark.

Notation
--------
===========================  ===================================================  ==================
symbol                       name in the code                                     unit
===========================  ===================================================  ==================
:math:`\mu_s,\ \mu_a`        ``mus``, ``mua``                                     1/m
:math:`\mu_t`                ``mut``, :math:`\mu_s + \mu_a`                       1/m
:math:`p`                    single-scattering albedo                             1
                             :math:`\mu_s/\mu_t`
:math:`g`                    HG asymmetry ``g``                                   1
:math:`n`                    scatterings of a photon                              1
                             (``scatterings``)
:math:`q`                    ``proposal_p``, ratio of the                         1
                             proposal of :math:`n \ge 2`
:math:`\theta_c`             Cherenkov angle,                                     rad
                             :math:`\cos\theta_c = 1/(\beta n_\lambda)`
:math:`\rho,\ z`             distance from the source axis and                    m
                             position along it
:math:`V_{ab}`               volume of the cell                                   m\ :sup:`3`
                             :math:`\pi(\rho_{a+1}^2 - \rho_a^2)(z_{b+1} - z_b)`
:math:`s_\lambda`            ``s0w``: quadrature weight times                     nm\ :sup:`-1`
                             OM efficiency over :math:`\lambda^2`
:math:`C_0,\ C_2`            Cherenkov coefficients of an                         photons nm
                             element (:mod:`lighthit.sources`),
                             light :math:`C_0 + C_2/n^2`
:math:`\Phi_{ab}`            fluence of one wavelength node                       m\ :sup:`-2`
                             per emitted photon (step 3)
:math:`D_1,\ D_{\ge2}`       atlas of order 1 and :math:`\ge 2`                   m\ :sup:`-2`
                             (``density``, step 4);                               nm\ :sup:`-1`
                             :math:`C_0 D` is photoelectrons
                             per m\ :sup:`2` of OM area at
                             acceptance 1
===========================  ===================================================  ==================

Method
------
For one wavelength node :math:`\lambda`:

1. **Photon paths** (:func:`photon_endpoints`): :math:`N` photons start at
   the origin along :math:`+z`; flights are :math:`\mathrm{Exp}(1)` in units
   of the mean free path :math:`1/\mu_t`; scattering angles follow
   Henyey-Greenstein (:func:`henyey_greenstein_cosine`). Order 1 has
   :math:`n = 1` scattering; order :math:`\ge 2` draws :math:`n \ge 2` with
   the proposal :math:`P(n) = q^{n-2}(1 - q)`. The endpoint is the point of
   collision :math:`n + 1`.
2. **Weights** (:func:`path_weights`): a photon survives :math:`n`
   scatterings with :math:`p^n`, and the fluence is the collision density
   over :math:`\mu_t`:

   .. math::
       w = \frac{p^n}{\mu_t\, P(n)},\qquad
       \int \Phi_1\,dV = \frac{p}{\mu_t},\qquad
       \int \Phi_{\ge 2}\,dV = \sum_{n\ge2}\frac{p^n}{\mu_t} = \frac{p^2}{\mu_a} .

3. **Cone** (:func:`endpoint_histogram`): the paths are turned about
   :math:`y` by :math:`\theta_c`, so the first flight goes along the cone,
   and binned in :math:`(\rho, z)`. The bins are rings about the axis, so
   the histogram is the mean over the azimuth of the cone. Per cell

   .. math::
       \Phi_{ab} = \frac{\sum_{i \in ab} w_i}{N\, V_{ab}}, \qquad
       \sigma_{ab} = \frac{\sqrt{\sum_{i \in ab} w_i^2}}{N\, V_{ab}} .

4. **Atlas** (:class:`PositiveFluenceAtlas`, :func:`cell_fluence`): the
   cells multiplied by the photoelectrons of the node per unit :math:`C_0`,
   :math:`s_\lambda(1 - \cos^2\theta_c)` (the light
   :math:`C_0 + C_2/n_\lambda^2` with :math:`C_2 = -C_0/\beta^2`), and
   summed over :math:`\lambda`,

   .. math::
       D_{ab} = \sum_\lambda s_\lambda (1 - \cos^2\theta_{c,\lambda})\,\Phi_{ab,\lambda};

   the spreads are summed too, an envelope that does not assume the nodes
   independent (they share the paths). The result has shape (beta node,
   order, :math:`\rho` cell, :math:`z` cell), in m\ :sup:`-2`
   nm\ :sup:`-1`; :math:`C_0 D` times the OM area and acceptance is
   photoelectrons.
5. **Lookups**: :meth:`PositiveFluenceAtlas.points` (linear in
   :math:`\rho` between the nodes :math:`\sqrt{(\rho_a^2 + \rho_{a+1}^2)/2}`
   and in :math:`\beta`, the cell value in :math:`z`) and
   :meth:`PositiveFluenceAtlas.segments` (the integral over :math:`z` from
   prefix sums, for a straight piece of track along the axis).

The grids of ``tools/tables/build_positive_fluence.py`` by default:
:math:`\rho` edges 0 and 64 geometric edges from 0.1 to 500 m, :math:`z`
edges 257 points :math:`\sinh` spaced on :math:`\pm 500` m, beta nodes
0.735, 0.745, 0.76, 0.8, 0.9, 0.97, 1. The directions of the arriving
photons are kept in :mod:`lighthit.muon.angular_preview`.

Approximations: infinite homogeneous water per wavelength node; the source
is a point emitting on its cone (a step much shorter than the cells); the
interpolation in :math:`\rho` and :math:`\beta` and the cell in :math:`z`
add an error that :math:`\sigma` does not contain. Tests:
``tests/test_positive_fluence.py`` (against
:class:`lighthit.green.PointGreenSolver`). Documentation:
``docs/muon-preview.md``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
from .._jit import njit

from .._phase_function_numba import PhaseTable, scattered_cosine

#: Below this :math:`|g|` the HG inversion divides by nearly zero; the phase
#: function, :math:`\tfrac12(1 + 3g\cos\theta + O(g^2))`, then differs from
#: the isotropic one by less than :math:`3|g|` relative, and
#: :math:`\cos\theta = 2u - 1` is drawn.
ISOTROPIC_G = 1e-12

#: Columns of the stored arrival-direction moments
#: (:mod:`lighthit.muon.angular_preview`).
MOMENT_COUNT = 10


# ---------------------------------------------------------------------------
# Steps 1-3: photon paths, weights, cone histogram
# ---------------------------------------------------------------------------

@njit(cache=True, inline="always")
def henyey_greenstein_cosine(g: float, u: float) -> float:
    r"""Cosine of a scattering angle drawn from the Henyey-Greenstein phase function (step 1).

    Inversion of the cumulative distribution of
    :math:`p(\cos\theta) = \tfrac12 (1 - g^2)/(1 + g^2 - 2g\cos\theta)^{3/2}`:

    .. math::
        \cos\theta = \frac{1}{2g}\left(1 + g^2
        - \left(\frac{1 - g^2}{1 - g + 2gu}\right)^2\right),

    and :math:`\cos\theta = 2u - 1` for :math:`|g| <` ``ISOTROPIC_G``.

    Parameters
    ----------
    g : float
        Asymmetry :math:`g`.
    u : float
        Uniform number in [0, 1).

    Returns
    -------
    float
        :math:`\cos\theta`.

    Example
    -------
    The ends of :math:`u` give backward and forward scattering:

    >>> round(henyey_greenstein_cosine(0.9, 0.0), 12), henyey_greenstein_cosine(0.9, 1.0)
    (-1.0, 1.0)
    """
    if abs(g) < ISOTROPIC_G:
        return 2 * u - 1
    return (1 + g * g - ((1 - g * g) / (1 - g + 2 * g * u)) ** 2) / (2 * g)


@njit(cache=True, inline="always")
def scattered_direction(sx: float, sy: float, sz: float, cos_theta: float,
                        phi: float) -> tuple[float, float, float]:
    r"""Direction after a scattering by :math:`\theta` at the azimuth :math:`\varphi` (step 1).

    With a unit vector :math:`\hat e \perp \hat s` and
    :math:`\hat b = \hat s \times \hat e`,

    .. math::
        \hat s' = \cos\theta\,\hat s + \sin\theta\,(\cos\varphi\,\hat e
        + \sin\varphi\,\hat b),

    where :math:`\hat e \propto (-s_y, s_x, 0)` if :math:`|s_z| < 0.9`, else
    :math:`\hat e \propto (0, -s_z, s_y)`; either is far from parallel to
    :math:`\hat s` (:math:`|\hat e|^2 \ge 0.19`).

    Parameters
    ----------
    sx, sy, sz : float
        Unit direction :math:`\hat s` before the scattering.
    cos_theta : float
        :math:`\cos\theta`.
    phi : float
        :math:`\varphi`, rad.

    Returns
    -------
    (sx, sy, sz) : floats
        :math:`\hat s'`.

    Example
    -------
    A right angle at :math:`\varphi = 0` from :math:`+z`:

    >>> turned = scattered_direction(sx=0.0, sy=0.0, sz=1.0, cos_theta=0.0, phi=0.0)
    >>> tuple(round(c, 12) + 0.0 for c in turned)
    (0.0, -1.0, 0.0)
    """
    sin_theta = np.sqrt(max(0., 1 - cos_theta * cos_theta))
    if abs(sz) < .9:
        ex, ey, ez = -sy, sx, 0.
    else:
        ex, ey, ez = 0., -sz, sy
    norm = np.sqrt(ex * ex + ey * ey + ez * ez)
    ex, ey, ez = ex / norm, ey / norm, ez / norm
    bx, by, bz = sy * ez - sz * ey, sz * ex - sx * ez, sx * ey - sy * ex
    cos_phi, sin_phi = np.cos(phi), np.sin(phi)
    return (cos_theta * sx + sin_theta * (cos_phi * ex + sin_phi * bx),
            cos_theta * sy + sin_theta * (cos_phi * ey + sin_phi * by),
            cos_theta * sz + sin_theta * (cos_phi * ez + sin_phi * bz))


@njit(cache=True)
def photon_endpoints(count: int, order: int, seed: int, g: float,
                     proposal_p: float = .5,
                     table: PhaseTable | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Endpoints, numbers of scatterings and final directions of photon paths from the origin along :math:`+z` (step 1).

    A path of :math:`n` scatterings has :math:`n + 1` flights of
    :math:`\mathrm{Exp}(1)` mean free paths, :math:`-\ln(1 - u)`. For
    ``order == 1``, :math:`n = 1`; otherwise :math:`n = 1 + k` with
    :math:`k` geometric, :math:`P(k) = q^{k-1}(1 - q)`, so
    :math:`P(n) = q^{n-2}(1 - q)`, :math:`n \ge 2`. The draws of one call
    depend only on ``seed`` (Numba's generator is seeded inside).

    Parameters
    ----------
    count : int
        :math:`N`, number of photons.
    order : int
        1 for exactly one scattering, 2 for two and more.
    seed : int
        Seed of the generator.
    g : float
        HG asymmetry of the water; not read with ``table``.
    proposal_p : float
        :math:`q`; the mean number of scatterings of the proposal is
        :math:`1 + 1/(1 - q)`, 3 for the default 0.5. The default is the
        value the bundle atlas was built with (its metadata
        ``proposal_p``); it is not tuned to the albedo.
    table : lighthit._phase_function_numba.PhaseTable or None
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.kernel`);
        None for Henyey-Greenstein with ``g``.

    Returns
    -------
    endpoints : (N, 3) array
        Point of collision :math:`n + 1`, in mean free paths.
    scatterings : (N,) int32 array
        :math:`n`.
    directions : (N, 3) array
        Unit direction of the last flight.

    Notes
    -----
    Time: 0.77 s for the 6e6 paths of order :math:`\ge 2` of the bundle
    atlas, g = 0.9 (``scripts/muon_preview/selection.txt``).

    Example
    -------
    >>> endpoints, scatterings, directions = photon_endpoints(count=3, order=1, seed=7, g=0.9)
    >>> scatterings.tolist(), endpoints.shape
    ([1, 1, 1], (3, 3))
    """
    np.random.seed(seed)
    endpoints = np.zeros((count, 3))
    directions = np.empty((count, 3))
    scatterings = np.empty(count, np.int32)
    for i in range(count):
        n = 1 if order == 1 else 1 + np.random.geometric(1 - proposal_p)
        scatterings[i] = n
        sx, sy, sz = 0., 0., 1.
        for j in range(n + 1):
            # flight j, then (but after the last flight) scattering j + 1
            length = -np.log1p(-np.random.random())
            endpoints[i, 0] += length * sx
            endpoints[i, 1] += length * sy
            endpoints[i, 2] += length * sz
            if j == n:
                break
            uniform = np.random.random()
            if table is None:
                cos_theta = henyey_greenstein_cosine(g, uniform)
            else:
                cos_theta = scattered_cosine(uniform, table)
            phi = 2 * np.pi * np.random.random()
            sx, sy, sz = scattered_direction(sx=sx, sy=sy, sz=sz, cos_theta=cos_theta, phi=phi)
        directions[i, 0], directions[i, 1], directions[i, 2] = sx, sy, sz
    return endpoints, scatterings, directions


def path_weights(scatterings: np.ndarray, *, order: int, albedo: float, extinction_per_m: float,
                 proposal_p: float = .5) -> np.ndarray:
    r"""Fluence weight of every path, :math:`w = p^n/(\mu_t P(n))` (step 2).

    :math:`P(n) = 1` for order 1 and :math:`q^{n-2}(1 - q)` for order
    :math:`\ge 2` (:func:`photon_endpoints`).

    Parameters
    ----------
    scatterings : (N,) int array
        :math:`n`.
    order : int
        1 or 2 (two and more).
    albedo : float
        :math:`p = \mu_s/\mu_t`.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    proposal_p : float
        :math:`q` of :func:`photon_endpoints`.

    Returns
    -------
    (N,) array
        :math:`w`, m.

    Example
    -------
    >>> path_weights(np.array([2, 3]), order=2, albedo=0.5, extinction_per_m=0.1).tolist()
    [5.0, 5.0]
    """
    n = np.asarray(scatterings)
    proposal = np.ones(len(n)) if order == 1 else proposal_p ** (n - 2) * (1 - proposal_p)
    return albedo ** n / (extinction_per_m * proposal)


@njit(cache=True, inline="always")
def onto_cone(x: float, y: float, z: float, cone_cos: float,
              cone_sin: float) -> tuple[float, float, float]:
    r"""A vector turned about :math:`y` by the Cherenkov angle, :math:`+z` onto the cone (step 3).

    :math:`x' = \cos\theta_c\,x + \sin\theta_c\,z`, :math:`y' = y`,
    :math:`z' = -\sin\theta_c\,x + \cos\theta_c\,z`.

    Parameters
    ----------
    x, y, z : float
        The vector.
    cone_cos, cone_sin : float
        :math:`\cos\theta_c`, :math:`\sin\theta_c`.

    Returns
    -------
    (x, y, z) : floats

    Example
    -------
    >>> onto_cone(x=0.0, y=0.0, z=1.0, cone_cos=0.6, cone_sin=0.8)
    (0.8, 0.0, 0.6)
    """
    return cone_cos * x + cone_sin * z, y, -cone_sin * x + cone_cos * z


@njit(cache=True)
def endpoint_histogram(xyz: np.ndarray, weights: np.ndarray, cone_cos: float, scale: float,
                       rho_edges: np.ndarray, z_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r""":math:`\sum w_i` and :math:`\sum w_i^2` of the endpoints in every :math:`(\rho, z)` cell, the paths turned onto the cone (step 3).

    A cell holds :math:`\rho_a < \rho \le \rho_{a+1}`,
    :math:`z_b < z \le z_{b+1}`.

    Parameters
    ----------
    xyz : (N, 3) array
        Endpoints of :func:`photon_endpoints`, mean free paths.
    weights : (N,) array
        :math:`w` of :func:`path_weights`.
    cone_cos : float
        :math:`\cos\theta_c`; 1 gives a photon along :math:`+z`.
    scale : float
        Mean free path :math:`1/\mu_t`, m.
    rho_edges, z_edges : arrays
        Cell edges, m.

    Returns
    -------
    weight_sum : (A, B) array
        :math:`\sum w_i`.
    weight_squared_sum : (A, B) array
        :math:`\sum w_i^2`.

    Example
    -------
    >>> sums, squares = endpoint_histogram(xyz=np.array([[0.5, 0.0, 1.0]]), weights=np.array([2.0]),
    ...     cone_cos=1.0, scale=1.0, rho_edges=np.array([0.0, 1.0]), z_edges=np.array([0.0, 2.0]))
    >>> sums.tolist(), squares.tolist()
    ([[2.0]], [[4.0]])
    """
    weight_sum = np.zeros((len(rho_edges) - 1, len(z_edges) - 1))
    weight_squared_sum = np.zeros_like(weight_sum)
    cone_sin = np.sqrt(max(0., 1 - cone_cos * cone_cos))
    for i in range(len(xyz)):
        x, y, z = onto_cone(x=xyz[i, 0], y=xyz[i, 1], z=xyz[i, 2], cone_cos=cone_cos, cone_sin=cone_sin)
        x, y, z = x * scale, y * scale, z * scale
        rho = np.hypot(x, y)
        a = np.searchsorted(rho_edges, rho) - 1
        b = np.searchsorted(z_edges, z) - 1
        if 0 <= a < weight_sum.shape[0] and 0 <= b < weight_sum.shape[1]:
            w = weights[i]
            weight_sum[a, b] += w
            weight_squared_sum[a, b] += w * w
    return weight_sum, weight_squared_sum


def cell_volumes_m3(rho_edges_m: np.ndarray, z_edges_m: np.ndarray) -> np.ndarray:
    r"""Volumes :math:`V_{ab} = \pi(\rho_{a+1}^2 - \rho_a^2)(z_{b+1} - z_b)` of the ring cells (step 3).

    Parameters
    ----------
    rho_edges_m : (A + 1,) array
        :math:`\rho` edges, m.
    z_edges_m : (B + 1,) array
        :math:`z` edges, m.

    Returns
    -------
    (A, B) array
        m\ :sup:`3`.

    Example
    -------
    >>> cell_volumes_m3(np.array([0.0, 1.0]), np.array([0.0, 2.0])) / np.pi
    array([[2.]])
    """
    return np.pi * np.diff(rho_edges_m ** 2)[:, None] * np.diff(z_edges_m)[None, :]


def cell_fluence(weight_sum: np.ndarray, weight_squared_sum: np.ndarray, *, count: int,
                 volumes_m3: np.ndarray, light: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    r"""Fluence of the cells and its spread from the histogram sums (steps 3-4).

    .. math::
        \ell\,\Phi_{ab} = \frac{\ell \sum_{i \in ab} w_i}{N\, V_{ab}}, \qquad
        \ell\,\sigma_{ab} = \frac{\ell \sqrt{\sum_{i \in ab} w_i^2}}{N\, V_{ab}},

    with :math:`\ell` the light of the node per unit :math:`C_0`
    (:math:`s_\lambda(1 - \cos^2\theta_c)` in the atlas, 1 for the fluence
    per emitted photon).

    Parameters
    ----------
    weight_sum, weight_squared_sum : (A, B) arrays
        :math:`\sum w` and :math:`\sum w^2` of :func:`endpoint_histogram`.
    count : int
        :math:`N`, photons traced.
    volumes_m3 : (A, B) array
        :func:`cell_volumes_m3`.
    light : float
        :math:`\ell`.

    Returns
    -------
    fluence : (A, B) array
        :math:`\ell\Phi`, m\ :sup:`-2` times the unit of :math:`\ell`.
    sigma : (A, B) array
        :math:`\ell\sigma`, same unit.

    Example
    -------
    >>> fluence, sigma = cell_fluence(np.array([[4.0]]), np.array([[4.0]]), count=2,
    ...                               volumes_m3=np.array([[2.0]]))
    >>> fluence.tolist(), sigma.tolist()
    ([[1.0]], [[0.5]])
    """
    return (light * weight_sum / (count * volumes_m3),
            light * np.sqrt(weight_squared_sum) / (count * volumes_m3))


# ---------------------------------------------------------------------------
# Step 5: lookups
# ---------------------------------------------------------------------------

def z_prefixes(density: np.ndarray, z_edges: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Integrals of the density over :math:`z` from the left end and to the right end, at every edge (step 5).

    .. math::
        L_b = \sum_{b' < b} \Phi_{b'}\,\Delta z_{b'}, \qquad
        R_b = \sum_{b' \ge b} \Phi_{b'}\,\Delta z_{b'} .

    Parameters
    ----------
    density : (..., B) array
        :math:`\Phi` per cell.
    z_edges : (B + 1,) array
        Edges, m.

    Returns
    -------
    left : (..., B + 1) array
        :math:`L_b`.
    right : (..., B + 1) array
        :math:`R_b`.

    Example
    -------
    >>> left, right = z_prefixes(np.array([1.0, 2.0]), np.array([0.0, 1.0, 3.0]))
    >>> left.tolist(), right.tolist()
    ([0.0, 1.0, 5.0], [5.0, 4.0, 0.0])
    """
    mass = density * np.diff(z_edges)
    zero = np.zeros(density.shape[:-1] + (1,))
    left = np.concatenate((zero, np.cumsum(mass, axis=-1)), axis=-1)
    right = np.concatenate((np.cumsum(mass[..., ::-1], axis=-1)[..., ::-1], zero), axis=-1)
    return left, right


@njit(cache=True)
def linear_bracket(axis: np.ndarray, x: float) -> tuple[int, float]:
    r"""Interval :math:`i` of an increasing axis that holds :math:`x`, and the weight :math:`t = (x - a_i)/(a_{i+1} - a_i)`, clamped to the ends.

    Below the axis :math:`(0, 0)`, above it :math:`(\text{last}, 1)`.

    Parameters
    ----------
    axis : (K,) array
        Increasing nodes, :math:`K \ge 2`.
    x : float

    Returns
    -------
    (interval, weight) : int, float

    Example
    -------
    >>> linear_bracket(np.array([0.0, 1.0, 3.0]), 2.0)
    (1, 0.5)
    """
    if x <= axis[0]:
        return 0, 0.
    if x >= axis[-1]:
        return len(axis) - 2, 1.
    i = np.searchsorted(axis, x) - 1
    return i, (x - axis[i]) / (axis[i + 1] - axis[i])


@njit(cache=True)
def _prefix_at(z, edges, values):
    """Prefix ``values`` (one per edge) linearly interpolated at ``z``, clamped."""
    if z <= edges[0]:
        return values[0]
    if z >= edges[-1]:
        return values[-1]
    j = np.searchsorted(edges, z) - 1
    t = (z - edges[j]) / (edges[j + 1] - edges[j])
    return (1 - t) * values[j] + t * values[j + 1]


@njit(cache=True)
def segment_queries(rho: np.ndarray, z_low: np.ndarray, z_high: np.ndarray, beta: np.ndarray,
                    rho_nodes: np.ndarray, z_edges: np.ndarray, beta_nodes: np.ndarray,
                    left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Integral :math:`\int_{z_{lo}}^{z_{hi}} \Phi\,dz` at every query, both orders (step 5).

    A straight piece of track from :math:`a` to :math:`b` along the axis,
    seen from the position :math:`z` along it, adds the cells from
    :math:`z - b` to :math:`z - a`. Bilinear in :math:`(\rho, \beta)`; in
    :math:`z` the prefix sums of :func:`z_prefixes` are interpolated
    linearly, and of the two forms :math:`L(z_{hi}) - L(z_{lo})` and
    :math:`R(z_{lo}) - R(z_{hi})` the one with the smaller prefix is used,
    so a small tail is not lost in the cancellation of two large sums.

    Parameters
    ----------
    rho, z_low, z_high, beta : (Q,) arrays
        :math:`\rho` (m), the interval :math:`[z_{lo}, z_{hi}]` (m) and
        :math:`\beta` of every query.
    rho_nodes, z_edges, beta_nodes : arrays
        Axes of the atlas.
    left, right : (beta, 2, rho, B + 1) arrays
        :func:`z_prefixes` of the density.

    Returns
    -------
    fluence : (Q, 2) array
        Orders 1 and :math:`\ge 2`, m\ :sup:`-1` nm\ :sup:`-1` (per unit :math:`C_0`).
    outside : (Q,) bool array
        The query leaves the atlas in :math:`\rho`, :math:`z` or
        :math:`\beta` and was clipped; the caller has to handle it.

    Example
    -------
    >>> rho_nodes, z_edges, beta_nodes = np.array([0.0, 1.0]), np.array([0.0, 2.0]), np.array([0.8, 1.0])
    >>> left, right = z_prefixes(np.ones((2, 2, 2, 1)), z_edges)
    >>> fluence, outside = segment_queries(rho=np.array([0.5]), z_low=np.array([0.5]), z_high=np.array([1.5]),
    ...     beta=np.array([0.9]), rho_nodes=rho_nodes, z_edges=z_edges, beta_nodes=beta_nodes,
    ...     left=left, right=right)
    >>> fluence.tolist(), outside.tolist()
    ([[1.0, 1.0]], [False])
    """
    fluence = np.zeros((len(rho), 2))
    outside = np.zeros(len(rho), np.bool_)
    for query in range(len(rho)):
        outside[query] = (rho[query] < 0 or rho[query] > rho_nodes[-1]
                      or z_low[query] < z_edges[0] or z_high[query] > z_edges[-1]
                      or beta[query] < beta_nodes[0] or beta[query] > beta_nodes[-1])
        if rho[query] < 0 or rho[query] > rho_nodes[-1] or z_high[query] <= z_low[query]:
            continue
        a, u = linear_bracket(rho_nodes, rho[query])
        b, v = linear_bracket(beta_nodes, beta[query])
        for db in range(2):
            for da in range(2):
                w = (v if db else 1 - v) * (u if da else 1 - u)
                for order in range(2):
                    left_prefix = left[b + db, order, a + da]
                    right_prefix = right[b + db, order, a + da]
                    left_at_high = _prefix_at(z_high[query], z_edges, left_prefix)
                    right_at_low = _prefix_at(z_low[query], z_edges, right_prefix)
                    if right_at_low < left_at_high:
                        value = right_at_low - _prefix_at(z_high[query], z_edges, right_prefix)
                    else:
                        value = left_at_high - _prefix_at(z_low[query], z_edges, left_prefix)
                    fluence[query, order] += w * max(0., value)
    return fluence, outside


@njit(cache=True)
def point_queries(rho: np.ndarray, z: np.ndarray, beta: np.ndarray, rho_nodes: np.ndarray,
                  z_edges: np.ndarray, beta_nodes: np.ndarray,
                  density: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r""":math:`\Phi` at every query point, both orders: bilinear in :math:`(\rho, \beta)`, the cell value in :math:`z` (step 5).

    Parameters
    ----------
    rho, z, beta : (Q,) arrays
        :math:`\rho` (m), :math:`z` (m), :math:`\beta`.
    rho_nodes, z_edges, beta_nodes : arrays
        Axes of the atlas.
    density : (beta, 2, rho, z) array
        :math:`\Phi`.

    Returns
    -------
    fluence : (Q, 2) array
        Orders 1 and :math:`\ge 2`, m\ :sup:`-2` nm\ :sup:`-1` (per unit :math:`C_0`).
    outside : (Q,) bool array
        The query leaves the atlas; :math:`\beta` outside is clamped,
        :math:`\rho` or :math:`z` outside gives zero.

    Example
    -------
    >>> density = np.arange(16.0).reshape(2, 2, 2, 2)
    >>> fluence, outside = point_queries(rho=np.array([0.5]), z=np.array([0.5]), beta=np.array([0.9]),
    ...     rho_nodes=np.array([0.0, 1.0]), z_edges=np.array([0.0, 1.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=density)
    >>> fluence.tolist(), outside.tolist()
    ([[5.0, 9.0]], [False])
    """
    fluence = np.zeros((len(rho), 2))
    outside = np.zeros(len(rho), np.bool_)
    for query in range(len(rho)):
        outside[query] = (rho[query] < 0 or rho[query] > rho_nodes[-1]
                      or z[query] < z_edges[0] or z[query] >= z_edges[-1]
                      or beta[query] < beta_nodes[0] or beta[query] > beta_nodes[-1])
        if rho[query] < 0 or rho[query] > rho_nodes[-1] or z[query] < z_edges[0] or z[query] >= z_edges[-1]:
            continue
        a, u = linear_bracket(rho_nodes, rho[query])
        b, v = linear_bracket(beta_nodes, beta[query])
        cell = min(np.searchsorted(z_edges, z[query], side='right') - 1, len(z_edges) - 2)
        for db in range(2):
            for da in range(2):
                w = (v if db else 1 - v) * (u if da else 1 - u)
                for order in range(2):
                    fluence[query, order] += w * density[b + db, order, a + da, cell]
    return fluence, outside


class AtlasLookup(NamedTuple):
    """Result of :meth:`PositiveFluenceAtlas.points` and :meth:`PositiveFluenceAtlas.segments`.

    Attributes
    ----------
    fluence : (Q, 2) array
        Orders 1 and :math:`\\ge 2` per unit :math:`C_0`; m\\ :sup:`-2`
        nm\\ :sup:`-1` for points, m\\ :sup:`-1` nm\\ :sup:`-1` for segments.
    outside : (Q,) bool array
        Queries that leave the atlas.
    """
    fluence: np.ndarray
    outside: np.ndarray


# ---------------------------------------------------------------------------
# Step 4: the atlas
# ---------------------------------------------------------------------------

@dataclass
class PositiveFluenceAtlas:
    r"""Fluence per unit :math:`C_0` of a point Cherenkov emitter in (beta, order, :math:`\rho`, :math:`z`) cells, with its sampling spread (step 4).

    Set on construction: ``rho_nodes`` (:math:`\sqrt{(\rho_a^2 +
    \rho_{a+1}^2)/2}`, the radius that halves the area of the ring) and
    ``left``, ``right`` (:func:`z_prefixes` of ``density``).

    Attributes
    ----------
    rho_edges_m : (A + 1,) array
        :math:`\rho` edges from 0, m.
    z_edges_m : (B + 1,) array
        :math:`z` edges, m.
    beta_nodes : (K,) array
        :math:`\beta` of the tables, increasing.
    density : (K, 2, A, B) array
        :math:`D_1`, :math:`D_{\ge2}`, m\ :sup:`-2` nm\ :sup:`-1`, nonnegative.
    sigma : (K, 2, A, B) array
        Sampling spread of ``density``, m\ :sup:`-2` nm\ :sup:`-1`.
    metadata : dict
        Optical tables, ``g``, sampling, units, as written by
        ``tools/tables/build_positive_fluence.py``.
    angular_moments : (K, 2, A, B, 10) array or None
        Arrival-direction moments of :mod:`lighthit.muon.angular_preview`;
        column 0 equals ``density``.

    Example
    -------
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([0.0, 1.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
    ...     sigma=np.zeros((2, 2, 2, 1)), metadata={})
    >>> atlas.rho_nodes.round(4).tolist()
    [0.7071, 1.5811]
    """
    rho_edges_m: np.ndarray
    z_edges_m: np.ndarray
    beta_nodes: np.ndarray
    density: np.ndarray
    sigma: np.ndarray
    metadata: dict
    angular_moments: np.ndarray | None = None

    def __post_init__(self):
        axes = (self.rho_edges_m, self.z_edges_m, self.beta_nodes)
        if (len(self.rho_edges_m) < 3 or len(self.z_edges_m) < 2
                or not all(np.isfinite(axis).all() for axis in axes)
                or np.any(np.diff(self.rho_edges_m) <= 0) or self.rho_edges_m[0] != 0
                or np.any(np.diff(self.z_edges_m) <= 0)
                or len(self.beta_nodes) < 2 or np.any(np.diff(self.beta_nodes) <= 0)):
            raise ValueError('invalid atlas axes')
        expected = (len(self.beta_nodes), 2, len(self.rho_edges_m) - 1, len(self.z_edges_m) - 1)
        if (self.density.shape != expected or self.sigma.shape != expected
                or not np.isfinite(self.density).all() or not np.isfinite(self.sigma).all()
                or np.any(self.density < 0) or np.any(self.sigma < 0)):
            raise ValueError('invalid positive atlas values')
        if self.angular_moments is not None:
            moments = np.asarray(self.angular_moments, float)
            # column 0 is the density itself: both builders compute it by the
            # same operations on the same sums, so the two are equal
            if (moments.shape != expected + (MOMENT_COUNT,) or not np.isfinite(moments).all()
                    or not np.array_equal(moments[..., 0], self.density)):
                raise ValueError('invalid arrival-direction moments')
            self.angular_moments = np.ascontiguousarray(moments)
        self.rho_nodes = np.sqrt((self.rho_edges_m[:-1] ** 2 + self.rho_edges_m[1:] ** 2) / 2)
        self.left, self.right = z_prefixes(self.density, self.z_edges_m)

    @classmethod
    def load(cls, path: str | Path, *, include_angular: bool = True) -> PositiveFluenceAtlas:
        """Read an atlas written by :meth:`save`.

        Parameters
        ----------
        path : str or Path
            ``.npz`` file.
        include_angular : bool
            Read the arrival-direction moments too, if stored.

        Returns
        -------
        PositiveFluenceAtlas

        Example
        -------
        >>> import tempfile
        >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([0.0, 1.0]),
        ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
        ...     sigma=np.zeros((2, 2, 2, 1)), metadata={"g": 0.9})
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     atlas.save(Path(folder) / "atlas.npz")
        ...     PositiveFluenceAtlas.load(Path(folder) / "atlas.npz").metadata
        {'g': 0.9}
        """
        with np.load(path, allow_pickle=False) as data:
            angular = None
            if include_angular and 'angular_moments' in data:
                angular = data['angular_moments'].copy()
            return cls(rho_edges_m=data['rho_edges_m'].copy(), z_edges_m=data['z_edges_m'].copy(),
                       beta_nodes=data['beta_nodes'].copy(), density=data['density'].copy(),
                       sigma=data['sigma'].copy(), metadata=json.loads(str(data['metadata'])),
                       angular_moments=angular)

    def save(self, path: str | Path) -> None:
        """Write the atlas to ``path``; an existing file is never overwritten.

        Parameters
        ----------
        path : str or Path
            New ``.npz`` file.

        Returns
        -------
        None

        Example
        -------
        See :meth:`load`.
        """
        path = Path(path)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.angular_moments is None else {'angular_moments': self.angular_moments}
        np.savez_compressed(path, rho_edges_m=self.rho_edges_m, z_edges_m=self.z_edges_m,
                            beta_nodes=self.beta_nodes, density=self.density, sigma=self.sigma,
                            metadata=json.dumps(self.metadata, allow_nan=False), **extra)

    def segments(self, rho: np.ndarray, z_low: np.ndarray, z_high: np.ndarray,
                 beta: np.ndarray) -> AtlasLookup:
        r""":math:`\int_{z_{lo}}^{z_{hi}}\Phi\,dz` of straight pieces of track (:func:`segment_queries`).

        Parameters
        ----------
        rho, z_low, z_high, beta : array_like
            Broadcast together; :math:`z_{hi} \ge z_{lo}`, m.

        Returns
        -------
        AtlasLookup
            m\ :sup:`-1` nm\ :sup:`-1` (per unit :math:`C_0`).

        Example
        -------
        >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([0.0, 2.0]),
        ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
        ...     sigma=np.zeros((2, 2, 2, 1)), metadata={})
        >>> atlas.segments(1.0, 0.0, 1.5, 0.9).fluence.tolist()
        [[1.5, 1.5]]
        """
        values = [np.atleast_1d(np.asarray(x, float)) for x in (rho, z_low, z_high, beta)]
        values = [np.ascontiguousarray(x.ravel()) for x in np.broadcast_arrays(*values)]
        if not all(np.isfinite(x).all() for x in values) or np.any(values[2] < values[1]):
            raise ValueError('finite coordinates and z_high >= z_low required')
        rho, z_low, z_high, beta = values
        return AtlasLookup(*segment_queries(rho=rho, z_low=z_low, z_high=z_high, beta=beta,
                                            rho_nodes=self.rho_nodes,
                                            z_edges=self.z_edges_m, beta_nodes=self.beta_nodes,
                                            left=self.left, right=self.right))

    def points(self, rho: np.ndarray, z: np.ndarray, beta: np.ndarray) -> AtlasLookup:
        r""":math:`\Phi` at points (:func:`point_queries`).

        Parameters
        ----------
        rho, z, beta : array_like
            Broadcast together, m.

        Returns
        -------
        AtlasLookup
            m\ :sup:`-2` nm\ :sup:`-1` (per unit :math:`C_0`).

        Example
        -------
        >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([0.0, 2.0]),
        ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
        ...     sigma=np.zeros((2, 2, 2, 1)), metadata={})
        >>> atlas.points(1.0, 0.5, 0.9).fluence.tolist()
        [[1.0, 1.0]]
        """
        values = [np.atleast_1d(np.asarray(x, float)) for x in (rho, z, beta)]
        values = [np.ascontiguousarray(x.ravel()) for x in np.broadcast_arrays(*values)]
        if not all(np.isfinite(x).all() for x in values):
            raise ValueError('finite coordinates required')
        rho, z, beta = values
        return AtlasLookup(*point_queries(rho=rho, z=z, beta=beta, rho_nodes=self.rho_nodes,
                                          z_edges=self.z_edges_m, beta_nodes=self.beta_nodes,
                                          density=self.density))
