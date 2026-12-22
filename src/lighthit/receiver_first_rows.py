r"""One row of the order-1 atlas of the glass, and reading one pencil from the rows.

Why
---
The atlas of :mod:`lighthit.receiver_first_atlas` stores order 1 of a pencil
at the glass on a grid of the distance :math:`r` and the angle
:math:`\theta`. This module holds the steps of one row: its direction, how
far its light is followed, its time grid, its folded profile and the time
primitive; and the steps of reading a pencil between the rows. The atlas
calls them row by row; :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.moments`
is their numpy reference of the compiled lookup
(:mod:`lighthit._receiver_first_lookup`).

Notation
--------
=============================  ===============================================  ==================
symbol                         name in the code                                 unit
=============================  ===============================================  ==================
:math:`r`                      distance of the pencil start from                m
                               the OM centre
:math:`R`                      glass radius                                     m
:math:`\alpha`                 :math:`\arcsin(R/r)`, angular                    rad
                               radius of the glass
:math:`\theta`                 angle of the pencil to the                       rad
                               direction of the OM
:math:`x`                      angular coordinate of a row,                     1
                               uniform on [0, 1]
:math:`g`                      HG asymmetry                                     1
:math:`b`                      band (wavelength node)                           1
:math:`\mu_{t,b},\ \mu_{s,b}`  ``tables['mut']``,                               1/m
                               ``tables['mus']``
:math:`v_b`                    ``tables['speed']``, group speed                 m/ns
:math:`s_{f,b}`                ``tables['s0w']``, ``tables['s2w']``             1
                               weights of the Cherenkov fields
                               :math:`f = 0, 2`
:math:`m`                      arrival moment
                               (:data:`lighthit.receiver_first.MOMENT_POWERS`)
:math:`S_{max}`                path extent of a row                             m
:math:`t_f,\ w`                time map of a row                                ns
:math:`u`                      time coordinate,                                 1
                               :math:`t = t_f + w\sinh u`
:math:`u_{max}`                end of the time grid                             1
:math:`\sigma_f(r)`            :func:`spectral_scale`                           1/m\ :sup:`2`
:math:`Q_{fm}`                 charge (1/m\ :sup:`2` per photon)                1
                               over :math:`\sigma_f`
:math:`F_{fm}(u_k)`            cumulative charge over                           1
                               :math:`\sigma_f`
:math:`I_{fm}(u_k)`            :math:`\int_0^{u_k}F\cosh u\,du`                 1
=============================  ===============================================  ==================

A pencil *hits* when its line enters the glass, :math:`\theta \le \alpha`,
and *misses* otherwise. The two branches have their own angular rows: the
order 1 of a hitting pencil ends at the tangent path, that of a missing one
has a tail, and the two sides of :math:`\theta = \alpha` differ.

Method
------
One row, at :math:`r` and :math:`x` of a branch (:func:`atlas_row`):

1. **Row direction** (:func:`row_direction`): the angle of the row,

   .. math::
       \theta = \arcsin\Big(\frac Rr \sin\frac{\pi x}{2}\Big)\ \text{(hit)},
       \qquad
       \theta = \alpha + \frac Rr \sinh\Big(x\,\operatorname{asinh}
       \frac{r(\pi - \alpha)}{R}\Big)\ \text{(miss)},

   so the hit rows are uniform in :math:`\arcsin b` (:math:`b = (r/R)\sin\theta`,
   the impact parameter in glass radii; dense in :math:`b` near the edge)
   and the miss rows uniform in :math:`\theta - \alpha` near the edge and
   logarithmic in it beyond :math:`R/r`: both are dense near the edge of the
   glass, where the order 1 changes fastest. The two rows at
   :math:`\theta = \alpha` take the two one-sided limits.
2. **Path extent** (:func:`miss_path_extent`): a hitting pencil has no
   order 1 beyond the tangent path :math:`\sqrt{r^2 - R^2}`; for a missing
   one :math:`S_{max}` is chosen so that the bound of the light beyond it
   is at most a given fraction of a lower bound of its charge.
3. **Time grid** (:func:`time_map`): :math:`t_k = t_f + w\sinh u_k`,
   :math:`u_k` uniform on :math:`[0, u_{max}]`, with the straight path to
   the glass at the fastest speed, :math:`t_f = (r - R)/v_{max}`, and the
   width :math:`w` of :func:`lighthit._receiver_first_lookup.path_width`.
   One :math:`u_{max}` serves all rows of an atlas
   (:func:`shared_time_extent`).
4. **Fold**: the profile to :math:`S_{max}`
   (:func:`lighthit.receiver_first.first_entry_profile`) folded at the
   times :math:`t_k` (:func:`lighthit.receiver_first_fold.fold_first_entry`),

   .. math::
       Q_{fm} = \frac{1}{\sigma_f(r)}\sum_b s_{f,b}\,\mu_{s,b}
       \int e^{-\mu_{t,b} S}\, dF_m(S), \qquad
       F_{fm}(u_k) = \frac{1}{\sigma_f(r)}\sum_b s_{f,b}\,\mu_{s,b}
       \int_{S \le v_b t_k} e^{-\mu_{t,b} S}\, dF_m(S),

   divided by the scale of step 5 at the row radius, so that the tables
   vary slowly in :math:`r`.
5. **Scale** (:func:`spectral_scale`):
   :math:`\sigma_f(r) = \sum_b s_{f,b}\,\mu_{s,b}\, e^{-\mu_{t,b}(r - R)}/r`.
6. **Primitive in time** (:func:`time_primitive`): with :math:`F` linear in
   :math:`u` on every panel,

   .. math::
       I_{k+1} - I_k = F_k(\sinh u_{k+1} - \sinh u_k)
       + \frac{F_{k+1} - F_k}{\Delta u}\big(\Delta u \sinh u_{k+1}
       - \cosh u_{k+1} + \cosh u_k\big),

   so that a uniform clock window of a source is a difference of
   :math:`w I`.

Reading, for a pencil at :math:`(r, \theta)`:

7. **Cell** (:func:`table_cell`): the branch, the rows and the fractions for
   a bilinear interpolation in :math:`\ln r` and :math:`x`
   (:func:`angular_coordinate` inverts step 1; :func:`bilinear_rows`).
8. **Charge**: the interpolated :math:`Q` times :math:`\sigma_f(r)`.
9. **Time**: the interpolated :math:`F` read at
   :math:`u = \operatorname{asinh}((t - t_f)/w)`, linear between the nodes
   (:func:`profile_at_times`), or averaged over a uniform clock window
   through :math:`I` (:func:`window_average`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ._receiver_first_lookup import MOMENTS
from .phase_functions import HenyeyGreenstein, PhaseFunction, chosen_phase_function
from .receiver import SphereSurface
from .receiver_first import first_entry_profile
from .receiver_first_fold import fold_first_entry

if TYPE_CHECKING:
    from .receiver_first_atlas import FirstEntryAtlasConfig


#: The two branches of the rows: pencils that hit the glass and pencils that miss it.
BRANCHES = ('hit', 'miss')


@dataclass(frozen=True)
class QuadratureRule:
    """Nodes and weights of a quadrature rule.

    Attributes
    ----------
    nodes, weights : (N,) arrays
        :math:`x_k` and :math:`w_k` of :math:`\\sum_k w_k f(x_k)`.
    """
    nodes: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class RowDirection:
    """Angle of an angular row (:func:`row_direction`).

    Attributes
    ----------
    theta : float
        :math:`\\theta`, rad.
    cosine : float
        :math:`\\cos\\theta`, on the side of the glass edge that the branch
        requires.
    """
    theta: float
    cosine: float


@dataclass(frozen=True)
class TimeMap:
    """Time map :math:`t = t_f + w\\sinh u` of a row (:func:`time_map`).

    Attributes
    ----------
    front : float
        :math:`t_f`, ns.
    width : float
        :math:`w`, ns.
    """
    front: float
    width: float


@dataclass(frozen=True)
class AtlasRow:
    """One folded row of the atlas (:func:`atlas_row`).

    Attributes
    ----------
    charge : (2, 10) array
        :math:`Q_{fm}`, dimensionless.
    cdf : (K, 2, 10) array
        :math:`F_{fm}(u_k)`, dimensionless.
    scaled_tail : float
        Largest bound of the light beyond :math:`S_{max}` over
        :math:`\\sigma_f`, dimensionless.
    """
    charge: np.ndarray
    cdf: np.ndarray
    scaled_tail: float


@dataclass(frozen=True)
class TableCell:
    """Cell of a pencil in the atlas (:func:`table_cell`).

    Attributes
    ----------
    branch : str
        ``'hit'`` or ``'miss'``.
    i, j : int
        Radial and angular row of the lower corner.
    radial_fraction, angular_fraction : float
        Fractions towards rows ``i + 1`` and ``j + 1``.
    """
    branch: str
    i: int
    j: int
    radial_fraction: float
    angular_fraction: float



# ---------------------------------------------------------------------------
# Optics and the glass
# ---------------------------------------------------------------------------

def optical_tables(tables: dict) -> dict:
    r"""The optics of the bands as float arrays, checked.

    Parameters
    ----------
    tables : dict
        ``mut``, ``mus`` (:math:`\mu_t > 0`, :math:`0 \le \mu_s \le \mu_t`,
        1/m), ``speed`` (:math:`v > 0`, m/ns), ``s0w``, ``s2w``
        (:math:`s_{f,b} \ge 0`), one value per band; other keys are dropped.

    Returns
    -------
    dict
        The five arrays.

    Example
    -------
    >>> sorted(optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1], s2w=[0.5], n=[1.35])))
    ['mus', 'mut', 's0w', 's2w', 'speed']
    """
    names = ('mut', 'mus', 'speed', 's0w', 's2w')
    result = {name: np.asarray(tables[name], float) for name in names}
    bands = len(result['mut'])
    if any(value.shape != (bands,) or not np.isfinite(value).all() for value in result.values()):
        raise ValueError('matching finite one-dimensional spectral tables required')
    if (not bands or np.any(result['mut'] <= 0) or np.any(result['mus'] < 0)
            or np.any(result['mus'] > result['mut']) or np.any(result['speed'] <= 0)
            or np.any(result['s0w'] < 0) or np.any(result['s2w'] < 0)):
        raise ValueError('invalid optical coefficients or two-field weights')
    return result


def glass_radius(surface: SphereSurface, receiver: int = 0) -> float:
    """Radius of the glass of OM ``receiver``, m.

    Parameters
    ----------
    surface : SphereSurface
        One radius or one per OM.
    receiver : int
        The OM, when there is a radius per OM.

    Returns
    -------
    float

    Example
    -------
    >>> glass_radius(SphereSurface(0.216))
    0.216
    """
    if not isinstance(surface, SphereSurface):
        raise ValueError('SphereSurface required')
    return float(surface.radius_m if surface.radius_m.ndim == 0 else surface.radius_m[receiver])


def checked_radii(radii_m: np.ndarray, radius_m: float) -> np.ndarray:
    """The radial rows as an increasing float array outside the glass.

    Parameters
    ----------
    radii_m : (I,) array
        :math:`r_i`, m; at least two.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    (I,) array

    Example
    -------
    >>> checked_radii([1.0, 2.0], 0.216).tolist()
    [1.0, 2.0]
    """
    radii = np.asarray(radii_m, float)
    if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
            or np.any(np.diff(radii) <= 0) or radii[0] <= radius_m):
        raise ValueError('increasing radii outside the glass required')
    return radii


# ---------------------------------------------------------------------------
# 1-3. Rows: direction, path extent, time grid
# ---------------------------------------------------------------------------

def row_direction(r: float, R: float, branch: str, x: float) -> RowDirection:
    r"""Step 1: the angle :math:`\theta` of the angular row at the coordinate :math:`x`.

    .. math::
        \theta = \arcsin\Big(\frac Rr \sin\frac{\pi x}{2}\Big)\ \text{(hit)},
        \qquad
        \theta = \alpha + \frac Rr \sinh\Big(x\,\operatorname{asinh}
        \frac{r(\pi - \alpha)}{R}\Big)\ \text{(miss)}.

    At the edge of the glass (hit, :math:`x = 1`; miss, :math:`x = 0`) the
    row takes the one-sided limit: the cosine is moved by single floats
    until :func:`lighthit.receiver_first.pencil_geometry` puts it on the side
    of its branch, by the impact parameter :math:`b` in glass radii or by
    the cosine, whichever resolves it (millions of floats of :math:`b` can give
    the same cosine far from the glass, and the converse near it).

    Parameters
    ----------
    r, R : float
        Distance and glass radius (same unit).
    branch : str
        ``'hit'`` or ``'miss'``.
    x : float
        Angular coordinate in [0, 1].

    Returns
    -------
    RowDirection

    Example
    -------
    The last hit row is the edge of the glass, :math:`\theta = \alpha`:

    >>> row = row_direction(r=2.0, R=1.0, branch='hit', x=1.0)
    >>> round(row.theta, 12) == round(float(np.arcsin(0.5)), 12)
    True
    """
    alpha = np.arcsin(R / r)
    if branch == 'hit':
        impact = np.sin(np.pi * x / 2)
        theta = np.arcsin(impact * R / r)
    else:
        theta = alpha + R / r * np.sinh(x * np.arcsinh(r / R * (np.pi - alpha)))
    cosine = float(np.cos(theta))
    if (branch == 'hit' and x == 1.) or (branch == 'miss' and x == 0.):
        # the two one-sided limits stay apart, with the round-off of the
        # normalised geometry of first_entry_profile
        normalized = r / R
        impact = 1. if branch == 'hit' else np.nextafter(1., np.inf)
        cosine = (np.sqrt(max(0., (normalized - impact) * (normalized + impact))) / normalized
                  if impact < normalized else 0.)
        while True:
            hit = cosine > 0 and normalized * np.sqrt((1 - cosine) * (1 + cosine)) <= 1
            if hit == (branch == 'hit'):
                break
            impact = np.nextafter(impact, -np.inf if branch == 'hit' else np.inf)
            # far from the glass many floats of the impact give one cosine,
            # near it the converse: step in whichever resolves the side
            candidate = (np.sqrt(max(0., (normalized - impact) * (normalized + impact))) / normalized
                         if impact < normalized else 0.)
            angular = np.nextafter(cosine, np.inf if branch == 'hit' else -np.inf)
            cosine = max(candidate, angular) if branch == 'hit' else min(candidate, angular)
        theta = float(np.arccos(cosine))
    return RowDirection(theta=theta, cosine=cosine)


def angular_coordinate(r: float, R: float, theta: float, branch: str) -> float:
    r"""Step 7: the coordinate :math:`x` of the angle :math:`\theta`, the inverse of :func:`row_direction`.

    .. math::
        x = \frac2\pi\arcsin\frac{r\sin\theta}{R}\ \text{(hit)},
        \qquad
        x = \frac{\operatorname{asinh}(r(\theta - \alpha)/R)}
                 {\operatorname{asinh}(r(\pi - \alpha)/R)}\ \text{(miss)}.

    Parameters
    ----------
    r, R : float
        Distance and glass radius (same unit).
    theta : float
        Angle, rad.
    branch : str
        ``'hit'`` or ``'miss'``.

    Returns
    -------
    float

    Example
    -------
    >>> row = row_direction(r=3.0, R=0.216, branch='miss', x=0.5)
    >>> round(float(angular_coordinate(r=3.0, R=0.216, theta=row.theta, branch='miss')), 12)
    0.5
    """
    alpha = np.arcsin(R / r)
    if branch == 'hit':
        return 2 / np.pi * np.arcsin(np.clip(r * np.sin(theta) / R, 0., 1.))
    return np.arcsinh(r / R * (theta - alpha)) / np.arcsinh(r / R * (np.pi - alpha))


#: Total path, in units of :math:`r + R`, beyond which the scattering angle of
#: a tail is bounded in :func:`tail_phase_bound`.
TAIL_PATH_RATIO = 2.0


def tail_phase_bound(phase: PhaseFunction, path_ratio: float) -> float:
    r"""Upper bound of :math:`p` for the light of order 1 on a total path :math:`S \ge \kappa\,(r + R)`, 1/sr.

    The photon scatters at :math:`P` and reaches the glass at :math:`Q`, no
    farther than :math:`q \le r + R` from its start :math:`O`. In the triangle
    :math:`OPQ` with :math:`|OP| + |PQ| = S`,

    .. math::
        1 - \cos\chi = \frac{S^2 - q^2}{2\,|OP|\,|PQ|} \ge 2\Big(1 - \frac{1}{\kappa^2}\Big),

    since :math:`|OP|\,|PQ| \le S^2/4`. A long path needs a scattering by a
    large angle, so the forward peak does not enter the tail. For HG the bound
    stays :math:`p_{max}`, which the stored tables were built with.

    Parameters
    ----------
    phase : lighthit.phase_functions.PhaseFunction
    path_ratio : float
        :math:`\kappa`; below 1 the bound is the largest value of :math:`p`.

    Returns
    -------
    float

    Example
    -------
    Fournier-Forand water on a path of two distances, where :math:`\chi > 104^\circ`:

    >>> from lighthit.phase_functions import FournierForand
    >>> phase = FournierForand(particle_index=1.10, size_slope=3.5835)
    >>> phase.extremes().maximum > 1e5, tail_phase_bound(phase, path_ratio=2.0) < 0.01
    (True, True)
    """
    if isinstance(phase, HenyeyGreenstein) or path_ratio <= 1:
        return phase.extremes().maximum
    return float(phase.largest_beyond(2 * (1 - 1 / path_ratio ** 2)))


def miss_path_extent(r: float, R: float, g: float | None = None, *, tables: dict, relative: float,
                     phase_function: PhaseFunction | None = None) -> float:
    r"""Step 2: path extent :math:`S_{max}` of a missing pencil.

    The light beyond :math:`S_{max}` is at most
    :math:`U_f e^{-\mu_{min} S_{max}}`, with
    :math:`U_f = \sum_b s_{f,b}\mu_{s,b}\, 2\pi p_{max}/R`
    (:func:`lighthit.receiver_first_fold.tail_bound`). The charge is at
    least the light of the first scatterings in :math:`[0, (r - R)/2]`: there
    the pencil has not reached the glass, the distance to the centre is
    :math:`D \le 1.5 r`, the glass covers at least :math:`\pi R^2/D^2` of
    the directions, so per collection area :math:`\pi R^2` at least
    :math:`1/(2.25 r^2)`, and the total path is at most :math:`2r - R`:

    .. math::
        L_f = \sum_b s_{f,b}\,\mu_{s,b}\, e^{-\mu_{t,b}(2r - R)}\,
              p_{min}\,\frac{r - R}{4.5\, r^2},
        \qquad p_{min} = \frac{1 - |g|}{4\pi(1 + |g|)^2}\ \text{for HG} .

    Then :math:`S_{max} = \max\big(r,\ \max_f \ln(U_f/(\epsilon L_f))/\mu_{min}\big)`
    keeps the tail below :math:`\epsilon` (``relative``) of the charge. For
    another function than HG :math:`p_{max}` is the bound
    :func:`tail_phase_bound` on paths longer than :math:`2(r + R)`, and
    :math:`S_{max}` is at least that long.

    Parameters
    ----------
    r, R : float
        Distance and glass radius, m.
    g : float
        HG asymmetry, or
    phase_function : lighthit.phase_functions.PhaseFunction
        any phase function.
    tables : dict
        Optics (:func:`optical_tables`).
    relative : float
        :math:`\epsilon`.

    Returns
    -------
    float
        :math:`S_{max}`, m; :math:`r + R` for a medium without scattering.

    Example
    -------
    >>> tables = optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.0]))
    >>> round(float(miss_path_extent(r=3.0, R=0.216, g=0.9, tables=tables, relative=1e-8)), 3)
    338.802
    """
    weights = np.stack((tables['s0w'], tables['s2w']), axis=-1)
    phase = chosen_phase_function(g, phase_function)
    hg = isinstance(phase, HenyeyGreenstein)
    shortest = r if hg else TAIL_PATH_RATIO * (r + R)
    lower = np.sum(weights * tables['mus'][:, None] * np.exp(-tables['mut'][:, None] * (2 * r - R)), axis=0)
    lower *= phase.extremes().minimum * (r - R) / (4.5 * r * r)
    upper = np.sum(weights * tables['mus'][:, None], axis=0) * (2 * np.pi * tail_phase_bound(phase, TAIL_PATH_RATIO) / R)
    used = upper > 0
    if not np.any(used):
        return r + R
    if np.any(lower[used] == 0):
        raise FloatingPointError('Q1 tail lower bound underflows; narrow the atlas range or use logarithmic bounds')
    return max(shortest, np.max(np.log(upper[used] / (relative * lower[used]))) / np.min(tables['mut']))


def time_map(r: float, R: float, theta: float, g: float, speed_max: float) -> TimeMap:
    r"""Step 3: the time map :math:`t = t_f + w\sinh u` of a row.

    .. math::
        t_f = \frac{r - R}{v_{max}}, \qquad
        w = \frac{1}{v_{max}}\Big(R + \frac r2\,|\sin\theta|\,\frac{1 - |g|}{1 + |g|}
            + \frac r4\,(1 - \cos\theta)\Big),

    the formula of :func:`lighthit._receiver_first_lookup.path_width` (its
    terms are explained there), here in numpy.

    Parameters
    ----------
    r, R : float
        Distance and glass radius, m.
    theta : float
        Angle of the row, rad.
    g : float
        HG asymmetry.
    speed_max : float
        :math:`v_{max}`, fastest group speed, m/ns.

    Returns
    -------
    TimeMap

    Example
    -------
    >>> time_axis = time_map(r=3.0, R=0.216, theta=np.pi, g=0.9, speed_max=0.22)
    >>> round(float(time_axis.front), 4), round(float(time_axis.width), 4)
    (12.6545, 7.8)
    """
    front = (r - R) / speed_max
    hg_width = (1 - abs(g)) / (1 + abs(g))
    width = (R + .5 * r * abs(np.sin(theta)) * hg_width + .25 * r * (1 - np.cos(theta))) / speed_max
    return TimeMap(front=front, width=width)


def shared_time_extent(extent_m: float, R: float, tables: dict) -> float:
    r"""Step 3: the :math:`u_{max}` that covers the path :math:`S_{max}` at the slowest speed in every row.

    Every row has :math:`w \ge R/v_{max}` and the light of path :math:`S`
    arrives by :math:`S/v_{min}`, so

    .. math:: u_{max} = \operatorname{asinh}\frac{S_{max}\, v_{max}}{v_{min}\, R} .

    Parameters
    ----------
    extent_m : float
        Largest :math:`S_{max}` of the rows, m.
    R : float
        Glass radius, m.
    tables : dict
        Optics (:func:`optical_tables`).

    Returns
    -------
    float

    Example
    -------
    >>> tables = optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.0]))
    >>> round(shared_time_extent(extent_m=100.0, R=0.216, tables=tables), 4)
    6.8308
    """
    return float(np.arcsinh(extent_m / np.min(tables['speed']) * np.max(tables['speed']) / R))


# ---------------------------------------------------------------------------
# 4-6. Folded rows, the scale and the primitive
# ---------------------------------------------------------------------------

def spectral_scale(r: float, R: float, tables: dict) -> np.ndarray:
    r"""Step 5: :math:`\sigma_f(r) = \sum_b s_{f,b}\,\mu_{s,b}\, e^{-\mu_{t,b}(r - R)}/r` of both fields.

    The charge of a pencil falls with the attenuation to the glass and as
    :math:`1/r` (the solid angle of the glass, integrated along the pencil);
    the tables store the charge over this scale.

    Parameters
    ----------
    r, R : float
        Distance and glass radius, m.
    tables : dict
        Optics (:func:`optical_tables`).

    Returns
    -------
    (2,) array
        :math:`\sigma_0, \sigma_2`, 1/m\ :sup:`2`.

    Example
    -------
    >>> tables = optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]))
    >>> spectral_scale(r=3.0, R=0.216, tables=tables).round(9).tolist()
    [0.005046626, 0.002523313]
    """
    weights = np.stack((tables['s0w'], tables['s2w']), axis=-1)
    return np.sum(weights * tables['mus'][:, None] * np.exp(-tables['mut'][:, None] * (r - R)), axis=0) / r


def atlas_row(surface: SphereSurface, *, r: float, branch: str, x: float, g: float | None = None,
              tables: dict, config: FirstEntryAtlasConfig, u_grid: np.ndarray, receiver: int = 0,
              phase_function: PhaseFunction | None = None) -> AtlasRow:
    r"""Steps 1-5 of one row: the profile to :math:`S_{max}`, folded at the times :math:`t_k`, over :math:`\sigma_f(r)`.

    Parameters
    ----------
    surface : SphereSurface
        The glass.
    r : float
        Distance of the row, m.
    branch : str
        ``'hit'`` or ``'miss'``.
    x : float
        Angular coordinate of the row.
    g : float
        HG asymmetry, or
    phase_function : lighthit.phase_functions.PhaseFunction
        any phase function.
    tables : dict
        Optics (:func:`optical_tables`).
    config : FirstEntryAtlasConfig
        Resolution.
    u_grid : (K,) array
        :math:`u_k`.
    receiver : int
        OM whose radius is used.

    Returns
    -------
    AtlasRow

    Example
    -------
    The last node of the cumulative charge is the charge:

    >>> tables = optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.0]))
    >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
    >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
    >>> row = atlas_row(SphereSurface(0.216), r=3.0, branch='miss', x=0.5, g=0.9, tables=tables,
    ...     config=config, u_grid=np.linspace(0.0, 9.0, 9))
    >>> bool(np.isclose(row.cdf[-1, 0, 0], row.charge[0, 0], rtol=1e-6))
    True
    """
    R = glass_radius(surface, receiver)
    phase = chosen_phase_function(g, phase_function)
    weights = np.stack((tables['s0w'], tables['s2w']), axis=-1)
    scale = spectral_scale(r, R, tables)

    # 1. the direction of the row
    direction = row_direction(r=r, R=R, branch=branch, x=x)

    # 2. the path extent
    if branch == 'hit':
        extent = np.nextafter(R * np.sqrt((r / R - 1) * (r / R + 1)), np.inf)
    else:
        extent = miss_path_extent(r=r, R=R, phase_function=phase, tables=tables, relative=config.tail_relative_bound)

    # 3. the time grid t_k = t_f + w sinh(u_k)
    time_axis = time_map(r=r, R=R, theta=direction.theta, g=phase.mean_cosine, speed_max=float(np.max(tables['speed'])))
    time = time_axis.front + time_axis.width * np.sinh(u_grid)

    # 4. the profile and its fold at t_k
    profile = first_entry_profile(surface, distance_m=r, direction_cosine=direction.cosine,
                                  phase_function=phase,
                                  receiver=receiver, max_path_m=extent, path_nodes=config.path_nodes,
                                  path_order=config.path_order, scatter_order=config.scatter_order)
    folded = fold_first_entry(profile, extinction_per_m=tables['mut'], scattering_per_m=tables['mus'],
                              speed_m_per_ns=tables['speed'], spectral_weights=weights, time_edges_ns=time,
                              quadrature_order=config.spectral_order)

    # 5. over the scale of the row radius
    safe = np.where(scale > 0, scale, 1.)
    return AtlasRow(charge=folded.charge / safe[:, None], cdf=folded.cumulative / safe[None, :, None],
                    scaled_tail=float(np.max(folded.tail_bound / safe)))


def time_primitive(cdf: np.ndarray, u_max: float) -> np.ndarray:
    r"""Step 6: :math:`I_k = \int_0^{u_k} F(u)\cosh u\,du` of profiles linear in :math:`u` on every panel.

    .. math::
        I_{k+1} - I_k = F_k(\sinh u_{k+1} - \sinh u_k)
        + \frac{F_{k+1} - F_k}{\Delta u}\big(\Delta u \sinh u_{k+1}
        - \cosh u_{k+1} + \cosh u_k\big),

    the integral of :math:`(F_k + (F_{k+1} - F_k)(u - u_k)/\Delta u)\cosh u`
    over the panel. A table is processed one radius at a time.

    Parameters
    ----------
    cdf : (I, J, K, 2, 10) array
        :math:`F` on the grid :math:`u_k = k\,u_{max}/(K - 1)`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    (I, J, K, 2, 10) array
        :math:`I_k`, with :math:`I_0 = 0`.

    Example
    -------
    A constant profile has :math:`I = F\sinh u`:

    >>> cdf = np.ones((1, 1, 5, 2, 10))
    >>> primitive = time_primitive(cdf, u_max=2.0)
    >>> bool(np.allclose(primitive[0, 0, :, 0, 0], np.sinh(np.linspace(0.0, 2.0, 5))))
    True
    """
    u = np.linspace(0., u_max, cdf.shape[2])
    du = np.diff(u)
    result = np.zeros_like(cdf)
    for i in range(len(cdf)):
        slope = np.diff(cdf[i], axis=1) / du[None, :, None, None]
        increment = cdf[i, :, :-1] * np.diff(np.sinh(u))[None, :, None, None]
        increment += slope * (du * np.sinh(u[1:]) - np.diff(np.cosh(u)))[None, :, None, None]
        result[i, :, 1:] = np.cumsum(increment, axis=1)
    return result


# ---------------------------------------------------------------------------
# 7-9. Reading one pencil
# ---------------------------------------------------------------------------

def table_cell(radii_m: np.ndarray, R: float, r: float, theta: float, angular_rows: dict) -> TableCell:
    r"""Step 7: branch, lower corner and fractions of the pencil at :math:`(r, \theta)`.

    Bilinear in :math:`\ln r` and in :math:`x` (:func:`angular_coordinate`,
    clipped to [0, 1]).

    Parameters
    ----------
    radii_m : (I,) array
        :math:`r_i`, m.
    R : float
        Glass radius, m.
    r, theta : float
        The pencil, m and rad.
    angular_rows : dict
        Number of angular rows of ``'hit'`` and ``'miss'``.

    Returns
    -------
    TableCell

    Example
    -------
    >>> cell = table_cell(radii_m=np.array([2.0, 4.0]), R=0.216, r=2.0 * np.sqrt(2.0), theta=0.0,
    ...     angular_rows=dict(hit=9, miss=33))
    >>> cell.branch, cell.i, cell.j, round(float(cell.radial_fraction), 12)
    ('hit', 0, 0, 0.5)
    """
    alpha = np.arcsin(R / r)
    branch = 'hit' if theta <= alpha else 'miss'
    coordinate = np.clip(angular_coordinate(r=r, R=R, theta=theta, branch=branch), 0., 1.)
    rows = angular_rows[branch]
    position = coordinate * (rows - 1)
    j = min(int(position), rows - 2)
    log_radii = np.log(radii_m)
    i = np.clip(np.searchsorted(log_radii, np.log(r)) - 1, 0, len(log_radii) - 2)
    radial_fraction = (np.log(r) - log_radii[i]) / (log_radii[i + 1] - log_radii[i])
    return TableCell(branch=branch, i=int(i), j=j, radial_fraction=radial_fraction,
                     angular_fraction=position - j)


def bilinear_rows(table: np.ndarray, cell: TableCell) -> np.ndarray:
    """Step 7: the table at the pencil, bilinear over the four corners of its cell.

    The numpy form of :func:`lighthit._receiver_first_lookup.bilinear` for
    whole rows, in the same order of operations.

    Parameters
    ----------
    table : (I, J, ...) array
        Radial rows first, angular rows second.
    cell : TableCell
        The cell.

    Returns
    -------
    array of the shape of ``table[0, 0]``

    Example
    -------
    >>> table = np.arange(8.0).reshape(2, 2, 2)
    >>> cell = TableCell(branch='hit', i=0, j=0, radial_fraction=0.5, angular_fraction=0.25)
    >>> bilinear_rows(table, cell).tolist()
    [2.5, 3.5]
    """
    i = cell.i
    j = cell.j
    radial = cell.radial_fraction
    angular = cell.angular_fraction
    return ((1 - radial) * ((1 - angular) * table[i, j] + angular * table[i, j + 1])
            + radial * ((1 - angular) * table[i + 1, j] + angular * table[i + 1, j + 1]))


def profile_at_times(row: np.ndarray, times: np.ndarray, time_axis: TimeMap, u_max: float) -> np.ndarray:
    r"""Step 9: the profile :math:`F` at the times, linear in :math:`u = \operatorname{asinh}((t - t_f)/w)`.

    :math:`F = 0` before :math:`t_f` and :math:`F(u_{max})` after the grid.

    Parameters
    ----------
    row : (K, 2, 10) array
        :math:`F(u_k)`.
    times : (T,) array
        Times after the emission, ns.
    time_axis : TimeMap
        :math:`t_f, w`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    (T, 2, 10) array

    Example
    -------
    >>> row = np.linspace(0.0, 1.0, 3)[:, None, None] * np.ones((3, 2, 10))
    >>> values = profile_at_times(row=row, times=np.array([0.0, 10.0 + np.sinh(1.0)]),
    ...     time_axis=TimeMap(front=10.0, width=1.0), u_max=2.0)
    >>> values[:, 0, 0].round(12).tolist()
    [0.0, 0.5]
    """
    nodes = len(row)
    step = u_max / (nodes - 1)
    u = np.arcsinh(np.maximum(0., times - time_axis.front) / time_axis.width)
    position = np.minimum(u, u_max) / step
    node = np.minimum(position.astype(int), nodes - 2)
    fraction = position - node
    return (1 - fraction[:, None, None]) * row[node] + fraction[:, None, None] * row[node + 1]


def window_average(row: np.ndarray, prefix: np.ndarray, times: np.ndarray, window_ns: float, time_axis: TimeMap,
                   u_max: float) -> np.ndarray:
    r"""Step 9: the profile averaged over a uniform clock window, :math:`(P(t + \Delta/2) - P(t - \Delta/2))/\Delta`.

    :math:`P(t) = \int_{t_f}^t F\,dt' = w\int_0^{u} F\cosh u'\,du'`: the
    stored :math:`I` at the node below, the panel from the node to
    :math:`u` (module docstring, step 6, with the upper end :math:`U`), and
    :math:`F(u_{max})(\sinh u - \sinh u_{max})` beyond the grid.

    Parameters
    ----------
    row, prefix : (K, 2, 10) arrays
        :math:`F(u_k)` and :math:`I(u_k)` of the pencil.
    times : (T,) array
        Times after the emission, ns.
    window_ns : float
        :math:`\Delta > 0`, ns.
    time_axis : TimeMap
        :math:`t_f, w`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    (T, 2, 10) array

    Example
    -------
    A constant profile from :math:`t_f` on: a window that ends at
    :math:`t_f` sees nothing, one after it all:

    >>> row = np.ones((3, 2, 10))
    >>> prefix = np.sinh(np.linspace(0.0, 2.0, 3))[:, None, None] * row
    >>> values = window_average(row=row, prefix=prefix, times=np.array([9.5, 20.0]), window_ns=1.0,
    ...     time_axis=TimeMap(front=10.0, width=1.0), u_max=2.0)
    >>> values[:, 0, 0].round(12).tolist()
    [0.0, 1.0]
    """
    nodes = len(row)
    step = u_max / (nodes - 1)

    def primitive(values: np.ndarray) -> np.ndarray:
        """Primitive of the profile from :math:`t_f` to ``values`` (step 9)."""
        u = np.arcsinh(np.maximum(0., values - time_axis.front) / time_axis.width)
        clipped = np.minimum(u, u_max)
        node = np.minimum((clipped / step).astype(int), nodes - 2)
        lower = node * step
        slope = (row[node + 1] - row[node]) / step
        answer = prefix[node] + row[node] * (np.sinh(clipped) - np.sinh(lower))[:, None, None]
        answer += slope * ((clipped - lower) * np.sinh(clipped) - np.cosh(clipped) + np.cosh(lower))[:, None, None]
        answer += row[-1] * (np.sinh(u) - np.sinh(clipped))[:, None, None]
        return time_axis.width * answer

    return (primitive(times + window_ns / 2) - primitive(times - window_ns / 2)) / window_ns

