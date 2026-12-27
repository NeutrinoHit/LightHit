r"""The order-1 table of the glass over the distance and the angle of a pencil, folded over the spectrum.

Why
---
Order 1 of a pencil of light at an OM depends on the distance :math:`r` of
the pencil start from the OM centre, its angle :math:`\theta` to the
direction of the OM, the water and the spectrum. One row of the glass
profile and its fold take milliseconds; an event has millions of pencil
groups. The atlas stores the folded rows once, on a grid of :math:`r` and
:math:`\theta`, and an event reads them: in the synthetic water one row takes
3.9 ms, the lookup of one group with 80 time bins 6.8 us
(``python scripts/order1_tables.py``, section 1, 2026-12-12).

Notation
--------
=========================  ===================================================  ==================
symbol                     name in the code                                     unit
=========================  ===================================================  ==================
:math:`r_i`                ``radii_m[i]``, radial rows,                         m
                           logarithmic in practice
:math:`R`                  ``radius_m``, glass radius                           m
:math:`x_j`                angular row ``j`` of a branch,                       1
                           :math:`j/(J - 1)`
:math:`u_k`                time node :math:`k\,u_{max}/(K-1)`                   1
:math:`u_{max}`            ``metadata['time_u_max']``                           1
:math:`t_f`                :math:`(r - R)/v_{max}`, earliest                    ns
                           arrival of a row
:math:`w`                  time scale of the sinh grid,                         ns
                           :func:`lighthit.receiver_first_rows.time_map`
:math:`f,\ m`              Cherenkov field (0, 2) and arrival                   1
                           moment (10), see below
:math:`Q_{fm}`             ``*_charge[i, j, f, m]``                             1
:math:`F_{fm}(u_k)`        ``*_cdf[i, j, k, f, m]``                             1
:math:`I_{fm}(u_k)`        ``*_integral[i, j, k, f, m]``                        1
:math:`\sigma_f(r)`        :func:`lighthit.receiver_first_rows.spectral_scale`  1/m\ :sup:`2`
=========================  ===================================================  ==================

Indices. The field :math:`f \in \{0, 2\}` labels the two Cherenkov fields
whose weights in a band are ``s0w`` and ``s2w`` of the optics. The moment
:math:`m` runs over the ten powers :math:`d_x^i d_z^j`, :math:`i + j \le 3`,
of the components of the arrival direction, in the order of
:data:`lighthit.receiver_first.MOMENT_POWERS`.

Optics. The optics of the bands (the dict keys are the names of this
module; the formulas call them :math:`\mu_t`, :math:`\mu_s`) travel as a dict
(:func:`lighthit.receiver_first_rows.optical_tables`) with the keys ``mut``
(total attenuation :math:`\mu_t`, 1/m), ``mus`` (scattering coefficient
:math:`\mu_s`, 1/m), ``speed`` (group speed, m/ns), ``s0w`` and ``s2w``
(weights of the fields 0 and 2); one entry per band.

``*`` is ``hit`` (pencils whose line enters the glass, ``hit_nodes`` rows)
or ``miss`` (``miss_nodes`` rows). A pencil at :math:`(r, \theta)` is on the
hit branch when :math:`\theta \le \alpha = \arcsin(R/r)` (its line meets
the sphere of the glass), else on the miss branch; its angular coordinate
:math:`x \in [0, 1]` is :func:`lighthit.receiver_first_rows.angular_coordinate`
of :math:`(r, R, \theta)` on that branch, and the rows :math:`x_j` are
spaced evenly. The sinh grid :math:`t_k = t_f + w\sinh u_k` has the first
arrival :math:`t_f` and the width :math:`w` of
:func:`lighthit.receiver_first_rows.time_map`. The tables hold the charge, the cumulative
charge at the times :math:`t_k = t_f + w\sinh u_k` and its time primitive,
per photon of each field and per moment, divided by :math:`\sigma_f` at the
row radius; the steps and formulas of a row are in
:mod:`lighthit.receiver_first_rows`.

The scale of the radius is, with the band weight :math:`s_{f,b}` of the
field (``s0w``, ``s2w``), :math:`\mu_{s,b}` and :math:`\mu_{t,b}` of the band
:math:`b`,

.. math:: \sigma_f(r) = \frac1r\sum_b s_{f,b}\,\mu_{s,b}\,e^{-\mu_{t,b}(r - R)},
   \qquad [\sigma_f] = 1/\mathrm{m}^2 .

It carries the attenuation of the light on its way to the glass and the
factor :math:`1/r` of the solid angle of the glass, the two factors that
make the charge vary over many decades in :math:`r`; what is left in the
stored rows changes slowly in :math:`\ln r`, which is why the bilinear
reading in :math:`(\ln r, x)` is accurate on a coarse grid.

Method
------
Building (:meth:`FirstEntryAtlas.build`; steps B1-B3):

B1. **Optics and radii**: the bands as arrays
   (:func:`lighthit.receiver_first_rows.optical_tables`); radii outside the
   glass, increasing.
B2. **Common time grid**: :math:`u_{max}` from the longest path extent
   :math:`S_{max}` of a missing pencil at any radius
   (:func:`lighthit.receiver_first_rows.miss_path_extent`,
   :func:`lighthit.receiver_first_rows.shared_time_extent`). Every row has
   :math:`w \ge R/v_{max}` and the light of path :math:`S` arrives by
   :math:`S/v_{min}`, so the grid :math:`t = t_f + w\sinh u` covers it up to

   .. math:: u_{max} = \operatorname{asinh}\frac{S_{max}\,v_{max}}{v_{min}\,R},

   with :math:`v_{min}, v_{max}` the slowest and the fastest group speed
   of the bands.
B3. **Rows**: :func:`lighthit.receiver_first_rows.atlas_row` for every
   radius and angular row of both branches, then the time primitive
   (:func:`lighthit.receiver_first_rows.time_primitive`).

Reading (the steps 1-6 of :mod:`lighthit.receiver_first_rows` are the
steps of one row; the reading steps are numbered 7-9 after them, and the
build steps above are numbered B1-B3 so that no number names two steps):

7. **Cell**: the branch (hit or miss) and the four neighbouring rows in
   :math:`(\ln r, x)` of a pencil at :math:`(r, \theta)`
   (:func:`lighthit.receiver_first_rows.table_cell`).
8. **Charge**: :math:`Q = \sigma_f(r)\,Q_{fm}(\ln r, x(\theta))`, bilinear in
   the four rows.
9. **Cumulative charge** at the time :math:`t`: :math:`F = \sigma_f(r)\,
   F_{fm}(u(t))`, linear in :math:`u`, with :math:`u(t)` from
   :func:`lighthit.receiver_first_rows.time_map`; for a uniform clock window
   the average of :math:`F` over the window, from the primitive
   :math:`I_{fm}`.

For a group :math:`g` of pencils at :math:`(r_g, \theta_g)` with the clock
:math:`\tau_g` the compiled reading sums

.. math:: Q = \sum_g \sum_{f,m} M_{gfm}\,\sigma_f(r_g)\,Q_{fm}(\ln r_g, x(\theta_g)),

with the moments :math:`M_{gfm}` of the group, and for every time bin
:math:`[t_e, t_{e+1}]` the same sum with
:math:`\sigma_f(r_g)\,[F_{fm}(u(t_{e+1} - \tau_g)) - F_{fm}(u(t_e - \tau_g))]`
in place of :math:`\sigma_f(r_g)\,Q_{fm}`.

:meth:`FirstEntryAtlas.moments` reads one pencil in numpy
(bilinear in :math:`\ln r` and :math:`x`, linear in :math:`u`);
:meth:`FirstEntryAtlas.sum_groups` reads the groups of one OM with the
compiled :func:`lighthit._receiver_first_lookup.sum_groups`, from a
time-contiguous copy of the profiles; :meth:`FirstEntryAtlas.pencil_groups`
forms the groups (:func:`lighthit._receiver_first_groups.pencil_groups`).

Error of the interpolation: measured against direct rows in the synthetic
water by ``python scripts/order1_tables.py`` (section 2, numbers in
:class:`FirstEntryAtlasConfig`). The light beyond the path extent of a row
is at most ``maximum_scaled_tail_bound`` of the metadata (times
:math:`\sigma_f`).

Grouping (:meth:`FirstEntryAtlas.pencil_groups`; steps G1-G4, numbered
apart from the steps above because the grouping is a separate part of the
reading):

G1. **Inputs**: the OM centre and axis, the pencils and the settings are
    checked.
G2. **Shape and range**: the shape of the pencils, the width rule of the
    groups and the radial range of the tables.
G3. **Groups**: pencils in the same cell of :math:`(\ln r,` clock,
    :math:`\theta)` form one group; a group whose angular variance exceeds
    ``covariance_tolerance`` :math:`(\theta^2 + (R/r)^2)` is spread by the
    Gauss-Hermite rule (:func:`normal_rule`) or, with ``radial_only``, by the
    two-angle screening rule; when that rule fails, the cubature is used.
G4. **Counts**: groups, pencils and width nodes, for the metadata of the
    route.

Files: one ``.npy`` per array (memory-mapped on reading) and
``manifest.json`` with the settings, the optics and the SHA-256
``contract_sha256`` of the manifest. :meth:`FirstEntryAtlas.build_parallel`
builds radial jobs in worker processes (:mod:`lighthit._table_checkpoint`);
a finished job is reused only when its builder fingerprint
(:func:`builder_fingerprint`) is the same. The method in full:
``docs/order1-tables.md``.
"""
from __future__ import annotations

import hashlib
import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from . import _memory
from ._portable import same_values
from ._prompt_numba import pencil_shape
from ._receiver_angle_cells import build_theta_bit_lut, build_theta_thresholds
from ._receiver_first_groups import (CellGrid, GroupSource, OMPose, ParentPixels, RadialRange, SharedEmission,
                                     WidthRule, pencil_groups, source_pencils)
from ._receiver_first_lookup import sum_groups, time_cdf_rows
from ._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, inverse_angle_rule
from ._table_checkpoint import JoinedArrays, radial_blocks, run_blocks, source_fingerprint
from .phase_functions import (HenyeyGreenstein, PhaseFunction, chosen_phase_function, phase_from_options, phase_record,
                              same_phase_function)
from .prompt import thread_count
from .receiver import SphereSurface
from .receiver_time import quadratic_rule
from .receiver_first_rows import (BRANCHES, MOMENTS, QuadratureRule, atlas_row, bilinear_rows, checked_radii,
                                  glass_radius, miss_path_extent, optical_tables, profile_at_times, row_direction,
                                  shared_time_extent, spectral_scale, table_cell, tail_phase_bound, time_map,
                                  time_primitive, window_average)

if TYPE_CHECKING:
    from ._receiver_first_groups import PencilGroups
    from ._receiver_first_lookup import GroupCells
    from .prompt import PromptConfig

#: Schema of the manifest of an atlas.
SCHEMA = 'lighthit/first-entry-q1-atlas/1'

#: Arrays of an atlas, one ``.npy`` file each.
ARRAY_NAMES = ('radii_m', 'hit_charge', 'hit_cdf', 'hit_integral', 'miss_charge', 'miss_cdf', 'miss_integral')

#: Serialises the copies of :meth:`FirstEntryAtlas._time_layout` between threads.
_TIME_LAYOUT_LOCK = Lock()


@dataclass(frozen=True)
class FirstEntryAtlasConfig:
    """Resolution of the atlas.

    The defaults, in the synthetic water at radii a factor :math:`e^{0.05}`
    apart, read a pencil halfway between the rows within 1.8e-3 of its
    charge (hit) and, on the miss branch, within 2.2e-3 except in the first
    cell next to the edge of the glass, where the error is 1.6e-2; that one
    comes from the angular interpolation (1.5e-2 already at a radial row).
    The same holds for the L1 norm of 1 ns bins. Measured against the
    direct profile in six cells of each branch
    (``python scripts/order1_tables.py``, section 2).

    Attributes
    ----------
    hit_nodes : int
        Angular rows of the hit branch.
    miss_nodes : int
        Angular rows of the miss branch.
    time_nodes : int
        Nodes :math:`u_k` of the time grid.
    path_nodes, path_order, scatter_order : int
        Resolution of every profile
        (:func:`lighthit.receiver_first.first_entry_profile`, where their
        convergence is measured). The glass bundle builds with
        ``path_nodes=256``; 128 against 256 changes the charge of a row by
        at most 1.3e-6 (``python scripts/order1_tables.py``, section 3).
    spectral_order : int
        Gauss-Legendre nodes per path interval of the fold
        (:func:`lighthit.receiver_first_fold.fold_first_entry`, where 16
        against 8 is measured).
    tail_relative_bound : float
        Largest light beyond :math:`S_{max}` of a missing pencil, relative
        to a lower bound of its charge (step 2 of
        :mod:`lighthit.receiver_first_rows`, a step of one row); it sets :math:`S_{max}`,
        so it costs only path nodes, and 1e-8 is far below every other
        error of order 1.
    """
    hit_nodes: int = 33
    miss_nodes: int = 97
    time_nodes: int = 257
    path_nodes: int = 128
    path_order: int = 8
    scatter_order: int = 16
    spectral_order: int = 8
    tail_relative_bound: float = 1e-8

    def __post_init__(self):
        for name, value in asdict(self).items():
            if name == 'tail_relative_bound':
                continue
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f'{name} must be an integer >=2')
        if not np.isfinite(self.tail_relative_bound) or not 0 < self.tail_relative_bound < 1:
            raise ValueError('tail_relative_bound must be in (0,1)')


@dataclass(frozen=True)
class AtlasMoments:
    """Charge and cumulative charge of one pencil (:meth:`FirstEntryAtlas.moments`).

    Attributes
    ----------
    charge : (2, 10) array
        Charge per field and moment, per photon of the field, 1/m\\ :sup:`2`
        before the collection area.
    cdf : (T, 2, 10) array
        Charge arrived by every time edge, per photon of the field,
        1/m\\ :sup:`2` before the collection area; with a clock window, its
        average over :math:`[t - \\text{window}, t]`.
    """
    charge: np.ndarray
    cdf: np.ndarray


@dataclass(frozen=True)
class GroupResponse:
    """Charge and time bins of the pencil groups of one OM (:meth:`FirstEntryAtlas.sum_groups`).

    Attributes
    ----------
    charge : float
        Charge, 1/m\\ :sup:`2` per photon, before the collection area.
    bins : (E - 1,) array
        Charge per time bin, same unit.
    guard_refinements : int
        Groups whose quadratic time panels failed their bound and were read
        exactly.
    contiguous_time : bool
        Whether the time-contiguous copy of the profiles was read.
    """
    charge: float
    bins: np.ndarray
    guard_refinements: int
    contiguous_time: bool


@dataclass(frozen=True)
class PencilGrouping:
    """The groups of the pencils at one OM and their counts (:meth:`FirstEntryAtlas.pencil_groups`).

    Attributes
    ----------
    groups : lighthit._receiver_first_groups.PencilGroups
        The groups.
    metadata : dict
        Counts of groups, pencils and width nodes, written into the
        numerics of the route.
    """
    groups: PencilGroups
    metadata: dict


@dataclass(frozen=True)
class ThetaCells:
    """Tables of the logarithmic angle cells (:func:`theta_cells`).

    Attributes
    ----------
    thresholds : array
        Smallest angle of every cell
        (:func:`lighthit._receiver_angle_cells.build_theta_thresholds`).
    lut : array
        First threshold of every bucket of float bits
        (:func:`lighthit._receiver_angle_cells.build_theta_bit_lut`).
    first : int
        Bucket of the lowest angle.
    """
    thresholds: np.ndarray
    lut: np.ndarray
    first: int


# ---------------------------------------------------------------------------
# Settings shared with the grouping
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def normal_rule(order: int) -> QuadratureRule:
    r"""Gauss-Hermite rule of the standard normal: :math:`\langle f\rangle \approx \sum_k w_k f(x_k)`.

    From the physicists' rule :math:`(y_k, h_k)` of the weight
    :math:`e^{-y^2}`: :math:`x_k = \sqrt2\,y_k`, :math:`w_k = h_k/\sqrt\pi`.
    It integrates the width of a wide pencil group
    (:func:`lighthit._receiver_first_groups.pencil_groups`).

    Parameters
    ----------
    order : int
        Number of nodes.

    Returns
    -------
    QuadratureRule
        Nodes :math:`x_k` and weights :math:`w_k`; the weights add to 1.

    Example
    -------
    >>> rule = normal_rule(3)
    >>> rule.nodes.round(6).tolist(), round(float(rule.weights @ rule.nodes**2), 12)
    ([-1.732051, 0.0, 1.732051], 1.0)
    """
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    return QuadratureRule(nodes=nodes * np.sqrt(2.), weights=weights / np.sqrt(np.pi))


@lru_cache(maxsize=8)
def theta_cells(theta_min_rad: float, q: float) -> ThetaCells:
    r"""Tables of the angle cells of relative width ``q`` above ``theta_min_rad``.

    :math:`N = 2 + \lfloor\ln(\pi/\theta_{min})/\ln(1 + q)\rfloor` cells up to
    :math:`\pi` (:mod:`lighthit._receiver_angle_cells`). The first cell
    holds the angles below :math:`\theta_{min}`, starting at 0, and has no
    threshold; ``thresholds`` holds the smallest angle of each of the other
    :math:`N - 1` cells.

    Parameters
    ----------
    theta_min_rad : float
        :math:`\theta_{min}`, rad (``merge_theta_min``).
    q : float
        Relative width of a cell (``merge_theta_ratio``).

    Returns
    -------
    ThetaCells

    Example
    -------
    :math:`\ln(\pi/0.002) = 7.359`, :math:`\ln 1.08 = 0.07696`, so
    :math:`N = 2 + \lfloor 95.6\rfloor = 97` cells and 96 thresholds:

    >>> cells = theta_cells(2e-3, 0.08)
    >>> len(cells.thresholds)
    96
    """
    log_ratio = math.log1p(q)
    bins = 2 + int(math.log(math.pi / theta_min_rad) / log_ratio)
    thresholds = build_theta_thresholds(theta_min_rad, log_ratio, bins)
    lut, first = build_theta_bit_lut(theta_min_rad, thresholds)
    return ThetaCells(thresholds=thresholds, lut=lut, first=first)


def _checked_time_edges(time_edges_ns: np.ndarray) -> np.ndarray:
    """Time edges as a float array: none, or at least two finite increasing values.

    Example
    -------
    >>> _checked_time_edges([0.0, 1.0, 2.5]).tolist(), _checked_time_edges(()).tolist()
    ([0.0, 1.0, 2.5], [])
    """
    edges = np.asarray(time_edges_ns, float)
    if edges.ndim != 1 or not np.isfinite(edges).all():
        raise ValueError('finite increasing time edges, or none, required')
    if len(edges) and (len(edges) < 2 or np.any(np.diff(edges) <= 0)):
        raise ValueError('finite increasing time edges, or none, required')
    return edges


#: A unit vector is accepted when its length differs from 1 by at most this.
#: Normalising a vector in double precision leaves an error of a few
#: eps = 2.2e-16; 1e-12 is about 4.5e3 eps, a margin for callers that
#: normalise in several steps or read the axis from a text file with 12 or
#: more digits. It is a threshold for refusing a vector that is not a
#: direction, not an accuracy.
UNIT_VECTOR_TOLERANCE = 1e-12

#: Start of the error text of :func:`lighthit._receiver_first_groups.pencil_groups`
#: when the two-angle screening rule fails on a group; the grouping then falls
#: back to the cubature (:meth:`FirstEntryAtlas.pencil_groups`).
RADIAL_RULE_FAILURE = 'finite radial quadrature'

#: Light that arrives this much after the end of the time bins, ns, shares one clock
#: cell. The groups place it by the path to the centre of the OM; the glass is met
#: up to R n/c = 1 ns earlier, and a clock cell is 0.5 ns wide.
LATE_MARGIN_NS = 10.0


def _checked_om(receiver: np.ndarray, look: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The OM centre and its unit axis as float arrays of shape (3,), or ``ValueError``.

    Example
    -------
    >>> centre, axis = _checked_om([1, 0, 2.5], [0, 0, 1])
    >>> centre.tolist(), axis.tolist()
    ([1.0, 0.0, 2.5], [0.0, 0.0, 1.0])
    """
    receiver = np.asarray(receiver, float)
    look = np.asarray(look, float)
    if (receiver.shape != (3,) or look.shape != (3,) or not math.isfinite(receiver.sum())
            or not math.isfinite(look.sum())
            or not abs(math.sqrt(float(look @ look)) - 1.) <= UNIT_VECTOR_TOLERANCE):
        raise ValueError('one finite receiver and unit propagation look required')
    return receiver, look


def _cubic_acceptance(polynomial: np.ndarray) -> np.ndarray:
    r"""Coefficients :math:`a_0 \ldots a_3` of the acceptance, padded with zeros to four.

    Example
    -------
    >>> _cubic_acceptance([1.0, 0.5]).tolist()
    [1.0, 0.5, 0.0, 0.0]
    """
    polynomial = np.asarray(polynomial, float)
    if polynomial.ndim != 1 or not 1 <= len(polynomial) <= 4 or not math.isfinite(polynomial.sum()):
        raise ValueError('finite cubic acceptance required')
    return np.concatenate((polynomial, np.zeros(4 - len(polynomial))))


def _check_covariance_rule(order: int, tolerance: float) -> None:
    """Refuse a Gauss-Hermite order that is not a positive integer or a negative tolerance."""
    if (isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer))
            or order < 1 or not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError('positive covariance quadrature order and nonnegative tolerance required')


def _pencil_shape(pencils: dict):
    """Shape of the pencils for the grouping, computed once and kept in ``pencils['_first_entry_shape']``."""
    shape = pencils.get('_first_entry_shape')
    if shape is None:
        shape = pencil_shape(pencils['direction'], pencils['major'], pencils['pos_cov'])
        pencils['_first_entry_shape'] = shape
    return shape


def _width_rule(*, radial_only: bool, covariance_order: int, covariance_tolerance: float) -> WidthRule:
    """Rule that spreads a wide group: the two-angle screening rule, or the Gauss-Hermite rule.

    Example
    -------
    >>> _width_rule(radial_only=False, covariance_order=3, covariance_tolerance=1e-3).nodes.round(6).tolist()
    [-1.732051, 0.0, 1.732051]
    """
    if radial_only:
        rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
        nodes, weights = rule.tangent, rule.weighted_sec2
    else:
        rule = normal_rule(covariance_order)
        nodes, weights = rule.nodes, rule.weights
    return WidthRule(nodes=nodes, weights=weights, covariance_tolerance=float(covariance_tolerance),
                     radial_only=bool(radial_only))


def _parent_pixels(pencils: dict, config: PromptConfig) -> ParentPixels:
    """The parent pixels of pencils in preorder; the time spread counts where the caller set a limit.

    Example
    -------
    >>> from lighthit.prompt import PromptConfig
    >>> pencils = dict(hierarchy_parent=np.array([-2, 0]), next_node=np.array([2, 2]), _hierarchy_smoothing=4.0)
    >>> parents = _parent_pixels(pencils, PromptConfig())
    >>> parents.smoothing, len(parents.time_var)
    (4.0, 0)
    """
    time_var = pencils.get('hierarchy_time_var') if '_hierarchy_time_spread_ns' in pencils else None
    return ParentPixels(parent=pencils['hierarchy_parent'], next_node=pencils['next_node'],
                        smoothing=float(pencils.get('_hierarchy_smoothing', config.smoothing_factor)),
                        time_var=np.empty(0) if time_var is None else time_var,
                        time_var_max=float(pencils.get('_hierarchy_time_spread_ns', 0.)) ** 2)


@dataclass(frozen=True)
class BranchTable:
    r"""The three arrays of one branch of the atlas, ``hit`` or ``miss``.

    Attributes
    ----------
    charge : (I, J, 2, 10) array
        :math:`Q_{fm}`.
    cdf : (I, J, K, 2, 10) array
        :math:`F_{fm}(u_k)`.
    integral : (I, J, K, 2, 10) array
        :math:`I_{fm}(u_k)`, the time primitive of ``cdf``.
    scaled_tail_bound : float
        Largest bound of the light beyond the path extent over the rows of
        the branch (times :math:`\sigma_f`); 0 when not built here.
    """
    charge: np.ndarray
    cdf: np.ndarray
    integral: np.ndarray
    scaled_tail_bound: float = 0.


@dataclass(frozen=True)
class TimeExtent:
    """Longest path of the rows and the time coordinate that covers it (step B2 of the Method).

    Attributes
    ----------
    path_extent_m : float
        Longest path extent of a missing pencil at any radius, m.
    u_max : float
        :math:`u_{max}` of the common time grid, 1.
    """
    path_extent_m: float
    u_max: float


@dataclass(frozen=True)
class TimeLayoutCache:
    """Time-contiguous copies of the ``cdf`` arrays (:meth:`FirstEntryAtlas._time_layout`).

    Attributes
    ----------
    identity : tuple
        ``(id, shape, strides)`` of the source arrays the copy belongs to.
    arrays : tuple of (I, J, 2, 10, K) arrays or None
        Copies of ``hit_cdf`` and ``miss_cdf`` with the time axis last;
        None when the copy was refused (memory).
    views : tuple of arrays or None
        Read-only views of ``arrays``, handed to the lookup.
    ready : (2, I) bool array or None
        Rows of ``arrays`` already copied.
    """
    identity: tuple
    arrays: tuple | None = None
    views: tuple | None = None
    ready: np.ndarray | None = None


@dataclass(frozen=True)
class TimePanels:
    r"""The panels :math:`u_k \to u_{k+1}` of the quadratic time rule (:func:`lighthit.receiver_time.quadratic_rule`).

    Attributes
    ----------
    sinh_u, linear, quadratic, total_variation : arrays
        :math:`\sinh u_k`, the linear and quadratic coefficients of the
        panel and its total variation; empty when the exact lookup is used.
    """
    sinh_u: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    total_variation: np.ndarray


@dataclass
class RowCounter:
    """Counts the rows built and reports it to a progress callback.

    Attributes
    ----------
    total : int
        Rows of the atlas.
    progress : callable, optional
        Called with ``(rows done, total)`` after every row.
    done : int
        Rows built so far.
    """
    total: int
    progress: Callable[[int, int], None] | None = None
    done: int = 0

    def row_built(self) -> None:
        """Count one row and report it."""
        self.done += 1
        if self.progress is not None:
            self.progress(self.done, self.total)


def angular_rows(config: FirstEntryAtlasConfig, branch: str) -> int:
    """Angular rows :math:`J` of ``'hit'`` or ``'miss'``.

    Example
    -------
    >>> angular_rows(FirstEntryAtlasConfig(), 'hit'), angular_rows(FirstEntryAtlasConfig(), 'miss')
    (33, 97)
    """
    return config.hit_nodes if branch == 'hit' else config.miss_nodes


def table_shapes(config: FirstEntryAtlasConfig, radial_rows: int) -> dict[str, tuple]:
    """Shapes of the six table arrays of an atlas with ``radial_rows`` radii, by array name.

    Example
    -------
    >>> shapes = table_shapes(FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=5, time_nodes=9), 2)
    >>> shapes['hit_charge'], shapes['miss_cdf']
    ((2, 3, 2, 10), (2, 5, 9, 2, 10))
    """
    shapes = {}
    for branch in BRANCHES:
        count = angular_rows(config, branch)
        shapes[branch + '_charge'] = (radial_rows, count, 2, MOMENTS)
        shapes[branch + '_cdf'] = (radial_rows, count, config.time_nodes, 2, MOMENTS)
        shapes[branch + '_integral'] = (radial_rows, count, config.time_nodes, 2, MOMENTS)
    return {name: shapes[name] for name in ARRAY_NAMES[1:]}


def common_time_extent(radii: np.ndarray, *, R: float, g: float | None = None, tables: dict,
                       config: FirstEntryAtlasConfig, phase_function: PhaseFunction | None = None) -> TimeExtent:
    r"""Step B2: the path extent of the longest missing pencil over all radii and its :math:`u_{max}`.

    :math:`S_{max} = \max_r S(r)` over the radii, then
    :math:`u_{max} = \operatorname{asinh}(S_{max}\,v_{max}/(v_{min}\,R))`
    (:func:`lighthit.receiver_first_rows.shared_time_extent`).

    Example
    -------
    With one band :math:`v_{min} = v_{max}`, so :math:`u_{max} =
    \operatorname{asinh}(S_{max}/R)`:

    >>> tables = optical_tables(dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]))
    >>> extent = common_time_extent(np.array([2.0, 3.0]), R=0.216, g=0.9, tables=tables,
    ...                             config=FirstEntryAtlasConfig(path_nodes=8))
    >>> bool(extent.u_max > 0 and extent.path_extent_m > 3.0 - 0.216)
    True
    >>> bool(np.isclose(extent.u_max, np.arcsinh(extent.path_extent_m / 0.216)))
    True
    """
    phase = chosen_phase_function(g, phase_function)
    path_extent_m = max(miss_path_extent(r=r, R=R, phase_function=phase, tables=tables,
                                         relative=config.tail_relative_bound)
                        for r in radii)
    return TimeExtent(path_extent_m=float(path_extent_m),
                      u_max=shared_time_extent(path_extent_m, R, tables))


def _branch_rows(surface: SphereSurface, *, radii: np.ndarray, branch: str, phase: PhaseFunction, tables: dict,
                 config: FirstEntryAtlasConfig, u_grid: np.ndarray, u_max: float, receiver: int,
                 counter: RowCounter) -> BranchTable:
    """Step B3 for one branch: the rows :math:`Q_{fm}`, :math:`F_{fm}(u_k)` at every radius and angular row, then :math:`I_{fm}`.

    Returns
    -------
    BranchTable
        The three arrays of the branch and the largest scaled tail bound of
        its rows.
    """
    count = angular_rows(config, branch)
    charge = np.zeros((len(radii), count, 2, MOMENTS))
    cdf = np.zeros((len(radii), count, config.time_nodes, 2, MOMENTS))
    largest_tail = 0.
    for i, r in enumerate(radii):
        for j, x in enumerate(np.linspace(0., 1., count)):
            row = atlas_row(surface, r=r, branch=branch, x=x, phase_function=phase, tables=tables, config=config,
                            u_grid=u_grid, receiver=receiver)
            charge[i, j] = row.charge
            cdf[i, j] = row.cdf
            largest_tail = max(largest_tail, row.scaled_tail)
            counter.row_built()
    return BranchTable(charge=charge, cdf=cdf, integral=time_primitive(cdf, u_max),
                       scaled_tail_bound=largest_tail)


def atlas_metadata(*, rows: int, u_max: float, path_extent_m: float, scaled_tail_bound: float,
                   seconds: float, **parallel) -> dict:
    """The ``metadata`` of an atlas: schema, size, time grid, tail bound and build time.

    ``convergence_verified`` is ``False``: no check of the convergence of
    the rows is run at build time (the measured errors are in
    :class:`FirstEntryAtlasConfig`). ``parallel`` adds ``builder_sha256``
    and ``parallel_workers`` of a parallel build.

    Example
    -------
    >>> meta = atlas_metadata(rows=4, u_max=2.0, path_extent_m=7.5, scaled_tail_bound=1e-9, seconds=0.5,
    ...                       parallel_workers=2)
    >>> meta['rows'], meta['time_u_max'], meta['parallel_workers'], meta['convergence_verified']
    (4, 2.0, 2, False)
    """
    return dict(schema=SCHEMA, seconds=seconds, rows=rows, maximum_scaled_tail_bound=scaled_tail_bound,
                time_u_max=u_max, maximum_path_extent_m=path_extent_m, convergence_verified=False, **parallel)


@dataclass(frozen=True)
class GroupArrays:
    """Checked arrays of the pencil groups of one OM (:meth:`FirstEntryAtlas.sum_groups`).

    Attributes
    ----------
    radii_m, angles_rad, clocks_ns, spreads_ns : (G,) arrays
        :math:`r_g`, :math:`\\theta_g`, :math:`\\tau_g` and the width of the
        uniform clock window of every group.
    moments : (G, 2, 10) array
        :math:`M_{gfm}`.
    """
    radii_m: np.ndarray
    angles_rad: np.ndarray
    clocks_ns: np.ndarray
    spreads_ns: np.ndarray
    moments: np.ndarray


def _checked_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                    moments: np.ndarray) -> GroupArrays:
    """The group arrays as floats: equal lengths, finite values, nonnegative windows, else ``ValueError``.

    Example
    -------
    >>> groups = _checked_groups([2.5], [1.0], [0.0], [0.0], np.zeros((1, 2, 10)))
    >>> groups.radii_m.tolist(), groups.moments.shape
    ([2.5], (1, 2, 10))
    """
    groups = GroupArrays(radii_m=np.asarray(radii, float), angles_rad=np.asarray(angles, float),
                         clocks_ns=np.asarray(clocks, float), spreads_ns=np.asarray(spreads, float),
                         moments=np.asarray(moments, float))
    same_length = all(array.shape == groups.radii_m.shape
                      for array in (groups.angles_rad, groups.clocks_ns, groups.spreads_ns))
    arrays = (groups.radii_m, groups.angles_rad, groups.clocks_ns, groups.spreads_ns, groups.moments)
    if (groups.radii_m.ndim != 1 or not same_length or groups.moments.shape != (len(groups.radii_m), 2, MOMENTS)
            or any(not np.isfinite(array).all() for array in arrays) or np.any(groups.spreads_ns < 0)):
        raise ValueError('one finite geometry/clock and two-field moment row per group required')
    return groups


def _flat_arrays(branches: dict[str, BranchTable]) -> dict[str, np.ndarray]:
    """The arrays of both branches under the names of the atlas fields (``hit_charge``, ...)."""
    arrays = {}
    for name, table in branches.items():
        arrays[name + '_charge'] = table.charge
        arrays[name + '_cdf'] = table.cdf
        arrays[name + '_integral'] = table.integral
    return arrays


# ---------------------------------------------------------------------------
# The atlas
# ---------------------------------------------------------------------------

@dataclass
class FirstEntryAtlas:
    r"""Folded order-1 rows of the glass on a grid of :math:`\ln r` and of the angular coordinate.

    Attributes
    ----------
    radii_m : (I,) array
        :math:`r_i`, m.
    radius_m : float
        :math:`R`, m.
    g : float
        HG asymmetry; for another function its mean cosine, which only sets
        the scale of the time grid.
    tables : dict
        Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
    config : FirstEntryAtlasConfig
        Resolution.
    hit_charge, miss_charge : (I, J, 2, 10) arrays
        :math:`Q_{fm}` of the two branches, dimensionless (charge per
        photon in 1/m\ :sup:`2` over :math:`\sigma_f`).
    hit_cdf, miss_cdf : (I, J, K, 2, 10) arrays
        :math:`F_{fm}(u_k)`, dimensionless.
    hit_integral, miss_integral : (I, J, K, 2, 10) arrays
        :math:`I_{fm}(u_k)`, dimensionless.
    metadata : dict
        ``schema``, ``time_u_max`` (:math:`u_{max}`),
        ``maximum_path_extent_m``, ``maximum_scaled_tail_bound``, ``rows``,
        ``seconds``, ``convergence_verified`` (always ``False``: nothing in the
        package sets it to ``True``) and, for parallel builds, ``builder_sha256`` and
        ``parallel_workers``.
    phase_function : lighthit.phase_functions.PhaseFunction
        The function of the rows; None is HG with ``g``.
    """
    radii_m: np.ndarray
    radius_m: float
    g: float
    tables: dict
    config: FirstEntryAtlasConfig
    hit_charge: np.ndarray
    hit_cdf: np.ndarray
    hit_integral: np.ndarray
    miss_charge: np.ndarray
    miss_cdf: np.ndarray
    miss_integral: np.ndarray
    metadata: dict
    phase_function: PhaseFunction | None = None
    _time_layout_cache: TimeLayoutCache | None = field(default=None, repr=False, compare=False)

    def __post_init__(self):
        self.phase_function = self.phase_function or HenyeyGreenstein(self.g)

    @classmethod
    def build(cls, *, radii_m: np.ndarray, surface: SphereSurface, g: float | None = None, tables: dict,
              config: FirstEntryAtlasConfig | None = None, receiver: int = 0,
              progress: Callable[[int, int], None] | None = None,
              time_u_max: float | None = None,
              phase_function: PhaseFunction | None = None) -> FirstEntryAtlas:
        r"""Build the atlas (steps B1-B3 of the module docstring).

        Parameters
        ----------
        radii_m : (I,) array
            Increasing radial rows outside the glass, m.
        surface : SphereSurface
            The glass.
        g : float
            HG asymmetry, or
        phase_function : lighthit.phase_functions.PhaseFunction
            any phase function.
        tables : dict
            Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
        config : FirstEntryAtlasConfig, optional
            Resolution; the defaults otherwise.
        receiver : int
            OM whose radius is used.
        progress : callable, optional
            Called with (rows done, rows) after every row.
        time_u_max : float, optional
            :math:`u_{max}` shared with other radial blocks; at least the
            one these radii need.

        Returns
        -------
        FirstEntryAtlas

        Example
        -------
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> atlas.hit_cdf.shape, atlas.miss_charge.shape
        ((2, 3, 9, 2, 10), (2, 3, 2, 10))
        """
        began = perf_counter()
        # B1. optics and radii
        config = config or FirstEntryAtlasConfig()
        tables = optical_tables(tables)
        R = glass_radius(surface, receiver)
        radii = checked_radii(radii_m, R)
        phase = chosen_phase_function(g, phase_function)

        # B2. one time grid for all rows
        extent = common_time_extent(radii, R=R, phase_function=phase, tables=tables, config=config)
        u_max = extent.u_max if time_u_max is None else float(time_u_max)
        if not np.isfinite(u_max) or u_max < extent.u_max:
            raise ValueError('shared time coordinate does not cover the declared path extent')
        u_grid = np.linspace(0., u_max, config.time_nodes)

        # B3. the folded rows of both branches, then their primitive in u
        rows_total = len(radii) * (config.hit_nodes + config.miss_nodes)
        rows_done = RowCounter(total=rows_total, progress=progress)
        branches = {branch: _branch_rows(surface, radii=radii, branch=branch, phase=phase, tables=tables, config=config,
                                         u_grid=u_grid, u_max=u_max, receiver=receiver, counter=rows_done)
                    for branch in BRANCHES}
        metadata = atlas_metadata(rows=rows_total, u_max=u_max, path_extent_m=extent.path_extent_m,
                                  scaled_tail_bound=max(table.scaled_tail_bound for table in branches.values()),
                                  seconds=perf_counter() - began)
        return cls(radii_m=radii.copy(), radius_m=R, g=phase.mean_cosine, tables=tables, config=config,
                   metadata=metadata, phase_function=phase, **_flat_arrays(branches))

    def branch(self, name: str) -> BranchTable:
        """The three arrays of the branch ``'hit'`` or ``'miss'``.

        Example
        -------
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]),
        ...     config=FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8))
        >>> atlas.branch('hit').charge is atlas.hit_charge
        True
        """
        return BranchTable(charge=getattr(self, name + '_charge'), cdf=getattr(self, name + '_cdf'),
                           integral=getattr(self, name + '_integral'))

    def moments(self, r: float, theta: float, time_edges_ns: np.ndarray = (), *,
                clock_width_ns: float = 0.) -> AtlasMoments:
        r"""Charge and cumulative charge of one pencil (steps 7-9 of the module docstring), the numpy reference of :meth:`sum_groups`.

        Per photon of each field and per moment, before the collection area
        and the acceptance of the OM.

        Parameters
        ----------
        r : float
            Distance of the pencil start from the OM centre, m, inside the
            radial rows.
        theta : float
            Angle of the pencil to the OM direction, rad.
        time_edges_ns : (T,) array
            Increasing times after the emission, ns; none for the charge.
        clock_width_ns : float
            Width of a uniform clock window of the source, ns.

        Returns
        -------
        AtlasMoments

        Example
        -------
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> pencil = atlas.moments(2.5, 1.0, np.array([0.0, 1e4]))
        >>> bool(np.allclose(pencil.cdf[-1], pencil.charge, rtol=1e-6)), float(pencil.cdf[0, 0, 0])
        (True, 0.0)
        """
        r = float(r)
        theta = float(theta)
        time = _checked_time_edges(time_edges_ns)
        if not self.radii_m[0] <= r <= self.radii_m[-1] or not np.isfinite(theta) or not 0 <= theta <= np.pi:
            raise ValueError('query outside atlas geometry')
        if not np.isfinite(clock_width_ns) or clock_width_ns < 0:
            raise ValueError('finite nonnegative source clock width required')

        # 7. the branch and the four neighbouring rows
        cell = table_cell(radii_m=self.radii_m, R=self.radius_m, r=r, theta=theta,
                          angular_rows=dict(hit=self.hit_charge.shape[1], miss=self.miss_charge.shape[1]))
        table = self.branch(cell.branch)
        scale = spectral_scale(r, self.radius_m, self.tables)

        # 8. charge Q = sigma_f(r) Q_fm, bilinear in (ln r, x)
        charge = bilinear_rows(table.charge, cell) * scale[:, None]
        if not len(time):
            return AtlasMoments(charge=charge, cdf=np.zeros((0, 2, MOMENTS)))

        # 9. cumulative charge sigma_f(r) F_fm(u(t)) at the edges, or averaged over the clock window
        time_axis = time_map(r=r, R=self.radius_m, theta=theta, g=self.g,
                             speed_max=float(np.max(self.tables['speed'])))
        cdf_row = bilinear_rows(table.cdf, cell)
        u_max = self.metadata['time_u_max']
        if clock_width_ns == 0:
            cdf = profile_at_times(row=cdf_row, times=time, time_axis=time_axis, u_max=u_max) * scale[None, :, None]
        else:
            integral_row = bilinear_rows(table.integral, cell)
            cdf = (window_average(row=cdf_row, prefix=integral_row, times=time, window_ns=clock_width_ns,
                                  time_axis=time_axis, u_max=u_max)
                   * scale[None, :, None])
        return AtlasMoments(charge=charge, cdf=cdf)

    def _time_layout(self, *, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                     edges: np.ndarray, log_radii: np.ndarray,
                     cells: GroupCells | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        """Time-contiguous copies of the profile rows the groups read, or None.

        The compiled lookup sums a group's profile over the moments at every
        time node; with the time axis last the inner loop runs along
        contiguous memory, in the same order of the sums. The copy is made
        lazily, row by row, for read-only (memory-mapped) tables only and
        only when the free memory holds both branches; a row is published
        after its copy and never changed. Otherwise None: the stored layout
        is read.
        """
        needed = time_cdf_rows(radii=radii, angles=angles, clocks=clocks, spreads=spreads, log_radii=log_radii,
                               R=self.radius_m, g=self.g, speed=float(np.max(self.tables['speed'])),
                               maximum=self.metadata['time_u_max'], edges=edges, prepared=cells)
        if not np.any(needed):
            return None
        return self.time_rows(needed)

    def time_rows(self, needed: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Place the time axis last for each requested branch and radial index.

        The boolean mask has shape (2, number of radii). Writable arrays
        and tables that exceed the available memory retain their stored layout.

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> from lighthit.receiver_prompt import first_entry_backend
        >>> atlas = first_entry_backend(example_glass_kernel([[3., 0., 0.]])).reference_atlas
        >>> rows = atlas.time_rows(np.ones((2, len(atlas.radii_m)), bool))
        >>> rows is None or rows[0].shape[-1] == atlas.config.time_nodes
        True
        """
        sources = (self.hit_cdf, self.miss_cdf)
        if any(array.flags.writeable for array in sources):
            return None
        identity = tuple((id(array), array.shape, array.strides) for array in sources)
        with _TIME_LAYOUT_LOCK:
            cache = self._time_layout_cache
            if cache is None or cache.identity != identity:
                cache = self._allocate_time_layout(identity, sources, needed)
                self._time_layout_cache = cache
            if cache.arrays is None:
                return None

            def copy(place: tuple[int, int]) -> None:
                """Copy one row; numpy releases the interpreter while it copies."""
                branch, row = place
                cache.arrays[branch][row] = np.moveaxis(sources[branch][row], 1, -1)
                cache.ready[branch, row] = True

            missing = [(int(branch), int(row)) for branch, row in np.argwhere(needed & ~cache.ready)]
            if missing:
                with ThreadPoolExecutor(min(len(missing), thread_count())) as pool:
                    list(pool.map(copy, missing))
            return cache.views

    @staticmethod
    def _allocate_time_layout(identity: tuple, sources: tuple, needed: np.ndarray) -> TimeLayoutCache:
        """Empty time-last copies of ``sources``, or a cache without arrays when the memory does not hold both."""
        try:
            if sum(array.nbytes for array in sources) > _memory.available_bytes():
                return TimeLayoutCache(identity=identity)
            arrays = tuple(np.empty(np.moveaxis(array, 2, -1).shape, dtype=array.dtype) for array in sources)
        except (MemoryError, OSError, RuntimeError):
            return TimeLayoutCache(identity=identity)
        views = tuple(array.view() for array in arrays)
        for view in views:
            view.setflags(write=False)
        return TimeLayoutCache(identity=identity, arrays=arrays, views=views, ready=np.zeros_like(needed))

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: np.ndarray = (), *, quadratic_time: bool = False,
                   contiguous_time: bool = True, cells: GroupCells | None = None) -> GroupResponse:
        r"""Charge and time bins of the pencil groups of one OM, read from the atlas (steps 7-9, compiled).

        The lookup is :func:`lighthit._receiver_first_lookup.sum_groups`;
        :meth:`moments` is its numpy reference. The collection area of the
        OM is applied by the caller.

        Parameters
        ----------
        radii, angles, clocks, spreads : (G,) arrays
            Groups: :math:`r` (m), :math:`\theta` (rad), emission clock and
            width of its uniform window (ns).
        moments : (G, 2, 10) array
            Arrival moments of the groups with the OM acceptance
            (:class:`lighthit._receiver_first_groups.PencilGroups`).
        time_edges_ns : (E,) array
            Bin edges, ns; none for the charge only.
        quadratic_time : bool
            Deposit whole time panels with the quadratics of
            :func:`lighthit.receiver_time.quadratic_rule` where their bound
            allows.
        contiguous_time : bool
            Read a time-contiguous copy of the profile rows when possible
            (same numbers, faster).
        cells : lighthit._receiver_first_lookup.GroupCells, optional
            Cells and scales of the groups, already found by
            :func:`lighthit._receiver_first_lookup.charge_and_time_bounds`
            on a table of the same geometry and optics.

        Returns
        -------
        GroupResponse

        Example
        -------
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> moments = np.zeros((1, 2, 10))
        >>> moments[0, 0, 0] = 1.0
        >>> response = atlas.sum_groups(radii=np.array([2.5]), angles=np.array([1.0]), clocks=np.zeros(1),
        ...     spreads=np.zeros(1), moments=moments, time_edges_ns=np.array([0.0, 1e4]))
        >>> bool(np.isclose(response.charge, atlas.moments(2.5, 1.0).charge[0, 0], rtol=1e-12))
        True
        """
        groups = _checked_groups(radii, angles, clocks, spreads, moments)
        radii, angles, clocks, spreads, moments = (groups.radii_m, groups.angles_rad, groups.clocks_ns,
                                                   groups.spreads_ns, groups.moments)
        edges = _checked_time_edges(time_edges_ns)
        panels = self._time_panels(quadratic_time)
        log_radii = np.log(self.radii_m)
        layout = None
        if contiguous_time and len(edges):
            layout = self._time_layout(radii=radii, angles=angles, clocks=clocks, spreads=spreads, edges=edges,
                                       log_radii=log_radii, cells=cells)
        hit_cdf, miss_cdf = (self.hit_cdf, self.miss_cdf) if layout is None else layout
        tables = self.tables
        result = sum_groups(
            radii=radii, angles=angles, clocks=clocks, spreads=spreads, moments=moments, edges=edges,
            log_radii=log_radii, R=self.radius_m, g=self.g, mu=tables['mut'], mus=tables['mus'],
            s0w=tables['s0w'], s2w=tables['s2w'], speed_max=float(np.max(tables['speed'])),
            maximum=self.metadata['time_u_max'], hit_charge=self.hit_charge, hit_cdf=hit_cdf,
            hit_integral=self.hit_integral, miss_charge=self.miss_charge, miss_cdf=miss_cdf,
            miss_integral=self.miss_integral, quadratic_time=bool(quadratic_time), sinh_u=panels.sinh_u,
            quadratic_a=panels.linear, quadratic_b=panels.quadratic, quadratic_tv=panels.total_variation,
            time_major=layout is not None, prepared=cells)
        return GroupResponse(charge=result.charge, bins=result.bins, guard_refinements=int(result.guards),
                             contiguous_time=layout is not None)

    def _time_panels(self, quadratic_time: bool) -> TimePanels:
        """Quadratic panels of the time grid for ``sum_groups``, or empty arrays when they are not used."""
        if not quadratic_time:
            nothing = np.empty(0)
            return TimePanels(sinh_u=nothing, linear=nothing, quadratic=nothing, total_variation=nothing)
        panels = quadratic_rule(self.config.time_nodes, self.metadata['time_u_max'])
        if not panels.monotone:
            raise ValueError('quadratic time panels are not monotone; use exact CDF lookup')
        return TimePanels(sinh_u=panels.sinh_u, linear=panels.linear, quadratic=panels.quadratic,
                          total_variation=panels.total_variation)

    def pencil_groups(self, pencils: dict, receiver: np.ndarray, look: np.ndarray, polynomial: np.ndarray,
                      config: PromptConfig, *, origin_ns: float = 0., covariance_order: int = 3,
                      covariance_tolerance: float = 1e-4, selected: np.ndarray | None = None,
                      radial_only: bool = False, radius_range: tuple | None = None,
                      window_end_ns: float = np.inf) -> PencilGrouping:
        r"""The groups of the pencils seen from one OM, on the cells of the grouping settings.

        Steps G1-G4 (the numbers do not continue those of the module
        docstring: the grouping is a separate part of the reading):
        G1 check the inputs; G2 the pencil shape, the width rule and the
        radial range; G3 the groups with their cells in :math:`\ln r`, clock
        and :math:`\theta`; G4 the counts.

        :func:`lighthit._receiver_first_groups.pencil_groups` with the
        settings of ``config`` and the radial range of the atlas. A pencil
        group whose angular variance exceeds ``covariance_tolerance``
        :math:`(\theta^2 + (R/r)^2)` is spread by the Gauss-Hermite rule of
        ``covariance_order`` nodes per axis (:func:`normal_rule`), or, with
        ``radial_only``, by the two-angle screening rule
        (:func:`lighthit._receiver_screening.inverse_angle_rule`); if that
        rule fails on a group, the cubature is used instead and
        ``radial_refined`` is set.

        Parameters
        ----------
        pencils : dict
            Pencils of :func:`lighthit.prompt_pencils.compress`. The key
            ``_first_entry_shape`` (their shape for the grouping, computed
            once) is written into this dict on the first call, and later
            calls with the same dict reuse it; the optional private keys
            ``_first_entry_geometry_representatives``,
            ``_first_entry_geometry_ids``, ``_hierarchy_smoothing`` and
            ``_hierarchy_time_spread_ns`` are read when present.
        receiver : (3,) array
            OM centre, m.
        look : (3,) array
            Unit axis of the OM.
        polynomial : (<= 4,) array
            Acceptance :math:`a_0 + a_1 c + a_2 c^2 + a_3 c^3`.
        config : lighthit.prompt.PromptConfig
            Cells of the grouping (``merge_log_r``, ``merge_tau_ns``,
            ``merge_theta_min``, ``merge_theta_ratio``, ``smoothing_factor``).
        origin_ns : float
            Clock origin of the OM, ns.
        covariance_order : int
            Gauss-Hermite nodes per axis of a wide group. The default 3
            integrates a quadratic variation of the charge across the group
            exactly (the rule is exact to degree 2 * 3 - 1 = 5). On an
            electron of 10 GeV that passes an OM at 5 m, 2 nodes change the
            order 1 by 0.008 % and 5 nodes by 0.002 %
            (``scripts/route_speed/order1_settings.py``).
        covariance_tolerance : float
            Relative angular variance above which a group is wide. The
            routes pass 1e-3, which agrees with the default 1e-4 within
            0.003 % of the charge (``experiments/ideas/order1-width-tolerance.toml``).
        selected : (P,) bool array, optional
            Only these pencils (the hierarchy of parent pixels is then not
            used).
        radial_only : bool
            Screening rule for wide groups.
        radius_range : tuple of float, optional
            Pencils outside :math:`[r_{min}, r_{max}]` (m) are skipped; the
            radial rows of the atlas otherwise.
        window_end_ns : float
            End of the time bins after ``origin_ns``, ns. Light that arrives
            :data:`LATE_MARGIN_NS` later shares one clock cell.

        Returns
        -------
        PencilGrouping

        Example
        -------
        One narrow pencil along :math:`z`, an OM at :math:`(1, 0, 2.5)` m:

        >>> from lighthit.prompt import PromptConfig
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> pencils = dict(position=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
        ...     major=np.array([[1.0, 0.0, 0.0]]), w0=np.ones(1), w2=np.zeros(1), time=np.zeros(1),
        ...     var_major=np.zeros(1), var_minor=np.zeros(1), pos_cov=np.zeros((1, 6)))
        >>> grouping = atlas.pencil_groups(pencils, np.array([1.0, 0.0, 2.5]), np.array([0.0, 0.0, 1.0]),
        ...     np.array([1.0]), PromptConfig())
        >>> grouping.metadata['groups'], grouping.groups.radii.round(4).tolist()
        (1, [2.6926])

        The pencil starts at the origin, so its distance from the OM is
        :math:`r = |(1, 0, 2.5)| = \sqrt{7.25} = 2.6926` m.
        """
        # G1. the inputs
        receiver, look = _checked_om(receiver, look)
        if not np.isfinite(origin_ns):
            raise ValueError('finite source clock origin required')
        source = self.group_arguments(pencils, polynomial, config, covariance_order=covariance_order,
                                      covariance_tolerance=covariance_tolerance, selected=selected,
                                      radial_only=radial_only, radius_range=radius_range,
                                      window_end_ns=window_end_ns)
        try:
            groups = pencil_groups(OMPose(centre=receiver, look=look, origin=float(origin_ns)), source)
        except ValueError as error:
            if not radial_only or not str(error).startswith(RADIAL_RULE_FAILURE):
                raise
            # the two-angle rule failed on a group: the cubature takes over
            refined = self.pencil_groups(pencils=pencils, receiver=receiver, look=look, polynomial=polynomial,
                                         config=config, origin_ns=origin_ns,
                                         covariance_order=covariance_order,
                                         covariance_tolerance=covariance_tolerance, selected=selected,
                                         radius_range=radius_range, window_end_ns=window_end_ns)
            refined.metadata['radial_refined'] = True
            return refined

        # G4. the counts
        metadata = dict(groups=len(groups.radii), source_pencils=len(pencils['w0']),
                        cached_emission_geometries=len(pencils.get('_first_entry_geometry_representatives', ())),
                        covariance_samples=int(groups.shape_samples),
                        covariance_order=int(covariance_order), pencils_inside_glass=int(groups.inside),
                        pencils_outside_atlas=int(groups.outside), receiver_reference='first-entry',
                        covariance_rule='finite radial two-node' if radial_only else 'positive tangent cubature')
        return PencilGrouping(groups=groups, metadata=metadata)

    def group_arguments(self, pencils: dict, polynomial: np.ndarray, config: PromptConfig, *,
                        covariance_order: int = 3, covariance_tolerance: float = 1e-4,
                        selected: np.ndarray | None = None, radial_only: bool = False,
                        radius_range: tuple | None = None, window_end_ns: float = np.inf) -> GroupSource:
        """The source and the settings of its groups, the same for every OM (step G2).

        The pencils and radius range use metres, clocks use ns and angular
        widths use radians. The acceptance polynomial has degree at most three.
        See :meth:`pencil_groups` for the grouping rule and selection mask.

        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> from lighthit.receiver_prompt import first_entry_backend
        >>> from lighthit.prompt import PromptConfig
        >>> atlas = first_entry_backend(example_glass_kernel([[3., 0., 0.]])).reference_atlas
        >>> pencils = dict.fromkeys(("position", "direction", "w0", "w2", "time", "major",
        ...                          "var_major", "var_minor", "_first_entry_shape"), np.empty((0, 3)))
        >>> atlas.group_arguments(pencils, np.ones(1), PromptConfig()).polynomial.tolist()
        [1.0, 0.0, 0.0, 0.0]
        """
        polynomial = _cubic_acceptance(polynomial)
        _check_covariance_rule(covariance_order, covariance_tolerance)
        # G2. the pencil shape, the width rule and the radial range of the tables
        columns = source_pencils(pencils, _pencil_shape(pencils), selected)
        width = _width_rule(radial_only=radial_only, covariance_order=covariance_order,
                            covariance_tolerance=covariance_tolerance)
        cells = theta_cells(float(config.merge_theta_min), float(config.merge_theta_ratio))
        grid = CellGrid(R=self.radius_m, speed_ref=float(np.max(self.tables['speed'])),
                        radial_log_step=float(config.merge_log_r), clock_step=float(config.merge_tau_ns),
                        theta_min=float(config.merge_theta_min),
                        log_theta_ratio=math.log1p(float(config.merge_theta_ratio)),
                        theta_thresholds=cells.thresholds, theta_lut=cells.lut, theta_first=cells.first,
                        last_arrival=float(window_end_ns) + LATE_MARGIN_NS)

        # parents and shared geometries number all pencils: a selection reads its pencils one by one
        parents, shared = ParentPixels(), SharedEmission()
        if selected is None:
            if pencils.get('hierarchy_parent') is not None:
                parents = _parent_pixels(pencils, config)
            representatives = pencils.get('_first_entry_geometry_representatives', ())
            if len(representatives):
                shared = SharedEmission(ids=pencils['_first_entry_geometry_ids'], count=len(representatives))
        return GroupSource(pencils=columns, polynomial=polynomial, grid=grid, width=width, parents=parents,
                           shared=shared, radii=self._radial_range(radius_range))

    def _radial_range(self, radius_range: tuple | None) -> RadialRange:
        """:math:`[r_{min}, r_{max}]` in m: ``radius_range``, else the radial rows of the atlas.

        Pencils outside it are not read, because the tables that read the groups do not hold them.
        """
        if radius_range is None:
            return RadialRange(r_min_m=float(self.radii_m[0]), r_max_m=float(self.radii_m[-1]))
        r_min, r_max = map(float, radius_range)
        return RadialRange(r_min_m=r_min, r_max_m=r_max)

    def validate(self, *, tables: dict, surface: SphereSurface, g: float | None = None, receiver: int = 0,
                 phase_function: PhaseFunction | None = None) -> None:
        """Refuse optics, a glass radius or a phase function other than those of the atlas.

        Parameters
        ----------
        tables : dict
            Optics of the kernel (:func:`lighthit.receiver_first_rows.optical_tables`).
        surface : SphereSurface
            The glass of the detector.
        g : float
            HG asymmetry of the medium, or
        phase_function : lighthit.phase_functions.PhaseFunction
            its phase function.
        receiver : int
            OM whose radius is compared.

        Returns
        -------
        None
            Raises ``ValueError`` on a difference beyond
            :data:`lighthit._portable.RTOL`.

        Example
        -------
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> atlas.validate(tables=tables, surface=SphereSurface(0.216), g=0.9)
        """
        actual = optical_tables(tables)
        R = glass_radius(surface, receiver)
        phase = chosen_phase_function(g, phase_function)
        if (not same_values(actual, self.tables) or not same_values(R, self.radius_m)
                or not same_phase_function(phase, self.phase_function)):
            raise ValueError(f'the atlas was built for another set of water optics, glass radius or phase function '
                             f'(atlas: R = {self.radius_m}, {self.phase_function}; given: R = {R}, {phase})')

    def save(self, directory: str | Path) -> None:
        """Write one ``.npy`` per array, then ``manifest.json`` (last, so a complete manifest means a complete atlas).

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        None

        Example
        -------
        >>> import tempfile
        >>> tables = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5])
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216),
        ...     g=0.9, tables=tables, config=config)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     atlas.save(folder)
        ...     bool(np.array_equal(FirstEntryAtlas.load(folder).hit_cdf, atlas.hit_cdf))
        True
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ARRAY_NAMES:
            np.save(directory / (name + '.npy'), getattr(self, name), allow_pickle=False)
        self._save_metadata(directory)

    def _save_metadata(self, directory: str | Path) -> None:
        """Write ``manifest.json`` with its ``contract_sha256``, atomically."""
        directory = Path(directory)
        metadata = dict(self.metadata, radius_m=self.radius_m, **phase_record(self.phase_function),
                        tables={name: value.tolist() for name, value in self.tables.items()},
                        config=asdict(self.config))
        encoded = json.dumps(metadata, sort_keys=True)
        metadata['contract_sha256'] = hashlib.sha256(encoded.encode()).hexdigest()
        temporary = directory / 'manifest.json.tmp'
        temporary.write_text(json.dumps(metadata, indent=2) + '\n')
        temporary.replace(directory / 'manifest.json')

    @classmethod
    def load(cls, directory: str | Path, *, mmap: bool = True) -> FirstEntryAtlas:
        """Read an atlas written by :meth:`save` or :meth:`build_parallel`.

        The manifest must match its ``contract_sha256``; the arrays must
        have the shapes of its settings.

        Parameters
        ----------
        directory : str or Path
            Folder of the atlas.
        mmap : bool
            Map the arrays read-only instead of reading them.

        Returns
        -------
        FirstEntryAtlas

        Example
        -------
        See :meth:`save`.
        """
        directory = Path(directory)
        metadata = json.loads((directory / 'manifest.json').read_text())
        digest = metadata.pop('contract_sha256')
        if (metadata.get('schema') != SCHEMA or
                hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest() != digest):
            raise ValueError('the manifest of the atlas is of another schema, or does not match its contract_sha256')
        config = FirstEntryAtlasConfig(**metadata['config'])
        tables = optical_tables(metadata['tables'])
        arrays = {name: np.load(directory / (name + '.npy'), allow_pickle=False, mmap_mode='r' if mmap else None)
                  for name in ARRAY_NAMES}
        radii = arrays['radii_m']
        R = float(metadata['radius_m'])
        if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
                or np.any(np.diff(radii) <= 0) or radii[0] <= R):
            raise ValueError('radii_m of the atlas must be finite, increasing and larger than the glass radius')
        shapes = table_shapes(config, len(radii))
        for branch in BRANCHES:
            if (arrays[branch + '_charge'].shape != shapes[branch + '_charge']
                    or arrays[branch + '_cdf'].shape != shapes[branch + '_cdf']):
                raise ValueError(f'arrays {branch}_charge and {branch}_cdf must have the shapes the settings require '
                                 f'({shapes[branch + "_charge"]} and {shapes[branch + "_cdf"]})')
            if arrays[branch + '_integral'].shape != arrays[branch + '_cdf'].shape:
                raise ValueError(f'array {branch}_integral must have the shape of {branch}_cdf')
        phase = phase_from_options(metadata)
        return cls(radius_m=R, g=phase.mean_cosine, phase_function=phase, tables=tables, config=config,
                   metadata=metadata, **arrays)

    @classmethod
    def build_parallel(cls, *, radii_m: np.ndarray, surface: SphereSurface, g: float | None = None, tables: dict,
                       output: str | Path, config: FirstEntryAtlasConfig | None = None, jobs: int = 1,
                       progress: Callable[[int, int], None] | None = None, overwrite: bool = False,
                       keep_blocks: bool = True,
                       phase_function: PhaseFunction | None = None) -> FirstEntryAtlas:
        """Build the atlas in radial jobs on worker processes and join them into ``output``.

        Every job is an atlas of a few radii (:func:`lighthit._table_checkpoint.radial_blocks`)
        on the :math:`u_{max}` of all radii, so the joined arrays are bit for
        bit those of :meth:`build`. A job already joined, or already written
        by the same builder (:func:`builder_fingerprint`), the same settings,
        :math:`u_{max}`, radii and optics, is not built again.

        Parameters
        ----------
        radii_m, surface, g or phase_function, tables, config
            As in :meth:`build`; one glass radius.
        output : str or Path
            Folder of the joined atlas; ``blocks/`` holds the jobs.
        jobs : int
            Worker processes.
        progress : callable, optional
            Called with (radii done, radii) after every job.
        overwrite : bool
            Rebuild over a finished atlas of a resumable build.
        keep_blocks : bool
            Keep the folders of the jobs after joining.

        Returns
        -------
        FirstEntryAtlas
            Loaded from ``output``.

        Example
        -------
        ``tests/test_receiver_first_atlas.py`` builds four radii on two
        workers and compares with :meth:`build`.
        """
        began = perf_counter()
        config = config or FirstEntryAtlasConfig()
        tables = optical_tables(tables)
        R = _explicit_glass_radius(surface)
        phase = chosen_phase_function(g, phase_function)
        radii = checked_radii(radii_m, R)
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('jobs must be a positive integer')
        output = _prepare_output(Path(output), overwrite=overwrite)
        blocks = radial_blocks(len(radii))
        workers = min(jobs, len(blocks))

        # B2. one time coordinate for all jobs
        extent = common_time_extent(radii, R=R, phase_function=phase, tables=tables, config=config)
        arguments = _job_arguments(radii, blocks, R=R, phase=phase, tables=tables, config=config, u_max=extent.u_max,
                                   output=output)
        joined = JoinedArrays(output, table_shapes(config, len(radii)),
                              _job_contract(radii, R=R, phase=phase, tables=tables, config=config, u_max=extent.u_max))
        manifest = output / 'manifest.json'
        if manifest.exists():
            manifest.unlink()

        # B3. the rows, in jobs, joined
        join = RadialJoin(blocks=blocks, arguments=arguments, joined=joined, rows=len(radii), progress=progress,
                          keep_blocks=keep_blocks)
        pending = []
        for number in range(len(blocks)):
            if joined.contains(number, blocks[number]):
                join.account(number, joined.metadata(number))
            else:
                pending.append(number)
        run_blocks(build=build_radial_block, arguments=arguments, pending=pending, workers=workers,
                   merge=join.merge)
        for array in joined.arrays.values():
            array.flush()
        np.save(output / 'radii_m.npy', radii, allow_pickle=False)
        metadata = atlas_metadata(rows=len(radii) * (config.hit_nodes + config.miss_nodes), u_max=extent.u_max,
                                  path_extent_m=extent.path_extent_m, scaled_tail_bound=join.largest_tail,
                                  seconds=perf_counter() - began, parallel_workers=workers,
                                  builder_sha256=next(iter(join.builders)))
        atlas = cls(radii_m=radii, radius_m=R, g=phase.mean_cosine, tables=tables, config=config, metadata=metadata,
                    phase_function=phase,
                    **joined.arrays)
        atlas._save_metadata(output)
        return cls.load(output)


def _explicit_glass_radius(surface: SphereSurface) -> float:
    """The one glass radius :math:`R` of ``surface`` in m, or ``ValueError`` for a surface of several radii."""
    if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
        raise ValueError('one explicit SphereSurface radius required')
    return float(surface.radius_m)


def _prepare_output(output: Path, *, overwrite: bool) -> Path:
    """Create the output folder; refuse to replace a finished atlas unless it is a resumable build.

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     _prepare_output(Path(folder) / 'atlas', overwrite=False).name
    'atlas'
    """
    output.mkdir(parents=True, exist_ok=True)
    manifest = output / 'manifest.json'
    if manifest.exists():
        if not overwrite:
            raise FileExistsError(f'{manifest} already exists')
        if not (output / 'build-progress.json').exists():
            raise ValueError('a finished atlas without build-progress.json cannot be rebuilt in place; '
                             'choose a new output directory')
    return output


def _job_arguments(radii: np.ndarray, blocks: list, *, R: float, phase: PhaseFunction, tables: dict,
                   config: FirstEntryAtlasConfig, u_max: float, output: Path) -> list[dict]:
    """Arguments of :func:`build_radial_block` for every radial job."""
    return [dict(radii=radii[block], radius=R, phase_function=phase, tables=tables, config=asdict(config), maximum=u_max,
                 output=str(output / 'blocks' / f'{number:04d}'))
            for number, block in enumerate(blocks)]


def _job_contract(radii: np.ndarray, *, R: float, phase: PhaseFunction, tables: dict,
                  config: FirstEntryAtlasConfig, u_max: float) -> dict:
    """What a joined atlas must agree with to reuse a job: radii, glass, optics, settings, builder."""
    return dict(radii=radii.tolist(), radius=R, **phase_record(phase), config=asdict(config), maximum=u_max,
                tables={name: value.tolist() for name, value in tables.items()},
                builder=builder_fingerprint())


class RadialJoin:
    """Joins the radial jobs of :meth:`FirstEntryAtlas.build_parallel` into one set of arrays.

    Parameters
    ----------
    blocks : list of index arrays
        Radial rows of every job (:func:`lighthit._table_checkpoint.radial_blocks`).
    arguments : list of dict
        Arguments of every job (:func:`build_radial_block`).
    joined : lighthit._table_checkpoint.JoinedArrays
        The joined arrays.
    rows : int
        Radial rows of the atlas.
    progress : callable, optional
        Called with (radii done, ``rows``) after every merged job.
    keep_blocks : bool
        Keep the folders of the jobs after merging.

    Attributes
    ----------
    largest_tail : float
        Largest ``maximum_scaled_tail_bound`` of the jobs seen.
    builders : set of str
        ``builder_sha256`` of the jobs seen; more than one is an error.
    completed : int
        Radial rows of the jobs seen.
    """

    def __init__(self, *, blocks: list, arguments: list, joined, rows: int,
                 progress: Callable[[int, int], None] | None, keep_blocks: bool):
        self.blocks = blocks
        self.arguments = arguments
        self.joined = joined
        self.rows = rows
        self.progress = progress
        self.keep_blocks = keep_blocks
        self.largest_tail = 0.
        self.builders: set[str] = set()
        self.completed = 0

    def account(self, number: int, metadata: dict) -> None:
        """Count a finished job and check that all jobs share one builder."""
        self.largest_tail = max(self.largest_tail, metadata['maximum_scaled_tail_bound'])
        self.builders.add(metadata['builder_sha256'])
        self.completed += len(self.blocks[number])
        if len(self.builders) != 1:
            raise ValueError('radial blocks were built by different numerical sources')

    def merge(self, number: int, metadata: dict) -> None:
        """Copy the rows of a finished job into the joined atlas."""
        part = FirstEntryAtlas.load(self.arguments[number]['output'])
        self.joined.merge(number, self.blocks[number],
                          {name: getattr(part, name) for name in self.joined.arrays}, metadata=metadata)
        self.account(number, metadata)
        if not self.keep_blocks:
            self.joined.discard(self.arguments[number]['output'])
        if self.progress is not None:
            self.progress(self.completed, self.rows)


def builder_fingerprint() -> str:
    """SHA-256 of the code that builds a row: the profile, the fold, the row steps and the build.

    It covers the files of :mod:`lighthit.receiver_first`,
    :mod:`lighthit.receiver_first_fold` and
    :mod:`lighthit._receiver_first_numba`, the source of
    :meth:`FirstEntryAtlas.build`, of its steps (:func:`common_time_extent`) and of the row functions of
    :mod:`lighthit.receiver_first_rows` (its steps 1-6) and the numpy
    version. A radial job is reused only by
    the same fingerprint, so a change of the numbers of a row never mixes
    with old jobs; a change of the reading code keeps them.

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> len(builder_fingerprint())
    64
    """
    from . import (_phase_function_numba, _receiver_first_numba, phase_functions, receiver_first,
                   receiver_first_fold)
    files = [module.__file__ for module in (receiver_first, receiver_first_fold, _receiver_first_numba,
                                            phase_functions, _phase_function_numba)]
    functions = (FirstEntryAtlas.build, _branch_rows, common_time_extent, atlas_row, row_direction, miss_path_extent, tail_phase_bound,
                 time_map, shared_time_extent,
                 spectral_scale, time_primitive)
    return source_fingerprint(files, functions, numpy_version=True)


def build_radial_block(arguments: dict) -> dict:
    """Build one radial job of :meth:`FirstEntryAtlas.build_parallel` into its folder, or reuse it.

    Parameters
    ----------
    arguments : dict
        ``radii``, ``radius``, ``g``, ``tables``, ``config`` (as a dict),
        ``maximum`` (:math:`u_{max}`) and ``output`` (folder).

    Returns
    -------
    dict
        Metadata of the job's atlas, with ``builder_sha256``.

    Example
    -------
    Called in worker processes by :meth:`FirstEntryAtlas.build_parallel`.
    """
    fingerprint = builder_fingerprint()
    output = Path(arguments['output'])
    config = FirstEntryAtlasConfig(**arguments['config'])
    if (output / 'manifest.json').exists():
        stored = FirstEntryAtlas.load(output)
        if (stored.metadata.get('builder_sha256') == fingerprint
                and stored.config == config and stored.metadata['time_u_max'] == arguments['maximum']
                and np.array_equal(stored.radii_m, arguments['radii'])):
            stored.validate(tables=arguments['tables'], surface=SphereSurface(arguments['radius']),
                            phase_function=arguments['phase_function'])
            return stored.metadata
    atlas = FirstEntryAtlas.build(radii_m=arguments['radii'], surface=SphereSurface(arguments['radius']),
                                  phase_function=arguments['phase_function'], tables=arguments['tables'], config=config,
                                  time_u_max=arguments['maximum'])
    atlas.metadata['builder_sha256'] = fingerprint
    atlas.save(output)
    return atlas.metadata
