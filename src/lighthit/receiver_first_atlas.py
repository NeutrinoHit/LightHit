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
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`r_i`                ``radii_m[i]``, radial rows,         m
                           logarithmic in practice
:math:`R`                  ``radius_m``, glass radius           m
:math:`x_j`                angular row ``j`` of a branch,       1
                           :math:`j/(J - 1)`
:math:`u_k`                time node :math:`k\,u_{max}/(K-1)`   1
:math:`u_{max}`            ``metadata['time_u_max']``           1
:math:`f,\ m`              Cherenkov field (0, 2) and arrival   1
                           moment (10)
:math:`Q_{fm}`             ``*_charge[i, j, f, m]``             1
:math:`F_{fm}(u_k)`        ``*_cdf[i, j, k, f, m]``             1
:math:`I_{fm}(u_k)`        ``*_integral[i, j, k, f, m]``        1
:math:`\sigma_f(r)`        :func:`lighthit.receiver_first_rows.spectral_scale`  1/m\ :sup:`2`
=========================  ===================================  ==================

``*`` is ``hit`` (pencils whose line enters the glass, ``hit_nodes`` rows)
or ``miss`` (``miss_nodes`` rows). The tables hold the charge, the cumulative
charge at the times :math:`t_k = t_f + w\sinh u_k` and its time primitive,
per photon of each field and per moment, divided by :math:`\sigma_f` at the
row radius; the steps and formulas of a row are in
:mod:`lighthit.receiver_first_rows`.

Method
------
Building (:meth:`FirstEntryAtlas.build`):

1. **Optics and radii**: the bands as arrays
   (:func:`lighthit.receiver_first_rows.optical_tables`); radii outside the
   glass, increasing.
2. **Common time grid**: :math:`u_{max}` from the longest path extent of a
   missing pencil at any radius
   (:func:`lighthit.receiver_first_rows.miss_path_extent`,
   :func:`lighthit.receiver_first_rows.shared_time_extent`).
3. **Rows**: :func:`lighthit.receiver_first_rows.atlas_row` for every
   radius and angular row of both branches, then the time primitive
   (:func:`lighthit.receiver_first_rows.time_primitive`).

Reading: :meth:`FirstEntryAtlas.moments` reads one pencil in numpy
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
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from .receiver import SphereSurface
from .receiver_first_rows import (BRANCHES, MOMENTS, QuadratureRule, atlas_row, bilinear_rows, checked_radii,
                                  glass_radius, miss_path_extent, optical_tables, profile_at_times, row_direction,
                                  shared_time_extent, spectral_scale, table_cell, time_map, time_primitive,
                                  window_average)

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
        :mod:`lighthit.receiver_first_rows`); it sets :math:`S_{max}`,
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
        Charge arrived by every time edge.
    """
    charge: np.ndarray
    cdf: np.ndarray


@dataclass(frozen=True)
class GroupResponse:
    """Charge and time bins of the pencil groups of one OM (:meth:`FirstEntryAtlas.sum_groups`).

    Attributes
    ----------
    charge : float
        Charge, before the collection area.
    bins : (E - 1,) array
        Charge per time bin.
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
def theta_cells(minimum: float, ratio: float) -> ThetaCells:
    r"""Tables of the angle cells of relative width ``ratio`` above ``minimum`` rad.

    :math:`2 + \lfloor\ln(\pi/\theta_{min})/\ln(1 + q)\rfloor` cells up to
    :math:`\pi` (:mod:`lighthit._receiver_angle_cells`).

    Parameters
    ----------
    minimum : float
        :math:`\theta_{min}`, rad (``merge_theta_min``).
    ratio : float
        :math:`q` (``merge_theta_ratio``).

    Returns
    -------
    ThetaCells

    Example
    -------
    >>> cells = theta_cells(2e-3, 0.08)
    >>> len(cells.thresholds)
    96
    """
    from ._receiver_angle_cells import build_theta_bit_lut, build_theta_thresholds
    log_ratio = math.log1p(ratio)
    bins = 2 + int(math.log(math.pi / minimum) / log_ratio)
    thresholds = build_theta_thresholds(minimum, log_ratio, bins)
    lut, first = build_theta_bit_lut(minimum, thresholds)
    return ThetaCells(thresholds=thresholds, lut=lut, first=first)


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
        HG asymmetry.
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
        ``seconds`` and, for parallel builds, ``builder_sha256`` and
        ``parallel_workers``.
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

    @classmethod
    def build(cls, *, radii_m: np.ndarray, surface: SphereSurface, g: float, tables: dict,
              config: FirstEntryAtlasConfig | None = None, receiver: int = 0,
              progress: Callable[[int, int], None] | None = None,
              time_u_max: float | None = None) -> FirstEntryAtlas:
        r"""Build the atlas (steps 1-3 of the module docstring).

        Parameters
        ----------
        radii_m : (I,) array
            Increasing radial rows outside the glass, m.
        surface : SphereSurface
            The glass.
        g : float
            HG asymmetry, :math:`|g| < 1`.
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
        config = config or FirstEntryAtlasConfig()
        tables = optical_tables(tables)
        R = glass_radius(surface, receiver)
        radii = checked_radii(radii_m, R)
        if not np.isfinite(g) or abs(g) >= 1:
            raise ValueError('finite HG g in (-1,1) required')
        # 1. optics and radii (above)
        began = perf_counter()
        total = len(radii) * (config.hit_nodes + config.miss_nodes)
        done = 0
        largest_tail = 0.

        # 2. one time grid for all rows
        maximum_extent = max(miss_path_extent(r=r, R=R, g=g, tables=tables, relative=config.tail_relative_bound)
                             for r in radii)
        required = shared_time_extent(maximum_extent, R, tables)
        u_max = required if time_u_max is None else float(time_u_max)
        if not np.isfinite(u_max) or u_max < required:
            raise ValueError('shared time coordinate does not cover the declared path extent')
        u_grid = np.linspace(0., u_max, config.time_nodes)

        # 3. the folded rows of both branches, then their primitive in u
        data = {}
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            charge = np.zeros((len(radii), count, 2, MOMENTS))
            cdf = np.zeros((len(radii), count, config.time_nodes, 2, MOMENTS))
            for i, r in enumerate(radii):
                for j, x in enumerate(np.linspace(0., 1., count)):
                    row = atlas_row(surface, r=r, branch=branch, x=x, g=g, tables=tables, config=config,
                                    u_grid=u_grid, receiver=receiver)
                    charge[i, j] = row.charge
                    cdf[i, j] = row.cdf
                    largest_tail = max(largest_tail, row.scaled_tail)
                    done += 1
                    if progress is not None:
                        progress(done, total)
            data[branch + '_charge'] = charge
            data[branch + '_cdf'] = cdf
            data[branch + '_integral'] = time_primitive(cdf, u_max)
        metadata = dict(schema=SCHEMA, seconds=perf_counter() - began, rows=total,
                        maximum_scaled_tail_bound=largest_tail, time_u_max=u_max,
                        maximum_path_extent_m=float(maximum_extent), convergence_verified=False)
        return cls(radii_m=radii.copy(), radius_m=R, g=float(g), tables=tables, config=config,
                   metadata=metadata, **data)

    def moments(self, r: float, theta: float, time_edges_ns: np.ndarray = (), *,
                clock_width_ns: float = 0.) -> AtlasMoments:
        r"""Charge and cumulative charge of one pencil (steps 7-9), the numpy reference of :meth:`sum_groups`.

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
        time = np.asarray(time_edges_ns, float)
        if not self.radii_m[0] <= r <= self.radii_m[-1] or not np.isfinite(theta) or not 0 <= theta <= np.pi:
            raise ValueError('query outside atlas geometry')
        if time.ndim != 1 or not np.isfinite(time).all() or (len(time) and (len(time) < 2
                                                                           or np.any(np.diff(time) <= 0))):
            raise ValueError('finite increasing time edges required')
        if not np.isfinite(clock_width_ns) or clock_width_ns < 0:
            raise ValueError('finite nonnegative source clock width required')

        # reading, steps 7-9 of lighthit.receiver_first_rows; 7. the cell
        cell = table_cell(radii_m=self.radii_m, R=self.radius_m, r=r, theta=theta,
                          angular_rows=dict(hit=self.hit_charge.shape[1], miss=self.miss_charge.shape[1]))
        scale = spectral_scale(r, self.radius_m, self.tables)

        # 8. charge
        charge = bilinear_rows(getattr(self, cell.branch + '_charge'), cell) * scale[:, None]
        if not len(time):
            return AtlasMoments(charge=charge, cdf=np.zeros((0, 2, MOMENTS)))

        # 9. the profile at the edges, or averaged over the clock window
        time_axis = time_map(r=r, R=self.radius_m, theta=theta, g=self.g,
                             speed_max=float(np.max(self.tables['speed'])))
        row = bilinear_rows(getattr(self, cell.branch + '_cdf'), cell)
        u_max = self.metadata['time_u_max']
        if clock_width_ns == 0:
            cdf = profile_at_times(row=row, times=time, time_axis=time_axis, u_max=u_max) * scale[None, :, None]
        else:
            prefix = bilinear_rows(getattr(self, cell.branch + '_integral'), cell)
            cdf = (window_average(row=row, prefix=prefix, times=time, window_ns=clock_width_ns, time_axis=time_axis,
                                  u_max=u_max)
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
        sources = (self.hit_cdf, self.miss_cdf)
        if any(array.flags.writeable for array in sources):
            return None
        identity = tuple((id(array), array.shape, array.strides) for array in sources)
        from ._receiver_first_lookup import time_cdf_rows
        needed = time_cdf_rows(radii=radii, angles=angles, clocks=clocks, spreads=spreads, log_radii=log_radii,
                               R=self.radius_m, g=self.g, speed=float(np.max(self.tables['speed'])),
                               maximum=self.metadata['time_u_max'], edges=edges, prepared=cells)
        if not np.any(needed):
            return None
        with _TIME_LAYOUT_LOCK:
            cache = getattr(self, '_time_layout_cache', None)
            if cache is None or cache[0] != identity:
                self._time_layout_cache = (identity, None)
                from ._memory import available_bytes
                try:
                    if sum(array.nbytes for array in sources) > available_bytes():
                        return None
                    arrays = tuple(np.empty(np.moveaxis(array, 2, -1).shape, dtype=array.dtype)
                                   for array in sources)
                except (MemoryError, OSError, RuntimeError):
                    return None
                views = tuple(array.view() for array in arrays)
                for view in views:
                    view.setflags(write=False)
                cache = (identity, (arrays, views, np.zeros_like(needed)))
                self._time_layout_cache = cache
            if cache[1] is None:
                return None
            arrays, views, ready = cache[1]
            for branch in range(2):
                for row in np.flatnonzero(needed[branch] & ~ready[branch]):
                    arrays[branch][row] = np.moveaxis(sources[branch][row], 1, -1)
                    ready[branch, row] = True
            return views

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
        from . import _receiver_first_lookup as lookup
        from .receiver_time import quadratic_rule
        radii = np.asarray(radii, float)
        angles = np.asarray(angles, float)
        clocks = np.asarray(clocks, float)
        spreads = np.asarray(spreads, float)
        moments = np.asarray(moments, float)
        edges = np.asarray(time_edges_ns, float)
        if (radii.ndim != 1 or angles.shape != radii.shape or clocks.shape != radii.shape
                or spreads.shape != radii.shape or moments.shape != (len(radii), 2, MOMENTS)
                or any(not np.isfinite(a).all() for a in (radii, angles, clocks, spreads, moments))
                or np.any(spreads < 0)):
            raise ValueError('one finite geometry/clock and two-field moment row per group required')
        if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (len(edges) < 2
                                                                             or np.any(np.diff(edges) <= 0))):
            raise ValueError('provide no edges or increasing finite time edges')
        tables = self.tables
        if quadratic_time:
            panels = quadratic_rule(self.config.time_nodes, self.metadata['time_u_max'])
            if not panels.monotone:
                raise ValueError('quadratic time panels are not monotone; use exact CDF lookup')
            sinh_u, linear, quadratic, total_variation = (panels.sinh_u, panels.linear, panels.quadratic,
                                                          panels.total_variation)
        else:
            sinh_u = linear = quadratic = total_variation = np.empty(0)
        log_radii = np.log(self.radii_m)
        layout = None
        if contiguous_time and len(edges):
            layout = self._time_layout(radii=radii, angles=angles, clocks=clocks, spreads=spreads, edges=edges,
                                       log_radii=log_radii, cells=cells)
        hit_cdf, miss_cdf = (self.hit_cdf, self.miss_cdf) if layout is None else layout
        result = lookup.sum_groups(
            radii=radii, angles=angles, clocks=clocks, spreads=spreads, moments=moments, edges=edges,
            log_radii=log_radii, R=self.radius_m, g=self.g, mu=tables['mut'], mus=tables['mus'],
            s0w=tables['s0w'], s2w=tables['s2w'], speed_max=float(np.max(tables['speed'])),
            maximum=self.metadata['time_u_max'], hit_charge=self.hit_charge, hit_cdf=hit_cdf,
            hit_integral=self.hit_integral, miss_charge=self.miss_charge, miss_cdf=miss_cdf,
            miss_integral=self.miss_integral, quadratic_time=bool(quadratic_time), sinh_u=sinh_u,
            quadratic_a=linear, quadratic_b=quadratic, quadratic_tv=total_variation,
            time_major=layout is not None, prepared=cells)
        return GroupResponse(charge=result.charge, bins=result.bins, guard_refinements=int(result.guards),
                             contiguous_time=layout is not None)

    def pencil_groups(self, pencils: dict, receiver: np.ndarray, look: np.ndarray, polynomial: np.ndarray,
                      config: PromptConfig, *, origin_ns: float = 0., covariance_order: int = 3,
                      covariance_tolerance: float = 1e-4, selected: np.ndarray | None = None,
                      radial_only: bool = False, radius_range: tuple | None = None) -> PencilGrouping:
        r"""The groups of the pencils seen from one OM, on the cells of the grouping settings.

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
            Pencils of :func:`lighthit.prompt_pencils.compress`; their shape
            (``_first_entry_shape``) is added on the first call.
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
            Gauss-Hermite nodes per axis of a wide group.
        covariance_tolerance : float
            Relative angular variance above which a group is wide.
        selected : (P,) bool array, optional
            Only these pencils (the hierarchy of parent pixels is then not
            used).
        radial_only : bool
            Screening rule for wide groups.
        radius_range : tuple of float, optional
            Pencils outside :math:`[r_{min}, r_{max}]` (m) are skipped; the
            radial rows of the atlas otherwise.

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
        """
        from ._prompt_numba import pencil_shape
        from ._receiver_first_groups import pencil_groups
        receiver = np.asarray(receiver, float)
        look = np.asarray(look, float)
        polynomial = np.asarray(polynomial, float)
        if (receiver.shape != (3,) or look.shape != (3,) or not math.isfinite(receiver.sum())
                or not math.isfinite(look.sum()) or not abs(math.sqrt(float(look @ look)) - 1.) <= 1e-12):
            raise ValueError('one finite receiver and unit propagation look required')
        if polynomial.ndim != 1 or not 1 <= len(polynomial) <= 4 or not math.isfinite(polynomial.sum()):
            raise ValueError('finite cubic acceptance required')
        if (isinstance(covariance_order, (bool, np.bool_)) or not isinstance(covariance_order, (int, np.integer))
                or covariance_order < 1 or not np.isfinite(covariance_tolerance) or covariance_tolerance < 0):
            raise ValueError('positive covariance quadrature order and nonnegative tolerance required')
        if not np.isfinite(origin_ns):
            raise ValueError('finite source clock origin required')
        if len(polynomial) < 4:
            polynomial = np.concatenate((polynomial, np.zeros(4 - len(polynomial))))
        shape = pencils.get('_first_entry_shape')
        if shape is None:
            shape = pencil_shape(pencils['direction'], pencils['major'], pencils['pos_cov'])
            pencils['_first_entry_shape'] = shape
        rule = normal_rule(covariance_order)
        nodes = rule.nodes
        weights = rule.weights
        cells = theta_cells(float(config.merge_theta_min), float(config.merge_theta_ratio))
        selected_indices = None if selected is None else np.flatnonzero(np.asarray(selected, bool)).astype(np.int64)
        hierarchy = pencils.get('hierarchy_parent') if selected is None else None
        next_node = pencils.get('next_node') if hierarchy is not None else None
        representatives = pencils.get('_first_entry_geometry_representatives')
        geometry_count = 0 if representatives is None else len(representatives)
        geometry_ids = None if geometry_count == 0 else pencils['_first_entry_geometry_ids']
        if radial_only:
            from ._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, inverse_angle_rule
            rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
            nodes, weights = rule.tangent, rule.weighted_sec2
        # pencils outside the radial range of the tables that read the groups are skipped
        if radius_range is None:
            r_min, r_max = float(self.radii_m[0]), float(self.radii_m[-1])
        else:
            r_min, r_max = map(float, radius_range)
        hierarchy_time_var = pencils.get('hierarchy_time_var') if '_hierarchy_time_spread_ns' in pencils else None
        try:
            groups = pencil_groups(
                receiver=receiver, look=look, origin=float(origin_ns), position=pencils['position'],
                direction=pencils['direction'], w0=pencils['w0'], w2=pencils['w2'], clocks=pencils['time'],
                major=pencils['major'], var_major=pencils['var_major'], var_minor=pencils['var_minor'],
                shape=shape, polynomial=polynomial, R=self.radius_m, radial_log_step=float(config.merge_log_r),
                clock_step=float(config.merge_tau_ns), theta_min=float(config.merge_theta_min),
                theta_ratio=float(config.merge_theta_ratio), speed_ref=float(np.max(self.tables['speed'])),
                gauss_x=nodes, gauss_w=weights, covariance_tolerance=float(covariance_tolerance),
                selected=selected_indices, radial_only=bool(radial_only), hierarchy_parent=hierarchy,
                next_node=next_node,
                hierarchy_smoothing=float(pencils.get('_hierarchy_smoothing', config.smoothing_factor)),
                theta_thresholds=cells.thresholds, theta_lut=cells.lut, theta_first=cells.first,
                geometry_ids=geometry_ids, geometry_count=geometry_count, hierarchy_time_var=hierarchy_time_var,
                hierarchy_time_var_max=float(pencils.get('_hierarchy_time_spread_ns', 0.)) ** 2,
                r_min=r_min, r_max=r_max)
        except ValueError as error:
            if not radial_only or not str(error).startswith('finite radial quadrature'):
                raise
            refined = self.pencil_groups(pencils=pencils, receiver=receiver, look=look, polynomial=polynomial,
                                         config=config, origin_ns=origin_ns,
                                         covariance_order=covariance_order,
                                         covariance_tolerance=covariance_tolerance, selected=selected,
                                         radius_range=radius_range)
            refined.metadata['radial_refined'] = True
            return refined
        metadata = dict(groups=len(groups.radii), source_pencils=len(pencils['w0']),
                        cached_emission_geometries=geometry_count, covariance_samples=int(groups.shape_samples),
                        covariance_order=int(covariance_order), pencils_inside_glass=int(groups.inside),
                        pencils_outside_atlas=int(groups.outside), receiver_reference='first-entry',
                        covariance_rule='finite radial two-node' if radial_only else 'positive tangent cubature')
        return PencilGrouping(groups=groups, metadata=metadata)

    def validate(self, *, tables: dict, surface: SphereSurface, g: float, receiver: int = 0) -> None:
        """Refuse optics, a glass radius or a phase function other than those of the atlas.

        Parameters
        ----------
        tables : dict
            Optics of the kernel (:func:`lighthit.receiver_first_rows.optical_tables`).
        surface : SphereSurface
            The glass of the detector.
        g : float
            HG asymmetry of the medium.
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
        from ._portable import same_values
        actual = optical_tables(tables)
        R = glass_radius(surface, receiver)
        if not same_values(actual, self.tables) or not same_values([R, float(g)], [self.radius_m, self.g]):
            raise ValueError('first-entry Q1 atlas belongs to another optical/receiver contract')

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
        metadata = dict(self.metadata, radius_m=self.radius_m, g=self.g,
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
            raise ValueError('invalid first-entry Q1 atlas contract')
        config = FirstEntryAtlasConfig(**metadata['config'])
        tables = optical_tables(metadata['tables'])
        arrays = {name: np.load(directory / (name + '.npy'), allow_pickle=False, mmap_mode='r' if mmap else None)
                  for name in ARRAY_NAMES}
        radii = arrays['radii_m']
        R = float(metadata['radius_m'])
        if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
                or np.any(np.diff(radii) <= 0) or radii[0] <= R):
            raise ValueError('invalid first-entry Q1 radius grid')
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            if (arrays[branch + '_charge'].shape != (len(radii), count, 2, MOMENTS)
                    or arrays[branch + '_cdf'].shape != (len(radii), count, config.time_nodes, 2, MOMENTS)):
                raise ValueError('invalid first-entry Q1 payload dimensions')
            if arrays[branch + '_integral'].shape != arrays[branch + '_cdf'].shape:
                raise ValueError('invalid first-entry Q1 time primitive')
        return cls(radius_m=R, g=float(metadata['g']), tables=tables, config=config, metadata=metadata, **arrays)

    @classmethod
    def build_parallel(cls, *, radii_m: np.ndarray, surface: SphereSurface, g: float, tables: dict,
                       output: str | Path, config: FirstEntryAtlasConfig | None = None, jobs: int = 1,
                       progress: Callable[[int, int], None] | None = None, overwrite: bool = False,
                       keep_blocks: bool = True) -> FirstEntryAtlas:
        """Build the atlas in radial jobs on worker processes and join them into ``output``.

        Every job is an atlas of a few radii (:func:`lighthit._table_checkpoint.radial_blocks`)
        on the :math:`u_{max}` of all radii, so the joined arrays are bit for
        bit those of :meth:`build`. A job already joined, or already written
        by the same builder (:func:`builder_fingerprint`), the same settings,
        :math:`u_{max}`, radii and optics, is not built again.

        Parameters
        ----------
        radii_m, surface, g, tables, config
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
        from ._table_checkpoint import JoinedArrays, radial_blocks, run_blocks
        config = config or FirstEntryAtlasConfig()
        tables = optical_tables(tables)
        if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
            raise ValueError('one explicit SphereSurface radius required')
        R = float(surface.radius_m)
        radii = checked_radii(radii_m, R)
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('jobs must be a positive integer')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / 'manifest.json'
        if manifest.exists():
            if not overwrite:
                raise FileExistsError(f'{manifest} already exists')
            if not (output / 'build-progress.json').exists():
                raise ValueError('legacy completed atlas needs a new output directory')
        began = perf_counter()
        blocks = radial_blocks(len(radii))
        workers = min(jobs, len(blocks))

        # one time coordinate for all jobs
        extent = max(miss_path_extent(r=r, R=R, g=g, tables=tables, relative=config.tail_relative_bound) for r in radii)
        u_max = shared_time_extent(extent, R, tables)
        arguments = [dict(radii=radii[block], radius=R, g=g, tables=tables, config=asdict(config), maximum=u_max,
                          output=str(output / 'blocks' / f'{number:04d}'))
                     for number, block in enumerate(blocks)]
        shapes = {}
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            shapes[branch + '_charge'] = (len(radii), count, 2, MOMENTS)
            shapes[branch + '_cdf'] = (len(radii), count, config.time_nodes, 2, MOMENTS)
            shapes[branch + '_integral'] = (len(radii), count, config.time_nodes, 2, MOMENTS)
        shapes = {name: shapes[name] for name in ARRAY_NAMES[1:]}
        contract = dict(radii=radii.tolist(), radius=R, g=g, config=asdict(config), maximum=u_max,
                        tables={name: value.tolist() for name, value in tables.items()},
                        builder=builder_fingerprint())
        joined = JoinedArrays(output, shapes, contract)
        arrays = joined.arrays
        if manifest.exists():
            manifest.unlink()
        largest_tail = 0.
        completed = 0
        builders = set()

        def account(number: int, metadata: dict) -> None:
            """Count a finished job and check that all jobs share one builder."""
            nonlocal largest_tail, completed
            largest_tail = max(largest_tail, metadata['maximum_scaled_tail_bound'])
            builders.add(metadata['builder_sha256'])
            completed += len(blocks[number])
            if len(builders) != 1:
                raise ValueError('radial blocks were built by different numerical sources')

        def merge(number: int, metadata: dict) -> None:
            """Copy the rows of a finished job into the joined atlas."""
            part = FirstEntryAtlas.load(arguments[number]['output'])
            joined.merge(number, blocks[number], {name: getattr(part, name) for name in arrays}, metadata=metadata)
            account(number, metadata)
            if not keep_blocks:
                joined.discard(arguments[number]['output'])
            if progress is not None:
                progress(completed, len(radii))

        pending = []
        for number in range(len(blocks)):
            if joined.contains(number, blocks[number]):
                account(number, joined.metadata(number))
            else:
                pending.append(number)
        run_blocks(build=build_radial_block, arguments=arguments, pending=pending, workers=workers, merge=merge)
        for array in arrays.values():
            array.flush()
        np.save(output / 'radii_m.npy', radii, allow_pickle=False)
        metadata = dict(schema=SCHEMA, seconds=perf_counter() - began,
                        rows=len(radii) * (config.hit_nodes + config.miss_nodes), parallel_workers=workers,
                        maximum_scaled_tail_bound=largest_tail, time_u_max=u_max,
                        maximum_path_extent_m=float(extent), builder_sha256=next(iter(builders)),
                        convergence_verified=False)
        atlas = cls(radii_m=radii, radius_m=R, g=float(g), tables=tables, config=config, metadata=metadata,
                    **arrays)
        atlas._save_metadata(output)
        return cls.load(output)


def builder_fingerprint() -> str:
    """SHA-256 of the code that builds a row: the profile, the fold, the row steps and the build.

    It covers the files of :mod:`lighthit.receiver_first`,
    :mod:`lighthit.receiver_first_fold` and
    :mod:`lighthit._receiver_first_numba`, the source of
    :meth:`FirstEntryAtlas.build` and of the row functions of
    :mod:`lighthit.receiver_first_rows` (steps 1-6) and the numpy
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
    from . import _receiver_first_numba, receiver_first, receiver_first_fold
    from ._table_checkpoint import source_fingerprint
    files = [module.__file__ for module in (receiver_first, receiver_first_fold, _receiver_first_numba)]
    functions = (FirstEntryAtlas.build, atlas_row, row_direction, miss_path_extent, time_map, shared_time_extent,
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
                            g=arguments['g'])
            return stored.metadata
    atlas = FirstEntryAtlas.build(radii_m=arguments['radii'], surface=SphereSurface(arguments['radius']),
                                  g=arguments['g'], tables=arguments['tables'], config=config,
                                  time_u_max=arguments['maximum'])
    atlas.metadata['builder_sha256'] = fingerprint
    atlas.save(output)
    return atlas.metadata
