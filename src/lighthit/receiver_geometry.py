r"""The order-1 geometry of a unit glass sphere, before the attenuation of any band.

Why
---
The atlas of :mod:`lighthit.receiver_first_atlas` is folded over one
spectrum and one glass radius. A source radiating in part of the spectrum,
the band tables (:mod:`lighthit.receiver_first_spectral`) and the tables of
the primary track (:mod:`lighthit.receiver_segment`) need the profile before
any attenuation. In glass radii that profile depends only on the distance
:math:`\rho = r/R`, the angle :math:`\theta` and :math:`g`; it is stored
once here and folded with each band by closed formulas
(:mod:`lighthit._receiver_geometry_fold`).

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`\rho_i`             ``radii_unit[i]``, radial rows       glass radii
:math:`x_j`                angular coordinate of row ``j``      1
                           (:func:`lighthit.receiver_first_rows.row_direction`)
:math:`g`                  ``g``, HG asymmetry                  1
:math:`S`                  photon path from the pencil start    glass radii
:math:`F(S)`               cumulative profile of the unit       1/glass radius
                           sphere, ten moments
                           (:func:`lighthit.receiver_first.first_entry_profile`)
:math:`D(S)`               :math:`\rho F(S)`, stored            1
:math:`S_k`                :math:`\rho - 1 + w\sinh u_k`,       glass radii
                           path grid
:math:`w`                  path scale                           glass radii
                           (:func:`lighthit._receiver_geometry_lookup.unit_path_width`)
:math:`u_{max}`            ``path_u_max``                       1
:math:`\epsilon_{max}`     ``max_excess_unit``, longest         glass radii
                           excess path of a missing pencil
:math:`S_e`                path to the glass entry of a         glass radii
                           hitting pencil
:math:`S_{end}`            :math:`\sqrt{\rho^2 - 1}` (hit),     glass radii
                           :math:`\rho + \epsilon_{max}` (miss)
=========================  ===================================  ==================

Method
------
Building (:meth:`ReceiverGeometry.build`), for every :math:`\rho_i` and
angular row :math:`x_j` of each branch:

1. **Row direction**: :math:`\theta_j` and :math:`\cos\theta_j` of
   :func:`lighthit.receiver_first_rows.row_direction` with :math:`R = 1`.
2. **Profile**: :math:`F` of the unit sphere to :math:`S_{end}` (the hit
   end one float beyond the tangent, so that the tangent node is inside).
3. **Path grid**: :math:`u_k` uniform on :math:`[0, u_{max}]`,
   :math:`u_{max} \ge \operatorname{asinh}(\rho_{max} + \epsilon_{max})`, so
   that :math:`S_k` reaches :math:`S_{end}` for every row (:math:`w \ge 1`).
4. **Rows**: :math:`D(S_k)` from the PCHIP of :math:`F` (clipped to the
   profile), the total :math:`D(S_{end})` and, for a hitting pencil,
   :math:`D(S_e)`, :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}`,
   where the profile has a kink.

Reading, for a pencil at :math:`r, \theta` and a glass radius :math:`R`
(:meth:`ReceiverGeometry.profile`):

5. **Cell**: bilinear in :math:`\ln\rho` and :math:`x`
   (:func:`lighthit.receiver_first_rows.angular_coordinate`).
6. **Profile**: :math:`D/\rho` at the nodes below :math:`S_{end}`, then the
   total, with :math:`S_e` inserted; in metres :math:`S R` and
   :math:`F/R`. Nodes that coincide in metres keep the last value.
7. **Fold** (:meth:`ReceiverGeometry.fold`): the PCHIP of the profile
   folded with :math:`\mu_t, \mu_s, v` of one band and a clock window
   (:func:`lighthit._receiver_geometry_fold.fold_coefficients`). A
   missing pencil has light beyond :math:`S_{end}`; it is at most
   :math:`\mu_s\,2\pi p_{max}\,e^{-\mu_t S_{end}}/R` per unit moment, with
   :math:`p_{max} = (1 + |g|)/(4\pi(1 - |g|)^2)` the largest HG value.
8. **Groups** (:meth:`ReceiverGeometry.sum_groups`): steps 5-7 compiled for
   the groups of one OM and every band
   (:func:`lighthit._receiver_geometry_lookup.sum_geometry_groups`).

``tests/test_receiver_geometry.py`` checks the fold against direct
profiles (charge and bins within 3 %) and the compiled sum of step 8
against the fold (charge within 0.1 %, bins within 0.3 %).

Files: one ``.npy`` per array and ``manifest.json``.
:meth:`ReceiverGeometry.build_parallel` builds radial jobs on worker
processes; a finished job is reused only with the same builder
(:func:`builder_fingerprint`: this file, :mod:`lighthit.receiver_first`, its
compiled kernels and :mod:`lighthit.receiver_first_rows`).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.interpolate import PchipInterpolator

from .receiver import SphereSurface
from .receiver_first import first_entry_profile
from .receiver_first_rows import (BRANCHES, MOMENTS, TableCell, angular_coordinate, bilinear_rows, glass_radius,
                                  hg_phase_extremes, optical_tables, row_direction)

if TYPE_CHECKING:
    from ._receiver_geometry_lookup import GeometryBins

#: Schema of the manifest.
SCHEMA = 'lighthit/first-entry-geometry/1'

#: Arrays of a geometry, one ``.npy`` file each.
ARRAY_NAMES = ('radii_unit', 'hit_cdf', 'hit_total', 'hit_entry', 'miss_cdf', 'miss_total')


@dataclass(frozen=True)
class ReceiverGeometryConfig:
    """Resolution of the geometry.

    Attributes
    ----------
    hit_nodes, miss_nodes : int
        Angular rows of the two branches; the defaults are those of
        :class:`lighthit.receiver_first_atlas.FirstEntryAtlasConfig`.
    path_grid_nodes : int
        Nodes :math:`S_k` of the stored path grid; the default is the time
        grid of the atlas (the glass bundle stores 513).
    path_nodes, path_order, scatter_order : int
        Resolution of every profile
        (:func:`lighthit.receiver_first.first_entry_profile`); the glass
        bundle builds with ``path_nodes=256``, the measurement of 128
        against 256 is quoted at
        :class:`lighthit.receiver_first_atlas.FirstEntryAtlasConfig`.
    """
    hit_nodes: int = 33
    miss_nodes: int = 97
    path_grid_nodes: int = 257
    path_nodes: int = 256
    path_order: int = 8
    scatter_order: int = 16

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 2:
                raise ValueError(f'{key} must be an integer >=2')


@dataclass(frozen=True)
class GeometryProfile:
    """Cumulative profile of one pencil in metres (:meth:`ReceiverGeometry.profile`).

    Attributes
    ----------
    path_m : (P,) array
        Path nodes, m.
    cumulative_m_inv : (P, 10) array
        :math:`F` at the nodes, 1/m.
    """
    path_m: np.ndarray
    cumulative_m_inv: np.ndarray


@dataclass(frozen=True)
class GeometryFold:
    """Order 1 of one pencil in one band (:meth:`ReceiverGeometry.fold`).

    Attributes
    ----------
    charge : (10,) array
        Charge per moment, before yield, acceptance and area.
    cdf : (T, 10) array
        Cumulative charge at the time edges.
    tail_bound : float
        Bound per unit moment of the light beyond :math:`S_{end}` (0 for a
        hitting pencil).
    """
    charge: np.ndarray
    cdf: np.ndarray
    tail_bound: float


def geometry_path_width(rho: float, theta: float, g: float) -> float:
    r"""Step 3: the path scale :math:`w` of a row, in glass radii (numpy).

    The formula of
    :func:`lighthit._receiver_geometry_lookup.unit_path_width`, in the same
    order of operations.

    Parameters
    ----------
    rho : float
        :math:`\rho = r/R`.
    theta : float
        Angle, rad.
    g : float
        HG asymmetry.

    Returns
    -------
    float

    Example
    -------
    >>> float(geometry_path_width(10.0, np.pi, 0.9))
    6.0
    """
    return 1 + .5 * rho * abs(np.sin(theta)) * (1 - abs(g)) / (1 + abs(g)) + .25 * rho * (1 - np.cos(theta))


def entry_path(rho: float, theta: float) -> float:
    r"""Step 4: :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}`, the path to the glass entry.

    In numpy; the compiled lookup has its twin
    (:func:`lighthit._receiver_geometry_lookup.unit_entry_path`), because
    ``np.sin`` and ``math.sin`` may differ in the last bit.

    Parameters
    ----------
    rho : float
        :math:`\rho = r/R`.
    theta : float
        Angle of a hitting pencil, rad.

    Returns
    -------
    float

    Example
    -------
    >>> float(entry_path(3.0, 0.0))
    2.0
    """
    impact = rho * np.sin(theta)
    return rho * np.cos(theta) - np.sqrt(max(0., 1 - impact * impact))


def tail_bound(r_m: float, theta: float, R: float, g: float, scattering_per_m: float, extinction_per_m: float,
               path_end_m: float) -> float:
    r"""Step 7: :math:`\mu_s\,2\pi p_{max}\,e^{-\mu_t S_{end}}/R` for a missing pencil, 0 for a hitting one.

    In numpy, with :math:`p_{max}` of
    :func:`lighthit.receiver_first_rows.hg_phase_extremes`; the compiled
    lookup has its twin (:func:`lighthit._receiver_geometry_lookup.unit_tail_bound`),
    because numpy and Numba may differ in the last bit of :math:`(1 - |g|)^2`.

    Parameters
    ----------
    r_m, theta : float
        Distance (m) and angle (rad).
    R, g : float
        Glass radius (m) and HG asymmetry.
    scattering_per_m, extinction_per_m : float
        :math:`\mu_s` and :math:`\mu_t`, 1/m.
    path_end_m : float
        :math:`S_{end}`, m.

    Returns
    -------
    float

    Example
    -------
    >>> tail_bound(r_m=1.0, theta=0.1, R=0.2, g=0.9, scattering_per_m=0.02, extinction_per_m=0.1, path_end_m=10.0)
    0.0
    """
    alpha = np.arcsin(R / r_m)
    phase_max = hg_phase_extremes(g).maximum
    return (0. if theta <= alpha
            else scattering_per_m * 2 * np.pi * phase_max / R * np.exp(-extinction_per_m * path_end_m))


@dataclass
class ReceiverGeometry:
    r"""The geometry rows of the unit sphere.

    Attributes
    ----------
    radii_unit : (I,) array
        :math:`\rho_i`, increasing, above 1.
    g : float
        HG asymmetry.
    max_excess_unit : float
        :math:`\epsilon_{max}`.
    config : ReceiverGeometryConfig
        Resolution.
    path_u_max : float
        :math:`u_{max}`.
    hit_cdf, miss_cdf : (I, J, K, 10) arrays
        :math:`D(S_k)`.
    hit_total, miss_total : (I, J, 10) arrays
        :math:`D(S_{end})`.
    hit_entry : (I, J, 10) array
        :math:`D(S_e)`.
    """
    radii_unit: np.ndarray
    g: float
    max_excess_unit: float
    config: ReceiverGeometryConfig
    path_u_max: float
    hit_cdf: np.ndarray
    hit_total: np.ndarray
    hit_entry: np.ndarray
    miss_cdf: np.ndarray
    miss_total: np.ndarray

    def __post_init__(self):
        r = np.asarray(self.radii_unit, float)
        if (r.ndim != 1 or len(r) < 2 or not np.isfinite(r).all() or np.any(np.diff(r) <= 0) or r[0] <= 1
                or not np.isfinite(self.g) or abs(self.g) >= 1
                or not np.isfinite(self.max_excess_unit) or self.max_excess_unit <= 0
                or not np.isfinite(self.path_u_max)
                or self.path_u_max < np.arcsinh(r[-1] + self.max_excess_unit)):
            raise ValueError('invalid unit-sphere geometry contract')
        for branch in BRANCHES:
            count = self.config.hit_nodes if branch == 'hit' else self.config.miss_nodes
            if (getattr(self, branch + '_cdf').shape != (len(r), count, self.config.path_grid_nodes, MOMENTS)
                    or getattr(self, branch + '_total').shape != (len(r), count, MOMENTS)):
                raise ValueError('invalid geometry array shape')
        if self.hit_entry.shape != (len(r), self.config.hit_nodes, MOMENTS):
            raise ValueError('invalid hit-entry shape')

    @classmethod
    def build(cls, *, radii_unit: np.ndarray, g: float, max_excess_unit: float,
              config: ReceiverGeometryConfig | None = None, path_u_max: float | None = None,
              progress: Callable[[int, int], None] | None = None) -> ReceiverGeometry:
        """Profiles of every row (steps 1-4).

        Parameters
        ----------
        radii_unit : (I,) array
            :math:`\\rho_i`, increasing, above 1.
        g : float
            HG asymmetry.
        max_excess_unit : float
            :math:`\\epsilon_{max}`, glass radii.
        config : ReceiverGeometryConfig, optional
            Resolution.
        path_u_max : float, optional
            :math:`u_{max}`; the smallest allowed by default.
        progress : callable, optional
            Called with (rows done, rows).

        Returns
        -------
        ReceiverGeometry

        Example
        -------
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> geometry.hit_cdf.shape
        (2, 3, 9, 10)
        """
        config = config or ReceiverGeometryConfig()
        radii = np.asarray(radii_unit, float)
        if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
                or np.any(np.diff(radii) <= 0) or radii[0] <= 1):
            raise ValueError('increasing unit-sphere radii >1 required')
        if not np.isfinite(g) or abs(g) >= 1 or not np.isfinite(max_excess_unit) or max_excess_unit <= 0:
            raise ValueError('finite HG g and positive declared excess-path extent required')
        required = float(np.arcsinh(radii[-1] + max_excess_unit))
        maximum = required if path_u_max is None else float(path_u_max)
        if not np.isfinite(maximum) or maximum < required:
            raise ValueError('shared path grid too short')
        u = np.linspace(0., maximum, config.path_grid_nodes)
        rows = len(radii) * (config.hit_nodes + config.miss_nodes)
        data = {}
        done = 0
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            cdf = np.zeros((len(radii), count, len(u), MOMENTS))
            total = np.zeros((len(radii), count, MOMENTS))
            entry = np.zeros_like(total)
            for i, r in enumerate(radii):
                for j, x in enumerate(np.linspace(0., 1., count)):
                    # 1. the direction of the row
                    direction = row_direction(r=r, R=1., branch=branch, x=x)
                    # 2. the profile to the end of the path
                    extent = (np.nextafter(np.sqrt((r - 1) * (r + 1)), np.inf) if branch == 'hit'
                              else r + max_excess_unit)
                    profile = first_entry_profile(SphereSurface(1.), distance_m=r, direction_cosine=direction.cosine,
                                                  g=g, max_path_m=extent, path_nodes=config.path_nodes,
                                                  path_order=config.path_order, scatter_order=config.scatter_order)
                    curve = PchipInterpolator(profile.path_m, profile.cumulative_m_inv, axis=0)
                    # 3. the path grid
                    width = geometry_path_width(r, direction.theta, g)
                    nodes = np.clip(r - 1 + width * np.sinh(u), profile.path_m[0], profile.path_m[-1])
                    # 4. the rows
                    cdf[i, j] = curve(nodes) * r
                    total[i, j] = profile.cumulative_m_inv[-1] * r
                    if branch == 'hit':
                        # S_e from the cosine of the row, which puts it on its side of the
                        # edge; entry_path reads it from the angle of a pencil
                        cosine = direction.cosine
                        impact = r * np.sqrt((1 - cosine) * (1 + cosine))
                        hit_path = r * cosine - np.sqrt(max(0., 1 - impact * impact))
                        entry[i, j] = curve(np.clip(hit_path, profile.path_m[0], profile.path_m[-1])) * r
                    done += 1
                    if progress is not None:
                        progress(done, rows)
            data[branch + '_cdf'] = cdf
            data[branch + '_total'] = total
            if branch == 'hit':
                data['hit_entry'] = entry
        return cls(radii_unit=radii.copy(), g=float(g), max_excess_unit=float(max_excess_unit), config=config,
                   path_u_max=maximum, **data)

    def profile(self, distance_m: float, theta: float, surface: SphereSurface, *, receiver: int = 0) -> GeometryProfile:
        """The interpolated profile of one pencil in metres (steps 5-6).

        Parameters
        ----------
        distance_m : float
            :math:`r`, m.
        theta : float
            Angle, rad.
        surface : SphereSurface
            The glass.
        receiver : int
            Receiver of ``surface`` with several radii.

        Returns
        -------
        GeometryProfile

        Example
        -------
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> profile = geometry.profile(2.3, 2.0, SphereSurface(0.2))
        >>> bool(np.all(np.diff(profile.path_m) > 0)), round(float(profile.path_m[-1]), 6)
        (True, 12.3)
        """
        if not isinstance(surface, SphereSurface):
            raise ValueError('SphereSurface required')
        R = glass_radius(surface, receiver)
        r = float(distance_m) / R
        theta = float(theta)
        if not self.radii_unit[0] <= r <= self.radii_unit[-1] or not 0 <= theta <= np.pi:
            raise ValueError('source geometry outside unit-sphere atlas')

        # 5. the cell
        hit = theta <= np.arcsin(1 / r)
        branch = 'hit' if hit else 'miss'
        x = angular_coordinate(r=r, R=1., theta=theta, branch=branch)
        grid = np.log(self.radii_unit)
        i = np.clip(np.searchsorted(grid, np.log(r)) - 1, 0, len(grid) - 2)
        values = getattr(self, branch + '_cdf')
        coordinate = x * (values.shape[1] - 1)
        j = min(int(coordinate), values.shape[1] - 2)
        cell = TableCell(branch=branch, i=i, j=j,
                         radial_fraction=np.clip((np.log(r) - grid[i]) / (grid[i + 1] - grid[i]), 0., 1.),
                         angular_fraction=coordinate - j)

        # 6. the nodes below the end, the total, the entry
        cumulative = bilinear_rows(values, cell) / r
        total = bilinear_rows(getattr(self, branch + '_total'), cell) / r
        width = geometry_path_width(r, theta, self.g)
        paths = r - 1 + width * np.sinh(np.linspace(0., self.path_u_max, self.config.path_grid_nodes))
        extent = np.sqrt((r - 1) * (r + 1)) if hit else r + self.max_excess_unit
        interior = paths < extent
        paths = np.r_[paths[interior], extent]
        cumulative = np.concatenate((cumulative[interior], total[None, :]), axis=0)
        if hit:
            entry = entry_path(r, theta)
            if paths[0] < entry < paths[-1]:
                index = np.searchsorted(paths, entry)
                paths = np.insert(paths, index, entry)
                cumulative = np.insert(cumulative, index, bilinear_rows(self.hit_entry, cell) / r, axis=0)
        physical = paths * R
        if np.any(np.diff(physical) == 0):
            # nodes that coincide in metres keep the last value
            _, first = np.unique(physical, return_index=True)
            keep = np.r_[first[1:] - 1, len(paths) - 1]
            keep[0] = 0
            physical = physical[keep]
            cumulative = cumulative[keep]
        return GeometryProfile(path_m=physical, cumulative_m_inv=cumulative / R)

    def fold(self, distance_m: float, theta: float, surface: SphereSurface, *, extinction_per_m: float,
             scattering_per_m: float, speed_m_per_ns: float, time_edges_ns: np.ndarray = (),
             clock_width_ns: float = 0., receiver: int = 0) -> GeometryFold:
        """Order 1 of one pencil in one band, before yield, acceptance and area (step 7).

        Parameters
        ----------
        distance_m, theta, surface, receiver
            As in :meth:`profile`.
        extinction_per_m, scattering_per_m : float
            :math:`\\mu_t` and :math:`\\mu_s`, 1/m.
        speed_m_per_ns : float
            :math:`v`, m/ns.
        time_edges_ns : (T,) array
            Time edges from the emission, ns.
        clock_width_ns : float
            Width of a uniform clock, ns.

        Returns
        -------
        GeometryFold

        Example
        -------
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> folded = geometry.fold(2.3, 2.0, SphereSurface(0.2), extinction_per_m=0.1, scattering_per_m=0.02,
        ...     speed_m_per_ns=0.22, time_edges_ns=np.array([0.0, 1e6]))
        >>> bool(np.allclose(folded.cdf[-1], folded.charge)), folded.tail_bound > 0
        (True, True)
        """
        from ._receiver_geometry_fold import fold_coefficients
        extinction = float(extinction_per_m)
        scattering = float(scattering_per_m)
        speed = float(speed_m_per_ns)
        times = np.asarray(time_edges_ns, float)
        width = float(clock_width_ns)
        if (not np.isfinite([extinction, scattering, speed, width]).all() or extinction <= 0
                or not 0 <= scattering <= extinction or speed <= 0 or width < 0):
            raise ValueError('positive extinction/speed, valid scattering and nonnegative clock width required')
        if times.ndim != 1 or not np.isfinite(times).all() or (len(times) and (len(times) < 2
                                                                             or np.any(np.diff(times) <= 0))):
            raise ValueError('increasing finite time edges required')
        profile = self.profile(distance_m, theta, surface, receiver=receiver)
        coefficients = np.ascontiguousarray(PchipInterpolator(profile.path_m, profile.cumulative_m_inv, axis=0).c)
        folded = fold_coefficients(path=profile.path_m, coeff=coefficients, extinction_per_m=extinction,
                                   scattering_per_m=scattering, speed_m_per_ns=speed,
                                   edges=times, clock_width=width)
        bound = tail_bound(r_m=distance_m, theta=theta, R=glass_radius(surface, receiver), g=self.g,
                           scattering_per_m=scattering, extinction_per_m=extinction, path_end_m=profile.path_m[-1])
        return GeometryFold(charge=folded.charge, cdf=folded.cdf, tail_bound=float(bound))

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: np.ndarray = (), *, surface: SphereSurface,
                   tables: dict) -> GeometryBins:
        """Charge, time bins and tail bound of the groups of one OM over the given bands (step 8).

        Parameters
        ----------
        radii, angles, clocks, spreads, moments
            Groups, as in :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`.
        time_edges_ns : (E,) array
            Bin edges, ns; none for the charge only.
        surface : SphereSurface
            One glass radius.
        tables : dict
            Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).

        Returns
        -------
        lighthit._receiver_geometry_lookup.GeometryBins

        Example
        -------
        ``tests/test_receiver_geometry.py`` compares it with :meth:`fold`
        group by group.
        """
        from ._receiver_geometry_lookup import sum_geometry_groups
        optics = optical_tables(tables)
        r = np.asarray(radii, float)
        angles = np.asarray(angles, float)
        clocks = np.asarray(clocks, float)
        spreads = np.asarray(spreads, float)
        moments = np.asarray(moments, float)
        edges = np.asarray(time_edges_ns, float)
        if (r.ndim != 1 or angles.shape != r.shape or clocks.shape != r.shape or spreads.shape != r.shape
                or moments.shape != (len(r), 2, MOMENTS)
                or any(not np.isfinite(x).all() for x in (r, angles, clocks, spreads, moments))
                or np.any(spreads < 0) or np.any(angles < 0) or np.any(angles > np.pi)):
            raise ValueError('finite group geometry, clocks and two-field moments required')
        if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
            raise ValueError('one explicit sphere radius required')
        if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (len(edges) < 2
                                                                             or np.any(np.diff(edges) <= 0))):
            raise ValueError('increasing finite time edges required')
        R = float(surface.radius_m)
        return sum_geometry_groups(radii=r, angles=angles, clocks=clocks, spreads=spreads, moments=moments,
                                   edges=edges, R=R, g=self.g, log_radii=np.log(self.radii_unit * R),
                                   maximum=self.path_u_max, max_excess=self.max_excess_unit, hit_cdf=self.hit_cdf,
                                   hit_total=self.hit_total, hit_entry=self.hit_entry, miss_cdf=self.miss_cdf,
                                   miss_total=self.miss_total, extinction_per_m=optics['mut'],
                                   scattering_per_m=optics['mus'], speed_m_per_ns=optics['speed'], s0w=optics['s0w'],
                                   s2w=optics['s2w'])

    def save(self, directory: str | Path) -> None:
        """Write one ``.npy`` per array and ``manifest.json``.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        None

        Example
        -------
        ``tests/test_receiver_geometry.py`` saves and loads a geometry.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ARRAY_NAMES:
            np.save(directory / (name + '.npy'), getattr(self, name), allow_pickle=False)
        metadata = dict(schema=SCHEMA, g=self.g, max_excess_unit=self.max_excess_unit, config=asdict(self.config),
                        path_u_max=self.path_u_max, convergence_verified=False)
        (directory / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')

    @classmethod
    def build_parallel(cls, *, radii_unit: np.ndarray, g: float, max_excess_unit: float, output: str | Path,
                       config: ReceiverGeometryConfig | None = None, jobs: int = 1, overwrite: bool = False,
                       progress: Callable[[int, int], None] | None = None,
                       keep_blocks: bool = True) -> ReceiverGeometry:
        """Build radial jobs on worker processes on one shared path grid and join them into ``output``.

        A job already joined or written by the same builder
        (:func:`builder_fingerprint`) with the same inputs is not built
        again.

        Parameters
        ----------
        radii_unit, g, max_excess_unit, config
            As in :meth:`build`.
        output : str or Path
            Folder of the joined geometry; ``blocks/`` holds the jobs.
        jobs : int
            Worker processes.
        overwrite : bool
            Continue an interrupted build in ``output``.
        progress : callable, optional
            Called with (radii done, radii) after every job.
        keep_blocks : bool
            Keep the folders of the jobs.

        Returns
        -------
        ReceiverGeometry
            Loaded from ``output``.

        Example
        -------
        ``tests/test_receiver_geometry.py`` builds on two workers and
        compares with :meth:`build`.
        """
        from ._table_checkpoint import JoinedArrays, radial_blocks, run_blocks
        config = config or ReceiverGeometryConfig()
        r = np.asarray(radii_unit, float)
        if r.ndim != 1 or len(r) < 2 or np.any(np.diff(r) <= 0) or r[0] <= 1 or not np.isfinite(r).all():
            raise ValueError('increasing unit-sphere radii >1 required')
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('positive integer worker count required')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / 'manifest.json'
        if manifest.exists():
            if not overwrite:
                raise FileExistsError(str(manifest))
            if not (output / 'build-progress.json').exists():
                raise ValueError('legacy completed atlas needs a new output directory')
        maximum = float(np.arcsinh(r[-1] + max_excess_unit))
        blocks = radial_blocks(len(r))
        workers = min(jobs, len(blocks))
        shapes = {}
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            shapes[branch + '_cdf'] = (len(r), count, config.path_grid_nodes, MOMENTS)
            shapes[branch + '_total'] = (len(r), count, MOMENTS)
        shapes['hit_entry'] = (len(r), config.hit_nodes, MOMENTS)
        joined = JoinedArrays(output, shapes, dict(radii=r.tolist(), g=g, excess=max_excess_unit,
                                                   config=asdict(config), maximum=maximum,
                                                   builder=builder_fingerprint()))
        arrays = joined.arrays
        if manifest.exists():
            manifest.unlink()
        arguments = [dict(radii_unit=r[block], g=g, max_excess_unit=max_excess_unit, config=asdict(config),
                          path_u_max=maximum, output=str(output / 'blocks' / f'{number:04d}'))
                     for number, block in enumerate(blocks)]
        complete = sum(len(blocks[number]) for number in range(len(blocks)) if joined.contains(number, blocks[number]))

        def merge(number: int, result: None) -> None:
            """Copy the rows of a finished job into the joined geometry (the job returns nothing)."""
            nonlocal complete
            block = cls.load(arguments[number]['output'])
            joined.merge(number, blocks[number], {name: getattr(block, name) for name in arrays})
            if not keep_blocks:
                joined.discard(arguments[number]['output'])
            complete += len(block.radii_unit)
            if progress is not None:
                progress(complete, len(r))

        pending = [number for number in range(len(blocks)) if not joined.contains(number, blocks[number])]
        run_blocks(build=build_geometry_block, arguments=arguments, pending=pending, workers=workers, merge=merge)
        for array in arrays.values():
            array.flush()
        # the joined arrays are written; only the manifest is left
        np.save(output / 'radii_unit.npy', r, allow_pickle=False)
        metadata = dict(schema=SCHEMA, g=float(g), max_excess_unit=float(max_excess_unit), config=asdict(config),
                        path_u_max=maximum, convergence_verified=False, builder_sha256=builder_fingerprint())
        manifest.write_text(json.dumps(metadata, indent=2) + '\n')
        return cls.load(output)

    @classmethod
    def load(cls, directory: str | Path, *, mmap: bool = True) -> ReceiverGeometry:
        """Read a geometry, memory-mapped by default.

        Parameters
        ----------
        directory : str or Path
            Folder written by :meth:`save` or :meth:`build_parallel`.
        mmap : bool
            Memory-map the arrays.

        Returns
        -------
        ReceiverGeometry

        Example
        -------
        ``tests/test_receiver_geometry.py`` saves and loads a geometry.
        """
        directory = Path(directory)
        metadata = json.loads((directory / 'manifest.json').read_text())
        if metadata['schema'] != SCHEMA:
            raise ValueError('unknown geometry atlas schema')
        arrays = {name: np.load(directory / (name + '.npy'), allow_pickle=False, mmap_mode='r' if mmap else None)
                  for name in ARRAY_NAMES}
        return cls(g=metadata['g'], max_excess_unit=metadata['max_excess_unit'],
                   config=ReceiverGeometryConfig(**metadata['config']), path_u_max=metadata['path_u_max'], **arrays)


def builder_fingerprint() -> str:
    """SHA-256 of the files that build a geometry row.

    It covers this file, :mod:`lighthit.receiver_first`,
    :mod:`lighthit._receiver_first_numba` and
    :mod:`lighthit.receiver_first_rows` (the row directions).

    Returns
    -------
    str

    Example
    -------
    >>> len(builder_fingerprint())
    64
    """
    from . import _receiver_first_numba, receiver_first, receiver_first_rows
    from ._table_checkpoint import source_fingerprint
    return source_fingerprint([__file__] + [module.__file__ for module in (receiver_first, _receiver_first_numba,
                                                                           receiver_first_rows)])


def build_geometry_block(arguments: dict) -> None:
    """Build one radial job of :meth:`ReceiverGeometry.build_parallel` into its folder, unless it is there.

    Parameters
    ----------
    arguments : dict
        Keywords of :meth:`ReceiverGeometry.build` (``config`` as a dict)
        and ``output``.

    Returns
    -------
    None

    Example
    -------
    Called in worker processes by :meth:`ReceiverGeometry.build_parallel`.
    """
    options = dict(arguments)
    output = Path(options.pop('output'))
    config = ReceiverGeometryConfig(**options.pop('config'))
    fingerprint = builder_fingerprint()
    if (output / 'manifest.json').exists():
        metadata = json.loads((output / 'manifest.json').read_text())
        stored = ReceiverGeometry.load(output)
        if (metadata.get('builder_sha256') == fingerprint and config == stored.config
                and np.array_equal(stored.radii_unit, options['radii_unit'])
                and stored.g == options['g'] and stored.max_excess_unit == options['max_excess_unit']
                and stored.path_u_max == options['path_u_max']):
            return
    geometry = ReceiverGeometry.build(**options, config=config)
    geometry.save(output)
    path = output / 'manifest.json'
    metadata = json.loads(path.read_text())
    metadata['builder_sha256'] = fingerprint
    path.write_text(json.dumps(metadata, indent=2) + '\n')

