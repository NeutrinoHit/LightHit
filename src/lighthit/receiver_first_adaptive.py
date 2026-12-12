r"""A coarse time grid of the order-1 atlas, refined group by group to a bound of the bin error.

Why
---
Reading the time profile of a pencil group costs one interpolation per node
of the time grid (:func:`lighthit._receiver_first_lookup.sum_groups`); the
atlas of the routes has 257 nodes, and most groups are faint. Here the atlas
gets a second, coarse time grid (every ``stride``-th node), with a stored
bound of the error of the coarse grid in any set of time bins. A route
reads the groups on the coarse grid and moves the groups with the largest
bounds to the fine grid until the sum of the bounds fits its budget: the
error of the bins is bounded, and only the groups that need it pay for the
fine grid.

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`u_k`                fine time nodes,                     1
                           :math:`k\,u_{max}/(K - 1)`
:math:`s`                  ``stride``                           1
:math:`F_{fm}(u_k)`        fine profile of a row                1
:math:`\tilde F_{fm}(u)`   coarse profile: :math:`F` at         1
                           :math:`u_{sk}`, linear between
:math:`e_{fm}`             ``*_error``, total variation of      1
                           :math:`F - \tilde F`
:math:`V^c_k,\ V^f_k`      bounds of the quadratic panels       1
                           (:func:`lighthit.receiver_time.quadratic_rule`)
                           of the coarse and fine grids
:math:`c_{fm}`             coefficient of a group               1/m\ :sup:`2`
                           (moment times scale)
:math:`q`                  charge of a group                    charge
:math:`B`                  budget of the bin error              charge
=========================  ===================================  ==================

Method
------
Building (:meth:`AdaptiveFirstEntry.of`):

1. **Coarse grid**: :math:`\tilde F` keeps every ``stride``-th node of the
   fine profile; the charge tables are shared, so the charge does not
   change.
2. **Time error** (:func:`time_grid_error`): for every row, field and moment

   .. math:: e_{fm} = \sum_k \big|\Delta_k (F_{fm} - \tilde F_{fm})\big| ,

   the total variation of the difference, exact because both profiles are
   linear between the fine nodes. The bins of any disjoint time intervals
   differ by at most :math:`e`; a uniform clock window is a positive average
   and cannot raise it. For a smooth profile on panels of width
   :math:`H = s\,\Delta u`,
   :math:`e \approx \tfrac H4\int |F''|\,du` (first order in :math:`H`;
   ``tests/test_order1_tables.py``).
3. **Quadratic bounds** (:func:`quadratic_deposition_bounds`):
   :math:`\sum_k |\Delta_k F|\,V_k` on both grids, when the quadratic panels
   of both grids increase; they mark the tables that may deposit whole
   panels.

Reading (:meth:`AdaptiveFirstEntry.sum_groups`), for the groups of one OM:

4. **Charge and bounds**
   (:func:`lighthit._receiver_first_lookup.charge_and_time_bounds`): every
   group's charge :math:`q` and coarse bound
   :math:`\sum_{fm} |c_{fm}|\,e_{fm}` (interpolated like the charge).
5. **Budget**: :math:`B = B_{abs} + \epsilon\,|\sum q|`.
6. **Levels**: with quadratic panels
   (:func:`lighthit.receiver_time.time_levels`) the coarse bound plus
   :math:`\max_k V^c_k\,|q|`, the fine bound :math:`\max_k V^f_k\,|q|`,
   and the exact fine lookup (no bound); without them, groups go from the
   coarse to the fine grid, largest bound first
   (:func:`lighthit.receiver_time.greedy_count`), until the sum of the
   bounds left is at most :math:`B`. A budget of zero reads every group on
   the fine grid exactly.
7. **Bins**: each level reads its groups
   (:meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`) and
   the bins are added in the order of the levels.

For 1000 random groups in the synthetic water, stride 4 and a budget of
0.002 of the charge, the bound left is 2.0e-3 and the actual bin L1 error
5.0e-5 of the charge (``python scripts/order1_tables.py``, section 4): the
bound is safe by a factor of 40.

The bound is relative to the fine time grid, not to the exact transport:
the angular and radial interpolation and the grouping have their own
errors (``docs/order1-tables.md``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from .receiver_first_atlas import FirstEntryAtlas, GroupResponse
from .receiver_first_rows import BRANCHES, MOMENTS, time_primitive
from .receiver_first_spectral import BAND_RELATIVE_TOLERANCE

#: Optics compared to decide that the coarse and the fine table share their cells.
OPTICS = ('mut', 'mus', 'speed', 's0w', 's2w')


@dataclass(frozen=True)
class QuadraticBounds:
    """Bounds of the quadratic time panels of one branch (:func:`quadratic_deposition_bounds`).

    Attributes
    ----------
    coarse, fine : (I, J, 2, 10) arrays
        :math:`\\sum_k |\\Delta_k F|\\,V_k` on the coarse and the fine grid.
    """
    coarse: np.ndarray
    fine: np.ndarray


@dataclass(frozen=True)
class AdaptiveResponse:
    """Charge, time bins and the record of the refinement (:meth:`AdaptiveFirstEntry.sum_groups`).

    Attributes
    ----------
    charge : float
        Charge of the groups, before the collection area.
    bins : (E - 1,) array
        Charge per time bin.
    numerics : dict
        ``coarse_groups``, ``fine_groups``, ``bin_l1_bound`` (the bound of the
        bins' L1 error left), ``bin_l1_budget`` and the node counts; with
        quadratic panels also ``exact_groups``, ``guard_refinements`` and
        ``quadratic_time``. Written into the numerics of the route.
    """
    charge: float
    bins: np.ndarray
    numerics: dict


def atlas_signature(atlas: FirstEntryAtlas) -> str:
    """SHA-256 of what the time errors of a coarse grid depend on: the fine atlas.

    It covers the radius, :math:`g`, the settings, the optics, the builder
    fingerprint, :math:`u_{max}` and the radial rows of the fine atlas.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The fine atlas.

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
    >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
    >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
    ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]), config=config)
    >>> len(atlas_signature(atlas))
    64
    """
    record = dict(radius=atlas.radius_m, g=atlas.g, config=asdict(atlas.config),
                  tables={name: value.tolist() for name, value in atlas.tables.items()},
                  builder=atlas.metadata.get('builder_sha256'), time_u_max=atlas.metadata['time_u_max'])
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())
    digest.update(atlas.radii_m.tobytes())
    return digest.hexdigest()


def time_grid_error(fine: np.ndarray, stride: int) -> np.ndarray:
    r"""Step 2: :math:`e = \sum_k |\Delta_k(F - \tilde F)|`, the coarse profile linear between every ``stride``-th node.

    Parameters
    ----------
    fine : (I, J, K, 2, 10) array
        Fine profiles :math:`F(u_k)`; ``K - 1`` a multiple of ``stride``.
    stride : int
        :math:`s`.

    Returns
    -------
    (I, J, 2, 10) array
        :math:`e`, in the units of :math:`F`.

    Example
    -------
    A profile linear in :math:`u` has no error; :math:`u^2` on [0, 1] with
    one coarse panel errs by :math:`2\max|u^2 - u| = 1/2`:

    >>> u = np.linspace(0.0, 1.0, 9)[None, None, :, None, None] * np.ones((1, 1, 9, 2, 10))
    >>> float(time_grid_error(u, 8).max()), float(time_grid_error(u**2, 8)[0, 0, 0, 0])
    (0.0, 0.5)
    """
    count = fine.shape[2]
    count_coarse = (count - 1) // stride + 1
    position = np.arange(count) / stride
    low = np.minimum(position.astype(int), count_coarse - 2)
    fraction = position - low
    coarse = np.ascontiguousarray(fine[:, :, ::stride])
    error = np.empty(fine.shape[:2] + fine.shape[3:])
    for i in range(len(fine)):
        reconstructed = (np.take(coarse[i], low, axis=1) * (1 - fraction)[None, :, None, None]
                         + np.take(coarse[i], low + 1, axis=1) * fraction[None, :, None, None])
        delta = fine[i] - reconstructed
        error[i] = np.sum(abs(np.diff(delta, axis=1)), axis=1)
    return error


def quadratic_deposition_bounds(fine: np.ndarray, stride: int, u_max: float) -> QuadraticBounds | None:
    r"""Step 3: :math:`\sum_k |\Delta_k F|\,V_k` on the coarse and the fine grid, or None.

    None when the quadratic panels of either grid do not increase
    (:attr:`lighthit.receiver_time.QuadraticPanels.monotone`): such tables
    are read exactly.

    Parameters
    ----------
    fine : (I, J, K, 2, 10) array
        Fine profiles.
    stride : int
        :math:`s`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    QuadraticBounds or None

    Example
    -------
    >>> u = np.linspace(0.0, 4.0, 9)[None, None, :, None, None] * np.ones((1, 1, 9, 2, 10))
    >>> bounds = quadratic_deposition_bounds(u, 2, u_max=4.0)
    >>> bounds.coarse.shape, bool(np.all(bounds.fine >= 0))
    ((1, 1, 2, 10), True)
    """
    from .receiver_time import quadratic_rule
    count = fine.shape[2]
    coarse_rule = quadratic_rule((count - 1) // stride + 1, u_max)
    fine_rule = quadratic_rule(count, u_max)
    if not (coarse_rule.monotone and fine_rule.monotone):
        return None
    coarse_bound = np.empty(fine.shape[:2] + fine.shape[3:])
    fine_bound = np.empty_like(coarse_bound)
    for i in range(len(fine)):
        coarse = np.ascontiguousarray(fine[i, :, ::stride])
        coarse_bound[i] = np.sum(abs(np.diff(coarse, axis=1)) * coarse_rule.total_variation[None, :, None, None],
                                 axis=1)
        fine_bound[i] = np.sum(abs(np.diff(fine[i], axis=1)) * fine_rule.total_variation[None, :, None, None],
                               axis=1)
    return QuadraticBounds(coarse=coarse_bound, fine=fine_bound)


@dataclass
class AdaptiveFirstEntry:
    """The fine atlas, its coarse time grid and the time errors of the coarse grid.

    Attributes
    ----------
    fine : FirstEntryAtlas
        The atlas with the fine time grid.
    coarse : FirstEntryAtlas
        The same rows on every ``stride``-th time node; the charge tables
        are those of ``fine``.
    hit_error, miss_error : (I, J, 2, 10) arrays
        :math:`e_{fm}` of the two branches (step 2).
    hit_deposition_coarse, hit_deposition_fine, miss_deposition_coarse, miss_deposition_fine : arrays or None
        Bounds of step 3; None when the quadratic panels are not used.
        Stored as ``<branch>_quad_<grid>.npy``, the names of the bundles.
    """
    fine: FirstEntryAtlas
    coarse: FirstEntryAtlas
    hit_error: np.ndarray
    miss_error: np.ndarray
    hit_deposition_coarse: np.ndarray | None = None
    hit_deposition_fine: np.ndarray | None = None
    miss_deposition_coarse: np.ndarray | None = None
    miss_deposition_fine: np.ndarray | None = None

    @classmethod
    def of(cls, fine: FirstEntryAtlas, *, stride: int = 4) -> AdaptiveFirstEntry:
        """The coarse time grid of ``fine`` and its error bounds (steps 1-3).

        Parameters
        ----------
        fine : FirstEntryAtlas
            The atlas.
        stride : int
            Every ``stride``-th node of the fine time grid; it must divide
            the number of fine intervals. The default 4 takes the 257 nodes
            of the routes to 65.

        Returns
        -------
        AdaptiveFirstEntry

        Example
        -------
        >>> from lighthit.receiver import SphereSurface
        >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]), config=config)
        >>> adaptive = AdaptiveFirstEntry.of(atlas, stride=2)
        >>> adaptive.coarse.hit_cdf.shape, adaptive.hit_error.shape
        ((2, 3, 5, 2, 10), (2, 3, 2, 10))
        """
        count = fine.config.time_nodes
        if (isinstance(stride, (bool, np.bool_)) or not isinstance(stride, (int, np.integer))
                or stride < 1 or (count - 1) % stride):
            raise ValueError('stride must divide the fine time grid intervals')
        u_max = fine.metadata['time_u_max']
        data = {}
        errors = {}
        quadratic = {}
        for branch in BRANCHES:
            original = getattr(fine, branch + '_cdf')

            # 1. every stride-th node; the charge is shared
            coarse = np.ascontiguousarray(original[:, :, ::stride])
            data[branch + '_charge'] = getattr(fine, branch + '_charge')
            data[branch + '_cdf'] = coarse
            data[branch + '_integral'] = time_primitive(coarse, u_max)

            # 2. the total variation of the difference
            error = time_grid_error(original, stride)
            if not np.isfinite(error).all():
                raise FloatingPointError('nonfinite time interpolation error')
            errors[branch + '_error'] = error

            # 3. the bounds of the quadratic panels
            bounds = quadratic_deposition_bounds(original, stride, u_max)
            if bounds is not None:
                quadratic[branch + '_deposition_coarse'] = bounds.coarse
                quadratic[branch + '_deposition_fine'] = bounds.fine
        metadata = dict(fine.metadata, reference_time_nodes=count, time_stride=int(stride),
                        time_error_reference_sha256=atlas_signature(fine), convergence_verified=False,
                        quadratic_time=bool(quadratic))
        coarse_atlas = FirstEntryAtlas(radii_m=fine.radii_m, radius_m=fine.radius_m, g=fine.g, tables=fine.tables,
                                       config=replace(fine.config, time_nodes=(count - 1) // stride + 1),
                                       metadata=metadata, **data)
        return cls(fine=fine, coarse=coarse_atlas, **errors, **quadratic)

    def save(self, directory: str | Path) -> None:
        """Write the coarse atlas and the error arrays into ``directory``.

        Parameters
        ----------
        directory : str or Path
            Folder; the fine atlas is saved apart.

        Returns
        -------
        None

        Example
        -------
        ``tests/test_receiver_first_atlas.py`` saves and loads one.
        """
        directory = Path(directory)
        self.coarse.save(directory)
        np.save(directory / 'hit_time_error.npy', self.hit_error, allow_pickle=False)
        np.save(directory / 'miss_time_error.npy', self.miss_error, allow_pickle=False)
        if self.hit_deposition_coarse is not None:
            for branch in BRANCHES:
                for grid in ('coarse', 'fine'):
                    np.save(directory / (branch + '_quad_' + grid + '.npy'),
                            getattr(self, branch + '_deposition_' + grid), allow_pickle=False)

    @classmethod
    def load(cls, directory: str | Path, *, fine: FirstEntryAtlas) -> AdaptiveFirstEntry:
        """Read the coarse atlas of ``fine`` and its errors.

        Refuses errors made from another fine atlas
        (:func:`atlas_signature`) and arrays of the wrong shape, negative
        or not finite.

        Parameters
        ----------
        directory : str or Path
            Folder written by :meth:`save`.
        fine : FirstEntryAtlas
            The fine atlas.

        Returns
        -------
        AdaptiveFirstEntry

        Example
        -------
        ``tests/test_receiver_first_atlas.py`` saves and loads one.
        """
        directory = Path(directory)
        coarse = FirstEntryAtlas.load(directory)
        if coarse.metadata.get('time_error_reference_sha256') != atlas_signature(fine):
            raise ValueError('coarse time errors belong to another fine receiver table')
        errors = {branch + '_error': np.load(directory / (branch + '_time_error.npy'), allow_pickle=False,
                                             mmap_mode='r')
                  for branch in BRANCHES}
        for branch in BRANCHES:
            error = errors[branch + '_error']
            if (error.shape != getattr(coarse, branch + '_charge').shape or not np.isfinite(error).all()
                    or np.any(error < 0)):
                raise ValueError('invalid time interpolation bounds')
            if coarse.metadata.get('quadratic_time'):
                for grid in ('coarse', 'fine'):
                    value = np.load(directory / (branch + '_quad_' + grid + '.npy'), allow_pickle=False,
                                    mmap_mode='r')
                    if value.shape != error.shape or not np.isfinite(value).all() or np.any(value < 0):
                        raise ValueError('invalid deposition bounds')
                    errors[branch + '_deposition_' + grid] = value
        return cls(fine=fine, coarse=coarse, **errors)

    def _shares_cells(self) -> bool:
        """Whether the coarse and the fine atlas have the same radii, angular rows, glass and optics.

        Then the cells found on the coarse charge tables serve the fine
        lookup too. Cached for the pair of atlases.
        """
        coarse = self.coarse
        key = (id(coarse), id(self.fine))
        cached = self.__dict__.get('_shared_geometry')
        if cached is None or cached[0] != key:
            shared = (coarse.radius_m == self.fine.radius_m and coarse.g == self.fine.g
                      and coarse.radii_m.dtype == self.fine.radii_m.dtype
                      and np.array_equal(coarse.radii_m, self.fine.radii_m)
                      and coarse.hit_charge.shape[1] == self.fine.hit_charge.shape[1]
                      and coarse.miss_charge.shape[1] == self.fine.miss_charge.shape[1]
                      and all(np.array_equal(coarse.tables[name], self.fine.tables[name]) for name in OPTICS))
            cached = self.__dict__['_shared_geometry'] = (key, shared)
        return cached[1]

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: np.ndarray = (), *,
                   relative_tolerance: float = BAND_RELATIVE_TOLERANCE,
                   absolute_tolerance: float = 0.) -> AdaptiveResponse:
        r"""Charge and time bins of the groups of one OM, the bins within the budget of the fine time grid (steps 4-7).

        Parameters
        ----------
        radii, angles, clocks, spreads, moments
            Groups, as in :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`.
        time_edges_ns : (E,) array
            Bin edges, ns; none for the charge only.
        relative_tolerance : float
            :math:`\epsilon` of the budget, relative to the charge; the
            default is the band budget of the route
            (:data:`lighthit.receiver_first_spectral.BAND_RELATIVE_TOLERANCE`); the
            route passes
            :data:`lighthit.receiver_prompt.COMMON_RELATIVE_TOLERANCE` for
            the full spectrum.
        absolute_tolerance : float
            :math:`B_{abs}`, in the units of the charge (before the area);
            none by default.

        Returns
        -------
        AdaptiveResponse

        Example
        -------
        A zero budget reads every group exactly on the fine grid:

        >>> from lighthit.receiver import SphereSurface
        >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]), config=config)
        >>> moments = np.zeros((1, 2, 10))
        >>> moments[0, 0, 0] = 1.0
        >>> groups = dict(radii=np.array([2.5]), angles=np.array([1.0]), clocks=np.zeros(1), spreads=np.zeros(1),
        ...     moments=moments, time_edges_ns=np.arange(0.0, 60.0, 5.0))
        >>> exact = AdaptiveFirstEntry.of(atlas, stride=2).sum_groups(**groups, relative_tolerance=0.0)
        >>> bool(np.array_equal(exact.bins, atlas.sum_groups(**groups).bins)), exact.numerics['fine_groups']
        (True, 1)
        """
        from ._receiver_first_lookup import charge_and_time_bounds, charge_groups
        from .receiver_time import greedy_count, quadratic_rule, time_levels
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
            raise ValueError('finite group geometry, clocks and two-field moments required')
        if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (len(edges) < 2
                                                                             or np.any(np.diff(edges) <= 0))):
            raise ValueError('increasing finite time edges required')
        if (not np.isfinite(relative_tolerance) or relative_tolerance < 0
                or not np.isfinite(absolute_tolerance) or absolute_tolerance < 0):
            raise ValueError('nonnegative finite time tolerances required')
        coarse = self.coarse
        tables = coarse.tables
        shared = self._shares_cells()
        lookup = dict(radii=radii, angles=angles, moments=moments, log_radii=np.log(coarse.radii_m),
                      R=coarse.radius_m, g=coarse.g, mu=tables['mut'], mus=tables['mus'], s0w=tables['s0w'],
                      s2w=tables['s2w'], speed_max=float(np.max(tables['speed'])), hit_charge=coarse.hit_charge,
                      miss_charge=coarse.miss_charge)

        # the charge only
        if not len(edges):
            charges = charge_groups(**lookup)
            return AdaptiveResponse(charge=float(charges.sum()), bins=np.empty(0),
                                    numerics=dict(fine_groups=0, coarse_groups=len(radii), bin_l1_bound=0.))

        # 4. charge and coarse bound of every group
        result = charge_and_time_bounds(**lookup, hit_error=self.hit_error, miss_error=self.miss_error)
        charges, bounds, cells = result.charges, result.bounds, result.cells
        charge = float(charges.sum())

        # 5. the budget
        budget = absolute_tolerance + relative_tolerance * abs(charge)

        def read(atlas: FirstEntryAtlas, mask: np.ndarray, quadratic: bool) -> GroupResponse:
            """Step 7: the bins of the groups in ``mask`` on ``atlas``."""
            return atlas.sum_groups(radii=radii[mask], angles=angles[mask], clocks=clocks[mask],
                                    spreads=spreads[mask], moments=moments[mask], time_edges_ns=edges,
                                    quadratic_time=quadratic,
                                    cells=cells.select(mask) if atlas is coarse or shared else None)

        if self.hit_deposition_coarse is not None:
            # 6. levels: coarse quadratic, fine quadratic, fine exact
            coarse_panels = quadratic_rule(coarse.config.time_nodes, coarse.metadata['time_u_max'])
            fine_panels = quadratic_rule(self.fine.config.time_nodes, self.fine.metadata['time_u_max'])
            coarse_bound = bounds + np.max(coarse_panels.total_variation) * abs(charges)
            fine_bound = np.max(fine_panels.total_variation) * abs(charges)
            chosen = time_levels(coarse_bound, fine_bound, budget)

            # 7. the bins of every level
            bins = np.zeros(len(edges) - 1)
            guards = 0
            for level, atlas, quadratic in [(0, coarse, True), (1, self.fine, True), (2, self.fine, False)]:
                mask = chosen.level == level
                if np.any(mask):
                    response = read(atlas, mask, quadratic)
                    guards += response.guard_refinements
                    bins += response.bins
            numerics = dict(fine_groups=int(np.sum(chosen.level != 0)), coarse_groups=int(np.sum(chosen.level == 0)),
                            exact_groups=int(np.sum(chosen.level == 2)) + guards, guard_refinements=guards,
                            bin_l1_bound=chosen.remaining, bin_l1_budget=budget,
                            reference_time_nodes=self.fine.config.time_nodes,
                            coarse_time_nodes=coarse.config.time_nodes, quadratic_time=True)
            return AdaptiveResponse(charge=charge, bins=bins, numerics=numerics)

        # 6. the fine grid for the largest bounds
        remaining = float(bounds.sum())
        fine = np.zeros(len(radii), bool)
        if budget == 0:
            fine[:] = True
            remaining = 0.
        elif remaining > budget:
            order = np.argsort(bounds)[::-1]
            greedy = greedy_count(bounds[order], remaining, budget)
            remaining = greedy.remaining
            fine[order[:greedy.count]] = True

        # 7. the bins of the two grids
        bins = np.zeros(len(edges) - 1)
        for mask, atlas in [(fine, self.fine), (~fine, coarse)]:
            if np.any(mask):
                bins += read(atlas, mask, False).bins
        numerics = dict(fine_groups=int(fine.sum()), coarse_groups=int((~fine).sum()),
                        bin_l1_bound=max(0., remaining), bin_l1_budget=budget,
                        reference_time_nodes=self.fine.config.time_nodes, coarse_time_nodes=coarse.config.time_nodes)
        return AdaptiveResponse(charge=charge, bins=bins, numerics=numerics)
