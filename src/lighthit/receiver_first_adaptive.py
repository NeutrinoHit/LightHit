r"""A coarse time grid of the order-1 atlas, refined group by group to a bound of the bin error.

Why
---
Reading the time profile of a pencil group costs one interpolation per node
of the time grid (:func:`lighthit._receiver_first_lookup.sum_groups`); the
atlas of the routes has 257 nodes
(:attr:`lighthit.receiver_first_atlas.FirstEntryAtlasConfig.time_nodes`), and
most groups are faint. Here the atlas
gets a second, coarse time grid (every ``stride``-th node), with a stored
bound of the error of the coarse grid in any set of time bins. A route
reads the groups on the coarse grid and moves the groups with the largest
bounds to the fine grid until the sum of the bounds fits its budget: the
error of the bins is bounded, and only the groups that need it pay for the
fine grid.

Notation
--------
=========================  ===============================================  ==================
symbol                     name in the code                                 unit
=========================  ===============================================  ==================
:math:`u_k`                fine time nodes,                                 1
                           :math:`k\,u_{max}/(K - 1)`
:math:`s`                  ``stride``                                       1
:math:`F_{fm}(u_k)`        fine profile of a row                            1
:math:`\tilde F_{fm}(u)`   coarse profile: :math:`F` at                     1
                           :math:`u_{sk}`, linear between
:math:`e_{fm}`             ``*_error``, total variation of                  1
                           :math:`F - \tilde F`
:math:`V^c_k,\ V^f_k`      bounds of the quadratic panels                   1
                           (:func:`lighthit.receiver_time.quadratic_rule`,
                           ``total_variation``: the error of a
                           positive quadratic panel per unit of
                           CDF increment) of the coarse and
                           fine grids
:math:`c_{fm}`             coefficient of a group                           1/m\ :sup:`2`
                           (moment times scale)
:math:`q`                  charge of a group                                charge
:math:`B`                  budget of the bin error                          charge
:math:`B_{abs}`            ``absolute_tolerance``                           charge
:math:`\epsilon`           ``relative_tolerance``                           1
:math:`\mu_t,\ \mu_s`      ``tables['mut']``, ``tables['mus']``             1/m
                           (``mu``, ``mus`` in the kernels)
:math:`s_0,\ s_2`          ``tables['s0w']``, ``tables['s2w']``             1
                           (spectral weights of the two fields)
:math:`v`                  ``tables['speed']``                              m/ns
:math:`R`                  ``radius_m`` (``R`` in the kernels)              m
=========================  ===============================================  ==================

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
   panels. The arrays are stored (``<branch>_quad_<grid>.npy``) and
   saved into the compact bundles; reading tests only whether they exist
   (:attr:`AdaptiveFirstEntry.uses_quadratic_time`) and takes its bounds from
   the cruder :math:`\max_k V_k\,|q|`, which is never smaller, because the
   profile of a group is monotone in time and its increments add up to
   :math:`q`.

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
   the bins are added in the order of the levels. A quadratic panel is
   deposited whole only while its bound holds for the profile that is read;
   when it fails, the lookup reads that group exactly instead. Such a
   *guard refinement* is counted in ``guard_refinements`` and, because the
   group is then read exactly, also in ``exact_groups``.

For 1000 random groups in the synthetic water, stride 4 and a budget of
0.002 of the charge, the bound left is 2.0e-3 and the actual bin L1 error
5.0e-5 of the charge (``python scripts/order1_tables.py``, section 4): the
bound is safe by a factor of 40. The stride 4 is the one value measured
there; no other stride was compared.

The bound is relative to the fine time grid, not to the exact transport:
the angular and radial interpolation and the grouping have their own
errors (``docs/order1-tables.md``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from ._receiver_band_first import GroupColumns
from ._receiver_first_lookup import charge_and_time_bounds, charge_groups
from ._receiver_prompt_numba import SpectrumCharge
from .phase_functions import phase_record
from .receiver_first_atlas import FirstEntryAtlas, GroupResponse
from .receiver_first_rows import BRANCHES, time_primitive
from .receiver_first_spectral import (BAND_RELATIVE_TOLERANCE, PencilGroups, bin_budget, checked_edges,
                                      checked_groups, checked_tolerances)
from .receiver_time import greedy_count, quadratic_rule, time_levels

#: Optics compared to decide that the coarse and the fine table share their cells.
OPTICS = ('mut', 'mus', 'speed', 's0w', 's2w')

#: Levels of a group, the values of :attr:`lighthit.receiver_time.TimeLevels.level`.
COARSE_QUADRATIC = 0
FINE_QUADRATIC = 1
FINE_EXACT = 2

#: File of the quadratic bounds of one branch and grid, saved as
#: ``<branch>_quad_<grid>.npy``: the names that the existing data bundles use.
QUADRATIC_BOUND_FILE = '{branch}_quad_{grid}.npy'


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
class RefinementRecord:
    """What the refinement did, written into the numerics of the route (:meth:`as_dict`).

    Attributes
    ----------
    fine_groups, coarse_groups : int
        Groups read on the fine and on the coarse grid.
    exact_groups : int or None
        Groups read by the exact lookup: those of level
        :data:`FINE_EXACT` and the guard refinements; None without quadratic panels.
    guard_refinements : int or None
        Groups whose quadratic panels failed their bound and were read
        exactly (method, step 7); None without quadratic panels.
    bin_l1_bound : float
        Bound of the L1 error of the bins that is left, in the units of the charge.
    bin_l1_budget : float or None
        :math:`B`; None for the charge only.
    reference_time_nodes, coarse_time_nodes : int or None
        Nodes of the fine and of the coarse time grid; None for the charge only.
    quadratic_time : bool or None
        True when quadratic panels were used; None when the atlas has none
        or only the charge was read.
    """
    fine_groups: int
    coarse_groups: int
    exact_groups: int | None = None
    guard_refinements: int | None = None
    bin_l1_bound: float = 0.
    bin_l1_budget: float | None = None
    reference_time_nodes: int | None = None
    coarse_time_nodes: int | None = None
    quadratic_time: bool | None = None

    def as_dict(self) -> dict:
        """The fields that are set, under their names, in the order of the fields.

        Example
        -------
        >>> RefinementRecord(fine_groups=0, coarse_groups=3).as_dict()
        {'fine_groups': 0, 'coarse_groups': 3, 'bin_l1_bound': 0.0}
        """
        return {name: value for name, value in asdict(self).items() if value is not None}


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
        :meth:`RefinementRecord.as_dict`: ``coarse_groups``, ``fine_groups``,
        ``bin_l1_bound`` (the bound of the bins' L1 error left),
        ``bin_l1_budget`` and the node counts; with quadratic panels also
        ``exact_groups``, ``guard_refinements`` and ``quadratic_time``.
        Written into the numerics of the route.
    """
    charge: float
    bins: np.ndarray
    numerics: dict


@dataclass(frozen=True)
class ReadPass:
    """One call of the lookup: the groups ``mask`` read on ``atlas`` (method, step 7).

    Attributes
    ----------
    atlas : FirstEntryAtlas
        The coarse or the fine atlas.
    mask : (N,) bool array
        The groups of this pass.
    quadratic : bool
        Whether quadratic panels are deposited.
    """
    atlas: FirstEntryAtlas
    mask: np.ndarray
    quadratic: bool


@dataclass(frozen=True)
class Refinement:
    """Which groups are read on which grid, and the bound that is left (method, step 6).

    Attributes
    ----------
    passes : tuple of ReadPass
        The reads in the order in which their bins are added.
    remaining : float
        Bound of the bin L1 error left, not negative.
    fine_groups, coarse_groups : int
        Groups on the fine and on the coarse grid.
    exact_groups : int or None
        Groups of level :data:`FINE_EXACT`; None without quadratic panels.
    """
    passes: tuple
    remaining: float
    fine_groups: int
    coarse_groups: int
    exact_groups: int | None = None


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
    record = dict(radius=atlas.radius_m, **phase_record(atlas.phase_function), config=asdict(atlas.config),
                  tables={name: value.tolist() for name, value in atlas.tables.items()},
                  builder=atlas.metadata.get('builder_sha256'), time_u_max=atlas.metadata['time_u_max'])
    digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode())
    digest.update(atlas.radii_m.tobytes())
    return digest.hexdigest()


def time_grid_error(fine: np.ndarray, stride: int) -> np.ndarray:
    r"""Step 2: :math:`e = \sum_k |\Delta_k(F - \tilde F)|`, the coarse profile linear between every ``stride``-th node.

    The coarse profile at the fine node :math:`k` lies on the coarse panel
    :math:`j = \min(\lfloor k/s \rfloor,\ K_c - 2)`, with :math:`K_c` coarse
    nodes (the last panel also takes the last node), at the fraction
    :math:`f = k/s - j` of it:

    .. math::
        \tilde F(u_k) = (1 - f)\,F(u_{sj}) + f\,F(u_{s(j+1)}) .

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
    # coarse panel j of every fine node k and the fraction f of the panel
    panel = np.minimum(position.astype(int), count_coarse - 2)
    f = position - panel
    coarse = np.ascontiguousarray(fine[:, :, ::stride])
    error = np.empty(fine.shape[:2] + fine.shape[3:])
    for i in range(len(fine)):
        reconstructed = (np.take(coarse[i], panel, axis=1) * (1 - f)[None, :, None, None]
                         + np.take(coarse[i], panel + 1, axis=1) * f[None, :, None, None])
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


def _checked_stride(stride: int, fine_nodes: int) -> None:
    """Raise ``ValueError`` unless ``stride`` is a positive integer that divides ``fine_nodes - 1``."""
    is_integer = isinstance(stride, (int, np.integer)) and not isinstance(stride, (bool, np.bool_))
    if not is_integer or stride < 1 or (fine_nodes - 1) % stride:
        raise ValueError('stride must divide the fine time grid intervals')


def _shares_cells(coarse: FirstEntryAtlas, fine: FirstEntryAtlas) -> bool:
    """Whether the two atlases have the same radii, angular rows, glass and optics.

    Then the cells found on the coarse charge tables serve the fine lookup
    too.
    """
    return (coarse.radius_m == fine.radius_m and coarse.phase_function == fine.phase_function
            and coarse.radii_m.dtype == fine.radii_m.dtype
            and np.array_equal(coarse.radii_m, fine.radii_m)
            and coarse.hit_charge.shape[1] == fine.hit_charge.shape[1]
            and coarse.miss_charge.shape[1] == fine.miss_charge.shape[1]
            and all(np.array_equal(coarse.tables[name], fine.tables[name]) for name in OPTICS))


def _valid_bound_array(array: np.ndarray, shape: tuple) -> bool:
    """Whether a stored bound has the shape ``shape``, finite and not negative values."""
    return array.shape == shape and bool(np.isfinite(array).all()) and not np.any(array < 0)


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
        Saved as ``<branch>_quad_<grid>.npy`` (:data:`QUADRATIC_BOUND_FILE`),
        the file names that existing data bundles use.
    shares_cells : bool
        Whether the cells found on the coarse charge tables serve the fine
        lookup too (same radii, angular rows, glass and optics). Set when
        the object is made.
    """
    fine: FirstEntryAtlas
    coarse: FirstEntryAtlas
    hit_error: np.ndarray
    miss_error: np.ndarray
    hit_deposition_coarse: np.ndarray | None = None
    hit_deposition_fine: np.ndarray | None = None
    miss_deposition_coarse: np.ndarray | None = None
    miss_deposition_fine: np.ndarray | None = None
    shares_cells: bool = field(init=False, repr=False, compare=False)

    def __post_init__(self):
        self.shares_cells = _shares_cells(self.coarse, self.fine)

    @property
    def uses_quadratic_time(self) -> bool:
        """Whether the atlas carries the quadratic bounds of step 3 (the panels may be deposited)."""
        return self.hit_deposition_coarse is not None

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
            of the routes (:attr:`FirstEntryAtlasConfig.time_nodes
            <lighthit.receiver_first_atlas.FirstEntryAtlasConfig.time_nodes>`)
            to 65. Its bound left and its actual error are measured by
            ``python scripts/order1_tables.py`` (section 4,
            ``docs/order1-tables.md``).

        Returns
        -------
        AdaptiveFirstEntry
            With ``coarse.metadata['convergence_verified']`` False: the
            error bounds are those of the fine grid, and no script
            compares that grid with a finer one.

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
        _checked_stride(stride, count)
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
                                       phase_function=fine.phase_function,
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
        The files of the error arrays are there (:meth:`load` reads them
        back):

        >>> import tempfile
        >>> from lighthit.receiver import SphereSurface
        >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]), config=config)
        >>> adaptive = AdaptiveFirstEntry.of(atlas, stride=2)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     adaptive.save(folder)
        ...     sorted(path.name for path in Path(folder).glob('*_time_error.npy'))
        ['hit_time_error.npy', 'miss_time_error.npy']
        """
        directory = Path(directory)
        self.coarse.save(directory)
        np.save(directory / 'hit_time_error.npy', self.hit_error, allow_pickle=False)
        np.save(directory / 'miss_time_error.npy', self.miss_error, allow_pickle=False)
        if self.uses_quadratic_time:
            for branch in BRANCHES:
                for grid in ('coarse', 'fine'):
                    file_name = QUADRATIC_BOUND_FILE.format(branch=branch, grid=grid)
                    np.save(directory / file_name, getattr(self, f'{branch}_deposition_{grid}'),
                            allow_pickle=False)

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
        What :meth:`save` wrote comes back unchanged:

        >>> import tempfile
        >>> from lighthit.receiver import SphereSurface
        >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
        >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=3, time_nodes=9, path_nodes=8)
        >>> atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 3.0]), surface=SphereSurface(0.216), g=0.9,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]), config=config)
        >>> adaptive = AdaptiveFirstEntry.of(atlas, stride=2)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     adaptive.save(folder)
        ...     loaded = AdaptiveFirstEntry.load(folder, fine=atlas)
        ...     bool(np.array_equal(loaded.hit_error, adaptive.hit_error))
        True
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
            if not _valid_bound_array(error, getattr(coarse, branch + '_charge').shape):
                raise ValueError('invalid time interpolation bounds')
            if coarse.metadata.get('quadratic_time'):
                for grid in ('coarse', 'fine'):
                    file_name = QUADRATIC_BOUND_FILE.format(branch=branch, grid=grid)
                    value = np.load(directory / file_name, allow_pickle=False, mmap_mode='r')
                    if not _valid_bound_array(value, error.shape):
                        raise ValueError('invalid deposition bounds')
                    errors[f'{branch}_deposition_{grid}'] = value
        return cls(fine=fine, coarse=coarse, **errors)

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: ArrayLike = (), *,
                   relative_tolerance: float = BAND_RELATIVE_TOLERANCE,
                   absolute_tolerance: float = 0.) -> AdaptiveResponse:
        r"""Charge and time bins of the groups of one OM, the bins within the budget of the fine time grid (steps 4-7).

        Parameters
        ----------
        radii : (N,) array
            Distance :math:`r` of the pencil, m.
        angles : (N,) array
            Angle :math:`\theta` of the pencil, rad.
        clocks : (N,) array
            Source clock of the group, ns.
        spreads : (N,) array
            Width of the uniform source clock, ns, not negative.
        moments : (N, 2, 10) array
            Moments of the two fields, as in
            :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`.
        time_edges_ns : (E,) array
            Bin edges, ns, increasing; none for the charge only.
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
        groups = checked_groups(radii, angles, clocks, spreads, moments, angle_range=False)
        edges = checked_edges(time_edges_ns)
        checked_tolerances(relative_tolerance, absolute_tolerance)
        lookup = self._lookup_arguments(groups)

        if not len(edges):
            return self._charge_only(groups, lookup)

        # 4. charge and coarse bound of every group
        result = charge_and_time_bounds(**lookup, hit_error=self.hit_error, miss_error=self.miss_error)
        charge = float(result.charges.sum())

        # 5. the budget
        budget = bin_budget(charge=charge, relative_tolerance=relative_tolerance,
                            absolute_tolerance=absolute_tolerance)

        # 6. the grid of every group
        if self.uses_quadratic_time:
            refinement = self._quadratic_refinement(bounds=result.bounds, charges=result.charges, budget=budget)
        else:
            refinement = self._greedy_refinement(bounds=result.bounds, budget=budget)

        # 7. the bins of every grid, added in the order of the passes
        bins = np.zeros(len(edges) - 1)
        guards = 0
        for read in refinement.passes:
            if not np.any(read.mask):
                continue
            response = self._read(read, groups, edges, result.cells)
            guards += response.guard_refinements
            bins += response.bins
        record = self._record(refinement, budget=budget, guards=guards)
        return AdaptiveResponse(charge=charge, bins=bins, numerics=record.as_dict())

    def _lookup_arguments(self, groups: PencilGroups) -> dict:
        """The arguments of the charge kernels: the groups and the tables of the coarse atlas.

        The keys ``R``, ``mu``, ``mus`` are the keyword names of the kernels
        (:mod:`lighthit._receiver_first_lookup`): :math:`R`, :math:`\\mu_t`,
        :math:`\\mu_s`.
        """
        coarse = self.coarse
        tables = coarse.tables
        return dict(radii=groups.radii_m, angles=groups.angles, moments=groups.moments,
                    log_radii=np.log(coarse.radii_m), R=coarse.radius_m, g=coarse.g, mu=tables['mut'],
                    mus=tables['mus'], s0w=tables['s0w'], s2w=tables['s2w'],
                    speed_max=float(np.max(tables['speed'])), hit_charge=coarse.hit_charge,
                    miss_charge=coarse.miss_charge)

    def _charge_only(self, groups: PencilGroups, lookup: dict) -> AdaptiveResponse:
        """The charge of the groups, without time bins."""
        columns = GroupColumns(radii=groups.radii_m, angles=groups.angles, clocks=groups.clocks_ns,
                               spreads=groups.spreads_ns, moments=groups.moments)
        tables = {name: lookup[name] for name in SpectrumCharge._fields if name in lookup}
        charges = charge_groups(columns, SpectrumCharge(**tables, hit_error=self.hit_error,
                                                        miss_error=self.miss_error))
        record = RefinementRecord(fine_groups=0, coarse_groups=len(groups))
        return AdaptiveResponse(charge=float(charges.sum()), bins=np.empty(0), numerics=record.as_dict())

    def _quadratic_refinement(self, *, bounds: np.ndarray, charges: np.ndarray, budget: float) -> Refinement:
        r"""Step 6 with quadratic panels: coarse quadratic, fine quadratic or fine exact for every group.

        The bound of a group on the coarse grid is
        :math:`b + \max_k V^c_k\,|q|`, on the fine grid :math:`\max_k V^f_k\,|q|`;
        :func:`lighthit.receiver_time.time_levels` raises the groups with
        the largest bounds until the bound left is at most :math:`B`.
        """
        coarse = self.coarse
        coarse_panels = quadratic_rule(coarse.config.time_nodes, coarse.metadata['time_u_max'])
        fine_panels = quadratic_rule(self.fine.config.time_nodes, self.fine.metadata['time_u_max'])
        coarse_bound = bounds + np.max(coarse_panels.total_variation) * abs(charges)
        fine_bound = np.max(fine_panels.total_variation) * abs(charges)
        chosen = time_levels(coarse=coarse_bound, fine=fine_bound, budget=budget)
        passes = tuple(ReadPass(atlas=atlas, mask=chosen.level == level, quadratic=quadratic)
                       for level, atlas, quadratic in [(COARSE_QUADRATIC, coarse, True),
                                                       (FINE_QUADRATIC, self.fine, True),
                                                       (FINE_EXACT, self.fine, False)])
        return Refinement(passes=passes, remaining=chosen.remaining,
                          fine_groups=int(np.sum(chosen.level != COARSE_QUADRATIC)),
                          coarse_groups=int(np.sum(chosen.level == COARSE_QUADRATIC)),
                          exact_groups=int(np.sum(chosen.level == FINE_EXACT)))

    def _greedy_refinement(self, *, bounds: np.ndarray, budget: float) -> Refinement:
        r"""Step 6 without quadratic panels: the groups with the largest bounds go to the fine grid.

        The bound left starts at :math:`\sum b`; it is lowered by the bound
        of every group moved, largest first, until it is at most :math:`B`
        (:func:`lighthit.receiver_time.greedy_count`). A budget of zero
        moves every group.
        """
        remaining = float(bounds.sum())
        on_fine_grid = np.zeros(len(bounds), bool)
        if budget == 0:
            on_fine_grid[:] = True
            remaining = 0.
        elif remaining > budget:
            order = np.argsort(bounds)[::-1]
            greedy = greedy_count(bounds[order], remaining, budget)
            remaining = greedy.remaining
            on_fine_grid[order[:greedy.count]] = True
        passes = (ReadPass(atlas=self.fine, mask=on_fine_grid, quadratic=False),
                  ReadPass(atlas=self.coarse, mask=~on_fine_grid, quadratic=False))
        return Refinement(passes=passes, remaining=max(0., remaining), fine_groups=int(on_fine_grid.sum()),
                          coarse_groups=int((~on_fine_grid).sum()))

    def _read(self, read: ReadPass, groups: PencilGroups, edges: np.ndarray, cells) -> GroupResponse:
        """Step 7: the charge and the bins of the groups of one non-empty pass, read on its atlas."""
        chosen = groups.select(read.mask)
        reuse_cells = read.atlas is self.coarse or self.shares_cells
        return read.atlas.sum_groups(radii=chosen.radii_m, angles=chosen.angles, clocks=chosen.clocks_ns,
                                     spreads=chosen.spreads_ns, moments=chosen.moments, time_edges_ns=edges,
                                     quadratic_time=read.quadratic,
                                     cells=cells.select(read.mask) if reuse_cells else None)

    def _record(self, refinement: Refinement, *, budget: float, guards: int) -> RefinementRecord:
        """The record of the refinement: groups per grid, the bound left and the node counts."""
        if refinement.exact_groups is None:
            return RefinementRecord(fine_groups=refinement.fine_groups, coarse_groups=refinement.coarse_groups,
                                    bin_l1_bound=refinement.remaining, bin_l1_budget=budget,
                                    reference_time_nodes=self.fine.config.time_nodes,
                                    coarse_time_nodes=self.coarse.config.time_nodes)
        return RefinementRecord(fine_groups=refinement.fine_groups, coarse_groups=refinement.coarse_groups,
                                exact_groups=refinement.exact_groups + guards, guard_refinements=guards,
                                bin_l1_bound=refinement.remaining, bin_l1_budget=budget,
                                reference_time_nodes=self.fine.config.time_nodes,
                                coarse_time_nodes=self.coarse.config.time_nodes, quadratic_time=True)
