r"""Order-1 tables of the glass band by band: the geometry folded with the attenuation of each band.

Why
---
The atlas of :mod:`lighthit.receiver_first_atlas` is folded over the whole
spectrum of the kernel. A source that radiates in part of the spectrum (a
slow particle, a band of the fused shower route) needs order 1 band by
band. The geometry of the glass does not depend on the band
(:class:`lighthit.receiver_geometry.ReceiverGeometry`); a band adds its
attenuation. Here every row of the geometry is folded once per band of the
kernel and stored on a coarse grid of the path, with the bound of the
error of that grid; a group whose bins need more is folded again on the
full path grid of the geometry when it is read
(:func:`lighthit._receiver_band_first.sum_band_groups`).

Notation
--------
=============================  ===================================================  ================
symbol                         name in the code                                     unit
=============================  ===================================================  ================
:math:`r,\ \theta`             distance and angle of a pencil                       m, rad
:math:`R`                      ``radius_m``, glass radius                           m
:math:`b`                      band index, :math:`b < n_b`                          1
:math:`n_b`                    ``len(tables['mut'])``, bands                        1
:math:`\mu_{t,b},\ \mu_{s,b}`  ``tables['mut']``, ``tables['mus']``                 1/m
:math:`v_b`                    ``tables['speed']``                                  m/ns
:math:`S_k`                    path grid of a geometry row                          m
                               (:func:`lighthit._receiver_band_first.node_paths`),
                               :math:`P` nodes
:math:`S_f`                    :math:`r - R`, the front                             m
:math:`D_m(S_k)`               geometry row (``ReceiverGeometry``                   1
                               ``hit_cdf``, ``miss_cdf``)
:math:`G_{bm}(S_k)`            folded row of band :math:`b`                         1
:math:`s`                      stride, :math:`(P - 1)/(K - 1)`                      1
:math:`e_{bm}`                 ``*_error``, total variation of the                  1
                               coarse error
:math:`V^c_k,\ V^f_k`          ``total_variation`` of the                           1
                               quadratic panels, coarse and full
                               grid (:math:`K` and :math:`P` nodes;
                               :func:`lighthit.receiver_time.quadratic_rule`)
:math:`c_m`                    ``moments`` of a group,                              1/m\ :sup:`2`
                               :math:`m` = 0..9
:math:`s_0,\ s_2`              ``tables['s0w']``, ``tables['s2w']``                 1
                               (:class:`BandOptics` ``s0``, ``s2``),
                               spectral weights of the two fields
                               of the moments (the axes of
                               ``moments[:, 0]`` and ``moments[:, 1]``;
                               :mod:`lighthit.receiver_first_rows`)
:math:`\eta_q`                 coarse bound of a group,                             charge
                               :math:`\sum_m |c_m|\,e_m`
:math:`u`                      :math:`u_k = u_{max}\,k/(P - 1)`,                    1
                               the grid variable of the path,
                               :math:`S_k = \min(S_{max},\ S_f + w\sinh u_k)`
                               (:func:`lighthit._receiver_band_first.node_paths`)
:math:`q`                      charge of a group                                    charge
:math:`w`                      width of the sinh path grid                          m
                               (``ReceiverGeometry`` path grid)
:math:`S_{max}`                largest path of the grid                             m
:math:`u_{max}`                ``time_u_max``, the end of the                       1
                               :math:`u` grid (``geometry.path_u_max``)
:math:`I,\ J,\ N,\ E`          kept radial rows, angular rows of                    1
                               one branch, groups, bin edges
:math:`\epsilon`               ``relative_tolerance``                               1
:math:`B_{abs}`                ``absolute_tolerance``                               charge
:math:`B`                      budget of the bin error                              charge
=============================  ===================================================  ================

Method
------
Building (:meth:`SpectralFirstEntry.build`), for every radial row of the
geometry that is kept (``geometry_indices``) and every angular row:

1. **Path grid** (:func:`lighthit._receiver_band_first.node_paths`): the
   :math:`S_k` of the geometry row.
2. **Fold** (:func:`lighthit._receiver_band_first.fold_row`): for every
   band, with the increments of :math:`D` uniform in :math:`S` on a panel,

   .. math::
       G_{bm}(S_k) = \sum_{k' \le k} e^{-\mu_{t,b}(S_{k'-1} - S_f)}\,
       \frac{1 - e^{-z}}{z}\,\big(D_m(S_{k'}) - D_m(S_{k'-1})\big),
       \qquad z = \mu_{t,b}(S_{k'} - S_{k'-1}),

   the exact integral :math:`\int_{S_f}^{S_k} e^{-\mu_{t,b}(S - S_f)}\,dD_m`
   of the piecewise linear :math:`D`; the charge is its last value; the
   factor :math:`\mu_{s,b} e^{-\mu_{t,b}(r - R)}/r` is applied when the
   table is read.

   Limit :math:`z \to 0`: :math:`(1 - e^{-z})/z \to 1 - z/2`, and the kernel
   sets the factor to 1 at :math:`z = 0`. For :math:`\mu_{t,b} = 0` (the
   optics of the tables require :math:`\mu_t > 0`, but
   :func:`fold_geometry_row` takes any value) the fold is the geometry
   itself, :math:`G_{bm}(S_k) = D_m(S_k) - D_m(S_f)`, so the charge is
   :math:`D_m(S_{P-1}) - D_m(S_0)`: the last value of the geometry row minus
   its first, with :math:`S_0 = S_f` because :math:`u_0 = 0`.
3. **Coarse grid and its error**: every :math:`s`-th node, and
   :math:`e_{bm} = \sum_k |\Delta_k (G - \tilde G)|` with :math:`\tilde G`
   the coarse fold linear between its nodes (as in
   :func:`lighthit.receiver_first_adaptive.time_grid_error`). Linear means
   linear in the node index :math:`k`, that is, uniform in
   :math:`u_k = u_{max} k/(P - 1)`, :math:`S_k - S_f = w\sinh u_k` (the time
   variable of the grid, :math:`u = \operatorname{asinh}((S - S_f)/w)`), not
   in :math:`S`; the metadata name it (``clock_interpolation``).
4. **Quadratic bounds** (:meth:`SpectralFirstEntry.prepare_quadratic`):
   :math:`\sum_k |\Delta_k \tilde G|\,V^c_k` on the coarse grid, and
   :math:`\sum_k |\Delta_k D|\,V^f_k` on the full grid: every panel of
   :math:`G` is a panel of :math:`D` times a factor in [0, 1], so the
   unattenuated geometry bounds every band. They are the arrays of
   :class:`QuadraticTimeBounds`, saved with the tables and validated when
   they are loaded. Reading does not add them up: it takes the cruder
   :math:`\max_k V_k\,|q|` (step 7), which needs no row of the table, and
   uses the stored arrays only as the sign that the tables were prepared for
   quadratic panels (``quadratic_time``).

Reading (:meth:`SpectralFirstEntry.sum_groups`), for the groups of one OM in
one band:

5. **Band** (:meth:`SpectralFirstEntry.band`): the stored band whose
   :math:`\mu_t, \mu_s, v` agree with the optics of the caller.
6. **Charge and bounds**
   (:func:`lighthit._receiver_band_first.charge_bounds`): charges on the
   full path grid, coarse bounds :math:`\sum_m |c_m|\,e_m`.
7. **Levels**, as in :meth:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry.sum_groups`.
   With quadratic panels a group is on level 0 (coarse grid; bound
   :math:`\eta_q + \max_k V^c_k\,|q|`), level 1 (full grid, quadratic
   panels; bound :math:`\max_k V^f_k\,|q|`) or level 2 (full grid, exact
   lookup; no bound). Levels rise, largest bound first
   (:func:`lighthit.receiver_time.time_levels`), until the bound left is at
   most the budget :math:`B = B_{abs} + \epsilon\,|\sum q|`. Without
   quadratic panels the groups move from the coarse to the full grid, largest
   :math:`\eta_q` first, until :math:`\sum \eta_q \le B`. Depositing a
   quadratic panel means adding it to the bins; it is deposited only while
   its bound holds for the profile that is read, otherwise the group is read
   exactly (a *guard refinement*, counted in ``guard_refinements`` and in
   ``exact_groups``).
8. **Bins** (:func:`lighthit._receiver_band_first.sum_band_groups`).

No light is left out: the charge is always that of the full path grid; only
the shape in time of the coarse groups carries the bounded error.

Files: one ``.npy`` per array and ``manifest.json`` with the settings, the
optics and ``geometry_signature`` (:func:`geometry_signature`), so that the
tables are read only with their own geometry. ``build_parallel`` reuses a
radial job only with the same builder (the SHA-256 of this file and of
:mod:`lighthit._receiver_band_first`). The method in full:
``docs/order1-tables.md``.
"""
from __future__ import annotations

import hashlib
import json
import weakref
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from . import _receiver_band_first
from ._portable import same_values
from ._receiver_band_first import BandBins, BandCharges, charge_bounds, fold_row, node_paths, sum_band_groups
from ._table_checkpoint import JoinedArrays, radial_blocks, run_blocks, source_fingerprint
from .phase_functions import HenyeyGreenstein, PhaseFunction, phase_from_options, phase_record
from .receiver_first_rows import BRANCHES, MOMENTS, optical_tables
from .receiver_geometry import ReceiverGeometry
from .receiver_time import QuadraticPanels, greedy_count, quadratic_rule, time_levels

#: Schema of the manifest.
SCHEMA = 'lighthit/first-entry-spectral-q1/1'

#: Arrays of the tables, one ``.npy`` file each.
ARRAY_NAMES = ('radii_m', 'geometry_indices', 'hit_charge', 'hit_cdf', 'hit_error', 'miss_charge', 'miss_cdf',
               'miss_error')

#: File of the quadratic bounds of one branch and grid: ``<branch>_quad_<grid>.npy``.
QUADRATIC_BOUND_FILE = '{branch}_quad_{grid}.npy'

#: A band of the caller is a stored band when :math:`\mu_t`, :math:`\mu_s`
#: and :math:`v` agree to this relative difference. The JSON round trip is
#: exact; the caller's optics are computed again by the kernel
#: (:func:`lighthit.prompt.spectral_tables`), and in the glass bundle they
#: differ from the stored ones by at most 6.4e-16 (``LIGHTHIT_DATA=...
#: python scripts/order1_tables.py``, section 5). A mismatch :math:`\delta`
#: of the optics changes light that has travelled :math:`n` attenuation
#: lengths by :math:`n\delta`: after 40 lengths (:math:`e^{-40}`, no light left)
#: 2e-9 is 8e-8 of it, 4e4 times below :data:`BAND_RELATIVE_TOLERANCE`.
BAND_RELATIVE_MATCH = 2e-9

#: Budget of the bin L1 error of one band, relative to its charge
#: (:math:`\epsilon` of :meth:`SpectralFirstEntry.sum_groups`). The band
#: charges add up to the charge :math:`Q` of the spectrum, so the bands
#: together err by at most :math:`0.003\,Q`, and the share
#: :data:`lighthit.receiver_prompt.COMMON_CHARGE_BUDGET` (:math:`0.001\,Q`) is
#: added on top: :math:`0.004\,Q` in all. :math:`1/\sqrt N = 0.004` for
#: :math:`N = 6.25\cdot 10^4` pe, so the error stays below the Poisson error
#: of every OM with fewer photoelectrons. Half and twice the 0.003
#: change nothing for a :math:`\pi^+` of 300 GeV (docs/shower-route.md, "What the
#: settings are worth").
BAND_RELATIVE_TOLERANCE = 0.003


@dataclass(frozen=True)
class SpectralFirstEntryConfig:
    """Resolution of the band tables.

    Attributes
    ----------
    time_nodes : int
        Nodes :math:`K` of the coarse path grid; :math:`K - 1` must divide
        the :math:`P - 1` intervals of the geometry. The full-spectrum tables
        (:class:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry`) use
        :math:`K = 65` coarse nodes on :math:`P = 257`, stride 4. The glass
        bundle's geometry has :math:`P = 513`, so :math:`K = 65` gives the
        stride :math:`s = (513 - 1)/(65 - 1) = 8`, twice that stride: a
        cruder coarse grid. The error of
        the grid is bounded (:math:`e_{bm}`), not measured: a coarse grid that
        is too crude only sends more groups to the full grid.
    """
    time_nodes: int = 65

    def __post_init__(self):
        if (isinstance(self.time_nodes, (bool, np.bool_)) or not isinstance(self.time_nodes, (int, np.integer))
                or self.time_nodes < 2):
            raise ValueError('at least two integer time nodes required')


@dataclass(frozen=True)
class SpectralRefinementRecord:
    """What the refinement did in one band, written into the numerics of the route (:meth:`as_dict`).

    Attributes
    ----------
    fine_groups, coarse_groups : int
        Groups read on the full and on the coarse path grid.
    bin_l1_bound : float
        Bound of the L1 error of the bins that is left, in the units of the charge.
    bin_l1_budget : float
        :math:`B`.
    reference_path_nodes, coarse_time_nodes : int or None
        Nodes :math:`P` and :math:`K` of the two grids; None for the charge only.
    quadratic_time : bool or None
        Whether the tables carry quadratic bounds; None for the charge only.
    exact_groups : int or None
        Groups on the full grid read exactly, with the guard refinements;
        None for the charge only.
    guard_refinements : int or None
        Groups whose quadratic panels failed their bound and were read
        exactly (module docstring, step 7); None for the charge only.
    """
    fine_groups: int
    coarse_groups: int
    bin_l1_bound: float
    bin_l1_budget: float
    reference_path_nodes: int | None = None
    coarse_time_nodes: int | None = None
    quadratic_time: bool | None = None
    exact_groups: int | None = None
    guard_refinements: int | None = None

    def as_dict(self) -> dict:
        """The fields that are set, under their names, in the order of the fields.

        Example
        -------
        >>> SpectralRefinementRecord(fine_groups=0, coarse_groups=2, bin_l1_bound=0.0, bin_l1_budget=0.5).as_dict()
        {'fine_groups': 0, 'coarse_groups': 2, 'bin_l1_bound': 0.0, 'bin_l1_budget': 0.5}
        """
        return {name: value for name, value in asdict(self).items() if value is not None}


@dataclass(frozen=True)
class SpectralResponse:
    """Charge, time bins and the record of the refinement in one band (:meth:`SpectralFirstEntry.sum_groups`).

    Attributes
    ----------
    charge : float
        Charge of the groups, before the collection area.
    bins : (E - 1,) array
        Charge per time bin; empty without edges.
    numerics : dict
        :meth:`SpectralRefinementRecord.as_dict`: ``coarse_groups``,
        ``fine_groups``, ``bin_l1_bound``, ``bin_l1_budget`` and, with
        edges, ``exact_groups``, ``guard_refinements``, ``quadratic_time``
        and the node counts.
    """
    charge: float
    bins: np.ndarray
    numerics: dict


@dataclass(frozen=True)
class PreparedBand:
    """The band of a caller's optics, found once (:meth:`SpectralFirstEntry.band`).

    Attributes
    ----------
    band : int
        Stored band.
    tables : dict
        The caller's optics (:func:`lighthit.receiver_first_rows.optical_tables`);
        their weights :math:`s_0, s_2` are used.
    """
    band: int
    tables: dict


@dataclass(frozen=True)
class BandOptics:
    r"""The optics of one band that the reading uses (:meth:`SpectralFirstEntry.band_optics`).

    Attributes
    ----------
    mu_t_per_m, mu_s_per_m : float
        :math:`\mu_t`, :math:`\mu_s` of the stored band, 1/m.
    speed_m_per_ns : float
        :math:`v` of the stored band, m/ns.
    s0, s2 : float
        Spectral weights :math:`s_0, s_2` of the two fields of the moments
        (``tables['s0w']``, ``tables['s2w']``), of the caller's optics.
    """
    mu_t_per_m: float
    mu_s_per_m: float
    speed_m_per_ns: float
    s0: float
    s2: float


@dataclass(frozen=True)
class PencilGroups:
    """Pencil groups of one OM, checked (:func:`checked_groups`).

    Attributes
    ----------
    radii_m : (N,) array
        Distance :math:`r` of the pencil from the OM centre, m.
    angles : (N,) array
        Angle :math:`\\theta` of the pencil, rad.
    clocks_ns : (N,) array
        Source clock of the group, ns.
    spreads_ns : (N,) array
        Width of the uniform source clock, ns, not negative.
    moments : (N, 2, 10) array
        Moments :math:`c_m` of the two fields.
    """
    radii_m: np.ndarray
    angles: np.ndarray
    clocks_ns: np.ndarray
    spreads_ns: np.ndarray
    moments: np.ndarray

    def __len__(self) -> int:
        return len(self.radii_m)

    def select(self, mask: np.ndarray) -> PencilGroups:
        """The groups where ``mask`` is True."""
        return PencilGroups(radii_m=self.radii_m[mask], angles=self.angles[mask], clocks_ns=self.clocks_ns[mask],
                            spreads_ns=self.spreads_ns[mask], moments=self.moments[mask])


@dataclass(frozen=True)
class QuadraticTimeBounds:
    r"""Step 4: :math:`\sum_k |\Delta_k G|\,V_k` of every branch, on the coarse and on the full grid.

    Attributes
    ----------
    coarse, fine : dict
        Branch (``'hit'``, ``'miss'``) to a (n_b, I, J, 10) array.
    """
    coarse: dict
    fine: dict


@dataclass(frozen=True)
class BandLevels:
    """Which groups are read on the full path grid, and with quadratic panels (method, step 7).

    Attributes
    ----------
    fine : (N,) bool array
        Groups on the full grid.
    quadratic : (N,) bool array
        Groups whose quadratic panels are deposited (a guard may still
        refine them).
    remaining : float
        Bound of the bin L1 error left.
    """
    fine: np.ndarray
    quadratic: np.ndarray
    remaining: float


@dataclass(frozen=True)
class QuadraticRules:
    """The quadratic panels of the two path grids (:meth:`SpectralFirstEntry._quadratic_rules`).

    Attributes
    ----------
    coarse, fine : QuadraticPanels
        Panels of the coarse grid (:math:`K` nodes) and of the full grid (:math:`P` nodes).
    """
    coarse: QuadraticPanels
    fine: QuadraticPanels


@dataclass(frozen=True)
class CheckedInputs:
    """The groups and the time edges of a call, checked (:meth:`SpectralFirstEntry.sum_groups`).

    Attributes
    ----------
    groups : PencilGroups
        The pencil groups.
    edges : (E,) array
        Bin edges, ns; empty for the charge only.
    """
    groups: PencilGroups
    edges: np.ndarray


@dataclass(frozen=True)
class FoldedRow:
    """One geometry row folded with every band (steps 1-3, :func:`fold_geometry_row`).

    Attributes
    ----------
    charge : (n_b, 10) array
        :math:`G_{bm}` at the end of the path grid.
    coarse : (n_b, K, 10) array
        :math:`G_{bm}` on the coarse grid.
    error : (n_b, 10) array
        :math:`e_{bm}`.
    """
    charge: np.ndarray
    coarse: np.ndarray
    error: np.ndarray


@dataclass(frozen=True)
class CoarseFold:
    """The coarse fold of one geometry row and the error of its linear reconstruction (:func:`coarse_fold`).

    Attributes
    ----------
    coarse : (n_b, K, 10) array
        :math:`G` at every ``stride``-th node.
    error : (n_b, 10) array
        :math:`e = \\sum_k |\\Delta_k (G - \\tilde G)|`.
    """
    coarse: np.ndarray
    error: np.ndarray


def checked_groups(radii: ArrayLike, angles: ArrayLike, clocks: ArrayLike, spreads: ArrayLike,
                   moments: ArrayLike, *, angle_range: bool = True) -> PencilGroups:
    r"""The groups as float arrays of one length, or ``ValueError``.

    Parameters
    ----------
    radii, angles, clocks, spreads : (N,) array_like
        :math:`r` in m, :math:`\theta` in rad, clock and its width in ns.
    moments : (N, 2, 10) array_like
        Moments of the two fields.
    angle_range : bool
        Also require :math:`0 \le \theta \le \pi`.

    Returns
    -------
    PencilGroups

    Example
    -------
    >>> groups = checked_groups([2.0], [1.0], [0.0], [0.0], np.zeros((1, 2, 10)))
    >>> len(groups), groups.radii_m.tolist()
    (1, [2.0])
    """
    radii_m = np.asarray(radii, float)
    angles = np.asarray(angles, float)
    clocks_ns = np.asarray(clocks, float)
    spreads_ns = np.asarray(spreads, float)
    moments = np.asarray(moments, float)
    same_length = (angles.shape == radii_m.shape and clocks_ns.shape == radii_m.shape
                   and spreads_ns.shape == radii_m.shape)
    arrays = (radii_m, angles, clocks_ns, spreads_ns, moments)
    if (radii_m.ndim != 1 or not same_length or moments.shape != (len(radii_m), 2, MOMENTS)
            or any(not np.isfinite(array).all() for array in arrays) or np.any(spreads_ns < 0)):
        raise ValueError('finite group geometry, clocks and two-field moments required')
    if angle_range and (np.any(angles < 0) or np.any(angles > np.pi)):
        raise ValueError(f'pencil angles must lie in [0, pi], got min {angles.min()}, max {angles.max()}')
    return PencilGroups(radii_m=radii_m, angles=angles, clocks_ns=clocks_ns, spreads_ns=spreads_ns,
                        moments=moments)


def checked_edges(time_edges_ns: ArrayLike) -> np.ndarray:
    """Time bin edges, ns: none, or at least two finite increasing values; else ``ValueError``.

    Example
    -------
    >>> checked_edges([0.0, 5.0, 10.0]).tolist(), len(checked_edges(()))
    ([0.0, 5.0, 10.0], 0)
    """
    edges = np.asarray(time_edges_ns, float)
    if edges.ndim != 1 or not np.isfinite(edges).all():
        raise ValueError('increasing finite time edges required')
    if len(edges) == 1 or np.any(np.diff(edges) <= 0):
        raise ValueError('increasing finite time edges required')
    return edges


def checked_tolerances(relative_tolerance: float, absolute_tolerance: float) -> None:
    """Raise ``ValueError`` unless both tolerances are finite and not negative.

    Example
    -------
    >>> checked_tolerances(0.003, 0.0)
    """
    for tolerance in (relative_tolerance, absolute_tolerance):
        if not np.isfinite(tolerance) or tolerance < 0:
            raise ValueError('nonnegative finite time tolerances required')


def bin_budget(*, charge: float, relative_tolerance: float, absolute_tolerance: float) -> float:
    r"""Budget of the bin error: :math:`B = B_{abs} + \epsilon\,|Q|`.

    Parameters
    ----------
    charge : float
        :math:`Q = \sum q`, the charge of the groups.
    relative_tolerance : float
        :math:`\epsilon`.
    absolute_tolerance : float
        :math:`B_{abs}`, in the units of the charge.

    Returns
    -------
    float
        :math:`B`.

    Example
    -------
    >>> bin_budget(charge=-2.0, relative_tolerance=0.003, absolute_tolerance=0.001)
    0.007
    """
    return absolute_tolerance + relative_tolerance * abs(charge)


def geometry_signature(geometry: ReceiverGeometry) -> str:
    """SHA-256 of the geometry the band tables were folded from.

    It covers :math:`g`, the radial rows, the settings, :math:`u_{max}` and
    the largest excess path of the geometry.

    Parameters
    ----------
    geometry : ReceiverGeometry

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
    >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
    ...     config=config)
    >>> len(geometry_signature(geometry))
    64
    """
    data = dict(**phase_record(geometry.phase_function), radii=geometry.radii_unit.tolist(), config=asdict(geometry.config),
                maximum=geometry.path_u_max, excess=geometry.max_excess_unit)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PrimitiveWeights:
    r"""Panel weights of the primitive in :math:`u` (:func:`primitive_weights`).

    Attributes
    ----------
    sinh : (K - 1,) array
        :math:`\int_{u_k}^{u_{k+1}} \cosh u\,du = \sinh u_{k+1} - \sinh u_k`.
    linear : (K - 1,) array
        :math:`\int_{u_k}^{u_{k+1}} \cosh u\,(u - u_k)/\Delta u\,du
        = (\Delta u\sinh u_{k+1} - \cosh u_{k+1} + \cosh u_k)/\Delta u`, by parts.
    """
    sinh: np.ndarray
    linear: np.ndarray


@lru_cache(maxsize=16)
def primitive_weights(nodes: int, u_max: float) -> PrimitiveWeights:
    r"""Panel weights of the primitive in :math:`u` (step 6 of :mod:`lighthit.receiver_first_rows`).

    The primitive is the source clock written in :math:`u`: the time of
    arrival is proportional to :math:`\sinh u`, so :math:`dt \propto \cosh u\,du`.
    The two weights are the integrals of :math:`\cosh u` against the constant
    and against the linear basis function of a panel (the second by parts):

    .. math::
        \sinh u_{k+1} - \sinh u_k, \qquad
        \frac{\Delta u\sinh u_{k+1} - \cosh u_{k+1} + \cosh u_k}{\Delta u} .

    Parameters
    ----------
    nodes : int
        Nodes of the grid :math:`u_k = k\,u_{max}/(K - 1)`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    PrimitiveWeights

    Example
    -------
    >>> weights = primitive_weights(3, 2.0)
    >>> bool(np.allclose(weights.sinh, np.diff(np.sinh([0.0, 1.0, 2.0]))))
    True
    >>> round(float(weights.linear[0]), 6)  # sinh 1 - cosh 1 + cosh 0, with Delta u = 1
    0.632121
    """
    u = np.linspace(0., u_max, nodes)
    du = u_max / (nodes - 1)
    return PrimitiveWeights(sinh=np.diff(np.sinh(u)), linear=(du * np.sinh(u[1:]) - np.diff(np.cosh(u))) / du)


def builder_digest() -> str:
    """SHA-256 of the code that folds the bands: this file and :mod:`lighthit._receiver_band_first`.

    Returns
    -------
    str

    Example
    -------
    >>> len(builder_digest())
    64
    """
    return source_fingerprint([__file__, _receiver_band_first.__file__])


def coarse_fold(fine: np.ndarray, stride: int) -> CoarseFold:
    r"""Step 3: every ``stride``-th node of a folded row, and the error :math:`e` of its linear reconstruction.

    The reconstruction :math:`\tilde G` at the full-grid node :math:`k` lies
    on the coarse panel :math:`j = \min(\lfloor k/s \rfloor,\ K - 2)` at the
    fraction :math:`f = k/s - j` of it, linear in the node index :math:`k`
    (uniform in :math:`u`, not in :math:`S`):

    .. math::
        \tilde G(S_k) = (1 - f)\,G(S_{sj}) + f\,G(S_{s(j+1)}), \qquad
        e = \sum_k \big|\Delta_k (G - \tilde G)\big| .

    Parameters
    ----------
    fine : (n_b, P, 10) array
        :math:`G_{bm}(S_k)` on the full path grid; ``P - 1`` a multiple of ``stride``.
    stride : int
        :math:`s`.

    Returns
    -------
    CoarseFold

    Example
    -------
    A fold linear in :math:`k` has no error; :math:`k^2` on one coarse panel
    of 8 intervals errs by :math:`2\max|k^2 - 8k| = 32`: the difference
    :math:`k^2 - 8k` vanishes at both ends of the panel and has one extremum,
    :math:`-16` at :math:`k = 4`, so its total variation is :math:`2 \cdot 16`:

    >>> k = np.arange(9.0)[None, :, None] * np.ones((1, 9, 10))
    >>> float(coarse_fold(k, 8).error.max()), float(coarse_fold(k**2, 8).error[0, 0])
    (0.0, 32.0)
    """
    count_fine = fine.shape[1]
    count_coarse = (count_fine - 1) // stride + 1
    position = np.arange(count_fine) / stride
    panel = np.minimum(position.astype(int), count_coarse - 2)
    f = position - panel
    coarse = fine[:, ::stride]
    reconstructed = (np.take(coarse, panel, axis=1) * (1 - f)[None, :, None]
                     + np.take(coarse, panel + 1, axis=1) * f[None, :, None])
    error = np.sum(abs(np.diff(fine - reconstructed, axis=1)), axis=1)
    return CoarseFold(coarse=coarse, error=error)


def _branch_nodes(geometry: ReceiverGeometry, branch: str) -> int:
    """Number :math:`J` of angular rows of the branch (``'hit'`` or ``'miss'``)."""
    return geometry.config.hit_nodes if branch == 'hit' else geometry.config.miss_nodes


def _geometry_rows(geometry: ReceiverGeometry, geometry_indices: ArrayLike | None) -> np.ndarray:
    """The radial rows of ``geometry`` to keep: all, or the increasing ``geometry_indices`` (at least two)."""
    count = len(geometry.radii_unit)
    indices = np.arange(count) if geometry_indices is None else np.asarray(geometry_indices, np.int64)
    if indices.ndim != 1 or len(indices) < 2 or np.any(np.diff(indices) <= 0) or indices[0] < 0:
        raise ValueError('increasing geometry rows required')
    if indices[-1] >= count:
        raise ValueError('increasing geometry rows required')
    return indices


def _table_shapes(geometry: ReceiverGeometry, *, bands: int, rows: int, time_nodes: int) -> dict:
    """Shapes of the charge, error and coarse-fold arrays of both branches: (n_b, I, J, 10) and (n_b, I, J, K, 10)."""
    shapes = {}
    for branch in BRANCHES:
        shape = (bands, rows, _branch_nodes(geometry, branch))
        shapes[branch + '_charge'] = shape + (MOMENTS,)
        shapes[branch + '_error'] = shape + (MOMENTS,)
        shapes[branch + '_cdf'] = shape + (time_nodes, MOMENTS)
    return shapes


def fold_geometry_row(*, geometry: ReceiverGeometry, branch: str, geometry_row: int, j: int, r_m: float,
                      radius_m: float, mu_t_per_m: np.ndarray, stride: int) -> FoldedRow:
    r"""Steps 1-3 for one radial row ``geometry_row``, angular row ``j`` and branch of the geometry.

    1. the path grid :math:`S_k` of the row;
    2. the fold :math:`G_{bm}(S_k)` with the attenuation of every band;
    3. every ``stride``-th node and the error :math:`e_{bm}` of its reconstruction.

    Parameters
    ----------
    geometry : ReceiverGeometry
    branch : str
        ``'hit'`` or ``'miss'``.
    geometry_row, j : int
        Radial and angular row of the geometry.
    r_m : float
        Distance :math:`r` of the row, m.
    radius_m : float
        Glass radius :math:`R`, m.
    mu_t_per_m : (n_b,) array
        :math:`\mu_{t,b}`, 1/m.
    stride : int
        :math:`s`.

    Returns
    -------
    FoldedRow

    Example
    -------
    One band without attenuation folds to the geometry itself, so the charge
    is the last value of the geometry row less its first:

    >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
    >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
    ...     config=config)
    >>> row = fold_geometry_row(geometry=geometry, branch='hit', geometry_row=0, j=1, r_m=2.16, radius_m=0.216,
    ...     mu_t_per_m=np.array([0.0]), stride=8)
    >>> expected = geometry.hit_cdf[0, 1, -1] - geometry.hit_cdf[0, 1, 0]
    >>> bool(np.allclose(row.charge[0], expected)), row.coarse.shape
    (True, (1, 2, 10))
    """
    count = _branch_nodes(geometry, branch)
    # 1. the path grid of the row
    paths = node_paths(r=r_m, R=radius_m, hit=branch == 'hit', j=j, count=count, g=geometry.g,
                       maximum=geometry.path_u_max, nodes=geometry.config.path_grid_nodes,
                       excess=geometry.max_excess_unit)
    # 2. the fold with every band
    geometry_cdf = getattr(geometry, branch + '_cdf')
    fine = fold_row(raw=geometry_cdf[geometry_row, j], paths=paths, mu=mu_t_per_m, front=r_m - radius_m)
    # 3. the coarse grid and the total variation of its error
    folded = coarse_fold(fine, stride)
    return FoldedRow(charge=fine[:, -1], coarse=folded.coarse, error=folded.error)


def _build_metadata(geometry: ReceiverGeometry) -> dict:
    """The metadata of freshly folded tables: schema, geometry, grid variable and interpolation."""
    return dict(schema=SCHEMA, geometry_signature=geometry_signature(geometry),
                time_u_max=geometry.path_u_max, reference_path_nodes=geometry.config.path_grid_nodes,
                convergence_verified=False,
                clock_interpolation='linear CDF in asinh path; positive uniform source-clock convolution')


def _checked_jobs(jobs: int) -> None:
    """Raise ``ValueError`` unless ``jobs`` is a positive integer."""
    if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
        raise ValueError('positive integer jobs required')


@dataclass
class SpectralFirstEntry:
    r"""Folded geometry rows of every band on a coarse path grid, with their charges and error bounds.

    Attributes
    ----------
    radii_m : (I,) array
        Radial rows, m.
    geometry_indices : (I,) int64 array
        Row of the geometry of every radial row.
    radius_m : float
        :math:`R`, m.
    g : float
        HG asymmetry.
    tables : dict
        Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
    config : SpectralFirstEntryConfig
        Resolution.
    hit_charge, miss_charge : (n_b, I, J, 10) arrays
        :math:`G_{bm}` at the end of the path grid.
    hit_cdf, miss_cdf : (n_b, I, J, K, 10) arrays
        :math:`G_{bm}` on the coarse grid.
    hit_error, miss_error : (n_b, I, J, 10) arrays
        :math:`e_{bm}`.
    metadata : dict
        ``schema``, ``geometry_signature``, ``time_u_max``,
        ``reference_path_nodes`` and, after :meth:`prepare_quadratic`,
        ``quadratic_time``.
    quadratic_bounds : QuadraticTimeBounds or None
        The bounds of step 4; None until :meth:`prepare_quadratic` (or
        :meth:`load` of tables that have them).
    band_cache : dict
        Stored band of the optics asked before (:meth:`band`).
    band_row_cache : dict
        Table rows of the bands read before (:meth:`band_rows`).
    checked_geometry : weakref.ref or None
        The geometry that passed :meth:`check_geometry`.
    phase_function : lighthit.phase_functions.PhaseFunction
        The function of the geometry; None is HG with ``g``.
    """
    radii_m: np.ndarray
    geometry_indices: np.ndarray
    radius_m: float
    g: float
    tables: dict
    config: SpectralFirstEntryConfig
    hit_charge: np.ndarray
    hit_cdf: np.ndarray
    hit_error: np.ndarray
    miss_charge: np.ndarray
    miss_cdf: np.ndarray
    miss_error: np.ndarray
    metadata: dict
    quadratic_bounds: QuadraticTimeBounds | None = field(default=None, repr=False, compare=False)
    band_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    band_row_cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    checked_geometry: weakref.ref | None = field(default=None, init=False, repr=False, compare=False)
    phase_function: PhaseFunction | None = None

    def __post_init__(self):
        self.phase_function = self.phase_function or HenyeyGreenstein(self.g)

    @classmethod
    def build(cls, *, geometry: ReceiverGeometry, radius_m: float, tables: dict,
              geometry_indices: np.ndarray | None = None, config: SpectralFirstEntryConfig | None = None,
              progress: Callable[[int, int], None] | None = None) -> SpectralFirstEntry:
        """Fold the geometry rows with every band (steps 1-3).

        Parameters
        ----------
        geometry : ReceiverGeometry
            The unit-sphere geometry.
        radius_m : float
            Glass radius :math:`R`, m.
        tables : dict
            Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
        geometry_indices : (I,) array, optional
            Increasing geometry rows to keep; all by default.
        config : SpectralFirstEntryConfig, optional
            Resolution.
        progress : callable, optional
            Called with (rows done, rows), a row being one radial row of one
            angular index of one branch.

        Returns
        -------
        SpectralFirstEntry

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1, 0.2], mus=[0.02, 0.03], speed=[0.22, 0.21], s0w=[1.0, 1.0], s2w=[0.5, 0.5]),
        ...     config=SpectralFirstEntryConfig(5))
        >>> bands.hit_cdf.shape
        (2, 2, 3, 5, 10)
        """
        config = config or SpectralFirstEntryConfig()
        tables = optical_tables(tables)
        radius_m = float(radius_m)
        indices = _geometry_rows(geometry, geometry_indices)
        if not np.isfinite(radius_m) or radius_m <= 0:
            raise ValueError('finite positive glass radius required')
        path_nodes = geometry.config.path_grid_nodes
        if (path_nodes - 1) % (config.time_nodes - 1):
            raise ValueError('time grid must divide the geometry intervals')
        stride = (path_nodes - 1) // (config.time_nodes - 1)
        radii_m = geometry.radii_unit[indices] * radius_m
        shapes = _table_shapes(geometry, bands=len(tables['mut']), rows=len(indices), time_nodes=config.time_nodes)
        rows = len(indices) * (geometry.config.hit_nodes + geometry.config.miss_nodes)
        done = 0
        data = {}
        for branch in BRANCHES:
            charge = np.empty(shapes[branch + '_charge'])
            cdf = np.empty(shapes[branch + '_cdf'])
            error = np.empty(shapes[branch + '_error'])
            for i, geometry_row in enumerate(indices):
                for j in range(_branch_nodes(geometry, branch)):
                    folded = fold_geometry_row(geometry=geometry, branch=branch, geometry_row=geometry_row, j=j,
                                               r_m=radii_m[i], radius_m=radius_m, mu_t_per_m=tables['mut'],
                                               stride=stride)
                    charge[:, i, j] = folded.charge
                    cdf[:, i, j] = folded.coarse
                    error[:, i, j] = folded.error
                    done += 1
                    if progress is not None:
                        progress(done, rows)
            data[branch + '_charge'] = charge
            data[branch + '_cdf'] = cdf
            data[branch + '_error'] = error
        return cls(radii_m=radii_m, geometry_indices=indices, radius_m=radius_m, g=geometry.g, tables=tables,
                   phase_function=geometry.phase_function, config=config, metadata=_build_metadata(geometry), **data)

    def save(self, directory: str | Path) -> None:
        """Write one ``.npy`` per array, the quadratic bounds if prepared, then ``manifest.json``.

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
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]),
        ...     config=SpectralFirstEntryConfig(time_nodes=9))
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     bands.save(folder)
        ...     loaded = SpectralFirstEntry.load(folder)
        ...     bool(np.array_equal(loaded.hit_cdf, bands.hit_cdf)), loaded.metadata['schema']
        (True, 'lighthit/first-entry-spectral-q1/1')
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ARRAY_NAMES:
            np.save(directory / (name + '.npy'), getattr(self, name), allow_pickle=False)
        self._save_quadratic_bounds(directory)
        self._save_metadata(directory)

    def _save_quadratic_bounds(self, directory: Path) -> None:
        """Write the bounds of step 4, if there are any."""
        if self.quadratic_bounds is None:
            return
        for branch in BRANCHES:
            for grid in ('coarse', 'fine'):
                bounds = getattr(self.quadratic_bounds, grid)[branch]
                file_name = QUADRATIC_BOUND_FILE.format(branch=branch, grid=grid)
                np.save(directory / file_name, bounds, allow_pickle=False)

    def _manifest(self) -> dict:
        """The manifest: metadata, glass, phase function, settings and optics."""
        return dict(self.metadata, radius_m=self.radius_m, **phase_record(self.phase_function), config=asdict(self.config),
                    tables={name: value.tolist() for name, value in self.tables.items()})

    def _save_metadata(self, directory: str | Path) -> None:
        """Write ``manifest.json``."""
        (Path(directory) / 'manifest.json').write_text(json.dumps(self._manifest(), indent=2) + '\n')

    @classmethod
    def load(cls, directory: str | Path) -> SpectralFirstEntry:
        """Read the tables, memory-mapped, with their quadratic bounds if the manifest has them.

        Parameters
        ----------
        directory : str or Path
            Folder written by :meth:`save` or :meth:`build_parallel`.

        Returns
        -------
        SpectralFirstEntry

        Example
        -------
        See :meth:`save`: the tables read back are the ones written.
        """
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['schema'] != SCHEMA:
            raise ValueError('unknown spectral Q1 schema')
        arrays = {name: np.load(directory / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                  for name in ARRAY_NAMES}
        phase = phase_from_options(manifest)
        result = cls(radius_m=manifest['radius_m'], g=phase.mean_cosine, phase_function=phase, tables=optical_tables(manifest['tables']),
                     config=SpectralFirstEntryConfig(**manifest['config']), metadata=manifest, **arrays)
        result._check_shapes()
        if manifest.get('quadratic_time'):
            result.quadratic_bounds = result._load_quadratic_bounds(directory)
        return result

    def _check_shapes(self) -> None:
        """Raise ``ValueError`` unless the arrays have the shapes of step 3 for ``tables`` and ``config``."""
        bands = len(self.tables['mut'])
        for branch in BRANCHES:
            charge = getattr(self, branch + '_charge')
            cdf = getattr(self, branch + '_cdf')
            error = getattr(self, branch + '_error')
            if (charge.ndim != 4 or charge.shape[:2] != (bands, len(self.radii_m)) or charge.shape[-1] != MOMENTS
                    or cdf.shape != charge.shape[:3] + (self.config.time_nodes, MOMENTS)
                    or error.shape != charge.shape):
                raise ValueError('invalid spectral Q1 dimensions')

    def _load_quadratic_bounds(self, directory: Path) -> QuadraticTimeBounds:
        """Read the bounds of step 4, checking shape, finiteness and sign."""
        loaded = dict(coarse={}, fine={})
        for branch in BRANCHES:
            for grid in ('coarse', 'fine'):
                file_name = QUADRATIC_BOUND_FILE.format(branch=branch, grid=grid)
                value = np.load(directory / file_name, mmap_mode='r', allow_pickle=False)
                if (value.shape != getattr(self, branch + '_charge').shape or not np.isfinite(value).all()
                        or np.any(value < 0)):
                    raise ValueError('invalid quadratic time bounds')
                loaded[grid][branch] = value
        return QuadraticTimeBounds(**loaded)

    def prepare_quadratic(self, geometry: ReceiverGeometry, directory: str | Path, *,
                          progress: Callable[[int, int], None] | None = None) -> None:
        r"""Add the bounds of the quadratic panels (step 4) and write them into ``directory``.

        The folded tables are not rewritten; the manifest is replaced last.

        Parameters
        ----------
        geometry : ReceiverGeometry
            The geometry the tables were folded from.
        directory : str or Path
            Folder of the tables.
        progress : callable, optional
            Called with (rows done, rows).

        Returns
        -------
        None

        Example
        -------
        ``tests/test_receiver_spectral.py`` prepares and reads them.
        """
        if geometry_signature(geometry) != self.metadata['geometry_signature']:
            raise ValueError('original geometry reference required')
        self.quadratic_bounds = self._quadratic_bounds(geometry, progress)
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self._save_quadratic_bounds(directory)
        self.metadata.update(quadratic_time=True,
                             deposition_rule='positive quadratic CDF panels with total-variation bounds',
                             fine_deposition_bound='unattenuated geometry variation, conservative for every band')
        temporary = directory / 'deposition-manifest'
        temporary.write_text(json.dumps(self._manifest(), indent=2) + '\n')
        temporary.replace(directory / 'manifest.json')

    def _quadratic_bounds(self, geometry: ReceiverGeometry,
                          progress: Callable[[int, int], None] | None) -> QuadraticTimeBounds:
        r"""Step 4: :math:`\sum_k |\Delta_k \tilde G|\,V^c_k` on the coarse grid, :math:`\sum_k |\Delta_k D|\,V^f_k` on the full one.

        Every panel of a band is a panel of the geometry times a factor in
        [0, 1]: the geometry bounds every band, so the fine bound is the
        same for all bands.
        """
        u_max = self.metadata['time_u_max']
        coarse_rule = quadratic_rule(self.config.time_nodes, u_max)
        fine_rule = quadratic_rule(geometry.config.path_grid_nodes, u_max)
        if not coarse_rule.monotone or not fine_rule.monotone:
            raise ValueError('time mesh is too coarse for positive quadratic panels')
        coarse_bounds = {}
        fine_bounds = {}
        done = 0
        for branch in BRANCHES:
            cdf = getattr(self, branch + '_cdf')
            coarse_bound = np.empty_like(getattr(self, branch + '_charge'))
            fine_bound = np.empty_like(coarse_bound)
            geometry_cdf = getattr(geometry, branch + '_cdf')
            for i, geometry_row in enumerate(self.geometry_indices):
                for j in range(cdf.shape[2]):
                    coarse_bound[:, i, j] = np.sum(abs(np.diff(cdf[:, i, j], axis=1))
                                                   * coarse_rule.total_variation[None, :, None], axis=1)
                    fine_bound[:, i, j] = np.sum(abs(np.diff(geometry_cdf[geometry_row, j], axis=0))
                                                 * fine_rule.total_variation[:, None], axis=0)[None, :]
                done += 1
                if progress is not None:
                    progress(done, len(BRANCHES) * len(self.radii_m))
            coarse_bounds[branch] = coarse_bound
            fine_bounds[branch] = fine_bound
        return QuadraticTimeBounds(coarse=coarse_bounds, fine=fine_bounds)

    def check_geometry(self, geometry: ReceiverGeometry) -> None:
        """Check that ``geometry`` is the one the bands were folded from; remember it once checked.

        Parameters
        ----------
        geometry : ReceiverGeometry
            The geometry of the kernel.

        Returns
        -------
        None
            Raises ``ValueError`` when its :func:`geometry_signature` is not
            the stored one. The check of the same object is not repeated.

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]),
        ...     config=SpectralFirstEntryConfig(time_nodes=9))
        >>> bands.check_geometry(geometry)
        """
        if self.checked_geometry is not None and self.checked_geometry() is geometry:
            return
        if geometry_signature(geometry) != self.metadata['geometry_signature']:
            raise ValueError('spectral Q1 needs its original geometry reference')
        self.checked_geometry = weakref.ref(geometry)

    def band(self, tables: dict) -> int | None:
        """Step 5: the stored band of single-band optics, or None.

        Parameters
        ----------
        tables : dict
            Optics of one band (``mut``, ``mus``, ``speed``).

        Returns
        -------
        int or None
            The first band whose three values agree within
            :data:`BAND_RELATIVE_MATCH`; None for several bands or none.

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1, 0.2], mus=[0.02, 0.03], speed=[0.22, 0.21], s0w=[1.0, 1.0], s2w=[0.5, 0.5]),
        ...     config=SpectralFirstEntryConfig(5))
        >>> bands.band(dict(mut=[0.2], mus=[0.03], speed=[0.21])), bands.band(dict(mut=[0.3], mus=[0.03], speed=[0.21]))
        (1, None)
        """
        if len(tables['mut']) != 1:
            return None
        key = tuple(float(tables[name][0]) for name in ('mut', 'mus', 'speed'))
        if key in self.band_cache:
            return self.band_cache[key]
        samples = np.stack([self.tables[name] for name in ('mut', 'mus', 'speed')], axis=1)
        found = np.flatnonzero(np.all(abs(samples - np.asarray(key)) <= BAND_RELATIVE_MATCH * abs(samples), axis=1))
        if not len(found):
            return None
        self.band_cache[key] = int(found[0])
        return int(found[0])

    def band_optics(self, band: int, caller_optics: dict) -> BandOptics:
        """The :math:`\\mu_t, \\mu_s, v` of the stored ``band`` and the weights :math:`s_0, s_2` of the caller's optics."""
        mu_t_per_m, mu_s_per_m, speed_m_per_ns = [float(self.tables[name][band]) for name in ('mut', 'mus', 'speed')]
        s0, s2 = [float(caller_optics[name][0]) for name in ('s0w', 's2w')]
        return BandOptics(mu_t_per_m=mu_t_per_m, mu_s_per_m=mu_s_per_m, speed_m_per_ns=speed_m_per_ns, s0=s0, s2=s2)

    def band_rows(self, band: int) -> dict:
        """Table rows of one band, sliced once (the tables may be memory maps)."""
        if band not in self.band_row_cache:
            names = ('hit_charge', 'miss_charge', 'hit_error', 'miss_error', 'hit_cdf', 'miss_cdf')
            self.band_row_cache[band] = dict(log_radii=np.log(self.radii_m),
                                             **{name: getattr(self, name)[band] for name in names})
        return self.band_row_cache[band]

    def _resolve_band(self, tables: dict, prepared: PreparedBand | None) -> PreparedBand:
        """Step 5: the stored band and the caller's checked optics; ``ValueError`` outside the tables."""
        if prepared is not None:
            return prepared
        band = self.band(tables)
        if band is None:
            raise ValueError('optical band is outside prepared spectral Q1 tables')
        return PreparedBand(band=band, tables=optical_tables(tables))

    @staticmethod
    def _checked_inputs(groups: PencilGroups, time_edges_ns: ArrayLike, relative_tolerance: float,
                        absolute_tolerance: float) -> CheckedInputs:
        """The edges and the tolerances checked, with the already checked ``groups``."""
        edges = checked_edges(time_edges_ns)
        checked_tolerances(relative_tolerance, absolute_tolerance)
        return CheckedInputs(groups=groups, edges=edges)

    def _refinement_record(self, *, levels: BandLevels, binned: BandBins, budget: float, rules: QuadraticRules | None,
                           geometry: ReceiverGeometry) -> SpectralRefinementRecord:
        """What step 7 and the guards of step 8 did, as the record of the numerics."""
        return SpectralRefinementRecord(
            fine_groups=int(levels.fine.sum()), coarse_groups=int((~levels.fine).sum()),
            bin_l1_bound=max(0., levels.remaining), bin_l1_budget=budget,
            reference_path_nodes=geometry.config.path_grid_nodes, coarse_time_nodes=self.config.time_nodes,
            quadratic_time=rules is not None,
            exact_groups=int(np.sum(levels.fine & ~levels.quadratic)) + binned.guards,
            guard_refinements=int(binned.guards))

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: ArrayLike = (), *, tables: dict,
                   geometry: ReceiverGeometry, relative_tolerance: float = BAND_RELATIVE_TOLERANCE,
                   absolute_tolerance: float = 0.,
                   prepared: PreparedBand | None = None) -> SpectralResponse:
        r"""Charge and time bins of the groups of one OM in one band, the bins within the budget (steps 5-8).

        Parameters
        ----------
        radii : (N,) array
            Distance :math:`r` of the pencil, m.
        angles : (N,) array
            Angle :math:`\theta` of the pencil, rad, in :math:`[0, \pi]`.
        clocks : (N,) array
            Source clock of the group, ns.
        spreads : (N,) array
            Width of the uniform source clock, ns, not negative.
        moments : (N, 2, 10) array
            Moments :math:`c_m` of the two fields, as in
            :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`.
        time_edges_ns : (E,) array
            Bin edges, ns, increasing; none for the charge only.
        tables : dict
            Optics of one band of the caller.
        geometry : ReceiverGeometry
            The geometry of the tables, for the groups folded on the full
            path grid.
        relative_tolerance, absolute_tolerance : float
            :math:`\epsilon` and :math:`B_{abs}` of the budget; the default
            :math:`\epsilon` is the band budget :data:`BAND_RELATIVE_TOLERANCE`
            of the route, the default :math:`B_{abs}` none (the route passes
            its share of the full-spectrum charge).
        prepared : PreparedBand, optional
            The band and optics found before (they are then not checked
            again).

        Returns
        -------
        SpectralResponse
            ``charge`` in the units of the tables, before the collection area.

        Notes
        -----
        The factor :math:`\mu_{s,b} e^{-\mu_{t,b}(r - R)}/r` is applied to the
        stored fold when it is read. Limit :math:`\mu_t \to 0`: the fold is the
        geometry, :math:`G_{bm} = D_m(S_{end}) - D_m(S_f)`, and the charge of a
        group is :math:`\mu_s/r \sum_m c_m\,G_m` (the fold is tested in
        ``tests/test_receiver_spectral.py``).

        Example
        -------
        One group without edges on the tables of two bands, read in band 1
        with the moment :math:`c_0 = 1` of the first field (:math:`s_0 = 1`):
        the charge is :math:`\mu_s e^{-\mu_t (r - R)}/r` times the stored
        ``hit_charge`` of the row, up to the interpolation between the radial
        rows; at a stored row (:math:`r = 10R`, an exact node) it is that
        product itself.

        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> optics = dict(mut=[0.1, 0.2], mus=[0.02, 0.03], speed=[0.22, 0.21], s0w=[1.0, 1.0], s2w=[0.5, 0.5])
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=optics,
        ...     config=SpectralFirstEntryConfig(5))
        >>> moments = np.zeros((1, 2, 10))
        >>> moments[0, 0, 0] = 1.0
        >>> response = bands.sum_groups([2.16], [0.0], [0.0], [0.0], moments, geometry=geometry,
        ...     tables=dict(mut=[0.2], mus=[0.03], speed=[0.21], s0w=[1.0], s2w=[0.5]))
        >>> scale = 0.03 * np.exp(-0.2 * (2.16 - 0.216)) / 2.16
        >>> bool(np.isclose(response.charge, scale * bands.hit_charge[1, 0, 0, 0]))
        True
        """
        self.check_geometry(geometry)
        # 5. the band
        prepared = self._resolve_band(tables, prepared)
        groups = checked_groups(radii, angles, clocks, spreads, moments)
        inputs = self._checked_inputs(groups, time_edges_ns, relative_tolerance, absolute_tolerance)
        optics = self.band_optics(prepared.band, prepared.tables)
        rows = self.band_rows(prepared.band)

        # 6. charge on the full path grid, bounds of the coarse grid
        result = self._charge_and_bounds(inputs.groups, optics, rows)
        charge = float(result.charges.sum())
        budget = bin_budget(charge=charge, relative_tolerance=relative_tolerance,
                            absolute_tolerance=absolute_tolerance)
        if not len(inputs.edges):
            record = SpectralRefinementRecord(fine_groups=0, coarse_groups=len(inputs.groups), bin_l1_bound=0.,
                                              bin_l1_budget=budget)
            return SpectralResponse(charge=charge, bins=np.empty(0), numerics=record.as_dict())

        # 7. levels
        rules = self._quadratic_rules(geometry)
        levels = self._band_levels(bounds=result.bounds, charges=result.charges, budget=budget, rules=rules)

        # 8. bins
        binned = self._sum_bins(groups=inputs.groups, edges=inputs.edges, levels=levels, charges=result.charges,
                                optics=optics, rows=rows, geometry=geometry, rules=rules)
        record = self._refinement_record(levels=levels, binned=binned, budget=budget, rules=rules, geometry=geometry)
        return SpectralResponse(charge=charge, bins=binned.bins, numerics=record.as_dict())

    def _charge_and_bounds(self, groups: PencilGroups, optics: BandOptics, rows: dict) -> BandCharges:
        """Step 6: the charge :math:`q` of every group on the full path grid and its coarse bound :math:`\\sum_m |c_m| e_m`.

        The keyword names ``R``, ``mu``, ``mus`` are those of the kernel:
        :math:`R`, :math:`\\mu_t`, :math:`\\mu_s`.
        """
        return charge_bounds(radii=groups.radii_m, angles=groups.angles, moments=groups.moments,
                             R=self.radius_m, g=self.g, log_radii=rows['log_radii'], mu=optics.mu_t_per_m,
                             mus=optics.mu_s_per_m, speed=optics.speed_m_per_ns, s0=optics.s0, s2=optics.s2,
                             hit_charge=rows['hit_charge'], miss_charge=rows['miss_charge'],
                             hit_error=rows['hit_error'], miss_error=rows['miss_error'])

    def _quadratic_rules(self, geometry: ReceiverGeometry) -> QuadraticRules | None:
        """The quadratic panels of the coarse and of the full grid, or None when the tables have no bounds."""
        if self.quadratic_bounds is None:
            return None
        u_max = self.metadata['time_u_max']
        return QuadraticRules(coarse=quadratic_rule(self.config.time_nodes, u_max),
                              fine=quadratic_rule(geometry.config.path_grid_nodes, u_max))

    def _band_levels(self, *, bounds: np.ndarray, charges: np.ndarray, budget: float,
                     rules: QuadraticRules | None) -> BandLevels:
        r"""Step 7: the groups that go to the full grid, with the bound that is left.

        With quadratic panels (``rules``) :func:`lighthit.receiver_time.time_levels`
        gets the coarse bound :math:`\eta_q + \max_k V^c_k\,|q|` and the fine
        bound :math:`\max_k V^f_k\,|q|`. Without them the groups with the
        largest bounds go to the full grid
        (:func:`lighthit.receiver_time.greedy_count`) until
        :math:`\sum \eta_q` falls to :math:`B`; a budget of zero moves every group.
        """
        fine = np.zeros(len(bounds), bool)
        if rules is not None:
            chosen = time_levels(coarse=bounds + np.max(rules.coarse.total_variation) * abs(charges),
                                 fine=np.max(rules.fine.total_variation) * abs(charges), budget=budget)
            return BandLevels(fine=chosen.level != 0, quadratic=chosen.level != 2, remaining=chosen.remaining)
        remaining = float(bounds.sum())
        if budget == 0:
            fine[:] = True
            remaining = 0.
        elif remaining > budget:
            order = np.argsort(bounds)[::-1]
            greedy = greedy_count(bounds[order], remaining, budget)
            fine[order[:greedy.count]] = True
            remaining = greedy.remaining
        return BandLevels(fine=fine, quadratic=np.zeros(len(bounds), bool), remaining=remaining)

    def _sum_bins(self, *, groups: PencilGroups, edges: np.ndarray, levels: BandLevels, charges: np.ndarray,
                  optics: BandOptics, rows: dict, geometry: ReceiverGeometry,
                  rules: QuadraticRules | None) -> BandBins:
        """Step 8: the bins of the groups, the coarse ones from the stored fold, the others folded on the full grid."""
        u_max = self.metadata['time_u_max']
        coarse_weights = primitive_weights(self.config.time_nodes, u_max)
        fine_weights = primitive_weights(geometry.config.path_grid_nodes, u_max)
        return sum_band_groups(
            radii=groups.radii_m, angles=groups.angles, clocks=groups.clocks_ns, spreads=groups.spreads_ns,
            moments=groups.moments, edges=edges, fine=levels.fine, charges=charges, R=self.radius_m, g=self.g,
            log_radii=rows['log_radii'], mu=optics.mu_t_per_m, mus=optics.mu_s_per_m,
            speed=optics.speed_m_per_ns, s0=optics.s0, s2=optics.s2, maximum=u_max, hit_cdf=rows['hit_cdf'],
            miss_cdf=rows['miss_cdf'], geometry_indices=self.geometry_indices, raw_hit=geometry.hit_cdf,
            raw_miss=geometry.miss_cdf, raw_radii=geometry.radii_unit, raw_excess=geometry.max_excess_unit,
            coarse_sinh=coarse_weights.sinh, coarse_linear=coarse_weights.linear, fine_sinh=fine_weights.sinh,
            fine_linear=fine_weights.linear, quadratic=levels.quadratic, **_panel_arguments(rules))

    @classmethod
    def build_parallel(cls, *, geometry_directory: str | Path, radius_m: float, tables: dict, output: str | Path,
                       jobs: int = 1, config: SpectralFirstEntryConfig | None = None,
                       geometry_indices: np.ndarray | None = None, progress: Callable[[int, int], None] | None = None,
                       overwrite: bool = False, keep_blocks: bool = True) -> SpectralFirstEntry:
        """Fold the bands in radial jobs on worker processes and join them into ``output``.

        The joined arrays are bit for bit those of :meth:`build`. A finished
        table with the same inputs is returned as it is; a job already
        joined or written by the same builder (:func:`builder_digest`) with
        the same inputs is not folded again.

        Parameters
        ----------
        geometry_directory : str or Path
            Folder of the geometry (:meth:`ReceiverGeometry.load`).
        radius_m, tables, config, geometry_indices
            As in :meth:`build`.
        output : str or Path
            Folder of the joined tables; ``blocks/`` holds the jobs.
        jobs : int
            Worker processes.
        progress : callable, optional
            Called with (radial rows done, radial rows) after every job; a
            row of :meth:`build` counts every angular row of both branches.
        overwrite : bool
            Return a finished table with the same inputs instead of
            refusing.
        keep_blocks : bool
            Keep the folders of the jobs.

        Returns
        -------
        SpectralFirstEntry
            Loaded from ``output``.

        Example
        -------
        ``tests/test_receiver_spectral.py`` builds on two workers and
        compares with :meth:`build`.
        """
        geometry = ReceiverGeometry.load(geometry_directory)
        config = config or SpectralFirstEntryConfig()
        tables = optical_tables(tables)
        indices = _geometry_rows(geometry, geometry_indices)
        _checked_jobs(jobs)
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'manifest.json').exists():
            return cls._finished_tables(output, overwrite=overwrite, geometry=geometry, config=config,
                                        radius_m=radius_m, indices=indices, tables=tables)
        blocks = [indices[block] for block in radial_blocks(len(indices))]
        workers = min(jobs, len(blocks))
        arguments = _block_arguments(blocks, geometry_directory=geometry_directory, radius_m=radius_m, tables=tables,
                                     config=config, output=output)
        shapes = _table_shapes(geometry, bands=len(tables['mut']), rows=len(indices), time_nodes=config.time_nodes)
        contract = _build_contract(geometry, indices=indices, radius_m=radius_m, config=config, tables=tables)
        joined = JoinedArrays(output, shapes, contract, axis=1)
        arrays = joined.arrays
        done = _RowsDone(rows=len(indices), progress=progress)
        pending = _pending_blocks(joined, blocks, indices, done)

        def merge(number: int, result: None) -> None:
            """Copy the rows of the finished job ``number`` into the joined tables (the job returns nothing)."""
            part = cls.load(arguments[number]['output'])
            locations = np.searchsorted(indices, part.geometry_indices)
            joined.merge(number, locations, {name: getattr(part, name) for name in arrays}, metadata=part.metadata)
            done.metadata = part.metadata
            done.add(len(locations))
            if not keep_blocks:
                joined.discard(arguments[number]['output'])

        run_blocks(build=build_spectral_block, arguments=arguments, pending=pending, workers=workers, merge=merge)
        for array in arrays.values():
            array.flush()
        radii_m = geometry.radii_unit[indices] * radius_m
        np.save(output / 'radii_m.npy', radii_m, allow_pickle=False)
        np.save(output / 'geometry_indices.npy', indices, allow_pickle=False)
        band_tables = cls(radii_m=radii_m, geometry_indices=indices, radius_m=float(radius_m), g=geometry.g,
                          phase_function=geometry.phase_function,
                          tables=tables, config=config, metadata=dict(done.metadata, parallel_workers=workers),
                          **arrays)
        band_tables._save_metadata(output)
        return cls.load(output)

    @classmethod
    def _finished_tables(cls, output: Path, *, overwrite: bool, geometry: ReceiverGeometry,
                         config: SpectralFirstEntryConfig, radius_m: float, indices: np.ndarray,
                         tables: dict) -> SpectralFirstEntry:
        """The finished tables in ``output`` when ``overwrite`` and their inputs are those given; else an error."""
        if not overwrite:
            raise FileExistsError('completed spectral first-entry tables exist')
        old = cls.load(output)
        if not _same_inputs(old, geometry=geometry, indices=indices, radius_m=radius_m, config=config, tables=tables):
            raise ValueError('completed spectral Q1 has different inputs')
        return old


@dataclass
class _RowsDone:
    """Radial rows joined so far, the metadata of the last joined job, and the ``progress`` callback."""
    rows: int
    progress: Callable[[int, int], None] | None = None
    completed: int = 0
    metadata: dict | None = None

    def add(self, count: int) -> None:
        """Count ``count`` more joined rows and report ``(completed, rows)``."""
        self.completed += count
        if self.progress is not None:
            self.progress(self.completed, self.rows)


def _block_arguments(blocks: list[np.ndarray], *, geometry_directory: str | Path, radius_m: float, tables: dict,
                     config: SpectralFirstEntryConfig, output: Path) -> list[dict]:
    """The arguments of :func:`build_spectral_block` for every radial job, its folder ``output/blocks/NNNN``."""
    return [dict(geometry_directory=str(geometry_directory), radius_m=radius_m, tables=tables,
                 geometry_indices=block, config=asdict(config), output=str(output / 'blocks' / f'{number:04d}'))
            for number, block in enumerate(blocks)]


def _build_contract(geometry: ReceiverGeometry, *, indices: np.ndarray, radius_m: float,
                    config: SpectralFirstEntryConfig, tables: dict) -> dict:
    """The inputs and the builder of the joined tables; jobs joined under another contract are not reused."""
    return dict(geometry=geometry_signature(geometry), indices=indices.tolist(), radius=radius_m,
                config=asdict(config), tables={name: value.tolist() for name, value in tables.items()},
                builder=builder_digest())


def _pending_blocks(joined: JoinedArrays, blocks: list[np.ndarray], indices: np.ndarray,
                    done: _RowsDone) -> list[int]:
    """The numbers of the jobs not yet joined; the joined ones are counted in ``done`` without a progress report."""
    pending = []
    for number, block in enumerate(blocks):
        locations = np.searchsorted(indices, block)
        if joined.contains(number, locations):
            done.metadata = joined.metadata(number)
            done.completed += len(block)
        else:
            pending.append(number)
    return pending


def _same_inputs(old: SpectralFirstEntry, *, geometry: ReceiverGeometry, indices: np.ndarray, radius_m: float,
                 config: SpectralFirstEntryConfig, tables: dict) -> bool:
    """Whether the stored tables ``old`` were folded from exactly these inputs."""
    return (old.metadata['geometry_signature'] == geometry_signature(geometry)
            and np.array_equal(old.geometry_indices, indices)
            and old.radius_m == radius_m and old.config == config
            and same_values(old.tables, tables))


def _panel_arguments(rules: QuadraticRules | None) -> dict:
    """The quadratic panels as the arguments of the band kernel; empty arrays when the tables have none.

    The kernel's names are short: ``*_u`` is :math:`\\sinh u_k` of the panel nodes, ``*_a`` and ``*_b`` the linear
    and quadratic coefficients of the panel, ``*_tv`` its total variation :math:`V_k`.
    """
    names = ('coarse_u', 'coarse_a', 'coarse_b', 'fine_u', 'fine_a', 'fine_b', 'coarse_tv', 'fine_tv')
    if rules is None:
        return {name: np.empty(0) for name in names}
    coarse_rule, fine_rule = rules.coarse, rules.fine
    return dict(coarse_u=coarse_rule.sinh_u, coarse_a=coarse_rule.linear, coarse_b=coarse_rule.quadratic,
                fine_u=fine_rule.sinh_u, fine_a=fine_rule.linear, fine_b=fine_rule.quadratic,
                coarse_tv=coarse_rule.total_variation, fine_tv=fine_rule.total_variation)


def build_spectral_block(arguments: dict) -> None:
    """Fold one radial job of :meth:`SpectralFirstEntry.build_parallel` into its folder, unless it is there.

    Parameters
    ----------
    arguments : dict
        ``geometry_directory``, ``radius_m``, ``tables``,
        ``geometry_indices``, ``config`` (as a dict) and ``output``.

    Returns
    -------
    None

    Example
    -------
    Called in worker processes by :meth:`SpectralFirstEntry.build_parallel`.
    """
    options = dict(arguments)
    output = Path(options.pop('output'))
    config = SpectralFirstEntryConfig(**options.pop('config'))
    geometry = ReceiverGeometry.load(options.pop('geometry_directory'))
    builder = builder_digest()
    if (output / 'manifest.json').exists():
        old = SpectralFirstEntry.load(output)
        if old.metadata.get('builder_sha256') == builder and _same_inputs(
                old, geometry=geometry, indices=options['geometry_indices'], radius_m=options['radius_m'],
                config=config, tables=options['tables']):
            return
    block_tables = SpectralFirstEntry.build(geometry=geometry, config=config, **options)
    block_tables.metadata['builder_sha256'] = builder
    block_tables.save(output)
