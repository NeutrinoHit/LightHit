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
=========================  ===========================================================  ==================
symbol                     name in the code                                             unit
=========================  ===========================================================  ==================
:math:`\rho_i`             ``radii_unit[i]``, radial rows                               glass radii
:math:`x_j`                angular coordinate of row ``j``                              1
                           (:func:`lighthit.receiver_first_rows.row_direction`)
:math:`g`                  ``g``, HG asymmetry                                          1
:math:`S`                  photon path from the pencil start                            glass radii
:math:`F(S)`               cumulative profile of the unit                               1/glass radius
                           sphere, ten moments
                           (:func:`lighthit.receiver_first.first_entry_profile`)
:math:`d_x^i d_z^j`        the ten moments of the arrival                               1
                           direction :math:`d` in the frame of the
                           pencil, powers :math:`(i, j)` of
                           :data:`lighthit.receiver_first.MOMENT_POWERS`
:math:`f \in \{0, 2\}`     the two Cherenkov fields, with the                           1
                           weights ``s0w`` and ``s2w`` of a band
                           (:mod:`lighthit.receiver_first_atlas`)
:math:`D(S)`               :math:`\rho F(S)`, stored                                    1
:math:`S_k`                :math:`\rho - 1 + w\sinh u_k`,                               glass radii
                           path grid
:math:`w`                  path scale, :func:`geometry_path_width`                      glass radii
                           (compiled twin:
                           :func:`lighthit._receiver_geometry_lookup.unit_path_width`)
:math:`u_{max}`            ``path_u_max``                                               1
:math:`\epsilon_{max}`     ``max_excess_unit``, longest                                 glass radii
                           excess path of a missing pencil
:math:`S_e`                path to the glass entry of a                                 glass radii
                           hitting pencil
:math:`S_{end}`            :math:`\sqrt{\rho^2 - 1}` (hit),                             glass radii
                           :math:`\rho + \epsilon_{max}` (miss),
                           :func:`path_end`
:math:`R S_{end}`          the path in metres, where                                    m
                           :math:`\mu_t` acts
=========================  ===========================================================  ==================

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
   that :math:`S_k` reaches :math:`S_{end}` for every row (:math:`w \ge 1`),
   with the path scale

   .. math::
       w = 1 + \frac\rho2|\sin\theta|\frac{1 - |g|}{1 + |g|}
           + \frac\rho4(1 - \cos\theta)

   (:func:`geometry_path_width`): the crossing of the glass, the path
   beside the straight line that a scattering adds, which shrinks as
   :math:`(1 - |g|)/(1 + |g|)` when the scattering is more forward, and the
   detour of a pencil turned away from the OM.
4. **Rows**: :math:`D(S_k)` from the PCHIP of :math:`F` (clipped to the
   profile), the total :math:`D(S_{end})` and, for a hitting pencil,
   :math:`D(S_e)`, :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}`,
   where the profile has a kink. :math:`D = \rho F` is stored because the
   light that a pencil sends to the sphere falls as :math:`1/\rho` (the solid
   angle :math:`\pi R^2/r^2` of the glass times a path of the order of
   :math:`r`), so :math:`\rho F` varies slowly with :math:`\rho` and the
   interpolation in :math:`\ln\rho` of step 5 is accurate.

Reading, for a pencil at :math:`r, \theta` and a glass radius :math:`R`
(:meth:`ReceiverGeometry.profile`):

5. **Cell**: bilinear in :math:`\ln\rho` and :math:`x`
   (:func:`lighthit.receiver_first_rows.angular_coordinate`). The rows are
   interpolated at fixed :math:`k`, that is, at fixed :math:`u_k`, not at
   fixed :math:`S`: each row has its own grid
   :math:`S_k = \rho_i - 1 + w_{ij}\sinh u_k`, and the node :math:`k` of the
   pencil is placed at :math:`S_k = \rho - 1 + w(\rho, \theta)\sinh u_k` with
   the :math:`w` of the pencil. The nodes follow the scale of the profile,
   so the same :math:`k` is the same stage of the profile in neighbouring rows.
6. **Profile**: :math:`D/\rho` at the nodes below :math:`S_{end}`, then the
   total, with :math:`S_e` inserted; in metres :math:`S R` and
   :math:`F/R`. Nodes that coincide in metres keep the last value, except
   the first node of the profile, which keeps its own value
   (:func:`merge_coincident_nodes`).
7. **Fold** (:meth:`ReceiverGeometry.fold`): the PCHIP of the profile
   folded with :math:`\mu_t, \mu_s, v` of one band and a clock window
   (:func:`lighthit._receiver_geometry_fold.fold_coefficients`). A
   missing pencil has light beyond :math:`S_{end}`; it is at most
   :math:`\mu_s\,2\pi p_{max}\,e^{-\mu_t R S_{end}}/R` per unit moment, with
   :math:`p_{max} = (1 + |g|)/(4\pi(1 - |g|)^2)` the largest HG value
   (derivation: :func:`tail_bound`).
8. **Groups** (:meth:`ReceiverGeometry.sum_groups`): steps 5-7 compiled for
   the groups of one OM and every band
   (:func:`lighthit._receiver_geometry_lookup.sum_geometry_groups`).

Limits:

* At the edge :math:`\theta = \arcsin(1/\rho)` the pencil is tangent:
  :math:`S_e = \rho\cos\theta = \sqrt{\rho^2 - 1} = S_{end}`, so the hit
  and the miss branches meet; the hit end is moved one float beyond the
  tangent.
* As :math:`\rho \to 1`, :math:`S_{end} = \sqrt{\rho^2 - 1} \to 0` for a hit.
* With :math:`\mu_s = 0` the charge and the tail bound are 0.
* With :math:`g = 0`, :math:`2\pi p_{max} = 1/2`.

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
from numpy.typing import ArrayLike
from scipy.interpolate import PchipInterpolator

from .phase_functions import (HenyeyGreenstein, PhaseFunction, chosen_phase_function, phase_from_options, phase_record,
                              same_phase_function)
from .receiver import SphereSurface
from .receiver_first import first_entry_profile
from .receiver_first_rows import (BRANCHES, MOMENTS, TableCell, angular_coordinate, bilinear_rows, glass_radius,
                                  optical_tables, row_direction, tail_phase_bound)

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
        ``path_order=8`` and ``scatter_order=16`` are the defaults of that
        class too.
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
        :math:`\\mu_s\\int e^{-\\mu_t S}\\,dF_m` per moment, before yield,
        acceptance and area; entries per photon per m\\ :sup:`2` of the
        collection area (:class:`lighthit.receiver_first.FirstEntryProfile`).
    cdf : (T, 10) array
        The same up to :math:`S = vt` at the time edges.
    tail_bound : float
        Bound per unit moment of the light beyond :math:`S_{end}`, m\\ :sup:`-2`
        per photon (0 for a hitting pencil).
    """
    charge: np.ndarray
    cdf: np.ndarray
    tail_bound: float


@dataclass(frozen=True)
class GeometryRow:
    """Rows of one radial and angular position of a branch (:func:`build_row`).

    Attributes
    ----------
    cdf : (K, 10) array
        :math:`D(S_k)` on the path grid.
    total : (10,) array
        :math:`D(S_{end})`.
    entry : (10,) array
        :math:`D(S_e)` for a hitting row, 0 for a missing one.
    """
    cdf: np.ndarray
    total: np.ndarray
    entry: np.ndarray


@dataclass(frozen=True)
class UnitProfile:
    """Cumulative profile of one pencil in glass radii (:meth:`ReceiverGeometry.unit_profile`).

    Attributes
    ----------
    path : (P,) array
        Path nodes :math:`S`, glass radii.
    cumulative : (P, 10) array
        :math:`D/\\rho = F`, 1/glass radius.
    """
    path: np.ndarray
    cumulative: np.ndarray


@dataclass(frozen=True)
class PencilGroups:
    """Validated pencil groups of one OM (:func:`check_groups`).

    Attributes
    ----------
    radii : (G,) array
        Distance, m.
    angles : (G,) array
        Angle, rad, in :math:`[0, \\pi]`.
    clocks : (G,) array
        Clock, ns.
    spreads : (G,) array
        Width of the uniform clock, ns, not negative.
    moments : (G, 2, 10) array
        Arrival moments of the two Cherenkov fields with the acceptance.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    spreads: np.ndarray
    moments: np.ndarray


def check_unit_radii(radii_unit: np.ndarray) -> np.ndarray:
    r"""The radial rows :math:`\rho_i` as a float array: increasing, finite, above 1.

    Parameters
    ----------
    radii_unit : (I,) array_like
        :math:`\rho_i`.

    Returns
    -------
    (I,) array
        With at least two rows.

    Example
    -------
    >>> check_unit_radii([10, 12]).tolist()
    [10.0, 12.0]
    """
    radii = np.asarray(radii_unit, float)
    if (radii.ndim != 1 or len(radii) < 2 or not np.isfinite(radii).all()
            or np.any(np.diff(radii) <= 0) or radii[0] <= 1):
        raise ValueError(f'increasing unit-sphere radii >1 required, got radii of shape {radii.shape}')
    return radii


def check_hg_parameters(g: float, max_excess_unit: float) -> None:
    r"""Reject :math:`|g| \ge 1`, a non-finite :math:`g` and a non-positive :math:`\epsilon_{max}`.

    Parameters
    ----------
    g : float
        HG asymmetry.
    max_excess_unit : float
        :math:`\epsilon_{max}`, glass radii.

    Returns
    -------
    None

    Example
    -------
    >>> check_hg_parameters(g=0.9, max_excess_unit=50.0)
    """
    if not np.isfinite(g) or abs(g) >= 1:
        raise ValueError(f'HG asymmetry g must be finite with |g| < 1, got {g}')
    if not np.isfinite(max_excess_unit) or max_excess_unit <= 0:
        raise ValueError(f'excess-path extent must be finite and positive, got {max_excess_unit}')


def required_u_max(radii: np.ndarray, max_excess_unit: float) -> float:
    r"""The smallest :math:`u_{max} = \operatorname{asinh}(\rho_{max} + \epsilon_{max})` of the path grid.

    With :math:`w \ge 1`, :math:`S_{K-1} = \rho - 1 + w\sinh u_{max} \ge
    \rho + \epsilon_{max} \ge S_{end}` for every row.

    Parameters
    ----------
    radii : (I,) array
        :math:`\rho_i`.
    max_excess_unit : float
        :math:`\epsilon_{max}`.

    Returns
    -------
    float

    Example
    -------
    :math:`\sinh u_{max} = \rho_{max} + \epsilon_{max}`:

    >>> bool(abs(np.sinh(required_u_max(np.array([10.0, 12.0]), 50.0)) - 62.0) < 1e-12)
    True
    """
    return float(np.arcsinh(radii[-1] + max_excess_unit))


def array_shapes(rows: int, config: ReceiverGeometryConfig) -> dict:
    """Shapes of the six geometry arrays except ``radii_unit``, by name.

    Parameters
    ----------
    rows : int
        Radial rows :math:`I`.
    config : ReceiverGeometryConfig
        Resolution.

    Returns
    -------
    dict
        Name to shape: ``(I, J, K, 10)`` for the ``*_cdf``, ``(I, J, 10)``
        for the ``*_total`` and ``hit_entry``.

    Example
    -------
    >>> shapes = array_shapes(2, ReceiverGeometryConfig(hit_nodes=3, miss_nodes=5, path_grid_nodes=9))
    >>> shapes['hit_cdf'], shapes['miss_total'], shapes['hit_entry']
    ((2, 3, 9, 10), (2, 5, 10), (2, 3, 10))
    """
    shapes = {}
    for branch in BRANCHES:
        count = config.hit_nodes if branch == 'hit' else config.miss_nodes
        shapes[branch + '_cdf'] = (rows, count, config.path_grid_nodes, MOMENTS)
        shapes[branch + '_total'] = (rows, count, MOMENTS)
    shapes['hit_entry'] = (rows, config.hit_nodes, MOMENTS)
    return shapes


def geometry_path_width(rho: float, theta: float, g: float) -> float:
    r"""Step 3: the path scale :math:`w` of a row, in glass radii (numpy).

    .. math:: w = 1 + \frac\rho2|\sin\theta|\frac{1 - |g|}{1 + |g|} + \frac\rho4(1 - \cos\theta),

    the formula of
    :func:`lighthit._receiver_geometry_lookup.unit_path_width`, in the same
    order of operations. The first term is the crossing of the glass (it
    keeps :math:`w \ge 1`, which the path grid needs); the second is the
    path beside the straight line that a scattering of the typical angle
    :math:`1 - |g|` adds at the broadside; the third is the detour of a
    pencil turned away from the OM. The coefficients 1/2 and 1/4 set a
    scale of the path grid, not a result.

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
    A pencil at :math:`\rho = 10` pointing away from the OM
    (:math:`\theta = \pi`, :math:`\sin\theta = 0`, :math:`\cos\theta = -1`):
    :math:`w = 1 + 10/4 \cdot 2 = 6`:

    >>> float(geometry_path_width(10.0, np.pi, 0.9))
    6.0
    """
    return 1 + .5 * rho * abs(np.sin(theta)) * (1 - abs(g)) / (1 + abs(g)) + .25 * rho * (1 - np.cos(theta))


def path_end(rho: float, hit: bool, max_excess_unit: float) -> float:
    r""":math:`S_{end}`, the end of the profile of a pencil, glass radii.

    .. math::
        S_{end} = \sqrt{(\rho - 1)(\rho + 1)} \ (\text{hit}, \text{ the tangent}), \qquad
        S_{end} = \rho + \epsilon_{max} \ (\text{miss}) .

    Parameters
    ----------
    rho : float
        :math:`\rho = r/R`.
    hit : bool
        Whether the pencil hits the glass.
    max_excess_unit : float
        :math:`\epsilon_{max}`, glass radii.

    Returns
    -------
    float

    Example
    -------
    The tangent at :math:`\rho = 1.25` is :math:`\sqrt{0.25 \cdot 2.25} = 0.75`;
    a missing pencil ends at :math:`\rho + \epsilon_{max}`:

    >>> float(path_end(1.25, True, 50.0)), float(path_end(10.0, False, 50.0))
    (0.75, 60.0)
    """
    return np.sqrt((rho - 1) * (rho + 1)) if hit else rho + max_excess_unit


def entry_path(rho: float, theta: float) -> float:
    r"""Step 4: :math:`S_e = \rho\cos\theta - \sqrt{1 - \rho^2\sin^2\theta}`, the path to the glass entry.

    The near root of :math:`|{\rm pencil}(S)|^2 = 1` for a pencil at the
    distance :math:`\rho` and the angle :math:`\theta`. In numpy; the
    compiled lookup has its twin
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
    A pencil aimed at the centre from :math:`\rho = 3` enters after
    :math:`3 - 1 = 2` glass radii:

    >>> float(entry_path(3.0, 0.0))
    2.0
    """
    impact = rho * np.sin(theta)
    return rho * np.cos(theta) - np.sqrt(max(0., 1 - impact * impact))


def row_entry_path(rho: float, cosine: float) -> float:
    r"""Step 4: :math:`S_e` of a row from :math:`\cos\theta`, :math:`\rho\cos\theta - \sqrt{1 - \rho^2(1 - \cos^2\theta)}`.

    The same :math:`S_e` as :func:`entry_path`, computed from the cosine
    of the row, which puts it on its side of the edge of the glass; the
    reading of a pencil takes it from the angle (:func:`entry_path`).

    Parameters
    ----------
    rho : float
        :math:`\rho_i` of the row.
    cosine : float
        :math:`\cos\theta` of the row.

    Returns
    -------
    float

    Example
    -------
    >>> float(row_entry_path(3.0, 1.0))
    2.0
    """
    impact = rho * np.sqrt((1 - cosine) * (1 + cosine))
    return rho * cosine - np.sqrt(max(0., 1 - impact * impact))


def tail_bound(r_m: float, theta: float, R: float, g: float, scattering_per_m: float, extinction_per_m: float,
               path_end_m: float, phase_max: float | None = None) -> float:
    r"""Step 7: :math:`\mu_s\,2\pi p_{max}\,e^{-\mu_t R S_{end}}/R` for a missing pencil, 0 for a hitting one.

    For every moment :math:`|d_x^i d_z^j| \le 1`, so the light beyond
    :math:`S_{end}` is at most :math:`\mu_s e^{-\mu_t R S_{end}}\,F_{00}(\infty)`,
    and :math:`F_{00}(\infty) \le 2\pi p_{max}/R`: the visible cap of the
    sphere from a distance :math:`d` has the solid angle
    :math:`2\pi(1 - \sqrt{1 - R^2/d^2}) \le 2\pi R^2/d^2`, so per collection
    area :math:`\pi R^2` at most :math:`2/d^2`. A missing pencil never enters;
    its line has the impact parameter :math:`b = r\sin\theta > R` and
    :math:`\int d\ell/d^2 = \pi/b \le \pi/R` over the whole line; :math:`p_{max}` is the
    largest value of the HG phase function (the same bound as
    :func:`lighthit.receiver_first_fold.tail_bound`). The exponent uses the
    path in metres, :math:`R S_{end}`, because :math:`\mu_t` is in 1/m.

    In numpy, with :math:`p_{max}` of
    :func:`lighthit.phase_functions.hg_phase_extremes`; the compiled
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
        :math:`R S_{end}`, m.
    phase_max : float, optional
        :math:`p_{max}` of a function other than HG
        (:attr:`ReceiverGeometry.tail_phase_max`), 1/sr.

    Returns
    -------
    float
        Per unit moment, per photon, m\ :sup:`-2`.

    Example
    -------
    A pencil aimed near the glass hits it, and has no tail:

    >>> tail_bound(r_m=1.0, theta=0.1, R=0.2, g=0.9, scattering_per_m=0.02, extinction_per_m=0.1, path_end_m=10.0)
    0.0

    A missing pencil with :math:`g = 0` (:math:`2\pi p_{max} = 1/2`),
    :math:`R = 1`: the bound is :math:`\mu_s e^{-\mu_t R S_{end}}/2`:

    >>> bound = tail_bound(r_m=10.0, theta=1.0, R=1.0, g=0.0, scattering_per_m=0.1, extinction_per_m=0.1,
    ...     path_end_m=10.0)
    >>> bool(abs(bound - 0.05 * np.exp(-1.0)) < 1e-15)
    True
    """
    alpha = np.arcsin(R / r_m)
    if phase_max is None:
        phase_max = HenyeyGreenstein(g).extremes().maximum
    return (0. if theta <= alpha
            else scattering_per_m * 2 * np.pi * phase_max / R * np.exp(-extinction_per_m * path_end_m))


def merge_coincident_nodes(profile: GeometryProfile) -> GeometryProfile:
    r"""Drop the nodes of a profile that coincide in metres.

    Of a group of equal nodes the last survives with its own value; the
    first node of the profile keeps its own value, because it is the start
    of the profile.

    Parameters
    ----------
    profile : GeometryProfile
        Nodes, non-decreasing.

    Returns
    -------
    GeometryProfile
        Strictly increasing nodes.

    Example
    -------
    The nodes 0, 1, 1, 2 with values 0, 1, 5, 7 become 0, 1, 2 with values 0, 5, 7:

    >>> merged = merge_coincident_nodes(GeometryProfile(path_m=np.array([0.0, 1.0, 1.0, 2.0]),
    ...     cumulative_m_inv=np.array([[0.0], [1.0], [5.0], [7.0]])))
    >>> merged.path_m.tolist(), merged.cumulative_m_inv[:, 0].tolist()
    ([0.0, 1.0, 2.0], [0.0, 5.0, 7.0])
    """
    path_m = profile.path_m
    if not np.any(np.diff(path_m) == 0):
        return profile
    _, first = np.unique(path_m, return_index=True)
    keep = np.r_[first[1:] - 1, len(path_m) - 1]
    keep[0] = 0
    return GeometryProfile(path_m=path_m[keep], cumulative_m_inv=profile.cumulative_m_inv[keep])


def check_band_optics(extinction: float, scattering: float, speed: float, clock_width: float) -> None:
    r"""Reject optics that are not finite, :math:`\mu_t \le 0`, :math:`\mu_s` outside :math:`[0, \mu_t]`, :math:`v \le 0`, or a negative clock width.

    Parameters
    ----------
    extinction, scattering : float
        :math:`\mu_t` and :math:`\mu_s`, 1/m.
    speed : float
        :math:`v`, m/ns.
    clock_width : float
        Width of a uniform clock, ns.

    Returns
    -------
    None

    Example
    -------
    >>> check_band_optics(extinction=0.1, scattering=0.02, speed=0.22, clock_width=0.0)
    """
    if (not np.isfinite([extinction, scattering, speed, clock_width]).all() or extinction <= 0
            or not 0 <= scattering <= extinction or speed <= 0 or clock_width < 0):
        raise ValueError('positive extinction/speed, valid scattering and nonnegative clock width required, got '
                         f'extinction = {extinction}, scattering = {scattering}, speed = {speed}, '
                         f'clock width = {clock_width}')


def check_time_edges(edges_ns: ArrayLike) -> np.ndarray:
    """The time edges as a float array: none, or at least two, finite and increasing.

    Parameters
    ----------
    edges_ns : (T,) array_like
        Time edges, ns; empty for the charge only.

    Returns
    -------
    (T,) array

    Example
    -------
    >>> check_time_edges([0, 1, 3]).tolist(), check_time_edges(()).tolist()
    ([0.0, 1.0, 3.0], [])
    """
    edges = np.asarray(edges_ns, float)
    if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (len(edges) < 2
                                                                           or np.any(np.diff(edges) <= 0))):
        raise ValueError(f'increasing finite time edges required, got {edges.tolist()}')
    return edges


def check_groups(*, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                 moments: np.ndarray) -> PencilGroups:
    r"""The groups of one OM as float arrays of one length, finite, with angles in :math:`[0, \pi]`.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) array_like
        Distance (m), angle (rad), clock (ns) and width of the uniform clock (ns, not negative).
    moments : (G, 2, 10) array_like
        Arrival moments of the two Cherenkov fields with the acceptance.

    Returns
    -------
    PencilGroups

    Example
    -------
    >>> groups = check_groups(radii=[3.0], angles=[0.5], clocks=[0.0], spreads=[0.0], moments=np.zeros((1, 2, 10)))
    >>> groups.radii.tolist(), groups.moments.shape
    ([3.0], (1, 2, 10))
    """
    groups = PencilGroups(radii=np.asarray(radii, float), angles=np.asarray(angles, float),
                          clocks=np.asarray(clocks, float), spreads=np.asarray(spreads, float),
                          moments=np.asarray(moments, float))
    shape = groups.radii.shape
    if (groups.radii.ndim != 1 or groups.angles.shape != shape or groups.clocks.shape != shape
            or groups.spreads.shape != shape or groups.moments.shape != (len(groups.radii), 2, MOMENTS)
            or any(not np.isfinite(x).all() for x in (groups.radii, groups.angles, groups.clocks,
                                                      groups.spreads, groups.moments))
            or np.any(groups.spreads < 0) or np.any(groups.angles < 0) or np.any(groups.angles > np.pi)):
        raise ValueError('finite group geometry, clocks and two-field moments required: got shapes radii '
                         f'{groups.radii.shape}, angles {groups.angles.shape}, clocks {groups.clocks.shape}, '
                         f'spreads {groups.spreads.shape}, moments {groups.moments.shape}; angles must lie in '
                         '[0, pi] and spreads must not be negative')
    return groups


def build_row(*, rho: float, branch: str, x: float, g: float | None = None, max_excess_unit: float, u: np.ndarray,
              config: ReceiverGeometryConfig, phase_function: PhaseFunction | None = None) -> GeometryRow:
    r"""Steps 1-4 for one row :math:`(\rho_i, x_j)` of a branch.

    Parameters
    ----------
    rho : float
        :math:`\rho_i`, glass radii.
    branch : str
        ``'hit'`` or ``'miss'``.
    x : float
        Angular coordinate of the row, :math:`[0, 1]`.
    g : float
        HG asymmetry.
    max_excess_unit : float
        :math:`\epsilon_{max}`, glass radii.
    u : (K,) array
        The grid :math:`u_k`.
    config : ReceiverGeometryConfig
        Resolution of the profile.

    Returns
    -------
    GeometryRow

    Example
    -------
    The first node of the path grid is :math:`S_0 = \rho - 1`, where the
    stored :math:`D` is 0:

    >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    >>> row = build_row(rho=10.0, branch='miss', x=0.5, g=0.9, max_excess_unit=50.0,
    ...     u=np.linspace(0.0, float(np.arcsinh(62.0)), 9), config=config)
    >>> row.cdf.shape, float(row.cdf[0].max())
    ((9, 10), 0.0)
    """
    hit = branch == 'hit'
    phase = chosen_phase_function(g, phase_function)
    # 1. the direction of the row
    direction = row_direction(r=rho, R=1., branch=branch, x=x)
    # 2. the profile to the end of the path; the hit end is one float beyond
    # the tangent, so that the tangent node is inside
    end = path_end(rho, hit, max_excess_unit)
    if hit:
        end = np.nextafter(end, np.inf)
    profile = first_entry_profile(SphereSurface(1.), distance_m=rho, direction_cosine=direction.cosine,
                                  phase_function=phase, max_path_m=end, path_nodes=config.path_nodes,
                                  path_order=config.path_order, scatter_order=config.scatter_order)
    curve = PchipInterpolator(profile.path_m, profile.cumulative_m_inv, axis=0)
    # 3. the path grid
    width = geometry_path_width(rho, direction.theta, phase.mean_cosine)
    nodes = np.clip(rho - 1 + width * np.sinh(u), profile.path_m[0], profile.path_m[-1])
    # 4. the rows D = rho F: at the grid, at the end, at the entry
    cdf = curve(nodes) * rho
    total = profile.cumulative_m_inv[-1] * rho
    entry = np.zeros_like(total)
    if hit:
        entry_node = np.clip(row_entry_path(rho, direction.cosine), profile.path_m[0], profile.path_m[-1])
        entry = curve(entry_node) * rho
    return GeometryRow(cdf=cdf, total=total, entry=entry)


@dataclass
class ReceiverGeometry:
    r"""The geometry rows of the unit sphere.

    Attributes
    ----------
    radii_unit : (I,) array
        :math:`\rho_i`, increasing, above 1.
    g : float
        HG asymmetry; for another function its mean cosine, which only sets
        the scale of the path grid (:func:`geometry_path_width`).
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
    phase_function : lighthit.phase_functions.PhaseFunction
        The function of the rows; None is HG with ``g``.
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
    phase_function: PhaseFunction | None = None

    def __post_init__(self):
        self.phase_function = self.phase_function or HenyeyGreenstein(self.g)
        radii = np.asarray(self.radii_unit, float)
        check_unit_radii(radii)
        check_hg_parameters(self.g, self.max_excess_unit)
        required = required_u_max(radii, self.max_excess_unit)
        if not np.isfinite(self.path_u_max) or self.path_u_max < required:
            raise ValueError(f'path_u_max must be finite and >= asinh(rho_max + epsilon_max) = {required}, '
                             f'got {self.path_u_max}')
        for name, shape in array_shapes(len(radii), self.config).items():
            if getattr(self, name).shape != shape:
                raise ValueError(f'{name} must have shape {shape}, got {getattr(self, name).shape}')

    @property
    def tail_phase_max(self) -> float | None:
        r""":math:`p_{max}` of the tail bound of every row, 1/sr; None for HG, whose bound follows from ``g``.

        The shortest table path over :math:`r + R` is that of the largest
        radius, :math:`(\rho_{max} + \epsilon_{max})/(\rho_{max} + 1)`
        (:func:`lighthit.receiver_first_rows.tail_phase_bound`).
        """
        if isinstance(self.phase_function, HenyeyGreenstein):
            return None
        rho = float(self.radii_unit[-1])
        return tail_phase_bound(self.phase_function, (rho + self.max_excess_unit) / (rho + 1))

    @classmethod
    def build(cls, *, radii_unit: np.ndarray, g: float | None = None, max_excess_unit: float,
              config: ReceiverGeometryConfig | None = None, path_u_max: float | None = None,
              progress: Callable[[int, int], None] | None = None,
              phase_function: PhaseFunction | None = None) -> ReceiverGeometry:
        """Profiles of every row (steps 1-4, one :func:`build_row` per row).

        Parameters
        ----------
        radii_unit : (I,) array
            :math:`\\rho_i`, increasing, above 1.
        g : float
            HG asymmetry, or
        phase_function : lighthit.phase_functions.PhaseFunction
            any phase function.
        max_excess_unit : float
            :math:`\\epsilon_{max}`, glass radii.
        config : ReceiverGeometryConfig, optional
            Resolution.
        path_u_max : float, optional
            :math:`u_{max}`; the smallest allowed by default
            (:func:`required_u_max`).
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
        radii = check_unit_radii(radii_unit)
        phase = chosen_phase_function(g, phase_function)
        check_hg_parameters(phase.mean_cosine, max_excess_unit)
        required = required_u_max(radii, max_excess_unit)
        u_max = required if path_u_max is None else float(path_u_max)
        if not np.isfinite(u_max) or u_max < required:
            raise ValueError(f'shared path grid too short: u_max = {u_max}, required {required}')
        u = np.linspace(0., u_max, config.path_grid_nodes)
        rows = len(radii) * (config.hit_nodes + config.miss_nodes)
        data = {}
        done = 0
        for branch in BRANCHES:
            count = config.hit_nodes if branch == 'hit' else config.miss_nodes
            cdf = np.zeros((len(radii), count, len(u), MOMENTS))
            total = np.zeros((len(radii), count, MOMENTS))
            entry = np.zeros_like(total)
            for i, rho in enumerate(radii):
                for j, x in enumerate(np.linspace(0., 1., count)):
                    row = build_row(rho=rho, branch=branch, x=x, phase_function=phase,
                                    max_excess_unit=max_excess_unit, u=u, config=config)
                    cdf[i, j] = row.cdf
                    total[i, j] = row.total
                    entry[i, j] = row.entry
                    done += 1
                    if progress is not None:
                        progress(done, rows)
            data[branch + '_cdf'] = cdf
            data[branch + '_total'] = total
            if branch == 'hit':
                data['hit_entry'] = entry
        return cls(radii_unit=radii.copy(), g=phase.mean_cosine, max_excess_unit=float(max_excess_unit),
                   config=config, path_u_max=u_max, phase_function=phase, **data)

    def geometry_cell(self, rho: float, theta: float) -> TableCell:
        r"""Step 5: the cell of a pencil, bilinear in :math:`\ln\rho` and :math:`x`.

        The branch is ``'hit'`` for :math:`\theta \le \arcsin(1/\rho)`. The
        angular coordinate :math:`x` is that of
        :func:`lighthit.receiver_first_rows.angular_coordinate`; the radial
        row is the one below :math:`\ln\rho`, clipped to the table.

        Parameters
        ----------
        rho : float
            :math:`\rho = r/R`, inside the radial rows.
        theta : float
            Angle, rad.

        Returns
        -------
        lighthit.receiver_first_rows.TableCell

        Example
        -------
        :math:`\rho = 12` is the upper row of the table, so the cell is the
        first with the radial fraction 1:

        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> cell = geometry.geometry_cell(12.0, 0.0)
        >>> cell.branch, int(cell.i), int(cell.j), float(cell.radial_fraction)
        ('hit', 0, 0, 1.0)
        """
        hit = theta <= np.arcsin(1 / rho)
        branch = 'hit' if hit else 'miss'
        x = angular_coordinate(r=rho, R=1., theta=theta, branch=branch)
        grid = np.log(self.radii_unit)
        i = np.clip(np.searchsorted(grid, np.log(rho)) - 1, 0, len(grid) - 2)
        values = getattr(self, branch + '_cdf')
        coordinate = x * (values.shape[1] - 1)
        j = min(int(coordinate), values.shape[1] - 2)
        return TableCell(branch=branch, i=i, j=j,
                         radial_fraction=np.clip((np.log(rho) - grid[i]) / (grid[i + 1] - grid[i]), 0., 1.),
                         angular_fraction=coordinate - j)

    def unit_profile(self, rho: float, theta: float, cell: TableCell) -> UnitProfile:
        r"""Step 6: the interpolated profile :math:`D/\rho` of a pencil in glass radii.

        The nodes are the :math:`S_k` below :math:`S_{end}`, then
        :math:`S_{end}` with the total; for a hitting pencil the node
        :math:`S_e` is inserted in order, where the profile has a kink.

        Parameters
        ----------
        rho : float
            :math:`\rho = r/R`.
        theta : float
            Angle, rad.
        cell : TableCell
            From :meth:`geometry_cell`.

        Returns
        -------
        UnitProfile

        Example
        -------
        A missing pencil ends at :math:`S_{end} = \rho + \epsilon_{max}`:

        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> float(geometry.unit_profile(11.0, 2.0, geometry.geometry_cell(11.0, 2.0)).path[-1])
        61.0
        """
        hit = cell.branch == 'hit'
        cumulative = bilinear_rows(getattr(self, cell.branch + '_cdf'), cell) / rho
        total = bilinear_rows(getattr(self, cell.branch + '_total'), cell) / rho
        width = geometry_path_width(rho, theta, self.g)
        paths = rho - 1 + width * np.sinh(np.linspace(0., self.path_u_max, self.config.path_grid_nodes))
        end = path_end(rho, hit, self.max_excess_unit)
        interior = paths < end
        paths = np.r_[paths[interior], end]
        cumulative = np.concatenate((cumulative[interior], total[None, :]), axis=0)
        if hit:
            entry = entry_path(rho, theta)
            if paths[0] < entry < paths[-1]:
                index = np.searchsorted(paths, entry)
                paths = np.insert(paths, index, entry)
                cumulative = np.insert(cumulative, index, bilinear_rows(self.hit_entry, cell) / rho, axis=0)
        return UnitProfile(path=paths, cumulative=cumulative)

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
        rho = float(distance_m) / R
        theta = float(theta)
        if not self.radii_unit[0] <= rho <= self.radii_unit[-1] or not 0 <= theta <= np.pi:
            raise ValueError(f'source geometry outside unit-sphere atlas: rho = {rho} outside the radial rows '
                             f'[{self.radii_unit[0]}, {self.radii_unit[-1]}] or theta = {theta} outside [0, pi]')

        # 5. the cell
        cell = self.geometry_cell(rho, theta)
        # 6. the nodes below the end, the total, the entry; in metres S R and F / R
        unit = self.unit_profile(rho, theta, cell)
        in_metres = GeometryProfile(path_m=unit.path * R, cumulative_m_inv=unit.cumulative / R)
        return merge_coincident_nodes(in_metres)

    def fold(self, distance_m: float, theta: float, surface: SphereSurface, *, extinction_per_m: float,
             scattering_per_m: float, speed_m_per_ns: float, time_edges_ns: ArrayLike = (),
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
        # deferred: the compiled fold is imported only when a fold is asked for (Numba compile time)
        from ._receiver_geometry_fold import fold_coefficients
        extinction = float(extinction_per_m)
        scattering = float(scattering_per_m)
        speed = float(speed_m_per_ns)
        clock_width = float(clock_width_ns)
        check_band_optics(extinction=extinction, scattering=scattering, speed=speed, clock_width=clock_width)
        times = check_time_edges(time_edges_ns)
        profile = self.profile(distance_m, theta, surface, receiver=receiver)
        coefficients = np.ascontiguousarray(PchipInterpolator(profile.path_m, profile.cumulative_m_inv, axis=0).c)
        folded = fold_coefficients(path=profile.path_m, coeff=coefficients, extinction_per_m=extinction,
                                   scattering_per_m=scattering, speed_m_per_ns=speed,
                                   edges=times, clock_width=clock_width)
        bound = tail_bound(r_m=distance_m, theta=theta, R=glass_radius(surface, receiver), g=self.g,
                           scattering_per_m=scattering, extinction_per_m=extinction, path_end_m=profile.path_m[-1],
                           phase_max=self.tail_phase_max)
        return GeometryFold(charge=folded.charge, cdf=folded.cdf, tail_bound=float(bound))

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: ArrayLike = (), *, surface: SphereSurface,
                   tables: dict) -> GeometryBins:
        """Charge, time bins and tail bound of the groups of one OM over the given bands (step 8).

        Parameters
        ----------
        radii, angles, clocks, spreads, moments
            Groups, as in :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`:
            distance (m), angle (rad), clock (ns), width of the uniform
            clock (ns) and the arrival moments of the two Cherenkov fields
            with the acceptance, shape ``(G, 2, 10)``.
        time_edges_ns : (E,) array
            Bin edges, ns; none for the charge only.
        surface : SphereSurface
            One glass radius.
        tables : dict
            Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`):
            ``mut``, ``mus`` (1/m), ``speed`` (m/ns) and the weights ``s0w``,
            ``s2w`` of the two fields in each band.

        Returns
        -------
        lighthit._receiver_geometry_lookup.GeometryBins

        Example
        -------
        One group of a unit moment 1 in the first moment of the field 0, at
        :math:`r = 2.3` m, :math:`\\theta = 2` and a glass radius 0.2 m; the
        charge of the one band equals that of :meth:`fold` of the same pencil
        weighted by the moments, within the 0.1 % quoted above
        (``tests/test_receiver_geometry.py`` compares every moment and bin):

        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> moments = np.zeros((1, 2, 10))
        >>> moments[0, 0, 0] = 1.0
        >>> bands = dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.0])
        >>> bins = geometry.sum_groups([2.3], [2.0], [0.0], [0.0], moments, surface=SphereSurface(0.2), tables=bands)
        >>> folded = geometry.fold(2.3, 2.0, SphereSurface(0.2), extinction_per_m=0.1, scattering_per_m=0.02,
        ...     speed_m_per_ns=0.22)
        >>> bool(abs(float(bins.charge) / folded.charge[0] - 1) < 1e-3)
        True
        """
        # deferred: importing the lookup module compiles Numba kernels
        from ._receiver_geometry_lookup import sum_geometry_groups
        optics = optical_tables(tables)
        groups = check_groups(radii=radii, angles=angles, clocks=clocks, spreads=spreads, moments=moments)
        if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
            raise ValueError('one explicit sphere radius required')
        edges = check_time_edges(time_edges_ns)
        R = float(surface.radius_m)
        return sum_geometry_groups(radii=groups.radii, angles=groups.angles, clocks=groups.clocks,
                                   spreads=groups.spreads, moments=groups.moments,
                                   edges=edges, R=R, g=self.g, log_radii=np.log(self.radii_unit * R),
                                   maximum=self.path_u_max, max_excess=self.max_excess_unit, hit_cdf=self.hit_cdf,
                                   hit_total=self.hit_total, hit_entry=self.hit_entry, miss_cdf=self.miss_cdf,
                                   miss_total=self.miss_total, extinction_per_m=optics['mut'],
                                   scattering_per_m=optics['mus'], speed_m_per_ns=optics['speed'],
                                   weight_field0=optics['s0w'], weight_field2=optics['s2w'],
                                   phase_max=self.tail_phase_max)

    def save(self, directory: str | Path) -> None:
        """Write one ``.npy`` per array and ``manifest.json``.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        None

        Notes
        -----
        The manifest records ``convergence_verified=False``: the build does
        not measure the convergence of the stored resolution.

        Example
        -------
        ``tests/test_receiver_geometry.py`` saves and loads a geometry.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ARRAY_NAMES:
            np.save(directory / (name + '.npy'), getattr(self, name), allow_pickle=False)
        write_manifest(directory, phase_function=self.phase_function, max_excess_unit=self.max_excess_unit, config=self.config,
                       path_u_max=self.path_u_max)

    @classmethod
    def build_parallel(cls, *, radii_unit: np.ndarray, g: float | None = None, max_excess_unit: float,
                       output: str | Path,
                       config: ReceiverGeometryConfig | None = None, jobs: int = 1, overwrite: bool = False,
                       progress: Callable[[int, int], None] | None = None,
                       keep_blocks: bool = True,
                       phase_function: PhaseFunction | None = None) -> ReceiverGeometry:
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
            Continue an interrupted build in ``output`` (one with
            ``build-progress.json``); a finished geometry is never
            overwritten.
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
        phase = chosen_phase_function(g, phase_function)
        radii = check_unit_radii(radii_unit)
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('positive integer worker count required')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / 'manifest.json'
        if manifest.exists():
            if not overwrite:
                raise FileExistsError(str(manifest))
            if not (output / 'build-progress.json').exists():
                raise ValueError('output holds a finished geometry without build-progress.json; choose a new output directory')
        u_max = required_u_max(radii, max_excess_unit)
        blocks = radial_blocks(len(radii))
        workers = min(jobs, len(blocks))
        joined = JoinedArrays(output, array_shapes(len(radii), config), dict(radii=radii.tolist(), **phase_record(phase),
                                                   excess=max_excess_unit,
                                                   config=asdict(config), u_max=u_max,
                                                   builder=builder_fingerprint()))
        arrays = joined.arrays
        if manifest.exists():
            manifest.unlink()
        arguments = [dict(radii_unit=radii[block], phase_function=phase, max_excess_unit=max_excess_unit, config=asdict(config),
                          path_u_max=u_max, output=str(output / 'blocks' / f'{number:04d}'))
                     for number, block in enumerate(blocks)]
        complete = sum(len(blocks[number]) for number in range(len(blocks)) if joined.contains(number, blocks[number]))

        def merge(number: int, _result: None) -> None:
            """Copy the rows of a finished job into the joined geometry (the job returns nothing)."""
            nonlocal complete
            block = cls.load(arguments[number]['output'])
            joined.merge(number, blocks[number], {name: getattr(block, name) for name in arrays})
            if not keep_blocks:
                joined.discard(arguments[number]['output'])
            complete += len(block.radii_unit)
            if progress is not None:
                progress(complete, len(radii))

        pending = [number for number in range(len(blocks)) if not joined.contains(number, blocks[number])]
        run_blocks(build=build_geometry_block, arguments=arguments, pending=pending, workers=workers, merge=merge)
        for array in arrays.values():
            array.flush()
        # the joined arrays are written; only the manifest is left
        np.save(output / 'radii_unit.npy', radii, allow_pickle=False)
        write_manifest(output, phase_function=phase, max_excess_unit=float(max_excess_unit), config=config, path_u_max=u_max,
                       builder_sha256=builder_fingerprint())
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
        phase = phase_from_options(metadata)
        return cls(g=phase.mean_cosine, phase_function=phase, max_excess_unit=metadata['max_excess_unit'],
                   config=ReceiverGeometryConfig(**metadata['config']), path_u_max=metadata['path_u_max'], **arrays)


def write_manifest(directory: Path, *, g: float | None = None, max_excess_unit: float, config: ReceiverGeometryConfig,
                   path_u_max: float, builder_sha256: str | None = None,
                   phase_function: PhaseFunction | None = None) -> None:
    """Write ``manifest.json`` of a geometry; ``builder_sha256`` only for a geometry of :meth:`ReceiverGeometry.build_parallel`.

    Parameters
    ----------
    directory : Path
        Existing folder of the geometry.
    g or phase_function, max_excess_unit, config, path_u_max
        The attributes of :class:`ReceiverGeometry` of the same names.
    builder_sha256 : str, optional
        :func:`builder_fingerprint` of the build.

    Returns
    -------
    None

    Notes
    -----
    The manifest records ``convergence_verified=False``: the build does not
    measure the convergence of the stored resolution.

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     write_manifest(Path(folder), g=0.9, max_excess_unit=50.0, config=ReceiverGeometryConfig(),
    ...                    path_u_max=4.8)
    ...     json.loads((Path(folder) / 'manifest.json').read_text())['schema']
    'lighthit/first-entry-geometry/1'
    """
    phase = chosen_phase_function(g, phase_function)
    metadata = dict(schema=SCHEMA, **phase_record(phase), max_excess_unit=max_excess_unit, config=asdict(config),
                    path_u_max=path_u_max, convergence_verified=False)
    if builder_sha256 is not None:
        metadata['builder_sha256'] = builder_sha256
    (directory / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')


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
    from . import (_phase_function_numba, _receiver_first_numba, phase_functions, receiver_first,
                   receiver_first_rows)
    from ._table_checkpoint import source_fingerprint
    return source_fingerprint([__file__] + [module.__file__ for module in (receiver_first, _receiver_first_numba,
                                                                           receiver_first_rows, phase_functions,
                                                                           _phase_function_numba)])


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
                and same_phase_function(stored.phase_function, options['phase_function'])
                and stored.max_excess_unit == options['max_excess_unit']
                and stored.path_u_max == options['path_u_max']):
            return
    geometry = ReceiverGeometry.build(**options, config=config)
    geometry.save(output)
    write_manifest(output, phase_function=geometry.phase_function, max_excess_unit=geometry.max_excess_unit, config=geometry.config,
                   path_u_max=geometry.path_u_max, builder_sha256=fingerprint)

