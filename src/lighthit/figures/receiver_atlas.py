r"""Figures of the order-1 tables of the glass.

Why
---
The order-1 light that a pencil sends into a small glass sphere is stored in
tables: rows over the angle of the pencil, over its distance and over a time
coordinate. A reader who trusts the tables has to see what a row looks like,
how the lookup between the rows compares with a direct profile, and how a
coarse time grid or a band fold changes the numbers. Each figure shows one
step.

Notation
--------
===================  ========================  =============  ===================================================================
symbol               code                      unit           meaning
===================  ========================  =============  ===================================================================
:math:`r`            ``r_m``                   m              distance of the pencil to the glass centre
:math:`R`            ``radius_m``              m              glass radius
:math:`\theta`       ``theta``                 rad            angle of the pencil to the direction of the OM
:math:`x`            ``x``                     --             angular coordinate of a row, :math:`x_j = j/(N - 1)`
:math:`\alpha`       --                        rad            edge angle :math:`\arcsin(R/r)` at which a pencil grazes the glass;
                                                              ``hit`` rows lie below it, ``miss`` rows above
``hit``, ``miss``    ``branch``                --             the pencil enters the glass, or only passes it
:math:`t_f`          ``front``                 ns             front of the time map, :math:`(r - R)/v_{max}`
:math:`w`            ``width``                 ns             width of the time map
:math:`u`            ``u``                     --             time coordinate, :math:`t = t_f + w\sinh u`
:math:`F_{00}`       ``cdf[..., 0, 0]``        --             cumulative charge, field 0 (``s0w``), moment 0
:math:`Q_{00}`       ``charge[..., 0, 0]`` --                 charge, field 0, moment 0
:math:`\sigma_0`     ``scale``                 1/m\ :sup:`2`  :math:`\sum_b s_{0,b}\mu_{s,b}e^{-\mu_{t,b}(r - R)}/r`
                                                              (:func:`~lighthit.receiver_first_rows.spectral_scale`)
:math:`e/Q`          ``error``                 --             error bound of a coarse grid over the charge
:math:`G_{b0}`       --                        --             folded geometry charge of band :math:`b`
===================  ========================  =============  ===================================================================

Method
------
One function per step of the tables (:mod:`lighthit.receiver_first_rows`,
:mod:`lighthit.receiver_first_atlas`, :mod:`lighthit.receiver_first_adaptive`,
:mod:`lighthit.receiver_geometry`; the method in full:
``docs/order1-tables.md``):

==========================  ==================================================
step                        figure
==========================  ==================================================
row directions              :func:`row_directions`: the angles of the angular
                            rows of both branches at one distance
rows in time                :func:`row_profiles`: the cumulative charge of
                            some rows against the time
charge table                :func:`charge_table`: the charge of the rows
                            against the angle, at every radius
clock primitive             :func:`clock_primitive`: a profile and its
                            average over a uniform clock window
interpolation               :func:`interpolation_error`: the lookup between
                            the rows against direct profiles
coarse time grid            :func:`coarse_time_grid`: a fine profile, its
                            coarse grid and the difference
geometry fold               :func:`geometry_fold`: a geometry profile and its
                            attenuated fold in one band
band tables                 :func:`band_tables`: the charge of the rows of
                            every band against the angle
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np

from ..medium import Medium, synthetic_medium
from ..receiver import SphereSurface
from ..receiver_first import first_entry_profile
from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from ..receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from ..receiver_first_fold import fold_first_entry
from ..receiver_first_rows import BRANCHES, miss_path_extent, row_direction, spectral_scale, time_map
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..receiver_first_adaptive import AdaptiveFirstEntry
    from ..receiver_first_spectral import SpectralFirstEntry
    from ..receiver_geometry import GeometryFold, GeometryProfile

#: Path nodes of the direct profiles of :func:`interpolation_error`: twice
#: the default of the atlas, whose rows change by 1.3e-6 of the charge from
#: 128 to 256 nodes (``scripts/order1_tables.py``, section 3).
DIRECT_PATH_NODES = 256

#: Relative tail left beyond the path of a direct miss profile
#: (:func:`lighthit.receiver_first_rows.miss_path_extent`). It is a
#: hundred times below the error of the direct rows themselves (1.3e-6,
#: :data:`DIRECT_PATH_NODES`).
DIRECT_TAIL = 1e-8

#: Width of the plotted time range of :func:`clock_primitive`, in widths :math:`w`
#: of the time map after the front: the time map is built so that the profile
#: lives within a few widths of the front. A display range only.
PLOT_WIDTHS = 4

#: Points of the time axis of :func:`clock_primitive`.
PLOT_POINTS = 400

#: Errors at rounding level are drawn at this floor of the logarithmic axis of :func:`interpolation_error`.
ERROR_FLOOR = 1e-16

BranchName = Literal["hit", "miss"]


def check_branch(branch: str) -> None:
    """Reject a branch other than ``'hit'`` or ``'miss'``.

    Example
    -------
    >>> check_branch("hit")
    >>> check_branch("edge")
    Traceback (most recent call last):
        ...
    ValueError: branch must be 'hit' or 'miss', got 'edge'
    """
    if branch not in BRANCHES:
        raise ValueError(f"branch must be 'hit' or 'miss', got {branch!r}")


def row_angles_rad(*, r_m: float, radius_m: float, branch: BranchName, x: np.ndarray) -> np.ndarray:
    r"""The angles :math:`\theta(x)` of the angular rows at the coordinates ``x``.

    The rows of a branch sit at :math:`x_j = j/(N - 1)`; the lookup between
    two rows is read at :math:`x_j + 1/(2(N - 1))`
    (:func:`lighthit.receiver_first_rows.row_direction`).

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    branch : {'hit', 'miss'}
        Branch of the rows.
    x : (N,) array
        Angular coordinates.

    Returns
    -------
    (N,) array
        :math:`\theta`, rad.

    Example
    -------
    The ``hit`` rows start at :math:`\theta = 0`, straight at the glass, and
    end at the edge :math:`\alpha = \arcsin(R/r)`:

    >>> theta = row_angles_rad(r_m=3.0, radius_m=0.216, branch="hit", x=np.array([0.0, 1.0]))
    >>> bool(theta[0] == 0.0), bool(np.isclose(theta[1], np.arcsin(0.216 / 3.0)))
    (True, True)
    """
    return np.array([row_direction(r=r_m, R=radius_m, branch=branch, x=value).theta for value in x])


def direct_path_extent_m(*, r_m: float, radius_m: float, branch: BranchName, g: float, tables: dict) -> float:
    r"""Length of the path of a direct first-entry profile, m.

    A ``hit`` pencil reaches the glass within the tangent length
    :math:`\sqrt{(r - R)(r + R)} = \sqrt{r^2 - R^2}`; the path ends one
    unit in the last place above it (``np.nextafter``), so that the tangent
    ray itself is inside the path. A ``miss`` profile ends where only the
    relative tail :data:`DIRECT_TAIL` is left
    (:func:`lighthit.receiver_first_rows.miss_path_extent`).

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    branch : {'hit', 'miss'}
        Branch of the row.
    g : float
        HG asymmetry.
    tables : dict
        Optics (:func:`lighthit.receiver_first_rows.optical_tables`).

    Returns
    -------
    float
        Path, m.

    Example
    -------
    :math:`r = 5` m and :math:`R = 3` m give the tangent length 4 m:

    >>> round(direct_path_extent_m(r_m=5.0, radius_m=3.0, branch="hit", g=0.9, tables={}), 12)
    4.0
    """
    check_branch(branch)
    if branch == 'hit':
        return float(np.nextafter(np.sqrt((r_m - radius_m) * (r_m + radius_m)), np.inf))
    return miss_path_extent(r=r_m, R=radius_m, g=g, tables=tables, relative=DIRECT_TAIL)


def example_geometry() -> tuple[ReceiverGeometry, SphereSurface, Medium]:
    """A small geometry table, the glass of radius 0.216 m and the water, for the examples of this module."""
    water = synthetic_medium()
    geometry = ReceiverGeometry.build(radii_unit=np.array([9.0, 12.0]), g=water.g, max_excess_unit=200.0,
                                      config=ReceiverGeometryConfig(hit_nodes=5, miss_nodes=9, path_grid_nodes=33,
                                                                    path_nodes=32))
    return geometry, SphereSurface(0.216), water


def example_atlas() -> FirstEntryAtlas:
    """A small atlas of a glass of radius 0.216 m at two radii, for the examples of this module."""
    water = synthetic_medium()
    tables = dict(mut=np.array([water.extinction_per_m]), mus=np.array([water.scattering_per_m]),
                  speed=np.array([water.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))
    return FirstEntryAtlas.build(radii_m=np.array([2.0, 2.5]), surface=SphereSurface(0.216), g=water.g,
                                 tables=tables,
                                 config=FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=9, time_nodes=33,
                                                              path_nodes=32))


def row_directions(config: FirstEntryAtlasConfig, *, r_m: float, radius_m: float, ax: Axes | None = None) -> Figure:
    r"""Row directions: :math:`\theta(x)` of the angular rows of both branches at the distance :math:`r`.

    Parameters
    ----------
    The dotted line is the edge :math:`\alpha = \arcsin(R/r)`, the angle at which
    a pencil grazes the glass sphere: the ``hit`` rows lie below it and the
    ``miss`` rows above it.

    Parameters
    ----------
    config : FirstEntryAtlasConfig
        Its ``hit_nodes`` and ``miss_nodes``.
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    Three ``hit`` and five ``miss`` rows give two lines of points and the edge line:

    >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
    >>> config = FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=5)
    >>> figure = row_directions(config, r_m=3.0, radius_m=0.216)
    >>> [len(line.get_xdata()) for line in figure.axes[0].lines]
    [3, 5, 2]
    """
    figure, ax = new_axes(ax)
    for branch, count, marker in [('hit', config.hit_nodes, 'o'), ('miss', config.miss_nodes, '.')]:
        x = np.linspace(0.0, 1.0, count)
        theta = row_angles_rad(r_m=r_m, radius_m=radius_m, branch=branch, x=x)
        ax.plot(x, theta, marker, label=f'{branch}, {count} rows')
    ax.axhline(np.arcsin(radius_m / r_m), color='grey', linestyle=':', label=r'edge $\alpha$')
    ax.set_yscale('log')
    ax.set_xlabel('angular coordinate $x$')
    ax.set_ylabel(r'$\theta$, rad')
    ax.legend(loc='lower right')
    ax.set_title(f'Angular rows at r = {r_m:g} m')
    return figure


def row_profiles(atlas: FirstEntryAtlas, *, radius_index: int, branch: BranchName, rows: list[int],
                 ax: Axes | None = None) -> Figure:
    r"""Rows in time: :math:`F_{00}(t_k)` of some angular rows, over its charge.

    A row is stored at :math:`u_k = k\,u_{max}/(K - 1)` and its time is
    :math:`t_k = t_f + w\sinh u_k`, with :math:`t_f` and :math:`w` of
    :func:`lighthit.receiver_first_rows.time_map`. The curve is
    :math:`F_{00}(t_k)/Q_{00}`, ending at 1.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables; the arrays ``{branch}_cdf`` and ``{branch}_charge`` have the
        axes (radius :math:`i`, row :math:`j`, time :math:`k`, field, moment), the
        last two being 0 for the first field and its zeroth moment.
    radius_index : int
        Radial row :math:`i`.
    branch : {'hit', 'miss'}
        Branch of the rows.
    rows : list of int
        Angular rows :math:`j`.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``branch`` is not ``'hit'`` or ``'miss'``.

    Example
    -------
    Every curve is a cumulative charge, so it ends at 1:

    >>> figure = row_profiles(example_atlas(), radius_index=0, branch="miss", rows=[1, 4])
    >>> [round(float(line.get_ydata()[-1]), 6) for line in figure.axes[0].lines]
    [1.0, 1.0]
    """
    check_branch(branch)
    figure, ax = new_axes(ax)
    r = atlas.radii_m[radius_index]
    count = getattr(atlas, branch + '_charge').shape[1]
    u = np.linspace(0.0, atlas.metadata['time_u_max'], atlas.config.time_nodes)
    for j in rows:
        theta = row_angles_rad(r_m=r, radius_m=atlas.radius_m, branch=branch, x=np.array([j / (count - 1)]))[0]
        time_axis = time_map(r=r, R=atlas.radius_m, theta=theta, g=atlas.g,
                            speed_max=float(np.max(atlas.tables['speed'])))
        cdf = getattr(atlas, branch + '_cdf')[radius_index, j, :, 0, 0]
        charge = getattr(atlas, branch + '_charge')[radius_index, j, 0, 0]
        ax.plot(time_axis.front + time_axis.width * np.sinh(u), cdf / charge, '.-', markersize=3,
                label=rf'$\theta$ = {theta:.3g} rad')
    ax.set_xscale('log')
    ax.set_xlabel('time after the emission, ns')
    ax.set_ylabel('cumulative charge over the charge')
    ax.legend(loc='lower right')
    ax.set_title(f'Rows of the {branch} branch at r = {r:.3g} m')
    return figure


def charge_table(atlas: FirstEntryAtlas, *, ax: Axes | None = None) -> Figure:
    r"""Charge table: :math:`\sigma_0 Q_{00}` of the rows against :math:`\theta`, one line per radius.

    Here :math:`\sigma_0` is the scale of the first spectral weight,
    :math:`\sigma_0(r) = \sum_b s_{0,b}\mu_{s,b}e^{-\mu_{t,b}(r - R)}/r`, in
    1/m\ :sup:`2` (:func:`lighthit.receiver_first_rows.spectral_scale`, element 0);
    the tables store :math:`Q_{00}` over this scale, so the product is the charge per
    photon of the pencil, in m\ :sup:`-2`.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables (axes of the arrays as in :func:`row_profiles`).
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    One line per radius of the atlas, with the 5 ``hit`` and 9 ``miss`` rows of the example:

    >>> figure = charge_table(example_atlas())
    >>> [len(line.get_xdata()) for line in figure.axes[0].lines]
    [14, 14]
    """
    figure, ax = new_axes(ax)
    for i, r in enumerate(atlas.radii_m):
        sigma_0 = spectral_scale(r, atlas.radius_m, atlas.tables)[0]
        theta = []
        charge = []
        for branch in BRANCHES:
            table = getattr(atlas, branch + '_charge')
            count = table.shape[1]
            theta += list(row_angles_rad(r_m=r, radius_m=atlas.radius_m, branch=branch,
                                         x=np.linspace(0.0, 1.0, count)))
            charge += list(table[i, :, 0, 0] * sigma_0)
        ax.plot(theta, charge, '.-', markersize=3, label=f'r = {r:.3g} m')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel(r'charge per photon, m$^{-2}$')
    ax.legend(loc='lower left')
    ax.set_title('Order-1 charge of the rows')
    return figure


def clock_primitive(atlas: FirstEntryAtlas, *, r_m: float, theta: float, window_ns: float,
                    ax: Axes | None = None) -> Figure:
    r"""Clock primitive: the profile :math:`F(t)` of a pencil and its average over a clock window :math:`\Delta`.

    The average is :math:`(P(t + \Delta/2) - P(t - \Delta/2))/\Delta`, with
    :math:`P` from the stored time primitive :math:`I` (steps 6 and 9 of
    :mod:`lighthit.receiver_first_rows`); both are over the charge.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables.
    r_m, theta : float
        The pencil, m and rad.
    window_ns : float
        :math:`\Delta`, ns.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The plot starts :math:`\Delta` before the front, where nothing has arrived yet:

    >>> figure = clock_primitive(example_atlas(), r_m=2.2, theta=0.5, window_ns=5.0)
    >>> [round(float(line.get_ydata()[0]), 12) for line in figure.axes[0].lines[:2]]
    [0.0, 0.0]
    """
    figure, ax = new_axes(ax)
    time_axis = time_map(r=r_m, R=atlas.radius_m, theta=theta, g=atlas.g,
                         speed_max=float(np.max(atlas.tables['speed'])))
    times = time_axis.front + np.linspace(-window_ns, PLOT_WIDTHS * time_axis.width + window_ns, PLOT_POINTS)
    charge = atlas.moments(r_m, theta).charge[0, 0]
    for width, style, label in [(0., '-', 'profile $F(t)$'), (window_ns, '--', f'clock window {window_ns:g} ns')]:
        cdf = atlas.moments(r_m, theta, times, clock_width_ns=width).cdf[:, 0, 0]
        ax.plot(times, cdf / charge, style, label=label)
    ax.axvline(time_axis.front, color='grey', linestyle=':', label='front $t_f$')
    ax.set_xlabel('time after the emission, ns')
    ax.set_ylabel('cumulative charge over the charge')
    ax.legend(loc='lower right')
    ax.set_title(rf'Clock window at r = {r_m:g} m, $\theta$ = {theta:g} rad')
    return figure


def direct_charge(atlas: FirstEntryAtlas, surface: SphereSurface, *, r_m: float, theta: float,
                  branch: BranchName) -> float:
    r"""The charge :math:`Q_{00}` of a pencil from its direct profile, not from the tables.

    The direct profile of :func:`lighthit.receiver_first.first_entry_profile` on
    :data:`DIRECT_PATH_NODES` path nodes, over the path of
    :func:`direct_path_extent_m`, is folded with the optics of the atlas
    (:func:`lighthit.receiver_first_fold.fold_first_entry`) and the zeroth moment of
    the first field is returned.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        Optics (``tables``), asymmetry ``g`` and the radius of the glass.
    surface : SphereSurface
        The glass of the atlas.
    r_m, theta : float
        The pencil, m and rad.
    branch : {'hit', 'miss'}
        Branch of the pencil.

    Returns
    -------
    float
        :math:`Q_{00}`, m\ :sup:`-2` per photon.

    Example
    -------
    The direct charge agrees with the lookup of the atlas to a fraction of a percent:

    >>> atlas = example_atlas()
    >>> direct = direct_charge(atlas, SphereSurface(0.216), r_m=2.0, theta=0.1, branch="hit")
    >>> bool(abs(atlas.moments(2.0, 0.1).charge[0, 0] / direct - 1) < 0.01)
    True
    """
    weights = np.stack((atlas.tables['s0w'], atlas.tables['s2w']), axis=-1)
    extent_m = direct_path_extent_m(r_m=r_m, radius_m=atlas.radius_m, branch=branch, g=atlas.g,
                                    tables=atlas.tables)
    profile = first_entry_profile(surface, distance_m=r_m, direction_cosine=np.cos(theta), g=atlas.g,
                                  max_path_m=extent_m, path_nodes=DIRECT_PATH_NODES)
    folded = fold_first_entry(profile, extinction_per_m=atlas.tables['mut'],
                              scattering_per_m=atlas.tables['mus'], speed_m_per_ns=atlas.tables['speed'],
                              spectral_weights=weights)
    return float(folded.charge[0, 0])


def interpolation_error(atlas: FirstEntryAtlas, surface: SphereSurface, *, radius_index: int, every: int,
                        ax: Axes | None = None) -> Figure:
    r"""Interpolation: the relative error of the lookup halfway between the angular rows against direct profiles.

    At every ``every``-th cell of both branches, at the radial row
    ``radius_index``, the charge :meth:`FirstEntryAtlas.moments` reads is
    compared with the fold (:func:`lighthit.receiver_first_fold.fold_first_entry`)
    of the direct profile (:func:`lighthit.receiver_first.first_entry_profile`)
    on :data:`DIRECT_PATH_NODES` nodes; a miss profile ends at
    :func:`lighthit.receiver_first_rows.miss_path_extent` with the tail
    :data:`DIRECT_TAIL`.

    The dotted line is the edge :math:`\alpha = \arcsin(R/r)`; the ``hit`` rows lie
    below it and the ``miss`` rows above it. Errors at rounding level are drawn at
    :data:`ERROR_FLOOR`.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables.
    surface : SphereSurface
        The glass of the atlas.
    radius_index : int
        Radial row :math:`i`.
    every : int
        Step between the cells drawn.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The 5 ``hit`` and 9 ``miss`` rows have 4 and 8 cells; every 3rd cell of them is drawn:

    >>> figure = interpolation_error(example_atlas(), SphereSurface(0.216), radius_index=0, every=3)
    >>> [len(line.get_xdata()) for line in figure.axes[0].lines]
    [2, 3, 2]
    """
    figure, ax = new_axes(ax)
    r = float(atlas.radii_m[radius_index])
    R = atlas.radius_m
    for branch, marker in zip(BRANCHES, 'os'):
        count = getattr(atlas, branch + '_charge').shape[1]
        theta = []
        error = []
        for j in range(0, count - 1, every):
            angle = row_angles_rad(r_m=r, radius_m=R, branch=branch, x=np.array([(j + 0.5) / (count - 1)]))[0]
            direct = direct_charge(atlas, surface, r_m=r, theta=angle, branch=branch)
            theta.append(angle)
            error.append(abs(atlas.moments(r, angle).charge[0, 0] / direct - 1))
        ax.plot(theta, np.maximum(error, ERROR_FLOOR), marker, label=branch)
    ax.axvline(np.arcsin(R / r), color='grey', linestyle=':', label=r'edge $\alpha$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel('|lookup / direct - 1|')
    ax.legend(loc='upper right')
    ax.set_title(f'Charge halfway between the angular rows, r = {r:.3g} m')
    return figure


def coarse_time_grid(adaptive: AdaptiveFirstEntry, *, radius_index: int, branch: BranchName, row: int,
                     ax: Axes | None = None) -> Figure:
    r"""Coarse time grid: a fine row :math:`F(u_k)`, its coarse row and their difference, over the charge.

    Parameters
    ----------
    adaptive : AdaptiveFirstEntry
        The fine atlas and its coarse time grid.
    radius_index, row : int
        Radial and angular row.
    branch : {'hit', 'miss'}
        Branch of the row.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If ``branch`` is not ``'hit'`` or ``'miss'``.

    Example
    -------
    The fine grid of the example has 33 time nodes and the coarse one, with
    ``stride=4``, has 9:

    >>> from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
    >>> adaptive = AdaptiveFirstEntry.of(example_atlas(), stride=4)
    >>> figure = coarse_time_grid(adaptive, radius_index=0, branch="miss", row=4)
    >>> [len(line.get_xdata()) for line in figure.axes[0].lines]
    [33, 9]
    """
    check_branch(branch)
    figure, ax = new_axes(ax)
    fine_atlas = adaptive.fine
    u_max = fine_atlas.metadata['time_u_max']
    u = np.linspace(0.0, u_max, fine_atlas.config.time_nodes)
    u_coarse = np.linspace(0.0, u_max, adaptive.coarse.config.time_nodes)
    charge = getattr(fine_atlas, branch + '_charge')[radius_index, row, 0, 0]
    fine = getattr(fine_atlas, branch + '_cdf')[radius_index, row, :, 0, 0] / charge
    coarse = getattr(adaptive.coarse, branch + '_cdf')[radius_index, row, :, 0, 0] / charge
    error = getattr(adaptive, branch + '_error')[radius_index, row, 0, 0] / charge
    ax.plot(u, fine, '.', color='black', label='fine grid')
    ax.plot(u_coarse, coarse, 'o-', color='tab:blue', label=f'coarse grid, {len(u_coarse)} nodes')
    ax.set_xlabel('time coordinate $u$')
    ax.set_ylabel('$F(u)$ over the charge')
    ax.legend(loc='center right')
    twin = ax.twinx()
    twin.plot(u, fine - np.interp(u, u_coarse, coarse), color='tab:red')
    twin.set_ylabel('fine - coarse', color='tab:red')
    ax.set_title(f'Coarse time grid; error bound e/Q = {error:.2e}')
    return figure


def geometry_fold(profile: GeometryProfile, folded: GeometryFold, edges_ns: np.ndarray, *, speed_m_per_ns: float,
                  ax: Axes | None = None) -> Figure:
    r"""Geometry fold: the geometry profile :math:`F_0` at :math:`t = S/v` and its attenuated charge, over their totals.

    Parameters
    ----------
    profile : GeometryProfile
        :meth:`lighthit.receiver_geometry.ReceiverGeometry.profile`.
    folded : GeometryFold
        :meth:`lighthit.receiver_geometry.ReceiverGeometry.fold` at ``edges_ns``.
    edges_ns : (T,) array
        Time edges of ``folded``, ns.
    speed_m_per_ns : float
        :math:`v` of the band, m/ns.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The geometry curve is cumulative over its total and ends at 1; the fold stops at
    the last time edge (60 ns) and is a little below 1 there:

    >>> geometry, surface, water = example_geometry()
    >>> edges = np.arange(8.0, 60.0, 1.0)
    >>> profile = geometry.profile(2.2, 0.5, surface)
    >>> folded = geometry.fold(2.2, 0.5, surface, extinction_per_m=water.extinction_per_m,
    ...                        scattering_per_m=water.scattering_per_m, speed_m_per_ns=water.speed_m_per_ns,
    ...                        time_edges_ns=edges)
    >>> figure = geometry_fold(profile, folded, edges, speed_m_per_ns=water.speed_m_per_ns)
    >>> [round(float(line.get_ydata()[-1]), 3) for line in figure.axes[0].lines]
    [1.0, 0.999]
    """
    figure, ax = new_axes(ax)
    ax.plot(profile.path_m / speed_m_per_ns, profile.cumulative_m_inv[:, 0] / profile.cumulative_m_inv[-1, 0],
            color='black', label='geometry, before the attenuation')
    ax.plot(edges_ns, folded.cdf[:, 0] / folded.charge[0], color='tab:blue', label='attenuated in the band')
    ax.set_xscale('log')
    ax.set_xlabel('time after the emission, ns')
    ax.set_ylabel('cumulative over the total')
    ax.legend(loc='lower right')
    ax.set_title('Geometry profile and its fold')
    return figure


def band_tables(spectral: SpectralFirstEntry, *, radius_index: int, ax: Axes | None = None) -> Figure:
    r"""Band tables: the charge :math:`G_{b0}` of the rows of every band against :math:`\theta`, at one radius.

    Before the factor :math:`\mu_{s,b} e^{-\mu_{t,b}(r - R)}/r` of the
    reading (step 2 of :mod:`lighthit.receiver_first_spectral`), so the
    bands differ by the attenuation behind the front only.

    Parameters
    ----------
    spectral : SpectralFirstEntry
        The band tables.
    radius_index : int
        Radial row :math:`i` of the band tables.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    Two bands give two lines, each over the 5 ``hit`` and 9 ``miss`` rows:

    >>> from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
    >>> geometry, surface, water = example_geometry()
    >>> bands = dict(mut=np.array([0.05, 0.2]), mus=np.array([0.02, 0.03]), speed=np.array([0.22, 0.21]),
    ...              s0w=np.ones(2), s2w=np.zeros(2))
    >>> spectral = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=bands,
    ...                                     config=SpectralFirstEntryConfig(time_nodes=17))
    >>> figure = band_tables(spectral, radius_index=0)
    >>> [len(line.get_xdata()) for line in figure.axes[0].lines]
    [14, 14]
    """
    figure, ax = new_axes(ax)
    r = float(spectral.radii_m[radius_index])
    for band, extinction in enumerate(spectral.tables['mut']):
        theta = []
        charge = []
        for branch in BRANCHES:
            table = getattr(spectral, branch + '_charge')
            count = table.shape[2]
            theta += list(row_angles_rad(r_m=r, radius_m=spectral.radius_m, branch=branch,
                                         x=np.linspace(0.0, 1.0, count)))
            charge += list(table[band, radius_index, :, 0])
        ax.plot(theta, charge, '.-', markersize=3, label=rf'$\mu_t$ = {extinction:.3g} 1/m')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel('folded geometry charge $G_{b0}$')
    ax.legend(loc='lower left')
    ax.set_title(f'Band tables at r = {r:.3g} m')
    return figure
