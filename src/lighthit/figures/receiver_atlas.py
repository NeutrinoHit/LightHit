r"""Figures of the order-1 tables of the glass.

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

from typing import TYPE_CHECKING

import numpy as np

from ..receiver_first_rows import BRANCHES, miss_path_extent, row_direction, spectral_scale, time_map
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..receiver import SphereSurface
    from ..receiver_first_adaptive import AdaptiveFirstEntry
    from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
    from ..receiver_first_spectral import SpectralFirstEntry
    from ..receiver_geometry import GeometryFold, GeometryProfile

#: Path nodes of the direct profiles of :func:`interpolation_error`: twice
#: the default of the atlas, whose rows change by 1.3e-6 of the charge from
#: 128 to 256 nodes (``scripts/order1_tables.py``, section 3).
DIRECT_PATH_NODES = 256

#: Relative tail left beyond the path of a direct miss profile
#: (:func:`lighthit.receiver_first_rows.miss_path_extent`); chosen by hand,
#: far below the errors drawn.
DIRECT_TAIL = 1e-8


def row_directions(config: FirstEntryAtlasConfig, *, r_m: float, radius_m: float, ax: Axes | None = None) -> Figure:
    r"""Row directions: :math:`\theta(x)` of the angular rows of both branches at the distance :math:`r`.

    Parameters
    ----------
    config : FirstEntryAtlasConfig
        Its ``hit_nodes`` and ``miss_nodes``.
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver_first_atlas import FirstEntryAtlasConfig
    >>> len(row_directions(FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=5), r_m=3.0, radius_m=0.216).axes)
    1
    """
    figure, ax = new_axes(ax)
    for branch, count, marker in [('hit', config.hit_nodes, 'o'), ('miss', config.miss_nodes, '.')]:
        x = np.linspace(0.0, 1.0, count)
        theta = [row_direction(r=r_m, R=radius_m, branch=branch, x=value).theta for value in x]
        ax.plot(x, theta, marker, label=f'{branch}, {count} rows')
    ax.axhline(np.arcsin(radius_m / r_m), color='grey', linestyle=':', label=r'edge $\alpha$')
    ax.set_yscale('log')
    ax.set_xlabel('angular coordinate $x$')
    ax.set_ylabel(r'$\theta$, rad')
    ax.legend(loc='lower right')
    ax.set_title(f'Angular rows at r = {r_m:g} m')
    return figure


def row_profiles(atlas: FirstEntryAtlas, *, radius_index: int, branch: str, rows: list[int],
                 ax: Axes | None = None) -> Figure:
    r"""Rows in time: :math:`F_{00}(t_k)` of some angular rows, over its charge.

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables.
    radius_index : int
        Radial row :math:`i`.
    branch : str
        ``'hit'`` or ``'miss'``.
    rows : list of int
        Angular rows :math:`j`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small atlas.
    """
    figure, ax = new_axes(ax)
    r = atlas.radii_m[radius_index]
    count = getattr(atlas, branch + '_charge').shape[1]
    u = np.linspace(0.0, atlas.metadata['time_u_max'], atlas.config.time_nodes)
    for j in rows:
        theta = row_direction(r=r, R=atlas.radius_m, branch=branch, x=j / (count - 1)).theta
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

    Parameters
    ----------
    atlas : FirstEntryAtlas
        The tables.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small atlas.
    """
    figure, ax = new_axes(ax)
    for i, r in enumerate(atlas.radii_m):
        scale = spectral_scale(r, atlas.radius_m, atlas.tables)[0]
        theta = []
        charge = []
        for branch in ('hit', 'miss'):
            table = getattr(atlas, branch + '_charge')
            count = table.shape[1]
            theta += [row_direction(r=r, R=atlas.radius_m, branch=branch, x=j / (count - 1)).theta
                      for j in range(count)]
            charge += list(table[i, :, 0, 0] * scale)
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

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small atlas.
    """
    figure, ax = new_axes(ax)
    time_axis = time_map(r=r_m, R=atlas.radius_m, theta=theta, g=atlas.g,
                         speed_max=float(np.max(atlas.tables['speed'])))
    times = time_axis.front + np.linspace(-window_ns, 4 * time_axis.width + window_ns, 400)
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

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small atlas.
    """
    from ..receiver_first import first_entry_profile
    from ..receiver_first_fold import fold_first_entry
    figure, ax = new_axes(ax)
    r = float(atlas.radii_m[radius_index])
    R = atlas.radius_m
    weights = np.stack((atlas.tables['s0w'], atlas.tables['s2w']), axis=-1)
    for branch, marker in zip(BRANCHES, 'os'):
        count = getattr(atlas, branch + '_charge').shape[1]
        theta = []
        error = []
        for j in range(0, count - 1, every):
            angle = row_direction(r=r, R=R, branch=branch, x=(j + 0.5) / (count - 1)).theta
            extent = (np.nextafter(np.sqrt((r - R) * (r + R)), np.inf) if branch == 'hit'
                      else miss_path_extent(r=r, R=R, g=atlas.g, tables=atlas.tables, relative=DIRECT_TAIL))
            profile = first_entry_profile(surface, distance_m=r, direction_cosine=np.cos(angle), g=atlas.g,
                                          max_path_m=extent, path_nodes=DIRECT_PATH_NODES)
            direct = fold_first_entry(profile, extinction_per_m=atlas.tables['mut'],
                                      scattering_per_m=atlas.tables['mus'], speed_m_per_ns=atlas.tables['speed'],
                                      spectral_weights=weights).charge[0, 0]
            theta.append(angle)
            error.append(abs(atlas.moments(r, angle).charge[0, 0] / direct - 1))
        ax.plot(theta, np.maximum(error, 1e-16), marker, label=branch)
    ax.axvline(np.arcsin(R / r), color='grey', linestyle=':', label=r'edge $\alpha$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel('|lookup / direct - 1|')
    ax.legend(loc='upper right')
    ax.set_title(f'Charge halfway between the angular rows, r = {r:.3g} m')
    return figure


def coarse_time_grid(adaptive: AdaptiveFirstEntry, *, radius_index: int, branch: str, row: int,
                     ax: Axes | None = None) -> Figure:
    r"""Coarse time grid: a fine row :math:`F(u_k)`, its coarse row and their difference, over the charge.

    Parameters
    ----------
    adaptive : AdaptiveFirstEntry
        The fine atlas and its coarse time grid.
    radius_index, row : int
        Radial and angular row.
    branch : str
        ``'hit'`` or ``'miss'``.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small atlas.
    """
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

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small geometry.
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

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on small tables.
    """
    figure, ax = new_axes(ax)
    r = float(spectral.radii_m[radius_index])
    for band, extinction in enumerate(spectral.tables['mut']):
        theta = []
        charge = []
        for branch in BRANCHES:
            table = getattr(spectral, branch + '_charge')
            count = table.shape[2]
            theta += [row_direction(r=r, R=spectral.radius_m, branch=branch, x=j / (count - 1)).theta
                      for j in range(count)]
            charge += list(table[band, radius_index, :, 0])
        ax.plot(theta, charge, '.-', markersize=3, label=rf'$\mu_t$ = {extinction:.3g} 1/m')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel('folded geometry charge $G_{b0}$')
    ax.legend(loc='lower left')
    ax.set_title(f'Band tables at r = {r:.3g} m')
    return figure
