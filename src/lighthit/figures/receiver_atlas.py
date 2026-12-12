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
interpolation               :func:`interpolation_error`: the lookup between
                            the rows against direct profiles
coarse time grid            :func:`coarse_time_grid`: a fine profile, its
                            coarse grid and the difference
geometry fold               :func:`geometry_fold`: a geometry profile and its
                            attenuated fold in one band
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..receiver_first_rows import row_direction, spectral_scale
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..receiver_first_atlas import FirstEntryAtlas
    from ..receiver_geometry import GeometryFold, GeometryProfile


def row_directions(r_m: float, radius_m: float, *, hit_nodes: int, miss_nodes: int,
                   ax: Axes | None = None) -> Figure:
    r"""Row directions: :math:`\theta(x)` of the angular rows of both branches at the distance :math:`r`.

    Parameters
    ----------
    r_m, radius_m : float
        :math:`r` and :math:`R`, m.
    hit_nodes, miss_nodes : int
        Angular rows of the two branches.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(row_directions(3.0, 0.216, hit_nodes=3, miss_nodes=5).axes)
    1
    """
    figure, ax = new_axes(ax)
    for branch, count, marker in [('hit', hit_nodes, 'o'), ('miss', miss_nodes, '.')]:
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
    from ..receiver_first_rows import time_map
    figure, ax = new_axes(ax)
    r = atlas.radii_m[radius_index]
    count = getattr(atlas, branch + '_charge').shape[1]
    u = np.linspace(0.0, atlas.metadata['time_u_max'], atlas.config.time_nodes)
    for j in rows:
        theta = row_direction(r=r, R=atlas.radius_m, branch=branch, x=j / (count - 1)).theta
        rows_map = time_map(r=r, R=atlas.radius_m, theta=theta, g=atlas.g,
                            speed_max=float(np.max(atlas.tables['speed'])))
        cdf = getattr(atlas, branch + '_cdf')[radius_index, j, :, 0, 0]
        charge = getattr(atlas, branch + '_charge')[radius_index, j, 0, 0]
        ax.plot(rows_map.front + rows_map.width * np.sinh(u), cdf / charge, '.-', markersize=3,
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


def interpolation_error(theta: np.ndarray, lookup: np.ndarray, direct: np.ndarray, *,
                        ax: Axes | None = None) -> Figure:
    r"""Interpolation: the relative error of the lookup between the rows against direct profiles.

    Parameters
    ----------
    theta : (N,) array
        Angles, rad.
    lookup, direct : (N,) arrays
        Charge of the lookup and of the direct profile.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(interpolation_error(np.array([0.1, 1.0]), np.array([1.0, 2.0]), np.array([1.01, 2.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    error = np.abs(lookup / direct - 1)
    ax.plot(theta, np.maximum(error, 1e-16), 'o')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel(r'$\theta$, rad')
    ax.set_ylabel('|lookup / direct - 1|')
    ax.set_title('Charge between the rows')
    return figure


def coarse_time_grid(u: np.ndarray, fine: np.ndarray, stride: int, *, ax: Axes | None = None) -> Figure:
    r"""Coarse time grid: a fine profile :math:`F(u_k)`, its every ``stride``-th node and their difference.

    Parameters
    ----------
    u : (K,) array
        Fine time nodes.
    fine : (K,) array
        :math:`F(u_k)`.
    stride : int
        :math:`s`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> u = np.linspace(0.0, 4.0, 9)
    >>> len(coarse_time_grid(u, 1 - np.exp(-u), 4).axes)
    2
    """
    figure, ax = new_axes(ax)
    coarse = np.interp(u, u[::stride], fine[::stride])
    ax.plot(u, fine, '.', color='black', label='fine grid')
    ax.plot(u[::stride], fine[::stride], 'o-', color='tab:blue', label=f'every {stride}th node')
    ax.set_xlabel('time coordinate $u$')
    ax.set_ylabel('$F(u)$')
    ax.legend(loc='center right')
    twin = ax.twinx()
    twin.plot(u, fine - coarse, color='tab:red')
    twin.set_ylabel('fine - coarse', color='tab:red')
    ax.set_title(f'Coarse time grid; total variation {np.abs(np.diff(fine - coarse)).sum():.2e}')
    return figure


def geometry_fold(profile: GeometryProfile, folded: GeometryFold, edges_ns: np.ndarray, *,
                  ax: Axes | None = None) -> Figure:
    r"""Geometry fold: the cumulative geometry profile :math:`F_0(S)` and its attenuated charge in time.

    Parameters
    ----------
    profile : GeometryProfile
        :meth:`lighthit.receiver_geometry.ReceiverGeometry.profile`.
    folded : GeometryFold
        :meth:`lighthit.receiver_geometry.ReceiverGeometry.fold` at ``edges_ns``.
    edges_ns : (T,) array
        Time edges, ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    ``tests/test_figures_receiver_atlas.py`` draws it on a small geometry.
    """
    figure, ax = new_axes(ax)
    ax.plot(profile.path_m, profile.cumulative_m_inv[:, 0] / profile.cumulative_m_inv[-1, 0], color='black',
            label='geometry, path $S$ (m)')
    ax.plot(edges_ns, folded.cdf[:, 0] / folded.charge[0], color='tab:blue',
            label='attenuated, $vt$ (ns)')
    ax.set_xscale('log')
    ax.set_xlabel('path, m, or time, ns')
    ax.set_ylabel('cumulative over the total')
    ax.legend(loc='lower right')
    ax.set_title('Geometry profile and its fold')
    return figure
