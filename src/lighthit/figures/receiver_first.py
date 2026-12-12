r"""Figures of the glass receiver: :mod:`lighthit.receiver_first`, :mod:`lighthit.receiver_first_fold`, :mod:`lighthit.receiver_adjoint`.

One function per step that has an intermediate result:

==================================  ==============================================
step                                figure
==================================  ==============================================
first 1-2. pencil and path grid     :func:`pencil`: the glass, the pencil, its
                                    entry, tangent point and path nodes
first 3-4. profile                  :func:`entry_profiles`: :math:`F_1(S)` for a
                                    few directions of the pencil
first 4. over the sphere            :func:`profile_over_directions`: the ten
                                    moments at :math:`S_{max}` against
                                    :math:`\cos\theta`
fold 1. path density                :func:`path_density`: :math:`dF_1/dS` and the
                                    attenuated density
fold 3-4. charge in time            :func:`fold_in_time`: :math:`C(t)/Q` of the
                                    flat and of a directional response
adjoint 4-6. exterior importance    :func:`exterior_orders`: :math:`|h_{00}|` of
                                    the orders against :math:`r`
==================================  ==============================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..receiver_first import MOMENT_POWERS, path_grid, pencil_geometry
from ..receiver_first_fold import path_density as density_of_profile
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..receiver_adjoint import ExteriorSolution
    from ..receiver_first import FirstEntryProfile
    from ..receiver_first_fold import FoldedFirstEntry

#: Names of the orders of scattering, in the order of ``components``.
ORDER_NAMES = ("order 0", "order 1", r"order $\geq 2$")


def moment_name(i: int, j: int) -> str:
    """TeX label of the moment :math:`d_x^i d_z^j`."""
    x = "" if i == 0 else ("d_x" if i == 1 else f"d_x^{i}")
    z = "" if j == 0 else ("d_z" if j == 1 else f"d_z^{j}")
    return f"${x}{z}$" if x or z else "$1$"


def pencil(r: float, *, direction_cosine: float, g: float, maximum: float, path_nodes: int = 32,
           ax: "Axes | None" = None) -> "Figure":
    r"""First entry steps 1-2: the unit glass, the pencil and its path grid.

    The pencil starts at :math:`(0, r)` in glass radii; the dots
    are the nodes of :func:`lighthit.receiver_first.path_grid`, the cross the
    entry (if the pencil hits) and the ring the tangent point.

    Parameters
    ----------
    r : float
        Distance of the pencil start from the centre, glass radii.
    direction_cosine : float
        :math:`\cos\theta` between the pencil and the direction to the centre.
    g : float
        Mean cosine of the scattering.
    maximum : float
        Path of the pencil drawn, glass radii.
    path_nodes : int
        Base nodes of the path grid; the default 32 keeps the dots apart
        (the profiles use 256).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(pencil(3.0, direction_cosine=0.95, g=0.9, maximum=8.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.0, 6.0))
    geometry = pencil_geometry(r, direction_cosine=direction_cosine, maximum=maximum)
    nodes = path_grid(geometry, g=g, path_nodes=path_nodes)
    start = np.array([0.0, r])
    direction = np.array([np.sin(geometry.theta), -direction_cosine])
    angle = np.linspace(0.0, 2 * np.pi, 200)
    ax.plot(np.cos(angle), np.sin(angle), color="C0", label="glass")
    ax.plot(*np.transpose([start, start + maximum * direction]), color="0.6", label="pencil")
    points = start + nodes[:, None] * direction
    ax.plot(points[:, 0], points[:, 1], ".", color="C1", label="path nodes")
    tangent = start + geometry.tangent * direction
    ax.plot(*tangent, "o", markerfacecolor="none", color="C2", label="tangent point")
    if geometry.hits:
        ax.plot(*(start + geometry.entry * direction), "x", color="C3", label="entry")
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x/R$")
    ax.set_ylabel(r"$z/R$")
    ax.set_title(rf"Pencil at $r = {r:g}R$, $\cos\theta = {direction_cosine:g}$")
    ax.legend(loc="upper right")
    return figure


def entry_profiles(profiles: "list[FirstEntryProfile]", labels: list[str], *,
                   ax: "Axes | None" = None) -> "Figure":
    r"""First entry steps 3-4: :math:`F_1(S)` of a few pencils against the path :math:`S`.

    Parameters
    ----------
    profiles : list of lighthit.receiver_first.FirstEntryProfile
        Profiles of :func:`lighthit.receiver_first.first_entry_profile`.
    labels : list of str
        One legend entry per profile.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.0, direction_cosine=-0.5,
    ...                               g=0.9, max_path_m=10.0, path_nodes=32)
    >>> len(entry_profiles([profile], ["cos = -0.5"]).axes)
    1
    """
    figure, ax = new_axes(ax)
    for profile, label in zip(profiles, labels, strict=True):
        ax.plot(profile.path_m, profile.cumulative_m_inv[:, 0], label=label)
    ax.set_xscale("log")
    ax.set_xlabel(r"path $S$ from the scattering point to the entry, m")
    ax.set_ylabel(r"$F_1(S)$, 1/m")
    ax.set_title("First entry profiles")
    ax.legend()
    return figure


def profile_over_directions(profiles: "list[FirstEntryProfile]", direction_cosines: np.ndarray, *,
                            ax: "Axes | None" = None) -> "Figure":
    r"""First entry step 4 over the sphere: the moments :math:`F_{ij}(S_{max})` against :math:`\cos\theta`.

    Parameters
    ----------
    profiles : list of lighthit.receiver_first.FirstEntryProfile
        Profiles of one distance, one per direction.
    direction_cosines : (P,) array
        :math:`\cos\theta` of the profiles.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> cosines = np.array([-0.9, 0.0, 0.9])
    >>> profiles = [first_entry_profile(SphereSurface(0.2), distance_m=1.0, direction_cosine=c,
    ...                                 g=0.9, max_path_m=10.0, path_nodes=32) for c in cosines]
    >>> len(profile_over_directions(profiles, cosines).axes)
    1
    """
    figure, ax = new_axes(ax)
    totals = np.array([profile.cumulative_m_inv[-1] for profile in profiles])
    for n, (i, j) in enumerate(MOMENT_POWERS):
        ax.plot(direction_cosines, totals[:, n], linestyle="-" if i % 2 == 0 else "--",
                label=moment_name(i, j))
    ax.set_yscale("symlog", linthresh=1e-4 * np.max(np.abs(totals)))
    ax.set_xlabel(r"$\cos\theta$ of the pencil")
    ax.set_ylabel(r"$F_{ij}(S_{max})$, 1/m")
    ax.set_title(f"Profile moments at r = {profiles[0].distance_m:g} m")
    ax.legend(ncols=2, fontsize="small")
    return figure


def path_density(profile: "FirstEntryProfile", *, extinction_per_m: float, quadrature_order: int = 8,
                 ax: "Axes | None" = None) -> "Figure":
    r"""Fold step 1: the density :math:`dF_1/dS` and the attenuated :math:`e^{-\mu_t S}dF_1/dS`.

    Parameters
    ----------
    profile : lighthit.receiver_first.FirstEntryProfile
        One profile.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    quadrature_order : int
        Gauss nodes per path interval, the default of
        :func:`lighthit.receiver_first_fold.fold_first_entry`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.0, direction_cosine=-0.5,
    ...                               g=0.9, max_path_m=10.0, path_nodes=32)
    >>> len(path_density(profile, extinction_per_m=0.1).axes)
    1
    """
    figure, ax = new_axes(ax)
    density = density_of_profile(profile, quadrature_order=quadrature_order)
    nodes = density.nodes_m.ravel()
    values = density.density[:, :, 0].ravel()
    ax.plot(nodes, values, label=r"$dF_1/dS$")
    ax.plot(nodes, np.exp(-extinction_per_m * nodes) * values,
            label=rf"$e^{{-\mu_t S}}dF_1/dS$, $\mu_t = {extinction_per_m:g}$/m")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"path $S$, m")
    ax.set_ylabel(r"density, 1/m$^2$")
    ax.set_title("Path density at the Gauss nodes")
    ax.legend()
    return figure


def fold_in_time(folded: "FoldedFirstEntry", weights: dict[str, np.ndarray], *,
                 ax: "Axes | None" = None) -> "Figure":
    r"""Fold steps 3-4: the cumulative light :math:`C(t)/Q` of a few acceptance responses.

    Parameters
    ----------
    folded : lighthit.receiver_first_fold.FoldedFirstEntry
        Fold of one profile, the field ``s0`` drawn.
    weights : dict of str to (10,) array
        Acceptance weights of :func:`lighthit.receiver_first_fold.acceptance_moment_weights`
        by name.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> from lighthit.receiver_first_fold import fold_first_entry
    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.0, direction_cosine=-0.5,
    ...                               g=0.9, max_path_m=10.0, path_nodes=32)
    >>> folded = fold_first_entry(profile, extinction_per_m=[0.1], scattering_per_m=[0.05],
    ...                           speed_m_per_ns=[0.22], spectral_weights=[[1.0, 0.0]],
    ...                           time_edges_ns=np.geomspace(1.0, 100.0, 20))
    >>> len(fold_in_time(folded, {"flat": np.eye(10)[0]}).axes)
    1
    """
    figure, ax = new_axes(ax)
    for name, weight in weights.items():
        charge = folded.charge[0] @ weight
        ax.plot(folded.time_edges_ns, folded.cumulative[:, 0] @ weight / charge, label=name)
    ax.set_xscale("log")
    ax.set_xlabel(r"time after the emission $t$, ns")
    ax.set_ylabel(r"$C(t)/Q$")
    ax.set_title("Folded first entry in time")
    ax.legend()
    return figure


def exterior_orders(solution: "ExteriorSolution", *, ax: "Axes | None" = None) -> "Figure":
    r"""Adjoint steps 4-6: :math:`|h_{00}|` of each order of the exterior importance against :math:`r`.

    A dip marks a change of sign: next to the glass the truncated Legendre
    expansion of the boundary jump makes :math:`h_{00}` of orders 1 and
    :math:`\ge 2` negative over a strip that narrows with the angular pairs
    (``notebooks/glass_entry.ipynb`` prints it).

    Parameters
    ----------
    solution : lighthit.receiver_adjoint.ExteriorSolution
        Solution of :func:`lighthit.receiver_adjoint.solve_exterior`; the first
        mode is drawn.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> from lighthit.receiver_adjoint import solve_exterior
    >>> solution = solve_exterior(synthetic_medium(), 0.2, 0, angular_pairs=8, radial_nodes=40,
    ...                           farthest_m=10.0, omega_per_ns=0.0, exterior_relative_bound=1e-8)
    >>> len(exterior_orders(solution).axes)
    1
    """
    figure, ax = new_axes(ax)
    for order, name in enumerate(ORDER_NAMES):
        ax.plot(solution.radii_m, np.abs(solution.components[:, 0, order]), label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"distance from the centre $r$, m")
    ax.set_ylabel(r"$|h_{00}|$, 1/m$^2$")
    ax.set_title("Exterior importance of the glass")
    ax.legend()
    return figure
