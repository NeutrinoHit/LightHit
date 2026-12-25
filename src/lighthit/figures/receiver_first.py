r"""Figures of the glass receiver: :mod:`lighthit.receiver_first`, :mod:`lighthit.receiver_first_fold`, :mod:`lighthit.receiver_adjoint`.

One function per step that has an intermediate result:

==================================  ==============================================
step                                figure
==================================  ==============================================
first 1. pencil                     :func:`pencil`: the glass, the pencil, the
                                    front, the tangents and the entry
first 2. path grid                  :func:`path_grid_nodes`: the nodes
                                    :math:`S_n`
first 3-4. profile                  :func:`entry_profiles`: :math:`F_1(S)` for a
                                    few directions of the pencil
first 4. over the sphere            :func:`profile_over_directions`: the ten
                                    moments at :math:`S_{max}` against
                                    :math:`\cos\theta`
fold 1. path density                :func:`path_density`: :math:`dF_1/dS` and the
                                    attenuated density
fold 3-4. charge in time            :func:`fold_in_time`: :math:`C(t)/Q` of the
                                    flat and of a directional response
adjoint 3-7. exterior importance    :func:`exterior_orders`: :math:`|h_{00}|` of
                                    the orders against :math:`r`
vertex 2-4. on the glass            :func:`local_vertex`: :math:`|\ell_{j,(00),n}|`
                                    of the three orders against :math:`j`
vertex 5. in the frame of k         :func:`wave_frame_vertex`:
                                    :math:`|V_{j,(00),n}(k)|` against :math:`k`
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
    from ..receiver_vertex import BoundaryVertex

#: Values below this fraction of the largest one are round-off of zeros and
#: are not drawn on the logarithmic axes of the vertex.
ROUND_OFF = 1e-12

#: Names of the orders of scattering, in the order of ``components``.
ORDER_NAMES = ("order 0", "order 1", r"order $\geq 2$")


def moment_name(i: int, j: int) -> str:
    """TeX label of the moment :math:`d_x^i d_z^j`.

    Parameters
    ----------
    i, j : int
        Powers of :math:`d_x` and :math:`d_z`.

    Returns
    -------
    str

    Example
    -------
    >>> moment_name(0, 0), moment_name(1, 2)
    ('$1$', '$d_xd_z^2$')
    """
    x = "" if i == 0 else ("d_x" if i == 1 else f"d_x^{i}")
    z = "" if j == 0 else ("d_z" if j == 1 else f"d_z^{j}")
    return f"${x}{z}$" if x or z else "$1$"


def pencil(r: float, *, direction_cosine: float, ax: "Axes | None" = None) -> "Figure":
    r"""First entry step 1: the unit glass, the pencil and the lengths that split its path grid.

    The pencil starts at :math:`(0, r)` in glass radii at the angle
    :math:`\theta` to the direction of the centre. The dotted line is the
    front :math:`s_f = r - 1`, the shortest path from the start to the glass;
    the dashed lines are the two tangents of length :math:`s_t = \sqrt{r^2-1}`;
    the cross is the entry :math:`s_e` of a pencil that hits.

    Parameters
    ----------
    r : float
        Distance of the pencil start from the centre, glass radii.
    direction_cosine : float
        :math:`\cos\theta` between the pencil and the direction to the centre.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(pencil(3.0, direction_cosine=0.95).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.0, 6.0))
    geometry = pencil_geometry(r, direction_cosine=direction_cosine, maximum=2 * r)
    start = np.array([0.0, r])
    direction = np.array([np.sin(geometry.theta), -direction_cosine])
    angle = np.linspace(0.0, 2 * np.pi, 200)
    ax.plot(np.cos(angle), np.sin(angle), color="C0", label="glass")
    ax.plot(*np.transpose([start, start + 2 * r * direction]), color="0.4", label="pencil")
    ax.plot([0.0, 0.0], [r, 1.0], ":", color="C1", label=rf"front $s_f = {geometry.front:.2f}$")
    touch = np.arcsin(1 / r)
    for sign in (-1, 1):
        point = np.array([sign * np.cos(touch), np.sin(touch)])
        ax.plot(*np.transpose([start, point]), "--", color="C2",
                label=rf"tangents $s_t = {geometry.tangent:.2f}$" if sign < 0 else None)
    if geometry.hits:
        ax.plot(*(start + geometry.entry * direction), "x", color="C3", markersize=10,
                label=rf"entry $s_e = {geometry.entry:.2f}$")
    ax.set_aspect("equal")
    ax.set_xlim(-1.5, max(1.5, 1.2 * r))
    ax.set_ylim(-1.5, 1.2 * r)
    ax.set_xlabel(r"$x/R$")
    ax.set_ylabel(r"$z/R$")
    ax.set_title(rf"Pencil at $r = {r:g}R$, $\cos\theta = {direction_cosine:g}$")
    ax.legend(loc="lower right")
    return figure


def path_grid_nodes(r: float, *, direction_cosine: float, g: float, maximum: float,
                    path_nodes: int = 32, ax: "Axes | None" = None) -> "Figure":
    r"""First entry step 2: the nodes :math:`S_n` of the path grid and the lengths that split it.

    Parameters
    ----------
    r : float
        Distance of the pencil start from the centre, glass radii.
    direction_cosine : float
        :math:`\cos\theta`.
    g : float
        Mean cosine of the scattering.
    maximum : float
        Table extent :math:`s_{max}`, glass radii.
    path_nodes : int
        Intervals per piece of the grid; the default 32 keeps the dots apart
        (the profiles use 256).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(path_grid_nodes(3.0, direction_cosine=0.95, g=0.9, maximum=30.0).axes)
    1
    """
    figure, ax = new_axes(ax)
    geometry = pencil_geometry(r, direction_cosine=direction_cosine, maximum=maximum)
    nodes = path_grid(geometry, g=g, path_nodes=path_nodes)
    ax.plot(np.arange(len(nodes)), nodes - geometry.front, ".", color="C0", label="nodes $S_n$")
    marks = [("tangent $s_t$", geometry.tangent, "--")]
    if geometry.hits:
        marks.append(("entry $s_e$", geometry.entry, ":"))
    for label, length, style in marks:
        ax.axhline(length - geometry.front, linestyle=style, color="0.4", label=label)
    ax.set_yscale("log")
    ax.set_xlabel("node $n$")
    ax.set_ylabel(r"$S_n - s_f$, glass radii")
    ax.set_title("Path grid of the total path")
    ax.legend()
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
    ax.set_xlabel(r"total path $S$ from the pencil start to the entry, m")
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
    r"""Adjoint steps 3-7: :math:`|h_{00}|` of each order of the exterior importance against :math:`r`.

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


def local_vertex(local: np.ndarray, *, ax: "Axes | None" = None) -> "Figure":
    r"""Vertex steps 2-4: :math:`|\ell_{j,(00),n}|` on the glass against the velocity degree :math:`j`.

    Order 0 is the inward vertex :math:`D`, order 1 the geometric first return
    :math:`B_1`, order :math:`\ge 2` the outward flux of the exterior solve
    :math:`B_{\ge2}` (:mod:`lighthit.receiver_vertex`), which the tables leave
    out by default.

    Parameters
    ----------
    local : (j_max + 1, pairs, 3) complex array
        Vertex in the frame of the glass normal; the first pair
        :math:`(\lambda, m) = (0, 0)` is drawn.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> local = np.zeros((5, 1, 3), complex)
    >>> local[:, 0, 0], local[:, 0, 1] = 1.0, 0.1
    >>> len(local_vertex(local).axes)
    1
    """
    figure, ax = new_axes(ax)
    degree = np.arange(local.shape[0])
    for order, (name, marker) in enumerate(zip(ORDER_NAMES, ("o", "s", "^"))):
        values = np.abs(local[:, 0, order])
        # moments that vanish analytically (odd j > 1 of order 0) stay at round-off
        shown = values > ROUND_OFF * values.max()
        ax.plot(degree[shown], values[shown], marker=marker, linestyle="", label=name)
    ax.set_yscale("log")
    ax.set_xlabel(r"velocity degree $j$")
    ax.set_ylabel(r"$|\ell_{j,(00),n}|$, 1/m$^2$")
    ax.set_title("Vertex on the glass")
    ax.legend()
    return figure


def wave_frame_vertex(vertex: "BoundaryVertex", k_per_m: np.ndarray, *, degrees: tuple[int, ...] = (0, 1, 2),
                      ax: "Axes | None" = None) -> "Figure":
    r"""Vertex step 5: :math:`|V_{j,(00),n}(k)|` against :math:`k` for a few degrees :math:`j`.

    One colour per degree, one line style per order (solid 0, dashed 1,
    dotted :math:`\ge 2`).

    Parameters
    ----------
    vertex : lighthit.receiver_vertex.BoundaryVertex
        Vertex of :func:`lighthit.receiver_vertex.first_entry_vertex`.
    k_per_m : (K,) array
        Its wave numbers, 1/m.
    degrees : tuple of int
        Velocity degrees :math:`j` drawn; the default shows the three lowest,
        which carry most of the light.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.receiver_vertex import incoming_vertex
    >>> k = np.linspace(0.0, 10.0, 21)
    >>> len(wave_frame_vertex(incoming_vertex(k, 0.2, 0, spatial_degree=4), k).axes)
    1
    """
    figure, ax = new_axes(ax)
    for colour, j in enumerate(degrees):
        if j >= vertex.vertex.shape[1]:
            continue
        for order, style in enumerate(("-", "--", ":")):
            values = np.abs(vertex.vertex[:, j, 0, order])
            if np.any(values > 0):
                values = np.where(values > ROUND_OFF * values.max(), values, np.nan)
                ax.plot(k_per_m, values, linestyle=style, color=f"C{colour}",
                        label=f"j = {j}, {ORDER_NAMES[order]}")
    ax.set_yscale("log")
    ax.set_xlabel(r"wave number $k$, 1/m")
    ax.set_ylabel(r"$|V_{j,(00),n}(k)|$")
    ax.set_title(r"Vertex in the frame of $\hat k$")
    ax.legend(fontsize="small")
    return figure
