r"""Figures of the muon preview, the OM selection and the point operator of order :math:`\ge 2`.

One function per step with an intermediate result, with the step numbers of
the module docstrings of :mod:`lighthit.muon.positive_fluence` (PF),
:mod:`lighthit.muon.preview` (P) and :mod:`lighthit.muon.adaptive_screen`
(S):

=======================================================================  ========================================================================
step                                                                     figure
=======================================================================  ========================================================================
PF 1                                                                     :func:`photon_paths`: scatterings of the order :math:`\ge 2` paths
                                                                         against the proposal :math:`P(n)`, and the distances of the endpoints
PF 2                                                                     :func:`weight_means`: running mean of the weights against the exact
                                                                         :math:`\int\Phi\,dV`
PF 3                                                                     :func:`fluence_map`: :math:`\Phi_1` or :math:`\Phi_{\geq2}` of one beta
                                                                         node in (:math:`z`, :math:`\rho`), and the relative spread
                                                                         :math:`\sigma/\Phi`
PF 5                                                                     :func:`atlas_lookup`: point lookups across :math:`\rho` against the
                                                                         cell values
AP 1                                                                     :func:`arrival_moments`: mean arrival direction
                                                                         :math:`M_{10}/M_{00}`, :math:`M_{01}/M_{00}` along a ring
AP 2                                                                     :func:`acceptance_curve`: the Legendre series of the acceptance and
                                                                         its power form
AP 3-4 :func:`orientation_response`: :math:`\langle A\rangle/M_{00}` of
                                                                         cells against the tilt of the OM, on the axis averaged over the
                                                                         meridian
P 1                                                                      :func:`source_groups`: the elements and their groups, sized by
                                                                         :math:`C_0`
P 3                                                                      :func:`preview_against_full`: preview scattered charge against the
                                                                         full solve of every OM, with the threshold and the margin; selected,
                                                                         forced and missed OMs marked
P 5                                                                      :func:`angular_against_scalar`: preview with the real acceptance
                                                                         against the preview at the largest acceptance
S 1                                                                      :func:`preview_scores`: :math:`Q^{(0)}_j` against :math:`P_j` with
                                                                         the line :math:`Q^{(0)} + m P = T`
S 2                                                                      :func:`string_sentinels`: the brightest OM of every string against
                                                                         the sentinel level
S 3                                                                      :func:`selected_oms`: the OMs seen from above, selected, forced,
                                                                         sentinels and active in the full solve
S 3                                                                      :func:`margin_rounds`: OMs solved and the margin in every round
B 5                                                                      :func:`point_operator_radial`: the order :math:`\ge 2` operator of
                                                                         an isotropic point against the attenuated inverse square
=======================================================================  ========================================================================

AP is :mod:`lighthit.muon.angular_preview`, B
:mod:`lighthit.muon.point_ge2_blas`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..muon.positive_fluence import PositiveFluenceAtlas
    from ..muon.preview import Groups, Preview

#: Area, points\ :sup:`2`, of the marker of the group with the most light in
#: :func:`source_groups`; the others scale with their light.
MARKER_AREA = 80.0
#: Decades of the colour scale of :func:`fluence_map` below its largest value.
DECADES = 8
#: Largest :math:`\sigma/\Phi` of the colour scale of the spread panel of
#: :func:`fluence_map`; cells with a larger spread are drawn as this value.
SPREAD_SATURATION = 1.0
#: Tolerance, m, of the position in x and y by which :func:`selected_oms`
#: assigns OMs to a string when no string numbers are given: the OMs of one
#: string stand at one (x, y) of the detector model, to far better than this.
STRING_TOLERANCE_M = 0.1
#: Names of the two orders of the atlas, in the order of its second axis
#: (index 0: order 1, index 1: order :math:`\ge 2`).
ORDER_NAMES = ("order 1", r"order $\geq 2$")
#: The same as symbols of the fluence.
ORDER_SYMBOLS = (r"\Phi_1", r"\Phi_{\geq 2}")


def _two_panels(ax: Axes | None, *, size: tuple[float, float] = (11.0, 4.0)):
    """The figure, the main axes and the second axes; the second is ``None`` when ``ax`` is given."""
    if ax is not None:
        return ax.figure, ax, None
    from matplotlib.figure import Figure as NewFigure

    figure = NewFigure(figsize=size, layout="constrained")
    main, second = figure.subplots(1, 2)
    return figure, main, second


def photon_paths(scatterings: np.ndarray, endpoints_mfp: np.ndarray, *, proposal_p: float,
                 ax: Axes | None = None) -> Figure:
    r"""PF step 1: the scatterings :math:`n` of the order :math:`\ge 2` paths against :math:`P(n) = q^{n-2}(1 - q)`, and the endpoint distances.

    Parameters
    ----------
    scatterings : (N,) int array
        :math:`n` of :func:`lighthit.muon.positive_fluence.photon_endpoints`, order :math:`\ge 2`.
    endpoints_mfp : (N, 3) array
        Endpoints, in units of the mean free path :math:`1/\mu_t`.
    proposal_p : float
        :math:`q`, the ratio of the proposal :math:`P(n)` (``proposal_p`` of
        :mod:`lighthit.muon.positive_fluence`); the code plots
        ``proposal_p ** (n - 2) * (1 - proposal_p)``.
    ax : matplotlib axes, optional
        Axes of the scatterings; the distances go into a second panel only on new axes.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.positive_fluence import photon_endpoints
    >>> endpoints, scatterings, _ = photon_endpoints(count=1000, order=2, seed=3, g=0.9)
    >>> len(photon_paths(scatterings, endpoints, proposal_p=0.5).axes)
    2
    """
    figure, ax, distance_ax = _two_panels(ax)
    largest = int(scatterings.max())
    counts = np.bincount(scatterings, minlength=largest + 1)[2:] / len(scatterings)
    n = np.arange(2, largest + 1)
    ax.bar(n, counts, color="C0", label="paths")
    q = proposal_p
    ax.plot(n, q ** (n - 2) * (1 - q), "o", color="C3", label=r"$q^{n-2}(1-q)$")
    ax.set_yscale("log")
    ax.set_xlabel("scatterings $n$")
    ax.set_ylabel("fraction of paths")
    ax.set_title("Scatterings of order $\\geq 2$")
    ax.legend()
    if distance_ax is not None:
        distance_ax.hist(np.linalg.norm(endpoints_mfp, axis=1), bins=60, color="C1")
        distance_ax.set_yscale("log")
        distance_ax.set_xlabel("endpoint distance from the source, mean free paths")
        distance_ax.set_ylabel("paths")
        distance_ax.set_title("Endpoints")
    return figure


def weight_means(weights: np.ndarray, *, expected_m: float, ax: Axes | None = None) -> Figure:
    r"""PF step 2: the running mean of the weights :math:`w` against its exact value :math:`\int\Phi\,dV`.

    The exact value is :math:`p/\mu_t` for order 1 and :math:`p^2/\mu_a` for
    order :math:`\ge 2`, with :math:`p = \mu_s/\mu_t` the single-scattering
    albedo (notation of :mod:`lighthit.muon.positive_fluence`). The curve is
    the running mean divided by it and tends to 1.

    Parameters
    ----------
    weights : (N,) array
        :math:`w` of :func:`lighthit.muon.positive_fluence.path_weights`, m.
    expected_m : float
        :math:`\int\Phi\,dV`, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(weight_means(np.ones(10), expected_m=1.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    count = np.arange(1, len(weights) + 1)
    ax.plot(count, np.cumsum(weights) / count / expected_m, color="C0", label="running mean / exact")
    ax.axhline(1.0, color="C3", ls="--", label="exact")
    ax.set_xscale("log")
    ax.set_xlabel("photons $N$")
    ax.set_ylabel(r"mean of $w$ over $\int\Phi\,dV$")
    ax.set_title("Mean weight")
    ax.legend()
    return figure


def fluence_map(atlas: PositiveFluenceAtlas, *, beta_index: int, order: int,
                ax: Axes | None = None) -> Figure:
    r"""PF step 3: :math:`\log_{10}\Phi` of one beta node and order in (:math:`z`, :math:`\rho`), and :math:`\sigma/\Phi`.

    Parameters
    ----------
    atlas : lighthit.muon.positive_fluence.PositiveFluenceAtlas
    beta_index : int
        Index of the beta node of the atlas.
    order : int
        Index of the order on the second axis of the atlas, not the order of
        scattering: 0 for order 1, 1 for order :math:`\geq 2`.
    ax : matplotlib axes, optional
        Axes of the fluence; the spread goes into a second panel only on new
        axes.

    Notes
    -----
    The fluence panel shows :data:`DECADES` decades below its largest value;
    cells without fluence are blank. The spread panel saturates at
    :math:`\sigma/\Phi` = :data:`SPREAD_SATURATION`: a cell with a larger
    spread looks like one at 100 %.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    >>> density = np.ones((2, 2, 2, 3))
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-1.0, 0.0, 1.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=density, sigma=0.1 * density, metadata={})
    >>> len(fluence_map(atlas, beta_index=1, order=1).axes)
    4
    """
    figure, ax, spread_ax = _two_panels(ax)
    density = atlas.density[beta_index, order]
    sigma = atlas.sigma[beta_index, order]
    largest = float(density.max(initial=0.0)) or 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        logarithm = np.log10(np.where(density > 0, density, np.nan))
        relative = np.where(density > 0, sigma / density, np.nan)
    name = ORDER_SYMBOLS[order]
    image = ax.pcolormesh(atlas.z_edges_m, atlas.rho_edges_m, logarithm, shading="flat",
                          vmin=np.log10(largest) - DECADES, vmax=np.log10(largest), cmap="viridis")
    figure.colorbar(image, ax=ax, label=rf"$\log_{{10}} {name}$, m$^{{-2}}$ per $C_0$")
    ax.set_xlabel(r"$z$ along the source axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title(rf"Fluence ${name}$ at $\beta$ = {atlas.beta_nodes[beta_index]:g}")
    if spread_ax is not None:
        image = spread_ax.pcolormesh(atlas.z_edges_m, atlas.rho_edges_m, relative, shading="flat",
                                     vmin=0.0, vmax=SPREAD_SATURATION, cmap="magma")
        figure.colorbar(image, ax=spread_ax, label=rf"$\sigma/{name}$")
        spread_ax.set_xlabel(r"$z$ along the source axis, m")
        spread_ax.set_ylabel(r"$\rho$ from the axis, m")
        spread_ax.set_title("Relative sampling spread")
    return figure


def _beta_node_index(atlas: PositiveFluenceAtlas, beta: float) -> int | None:
    """Index of the beta node equal to ``beta``; ``None`` when ``beta`` is between nodes."""
    upper = min(int(np.searchsorted(atlas.beta_nodes, beta)), len(atlas.beta_nodes) - 1)
    return upper if atlas.beta_nodes[upper] == beta else None


def _z_cell(atlas: PositiveFluenceAtlas, z_m: float) -> int:
    """Index of the z cell of the atlas that contains ``z_m``; the last cell includes its upper edge."""
    cell = int(np.searchsorted(atlas.z_edges_m, z_m, side="right")) - 1
    return min(cell, len(atlas.z_edges_m) - 2)


def atlas_lookup(atlas: PositiveFluenceAtlas, *, z_m: float, beta: float, ax: Axes | None = None) -> Figure:
    r"""PF step 5: point lookups across :math:`\rho` at one :math:`z` and :math:`\beta`, both orders, against the cell values at the nodes.

    Parameters
    ----------
    atlas : lighthit.muon.positive_fluence.PositiveFluenceAtlas
    z_m : float
        :math:`z`, m.
    beta : float
        :math:`\beta`; between beta nodes the lookup is linear.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    The cell values are drawn only when :math:`\beta` is a beta node of the
    atlas; between nodes only the linear lookup is drawn.

    Example
    -------
    >>> from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    >>> density = np.ones((2, 2, 2, 3))
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-1.0, 0.0, 1.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=density, sigma=0.1 * density, metadata={})
    >>> len(atlas_lookup(atlas, z_m=0.5, beta=1.0).axes)
    1
    >>> len(atlas_lookup(atlas, z_m=0.5, beta=1.0).axes[0].lines)
    4
    >>> len(atlas_lookup(atlas, z_m=0.5, beta=0.9).axes[0].lines)
    2
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    rho = np.geomspace(atlas.rho_nodes[0], atlas.rho_nodes[-1], 400)
    lookup = atlas.points(rho, z_m, beta).fluence
    cell = _z_cell(atlas, z_m)
    node = _beta_node_index(atlas, beta)
    for order, name in enumerate(ORDER_NAMES):
        ax.plot(rho, lookup[:, order], color=f"C{order}", label=f"{name}, lookup")
        if node is not None:
            ax.plot(atlas.rho_nodes, atlas.density[node, order, :, cell],
                    "o", ms=3, color=f"C{order}", label=f"{name}, cells")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\rho$, m")
    ax.set_ylabel(r"$\Phi$, m$^{-2}$ per unit $C_0$")
    ax.set_title(rf"Lookup at $z$ = {z_m:g} m, $\beta$ = {beta:g}")
    ax.legend(fontsize="small")
    return figure


def arrival_moments(atlas: PositiveFluenceAtlas, *, beta_index: int, order: int, rho_index: int,
                    ax: Axes | None = None) -> Figure:
    r"""AP step 1: the mean arrival direction :math:`M_{10}/M_{00}` (radial) and :math:`M_{01}/M_{00}` (axial) along one ring of the atlas.

    Parameters
    ----------
    atlas : lighthit.muon.positive_fluence.PositiveFluenceAtlas
        With ``angular_moments``.
    beta_index, order, rho_index : int
        Indices of the beta node, of the order on the second axis of the
        atlas (0: order 1, 1: order :math:`\ge 2`; not the order of
        scattering) and of the ring.

    Notes
    -----
    ``atlas.angular_moments`` has ten columns per cell, the moments
    :math:`M_{ij}` of :mod:`lighthit.muon.angular_preview` in the order
    :math:`M_{00}, M_{10}, M_{01}, M_{20}, M_{11}, M_{02}, M_{30}, M_{21},
    M_{12}, M_{03}`. Columns 0, 1, 2 are drawn: :math:`M_{10}/M_{00}` is
    :math:`\langle d_\rho\rangle`, :math:`M_{01}/M_{00}` is
    :math:`\langle d_z\rangle`. Cells with :math:`M_{00} = 0` are skipped.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    >>> moments = np.ones((2, 2, 2, 3, 10))
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-1.0, 0.0, 1.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=moments[..., 0].copy(), sigma=np.zeros((2, 2, 2, 3)),
    ...     metadata={}, angular_moments=moments)
    >>> len(arrival_moments(atlas, beta_index=1, order=0, rho_index=1).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    row = atlas.angular_moments[beta_index, order, rho_index]
    shown = row[:, 0] > 0
    centres = 0.5 * (atlas.z_edges_m[1:] + atlas.z_edges_m[:-1])
    ax.plot(centres[shown], row[shown, 1] / row[shown, 0], color="C0", label=r"$\langle d_\rho\rangle$")
    ax.plot(centres[shown], row[shown, 2] / row[shown, 0], color="C1", label=r"$\langle d_z\rangle$")
    ax.set_xlabel(r"$z$, m")
    ax.set_ylabel("mean component of the arrival direction")
    ax.set_title(rf"Arrival directions at $\rho$ = {atlas.rho_nodes[rho_index]:.3g} m")
    ax.legend()
    return figure


def acceptance_curve(alpha: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""AP step 2: the acceptance :math:`A(c)` as a Legendre series and in the power form :math:`a_0 + a_1 c + a_2 c^2 + a_3 c^3`.

    .. math::
        A(c) = \sum_\lambda \alpha_\lambda \frac{2\lambda + 1}{4\pi}
        P_\lambda(c)

    The two curves are the same polynomial and must lie on each other. The
    example :math:`\alpha = 4\pi\,(1, 1/6)` gives
    :math:`A(c) = 1 + c/2`: :math:`a_0 = 1`, :math:`a_1 = 0.5`,
    :math:`a_2 = a_3 = 0`.

    Parameters
    ----------
    alpha : (L + 1,) array
        :math:`\alpha_\lambda`, :math:`L \le 3`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(acceptance_curve(4 * np.pi * np.array([1.0, 0.5 / 3])).axes)
    1
    """
    from ..muon.angular_preview import acceptance_legendre, acceptance_polynomial

    figure, ax = new_axes(ax, size=(6.5, 4.0))
    cosine = np.linspace(-1.0, 1.0, 201)
    ax.plot(cosine, acceptance_legendre(alpha)(cosine), color="C0", lw=3, label="Legendre series")
    ax.plot(cosine, np.polynomial.polynomial.polyval(cosine, acceptance_polynomial(alpha)), "--",
            color="C3", label="$a_0 + a_1 c + a_2 c^2 + a_3 c^3$")
    ax.set_xlabel(r"$c = \hat n\cdot\hat d$")
    ax.set_ylabel("$A(c)$")
    ax.set_title("OM acceptance")
    ax.legend()
    return figure


def orientation_response(rows: np.ndarray, labels: list[str], *, polynomial: np.ndarray,
                         ax: Axes | None = None) -> Figure:
    r"""AP steps 3-4: :math:`\langle A\rangle/M_{00}` of cells against the tilt :math:`\psi` of the OM axis from :math:`+z` towards :math:`+\hat\rho`.

    The axis :math:`\hat n = (\sin\psi, 0, \cos\psi)` in the meridian frame.
    A row of a cell on the axis is averaged over the meridian first
    (:func:`lighthit.muon.angular_preview.axial_average`); pass it averaged.

    Parameters
    ----------
    rows : (C, 10) array
        Moments of the cells, in the column order of ``angular_moments``:
        :math:`M_{00}, M_{10}, M_{01}, M_{20}, M_{11}, M_{02}, M_{30},
        M_{21}, M_{12}, M_{03}` (:mod:`lighthit.muon.angular_preview`).
    labels : list of str
        One per row.
    polynomial : (4,) array
        :math:`a_0..a_3`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The ones at columns 0, 2, 5, 9 (:math:`M_{00}, M_{01}, M_{02}, M_{03}`)
    are light arriving along :math:`+z`; the response is
    :math:`a_0 + a_1\cos\psi`.

    >>> row = np.array([[1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]])
    >>> len(orientation_response(row, ["along z"], polynomial=np.array([0.5, 0.5, 0.0, 0.0])).axes)
    1
    """
    from ..muon.angular_preview import cubic_response

    figure, ax = new_axes(ax, size=(6.5, 4.0))
    tilt = np.linspace(0.0, np.pi, 181)
    for row, label in zip(rows, labels):
        response = [cubic_response(row=row, radial=np.sin(angle), axial=np.cos(angle), azimuthal_squared=0.0,
                                   polynomial=polynomial) / row[0] for angle in tilt]
        ax.plot(np.degrees(tilt), response, label=label)
    ax.set_xlabel(r"tilt $\psi$ of the OM axis from $+z$, degrees")
    ax.set_ylabel(r"$\langle A\rangle / M_{00}$")
    ax.set_title("Response to the OM orientation")
    ax.legend(fontsize="small")
    return figure


def source_groups(midpoints_m: np.ndarray, groups: Groups, *, ax: Axes | None = None) -> Figure:
    r"""P step 1: the element midpoints and the groups, sized by :math:`\sum C_0`, in the plane of the two widest coordinates.

    Parameters
    ----------
    midpoints_m : (N, 3) array
        Element midpoints, m.
    groups : lighthit.muon.preview.Groups
        :func:`lighthit.muon.preview.group_elements` of the elements.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from types import SimpleNamespace
    >>> groups = SimpleNamespace(points=np.zeros((1, 3)), coefficient0=np.ones(1), beta=np.ones(1),
    ...                          primary=np.array([True]))
    >>> len(source_groups(np.zeros((2, 3)), groups).axes)
    2
    """
    figure, ax = new_axes(ax, size=(8.0, 4.5))
    spread = np.ptp(np.vstack((midpoints_m, groups.points)), axis=0)
    first, second = np.sort(np.argsort(spread)[-2:])
    ax.scatter(midpoints_m[:, first], midpoints_m[:, second], s=1, color="0.75",
               label=f"{len(midpoints_m)} elements")
    largest = float(np.max(groups.coefficient0, initial=0.0)) or 1.0
    marks = ax.scatter(groups.points[:, first], groups.points[:, second],
                       s=MARKER_AREA * groups.coefficient0 / largest, c=groups.beta, cmap="plasma",
                       edgecolors=np.where(groups.primary, "k", "none"),
                       label=f"{len(groups.points)} groups (primary outlined)")
    figure.colorbar(marks, ax=ax, label=r"$\beta_g$")
    axis = "xyz"
    ax.set_xlabel(f"{axis[first]}, m")
    ax.set_ylabel(f"{axis[second]}, m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title("Source groups")
    ax.legend(loc="best")
    return figure


def preview_against_full(preview: Preview, full_pe: np.ndarray, *, selected: np.ndarray,
                         threshold_pe: float, margin: float, ax: Axes | None = None) -> Figure:
    r"""P step 3: preview scattered charge against the full scattered charge of every OM.

    Each OM is a point (preview :math:`\sum_o Q_{j,o}`, full
    :math:`F^s_j`); selected OMs filled, forced ones ringed, OMs active in
    the full solve but not selected (missed) as red crosses. The vertical
    line is :math:`T/m`, where the score :math:`m P_j` alone reaches the
    threshold; the horizontal line is :math:`T`; the diagonal is equality.

    Parameters
    ----------
    preview : lighthit.muon.preview.Preview
    full_pe : (R, 3) array
        Full charge of orders 0, 1, :math:`\geq 2`, pe.
    selected : (R,) bool array
        OMs solved by the selection.
    threshold_pe : float
        :math:`T`, pe.
    margin : float
        :math:`m` of the selection.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from types import SimpleNamespace
    >>> preview = SimpleNamespace(charge_components_pe=np.array([[0.0, 0.1, 0.1], [0.0, 1e-4, 0.0]]),
    ...                           forced=np.array([False, True]))
    >>> full = np.array([[0.0, 0.2, 0.1], [0.0, 1e-4, 1e-5]])
    >>> len(preview_against_full(preview, full, selected=np.array([True, True]), threshold_pe=0.01,
    ...                          margin=2.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.5, 5.0))
    estimate = np.asarray(preview.charge_components_pe)[:, 1:].sum(1)
    full_scattered = np.asarray(full_pe)[:, 1:].sum(1)
    active = np.asarray(full_pe).sum(1) >= threshold_pe
    forced = np.asarray(preview.forced, bool)
    shown = (estimate > 0) & (full_scattered > 0)
    # OMs with a zero on either axis are drawn at the smallest value shown
    positive = np.r_[estimate[shown], full_scattered[shown]]
    floor = float(positive.min()) if len(positive) else threshold_pe
    x = np.maximum(estimate, floor)
    y = np.maximum(full_scattered, floor)
    left = shown & ~selected
    ax.scatter(x[left], y[left], s=8, facecolors="none", edgecolors="0.5", label="left out")
    chosen = shown & selected
    ax.scatter(x[chosen], y[chosen], s=10, color="C0", label="selected")
    ringed = shown & forced
    ax.scatter(x[ringed], y[ringed], s=40, facecolors="none", edgecolors="C2",
               label="forced by the preview")
    missed = active & ~selected
    ax.scatter(x[missed], y[missed], s=60, marker="x", color="C3",
               label=f"active, not selected: {int(missed.sum())}")
    ax.axvline(threshold_pe / margin, color="C1", ls="--", label=rf"$T/m$, $m$ = {margin:g}")
    ax.axhline(threshold_pe, color="C3", ls=":", label=rf"$T$ = {threshold_pe:g} pe")
    low = floor
    high = max(float(x.max(initial=floor)), float(y.max(initial=floor)))
    ax.plot([low, high], [low, high], color="0.3", lw=0.8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("preview scattered charge (largest acceptance), pe")
    ax.set_ylabel("full scattered charge, pe")
    ax.set_title("Preview against the full solve")
    ax.legend(fontsize="small")
    return figure


def angular_against_scalar(preview: Preview, *, ax: Axes | None = None) -> Figure:
    r"""P step 5: the preview with the real acceptance and orientation over the preview at the largest acceptance, per OM.

    Parameters
    ----------
    preview : lighthit.muon.preview.Preview
        With ``angular_scattered_pe``.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from types import SimpleNamespace
    >>> preview = SimpleNamespace(charge_components_pe=np.array([[0.0, 1.0, 1.0]]),
    ...                           angular_scattered_pe=np.array([[0.5, 0.25]]))
    >>> len(angular_against_scalar(preview).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    scalar = np.asarray(preview.charge_components_pe)[:, 1:]
    angular = np.asarray(preview.angular_scattered_pe)
    for order, name in enumerate(ORDER_NAMES):
        shown = scalar[:, order] > 0
        ax.plot(scalar[shown, order], angular[shown, order] / scalar[shown, order], ".",
                ms=3, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("preview at the largest acceptance, pe")
    ax.set_ylabel("real acceptance / largest")
    ax.set_title("Preview with the OM orientation")
    ax.legend()
    return figure


def preview_scores(order0_pe: np.ndarray, scattered_pe: np.ndarray, *, margin: float, threshold_pe: float,
                   ax: Axes | None = None) -> Figure:
    r"""S step 1: :math:`Q^{(0)}_j` against :math:`P_j` of every OM, with the line :math:`Q^{(0)} + m P = T`.

    Values below :data:`lighthit.muon.adaptive_screen.BLIND_FRACTION`
    :math:`T`, which the screen counts as no light, are drawn at that level.

    Parameters
    ----------
    order0_pe, scattered_pe : (R,) arrays
        :math:`Q^{(0)}_j`, :math:`P_j`, pe.
    margin : float
        :math:`m`.
    threshold_pe : float
        :math:`T`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(preview_scores(np.array([0.1, 0.0]), np.array([0.01, 0.001]), margin=2.0, threshold_pe=0.01).axes)
    1
    """
    from ..muon.adaptive_screen import BLIND_FRACTION

    figure, ax = new_axes(ax, size=(6.5, 5.0))
    shown = (order0_pe > 0) | (scattered_pe > 0)
    floor = BLIND_FRACTION * threshold_pe
    wanted = order0_pe + margin * scattered_pe >= threshold_pe
    x = np.maximum(scattered_pe, floor)
    y = np.maximum(order0_pe, floor)
    ax.scatter(x[shown & ~wanted], y[shown & ~wanted], s=8, facecolors="none", edgecolors="0.5",
               label="score below $T$")
    ax.scatter(x[shown & wanted], y[shown & wanted], s=10, color="C0", label="score at or above $T$")
    line = np.geomspace(floor, threshold_pe / margin, 200)
    ax.plot(line, np.maximum(threshold_pe - margin * line, floor), color="C3",
            label=rf"$Q^{{(0)}} + m P = T$, $m$ = {margin:g}")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("preview scattered charge $P_j$, pe")
    ax.set_ylabel("direct charge $Q^{(0)}_j$, pe")
    ax.set_title("Scores")
    ax.legend(fontsize="small")
    return figure


def string_sentinels(order0_pe: np.ndarray, scattered_pe: np.ndarray, *, strings: np.ndarray,
                     threshold_pe: float, sentinel_fraction: float, ax: Axes | None = None) -> Figure:
    r"""S step 2: :math:`Q^{(0)} + P` of the brightest OM of every string against the sentinel level ``sentinel_fraction`` :math:`T`.

    Parameters
    ----------
    order0_pe, scattered_pe : (R,) arrays
        :math:`Q^{(0)}_j`, :math:`P_j`, pe.
    strings : (R,) int array
        String of every OM (unique over the detector).
    threshold_pe : float
        :math:`T`, pe.
    sentinel_fraction : float
        Fraction of :math:`T` at or above which the brightest OM of a string
        makes the string a sentinel; the screen takes it from
        ``AdaptiveScreenConfig.sentinel_fraction`` of
        :mod:`lighthit.muon.adaptive_screen`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(string_sentinels(np.array([0.1, 0.0, 0.0]), np.zeros(3), strings=np.array([0, 0, 1]),
    ...                      threshold_pe=0.01, sentinel_fraction=1 / 64).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    labels, string_of = np.unique(strings, return_inverse=True)
    brightest = np.zeros(len(labels))
    np.maximum.at(brightest, string_of.ravel(), order0_pe + scattered_pe)
    level = sentinel_fraction * threshold_pe
    floor = float(brightest[brightest > 0].min()) if np.any(brightest > 0) else level
    ax.bar(np.arange(len(labels)), np.maximum(brightest, floor), color=np.where(brightest >= level, "C0", "0.7"))
    ax.axhline(level, color="C1", ls="--", label=f"sentinel level {sentinel_fraction:g} $T$")
    ax.axhline(threshold_pe, color="C3", ls=":", label="$T$")
    ax.set_yscale("log")
    ax.set_xlabel("string")
    ax.set_ylabel(r"largest $Q^{(0)} + P$ on the string, pe")
    ax.set_title("Sentinels")
    ax.legend(fontsize="small")
    return figure


def _strings_in_plane(positions_m: np.ndarray, strings: np.ndarray | None):
    """(x, y) of every string, and the string index of every OM.

    From ``strings`` when given (the xy of the first OM of each string);
    otherwise from (x, y) rounded to :data:`STRING_TOLERANCE_M`.
    """
    if strings is not None:
        _, first, string_of = np.unique(strings, return_index=True, return_inverse=True)
        return positions_m[first, :2], string_of.ravel()
    decimals = round(-np.log10(STRING_TOLERANCE_M))
    xy, string_of = np.unique(np.round(positions_m[:, :2], decimals), axis=0, return_inverse=True)
    return xy, string_of.ravel()


def selected_oms(positions_m: np.ndarray, *, selected: np.ndarray, forced: np.ndarray,
                 sentinel: np.ndarray, active: np.ndarray, strings: np.ndarray | None = None,
                 ax: Axes | None = None) -> Figure:
    r"""S step 3: the OMs seen from above (x, y), with the selected, forced, sentinel and active ones.

    The OMs of one string lie on one point of the plane; a string is drawn
    with the strongest mark among its OMs and the number of its selected OMs.
    Without ``strings`` the OMs are assigned to strings by their (x, y)
    rounded to :data:`STRING_TOLERANCE_M`.

    Parameters
    ----------
    positions_m : (R, 3) array
        OM positions, m.
    selected, forced, sentinel, active : (R,) bool arrays
        Selected; forced by the preview; sentinels; at or above the
        threshold in the full solve.
    strings : (R,) int array, optional
        String of every OM, as in :func:`string_sentinels`; the string is
        drawn at the (x, y) of its first OM.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> positions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 15.0], [60.0, 0.0, 0.0]])
    >>> flags = np.array([True, False, False])
    >>> len(selected_oms(positions, selected=flags, forced=flags, sentinel=flags, active=flags).axes)
    1
    >>> _strings_in_plane(positions, None)[0].tolist()
    [[0.0, 0.0], [60.0, 0.0]]
    >>> _strings_in_plane(positions, np.array([5, 5, 7]))[1].tolist()
    [0, 0, 1]
    """
    figure, ax = new_axes(ax, size=(7.0, 6.0))
    string_xy, string_of = _strings_in_plane(positions_m, strings)
    x, y = string_xy[:, 0], string_xy[:, 1]

    def per_string(flags):
        """Number of OMs of every string with the flag."""
        return np.bincount(string_of, weights=np.asarray(flags, float), minlength=len(string_xy))

    chosen = per_string(selected)
    any_forced = per_string(forced) > 0
    any_sentinel = per_string(sentinel) > 0
    any_active = per_string(active) > 0
    missed = per_string(np.asarray(active) & ~np.asarray(selected)) > 0
    ax.scatter(x, y, s=20, facecolors="none", edgecolors="0.6", label="string")
    shown = chosen > 0
    ax.scatter(x[shown], y[shown], s=20 + 4 * chosen[shown], color="C0",
               label="selected OMs (area: count)")
    ax.scatter(x[any_forced], y[any_forced], s=120, facecolors="none",
               edgecolors="C2", label="forced by the preview")
    ax.scatter(x[any_sentinel], y[any_sentinel], s=30, marker="^",
               color="C1", label="sentinel")
    ax.scatter(x[any_active], y[any_active], s=8, color="k",
               label="active in the full solve")
    ax.scatter(x[missed], y[missed], s=150, marker="x", color="C3",
               label="active, not selected")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x, m")
    ax.set_ylabel("y, m")
    ax.set_title("Selected OMs")
    ax.legend(fontsize="small", loc="best")
    return figure


def margin_rounds(audit: dict, *, ax: Axes | None = None) -> Figure:
    r"""S step 3: OMs solved in every round and the margin :math:`m` before and after it.

    Parameters
    ----------
    audit : dict
        ``ScreenResult.audit`` (:meth:`lighthit.muon.adaptive_screen.ScreenAudit.as_dict`):
        ``rounds`` is the list of :class:`~lighthit.muon.adaptive_screen.SolvedRound`
        (``round``, ``receivers``, ``margin_before``, ``margin_after``) as
        dicts, followed by the :class:`~lighthit.muon.adaptive_screen.RejectedAudit`
        of step 4 if it ran. The audit has no margin: it is drawn as its own
        bar, labelled ``audit``, without a margin point.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> audit = dict(rounds=[dict(round=0, receivers=5, margin_before=2.0, margin_after=3.0),
    ...                      dict(round=1, receivers=2, margin_before=3.0, margin_after=3.0)])
    >>> len(margin_rounds(audit).axes)
    2

    A round without margins (the audit) in the middle keeps the margins on
    the bars of their own rounds:

    >>> audit["rounds"].insert(1, dict(round="complete rejected audit", receivers=9))
    >>> margins = margin_rounds(audit).axes[1]
    >>> [line.get_xdata().tolist() for line in margins.lines]
    [[0, 2], [0, 2]]
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    from ..muon.adaptive_screen import RejectedAudit

    rounds = audit["rounds"]
    labels = ["audit" if entry["round"] == RejectedAudit.round else str(entry["round"])
              for entry in rounds]
    ax.bar(range(len(rounds)), [entry["receivers"] for entry in rounds], color="C0")
    ax.set_xticks(range(len(rounds)), labels)
    ax.set_xlabel("round")
    ax.set_ylabel("OMs solved")
    margins = ax.twinx()
    bar_of_step = [bar for bar, entry in enumerate(rounds) if "margin_after" in entry]
    steps = [rounds[bar] for bar in bar_of_step]
    margins.plot(bar_of_step, [entry["margin_before"] for entry in steps], "o--", color="C1",
                 label="margin before")
    margins.plot(bar_of_step, [entry["margin_after"] for entry in steps], "s-", color="C3",
                 label="margin after")
    margins.set_ylabel("margin $m$")
    margins.legend(loc="upper right")
    ax.set_title("Selection rounds")
    return figure


def point_operator_radial(radius_m: np.ndarray, operator: np.ndarray, analytic: np.ndarray, *,
                          ax: Axes | None = None) -> Figure:
    r"""B step 5: :math:`|G_j(0)|` of an isotropic point at OMs at the distance :math:`r`, against the attenuated inverse square, and their relative difference.

    Parameters
    ----------
    radius_m : (R,) array
        :math:`r`, m.
    operator : (R,) array
        :math:`G_j(\omega = 0)` of :func:`lighthit.muon.point_ge2_blas.apply_point_spectral_blas`.
    analytic : (R,) array
        :math:`\sqrt{4\pi}\,s\,e^{-\mu_a r}/(4\pi r^2)`, with :math:`s` the
        factor ``out_scale`` of the call (:math:`s = 1` in the example) and
        :math:`\sqrt{4\pi} = \alpha_0 Y_{00} S_{00}` the angular weight of
        an isotropic point (:math:`S_{00} = \sqrt{4\pi}`) seen by an
        isotropic OM (:math:`\alpha_0 = \sqrt{4\pi}`,
        :math:`Y_{00} = 1/\sqrt{4\pi}`); see
        :func:`lighthit.muon.point_ge2_blas.apply_point_spectral_blas`.
    ax : matplotlib axes, optional
        Axes of the operator; the difference goes into a second panel only on new axes.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> radius = np.array([4.0, 40.0])
    >>> value = np.exp(-0.04 * radius) / radius ** 2
    >>> len(point_operator_radial(radius, value, value).axes)
    2
    """
    figure, ax, difference_ax = _two_panels(ax)
    ax.plot(radius_m, np.abs(analytic), color="C3", lw=3, label="attenuated inverse square")
    ax.plot(radius_m, np.abs(operator), "o", ms=3, color="C0", label="matrix-product operator")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$r$, m")
    ax.set_ylabel(r"$|G_j(0)|$")
    ax.set_title("Isotropic point, order $\\geq 2$ operator")
    ax.legend()
    if difference_ax is not None:
        difference_ax.plot(radius_m, np.abs(operator - analytic) / np.abs(analytic), "o", ms=3)
        difference_ax.set_xscale("log")
        difference_ax.set_xlabel("$r$, m")
        difference_ax.set_ylabel("relative difference")
        difference_ax.set_title("Relative difference")
    return figure
