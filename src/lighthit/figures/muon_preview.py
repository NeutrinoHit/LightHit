r"""Figures of the muon preview and the OM selection: atlas, groups, preview against the full solve, selected and forced OMs, margin.

One function per step with an intermediate result, with the step numbers of
the module docstrings of :mod:`lighthit.muon.positive_fluence` (PF),
:mod:`lighthit.muon.preview` (P) and :mod:`lighthit.muon.adaptive_screen`
(S):

=====  ========================================================================
step   figure
=====  ========================================================================
PF 3   :func:`fluence_map`: :math:`\Phi_1` or :math:`\Phi_{\geq2}` of one beta
       node in (:math:`z`, :math:`\rho`), and the relative spread
       :math:`\sigma/\Phi`
P 1    :func:`source_groups`: the elements and their groups, sized by
       :math:`C_0`
P 3    :func:`preview_against_full`: preview scattered charge against the
       full solve of every OM, with the threshold and the margin; selected,
       forced and missed OMs marked
P 5    :func:`angular_against_scalar`: preview with the real acceptance
       against the preview at the largest acceptance
S 3    :func:`selected_oms`: the OMs seen from above, selected, forced,
       sentinels and active in the full solve
S 3    :func:`margin_rounds`: OMs solved and the margin in every round
=====  ========================================================================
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


def fluence_map(atlas: PositiveFluenceAtlas, *, beta_index: int, order: int,
                ax: Axes | None = None) -> Figure:
    r"""PF step 3: :math:`\log_{10}\Phi` of one beta node and order in (:math:`z`, :math:`\rho`), and :math:`\sigma/\Phi`.

    Parameters
    ----------
    atlas : lighthit.muon.positive_fluence.PositiveFluenceAtlas
    beta_index : int
        Beta node.
    order : int
        0 for order 1, 1 for order :math:`\geq 2`.
    ax : matplotlib axes, optional
        Axes of the fluence; the spread goes into a second panel only on new
        axes.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    >>> density = np.ones((2, 2, 2, 3))
    >>> atlas = PositiveFluenceAtlas(np.array([0.0, 1.0, 2.0]), np.array([-1.0, 0.0, 1.0, 2.0]),
    ...     np.array([0.8, 1.0]), density, 0.1 * density, {})
    >>> len(fluence_map(atlas, beta_index=1, order=1).axes)
    4
    """
    from matplotlib.figure import Figure as NewFigure

    density = atlas.density[beta_index, order]
    sigma = atlas.sigma[beta_index, order]
    if ax is None:
        figure = NewFigure(figsize=(11.0, 4.0), layout="constrained")
        ax, spread_ax = figure.subplots(1, 2)
    else:
        figure, spread_ax = ax.figure, None
    largest = float(density.max(initial=0.0)) or 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        logarithm = np.log10(np.where(density > 0, density, np.nan))
        relative = np.where(density > 0, sigma / density, np.nan)
    name = r"\Phi_1" if order == 0 else r"\Phi_{\geq 2}"
    image = ax.pcolormesh(atlas.z_edges_m, atlas.rho_edges_m, logarithm, shading="flat",
                          vmin=np.log10(largest) - DECADES, vmax=np.log10(largest), cmap="viridis")
    figure.colorbar(image, ax=ax, label=rf"$\log_{{10}} {name}$, m$^{{-2}}$ per $C_0$")
    ax.set_xlabel(r"$z$ along the source axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title(rf"Fluence ${name}$ at $\beta$ = {atlas.beta_nodes[beta_index]:g}")
    if spread_ax is not None:
        image = spread_ax.pcolormesh(atlas.z_edges_m, atlas.rho_edges_m, relative, shading="flat",
                                     vmin=0.0, vmax=1.0, cmap="magma")
        figure.colorbar(image, ax=spread_ax, label=rf"$\sigma/{name}$")
        spread_ax.set_xlabel(r"$z$ along the source axis, m")
        spread_ax.set_ylabel(r"$\rho$ from the axis, m")
        spread_ax.set_title("Relative sampling spread")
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
    ...                           unsafe_mask=np.array([False, True]))
    >>> full = np.array([[0.0, 0.2, 0.1], [0.0, 1e-4, 1e-5]])
    >>> len(preview_against_full(preview, full, selected=np.array([True, True]), threshold_pe=0.01,
    ...                          margin=2.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(6.5, 5.0))
    estimate = np.asarray(preview.charge_components_pe)[:, 1:].sum(1)
    full_scattered = np.asarray(full_pe)[:, 1:].sum(1)
    active = np.asarray(full_pe).sum(1) >= threshold_pe
    forced = np.asarray(preview.unsafe_mask, bool)
    shown = (estimate > 0) & (full_scattered > 0)
    floor = threshold_pe * 1e-4
    x, y = np.maximum(estimate, floor), np.maximum(full_scattered, floor)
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
    low, high = floor, max(float(x.max(initial=floor)), float(y.max(initial=floor)))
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
    for order, name in enumerate(("order 1", r"order $\geq 2$")):
        shown = scalar[:, order] > 0
        ax.plot(scalar[shown, order], angular[shown, order] / scalar[shown, order], ".",
                ms=3, label=name)
    ax.set_xscale("log")
    ax.set_xlabel("preview at the largest acceptance, pe")
    ax.set_ylabel("real acceptance / largest")
    ax.set_title("Preview with the OM orientation")
    ax.legend()
    return figure


def selected_oms(positions_m: np.ndarray, *, selected: np.ndarray, forced: np.ndarray,
                 sentinel: np.ndarray, active: np.ndarray, ax: Axes | None = None) -> Figure:
    r"""S step 3: the OMs seen from above (x, y), with the selected, forced, sentinel and active ones.

    The OMs of one string lie on one point of the plane; a string is drawn
    with the strongest mark among its OMs and the number of its selected OMs.

    Parameters
    ----------
    positions_m : (R, 3) array
        OM positions, m.
    selected, forced, sentinel, active : (R,) bool arrays
        Selected; forced by the preview; sentinels; at or above the
        threshold in the full solve.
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
    """
    figure, ax = new_axes(ax, size=(7.0, 6.0))
    strings, string_of = np.unique(np.round(positions_m[:, :2], 1), axis=0, return_inverse=True)
    string_of = string_of.ravel()

    def per_string(flags):
        """OMs of every string with the flag."""
        return np.bincount(string_of, weights=np.asarray(flags, float), minlength=len(strings))

    chosen, any_forced = per_string(selected), per_string(forced)
    any_sentinel, any_active = per_string(sentinel), per_string(active)
    missed = per_string(np.asarray(active) & ~np.asarray(selected))
    ax.scatter(strings[:, 0], strings[:, 1], s=20, facecolors="none", edgecolors="0.6", label="string")
    shown = chosen > 0
    ax.scatter(strings[shown, 0], strings[shown, 1], s=20 + 4 * chosen[shown], color="C0",
               label="selected OMs (area: count)")
    ax.scatter(strings[any_forced > 0, 0], strings[any_forced > 0, 1], s=120, facecolors="none",
               edgecolors="C2", label="forced by the preview")
    ax.scatter(strings[any_sentinel > 0, 0], strings[any_sentinel > 0, 1], s=30, marker="^",
               color="C1", label="sentinel")
    ax.scatter(strings[any_active > 0, 0], strings[any_active > 0, 1], s=8, color="k",
               label="active in the full solve")
    ax.scatter(strings[missed > 0, 0], strings[missed > 0, 1], s=150, marker="x", color="C3",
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
        ``ScreenResult.audit`` (``rounds`` with ``receivers``,
        ``margin_before``, ``margin_after``; the audit round, if any, is
        drawn as its own bar).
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
    """
    figure, ax = new_axes(ax, size=(6.5, 4.0))
    rounds = audit["rounds"]
    labels = [str(entry["round"]) if entry["round"] != "complete rejected audit" else "audit"
              for entry in rounds]
    ax.bar(range(len(rounds)), [entry["receivers"] for entry in rounds], color="C0")
    ax.set_xticks(range(len(rounds)), labels)
    ax.set_xlabel("round")
    ax.set_ylabel("OMs solved")
    margins = ax.twinx()
    steps = [entry for entry in rounds if "margin_after" in entry]
    margins.plot(range(len(steps)), [entry["margin_before"] for entry in steps], "o--", color="C1",
                 label="margin before")
    margins.plot(range(len(steps)), [entry["margin_after"] for entry in steps], "s-", color="C3",
                 label="margin after")
    margins.set_ylabel("margin $m$")
    margins.legend(loc="upper right")
    ax.set_title("Selection rounds")
    return figure
