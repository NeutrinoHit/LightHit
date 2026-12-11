r"""Figures of the steps of :mod:`lighthit.shower_nodes`.

One function per step of the method, with the step number of the module
docstring of :mod:`lighthit.shower_nodes`:

==========================  ==================================================
step                        figure
==========================  ==================================================
1, 2. axis and placement    :func:`steps_on_axis`: steps in the plane
                            (:math:`s`, :math:`\rho`), coloured by light
2. slices and bins          :func:`light_profile`: light per slice, by bin
3. selection                :func:`front_lag`: light against the lag behind
                            the front, with the ``late_ns`` limit
4, 5. moments, components   :func:`cell_moments`: :math:`M_\ell` of one cell
                            and :math:`\sum_j \pi_j A_\ell(\kappa_j)`
6. component times          :func:`node_times`: time of every node against
                            its slice
7. elements                 :func:`node_light`: light per slice of the
                            nodes and of the steps they replace
==========================  ==================================================
"""
from __future__ import annotations

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from .. import vmf
from . import new_axes


def steps_on_axis(placed, light, kept=None, *, ax=None):
    r"""Steps 1-2: the steps in the plane of the axis coordinate and the distance from it.

    Each step is a point (:math:`s`, :math:`\rho`) with the colour of its
    light :math:`w`. Steps kept as steps (step 3) are drawn as red crosses.

    Parameters
    ----------
    placed : lighthit.shower_nodes.StepsOnAxis
        The steps on the axis.
    light : (N,) array
        Light :math:`w` of the steps.
    kept : lighthit.shower_nodes.KeptSteps, optional
        The steps that stay steps.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    radiating = light > 0
    points = ax.scatter(placed.along_m[radiating], placed.off_axis_m[radiating],
                        c=light[radiating], s=2, cmap="viridis", norm="log")
    figure.colorbar(points, ax=ax, label="light $w$ of a step")
    if kept is not None and kept.any.any():
        ax.scatter(placed.along_m[kept.any], placed.off_axis_m[kept.any],
                   marker="x", s=12, color="tab:red", label="kept as steps")
        ax.legend(loc="upper right")
    ax.set_xlabel(r"$s$ along the axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_title("Steps on the shower axis")
    return figure


def light_profile(placed, light, used, *, slice_m, bins, ax=None):
    r"""Step 2: light of the used steps in every slice, stacked by velocity bin.

    Parameters
    ----------
    placed : lighthit.shower_nodes.StepsOnAxis
        The steps on the axis.
    light : (N,) array
        Light :math:`w` of the steps.
    used : (U,) int array
        Indices of the steps that go into nodes.
    slice_m : float
        Slice length :math:`\Delta`, m.
    bins : int
        Number of velocity bins.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    slices = placed.slice_index[used]
    first, last = slices.min(), slices.max()
    centres_m = (np.arange(first, last + 1) + 0.5) * slice_m
    bottom = np.zeros(len(centres_m))
    for b in range(bins):
        in_bin = placed.beta_bin[used] == b
        per_slice = np.bincount(slices[in_bin] - first, light[used][in_bin],
                                minlength=len(centres_m))
        ax.bar(centres_m, per_slice, width=slice_m, bottom=bottom, label=f"bin {b}")
        bottom += per_slice
    ax.set_xlabel(r"$s$ along the axis, m")
    ax.set_ylabel(r"light $\sum w$ per slice")
    ax.set_title(f"Light per slice of {slice_m:g} m, by velocity bin")
    ax.legend(ncols=2, fontsize="small")
    return figure


def front_lag(placed, light, axis, *, late_ns, ax=None):
    r"""Step 3: light of the steps against their lag behind the light front.

    The lag of a step is :math:`t_e - s/c - T`. Steps with a lag above
    ``late_ns`` stay steps.

    Parameters
    ----------
    placed : lighthit.shower_nodes.StepsOnAxis
        The steps on the axis.
    light : (N,) array
        Light :math:`w` of the steps.
    axis : lighthit.shower_nodes.ShowerAxis
        Axis with the front time :math:`T`.
    late_ns : float
        The limit, ns.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    lag_ns = placed.time_at_node_ns - placed.along_m / C_VACUUM_M_PER_NS - axis.time_ns
    radiating = light > 0
    # 200 bins of equal width over the lags of the radiating steps and the limit
    lowest_ns = lag_ns[radiating].min()
    highest_ns = max(lag_ns[radiating].max(), 2 * late_ns)
    ax.hist(lag_ns[radiating], bins=np.linspace(lowest_ns, highest_ns, 201),
            weights=light[radiating], histtype="step")
    ax.axvline(late_ns, color="tab:red", label=f"late_ns = {late_ns:g} ns")
    ax.set_yscale("log")
    ax.set_xlabel(r"lag $t_e - s/c - T$, ns")
    ax.set_ylabel(r"light $\sum w$")
    ax.set_title("Lag of the steps behind the light front")
    ax.legend()
    return figure


def cell_moments(moments, pi, kappa_j, *, ax=None):
    r"""Steps 4-5: direction moments of one cell and their fit by the components.

    Draws :math:`M_\ell` of the steps and
    :math:`\sum_j \pi_j A_\ell(\kappa_j)` of the components, both divided by
    :math:`M_0`.

    Parameters
    ----------
    moments : (degree + 1,) array
        :math:`M_\ell` of the cell.
    pi : (K,) array
        :math:`\pi_j` of the components of its bin.
    kappa_j : (K,) array
        Concentrations of the components.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    degree = len(moments) - 1
    ell = np.arange(degree + 1)
    fitted = vmf.legendre(np.asarray(kappa_j, float), degree) @ pi
    ax.plot(ell, moments / moments[0], "o", label=r"steps: $M_\ell / M_0$")
    ax.plot(ell, fitted / moments[0], "-", label=r"nodes: $\sum_j \pi_j A_\ell(\kappa_j) / M_0$")
    ax.set_xlabel(r"degree $\ell$")
    ax.set_ylabel("moment / light")
    ax.set_title("Direction moments of one cell")
    ax.legend()
    return figure


def node_times(table, basis, *, slice_m, ax=None):
    r"""Step 6: emission time of every node against the middle of its slice.

    The colour is :math:`\log_{10}\kappa_j` of the node's component.

    Parameters
    ----------
    table : lighthit.shower_nodes.NodeTable
        The nodes.
    basis : lighthit.shower_nodes.NodeBasis
        The basis, for :math:`\kappa_j`.
    slice_m : float
        Slice length :math:`\Delta`, m.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    centres_m = (table.slice_index + 0.5) * slice_m
    kappa = np.asarray(basis.kappa)[table.component]
    points = ax.scatter(centres_m, table.time_ns, c=np.log10(kappa), s=8, cmap="plasma")
    figure.colorbar(points, ax=ax, label=r"$\log_{10}\kappa_j$")
    ax.set_xlabel(r"middle of the slice, m")
    ax.set_ylabel(r"node time $t_e$, ns")
    ax.set_title("Emission time of the nodes")
    return figure


def node_light(table, placed, light, used, *, slice_m, ax=None):
    r"""Step 7: light per slice of the nodes and of the steps they replace.

    The two curves coincide: the nodes keep :math:`M_0` of every cell.

    Parameters
    ----------
    table : lighthit.shower_nodes.NodeTable
        The nodes.
    placed : lighthit.shower_nodes.StepsOnAxis
        The steps on the axis.
    light : (N,) array
        Light :math:`w` of the steps.
    used : (U,) int array
        Indices of the steps that went into nodes.
    slice_m : float
        Slice length :math:`\Delta`, m.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    first = min(table.slice_index.min(), placed.slice_index[used].min())
    last = max(table.slice_index.max(), placed.slice_index[used].max())
    centres_m = (np.arange(first, last + 1) + 0.5) * slice_m
    of_steps = np.bincount(placed.slice_index[used] - first, light[used], len(centres_m))
    of_nodes = np.bincount(table.slice_index - first, table.light, len(centres_m))
    ax.step(centres_m, of_steps, where="mid", label="steps")
    ax.plot(centres_m, of_nodes, ".", label="nodes")
    ax.set_xlabel(r"$s$ along the axis, m")
    ax.set_ylabel(r"light per slice")
    ax.set_title(f"{len(used)} steps replaced by {len(table.light)} nodes")
    ax.legend()
    return figure
