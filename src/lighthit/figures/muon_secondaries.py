r"""Figures of the secondaries of a muon: packets, order 1 per packet, joint source cells.

One function per step with an intermediate result (``docs/muon-secondaries.md``):

==========================  ==================================================
step                        figure
==========================  ==================================================
packets                     :func:`packets_along_track`: the steps of every
                            kind of packet of
                            :mod:`lighthit.muon.muon_packets` along the muon
                            and off its axis
late and soft cells         :func:`packet_delays`: the steps along the muon
                            and after its front, by kind
order 1 per packet          :func:`order1_per_packet`: order 1 of every
                            packet summed over the OMs
                            (:mod:`lighthit.muon.secondary_first`)
sum over packets            :func:`order1_sum_over_packets`: one call on all
                            packets against the sum of one call per packet
joint source cells          :func:`joint_source_cells`: the cells of
                            :mod:`lighthit.muon.joint_source` in
                            :math:`(z, \tau)`, by light
cone moments                :func:`joint_source_moments`: the moments
                            :math:`m = 0` of the cells against the cone of
                            one step
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from ..muon.joint_source import JointSource
from ..muon.muon_packets import MuonAxis, SourcePacket
from ..sources import SpectralLightElements
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["KIND_COLOURS", "packets_along_track", "packet_delays", "order1_per_packet", "order1_sum_over_packets",
           "joint_source_cells", "joint_source_moments"]

#: Colour of every kind of packet.
KIND_COLOURS = {"primary": "k", "shower": "tab:red", "general": "tab:green", "late": "tab:purple",
                "soft": "tab:blue", "unknown": "tab:gray", "axial": "tab:orange"}


def _kind_of_steps(packets: list[SourcePacket], count: int) -> np.ndarray:
    """The kind of the packet of every step, ``(count,)`` strings."""
    kind = np.full(count, "", dtype=object)
    for packet in packets:
        kind[packet.indices] = packet.kind
    return kind


def packets_along_track(elements: SpectralLightElements, packets: list[SourcePacket], muon: MuonAxis, *,
                        ax: Axes | None = None) -> Figure:
    r"""Packets: the steps by the kind of their packet, along the muon and off its axis.

    Every step at :math:`z_i = (\mathbf m_i - \mathbf x_0)\cdot\hat a` and
    :math:`\rho_i = \lvert(\mathbf m_i - \mathbf x_0) - z_i\hat a\rvert`, in
    the colour of its kind (:data:`KIND_COLOURS`).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        :func:`lighthit.muon.muon_packets.partition_muon`.
    muon : lighthit.muon.muon_packets.MuonAxis
        :func:`lighthit.muon.muon_packets.muon_axis`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.muon_packets import example_muon_event, muon_axis, partition_muon
    >>> event, ancestry = example_muon_event()
    >>> len(packets_along_track(event, partition_muon(event, ancestry, primary_uid=1), muon_axis(event, 1)).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    offset = elements.midpoints_m - muon.origin_m
    z = offset @ muon.axis
    rho = np.linalg.norm(offset - z[:, None] * muon.axis, axis=1)
    kind = _kind_of_steps(packets, len(elements))
    for name, colour in KIND_COLOURS.items():
        mine = kind == name
        if np.any(mine):
            count = sum(p.kind == name for p in packets)
            ax.plot(z[mine], np.maximum(rho[mine], 1e-4), ".", ms=1.5, color=colour,
                    label=f"{name}: {count} packets, {int(mine.sum())} steps")
    ax.set_yscale("log")
    ax.set_xlabel(r"$z$ along the muon, m")
    ax.set_ylabel(r"$\rho$ off the axis, m")
    ax.legend(loc="best", fontsize="small", markerscale=4)
    ax.set_title(f"{len(elements)} steps, {len(packets)} packets")
    return figure


def packet_delays(elements: SpectralLightElements, packets: list[SourcePacket], muon: MuonAxis, *,
                  ax: Axes | None = None) -> Figure:
    r"""Late and soft cells: the steps along the muon and after its front, by kind.

    Every step at :math:`z_i` and :math:`t_i - t_0 - z_i/c`, the time after
    the front of the muon (the delay of the soft groups), on a scale linear
    within 0.01 ns of the front and logarithmic beyond. Late packets lie
    far above the front, the prompt steps just after it.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The packets.
    muon : lighthit.muon.muon_packets.MuonAxis
        The axis of the muon.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.muon_packets import example_muon_event, muon_axis, partition_muon
    >>> event, ancestry = example_muon_event()
    >>> len(packet_delays(event, partition_muon(event, ancestry, primary_uid=1), muon_axis(event, 1)).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    z = muon.z_m(elements.midpoints_m)
    after_front = .5 * (elements.start_ns + elements.end_ns) - muon.start_ns - z / C_VACUUM_M_PER_NS
    kind = _kind_of_steps(packets, len(elements))
    for name, colour in KIND_COLOURS.items():
        mine = kind == name
        if np.any(mine):
            ax.plot(z[mine], after_front[mine], ".", ms=1.5, color=colour, label=name)
    # linear within 0.01 ns of the front (steps slightly behind it are negative), logarithmic beyond
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel(r"$z$ along the muon, m")
    ax.set_ylabel(r"$t - t_0 - z/c$, ns")
    ax.legend(loc="best", fontsize="small", markerscale=4)
    return figure


def order1_per_packet(packets: list[SourcePacket], charge_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Order 1 per packet: :math:`\sum_j q_{1,p,j}` of every secondary packet, by kind.

    Parameters
    ----------
    packets : list of lighthit.muon.muon_packets.SourcePacket
        The secondary packets, in the order of ``charge_pe``.
    charge_pe : (P, J) array
        Order 1 of packet :math:`p` at OM :math:`j`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.muon_packets import SourcePacket
    >>> packets = [SourcePacket("shower", np.array([1])), SourcePacket("soft", np.array([2]))]
    >>> len(order1_per_packet(packets, np.array([[1.0, 2.0], [0.1, 0.3]])).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    total = np.asarray(charge_pe).sum(axis=1)
    number = np.arange(len(packets))
    for name, colour in KIND_COLOURS.items():
        mine = np.array([p.kind == name for p in packets], bool)
        if np.any(mine):
            ax.bar(number[mine], total[mine], color=colour, label=name)
    ax.set_yscale("log")
    ax.set_xlabel("packet")
    ax.set_ylabel(r"$\sum_j q_{1,p,j}$, pe")
    ax.legend(loc="best", fontsize="small")
    ax.set_title(f"{len(packets)} packets, {total.sum():.3g} pe")
    return figure


def order1_sum_over_packets(charge_pe: np.ndarray, together_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Sum over packets: one call on all packets against the sum of one call per packet, per OM.

    The packets are disjoint and each has its own budget and common charge,
    so both give the same :math:`q_{1,j}` up to the order of the sum.

    Parameters
    ----------
    charge_pe : (P, J) array
        Order 1 of packet :math:`p` alone at OM :math:`j`, pe.
    together_pe : (J,) array
        Order 1 of one call on all packets, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(order1_sum_over_packets(np.array([[1.0, 2.0], [0.1, 0.3]]), np.array([1.1, 2.3])).axes)
    1
    """
    figure, ax = new_axes(ax)
    separate = np.asarray(charge_pe).sum(axis=0)
    om = np.arange(len(separate))
    ax.plot(om, together_pe, "o", mfc="none", label="one call on all packets")
    ax.plot(om, separate, "x", label="sum of one call per packet")
    ax.set_yscale("log")
    ax.set_xlabel("OM")
    ax.set_ylabel(r"$q_1$, pe")
    largest = np.max(np.abs(separate / np.where(together_pe > 0, together_pe, 1.) - 1), initial=0.)
    ax.set_title(f"largest relative difference {largest:.1e}")
    ax.legend(loc="best", fontsize="small")
    return figure


def joint_source_cells(joint: JointSource, *, band: int = 0, ax: Axes | None = None) -> Figure:
    r"""Joint source cells: the occupied cells in :math:`(\bar\xi_z, \bar\tau)`, coloured by their light.

    :math:`\bar\xi_z` the axial centroid of a cell in the frame of the packet,
    :math:`\bar\tau = \bar t_k - t_{ref} - \bar\xi_z/c`, the colour
    :math:`N_{bk}` at wavelength node ``band``.

    Parameters
    ----------
    joint : lighthit.muon.joint_source.JointSource
        :func:`lighthit.muon.joint_source.compile_joint_source`.
    band : int
        Wavelength node :math:`b`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.joint_source import compile_joint_source
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> joint = compile_joint_source(event.subset(event.uid >= 5), [400.0], [1.35], z_step_m=0.5, mu_step=np.inf,
    ...                              tau_step_ns=0.5, transverse_step_m=np.inf, degree=4, azimuthal_degree=2)
    >>> len(joint_source_cells(joint).axes)
    2
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    local = (joint.points_m - joint.frame.centre_m) @ np.stack((joint.frame.first, joint.frame.second,
                                                                 joint.frame.axis)).T
    tau = joint.times_ns - joint.reference_ns - local[:, 2] / C_VACUUM_M_PER_NS
    light = joint.photons_per_nm[band]
    drawn = ax.scatter(local[:, 2], tau, c=light, s=12, cmap="viridis")
    figure.colorbar(drawn, ax=ax, label=f"$N_{{bk}}$ at {joint.wavelength_nm[band]:.0f} nm, ph/nm")
    ax.set_xlabel(r"$\bar\xi_z$, m")
    ax.set_ylabel(r"$\bar\tau$, ns")
    ax.set_title(f"{joint.summary['quadrature_points']} chord nodes, {len(light)} cells")
    return figure


def joint_source_moments(joint: JointSource, *, band: int = 0, ax: Axes | None = None) -> Figure:
    r"""Cone moments: :math:`\sum_k A_{bk,\ell 0} / \sum_k N_{bk}` of the packet against one cone.

    For one step along :math:`\hat a` with cone cosine :math:`x`,
    :math:`A_{\ell 0}/N = P_\ell(x)\,Y_{\ell 0}(\hat a) =
    P_\ell(x)\sqrt{(2\ell + 1)/(4\pi)}`; the line is drawn at
    :math:`x = 1/n_b`, the cone of :math:`\beta = 1`. The packet's moments
    fall below it where its steps turn away from the axis.

    Parameters
    ----------
    joint : lighthit.muon.joint_source.JointSource
        The joint source.
    band : int
        Wavelength node :math:`b`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.joint_source import compile_joint_source
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> joint = compile_joint_source(event.subset(event.uid >= 5), [400.0], [1.35], z_step_m=0.5, mu_step=np.inf,
    ...                              tau_step_ns=0.5, transverse_step_m=np.inf, degree=4, azimuthal_degree=2)
    >>> len(joint_source_moments(joint).axes)
    1
    """
    from scipy.special import eval_legendre

    figure, ax = new_axes(ax)
    degree = np.arange(joint.degree + 1)
    zonal = degree ** 2 + degree
    channel = np.searchsorted(joint.kept, zonal)
    light = joint.photons_per_nm[band].sum()
    ratio = joint.angular[band][:, channel].sum(axis=0) / light
    cone = eval_legendre(degree, 1 / joint.phase_index[band]) * np.sqrt((2 * degree + 1) / (4 * np.pi))
    ax.plot(degree, ratio, "o", mfc="none", label="packet")
    ax.plot(degree, cone, "-", lw=1, label=r"one cone along $\hat a$, $\beta = 1$")
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$\sum_k A_{bk,\ell 0} / \sum_k N_{bk}$")
    ax.legend(loc="best", fontsize="small")
    return figure
