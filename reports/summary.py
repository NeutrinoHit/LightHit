"""Two pictures that suit every response: arrival times and the charge of all OMs."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from report import INK, ORDERS, SERIES

#: Time shown after the first light, ns.
WINDOW_NS = 300.0
#: Share of the highest bin at the bottom of the axis. Below it the finite band of frequencies ripples.
FLOOR = 1e-3
#: Smallest charge with a colour, pe.
FAINT_PE = 1e-3
#: One hue from faint to strong; the dark page turns it round (:func:`report.recolour`).
CHARGE_COLOURS = LinearSegmentedColormap.from_list("charge", ["#b6d5f8", "#6aabf1", "#257de0", "#0e3d7e"])


def arrival_figure(response, om: int | None = None):
    """Photoelectrons per time bin of one OM (the brightest by default), one line per order."""
    om = int(np.argmax(response.charge_pe)) if om is None else om
    bins_pe = response.components_pe[om]
    edges_ns = response.time_origin_ns[om] + response.relative_time_edges_ns
    highest_pe = bins_pe.max()
    first = int(np.argmax(bins_pe.sum(axis=1) > 0.01 * highest_pe))
    start_ns = edges_ns[max(first - 2, 0)]
    figure, axes = plt.subplots()
    for order, label in enumerate(ORDERS):
        axes.stairs(bins_pe[:, order], edges_ns, label=label, color=SERIES[order], linewidth=2)
    axes.set(yscale="log", ylim=(FLOOR * highest_pe, 2 * highest_pe), xlim=(start_ns, start_ns + WINDOW_NS),
             xlabel="time, ns", ylabel="photoelectrons per bin", title=f"OM {om}: {response.charge_pe[om]:.3g} pe")
    axes.legend()
    return figure


def charge_map(response):
    """Charge of every OM: strings side by side, height upwards."""
    positions_m = response.detector.positions_m
    _, string = np.unique(np.round(positions_m[:, :2], 1), axis=0, return_inverse=True)
    column = string.ravel() + 1
    height_m = positions_m[:, 2]
    charge_pe = np.asarray(response.charge_pe)
    seen = charge_pe >= FAINT_PE
    figure, axes = plt.subplots(figsize=(6.2, 5.0))
    axes.scatter(column[~seen], height_m[~seen], s=14, color=INK, alpha=0.35, linewidths=0)
    points = axes.scatter(column[seen], height_m[seen], c=charge_pe[seen], s=70, marker="s", cmap=CHARGE_COLOURS,
                          norm=LogNorm(FAINT_PE, max(charge_pe.max(), 10 * FAINT_PE)), linewidths=0)
    figure.colorbar(points, label="photoelectrons").outline.set_visible(False)
    axes.set(xlabel="string", ylabel="height, m")
    if column.max() <= 12:
        axes.set_xticks(np.unique(column))
    axes.grid(False)
    return figure
