"""Draw the primary and secondary parts of a muon event on its OM clock.

The response arrays use columns 0, 1 and 2 for direct, once-scattered
and multiple-scattered light. Point-application batches use the packet
indices of the secondary transport.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from numpy.typing import ArrayLike

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


@dataclass(frozen=True)
class MuonOrderLight:
    """Nearest OM labels, relative time edges, and primary and secondary light.

    Charges are shaped (OM, order) in pe. The corresponding bins are shaped
    (OM, order, bin) in pe per bin, on the same relative edges in ns.
    """

    receivers: tuple[str, ...]
    edges_ns: ArrayLike
    primary_charge_pe: ArrayLike
    secondary_charge_pe: ArrayLike
    primary_bins_pe: ArrayLike
    secondary_bins_pe: ArrayLike


@dataclass(frozen=True)
class MuonPointBatch:
    """Packet indices and wavelength bands of one shared order >=2 application."""

    packets: tuple[int, ...]
    bands: str


ORDERS = ('Direct', 'Order 1', 'Order ≥2')


def order_charge(light: MuonOrderLight, *, ax: Axes | None = None) -> Figure:
    """Draw the integrated charge in pe by OM, scattering order and source.

    Parameters
    ----------
    light : MuonOrderLight
        Primary and secondary charges at one or more OMs.
    ax : Axes, optional
        Axes to draw on. Create a figure when absent.

    Returns
    -------
    Figure
        Grouped bars with the primary and secondary charges stacked.

    Example
    -------
    >>> figure = order_charge(example_light())
    >>> figure.axes[0].get_ylabel()
    'Charge (pe)'
    """
    import numpy as np

    figure, ax = new_axes(ax, size=(8., 4.))
    position = np.arange(len(light.receivers))
    # One slot for each order and one separating adjacent OMs.
    bar_width = 1 / (len(ORDERS) + 1)
    for order, label in enumerate(ORDERS):
        x = position + (order - (len(ORDERS) - 1) / 2) * bar_width
        primary = np.asarray(light.primary_charge_pe)[:, order]
        secondary = np.asarray(light.secondary_charge_pe)[:, order]
        bars = ax.bar(x, primary, bar_width, label=f'{label}, primary')
        ax.bar(x, secondary, bar_width, bottom=primary, color=bars[0].get_facecolor(),
               alpha=.4, hatch='//', label=f'{label}, secondaries')
    ax.set(xticks=position, xticklabels=light.receivers, ylabel='Charge (pe)',
           title='Muon light by scattering order')
    ax.legend(ncol=2)
    return figure


def order_time(light: MuonOrderLight, *, ax: Axes | None = None) -> Figure:
    """Draw primary and secondary bins in pe for the closest OM in light.

    All six traces use the same time origin. The full signed bin values
    are shown, including the oscillations of finite-frequency inversion.

    Parameters
    ----------
    light : MuonOrderLight
        Primary and secondary bins, with the closest OM first.
    ax : Axes, optional
        Axes to draw on. Create a figure when absent.

    Returns
    -------
    Figure
        One trace for each combination of source and scattering order.

    Example
    -------
    >>> figure = order_time(example_light())
    >>> len(figure.axes[0].patches)
    6
    """
    figure, ax = new_axes(ax, size=(8., 4.))
    for order, label in enumerate(ORDERS):
        primary = ax.stairs(light.primary_bins_pe[0][order], light.edges_ns, label=f'{label}, primary')
        ax.stairs(light.secondary_bins_pe[0][order], light.edges_ns, color=primary.get_edgecolor(),
                  linestyle='--', label=f'{label}, secondaries')
    ax.set(xlabel='Time after OM origin (ns)', ylabel='Charge (pe/bin)',
           title=f'Muon arrival times at {light.receivers[0]}')
    ax.legend(ncol=2)
    return figure


def packet_batches(batches: list[MuonPointBatch], *, ax: Axes | None = None) -> Figure:
    """Draw the packets of each shared multiple-scattering application.

    Rows follow the execution order. A packet can appear in both band
    queues if only part of its emission satisfies the fold criterion.

    Parameters
    ----------
    batches : list of MuonPointBatch
        Point calls in execution order, with packet indices and band queue.
    ax : Axes, optional
        Axes to draw on. Create a figure when absent.

    Returns
    -------
    Figure
        A mark for each packet contributing to each call.

    Example
    -------
    >>> figure = packet_batches([MuonPointBatch((1, 2), 'folded'), MuonPointBatch((2,), 'full')])
    >>> len(figure.axes[0].collections)
    2
    """
    figure, ax = new_axes(ax, size=(8., 4.))
    band_labels = {'full': 'All wavelengths', 'folded': 'Folded bands'}
    for bands, label in band_labels.items():
        pairs = [(packet, call) for call, batch in enumerate(batches, start=1) if batch.bands == bands
                 for packet in batch.packets]
        if pairs:
            packet, call = zip(*pairs)
            ax.scatter(packet, call, marker='|', label=label)
    ax.set(xlabel='Secondary packet index', ylabel='Joint point call', title='Shared order ≥2 calls')
    if ax.collections:
        ax.legend()
    return figure


def example_light() -> MuonOrderLight:
    """Two synthetic time bins of a primary and secondary at one OM.

    Returns
    -------
    MuonOrderLight
        Integrated charges and time bins for all orders.

    Example
    -------
    >>> example_light().primary_charge_pe.tolist()
    [[4.0, 2.0, 1.0]]
    """
    import numpy as np

    primary = np.array([[[4., 0.], [1., 1.], [0., 1.]]])
    secondary = primary / 2
    return MuonOrderLight(receivers=('OM 1',), edges_ns=[0., 5., 10.],
                          primary_charge_pe=primary.sum(-1), secondary_charge_pe=secondary.sum(-1),
                          primary_bins_pe=primary, secondary_bins_pe=secondary)
