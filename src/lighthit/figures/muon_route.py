"""Draw the primary and secondary light of a muon event, order by order.

Why
---
The muon route (``docs/muon-route.md``, :mod:`lighthit.muon.api`) sums, at each
OM, the light of the primary muon and of its secondaries over three
scattering orders. These figures show the intermediate results of that sum
for one event: how much charge each order contributes, when it arrives, and
which secondary packets were evaluated together in the order >= 2 step
(:mod:`lighthit.muon.joint_muon`).

Notation
--------
===========================  ====================================================
name                         meaning
===========================  ====================================================
OM time origin               ``t = 0`` of one OM: the earliest arrival of light
                             of any step at the fastest group speed, or the
                             caller's ``time_origin_ns`` (``docs/muon-route.md``,
                             step 1). All traces of one OM use this origin.
order                        column of the response arrays: 0 direct light,
                             1 light scattered once, 2 light scattered twice or
                             more (``ORDERS``).
primary, secondaries         light of the muon's own steps, and the rest of the
                             event: delta electrons, showers of bremsstrahlung
                             and pair photons, hadronic products.
packet                       a group of steps of one ancestry that is
                             transported together
                             (:mod:`lighthit.muon.muon_packets`).
point evaluation             one application of the order >= 2 point operator
                             (:mod:`lighthit.muon.point_ge2`) to several packets at
                             once, in the order the route runs them.
===========================  ====================================================

Folded packets
--------------
The order >= 2 light of an element whose velocity is represented by the
prepared band fold, within ``ge2_fold_tolerance`` of
:class:`lighthit.muon.joint_muon.JointMuonConfig`, is evaluated on a few node
bands (:mod:`lighthit.band_fold`); the light of every other element is
evaluated at all wavelength nodes. A packet that has elements of both kinds
appears in an evaluation of each kind.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

ORDERS = ('Direct', 'Order 1', 'Order ≥2')
"""Labels of the three columns of the response arrays."""

_BAND_QUEUES = {'full': 'All wavelengths', 'folded': 'Folded bands'}
"""Legend label of each kind of point evaluation."""


@dataclass(frozen=True)
class MuonOrderLight:
    """Primary and secondary light of one muon event at M OMs, by scattering order.

    The arrays are converted to ``numpy`` arrays and their shapes are checked
    on construction.

    Attributes
    ----------
    receivers : tuple of str
        Labels of the M OMs, the nearest to the track first (``order_time``
        draws only the first one). Shape (M,).
    edges_ns : array
        Edges of the B time bins, ns after the OM time origin. Shape (B+1,).
    primary_charge_pe, secondary_charge_pe : array
        Charge of the muon's own light and of the secondaries, pe. Shape
        (M, 3); column 0 is direct, 1 once scattered, 2 order >= 2.
    primary_bins_pe, secondary_bins_pe : array
        The same light in the time bins, pe per bin; the sum over the bins is
        the charge. Shape (M, 3, B).
    """

    receivers: tuple[str, ...]
    edges_ns: ArrayLike
    primary_charge_pe: ArrayLike
    secondary_charge_pe: ArrayLike
    primary_bins_pe: ArrayLike
    secondary_bins_pe: ArrayLike

    def __post_init__(self) -> None:
        for name in ('edges_ns', 'primary_charge_pe', 'secondary_charge_pe',
                     'primary_bins_pe', 'secondary_bins_pe'):
            object.__setattr__(self, name, np.asarray(getattr(self, name)))
        receivers_count = len(self.receivers)
        bins_count = len(self.edges_ns) - 1
        charge_shape = (receivers_count, len(ORDERS))
        bins_shape = (receivers_count, len(ORDERS), bins_count)
        for name, shape in (('primary_charge_pe', charge_shape), ('secondary_charge_pe', charge_shape),
                            ('primary_bins_pe', bins_shape), ('secondary_bins_pe', bins_shape)):
            if getattr(self, name).shape != shape:
                raise ValueError(f'{name} must have shape {shape}, got {getattr(self, name).shape}')


@dataclass(frozen=True)
class MuonPointBatch:
    """One evaluation of the order >= 2 point operator for several secondary packets.

    Attributes
    ----------
    packets : tuple of int
        Indices of the secondary packets evaluated together.
    bands : {'full', 'folded'}
        ``'full'`` if the evaluation integrates every wavelength node,
        ``'folded'`` if it uses the folded node bands of
        :mod:`lighthit.band_fold`.
    """

    packets: tuple[int, ...]
    bands: Literal['full', 'folded']

    def __post_init__(self) -> None:
        if self.bands not in _BAND_QUEUES:
            raise ValueError(f"bands must be one of {sorted(_BAND_QUEUES)}, got {self.bands!r}")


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
    figure, ax = new_axes(ax, size=(8., 4.))
    position = np.arange(len(light.receivers))
    # One slot for each order and one separating adjacent OMs.
    bar_width = 1 / (len(ORDERS) + 1)
    for order, label in enumerate(ORDERS):
        x = position + (order - (len(ORDERS) - 1) / 2) * bar_width
        primary_pe = light.primary_charge_pe[:, order]
        secondary_pe = light.secondary_charge_pe[:, order]
        bars = ax.bar(x, primary_pe, bar_width, label=f'{label}, primary')
        ax.bar(x, secondary_pe, bar_width, bottom=primary_pe, color=bars[0].get_facecolor(),
               alpha=.4, hatch='//', label=f'{label}, secondaries')
    ax.set(xticks=position, xticklabels=light.receivers, ylabel='Charge (pe)',
           title='Muon light by scattering order')
    ax.legend(ncol=2)
    return figure


def order_time(light: MuonOrderLight, *, ax: Axes | None = None) -> Figure:
    """Draw the time bins in pe per bin of primary and secondary light at the first OM.

    The first OM of ``light.receivers`` is the nearest one, by the convention
    of :class:`MuonOrderLight`; it is not searched for. All six traces use the
    OM time origin. The bins are shown with their sign: they come from the
    inverse transform of spectra known up to a finite frequency
    (:mod:`lighthit.readout`), so ringing can make a bin slightly negative.

    Parameters
    ----------
    light : MuonOrderLight
        Primary and secondary bins, with the nearest OM first.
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
        primary = ax.stairs(light.primary_bins_pe[0, order], light.edges_ns, label=f'{label}, primary')
        ax.stairs(light.secondary_bins_pe[0, order], light.edges_ns, color=primary.get_edgecolor(),
                  linestyle='--', label=f'{label}, secondaries')
    ax.set(xlabel='Time after OM origin (ns)', ylabel='Charge (pe/bin)',
           title=f'Muon arrival times at {light.receivers[0]}')
    ax.legend(ncol=2)
    return figure


def packet_batches(batches: list[MuonPointBatch], *, ax: Axes | None = None) -> Figure:
    """Draw the packets of each point evaluation of the order >= 2 step.

    Rows follow the execution order. A packet can appear in both kinds of
    evaluation when only part of its emission is represented by the band fold
    (see the module docstring, "Folded packets").

    Parameters
    ----------
    batches : list of MuonPointBatch
        Point evaluations in execution order, with packet indices and kind.
    ax : Axes, optional
        Axes to draw on. Create a figure when absent.

    Returns
    -------
    Figure
        A mark for each packet contributing to each evaluation.

    Example
    -------
    >>> figure = packet_batches([MuonPointBatch((1, 2), 'folded'), MuonPointBatch((2,), 'full')])
    >>> len(figure.axes[0].collections)
    2
    """
    figure, ax = new_axes(ax, size=(8., 4.))
    for bands, label in _BAND_QUEUES.items():
        # (packet index, evaluation number) of every packet of this kind of evaluation.
        packet_indices = []
        evaluation_numbers = []
        for evaluation, batch in enumerate(batches, start=1):
            if batch.bands != bands:
                continue
            for packet in batch.packets:
                packet_indices.append(packet)
                evaluation_numbers.append(evaluation)
        if packet_indices:
            ax.scatter(packet_indices, evaluation_numbers, marker='|', label=label)
    ax.set(xlabel='Secondary packet index', ylabel='Point evaluation (execution order)',
           title='Order ≥2 point evaluations')
    if ax.collections:
        ax.legend()
    return figure


def example_light() -> MuonOrderLight:
    """Two synthetic time bins of a primary and secondary at one OM.

    The secondary bins are half of the primary ones, and the charge is the sum
    over the two bins.

    Returns
    -------
    MuonOrderLight
        Integrated charges and time bins for all orders.

    Example
    -------
    >>> example_light().primary_charge_pe.tolist()
    [[4.0, 2.0, 1.0]]
    """
    primary_bins_pe = np.array([[[4., 0.], [1., 1.], [0., 1.]]])
    secondary_bins_pe = primary_bins_pe / 2
    return MuonOrderLight(receivers=('OM 1',), edges_ns=[0., 5., 10.],
                          primary_charge_pe=primary_bins_pe.sum(-1),
                          secondary_charge_pe=secondary_bins_pe.sum(-1),
                          primary_bins_pe=primary_bins_pe, secondary_bins_pe=secondary_bins_pe)
