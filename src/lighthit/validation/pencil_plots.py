r"""Figures of the directed-photon experiment: Monte Carlo against RTE, the cells, convergence and time.

Why
---
:func:`lighthit.validation.pencil_experiment.run_experiment` returns numbers
by cell and order of scattering. Four figures show them at a glance: whether
the two calculations agree within the Monte Carlo error, where the cells lie,
how much the RTE changes with its resolution, and how the light arrives in
time. The figures need matplotlib, which the calculation itself does not.

Notation
--------
The quantities are those of the report of the experiment.

========================  ===================================  =====================================
symbol                    report                               meaning
========================  ===================================  =====================================
:math:`\bar\Phi^{MC}`     ``comparisons[i]["mc"]``             Monte Carlo fluence averaged over a
                                                               cell, 1/m^2 per emitted photon
:math:`\sigma`            ``comparisons[i]["se_used"]``        its standard error
:math:`\bar\Phi^{RTE}`    ``comparisons[i]["rte"]``            RTE fluence averaged over the cell
:math:`n`                 ``comparisons[i]["order"]``          order of scattering: 0, 1, :math:`\ge 2`
:math:`r,\ \mu`           ``cells[i]["r_min_m"]`` ...          bounds of a cell in radius (m) and in
                                                               :math:`\mu = \cos\theta` from the ray
:math:`\rho,\ z`          (axes)                               distance from the ray and along it, m
:math:`t`                 ``time["view_edges_ns"]``            time since the emission, ns
========================  ===================================  =====================================

In ``rte_runs[name]["components"]["real"]`` the axes are frequency, cell and
order; index :data:`STATIONARY` of the first is :math:`\omega = 0`.

Method
------
:func:`plot_report` draws and saves:

1. ``charge.png`` (:func:`fluence_by_order`): :math:`\bar\Phi^{MC} \pm \sigma`
   and :math:`\bar\Phi^{RTE}` of every cell, one panel per order.
2. ``geometry.png`` (:func:`probe_geometry`): the cells in the plane
   :math:`(\rho, z)`.
3. ``convergence.png`` (:func:`convergence`): the change of order
   :math:`\ge 2` of each RTE run from the reference run, in per cent.
4. ``time.png`` (:func:`time_profiles`, when the report has the time check):
   the fluence rate :math:`\bar\Phi_{bin}/\Delta t` of orders 1 and
   :math:`\ge 2`.

The experiment and how to read the figures: ``docs/pencil-validation.md``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

#: Labels of the orders of scattering, as in the report.
ORDERS = ('0', '1', '>=2')

#: Index of :math:`\omega = 0` in the components of a run.
STATIONARY = 0

#: Index of order :math:`\ge 2` in the components of a run.
ORDER_GE2 = 2

#: Half width of the band drawn in the convergence figure, per cent: the
#: default ``target_relative_error`` of the experiment.
TARGET_PERCENT = 3.

#: Horizontal shift of the Monte Carlo (left) and RTE (right) markers of one
#: cell, in units of the distance between cells, so that they do not overlap.
MARKER_SHIFT = .08

#: The linear zone of the symmetric logarithmic axis ends at this fraction of
#: the smallest plotted nonzero value: one decade below it.
SYMLOG_FRACTION = .1

#: Colour of each angular band of the cells.
BAND_COLOURS = dict(cap='#ce6a2a', forward='#2471a3', side='#239b56', backward='#7d3c98')

#: Options of every figure.
STYLE = {'font.size': 10, 'axes.grid': True, 'grid.alpha': .25}


def fluence_by_order(report: dict):
    r"""Monte Carlo with its error and the RTE, for every cell, one panel per order (figure 1).

    The vertical axis is linear near zero and logarithmic beyond
    (:data:`SYMLOG_FRACTION`), because the cells differ by orders of
    magnitude and order 0 is exactly zero off the ray.

    Parameters
    ----------
    report : dict
        Report of the experiment; read: ``cells`` and ``comparisons``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    labels = [c['label'] for c in report['cells']]
    indices = np.arange(len(labels))
    rows = report['comparisons']
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
    for order, ax in zip(ORDERS, axes):
        selected = [row for row in rows if row['order'] == order]
        mc = np.array([row['mc'] for row in selected])
        se = np.array([row['se_used'] for row in selected])
        rte = np.array([row['rte'] for row in selected])
        nonzero = np.r_[abs(mc[mc != 0]), abs(rte[rte != 0])]
        ax.errorbar(indices-MARKER_SHIFT, mc, yerr=se, fmt='o', ms=4, capsize=2, label='MC ± SE')
        ax.plot(indices+MARKER_SHIFT, rte, 'x', ms=6, label='RTE cell average')
        if len(nonzero):
            ax.set_yscale('symlog', linthresh=float(nonzero.min())*SYMLOG_FRACTION)
        ax.set_xticks(indices, labels, rotation=65, ha='right')
        ax.set_title(f"Collision order {order}")
        ax.set_ylabel('Fluence per emitted photon [m⁻²]')
        ax.legend()
    fig.suptitle('Identical finite-volume observables; no charge normalization')
    return fig


def probe_geometry(report: dict):
    r"""The cells in the plane through the ray (figure 2).

    A point at the polar angle :math:`\theta = \arccos\mu` from the ray is at
    :math:`(\rho, z) = r\,(\sin\theta, \cos\theta)`, at the angle
    :math:`90^\circ - \theta` from the :math:`\rho` axis. A cell is the part
    of a ring between :math:`90^\circ - \theta_{high}` and
    :math:`90^\circ - \theta_{low}`, where :math:`\theta_{low} = \arccos\mu_{max}`
    and :math:`\theta_{high} = \arccos\mu_{min}`. The arrow is the direction
    of the photon.

    Parameters
    ----------
    report : dict
        Report of the experiment; read: ``cells``, whose labels end with the
        name of a band of :data:`BAND_COLOURS`.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Wedge
    fig, ax = plt.subplots(figsize=(6, 8), constrained_layout=True)
    seen = set()
    for cell in report['cells']:
        category = cell['label'].split('-')[-1]
        theta_low, theta_high = np.degrees(np.arccos([cell['mu_max'], cell['mu_min']]))
        label = category if category not in seen else None
        seen.add(category)
        ax.add_patch(Wedge((0., 0.), cell['r_max_m'], 90-theta_high, 90-theta_low,
                           width=cell['r_max_m']-cell['r_min_m'],
                           facecolor=BAND_COLOURS[category], edgecolor=BAND_COLOURS[category],
                           alpha=.75, label=label))
    # the frame extends 10 % beyond the outermost cell
    high = max(cell['r_max_m'] for cell in report['cells'])*1.1
    ax.annotate('', (0., high), (0., 0.), arrowprops=dict(arrowstyle='->', color='black'))
    ax.plot(0., 0., 'ko', label='source')
    ax.set(xlim=(-high*.05, high), ylim=(-high, high), xlabel='Transverse radius ρ [m]',
           ylabel='z [m]', title='Meridional sections of 3D azimuth-averaged probes', aspect='equal')
    ax.legend(loc='lower right')
    return fig


def convergence(report: dict):
    r"""Change of order :math:`\ge 2` at :math:`\omega = 0` between the RTE runs (figure 3).

    For each run other than the reference,

    .. math::
        100\,\frac{\bar\Phi_{run} - \bar\Phi_{ref}}{|\bar\Phi_{ref}|}

    per cell, with the band of :math:`\pm` :data:`TARGET_PERCENT` per cent.
    The runs differ from the reference in scattering degree, spatial degree,
    largest wave number, panel width or quadrature over the cell
    (:func:`lighthit.validation.pencil_experiment.experiment_profile`).

    Parameters
    ----------
    report : dict
        Report of the experiment; read: ``cells``, ``rte_runs`` and
        ``comparison_reference``.

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    labels = [c['label'] for c in report['cells']]
    indices = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(11, 5), constrained_layout=True)
    reference_name = report.get('comparison_reference', 'reference')
    reference = np.array(report['rte_runs'][reference_name]['components']['real'])[STATIONARY, :, ORDER_GE2]
    for name, row in report['rte_runs'].items():
        if name == reference_name:
            continue
        value = np.array(row['components']['real'])[STATIONARY, :, ORDER_GE2]
        difference = 100*(value-reference)/np.maximum(abs(reference), 1e-300)
        ax.plot(indices, difference, 'o-', ms=3, label=name)
    ax.axhspan(-TARGET_PERCENT, TARGET_PERCENT, alpha=.08, color='green', label='±3% diagnostic target')
    ax.set_yscale('symlog', linthresh=1.)
    ax.set_xticks(indices, labels, rotation=55, ha='right')
    ax.set(ylabel='Change from fixed reference [%]', title='Order ≥2: independent numerical refinements')
    ax.legend(ncol=3)
    return fig


def time_profiles(report: dict):
    r"""Fluence rate in time of orders 1 and :math:`\ge 2` in one cell (figure 4).

    The content of each bin is divided by its width,
    :math:`\bar\Phi_{bin}/\Delta t` [1/(m^2 ns)]. Three curves: the raw
    Monte Carlo histogram with its error; the same histogram passed through
    the finite frequency grid of the RTE; the RTE. The first two differ by
    the effect of the Fourier transform only. The vertical line is the
    earliest possible arrival, :math:`r_{min}/v`. Order 0 is absent from a
    cell off the ray.

    Parameters
    ----------
    report : dict
        Report of the experiment; read: ``time``
        (:func:`lighthit.validation.pencil_experiment.time_comparison`).

    Returns
    -------
    matplotlib.figure.Figure
    """
    import matplotlib.pyplot as plt
    time = report['time']
    edges = np.array(time['view_edges_ns'])
    centers = (edges[:-1]+edges[1:])/2
    width = np.diff(edges)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for order, ax in zip((1, 2), axes):
        raw = np.array(time['raw_mc_view'])[:, order]/width
        se = np.array(time['raw_mc_view_se'])[:, order]/width
        filtered = np.array(time['filtered_mc_bins'])[:, order]/width
        rte = np.array(time['rte_bins'])[:, order]/width
        ax.errorbar(centers, raw, yerr=se, fmt='.', ms=3, alpha=.7, label='MC raw time bins')
        ax.plot(centers, filtered, label='MC, same finite Fourier grid')
        ax.plot(centers, rte, '--', label='RTE, finite Fourier grid')
        ax.axvline(time['causal_front_ns'], color='gray', lw=1, label='earliest cell front')
        ax.set(xlabel='Time since emission [ns]', ylabel='Fluence rate [m⁻² ns⁻¹]',
               title=f"{time['cell']}, order {ORDERS[order]}")
        ax.legend(fontsize=8)
    return fig


def plot_report(report: dict, output) -> None:
    """Draw the figures of a report and save them as PNG files in ``output``.

    Writes ``charge.png``, ``geometry.png``, ``convergence.png`` and, when the
    report has the section ``time``, ``time.png`` (the four figures of the
    module docstring). The non-interactive backend ``Agg`` is selected.

    Parameters
    ----------
    report : dict
        Return value of
        :func:`lighthit.validation.pencil_experiment.run_experiment`.
    output : path
        Existing directory.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    figures = dict(charge=fluence_by_order, geometry=probe_geometry, convergence=convergence)
    if 'time' in report:
        figures['time'] = time_profiles
    with plt.rc_context(STYLE):
        for name, draw in figures.items():
            fig = draw(report)
            fig.savefig(output/f'{name}.png', dpi=170, metadata={'Creator': 'LightHit'})
            plt.close(fig)
