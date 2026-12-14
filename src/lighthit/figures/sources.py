r"""Figures of the light of Geant4 steps: :mod:`lighthit.g4_source` and :mod:`lighthit.sources`.

Why
---
:mod:`lighthit.g4_source` turns the steps of a Geant4 event into Cherenkov
light in four steps, and :mod:`lighthit.sources` collects that light in
elements. The figures check the steps on one event, a table of Geant4 rows or
a synthetic track: which steps are shortened by multiple scattering, which
cross the Cherenkov threshold and radiate on a part of their path, how the
light is distributed in the effective velocity, how wide the spread inside a
step is, and how the light of the elements is spread along its axis.

Notation
--------
=======================  ==================  =====  ==================================
symbol                   code                unit   meaning
=======================  ==================  =====  ==================================
:math:`t`                ``true_path_m``     m      true path of a step
:math:`s`                ``chord_length_m``  m      chord of a step, from its start to its end
:math:`L`                ``path_m``          m      radiating path of a step, :math:`L = f t`
:math:`\gamma_0`         ``lorentz_factor``  --     Lorentz factor at the start of a step
:math:`n`                ``phase_index``     --     phase index of the threshold
:math:`\gamma_{th}`      --                  --     threshold :math:`(1 - 1/n^2)^{-1/2}`
:math:`\beta`            ``beta``            --     effective velocity :math:`\langle\beta^{-2}\rangle^{-1/2}`
:math:`c_0,\ c_2`        --                  nm     coefficients of the Frank-Tamm yield of a step
                                                     (:mod:`lighthit.g4_source`, step 3)
:math:`\kappa`           ``kappa``           --     concentration of the vMF spread of a step
:math:`s`                ``along_m``         m      coordinate along the light axis (in :func:`light_along_axis`)
=======================  ==================  =====  ==================================

Method
------
One function per step of the method of :mod:`lighthit.g4_source`:

==========================  ==================================================
step                        figure
==========================  ==================================================
1. steps                    :func:`chord_over_path`: :math:`s/t` against the
                            true path of every step
2. radiating part           :func:`radiating_share`: :math:`L/t` against
                            :math:`\gamma_0`, with the threshold
                            :math:`\gamma_{th}`
3. light                    :func:`beta_distribution`: the light of the steps
                            against their effective :math:`\beta`
4. spread                   :func:`spread_kappa`: :math:`\kappa` against the
                            true path, coloured by the kinetic energy
elements                    :func:`light_along_axis`: light per slice of the
                            light axis (:func:`lighthit.sources.light_axis`)
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..g4_source import G4Steps, StepLight, lorentz_factor
from ..shower_nodes import NodeConfig
from ..sources import SpectralLightElements, light_axis
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Millimetres in a metre, for the axes of the paths of the steps.
MM_PER_M = 1e3

#: Right edge of the axis of :func:`radiating_share`, in units of :math:`\gamma_{th}`.
#: A display range only: a step that starts far above the threshold radiates along
#: its whole path unless it loses most of its energy, so little is left to see beyond.
GAMMA_AXIS_OVER_THRESHOLD = 3.0


def chord_over_path(steps: G4Steps, *, ax: Axes | None = None) -> Figure:
    r"""Step 1: chord over true path :math:`s/t` of every step against its true path.

    A straight step has :math:`s/t = 1`; multiple scattering inside a step
    makes the chord shorter.

    Parameters
    ----------
    steps : lighthit.g4_source.G4Steps
        The steps.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The second step is straight, :math:`s/t = 1`; the third has the chord 0.9 mm
    of the path 1 mm, :math:`s/t = 0.9`:

    >>> from lighthit.g4_source import ROW_COLUMNS, steps_of_rows
    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS])
    >>> rows["z_m"], rows["step_length_m"] = [0.0, 0.001, 0.0019], [0.0, 0.001, 0.001]
    >>> figure = chord_over_path(steps_of_rows(rows))
    >>> [round(float(y), 6) for y in figure.axes[0].collections[0].get_offsets()[:, 1]]
    [1.0, 0.9]
    """
    figure, ax = new_axes(ax)
    moving = steps.true_path_m > 0
    ratio = steps.chord_length_m[moving] / steps.true_path_m[moving]
    ax.scatter(steps.true_path_m[moving] * MM_PER_M, ratio, s=2, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel(r"true path $t$, mm")
    ax.set_ylabel(r"chord over true path $s/t$")
    ax.set_title("Steps: chord and true path")
    return figure


def radiating_share(steps: G4Steps, light: StepLight, *,
                    phase_index: float, ax: Axes | None = None) -> Figure:
    r"""Step 2: radiating share :math:`L/t` of every step against its Lorentz factor :math:`\gamma_0` at the start.

    The Cherenkov threshold is :math:`\beta_{th} = 1/n`, that is
    :math:`\gamma_{th} = (1 - 1/n^2)^{-1/2}` (``lorentz_factor(1 / phase_index)``).
    Steps that start above the threshold :math:`\gamma_{th}` and end below
    it radiate on a part of their path, :math:`L/t < 1`. The axis shows
    :math:`\gamma_0` up to :data:`GAMMA_AXIS_OVER_THRESHOLD` times :math:`\gamma_{th}`.

    Parameters
    ----------
    steps : lighthit.g4_source.G4Steps
        The steps.
    light : lighthit.g4_source.StepLight
        Their light.
    phase_index : float
        :math:`n` of the threshold.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    For :math:`n = 1.35` the threshold is :math:`\gamma_{th} = (1 - 1/1.35^2)^{-1/2} = 1.4886`:

    >>> from lighthit.g4_source import ROW_COLUMNS, step_light, steps_of_rows
    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS])
    >>> rows["z_m"], rows["beta"] = [0.0, 0.002, 0.003], [0.95, 0.8, 0.7]
    >>> rows["step_length_m"] = [0.0, 0.002, 0.001]
    >>> steps = steps_of_rows(rows)
    >>> light = step_light(beta_before=steps.beta_before, beta_after=steps.beta_after,
    ...                    true_path_m=steps.true_path_m, phase_index=1.35)
    >>> figure = radiating_share(steps, light, phase_index=1.35)
    >>> round(float(figure.axes[0].lines[0].get_xdata()[0]), 4)
    1.4886
    """
    figure, ax = new_axes(ax)
    moving = steps.true_path_m > 0
    share = light.path_m[moving] / steps.true_path_m[moving]
    gamma_threshold = float(lorentz_factor(1.0 / phase_index))
    ax.scatter(lorentz_factor(steps.beta_before[moving]), share, s=2, alpha=0.4)
    ax.axvline(gamma_threshold, color="tab:red",
               label=rf"threshold $\gamma_{{th}}$ = {gamma_threshold:.3f} (n = {phase_index:g})")
    ax.set_xlim(1.0, GAMMA_AXIS_OVER_THRESHOLD * gamma_threshold)
    ax.set_xlabel(r"Lorentz factor at the start $\gamma_0$")
    ax.set_ylabel(r"radiating share $L/t$")
    ax.set_title("Radiating part of the steps")
    ax.legend(loc="lower right")
    return figure


def beta_distribution(elements: SpectralLightElements, *,
                      bins: int = 100, ax: Axes | None = None) -> Figure:
    r"""Step 3: light of the steps against their effective velocity.

    The light of a step at the reference index is
    :math:`w = c_0 + c_2/n^2 = c_0 (1 - \langle\beta^{-2}\rangle/n^2)`, where
    :math:`c_0` and :math:`c_2` are the coefficients of the Frank-Tamm yield of
    the step in powers of :math:`1/n^2` (:mod:`lighthit.g4_source`, step 3, in
    nm) and :math:`c_2 = -c_0\langle\beta^{-2}\rangle`; the histogram is weighted
    by :math:`w`, with :math:`\beta` the effective velocity
    :math:`\langle\beta^{-2}\rangle^{-1/2}`.

    Parameters
    ----------
    elements : SpectralLightElements
        The radiating steps.
    bins : int
        Number of bins between the threshold and 1 (100: 0.0026 per bin
        at :math:`n = 1.35`: :math:`(1 - 1/1.35)/100`).
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The histogram runs from the threshold :math:`1/n = 1/1.35 = 0.7407` to 1, with
    the threshold drawn as a line:

    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, beta=0.9)
    >>> figure = beta_distribution(track.to_elements())
    >>> round(float(figure.axes[0].lines[0].get_xdata()[0]), 4)
    0.7407
    """
    figure, ax = new_axes(ax)
    n = float(elements.reference_phase_index)
    light = elements.light_at_reference_index()
    ax.hist(elements.beta, bins=np.linspace(1.0 / n, 1.0, bins + 1), weights=light,
            histtype="stepfilled", alpha=0.6)
    ax.axvline(1.0 / n, color="tab:red", label=rf"threshold $1/n$, n = {n:g}")
    ax.set_yscale("log")
    ax.set_xlabel(r"effective $\beta = \langle\beta^{-2}\rangle^{-1/2}$")
    ax.set_ylabel(r"light $\sum (c_0 + c_2/n^2)$")
    ax.set_title("Light of the steps by their velocity")
    ax.legend(loc="upper left")
    return figure


def spread_kappa(true_path_m: np.ndarray, kappa: np.ndarray, *,
                 kinetic_energy_GeV: np.ndarray | None = None, ax: Axes | None = None) -> Figure:
    r"""Step 4: concentration :math:`\kappa` of the spread inside every step against its true path.

    :math:`\kappa` is the concentration of the von Mises-Fisher spread of the
    directions inside a step (:func:`lighthit.vmf.kappa_of_spread`); it is unitless
    and grows as the step becomes straighter. Straight steps
    (:math:`\kappa = \infty`) are left out and counted in the title; the colour is
    the kinetic energy at the end of the step when given.

    Parameters
    ----------
    true_path_m : (N,) array
        True path :math:`t` of the steps, m.
    kappa : (N,) array
        :math:`\kappa` of the steps, dimensionless; ``inf`` for a straight step.
    kinetic_energy_GeV : (N,) array, optional
        Kinetic energy of the particle at the end of every step, GeV.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The second step is straight and is not drawn; the first is at 1 mm with :math:`\kappa = 50`
    (two axes: the plot and the colour bar):

    >>> figure = spread_kappa(np.array([1e-3, 2e-3]), np.array([50.0, np.inf]),
    ...                       kinetic_energy_GeV=np.array([0.01, 0.1]))
    >>> len(figure.axes), figure.axes[0].collections[0].get_offsets().tolist()
    (2, [[1.0, 50.0]])
    """
    figure, ax = new_axes(ax)
    spread = np.isfinite(kappa)
    true_path_mm = true_path_m[spread] * MM_PER_M
    if kinetic_energy_GeV is None:
        ax.scatter(true_path_mm, kappa[spread], s=2, alpha=0.4)
    else:
        points = ax.scatter(true_path_mm, kappa[spread], s=2,
                            c=kinetic_energy_GeV[spread], cmap="viridis", norm="log")
        figure.colorbar(points, ax=ax, label="kinetic energy, GeV")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"true path $t$, mm")
    ax.set_ylabel(r"vMF concentration $\kappa$")
    ax.set_title(f"Spread inside the steps ({int((~spread).sum())} straight steps not shown)")
    return figure


def light_along_axis(elements: SpectralLightElements, *,
                     slice_m: float = NodeConfig().slice_m, ax: Axes | None = None) -> Figure:
    r"""Light of the elements per slice of their light axis.

    The coordinate of a midpoint is
    :math:`s = (\mathbf{x} - \bar{\mathbf{x}})\cdot\hat a`
    (:func:`lighthit.sources.light_axis`); the light is
    :math:`c_0 + c_2/n^2` at the reference index.

    Parameters
    ----------
    elements : SpectralLightElements
        The elements.
    slice_m : float
        Width of a slice, m; the default is the slice of the shower nodes
        (``NodeConfig().slice_m``, 0.25 m, :class:`lighthit.shower_nodes.NodeConfig`).
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
    >>> figure = light_along_axis(track.to_elements())
    >>> len(figure.axes), figure.axes[0].get_ylabel()
    (1, 'light per 0.25 m')
    """
    figure, ax = new_axes(ax)
    axis = light_axis(elements)
    along_m = (elements.midpoints_m - axis.centre_m) @ axis.direction
    light = elements.light_at_reference_index()
    # slice edges k * slice_m, k from floor(s_min / slice_m) to floor(s_max / slice_m) + 1
    first_edge = np.floor(along_m.min() / slice_m)
    last_edge = np.floor(along_m.max() / slice_m) + 1
    edges_m = np.arange(first_edge, last_edge + 1) * slice_m
    ax.hist(along_m, bins=edges_m, weights=light, histtype="step")
    ax.set_xlabel(r"$s$ along the light axis, m")
    ax.set_ylabel(f"light per {slice_m:g} m")
    ax.set_title(f"Light along the axis ({len(elements)} elements)")
    return figure
