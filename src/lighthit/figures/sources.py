r"""Figures of the light of Geant4 steps: :mod:`lighthit.g4_source` and :mod:`lighthit.sources`.

One function per step of the method of :mod:`lighthit.g4_source`:

==========================  ==================================================
step                        figure
==========================  ==================================================
1. steps                    :func:`chord_over_path`: :math:`s/t` against the
                            true path of every step
2. radiating part           :func:`radiating_share`: :math:`L/t` against
                            :math:`\beta_0`, with the threshold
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
from ..sources import SpectralLightElements, light_axis
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def chord_over_path(steps: G4Steps, *, ax: Axes | None = None) -> Figure:
    r"""Step 1: chord over true path :math:`s/t` of every step against its true path.

    A straight step has :math:`s/t = 1`; multiple scattering inside a step
    makes the chord shorter.

    Parameters
    ----------
    steps : lighthit.g4_source.G4Steps
        The steps.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.g4_source import ROW_COLUMNS, steps_of_rows
    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS])
    >>> rows["z_m"], rows["step_length_m"] = [0.0, 0.001, 0.0019], [0.0, 0.001, 0.001]
    >>> len(chord_over_path(steps_of_rows(rows)).axes)
    1
    """
    figure, ax = new_axes(ax)
    moving = steps.true_path_m > 0
    ratio = steps.chord_length_m[moving] / steps.true_path_m[moving]
    ax.scatter(steps.true_path_m[moving] * 1e3, ratio, s=2, alpha=0.4)
    ax.set_xscale("log")
    ax.set_xlabel(r"true path $t$, mm")
    ax.set_ylabel(r"chord over true path $s/t$")
    ax.set_title("Steps: chord and true path")
    return figure


def radiating_share(steps: G4Steps, light: StepLight, *,
                    phase_index: float, ax: Axes | None = None) -> Figure:
    r"""Step 2: radiating share :math:`L/t` of every step against :math:`\beta` at its start.

    Steps that start above the threshold :math:`\gamma_{th}` and end below
    it radiate on a part of their path. The axis shows
    :math:`\gamma_0` up to :math:`3\gamma_{th}`; steps beyond radiate along
    all their path.

    Parameters
    ----------
    steps : lighthit.g4_source.G4Steps
        The steps.
    light : lighthit.g4_source.StepLight
        Their light.
    phase_index : float
        :math:`n` of the threshold.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.g4_source import ROW_COLUMNS, step_light, steps_of_rows
    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS])
    >>> rows["z_m"], rows["beta"] = [0.0, 0.002, 0.003], [0.95, 0.8, 0.7]
    >>> rows["step_length_m"] = [0.0, 0.002, 0.001]
    >>> steps = steps_of_rows(rows)
    >>> light = step_light(beta_before=steps.beta_before, beta_after=steps.beta_after,
    ...                    true_path_m=steps.true_path_m, phase_index=1.35)
    >>> len(radiating_share(steps, light, phase_index=1.35).axes)
    1
    """
    figure, ax = new_axes(ax)
    moving = steps.true_path_m > 0
    share = light.path_m[moving] / steps.true_path_m[moving]
    gamma_threshold = 1.0 / np.sqrt(1.0 - 1.0 / phase_index ** 2)
    # the steps that cross the threshold start between gamma_th and a few gamma_th;
    # those beyond the right edge radiate along all their path
    ax.scatter(lorentz_factor(steps.beta_before[moving]), share, s=2, alpha=0.4)
    ax.axvline(gamma_threshold, color="tab:red",
               label=rf"threshold $\gamma_{{th}}$ = {gamma_threshold:.3f} (n = {phase_index:g})")
    ax.set_xlim(1.0, 3.0 * gamma_threshold)
    ax.set_xlabel(r"Lorentz factor at the start $\gamma_0$")
    ax.set_ylabel(r"radiating share $L/t$")
    ax.set_title("Radiating part of the steps")
    ax.legend(loc="lower right")
    return figure


def beta_distribution(elements: SpectralLightElements, *,
                      bins: int = 100, ax: Axes | None = None) -> Figure:
    r"""Step 3: light of the steps against their effective velocity.

    The light of a step at the reference index is
    :math:`w = c_0 + c_2/n^2 = c_0 (1 - \langle\beta^{-2}\rangle/n^2)`; the
    histogram is weighted by :math:`w`, with :math:`\beta` the effective
    velocity :math:`\langle\beta^{-2}\rangle^{-1/2}`.

    Parameters
    ----------
    elements : SpectralLightElements
        The radiating steps.
    bins : int
        Number of bins between the threshold and 1 (100: 0.0026 per bin
        at n = 1.35).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0, beta=0.9)
    >>> len(beta_distribution(track.to_elements()).axes)
    1
    """
    figure, ax = new_axes(ax)
    n = float(elements.reference_phase_index)
    light = elements.coefficient0 + elements.coefficient2 / n ** 2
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

    Straight steps (:math:`\kappa = \infty`) are left out; the colour is the
    kinetic energy at the end of the step when given.

    Parameters
    ----------
    true_path_m : (N,) array
        True path :math:`t` of the steps, m.
    kappa : (N,) array
        :math:`\kappa` of the steps.
    kinetic_energy_GeV : (N,) array, optional
        Kinetic energy of the particle at the end of every step, GeV.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(spread_kappa(np.array([1e-3, 2e-3]), np.array([50.0, np.inf]),
    ...                  kinetic_energy_GeV=np.array([0.01, 0.1])).axes)
    2
    """
    figure, ax = new_axes(ax)
    spread = np.isfinite(kappa)
    if kinetic_energy_GeV is None:
        ax.scatter(true_path_m[spread] * 1e3, kappa[spread], s=2, alpha=0.4)
    else:
        points = ax.scatter(true_path_m[spread] * 1e3, kappa[spread], s=2,
                            c=kinetic_energy_GeV[spread], cmap="viridis", norm="log")
        figure.colorbar(points, ax=ax, label="kinetic energy, GeV")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"true path $t$, mm")
    ax.set_ylabel(r"vMF concentration $\kappa$")
    ax.set_title(f"Spread inside the steps ({int((~spread).sum())} straight steps not shown)")
    return figure


def light_along_axis(elements: SpectralLightElements, *,
                     slice_m: float = 0.25, ax: Axes | None = None) -> Figure:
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
        Width of a slice, m; 0.25 m is the slice of the shower nodes
        (:class:`lighthit.shower_nodes.NodeConfig`).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
    >>> len(light_along_axis(track.to_elements()).axes)
    1
    """
    figure, ax = new_axes(ax)
    axis = light_axis(elements)
    along_m = (elements.midpoints_m - axis.centre_m) @ axis.direction
    n = float(elements.reference_phase_index)
    light = elements.coefficient0 + elements.coefficient2 / n ** 2
    edges_m = np.arange(np.floor(along_m.min() / slice_m), np.floor(along_m.max() / slice_m) + 2) * slice_m
    ax.hist(along_m, bins=edges_m, weights=light, histtype="step")
    ax.set_xlabel(r"$s$ along the light axis, m")
    ax.set_ylabel(f"light per {slice_m:g} m")
    ax.set_title(f"Light along the axis ({len(elements)} elements)")
    return figure
