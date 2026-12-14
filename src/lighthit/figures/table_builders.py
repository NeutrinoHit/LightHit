r"""Draw intermediate results of receiver table preparation on synthetic inputs.

The frequency grids precede directional solves, the Q1 moments precede
acceptance folding, and the acceptance polynomial is certified over the disk
before a stationary preview cell can be used.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..muon._preview_positivity import observer_bernstein_map, positive_on_disk
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def frequency_blocks(omega: np.ndarray, *, block_size: int, ax: Axes | None = None) -> Figure:
    r"""Draw the contiguous frequency slices solved for one wavelength.

    Parameters
    ----------
    omega : array
        Angular frequencies in inverse nanoseconds.
    block_size : int
        Maximum number of frequencies solved in one block.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        One row of points per frequency block.

    Examples
    --------
    >>> figure = frequency_blocks(np.arange(5.), block_size=2)
    >>> len(figure.axes[0].collections)
    3
    """
    figure, ax = new_axes(ax)
    starts = range(0, len(omega), block_size)
    for block, first in enumerate(starts):
        frequencies = omega[first:first + block_size]
        ax.scatter(frequencies, np.full(len(frequencies), block))
    ax.set(xlabel=r"Angular frequency $\omega$ [ns$^{-1}$]", ylabel="Block index",
           yticks=np.arange(len(starts)), title="Directional solve by frequency block")
    return figure


def stationary_moments(z: np.ndarray, moments: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Draw the mass and in-plane dipole components of Q1 arrivals by emission position.

    Parameters
    ----------
    z : array
        Emission positions along the track, in metres.
    moments : (N, 10) array
        Rows in the order used by the stationary cone and positivity map,
        beginning with mass, transverse dipole, and longitudinal dipole.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        The first three moment components in the track frame.

    Examples
    --------
    >>> figure = stationary_moments(np.arange(2.), np.ones((2, 10)))
    >>> len(figure.axes[0].lines)
    3
    """
    figure, ax = new_axes(ax)
    for column, label in enumerate((r"$M_0$", r"$M_x$", r"$M_z$")):
        ax.plot(z, moments[:, column], label=label)
    ax.set(xlabel="Position along track [m]", ylabel="Stationary arrival moment",
           title="First-scattered arrivals")
    ax.legend()
    return figure


def orientation_charge(moments: np.ndarray, *, acceptance: np.ndarray,
                       look_axis: np.ndarray, ax: Axes | None = None) -> Figure:
    r"""Draw the cubic charge and label the all-orientations positivity result.

    Parameters
    ----------
    moments : (10,) array
        Arrival moments at one emission cell.
    acceptance : array
        Angular acceptance coefficients in ascending powers of the arrival
        direction's cosine to the receiver look.
    look_axis : array
        Coordinates on each axis of the look square.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        Charge on the physical look disk and the Bernstein certificate status.

    Examples
    --------
    >>> moments = np.zeros(10)
    >>> moments[0] = 1.
    >>> figure = orientation_charge(moments, acceptance=np.ones(1), look_axis=np.linspace(-1, 1, 5))
    >>> figure.axes[0].get_title()
    'Charge over receiver looks (certified)'
    """
    from math import comb

    maps = observer_bernstein_map(acceptance)
    coefficients = maps.moments @ moments
    # u=(x+1)/2 maps the physical coordinate to the unit Bernstein interval.
    u = (look_axis + 1.) / 2.
    basis = np.stack([comb(3, i) * u**i * (1. - u)**(3 - i) for i in range(4)], axis=1)
    charge = basis @ coefficients.reshape(4, 4) @ basis.T
    outside = look_axis[:, None]**2 + look_axis[None, :]**2 > 1.
    figure, ax = new_axes(ax)
    image = ax.pcolormesh(look_axis, look_axis, np.ma.array(charge.T, mask=outside))
    figure.colorbar(image, ax=ax, label="Charge")
    status = "certified" if positive_on_disk(coefficients) else "positive reference required"
    ax.set(xlabel="Transverse look component", ylabel="Longitudinal look component",
           aspect="equal", title=f"Charge over receiver looks ({status})")
    return figure
