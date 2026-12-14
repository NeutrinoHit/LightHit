"""Displayed rows of the synthetic first-entry glass tables."""

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def cumulative_rows(grid: ArrayLike, first: ArrayLike, last: ArrayLike, *,
                    coordinate: str, title: str) -> Figure:
    """Compare cumulative profiles near the two ends of one angular branch.

    Parameters
    ----------
    grid : (T,) array
        Stored coordinate at the profile knots.
    first, last : (T,) array
        Samples of the first and last angular rows, normalized by their last
        sample for display.
    coordinate, title : str
        Horizontal axis label and figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Two profiles against the stored coordinate.

    Example
    -------
    >>> len(cumulative_rows([0, 1], [0, 2], [0, 1], coordinate="u", title="Rows").axes)
    1
    """
    figure, axes = plt.subplots(layout="constrained")
    for row, name in ((first, "first angular row"), (last, "last angular row")):
        row = np.asarray(row)
        scale = row[-1] if row[-1] > 0 else 1.0
        axes.plot(grid, row / scale, label=name)
    axes.set(xlabel=coordinate, ylabel="Fraction of asymptotic row charge", title=title)
    axes.legend()
    return figure


def adaptive_profile(reference_grid: ArrayLike, reference_row: ArrayLike, *,
                     adaptive_grid: ArrayLike, adaptive_row: ArrayLike) -> Figure:
    """Show the adaptive time knots on the reference cumulative profile.

    The two grids share the same transformed time coordinate. Both rows
    use the asymptotic reference charge for normalization.

    Returns
    -------
    matplotlib.figure.Figure
        Reference profile and adaptive knots.

    Example
    -------
    >>> figure = adaptive_profile([0, 0.5, 1], [0, 1, 2],
    ...                           adaptive_grid=[0, 1], adaptive_row=[0, 2])
    >>> len(figure.axes[0].lines)
    2
    """
    reference = np.asarray(reference_row)
    scale = reference[-1] if reference[-1] > 0 else 1.0
    figure, axes = plt.subplots(layout="constrained")
    axes.plot(reference_grid, reference / scale, label="reference profile")
    axes.plot(adaptive_grid, np.asarray(adaptive_row) / scale,
              marker=".", linestyle="none", label="adaptive knots")
    axes.set(xlabel="Transformed time u", ylabel="Fraction of asymptotic reference charge",
             title="Adaptive time grid")
    axes.legend()
    return figure
