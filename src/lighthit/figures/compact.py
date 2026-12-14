"""Normalized reconstruction errors of the reduced table codecs."""

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def encoding_error(original: ArrayLike, restored: ArrayLike, *, tolerance: float) -> Figure:
    """Plot signed row-scaled error against the original normalized table values.

    Parameters
    ----------
    original, restored : (R, T) array
        Rows of the original and decoded table, with time along the last axis.
    tolerance : float
        Maximum permitted absolute row-scaled error, dimensionless.

    Returns
    -------
    matplotlib.figure.Figure
        Error scatter and the positive and negative tolerance limits.

    Example
    -------
    >>> values = [[0.0, 0.5, 1.0]]
    >>> len(encoding_error(values, values, tolerance=1e-6).axes)
    1
    """
    original = np.asarray(original)
    scale = np.max(np.abs(original), axis=1, keepdims=True)
    scale = np.where(scale > 0, scale, 1.)
    figure, axes = plt.subplots(layout="constrained")
    axes.scatter((original / scale).ravel(), ((np.asarray(restored) - original) / scale).ravel(),
                 s=6, alpha=0.35)
    axes.axhline(tolerance, color="tab:red", linestyle=":", label="requested bound")
    axes.axhline(-tolerance, color="tab:red", linestyle=":")
    axes.set(xlabel="Original value / row scale", ylabel="(Decoded − original) / row scale",
             title="Reduced CDF reconstruction")
    axes.legend()
    return figure
