"""Figures of the steps of the LightHit methods.

Every module of this package draws the intermediate results of one module of
LightHit, one function per step of its method. A drawing function takes the
dataclass that the step returns, draws on the given matplotlib axes (or on new
ones) and returns the figure. ``scripts/figures.py`` renders them all into
``docs/figures/<module>/<step>.png``; the notebooks in ``notebooks/`` show them
step by step.

Matplotlib is an optional dependency: ``pip install 'lighthit[figures]'``.
"""
from __future__ import annotations


def new_axes(ax=None, *, size=(6.0, 4.0)):
    """The figure and axes to draw on: those of ``ax``, or new ones of ``size`` inches."""
    if ax is not None:
        return ax.figure, ax
    from matplotlib.figure import Figure

    figure = Figure(figsize=size, layout="constrained")
    return figure, figure.add_subplot()
