"""The figures of the von Mises-Fisher distribution draw."""
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import vmf as vmf_figures


def test_every_vmf_figure_draws():
    drawn = [vmf_figures.densities([0.5, 10.0], samples=2000),
             vmf_figures.legendre_coefficients([1, 2, 5])]
    assert all(len(f.axes) >= 1 for f in drawn)
