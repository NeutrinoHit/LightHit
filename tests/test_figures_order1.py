"""The figures of the order-1 route draw, and the order-1 density along a pencil integrates to lighthit.single."""
import numpy as np
import pytest
from scipy.integrate import quad

pytest.importorskip("matplotlib")

from lighthit.figures import order1 as figures
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptConfig
from lighthit.single import single_scattering_rate
from test_order1 import narrow_pencils, water_tables  # noqa: F401 (fixture)


def test_order1_density_integrates_to_pi_r2_times_the_single_scattering_fluence():
    water, r, radius = synthetic_medium(), 2.0, 0.01
    for theta in [0.3, 1.0, 2.5]:
        along = quad(lambda s: figures.order1_density(np.array([s]), r, theta, water, radius_m=radius)[0],
                     0.0, np.inf, limit=400)[0]
        front = r / water.speed_m_per_ns
        fluence = quad(lambda t: single_scattering_rate([t], radius_m=r, cosine=np.cos(theta), medium=water)[0],
                       front, np.inf, limit=400)[0]
        assert along == pytest.approx(np.pi * radius ** 2 * fluence, rel=1e-6)


def test_every_step_draws(water_tables):
    pencils = narrow_pencils([[0.6, 0.0, 0.8], [0.0, 0.0, 1.0]])
    grouping = water_tables.pencil_groups(pencils, np.array([0.0, 0.0, 3.0]), np.array([0.0, 0.0, 1.0]),
                                          np.array([1.0, 0.0, 0.0, 0.0]), PromptConfig())
    groups = grouping.groups
    edges = np.arange(10.0, 40.0, 1.0)
    response = water_tables.sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments,
                                       edges)
    bins = response.bins
    drawn = [
        figures.pencils_of_elements(position=pencils["position"], w0=pencils["w0"]),
        figures.scattering_points(3.0, 0.5, synthetic_medium(), radius_m=0.216),
        figures.pencil_groups(groups),
        figures.time_profile(edges, bins, reference=bins),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)


def test_distance_to_the_om_is_the_law_of_cosines():
    along = np.array([0.0, 1.0, 4.0])
    assert figures.distance_to_om_m(along, 3.0, np.pi / 2) == pytest.approx([3.0, np.sqrt(10.0), 5.0])
    assert figures.distance_to_om_m(along, 3.0, 0.0) == pytest.approx([3.0, 2.0, 1.0])
