"""The figures of lighthit.emission_cells draw on a synthetic shower."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit import emission_cells as ec
from lighthit.cell_numbering import cell_index
from lighthit.figures import emission_cells as figures
from test_emission_cells import shower


def test_every_step_draws():
    steps = shower(size=2000)
    cells = ec.EmissionCells()
    frame = ec.frame_of_steps(steps)
    coordinates = ec.step_coordinates(steps, frame)
    assignment = ec.assign_cells(
        steps.coefficient0, lambda index, level, rows: ec.cell_keys(coordinates.take(rows), level),
        cells=cells, numbering=cell_index)
    means = ec.cell_means(ec.sums_by_cell(ec.step_sum_columns(steps), assignment.cell,
                                          assignment.count))
    merged, _ = ec.merge(steps, cells)
    light = steps.light_at_reference_index()
    drawn = [
        figures.steps_in_frame(coordinates, light),
        figures.cells_per_level(assignment),
        figures.light_per_cell(means, min_fraction=cells.min_fraction),
        figures.direction_of_light(steps, merged, frame),
        figures.light_along_axis(steps, merged, frame),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
