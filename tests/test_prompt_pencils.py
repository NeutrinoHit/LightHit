"""Pencils of the elements and their parent pixels: the light of every parent, and no dependence on the ranges."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit.prompt import PromptConfig, Segments

pytest.importorskip('numba')
from lighthit import _prompt_numba as kernels  # noqa: E402
from lighthit import prompt_pencils as pencils  # noqa: E402
from test_prompt import shower  # noqa: E402


@pytest.mark.parametrize('factor', [1, 2, 4])
def test_nested_pencils_conserve_emission_at_every_parent(factor):
    elements = shower().elements
    cfg = PromptConfig(screen_refine_factor=factor)
    tree = pencils.compress_screen(elements, Segments.of_elements(elements), cfg)
    roots = np.flatnonzero(tree['hierarchy_parent'] == pencils.ROOT_PARENT)
    for root in roots:
        child = slice(root+1, tree['next_node'][root])
        np.testing.assert_allclose(tree['w0'][child].sum(), tree['w0'][root], rtol=1e-12)
        np.testing.assert_allclose(tree['w2'][child].sum(), tree['w2'][root], rtol=1e-12)
    np.testing.assert_allclose(tree['w0'][roots].sum(), elements.coefficient0.sum(), rtol=1e-12)


def test_zero_emission_builds_an_empty_hierarchy():
    elements = shower().elements
    elements = replace(elements, coefficient0=np.zeros(len(elements)), coefficient2=np.zeros(len(elements)))
    tree = pencils.compress_screen(elements, Segments.of_elements(elements), PromptConfig())
    assert not len(tree['w0']) and not len(tree['next_node'])


def test_parent_face_requires_whole_child_pixels():
    elements = shower().elements
    cone_cosine = Segments.of_elements(elements).cone_cosine
    with pytest.raises(ValueError, match="multiple of its parent"):
        pencils.compress(elements, cone_cosine=cone_cosine, config=PromptConfig(pixel_face=3), parent_pixel_face=2)


def test_hierarchy_is_independent_of_compression_ranges(monkeypatch):
    elements = shower().elements
    segments = Segments.of_elements(elements)
    cfg = PromptConfig()
    whole = pencils.compress_screen(elements, segments, cfg)
    monkeypatch.setattr(pencils, 'COMPRESS_RANGE_NODES', 24)
    split = pencils.compress_screen(elements, segments, cfg)
    for name in whole:
        np.testing.assert_array_equal(split[name], whole[name])


def test_deposited_ring_nodes_count_the_nodes_the_kernel_bins():
    """A fractional ring_nodes is truncated by the kernel; the diagnostic counts the same nodes."""
    track = lh.CherenkovTrack.centered([0., 0., 0.], [0., 0., 1.], 2., beta=1.)
    elements = track.to_elements(step_m=.5)
    cone_cosine = np.full(len(elements), 1 / elements.reference_phase_index)
    # four elements of 0.5 m, two pieces each, int(16.5) = 16 nodes per piece
    table = pencils.compress(elements, cone_cosine=cone_cosine, config=PromptConfig(cell_m=.5, ring_nodes=16.5))
    assert int(table['ring_nodes_deposited']) == 8 * 16


def test_compression_does_not_depend_on_its_cell_ranges(monkeypatch):
    elements = lh.SyntheticShower.gaussian(
        lh.SourcePose([12., 3., 0.], [0.3, 0.2, 0.93], 0.),
        charged_track_length_m=20., elements=400, seed=5).elements
    segments = Segments.of_elements(elements)
    settings = PromptConfig(pixel_face=16, ring_nodes=48)
    whole = pencils.compress(elements, cone_cosine=segments.cone_cosine, config=settings)
    # one cell per range at most: many ranges, run in parallel
    monkeypatch.setattr(pencils, "COMPRESS_RANGE_NODES", settings.ring_nodes)
    split = pencils.compress(elements, cone_cosine=segments.cone_cosine, config=settings)
    for name in pencils.PENCIL_KEYS:
        np.testing.assert_array_equal(split[name], whole[name])
    # a single table filled in element order gives the same pencils
    start = np.ascontiguousarray(elements.start_m, float)
    direction = np.ascontiguousarray(elements.direction, float)
    length = np.asarray(elements.length_m, float)
    ends = start + length[:, None] * direction
    origin = np.minimum(start.min(0), ends.min(0)) - settings.cell_m
    high = np.maximum(start.max(0), ends.max(0)) + settings.cell_m
    cells_per_axis = np.ceil((high - origin) / settings.cell_m).astype(np.int64) + 1
    start_ns = np.asarray(elements.start_ns, float)
    end_ns = np.asarray(elements.end_ns, float)
    a_step = 0.5 * settings.cell_m
    pieces = kernels.subsegment_cells(start=start, direction=direction, length=length, start_ns=start_ns,
                                      end_ns=end_ns, cell_m=settings.cell_m, a_step=a_step, origin_m=origin,
                                      dims=cells_per_axis)
    binned = kernels.compress_subsegments(
        start=start, direction=direction, length=length,
        coefficient0=np.asarray(elements.coefficient0, float), coefficient2=np.asarray(elements.coefficient2, float),
        cone_cosine=np.asarray(segments.cone_cosine, float), start_ns=start_ns, end_ns=end_ns,
        cell_m=settings.cell_m, face_pixels=settings.pixel_face, ring_nodes=settings.ring_nodes, a_step=a_step,
        origin_m=origin, dims=cells_per_axis, element=pieces.element, sub=pieces.sub, capacity=1 << 16)
    single = kernels.finish_pencils(binned.keys, binned.moments, np.argsort(binned.keys))
    for name, field in pencils.PENCIL_KEYS.items():
        np.testing.assert_array_equal(whole[name], getattr(single, field))
    assert np.sum(whole["w0"]) == pytest.approx(np.sum(elements.coefficient0), rel=1e-12)
