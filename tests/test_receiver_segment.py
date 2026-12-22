"""Order 1 of track segments: the parallel fold gives the sum of the segments (``lighthit.receiver_segment``)."""
from dataclasses import replace

import numpy as np
import pytest

numba = pytest.importorskip("numba")
from lighthit.examples.glass_tables import example_glass_kernel  # noqa: E402
from lighthit.prompt import PromptConfig, Segments  # noqa: E402
from lighthit.order1_unit import LightUnit, OMGeometry  # noqa: E402
from lighthit.receiver_segment import segment_order1  # noqa: E402

#: Two OMs at one place with their own looks, one OM alone.
POSITIONS_M = np.array([[3., 0., 0.], [3., 0., 0.], [6., 2., 1.]])
LOOKS = np.array([[1., 0., 0.], [0., 0., 1.], [0., 1., 0.]])
TABLES = dict(mut=[.1, .05, .2], mus=[.02, 0., .03], speed=[.25, .22, .2], s0w=[1., .7, .3], s2w=[.5, .1, .2])
FIELDS = ("start_m", "direction", "length_m", "field0_per_m", "field2_per_m", "cone_cosine", "start_ns", "ns_per_m")


def track(count=7, seed=3):
    """Segments along z that scatter in direction and light."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3)) * .1 + [0., 0., 1.]
    return Segments(
        start_m=np.column_stack((np.zeros((count, 2)), np.arange(count) - 3.)),
        direction=direction / np.linalg.norm(direction, axis=1)[:, None], length_m=rng.uniform(.2, 1., count),
        field0_per_m=rng.uniform(1e3, 2e3, count), field2_per_m=-rng.uniform(100., 500., count),
        cone_cosine=np.full(count, .75), start_ns=np.arange(count) / .3, ns_per_m=np.full(count, 3.34))


def order1(kernel, segments, tables=TABLES):
    unit = LightUnit(elements=None, segments=segments, tables=tables, config=PromptConfig())
    oms = OMGeometry(positions_m=POSITIONS_M, looks=LOOKS, areas_m2=np.array([1., 2., .5]),
                     origins_ns=np.array([0., 0., 5.]), edges_ns=np.linspace(0., 200., 41),
                     polynomial=np.array([.5, .3, .2]))
    return segment_order1(kernel, unit, oms, np.arange(3))


def test_the_answer_is_the_sum_over_segments_and_bands_in_their_order():
    """Bit for bit: every segment in every band alone, added band by band."""
    kernel, segments = example_glass_kernel(POSITIONS_M), track()
    together = order1(kernel, segments)
    charge, bins = np.zeros_like(together.charge), np.zeros_like(together.bins)
    for b in range(3):
        band = {name: values[b:b + 1] for name, values in TABLES.items()}
        for i in range(len(segments.length_m)):
            alone = order1(kernel, replace(segments, **{name: getattr(segments, name)[i:i + 1] for name in FIELDS}),
                           band)
            charge += alone.charge
            bins += alone.bins
    assert np.all(together.charge > 0) and np.all(together.bins.sum(axis=1) > 0)
    np.testing.assert_array_equal(together.charge, charge)
    np.testing.assert_array_equal(together.bins, bins)


def test_the_answer_does_not_depend_on_the_number_of_threads():
    kernel, segments = example_glass_kernel(POSITIONS_M), track()
    threads = numba.get_num_threads()
    try:
        answers = []
        for count in (1, threads):
            numba.set_num_threads(count)
            answers.append(order1(kernel, segments))
    finally:
        numba.set_num_threads(threads)
    np.testing.assert_array_equal(answers[0].charge, answers[1].charge)
    np.testing.assert_array_equal(answers[0].bins, answers[1].bins)


def test_segments_without_light_give_zero():
    kernel, segments = example_glass_kernel(POSITIONS_M), track()
    dark = replace(segments, field0_per_m=np.zeros(7), field2_per_m=np.zeros(7))
    result = order1(kernel, dark)
    assert not result.charge.any() and not result.bins.any() and result.metadata["order1_pencils_total"] == 0


def test_the_answer_does_not_depend_on_the_size_of_a_batch(monkeypatch):
    kernel, segments = example_glass_kernel(POSITIONS_M), track()
    whole = order1(kernel, segments)
    monkeypatch.setattr("lighthit.receiver_segment.SEGMENTS_PER_FOLD", 4)
    parts = order1(kernel, segments)
    np.testing.assert_array_equal(parts.charge, whole.charge)
    np.testing.assert_array_equal(parts.bins, whole.bins)
    assert parts.metadata["order1_pencils_total"] == whole.metadata["order1_pencils_total"]
