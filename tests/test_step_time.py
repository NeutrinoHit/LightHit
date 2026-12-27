"""Seconds of a step written around it."""
from types import SimpleNamespace

import pytest

from lighthit.muon.step_time import timed, timed_method


def test_timed_writes_the_seconds_and_keeps_the_answer():
    result = SimpleNamespace(metadata=dict(kept=1))

    @timed(wall="wall_s", cpu="cpu_s")
    def step(a, *, b):
        """A step."""
        sum(range(10000))
        return result
    assert step(1, b=2) is result and step.__doc__ == "A step."
    assert set(result.metadata) == {"kept", "wall_s", "cpu_s"}
    assert result.metadata["wall_s"] > 0. and result.metadata["cpu_s"] >= 0.


def test_timed_method_adds_the_calls_and_passes_errors_through():
    class Queue:
        def __init__(self):
            self.seconds = {}

        @timed_method("seconds", wall="wall_s")
        def flush(self, fail=False):
            sum(range(10000))
            if fail:
                raise ValueError("no points")
    queue = Queue()
    queue.flush()
    once = queue.seconds["wall_s"]
    queue.flush()
    assert queue.seconds["wall_s"] > once > 0.
    with pytest.raises(ValueError, match="no points"):
        queue.flush(fail=True)
