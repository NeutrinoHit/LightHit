"""Seconds of a calculation step, measured outside the step.

Why
---
The response records how long each step of the route took. The timers stand in
a wrapper around the step, so the body of a step holds physics only.

Notation
--------
======================  ==================  ==============================================
quantity                name in the code    meaning, unit
======================  ==================  ==============================================
wall time               ``wall``            key of the elapsed seconds in ``metadata``
CPU time                ``cpu``             key of the CPU seconds of the process, summed
                                            over its threads
======================  ==================  ==============================================

Method
------
1. :func:`timed` wraps a step whose result has a ``metadata`` dict and writes
   the seconds of the call into it.
2. :func:`timed_method` wraps a method that is called many times and adds the
   seconds of every call to a dict of its object.

See docs/muon-route.md, "Times and counters".
"""
from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from time import perf_counter, process_time


def timed(*, wall: str | None = None, cpu: str | None = None) -> Callable:
    """Write the seconds of every call into ``result.metadata``.

    Parameters
    ----------
    wall, cpu : str, optional
        Keys of the elapsed and of the CPU seconds; None leaves one out.

    Returns
    -------
    callable
        Decorator of a step that returns an object with a ``metadata`` dict.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> @timed(wall="elapsed_seconds")
    ... def step():
    ...     return SimpleNamespace(charge_pe=2., metadata={})
    >>> result = step()
    >>> result.charge_pe, result.metadata["elapsed_seconds"] >= 0.
    (2.0, True)
    """
    def decorate(step: Callable) -> Callable:
        @wraps(step)
        def measured(*args, **options):
            wall_began, cpu_began = perf_counter(), process_time()
            result = step(*args, **options)
            if wall is not None:
                result.metadata[wall] = perf_counter() - wall_began
            if cpu is not None:
                result.metadata[cpu] = process_time() - cpu_began
            return result
        return measured
    return decorate


def timed_method(attribute: str, *, wall: str | None = None, cpu: str | None = None) -> Callable:
    """Add the seconds of every call of a method to a dict of its object.

    Parameters
    ----------
    attribute : str
        Name of the dict that collects the seconds.
    wall, cpu : str, optional
        Keys of the elapsed and of the CPU seconds; a missing key starts at 0.

    Returns
    -------
    callable
        Decorator of a method.

    Example
    -------
    >>> class Queue:
    ...     def __init__(self):
    ...         self.seconds = {}
    ...     @timed_method("seconds", cpu="apply_cpu_s")
    ...     def flush(self):
    ...         return 3
    >>> queue = Queue()
    >>> queue.flush() + queue.flush(), queue.seconds["apply_cpu_s"] >= 0.
    (6, True)
    """
    def decorate(method: Callable) -> Callable:
        @wraps(method)
        def measured(self, *args, **options):
            wall_began, cpu_began = perf_counter(), process_time()
            result = method(self, *args, **options)
            seconds = getattr(self, attribute)
            if wall is not None:
                seconds[wall] = seconds.get(wall, 0.) + perf_counter() - wall_began
            if cpu is not None:
                seconds[cpu] = seconds.get(cpu, 0.) + process_time() - cpu_began
            return result
        return measured
    return decorate
