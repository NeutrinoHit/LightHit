"""Measure what the defaults of ``sample_halfspace`` give.

Two measurements, printed for an illustrative medium
(absorption 0.2/m, scattering 1/m, g = 0.3, phase index ratio 1.4, a normal pencil):

1. The relative standard error of the escaped fraction at the default photon count,
   :math:`\\sqrt{\\langle v^2\\rangle - \\langle v\\rangle^2}/(\\langle v\\rangle\\sqrt{N-1})` with
   :math:`v = T\\,\\mathbf 1[\\text{escaped}]`. It scales as :math:`N^{-1/2}`.
2. Whether the default event limit holds for the weakest absorption it is meant to cover,
   :math:`\\mu_a/\\mu_t = \\ln N/\\text{max\\_events}`, by tracing the default photon count
   with ``max_events`` left at its default; a breach raises ``RuntimeError``.

Run: ``PYTHONPATH=src python scripts/halfspace_mc_budget.py``.
"""
import math

import numpy as np

from lighthit.experimental.halfspace import SurfacePort
from lighthit.experimental.halfspace_boundary import HalfSpaceBoundary
from lighthit.experimental.halfspace_mc import _DEFAULT_MAX_EVENTS, _DEFAULT_PHOTONS, sample_halfspace
from lighthit.medium import Medium


def relative_stderr_of_escape(photons: int) -> tuple[float, float]:
    """Return the escaped fraction and its relative standard error for ``photons`` histories."""
    medium = Medium(absorption_per_m=.2, scattering_per_m=1., g=.3, group_index=1.4)
    samples = sample_halfspace(medium, HalfSpaceBoundary(n=1.4), SurfacePort.pencil(), photons=photons)
    value = samples.entered_weight * (samples.order >= 0)
    stderr = math.sqrt((np.mean(value**2) - value.mean()**2) / (photons - 1))
    return float(value.mean()), stderr / float(value.mean())


def event_limit_holds_at_weakest_absorption() -> bool:
    """Trace the default photon count at mu_a/mu_t = ln(N)/max_events with the default limit."""
    ratio = math.log(_DEFAULT_PHOTONS) / _DEFAULT_MAX_EVENTS
    medium = Medium(absorption_per_m=ratio, scattering_per_m=1. - ratio, g=.3, group_index=1.4)
    try:
        sample_halfspace(medium, HalfSpaceBoundary(n=1.4), SurfacePort.pencil())
    except RuntimeError:
        return False
    return True


if __name__ == "__main__":
    for photons in (_DEFAULT_PHOTONS // 100, _DEFAULT_PHOTONS // 10, _DEFAULT_PHOTONS):
        escaped, relative = relative_stderr_of_escape(photons)
        print(f"photons {photons:>7}: escaped fraction {escaped:.4f}, relative stderr {relative:.4%}")
    print("default max_events holds at mu_a/mu_t = ln(N)/max_events:", event_limit_holds_at_weakest_absorption())
