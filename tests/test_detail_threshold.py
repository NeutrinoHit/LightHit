"""KernelConfig.detail_threshold_pe: detail computed below the activity threshold."""
from types import SimpleNamespace

import numpy as np
import pytest

import lighthit as lh
from lighthit.direct_ring import example_kernel
from lighthit.transport import DetailThreshold


def test_the_route_kernel_is_lowered_and_active_is_reported_at_the_threshold():
    kernel = SimpleNamespace(config=lh.KernelConfig(threshold_pe=0.01, detail_threshold_pe=1e-3), detector=None)
    response = SimpleNamespace(charge_pe=np.array([0.02, 0.005, 0.0]),
                               active=np.array([True, True, False]), metadata={})
    detail = DetailThreshold(kernel)
    assert detail.kernel.config.threshold_pe == 1e-3 and detail.kernel.config.detail_threshold_pe is None
    inner = DetailThreshold(detail.kernel)       # a kernel that is lowered already
    assert not inner.lowered and inner.kernel is detail.kernel
    assert inner.report(response) is response and response.active.tolist() == [True, True, False]
    detail.report(response, extra=np.array([0.0, 0.006, 0.0]))
    assert response.active.tolist() == [True, True, False]   # 0.005 + 0.006 of other sources
    detail.report(response)
    assert response.active.tolist() == [True, False, False]
    assert response.metadata["threshold_pe"] == 0.01 and response.metadata["detail_threshold_pe"] == 1e-3


def test_the_given_kernel_keeps_its_settings_and_shares_its_tables():
    """Two calls at once read their own thresholds; the second call reuses what the first attached."""
    from dataclasses import replace
    kernel = example_kernel([[3.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    kernel.config = replace(kernel.config, threshold_pe=0.01, detail_threshold_pe=1e-3)
    config = kernel.config
    lowered = DetailThreshold(kernel).kernel
    assert kernel.config is config and lowered.config.threshold_pe == 1e-3
    assert lowered.directional_caches is kernel.directional_caches
    lowered.first_entry_prompt = marker = object()
    assert kernel.first_entry_prompt is None
    assert DetailThreshold(kernel).kernel.first_entry_prompt is marker
    # other settings or other OMs take a new copy
    kernel.config = replace(config, detail_threshold_pe=1e-4)
    assert DetailThreshold(kernel).kernel.config.threshold_pe == 1e-4
    kernel.detector = kernel.detector.subset([1])
    assert len(DetailThreshold(kernel).kernel.detector) == 1


def test_detail_threshold_is_inactive_without_a_lower_value():
    for value in (None, 0.01, 0.1):
        kernel = SimpleNamespace(config=lh.KernelConfig(threshold_pe=0.01, detail_threshold_pe=value))
        detail = DetailThreshold(kernel)
        assert not detail.lowered and detail.kernel is kernel
    assert not DetailThreshold(None).lowered
    with pytest.raises(ValueError, match="detail_threshold_pe"):
        lh.KernelConfig(detail_threshold_pe=-1.0)
