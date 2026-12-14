"""Saved prompt responses keep their own schema keys whatever metadata the caller adds."""
import numpy as np
import pytest

from lighthit.direct_ring import example_kernel
from lighthit.prompt_response import PromptTransportResponse


def response(metadata):
    detector = example_kernel([[3.0, 0.0, 0.0]]).detector
    return detector, PromptTransportResponse(
        detector=detector, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
        charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
        active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata=metadata)


@pytest.mark.parametrize("key, value", [("schema", "caller"), ("method", "caller"),
                                        ("order_ge2", "caller"), ("computed_orders", [0])])
def test_caller_metadata_cannot_replace_a_schema_key(tmp_path, key, value):
    _, result = response({key: value})
    with pytest.raises(ValueError, match=key):
        result.save(tmp_path / "prompt.npz")


def test_caller_metadata_equal_to_a_schema_key_round_trips(tmp_path):
    detector, result = response({"order_ge2": PromptTransportResponse.ORDER_GE2,
                                 "computed_orders": [0, 1], "note": "kept"})
    loaded = PromptTransportResponse.load(result.save(tmp_path / "prompt.npz"), detector)
    assert loaded.method == "prompt"
    assert loaded.metadata == {"note": "kept"}
