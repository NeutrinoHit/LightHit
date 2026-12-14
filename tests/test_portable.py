"""Platform-independent comparison of parameters."""
import numpy as np
import pytest

from lighthit._portable import RTOL, fingerprint, same_values


def test_fingerprint_depends_on_values_not_on_key_order():
    assert fingerprint({"a": 1, "b": [2.0, 3.0]}) == fingerprint({"b": [2.0, 3.0], "a": 1})
    assert fingerprint({"a": 1}) != fingerprint({"a": 1.0000001})


def test_numbers_agree_within_the_tolerance_of_their_scale():
    table = {"n": np.array([1.34, 1.35, 0.0]), "band": {"lambda": [400.0, 500.0]}, "kind": "bgvd"}
    # a zero element may differ by RTOL times the largest element of its leaf
    near = {"n": table["n"] + 0.5 * RTOL * 1.35, "band": {"lambda": [400.0, 500.0]}, "kind": "bgvd"}
    assert same_values(near, table)
    far = {"n": table["n"] * (1 + 10 * RTOL), "band": table["band"], "kind": "bgvd"}
    assert not same_values(far, table)
    assert not same_values(dict(table, kind="other"), table)
    assert not same_values({"n": table["n"]}, table)



def test_nan_equals_nan():
    assert same_values({"x": [np.nan, 1.0]}, {"x": [np.nan, 1.0]})


def test_nan_and_infinity_do_not_change_the_tolerance_of_the_other_elements():
    # the scale S is the largest finite |y|: a NaN would make every tolerance
    # NaN (only exact equality passes), an infinity would make it infinite
    assert same_values({"x": [np.nan, 1.0 + 1e-12]}, {"x": [np.nan, 1.0]})
    assert same_values({"x": [np.nan, 1.0, 1e-20]}, {"x": [np.nan, 1.0, 0.0]})
    assert not same_values({"x": [np.inf, 1.0]}, {"x": [np.inf, 2.0]})
    assert same_values({"x": [np.inf, 1.0 + 1e-12]}, {"x": [np.inf, 1.0]})
