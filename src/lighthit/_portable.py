r"""Comparison of physics parameters that does not depend on the platform.

Why
---
A table built once (glass tables, atlases, folded packs) stores the
parameters it was built for: wavelengths, band coefficients, spectral tables.
When a route loads it, it compares them with its own. Values computed by
quadrature and interpolation agree between platforms (CPU, maths library)
only up to the last bits, so a bit-for-bit comparison would refuse a valid
table on another machine. Here the parameters are compared with a relative
tolerance; their fingerprint identifies them when they are equal bit for bit.

Notation
--------
=====================  ==================  ====================================
symbol                 name in the code    meaning
=====================  ==================  ====================================
:math:`x, y`           ``actual``,         numbers of one leaf (one key path)
                       ``expected``
:math:`\epsilon`       ``rtol``            relative tolerance
:math:`S`              ``scale``           :math:`\max|y|` over the finite y
=====================  ==================  ====================================

Method
------
1. **Fingerprint** (:func:`fingerprint`): SHA-256 of the values written as
   JSON with sorted keys and no spaces, as the tables write them.
2. **Leaves**: a nested dict is flattened into key paths ``a.b.c``.
3. **Comparison** (:func:`same_values`): the key paths must be the same;
   strings, booleans and ``None`` must be equal; numbers and arrays must
   have the same shape and satisfy, element by element,

   .. math::
       |x - y| \le \epsilon S + \epsilon |y| ,

   with NaN equal to NaN. The term :math:`\epsilon S` lets an element near
   zero differ by round-off of the largest element of its leaf. :math:`S`
   is taken over the finite elements of the leaf: a NaN would make every
   tolerance NaN, so that only exact equality passed, and an infinity
   would make it infinite, so that any values passed.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np

#: Default relative tolerance :math:`\epsilon`: far above the round-off of
#: double precision (:math:`2.2\times 10^{-16}`) and far below any change of
#: the physics parameters.
RTOL = 1e-9


def fingerprint(values: Any, *, allow_nan: bool = True) -> str:
    """SHA-256 of ``values`` written as the tables write them (step 1 of the module docstring).

    Parameters
    ----------
    values : JSON-serialisable
        The parameters.
    allow_nan : bool
        Accept NaN and infinities (written as ``NaN``, ``Infinity``).

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> fingerprint({"b": 1, "a": [0.5]}) == fingerprint({"a": [0.5], "b": 1})
    True
    """
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=allow_nan)
    return hashlib.sha256(text.encode()).hexdigest()


def _leaves(value: Any, prefix: str = "") -> Iterator[tuple[str, Any]]:
    """Pairs (key path, value) of nested dicts and lists of dicts, in sorted order (step 2)."""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _leaves(value[key], f"{prefix}{key}.")
    elif isinstance(value, (list, tuple)) and any(isinstance(item, dict) for item in value):
        for number, item in enumerate(value):
            yield from _leaves(item, f"{prefix}{number}.")
    else:
        yield prefix, value


def same_values(actual: Mapping, expected: Mapping, *, rtol: float = RTOL) -> bool:
    r"""Whether two parameter sets agree to ``rtol`` (step 3 of the module docstring).

    Parameters
    ----------
    actual, expected : dict
        Nested dicts of numbers, arrays, strings, booleans and ``None``.
    rtol : float
        :math:`\epsilon`.

    Returns
    -------
    bool
        True when the keys agree and every leaf agrees within ``rtol``.

    Example
    -------
    >>> same_values({"n": [1.0, 1e-20]}, {"n": [1.0 + 1e-12, 0.0]})
    True
    >>> same_values({"n": [1.0]}, {"n": [1.001]})
    False
    """
    actual_leaves, expected_leaves = dict(_leaves(actual)), dict(_leaves(expected))
    if actual_leaves.keys() != expected_leaves.keys():
        return False
    for key, x in actual_leaves.items():
        y = expected_leaves[key]

        # strings, booleans and None: equal
        if isinstance(x, (str, bool)) or isinstance(y, (str, bool)) or x is None or y is None:
            if x != y:
                return False
            continue

        # numbers: same shape, |x - y| <= rtol S + rtol |y|, S over the finite y
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape:
            return False
        scale = float(np.max(np.abs(y), initial=0.0, where=np.isfinite(y)))
        if not np.allclose(x, y, rtol=rtol, atol=rtol * scale, equal_nan=True):
            return False
    return True
