"""Time the three compiled kernels of :mod:`lighthit.ballistic_fast`.

Synthetic elements, seed 3: 20000 starts uniform in a 6 m cube, isotropic
directions, lengths 0.1 mm to 2 cm, 0.1 to 50 photons, emission over 0 to
0.1 ns, cone cosines 0.73 to 0.75; 400 receivers uniform in a 20 m cube with
isotropic looks; extinction 0.05 /m, light speed 0.22 m/ns; 105 bins of 1 ns
from -5 ns. The inputs only exercise the loops: every element meets every
receiver once, as in a route call.

* ``charge``: :func:`vectorised_ballistic_fast`;
* ``bins``: :func:`vectorised_ballistic_bins_fast`;
* ``directional``: :func:`ballistic_directional_fast` with the acceptance
  polynomial (1, 0.3, 0.1).

Each the median of 5 calls after one call that compiles, and the SHA-1 of the
output bytes (equal digests: equal results).

Usage::

    NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/time_ballistic_fast.py
"""
from __future__ import annotations

import hashlib
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from lighthit.ballistic_fast import (ballistic_directional_fast, vectorised_ballistic_bins_fast,
                                     vectorised_ballistic_fast)


def main() -> None:
    rng = np.random.default_rng(3)
    n, r = 20000, 400
    direction = rng.normal(size=(n, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    elements = SimpleNamespace(start_m=rng.uniform(-3, 3, size=(n, 3)), direction=direction,
                               length_m=rng.uniform(1e-4, 0.02, n), photons=rng.uniform(0.1, 50, n),
                               start_ns=np.zeros(n), end_ns=rng.uniform(0, 0.1, n))
    cone = 0.74 + rng.uniform(-0.01, 0.01, n)
    receivers = rng.uniform(-10, 10, size=(r, 3))
    looks = rng.normal(size=(r, 3))
    looks /= np.linalg.norm(looks, axis=1, keepdims=True)
    medium = SimpleNamespace(extinction_per_m=0.05, speed_m_per_ns=0.22)
    edges = np.linspace(-5, 100, 106)
    calls = {
        "charge": lambda: vectorised_ballistic_fast(elements, receivers, medium, cone),
        "bins": lambda: vectorised_ballistic_bins_fast(elements, receivers, medium, cone, np.zeros(r), edges),
        "directional": lambda: ballistic_directional_fast(
            elements, receivers, looks, medium, cone, np.array([1.0, 0.3, 0.1]),
            time_origin_ns=np.zeros(r), relative_edges_ns=edges),
    }
    for name, call in calls.items():
        call()
        times = []
        for _ in range(5):
            start = perf_counter()
            out = call()
            times.append(perf_counter() - start)
        arrays = out if isinstance(out, tuple) else (out,)
        digest = hashlib.sha1(b"".join(np.asarray(a).tobytes() for a in arrays if a is not None)).hexdigest()
        print(f"{name}: median {np.median(times) * 1e3:.2f} ms, sha1 {digest[:12]}")


if __name__ == "__main__":
    main()
