"""Time the compiled many-pair queries of the primary-muon atlases on the data bundle.

* ``first_bracket``: ``TrackFirstAtlasStore.query_many`` of 2,000 pairs at
  distances 10-12 m (one radial bracket of the order-1 atlas), random looks,
  pieces of 0.2-2 times the distance inside the cells, 100 bins of 1 ns;
* ``ge2_bracket``: ``DiskTrackGe2Atlas.segment_many`` of 2,000 pairs at
  distances 10-12 m, pieces of 5 m around the closest approach;
* ``charge_pairs``: ``DiskTrackGe2Atlas.segment_charge_many`` of the same
  pairs (the compiled ``charge_pairs`` and ``_charge_prefix_at``);
* ``cone_many_looks``: the point response of ``cone_point_evaluator`` with
  ``backend='fused-looks'`` at the ten basis looks and 1,000 points
  :math:`u` from -50 to 50 m at 10 m, on ``uniform_ge2_bundle`` with two
  wavelength nodes, 64 frequencies and degrees 2 and 3 (synthetic: the
  pack of the bundle is not part of the data);

each the best mean of 5 repeats of 5 calls, after one call that compiles and
reads the rows. The pairs are drawn with seed 1.

Usage::

    NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py
"""
from __future__ import annotations

import os
import timeit
from pathlib import Path

import numpy as np

from lighthit.muon.track_first_atlas import TrackFirstAtlasStore
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
from lighthit.muon.track_ge2_primitive import cone_point_evaluator, orientation_basis_looks, uniform_ge2_bundle

PAIRS = 2000
REPEATS, CALLS = 5, 5


def best_ms(call) -> float:
    """Best mean time of one call over the repeats, ms."""
    call()
    return 1e3 * min(timeit.repeat(call, repeat=REPEATS, number=CALLS)) / CALLS


def main() -> None:
    tables = Path(os.environ["LIGHTHIT_DATA"]) / "tables" / "muon"
    rng = np.random.default_rng(1)
    rho = rng.uniform(10.0, 12.0, PAIRS)
    look = rng.normal(size=(PAIRS, 3))
    look /= np.linalg.norm(look, axis=1)[:, None]

    first = TrackFirstAtlasStore(tables / "q1-atlas")
    high = rho * rng.uniform(-1.0, 3.0, PAIRS)
    low = high - rho * rng.uniform(0.2, 2.0, PAIRS)
    edges = np.arange(0.0, 101.0, 1.0)
    shift = rng.uniform(-5.0, 5.0, PAIRS)
    first_ms = best_ms(lambda: first.query_many(rho_m=rho, orientation=look, u_low_m=low, u_high_m=high,
                                                edges_ns=edges, shift_ns=shift))
    accepted = int(first.query_many(rho_m=rho, orientation=look, u_low_m=low, u_high_m=high,
                                    edges_ns=edges, shift_ns=shift).ok.sum())
    print(f"first_bracket: {first_ms:.2f} ms for {PAIRS} pairs ({accepted} accepted)")

    ge2 = DiskTrackGe2Atlas(tables / "ge2-atlas")
    start = rng.uniform(0.0, 5.0, PAIRS)
    ge2_ms = best_ms(lambda: ge2.segment_many(impact_m=rho, look=look, u_start_m=start, u_end_m=start - 5.0))
    print(f"ge2_bracket: {ge2_ms:.2f} ms for {PAIRS} pairs")
    charge_ms = best_ms(lambda: ge2.segment_charge_many(impact_m=rho, look=look, u_start_m=start,
                                                        u_end_m=start - 5.0))
    print(f"charge_pairs: {charge_ms:.2f} ms for {PAIRS} pairs")

    bundle = uniform_ge2_bundle(absorption_per_m=np.array([0.05, 0.03]), speed_m_per_ns=np.array([0.22, 0.225]),
                                omega_per_ns=np.linspace(0.0, 1.2, 64))
    evaluate = cone_point_evaluator(bundle, impact_m=10.0, look=orientation_basis_looks(),
                                    alpha=np.array([4.0, 2.0, 0.3, -0.04]), wavelength_nm=[400.0, 500.0],
                                    wavelength_weight_nm=[100.0, 100.0], phase_index=[1.35, 1.33],
                                    efficiency=[0.2, 0.1], backend="fused-looks")
    points = np.linspace(-50.0, 50.0, 1000)
    cone_ms = best_ms(lambda: evaluate(points))
    print(f"cone_many_looks: {cone_ms:.2f} ms for {len(points)} points and 10 looks")


if __name__ == "__main__":
    main()
