"""The bound of the primary against the direct order 1 on the OMs the muon route integrates directly.

    LIGHTHIT_DATA=<glass bundle> PYTHONPATH=src:<lighthit-g4>/src:<lighthit-g4>/.work/pydeps \
        python scripts/check_primary_bounds.py [ENERGY_GEV] [BEFORE_M] [SEED]
    LIGHTHIT_DATA=<glass bundle> PYTHONPATH=src \
        python scripts/check_primary_bounds.py --stored MUON.pkl [PRIMARY_UID]

A Geant4 muon (``lighthit-g4``, ``Config(seed=1)``, run seed ``SEED``)
flies along (0.3, -0.2, 0.93), starts ``BEFORE_M`` before the first cluster of the
glass bundle and passes 15 m from its centre (the geometry of
``scripts/route_speed/muon_stream.py``); the defaults, 300 GeV, 50 m and 41,
are the muon of the golden case ``muon-300GeV``. With ``--stored`` the muon
is read from a pickle with ``steps`` (the fields of
:class:`lighthit.sources.SpectralLightElements`) and ``ancestry``, as the
golden inputs keep the 1 TeV muon of the data bundle (primary uid 0). The
muon route runs once;
every call of :func:`lighthit.muon.track_first_bounds.combined_first_scattering_segment_bounds`
is recorded. On every OM where pieces are sent to the direct integral
(their bounds sum above ``tail_budget_pe``), every piece gets its own direct
order 1 (:func:`lighthit.muon.muon_integral.order1_integrals`), and the
script prints

* the pairs (OM, piece) sent and the smallest ratio bound/charge;
* the time of the direct integral of the pieces the bounds send, and of the
  pieces exact charges would send under the same budget: their difference is
  the time the looseness of the bound costs.

Exit status 1 if a bound is below its charge.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "experiments")]

#: Direction of the muon and its distance from the centre of the first cluster, m
#: (``scripts/route_speed/muon_stream.py``).
DIRECTION = np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93])
PASSING_M = 15.0


class BoundCheck(NamedTuple):
    """Bounds and direct charges of the pieces the route sends to the direct integral.

    Attributes
    ----------
    oms : list of int
        OMs with pieces sent.
    bound_pe, charge_pe : (P,) arrays
        Bound and direct order 1 of every sent (OM, piece) pair, pe.
    sent_seconds, exact_seconds : float
        Direct integral of the pieces the bounds send, and of those exact
        charges would send, s.
    """
    oms: list
    bound_pe: np.ndarray
    charge_pe: np.ndarray
    sent_seconds: float
    exact_seconds: float


def kept_by_budget(values: np.ndarray, budget_pe: float) -> np.ndarray:
    """Pieces not left out: the weakest are left out while their sum stays within the budget."""
    ranked = np.argsort(values)
    omit = np.zeros(len(values), bool)
    omit[ranked[np.cumsum(values[ranked]) <= budget_pe]] = True
    return ~omit


def check_bounds(route, source, ancestry, *, primary_uid: int, budget_pe: float = 1e-6) -> BoundCheck:
    """Run the route once, recording its bounds, then integrate every sent piece directly.

    Parameters
    ----------
    route : lighthit.MuonTransport
    source, ancestry, primary_uid
        As ``route(source, ancestry, primary_uid=...)``.
    budget_pe : float
        ``tail_budget_pe`` of the route.

    Returns
    -------
    BoundCheck
    """
    from lighthit.muon import universal_primary
    from lighthit.muon.muon_integral import order1_integrals
    from lighthit.prompt import PromptConfig

    calls = []
    bound_function = universal_primary.combined_first_scattering_segment_bounds

    def recording(kernel, partial, receiver_m, **options):
        result = bound_function(kernel, partial, receiver_m, **options)
        calls.append((kernel, partial, np.asarray(receiver_m, float), options, result.bounds_pe))
        return result

    universal_primary.combined_first_scattering_segment_bounds = recording
    try:
        route(source, ancestry, primary_uid=primary_uid)
    finally:
        universal_primary.combined_first_scattering_segment_bounds = bound_function

    config = PromptConfig(element_method="segment", screen=False)
    oms, bounds, charges = [], [], []
    sent_seconds = exact_seconds = 0.
    for kernel, partial, receiver_m, options, bound_pe in calls:
        sent = kept_by_budget(bound_pe, budget_pe)
        if not sent.any():
            continue
        om = int(np.flatnonzero(np.all(kernel.detector.positions_m == receiver_m, axis=1))[0])
        single = universal_primary.subset_kernel(kernel, [om])
        pieces = np.flatnonzero(sent)
        charge = np.array([order1_integrals(single, partial.subset(np.arange(len(partial)) == k),
                                            time_origin_ns=np.zeros(1), config=config).charge_pe[0]
                           for k in pieces])
        started = perf_counter()
        order1_integrals(single, partial.subset(sent), time_origin_ns=np.zeros(1), config=config)
        sent_seconds += perf_counter() - started
        exact = np.zeros(len(partial))
        exact[pieces] = charge
        exact_sent = kept_by_budget(exact, budget_pe)
        if exact_sent.any():
            started = perf_counter()
            order1_integrals(single, partial.subset(exact_sent), time_origin_ns=np.zeros(1), config=config)
            exact_seconds += perf_counter() - started
        oms.append(om)
        bounds.append(bound_pe[pieces])
        charges.append(charge)
    return BoundCheck(oms=oms, bound_pe=np.concatenate(bounds) if bounds else np.zeros(0),
                      charge_pe=np.concatenate(charges) if charges else np.zeros(0),
                      sent_seconds=sent_seconds, exact_seconds=exact_seconds)


def golden_like_muon(energy_gev: float, before_m: float, seed: int):
    """The route, the muon steps and their ancestry for the geometry of the module docstring."""
    import lighthit as lh
    from harness.context import Context
    from lighthit.geometry import identifier
    from lighthit.sources import G4Shower
    from lighthit.streamed import particle_ancestry
    from lighthit_g4 import Config, Primary, Simulation

    kernel = Context().kernel()
    cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
    centre = kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0)
    side = np.cross(DIRECTION, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    vertex = centre + PASSING_M * side - before_m * DIRECTION
    simulation = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0, water_height_m=1400.0, seed=1))
    event = simulation.run([Primary(13, energy_gev, tuple(vertex), tuple(DIRECTION))], seed=seed)
    steps = replace(G4Shower.from_rows(np.asarray(event.tracks)).elements, cone_model="spectral",
                    direction_kappa=None)
    ancestry = particle_ancestry(np.asarray(event.particles), steps.uid, 1)
    muon = ancestry["element_family"] >= 0
    source = steps if np.all(muon) else steps.subset(muon)
    ancestry = dict(ancestry, element_family=ancestry["element_family"][muon])
    return lh.MuonTransport(kernel), source, ancestry


def stored_muon(path: Path):
    """The route, the muon steps and their ancestry from a pickle (module docstring)."""
    import pickle
    import lighthit as lh
    from harness.context import Context
    with open(path, "rb") as stream:
        stored = pickle.load(stream)
    return lh.MuonTransport(Context().kernel()), lh.SpectralLightElements(**stored["steps"]), stored["ancestry"]


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--stored":
        route, source, ancestry = stored_muon(Path(sys.argv[2]))
        primary_uid = int(sys.argv[3]) if len(sys.argv) > 3 else 0
        name = Path(sys.argv[2]).stem
    else:
        energy_gev = float(sys.argv[1]) if len(sys.argv) > 1 else 300.0
        before_m = float(sys.argv[2]) if len(sys.argv) > 2 else 50.0
        seed = int(sys.argv[3]) if len(sys.argv) > 3 else 41
        route, source, ancestry = golden_like_muon(energy_gev, before_m, seed)
        primary_uid = 1
        name = f"muon {energy_gev:g} GeV from {before_m:g} m, seed {seed}"
    check = check_bounds(route, source, ancestry, primary_uid=primary_uid)
    ratio = check.bound_pe / np.maximum(check.charge_pe, np.finfo(float).tiny)
    print(f"{name}: {len(check.oms)} OMs, {len(check.bound_pe)} (OM, piece) pairs sent to the direct integral")
    if len(ratio):
        print(f"bound/charge: min {ratio.min():.3g}, median {np.median(ratio):.3g}; "
              f"all bounds >= charges: {bool(np.all(check.bound_pe >= check.charge_pe))}")
    print(f"direct integral: {check.sent_seconds:.2f} s for the pieces the bounds send, "
          f"{check.exact_seconds:.2f} s for those exact charges would send")
    return 0 if np.all(check.bound_pe >= check.charge_pe) else 1


if __name__ == "__main__":
    sys.exit(main())
