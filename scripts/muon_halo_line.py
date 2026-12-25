r"""The halo of delta electrons as one line, against order 1 of every step.

Why
---
The muon route computes order 1 of the electromagnetic families below
``first_halo_GeV`` = 1 GeV as light of one line along the muon
(:mod:`lighthit.muon.halo_line`). This script measures what the approximation
costs on whole events and what it saves.

Method
------
1. Geant4 (``lighthit-g4``) makes the muons of :data:`MUONS` in one cluster of
   :func:`lighthit.baikal_model`.
2. Every muon goes through :class:`lighthit.muon.MuonTransport` with
   ``first_halo_GeV`` = 0 (order 1 of every step, the reference) and 1. The
   first call compiles the routines and is not timed.
3. Over the OMs with a reference charge :math:`Q_j` above ``SMALLEST_CHARGE_PE``:
   the median and the largest :math:`|Q'_j/Q_j - 1|` and the largest
   :math:`|Q'_j - Q_j|/\sqrt{Q_j}`, the shift in units of the Poisson error.
   Over all OMs and time bins of 5 ns :math:`2\ln L = 2\sum_{jb} [q'_{jb} - q_{jb} + q_{jb}\ln(q_{jb}/q'_{jb})]`,
   the likelihood ratio of a measurement equal to the reference; bins that are not
   positive in both answers are left out.

Usage::

    LIGHTHIT_DATA=... NUMBA_NUM_THREADS=6 python scripts/muon_halo_line.py [0 1 2 3]

The numbers choose the muons of :data:`MUONS`; without them all four run, about
ten minutes.
"""
from dataclasses import dataclass, replace
import os
import sys
from time import perf_counter, process_time

import numpy as np

import lighthit as lh
from lighthit.muon import MuonTransport
from lighthit.muon.api import route_config

#: OMs with less light are left out of the relative errors, pe.
SMALLEST_CHARGE_PE = 0.1
#: Path of the muon before the height of the centre of the cluster, m.
UPSTREAM_M = 250.0
SEED = 3


@dataclass(frozen=True)
class Muon:
    """One muon: its energy, the point of its track at the height of the centre, its direction."""
    label: str
    energy_GeV: float
    point_m: tuple[float, float, float]
    direction: tuple[float, float, float]


#: The central string of the cluster stands at x = y = 0.
MUONS = (
    Muon("100 GeV, 5 m from a string", 100.0, (5.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    Muon("1 TeV, 1.5 m from a string", 1000.0, (1.5, 0.0, 0.0), (0.0, 0.0, 1.0)),
    Muon("100 GeV, 20 m from a string", 100.0, (20.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    Muon("100 GeV, inclined", 100.0, (15.0, 0.0, 0.0), (0.30, -0.20, 0.93)),
)


def muon_sources(muons: tuple[Muon, ...]) -> list:
    """The muon component of every event (step 1)."""
    from lighthit_g4 import Config, Primary, Simulation
    simulation = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
    sources = []
    for muon in muons:
        direction = np.array(muon.direction) / np.linalg.norm(muon.direction)
        start_m = np.array(muon.point_m) - UPSTREAM_M * direction
        event = simulation.run([Primary(13, muon.energy_GeV, tuple(start_m), tuple(direction))],
                               seed=SEED, particles="all")
        sources.append(lh.Detector.components(event)[0])
    return sources


def timed(route: MuonTransport, part) -> tuple:
    """The response and the wall and processor time, s."""
    wall, processor = perf_counter(), process_time()
    response = route(part.source, part.ancestry, primary_uid=part.primary_uid)
    return response, perf_counter() - wall, process_time() - processor


def main() -> None:
    muons = tuple(MUONS[int(number)] for number in sys.argv[1:]) or MUONS
    sources = muon_sources(muons)
    kernel = lh.Detector(lh.baikal_model(), data=os.environ["LIGHTHIT_DATA"]).transport().kernel
    every_step = MuonTransport(kernel, config=replace(route_config(), first_halo_GeV=0.0))
    one_line = MuonTransport(kernel)
    for route in (every_step, one_line):
        timed(route, sources[0])
    for muon, part in zip(muons, sources):
        reference, reference_s, reference_cpu_s = timed(every_step, part)
        line, line_s, line_cpu_s = timed(one_line, part)
        reference_pe, line_pe = reference.charge_pe, line.charge_pe
        bright = reference_pe > SMALLEST_CHARGE_PE
        error = np.abs(line_pe[bright] / reference_pe[bright] - 1)
        sigma = np.abs(line_pe - reference_pe)[bright] / np.sqrt(reference_pe[bright])
        lit = (reference.bins_pe > 0) & (line.bins_pe > 0)
        old, new = reference.bins_pe[lit], line.bins_pe[lit]
        likelihood = 2 * np.sum(new - old + old * np.log(old / new))
        print(f"{muon.label}: wall {reference_s:.0f} -> {line_s:.0f} s, CPU {reference_cpu_s:.0f} -> {line_cpu_s:.0f} s, "
              f"{bright.sum()} OMs, total {reference_pe.sum():.4g} pe, {100 * (line_pe.sum() / reference_pe.sum() - 1):+.2f} %, "
              f"OM median {100 * np.median(error):.2f} %, largest {100 * error.max():.2f} %, "
              f"over sqrt(Q) {sigma.max():.3f}, 2 ln L {likelihood:.3f}", flush=True)


if __name__ == "__main__":
    main()
