r"""Grouped order 1 of Geant4 showers with the default and with coarser pencils against the glass reference.

Why
---
The grouped algorithm sums the steps into pencils, and their size sets its
error (``scripts/prompt_algorithms.py`` for electrons of 10 MeV to 1 GeV).
This script measures it on the showers of the shower route, Geant4 electrons
of 10 and 100 GeV, for the defaults of :class:`lighthit.prompt.PromptConfig`
and for pencils four times coarser (:data:`prompt_algorithms.COARSE_PENCILS`).

Method
------
1. **Showers**: the electrons of ``scripts/prompt_screen.py``
   (:data:`prompt_screen.ELECTRONS`, 10 m beside the centre of cluster 0),
   read from their stored Geant4 rows (``--events``: ``g4-electron-10GeV.pkl``
   and ``g4-electron-100GeV.pkl``) or simulated again; the cone frozen at
   the reference index; the :data:`SHOWER_OMS` OMs nearest to the steps
   (:func:`shower_oms`).
2. **Reference**: :func:`prompt_algorithms.reference_of` (the order-1 light
   that first enters the glass, adaptive rules) on every emitting step, at
   its middle, with the tolerance :data:`SHOWER_TOLERANCE`, on the OMs of
   step 1 (at 100 GeV those of :data:`LIT_ONLY`). Merged steps (:func:`merge_steps`: the steps in
   one cube of :data:`MERGE_CELL_M` and one direction pixel and cone-angle
   bin of :data:`MERGE_PIXEL_RAD` become one point emitter at their
   photon-weighted mean position, direction and cone angle) do not serve as
   a reference: on the 10 GeV shower they lose 15 % of the order 1, twice as
   coarse 35 %, so the error is far from second order. The merges stay in
   the script with that measurement.
3. **Algorithms**: the order 1 of the OMs with ``element_method="grouped"``
   and no screen through step 5 of :func:`lighthit.prompt.transport_prompt`
   (:func:`prompt_algorithms.order1_charge`): the defaults, the order-1
   settings of the shower route (``ShowerConfig().prompt``) and the defaults
   with :data:`prompt_algorithms.COARSE_PENCILS`; ``bias`` is
   :math:`\sum_j q_j/\sum_j q_{ref,j} - 1`, ``max OM`` the largest
   :math:`|q_j/q_{ref,j} - 1|` over the OMs with :math:`q_{ref,j} \ge T`
   (the threshold of the kernel), ``L1`` the charge-weighted
   :math:`\sum_j |q_j - q_{ref,j}|/\sum_j q_{ref,j}`, ``s`` the time of the
   second of two calls.
4. **Route**: :class:`lighthit.shower.ShowerTransport` on the steps with the
   spectral cone, all OMs, its screen, with ``ShowerConfig().prompt`` and
   with :data:`prompt_algorithms.COARSE_PENCILS` on it: the time of the
   second of two calls and its ``prompt_seconds``.

5. **Refinements**: the grouped algorithm with
   :data:`prompt_algorithms.COARSE_PENCILS` refined by :data:`REFINEMENTS`
   (all three settings by 2 and by 4, and each alone by 4) against the
   stored references of both showers and against the frozen-cone
   references of the electrons of :data:`prompt_algorithms.ELECTRONS`
   (tolerance :data:`SHOWER_TOLERANCE`, stored too), on the OMs of each;
   ``max OM`` over the OMs with :math:`q_{ref} \ge T`, or over all when none
   reaches it (10 and 30 MeV); and the route with the pencils refined by 2.

The references are computed in chunks of :data:`CHUNK_STEPS` emitters and
stored under ``--cache``; a run stops after :data:`RUN_BUDGET_S` and the next
run with the same arguments continues from the stored chunks.

Usage::

    LIGHTHIT_DATA=... PYTHONPATH=src:scripts:<lighthit-g4>/src \
        python scripts/prompt_shower_pencils.py --events DIR reference --energy 10 --merge none
    ... reference --energy {10,100} --merge {none,fine,coarse}
    ... tolerance          # SHOWER_TOLERANCE against prompt_algorithms.RELATIVE_TOLERANCE
    ... algorithms         # sections 3 and 4 against the stored references
    ... refinements        # section 5 (needs --events)

Output
------
The names follow the settings of the present defaults. "Shower route" and "its
pencils" are the settings the route had then: 0.5 m, 32 pixels and 96 azimuths in
the units of single bands, 96 pixels and 192 azimuths in the fused unit.

2026-12-13, ``NUMBA_NUM_THREADS=4`` under ``nice`` on a machine shared with
other runs. The 100 GeV reference took 7824 s for the five OMs not stored
before (four runs); 2 of its 7 OMs came from an earlier run on every third
of the 10 nearest OMs. The 10 GeV references and ``tolerance`` ran before
the references were stored per OM and print their time::

    $ ... reference --energy 10 --merge {coarse,fine,none}
    10 GeV electron, merge coarse: 908 emitters, 10 OMs at 9.9-50.0 m
      reference 1.285250e+00 pe in 97 s, 0 unconverged intervals
    10 GeV electron, merge fine: 3976 emitters, 10 OMs at 9.9-50.0 m
      reference 1.682932e+00 pe in 508 s, 0 unconverged intervals
    10 GeV electron, merge none: 9712 emitters, 10 OMs at 9.9-50.0 m
      reference 1.979338e+00 pe in 1201 s, 0 unconverged intervals
    $ ... tolerance
    10 GeV electron, coarse merge, tolerance 0.001: 1.285250e+00 pe in 97 s, 0 unconverged intervals
    10 GeV electron, coarse merge, tolerance 1e-05: 1.285252e+00 pe in 919 s, 0 unconverged intervals
    tolerance 0.001 against 1e-05: sum -9.8e-07, largest OM 1.9e-06
    $ ... reference --energy 100 --merge none   (four runs, the last line of the fourth)
    100 GeV electron, merge none: 97187 emitters, 7 OMs at 9.7-48.5 m
      reference 1.632626e+01 pe; OMs computed in this run: 7824 s, 0 unconverged intervals
    $ ... algorithms
    10 GeV electron, frozen cone: 10 OMs at 9.9-50.0 m, reference (none merge) 1.979338e+00 pe,
      4 OMs with q_ref >= T = 0.01 pe
      reference, fine merge, against none: sum -1.50e-01, largest OM 1.68e-01
      reference, coarse merge, against none: sum -3.51e-01, largest OM 3.98e-01
      grouped, coarse pencils bias +1.62e-02  max OM 1.74e-02 at 38.9 m  L1 1.64e-02     0.06 s
      grouped, shower route   bias +2.58e-02  max OM 2.64e-02 at 11.4 m  L1 2.60e-02     0.06 s
      grouped                 bias -2.53e-03  max OM 2.60e-03 at 11.4 m  L1 2.56e-03     0.67 s
      route, its pencils: 1.03 s, prompt 0.70 s, 11 OMs >= T
      route, default pencils: 1.46 s, prompt 1.14 s, 11 OMs >= T
    100 GeV electron, frozen cone: 7 OMs at 9.7-48.5 m, reference (none merge) 1.632626e+01 pe,
      7 OMs with q_ref >= T = 0.01 pe
      reference, fine merge, against none: sum -1.08e-01, largest OM 1.32e-01
      reference, coarse merge, against none: sum -2.41e-01, largest OM 2.51e-01
      grouped, coarse pencils bias +1.03e-02  max OM 4.90e-02 at 47.9 m  L1 1.03e-02     0.20 s
      grouped, shower route   bias +2.01e-02  max OM 5.68e-02 at 47.9 m  L1 2.01e-02     0.21 s
      grouped                 bias -3.04e-03  max OM 3.37e-03 at 10.2 m  L1 3.05e-03     3.52 s
      route, its pencils: 6.17 s, prompt 4.28 s, 37 OMs >= T
      route, default pencils: 12.06 s, prompt 10.20 s, 37 OMs >= T

Section 5, 2026-12-13, ``refinements`` on 4 threads under ``nice``::

    10 MeV electron: reference 8.135733e-04 pe in 11 s, 0 unconverged intervals
    30 MeV electron: reference 3.010416e-03 pe in 11 s, 0 unconverged intervals
    100 MeV electron: reference 1.847669e-02 pe in 18 s, 0 unconverged intervals
    300 MeV electron: reference 1.055044e-01 pe in 60 s, 0 unconverged intervals
    1000 MeV electron: reference 1.691809e-01 pe in 185 s, 0 unconverged intervals
    source    pencils           bias    max OM       s
    10 GeV    coarse       +1.62e-02  1.74e-02    0.06
    10 GeV    x2           -5.59e-03  6.46e-03    0.21
    10 GeV    cell x4      +5.65e-03  4.00e-02    0.14
    10 GeV    pixel x4     -2.29e-03  3.13e-03    0.20
    10 GeV    ring x4      +8.50e-03  2.46e-02    0.08
    10 GeV    x4           -2.53e-03  2.60e-03    0.67
    100 GeV   coarse       +1.03e-02  4.90e-02    0.20
    100 GeV   x2           -4.25e-03  5.88e-03    0.73
    100 GeV   cell x4      +3.17e-03  2.31e-02    0.53
    100 GeV   pixel x4     -2.79e-03  5.29e-03    0.69
    100 GeV   ring x4      +4.84e-03  3.94e-02    0.35
    100 GeV   x4           -3.04e-03  3.37e-03    3.52
    10 MeV    coarse       -7.29e-03  3.08e-01    0.01
    10 MeV    x2           -1.51e-03  8.45e-02    0.01
    10 MeV    cell x4      -7.29e-03  3.08e-01    0.00
    10 MeV    pixel x4     -1.34e-02  2.02e-01    0.01
    10 MeV    ring x4      -1.03e-02  1.22e-01    0.01
    10 MeV    x4           +2.86e-03  1.01e-01    0.01
    30 MeV    coarse       -2.13e-02  1.38e-01    0.01
    30 MeV    x2           -5.79e-03  1.30e-01    0.01
    30 MeV    cell x4      -2.13e-02  1.38e-01    0.01
    30 MeV    pixel x4     -2.05e-02  1.37e-01    0.01
    30 MeV    ring x4      +3.33e-02  5.11e-01    0.01
    30 MeV    x4           -1.79e-03  1.61e-02    0.01
    100 MeV   coarse       -1.26e-02  3.23e-03    0.01
    100 MeV   x2           -4.41e-03  2.97e-03    0.02
    100 MeV   cell x4      -1.19e-02  3.02e-03    0.01
    100 MeV   pixel x4     -8.47e-03  5.76e-03    0.01
    100 MeV   ring x4      -7.81e-03  1.88e-03    0.01
    100 MeV   x4           +8.08e-04  3.01e-04    0.03
    300 MeV   coarse       -5.91e-03  4.05e-03    0.02
    300 MeV   x2           +3.56e-05  1.85e-03    0.09
    300 MeV   cell x4      -8.67e-03  5.78e-03    0.02
    300 MeV   pixel x4     -5.42e-03  5.04e-03    0.03
    300 MeV   ring x4      -4.44e-03  9.16e-04    0.02
    300 MeV   x4           -2.13e-03  2.47e-03    0.07
    1000 MeV  coarse       +4.36e-03  2.84e-02    0.04
    1000 MeV  x2           -5.54e-03  6.69e-03    0.08
    1000 MeV  cell x4      -1.08e-02  1.44e-02    0.06
    1000 MeV  pixel x4     +7.26e-04  1.47e-02    0.08
    1000 MeV  ring x4      -3.45e-03  3.71e-02    0.04
    1000 MeV  x4           -1.85e-03  3.45e-03    0.18
    10 GeV route, its pencils: 1.09 s, prompt 0.77 s
    10 GeV route, x2 pencils: 1.18 s, prompt 0.86 s
    100 GeV route, its pencils: 6.15 s, prompt 4.29 s
    100 GeV route, x2 pencils: 8.12 s, prompt 6.25 s
"""
from __future__ import annotations

import argparse
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

import lighthit as lh
from lighthit.prompt import PromptConfig
from lighthit.shower import ShowerTransport
from lighthit.shower.api import ShowerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompt_algorithms as algorithms  # noqa: E402
from prompt_screen import ELECTRONS, electrons, route_kernel  # noqa: E402

#: OMs nearest to the steps (step 1): the reference takes about 0.23 s per
#: step for 20 OMs on 4 threads, 10 OMs keep the 9712 steps of the 10 GeV
#: shower at 20 min.
SHOWER_OMS = 10
#: Energies (GeV) whose reference covers only the OMs of the
#: :data:`SHOWER_OMS` whose grouped order 1 reaches the threshold
#: (:func:`shower_oms`): the 97,187 steps of the 100 GeV shower take about
#: 1200 s per OM on 4 threads, all 10 OMs 3.3 h.
LIT_ONLY = (100.0,)
#: Relative tolerance of the adaptive rules of the reference on the showers;
#: ``tolerance`` prints its change against
#: :data:`prompt_algorithms.RELATIVE_TOLERANCE`.
SHOWER_TOLERANCE = 1e-3
#: Cube of the merge, m, and the width of its direction pixels and
#: cone-angle bins, rad (:func:`merge_steps`); the merge error is printed
#: against the unmerged steps (10 GeV) and against the merge twice as coarse.
MERGE_CELL_M = 0.5
MERGE_PIXEL_RAD = 0.2
#: Emitters per stored chunk of a reference; it sets how often the partial
#: sums are stored, the sums do not depend on it.
CHUNK_STEPS = 256
#: A run of the reference stops after this many seconds, to stay under
#: 45 min with the last chunk.
RUN_BUDGET_S = 2400.0
#: Refinements of the pencils of section 5: name, factor and the settings
#: refined (:func:`refinements`); "x4" gives the defaults of :class:`lighthit.prompt.PromptConfig`.
REFINEMENTS = (("coarse", 1, ()), ("x2", 2, ("cell_m", "pixel_face", "ring_nodes")),
               ("cell x4", 4, ("cell_m",)), ("pixel x4", 4, ("pixel_face",)), ("ring x4", 4, ("ring_nodes",)),
               ("x4", 4, ("cell_m", "pixel_face", "ring_nodes")))
#: The merges of :func:`merge_steps`: none, :data:`MERGE_CELL_M` and
#: :data:`MERGE_PIXEL_RAD`, and twice as coarse.
MERGES = {"none": None, "fine": (MERGE_CELL_M, MERGE_PIXEL_RAD), "coarse": (2 * MERGE_CELL_M, 2 * MERGE_PIXEL_RAD)}


def merge_steps(position_m: np.ndarray, direction: np.ndarray, cone_cosine: np.ndarray, photons: np.ndarray, *,
                cell_m: float, pixel_rad: float) -> tuple:
    r"""Merge point emitters that share a cube, a direction pixel and a cone-angle bin (step 2).

    The direction pixel is a cell of :math:`(\arctan(d_u/|d_a|),
    \arctan(d_v/|d_a|))` on the face of the cube of directions with the
    largest :math:`|d_a|`, of width ``pixel_rad``; the cone angle
    :math:`\theta_c = \arccos(\cos\theta_c)` is binned by ``pixel_rad``.
    With the photons :math:`w_i = \sum_b N_{ib}` an emitter of the group
    :math:`G` has

    .. math::
        x_G = \frac{\sum_G w_i x_i}{\sum_G w_i},\quad
        \hat d_G \propto \sum_G w_i \hat d_i,\quad
        \theta_{c,G} = \frac{\sum_G w_i \theta_{c,i}}{\sum_G w_i},\quad
        N_{Gb} = \sum_G N_{ib}.

    Returns position (G, 3), direction (G, 3), cone cosine (G, 1) and
    photons (G, nodes).
    """
    rows = np.arange(len(direction))
    axis = np.argmax(np.abs(direction), axis=1)
    sign = np.sign(direction[rows, axis]).astype(np.int64)
    other = np.array([[1, 2], [0, 2], [0, 1]])[axis]
    major = np.abs(direction[rows, axis])
    u = np.arctan(direction[rows, other[:, 0]] / major)
    v = np.arctan(direction[rows, other[:, 1]] / major)
    cone_angle = np.arccos(np.minimum(cone_cosine[:, 0], 1.0))
    keys = np.column_stack([np.floor(position_m / cell_m), axis, sign, np.floor(u / pixel_rad),
                            np.floor(v / pixel_rad), np.floor(cone_angle / pixel_rad)]).astype(np.int64)
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.ravel()
    count = int(group.max()) + 1
    weight = photons.sum(axis=1)
    total = np.bincount(group, weight, count)
    merged_position = np.column_stack([np.bincount(group, weight * position_m[:, k], count)
                                       for k in range(3)]) / total[:, None]
    merged_direction = np.column_stack([np.bincount(group, weight * direction[:, k], count) for k in range(3)])
    merged_direction /= np.linalg.norm(merged_direction, axis=1)[:, None]
    merged_cone = np.cos(np.bincount(group, weight * cone_angle, count) / total)[:, None]
    merged_photons = np.column_stack([np.bincount(group, photons[:, b], count) for b in range(photons.shape[1])])
    return merged_position, merged_direction, merged_cone, merged_photons


def shower(kernel: lh.TransportKernel, energy_gev: float, events: Path | None) -> lh.SpectralLightElements:
    """Spectral-cone steps of the electron of ``energy_gev`` (step 1): stored rows or a new simulation."""
    if events is not None:
        with open(events / f"g4-electron-{energy_gev:g}GeV.pkl", "rb") as stream:
            rows = pickle.load(stream)["rows"]
        return replace(lh.G4Shower.from_rows(np.asarray(rows)).elements, cone_model="spectral")
    energies = [energy for energy, _ in ELECTRONS]
    return electrons(kernel)[energies.index(energy_gev)]


def shower_oms(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, energy_gev: float) -> tuple:
    """The OMs of the reference and their distances, m (step 1).

    The :data:`SHOWER_OMS` OMs nearest to the steps; for the energies of
    :data:`LIT_ONLY` those of them whose grouped order 1 (defaults of
    :class:`lighthit.prompt.PromptConfig`, no screen) reaches the
    threshold :math:`T` of the kernel.
    """
    work, distance_m = algorithms.nearest_oms(kernel, steps)
    keep = np.sort(np.argsort(distance_m)[:SHOWER_OMS])
    work, distance_m = work[keep], distance_m[keep]
    if energy_gev in LIT_ONLY:
        charge, _ = algorithms.order1_charge(kernel, replace(steps, cone_model="frozen"),
                                             PromptConfig(element_method="grouped", screen=False), work)
        lit = charge >= kernel.config.threshold_pe
        work, distance_m = work[lit], distance_m[lit]
    return work, distance_m


def emitters_of(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, merge: str) -> tuple:
    """Point emitters of the frozen-cone steps: position, direction, cone cosine and photons (step 2)."""
    elements, photons, cone_cosine = algorithms.emitters(kernel, replace(steps, cone_model="frozen"))
    middle_m = elements.start_m + 0.5 * elements.length_m[:, None] * elements.direction
    if MERGES[merge] is None:
        return middle_m, elements.direction, cone_cosine, photons
    cell_m, pixel_rad = MERGES[merge]
    return merge_steps(middle_m, elements.direction, cone_cosine, photons, cell_m=cell_m, pixel_rad=pixel_rad)


def reference_chunks(kernel: lh.TransportKernel, emitters: tuple, work: np.ndarray, path: Path, *,
                     tolerance: float = SHOWER_TOLERANCE) -> tuple:
    """:math:`q_{ref}` of ``work`` summed over chunks of emitters, stored in ``path`` (step 2).

    Returns the charges (``None`` until every chunk is done), the
    unconverged intervals and the seconds spent in this run.
    """
    position_m, direction, cone_cosine, photons = emitters
    count = len(position_m)
    state = dict(done=0, charge=np.zeros(len(work)), unconverged=0, seconds=0.0)
    if path.exists():
        with np.load(path) as stored:
            if not np.array_equal(stored["work"], work) or int(stored["count"]) != count:
                raise SystemExit(f"{path} holds another reference")
            state = dict(done=int(stored["done"]), charge=stored["charge"], unconverged=int(stored["unconverged"]),
                         seconds=float(stored["seconds"]))
    began = perf_counter()
    while state["done"] < count and perf_counter() - began < RUN_BUDGET_S:
        part = slice(state["done"], min(count, state["done"] + CHUNK_STEPS))
        stage = perf_counter()
        charge, unconverged = algorithms.reference_of(
            kernel, position_m[part], direction[part], np.zeros(part.stop - part.start), cone_cosine[part],
            photons[part], work, tolerance=tolerance)
        state = dict(done=part.stop, charge=state["charge"] + charge, unconverged=state["unconverged"] + unconverged,
                     seconds=state["seconds"] + perf_counter() - stage)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, work=work, count=count, **state)
        print(f"  {state['done']}/{count} emitters, {state['seconds']:.0f} s", flush=True)
    done = state["done"] == count
    return (state["charge"] if done else None), state["unconverged"], state["seconds"]


def cache_path(cache: Path, energy_gev: float, merge: str, tolerance: float = SHOWER_TOLERANCE,
               work: np.ndarray | None = None) -> Path:
    """The stored chunks of the OMs ``work``, or the finished charge of one OM ``work``."""
    oms = "-".join(str(int(om)) for om in np.atleast_1d(work))
    return cache / f"reference-{energy_gev:g}GeV-{merge}-{tolerance:g}-om{oms}.npz"


def stored(cache: Path, energy_gev: float, merge: str, work: np.ndarray,
           tolerance: float = SHOWER_TOLERANCE) -> np.ndarray | None:
    """The finished charges of the OMs ``work``, pe; ``None`` if one is missing."""
    charge = np.zeros(len(work))
    for index, om in enumerate(work):
        path = cache_path(cache, energy_gev, merge, tolerance, np.array([om]))
        if not path.exists():
            return None
        with np.load(path) as values:
            charge[index] = float(values["charge"][0])
    return charge


def reference_oms(kernel: lh.TransportKernel, emitters: tuple, work: np.ndarray, cache: Path, energy_gev: float,
                  merge: str, tolerance: float = SHOWER_TOLERANCE) -> tuple:
    """:math:`q_{ref}` of ``work``: the OMs not yet stored are computed together and stored one by one."""
    missing = np.array([om for om in work if stored(cache, energy_gev, merge, np.array([om]), tolerance) is None],
                       dtype=work.dtype)
    unconverged, seconds = 0, 0.0
    if len(missing):
        charge, unconverged, seconds = reference_chunks(kernel, emitters, missing,
                                                        cache_path(cache, energy_gev, merge, tolerance, missing),
                                                        tolerance=tolerance)
        if charge is None:
            return None, unconverged, seconds
        for om, value in zip(missing, charge):
            np.savez(cache_path(cache, energy_gev, merge, tolerance, np.array([om])), work=np.array([om]),
                     charge=np.array([value]), unconverged=unconverged, seconds=seconds)
    return stored(cache, energy_gev, merge, work, tolerance), unconverged, seconds


# ---------------------------------------------------------------------------
# Parts
# ---------------------------------------------------------------------------

def part_reference(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, energy_gev: float, merge: str,
                   cache: Path) -> None:
    """One reference of step 2, continued from its stored chunks."""
    work, distance_m = shower_oms(kernel, steps, energy_gev)
    emitters = emitters_of(kernel, steps, merge)
    print(f"{energy_gev:g} GeV electron, merge {merge}: {len(emitters[0])} emitters, {len(work)} OMs at "
          f"{distance_m.min():.1f}-{distance_m.max():.1f} m", flush=True)
    charge, unconverged, seconds = reference_oms(kernel, emitters, work, cache, energy_gev, merge)
    if charge is None:
        print("  not finished: run again to continue", flush=True)
    else:
        print(f"  reference {charge.sum():.6e} pe; OMs computed in this run: {seconds:.0f} s, {unconverged} "
              f"unconverged intervals", flush=True)


def part_tolerance(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, cache: Path) -> None:
    """:data:`SHOWER_TOLERANCE` against :data:`prompt_algorithms.RELATIVE_TOLERANCE` on the coarse merge."""
    work, _ = shower_oms(kernel, steps, 10.0)
    emitters = emitters_of(kernel, steps, "coarse")
    rows = {}
    for tolerance in (SHOWER_TOLERANCE, algorithms.RELATIVE_TOLERANCE):
        charge, unconverged, seconds = reference_oms(kernel, emitters, work, cache, 10.0, "coarse", tolerance)
        if charge is None:
            print("  not finished: run again to continue", flush=True)
            return
        rows[tolerance] = charge
        print(f"10 GeV electron, coarse merge, tolerance {tolerance:g}: {charge.sum():.6e} pe", flush=True)
    low, high = rows[algorithms.RELATIVE_TOLERANCE], rows[SHOWER_TOLERANCE]
    print(f"tolerance {SHOWER_TOLERANCE:g} against {algorithms.RELATIVE_TOLERANCE:g}: sum "
          f"{high.sum() / low.sum() - 1:+.1e}, largest OM {np.max(np.abs(high / low - 1)):.1e}", flush=True)


def part_algorithms(kernel: lh.TransportKernel, showers: dict, cache: Path) -> None:
    """Sections 3 and 4 on both showers against their best stored reference."""
    threshold_pe = kernel.config.threshold_pe
    settings = (("grouped", PromptConfig(element_method="grouped", screen=False)),
                ("grouped, shower route", replace(ShowerConfig().prompt, element_method="grouped", screen=False)),
                ("grouped, coarse pencils", PromptConfig(element_method="grouped", screen=False,
                                                         **algorithms.COARSE_PENCILS)))
    for energy_gev, steps in showers.items():
        work, distance_m = shower_oms(kernel, steps, energy_gev)
        references = {merge: stored(cache, energy_gev, merge, work) for merge in MERGES}
        best = "none"
        if references[best] is None:
            print(f"{energy_gev:g} GeV electron: no finished reference", flush=True)
            continue
        q_ref = references[best]
        print(f"{energy_gev:g} GeV electron, frozen cone: {len(work)} OMs at {distance_m.min():.1f}-"
              f"{distance_m.max():.1f} m, reference ({best} merge) {q_ref.sum():.6e} pe,\n"
              f"  {int(np.sum(q_ref >= threshold_pe))} OMs with q_ref >= T = {threshold_pe:g} pe", flush=True)
        for merge, other in references.items():
            if other is not None and merge != best:
                print(f"  reference, {merge} merge, against {best}: sum {other.sum() / q_ref.sum() - 1:+.2e}, "
                      f"largest OM {np.max(np.abs(other / q_ref - 1)):.2e}", flush=True)
        frozen = replace(steps, cone_model="frozen")
        lit = q_ref >= threshold_pe
        for name, config in settings:
            algorithms.order1_charge(kernel, frozen, config, work)
            q, seconds = algorithms.order1_charge(kernel, frozen, config, work)
            ratio = np.abs(q / q_ref - 1)
            worst = int(np.argmax(np.where(lit, ratio, -1.0)))
            print(f"  {name:22s} bias {q.sum() / q_ref.sum() - 1:+.2e}  max OM {ratio[worst]:.2e} at "
                  f"{distance_m[worst]:.1f} m  L1 {np.abs(q - q_ref).sum() / q_ref.sum():.2e}  {seconds:7.2f} s",
                  flush=True)
        for name, prompt_config in (("default pencils", ShowerConfig().prompt),
                                    ("coarse pencils", replace(ShowerConfig().prompt, **algorithms.COARSE_PENCILS))):
            route = ShowerTransport(kernel, config=ShowerConfig(prompt=prompt_config))
            route(steps)
            began = perf_counter()
            response = route(steps)
            seconds = perf_counter() - began
            prompt_seconds = response.metadata["timings"]["prompt_seconds"]
            print(f"  route, {name}: {seconds:.2f} s, prompt {prompt_seconds:.2f} s, "
                  f"{int(np.sum(response.charge_pe >= threshold_pe))} OMs >= T", flush=True)


def refinements() -> dict:
    """Settings of section 5: :data:`prompt_algorithms.COARSE_PENCILS` refined by :data:`REFINEMENTS`.

    A refinement :math:`k` divides ``cell_m`` and multiplies ``pixel_face``
    and ``ring_nodes`` by :math:`k`.
    """
    coarse = algorithms.COARSE_PENCILS
    settings = {}
    for name, factor, knobs in REFINEMENTS:
        changes = dict(coarse)
        if "cell_m" in knobs:
            changes["cell_m"] = coarse["cell_m"] / factor
        if "pixel_face" in knobs:
            changes["pixel_face"] = coarse["pixel_face"] * factor
        if "ring_nodes" in knobs:
            changes["ring_nodes"] = coarse["ring_nodes"] * factor
        settings[name] = PromptConfig(element_method="grouped", screen=False, **changes)
    return settings


def part_refinements(kernel: lh.TransportKernel, showers: dict, cache: Path) -> None:
    """Section 5: every refinement of :func:`refinements` against the stored references, and the route."""
    threshold_pe = kernel.config.threshold_pe
    settings = refinements()
    sources = []
    for energy_gev, steps in showers.items():
        work, _ = shower_oms(kernel, steps, energy_gev)
        sources.append((f"{energy_gev:g} GeV", replace(steps, cone_model="frozen"), work,
                        stored(cache, energy_gev, "none", work)))
    for (energy_gev, _), steps in zip(algorithms.ELECTRONS, algorithms.electrons(kernel)):
        work, _ = algorithms.nearest_oms(kernel, steps)
        path = cache / f"small-{energy_gev * 1000:g}MeV-frozen-{SHOWER_TOLERANCE:g}.npz"
        if not path.exists():
            began = perf_counter()
            charge, unconverged = algorithms.reference(kernel, steps, work, tolerance=SHOWER_TOLERANCE)
            np.savez(path, work=work, charge=charge, unconverged=unconverged, seconds=perf_counter() - began)
        with np.load(path) as values:
            print(f"{energy_gev * 1000:g} MeV electron: reference {values['charge'].sum():.6e} pe in "
                  f"{float(values['seconds']):.0f} s, {int(values['unconverged'])} unconverged intervals", flush=True)
            sources.append((f"{energy_gev * 1000:g} MeV", steps, work, values["charge"]))
    print(f"{'source':9s} {'pencils':12s} {'bias':>9s} {'max OM':>9s} {'s':>7s}", flush=True)
    for label, steps, work, q_ref in sources:
        # the OMs that reach T, or all of them when none does
        lit = q_ref >= threshold_pe if np.any(q_ref >= threshold_pe) else np.ones(len(q_ref), bool)
        for name, config in settings.items():
            algorithms.order1_charge(kernel, steps, config, work)
            q, seconds = algorithms.order1_charge(kernel, steps, config, work)
            ratio = np.abs(q / q_ref - 1)
            print(f"{label:9s} {name:12s} {q.sum() / q_ref.sum() - 1:+9.2e} {ratio[lit].max():9.2e} {seconds:7.2f}",
                  flush=True)
    for energy_gev, steps in showers.items():
        for name in ("coarse", "x2"):
            pencils = {key: getattr(settings[name], key) for key in ("cell_m", "pixel_face", "ring_nodes")}
            route = ShowerTransport(kernel, config=ShowerConfig(prompt=replace(ShowerConfig().prompt, **pencils)))
            route(steps)
            began = perf_counter()
            response = route(steps)
            print(f"{energy_gev:g} GeV route, {name} pencils: {perf_counter() - began:.2f} s, prompt "
                  f"{response.metadata['timings']['prompt_seconds']:.2f} s", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=Path, help="directory of the stored Geant4 rows")
    parser.add_argument("--cache", type=Path, default=Path(__file__).resolve().parents[1] / ".work" / "shower-pencils")
    commands = parser.add_subparsers(dest="part", required=True)
    one = commands.add_parser("reference")
    one.add_argument("--energy", type=float, choices=[energy for energy, _ in ELECTRONS], required=True)
    one.add_argument("--merge", choices=list(MERGES), required=True)
    commands.add_parser("tolerance")
    commands.add_parser("algorithms")
    commands.add_parser("refinements")
    args = parser.parse_args()
    if args.part == "refinements" and args.events is None:
        # Geant4 allows one simulation per process: the small electrons take it
        parser.error("refinements needs --events")
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    # the shower route sets the glass tables of the bundle on its kernel
    kernel = ShowerTransport(route_kernel(data)).kernel
    if args.part == "reference":
        part_reference(kernel, shower(kernel, args.energy, args.events), args.energy, args.merge, args.cache)
    elif args.part == "tolerance":
        part_tolerance(kernel, shower(kernel, 10.0, args.events), args.cache)
    elif args.part == "refinements":
        part_refinements(kernel, {energy: shower(kernel, energy, args.events) for energy, _ in ELECTRONS},
                         args.cache)
    else:
        part_algorithms(kernel, {energy: shower(kernel, energy, args.events) for energy, _ in ELECTRONS}, args.cache)


if __name__ == "__main__":
    main()
