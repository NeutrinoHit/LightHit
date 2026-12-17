"""Screen of the OMs of order 1, and the estimate of step 3: what they lose and what they cost.

Section 1, **Ratio**. The screen of :func:`lighthit.prompt.transport_prompt`
(step 5a) groups the coarse pencils in angle cells of the relative width
:data:`lighthit.receiver_prompt.SCREEN_THETA_RATIO` (0.3; the fine pass uses
``PromptConfig.merge_theta_ratio`` = 0.08). The script runs Geant4
electrons of 10 and 100 GeV, 10 m beside the centre of the first cluster (the
golden cases), on the Baikal-GVD kernel with the order-1 settings of the
shower route, and prints for the ratios 0.08, 0.3 and 1.2:

* ``fine``: OMs that got the fine pass (``order1_level`` 2), and how many of
  them step 5d added (``widened``);
* ``xi``: the smallest coarse over fine charge of the fine OMs;
* ``missed``: OMs above the threshold without the fine pass (must be 0);
* ``lost``: the order-1 charge of the OMs left with the screen only, pe,
  and the largest :math:`(q_e + q_1)/T` among them, from a run without
  screen;
* ``seconds``: the time of the screened call (the second of two, compiled).

:math:`q_e` is the light of the shower route at orders 0 and >= 2.

Section 2, **Screen settings**: the same columns with ``screen_cell_m``,
``screen_pixel_face``, ``screen_ring_nodes`` and ``screen_refine_factor``
halved and doubled (the refinement 2 and 8).

Section 3, **Estimate**: the estimate :math:`q_{est}` of step 3 against
:math:`q_0 + q_1` (order 0 by the point quadrature, no screen) on the OMs
within ``max_distance_m`` of the electrons and of a track of 100 m 10 m
beside the same centre: the OMs, those with :math:`q_0 + q_1 > q_{est}`,
the largest :math:`(q_0 + q_1)/q_{est}` and the distance of that OM. Then
the largest acceptance of the kernel on :data:`lighthit.prompt.ACCEPTANCE_SAMPLES`
cosines against 65537.

Usage::

    LIGHTHIT_DATA=... PYTHONPATH=src:<lighthit-g4>/src:<lighthit-g4>/.work/pydeps \\
        python scripts/prompt_screen.py
"""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np

import lighthit as lh
from lighthit import prompt, receiver_prompt
from lighthit.geometry import identifier
from lighthit.prompt import PromptConfig
from lighthit.receiver_segment import FULL_LEVEL
from lighthit.shower import ShowerTransport
from lighthit.shower.api import ShowerConfig

#: Ratios of the angle cells of the screen.
RATIOS = (0.08, 0.3, 1.2)
#: The electrons: energy (GeV) and the seed of the Geant4 run, as the golden cases.
ELECTRONS = ((10.0, 3), (100.0, 4))
#: Their direction, the distance of the vertex beside the centre of the first cluster
#: (m) and the seed of the Geant4 configuration.
DIRECTION = (0.3, -0.2, 0.93)
OFFSET_M = 10.0
CONFIG_SEED = 1
#: Length of the straight track of section 3, m.
TRACK_LENGTH_M = 100.0
#: Changed values of the screen settings (section 2).
SCREEN_SETTINGS = {"screen_cell_m": (1.0, 4.0), "screen_pixel_face": (4, 16), "screen_ring_nodes": (12, 48),
                   "screen_refine_factor": (2, 8)}
#: Cosines of the reference of the largest acceptance (section 3).
FINE_ACCEPTANCE_SAMPLES = 65537


def route_kernel(data: Path) -> lh.TransportKernel:
    """The Baikal-GVD kernel with the tables of the data bundle."""
    model = lh.load_model(data / "model" / "bgvd-model.npz")
    return model.kernel(lh.KernelConfig(omega_per_ns=np.linspace(0.0, 1.2, 65),
                                        readout_omega_per_ns=np.linspace(0.0, 1.2, 321),
                                        relative_time_edges_ns=np.arange(-60.0, 745.0, 5.0),
                                        cache_directory=data / "tables" / "rte-cache", cache_policy="require"))


def electrons(kernel: lh.TransportKernel) -> list:
    """Spectral-cone steps of the Geant4 electrons of :data:`ELECTRONS` beside the centre of the first cluster."""
    from lighthit_g4 import Config, Primary, Simulation
    cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
    centre = kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0)
    direction = np.asarray(DIRECTION, float) / np.linalg.norm(DIRECTION)
    side = np.cross(direction, [0.0, 0.0, 1.0])
    vertex = centre + OFFSET_M * side / np.linalg.norm(side)
    # Geant4 allows one simulation per process
    simulation = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0, water_height_m=1400.0,
                                   seed=CONFIG_SEED))
    steps = []
    for energy_gev, seed in ELECTRONS:
        rows = simulation.run([Primary(11, energy_gev, tuple(vertex), tuple(direction))], seed=seed).tracks
        steps.append(replace(lh.G4Shower.from_rows(np.asarray(rows)).elements, cone_model="spectral"))
    return steps


def track_beside_cluster(kernel: lh.TransportKernel, *, length_m: float = TRACK_LENGTH_M) -> lh.CherenkovTrack:
    """A track of ``length_m`` along :data:`DIRECTION`, centred 10 m beside the centre of the first cluster."""
    cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
    centre = kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0)
    direction = np.asarray(DIRECTION, float) / np.linalg.norm(DIRECTION)
    side = np.cross(direction, [0.0, 0.0, 1.0])
    middle = centre + OFFSET_M * side / np.linalg.norm(side)
    return lh.CherenkovTrack.centered(middle, direction, length_m)


def screened_row(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, config: object, *,
                 extra_pe: np.ndarray, q1: np.ndarray, label: str) -> None:
    """Print one row of the columns of the module docstring."""
    threshold = float(kernel.config.threshold_pe)
    above = extra_pe + q1 >= threshold
    kernel.transport_prompt(steps, config, selection_extra_charge=extra_pe)
    began = perf_counter()
    screened = kernel.transport_prompt(steps, config, selection_extra_charge=extra_pe)
    seconds = perf_counter() - began
    level = np.asarray(screened.metadata["order1_level"])
    screen = screened.metadata["order1_global_screen"]
    dropped = screened.computed & (level < FULL_LEVEL)
    worst = float(np.max((extra_pe + q1)[dropped] / threshold)) if np.any(dropped) else 0.0
    print(f"{label}  {int((level == FULL_LEVEL).sum()):4d}  {screen.get('widened_modules', 0):7d}  "
          f"{screen['coarse_over_fine_ratio_min']:.3f}  {int((above & (level < FULL_LEVEL)).sum()):6d}  "
          f"{q1[dropped].sum():9.3f}  {worst:13.3f}  {seconds:7.2f}")


def scan(route: ShowerTransport, steps: lh.SpectralLightElements) -> None:
    """Print sections 1 and 2 for one source."""
    kernel = route.kernel
    components = route(steps).charge_components_pe
    extra_pe = components[:, 0] + components[:, 2]
    threshold = float(kernel.config.threshold_pe)
    config = ShowerConfig().prompt
    reference = kernel.transport_prompt(steps, replace(config, screen=False), selection_extra_charge=extra_pe)
    q1 = reference.charge_orders_pe[:, 1]
    above = extra_pe + q1 >= threshold
    print(f"\n{len(steps)} steps, threshold {threshold} pe, {int(reference.computed.sum())} computed OMs, "
          f"{int(above.sum())} above the threshold, order 1 {q1.sum():.1f} pe")
    print("1. Ratio")
    print("ratio  fine  widened  xi      missed  lost (pe)  max (qe+q1)/T  seconds")
    default = receiver_prompt.SCREEN_THETA_RATIO
    for ratio in RATIOS:
        receiver_prompt.SCREEN_THETA_RATIO = ratio
        screened_row(kernel, steps, config, extra_pe=extra_pe, q1=q1, label=f"{ratio:5.2f}")
    receiver_prompt.SCREEN_THETA_RATIO = default
    print("2. Screen settings")
    print("setting                value  fine  widened  xi      missed  lost (pe)  max (qe+q1)/T  seconds")
    screened_row(kernel, steps, config, extra_pe=extra_pe, q1=q1, label=f"{'defaults':20s} {'':6s}")
    for name, values in SCREEN_SETTINGS.items():
        for value in values:
            screened_row(kernel, steps, replace(config, **{name: value}), extra_pe=extra_pe, q1=q1,
                         label=f"{name:20s} {value:6g}")


def estimate(kernel: lh.TransportKernel, source: object, label: str) -> None:
    """Print one row of section 3."""
    config = PromptConfig(screen=False)
    response = kernel.transport_prompt(source, config)
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    prepared = prompt.prepare_source(kernel, source, config, tables=tables, positions_m=oms.positions_m)
    selection = prompt.select_oms(kernel, prepared, config, tables=tables, oms=oms)
    work = selection.work
    ratio = response.charge_pe[work] / selection.estimate_pe[work]
    worst = int(np.argmax(ratio))
    print(f"{label:22s} {len(work):5d}  {int(np.sum(ratio > 1)):5d}  {ratio[worst]:10.3g}  "
          f"{selection.distance_m[work][worst]:7.1f}")


def peak_acceptance(kernel: lh.TransportKernel) -> None:
    """Print the largest acceptance on :data:`lighthit.prompt.ACCEPTANCE_SAMPLES` cosines against 65537."""
    def peak(samples: int) -> float:
        return float(np.max(np.abs(kernel.detector.angular_acceptance(np.linspace(-1.0, 1.0, samples)))))
    coarse, fine = peak(prompt.ACCEPTANCE_SAMPLES), peak(FINE_ACCEPTANCE_SAMPLES)
    print(f"largest acceptance: {coarse:.9g} on {prompt.ACCEPTANCE_SAMPLES} cosines, {fine:.9g} on "
          f"{FINE_ACCEPTANCE_SAMPLES}, relative difference {1 - coarse / fine:.2e}")


def main() -> None:
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    route = ShowerTransport(route_kernel(data))
    sources = electrons(route.kernel)
    for (energy_gev, _), steps in zip(ELECTRONS, sources):
        print(f"electron {energy_gev:g} GeV")
        scan(route, steps)
    print("\n3. Estimate")
    print("source                   OMs  above  largest    at (m)")
    for (energy_gev, _), steps in zip(ELECTRONS, sources):
        estimate(route.kernel, steps, f"electron {energy_gev:g} GeV")
    estimate(route.kernel, track_beside_cluster(route.kernel), f"track {TRACK_LENGTH_M:g} m")
    peak_acceptance(route.kernel)


if __name__ == "__main__":
    main()
