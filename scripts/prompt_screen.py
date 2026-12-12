"""Screen of the OMs of order 1: the width of its angle cells against the charge it loses.

The screen of :func:`lighthit.prompt.transport_prompt` (step 5a) groups the
coarse pencils in angle cells of the relative width
:data:`lighthit.receiver_prompt.SCREEN_THETA_RATIO` (0.3; the fine pass uses
``PromptConfig.merge_theta_ratio`` = 0.08). The script runs Geant4
electrons of 10 and 100 GeV, 10 m beside the centre of cluster 0 (the
golden cases), on the Baikal-GVD kernel with the order-1 settings of the
shower route, and prints for the ratios 0.08, 0.3 and 1.2:

* ``fine``: OMs that got the fine pass (``order1_level`` 2), and how many of
  them step 5d added (``widened``);
* ``kappa``: the smallest coarse over fine charge of the fine OMs;
* ``missed``: OMs above the threshold without the fine pass (must be 0);
* ``lost``: the order-1 charge of the OMs left with the screen only, pe,
  and the largest :math:`(q_e + q_1)/T` among them, from a run without
  screen;
* ``seconds``: the time of the screened call (the second of two, compiled).

:math:`q_e` is the light of the shower route at orders 0 and >= 2.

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
from lighthit import receiver_prompt
from lighthit.receiver_segment import FULL_LEVEL
from lighthit.shower import ShowerTransport
from lighthit.shower.api import ShowerConfig

#: Ratios of the angle cells of the screen.
RATIOS = (0.08, 0.3, 1.2)
#: The electrons: energy (GeV) and the seed of the Geant4 run, as the golden cases.
ELECTRONS = ((10.0, 3), (100.0, 4))
#: Their direction, the distance of the vertex beside the centre of cluster 0
#: (m) and the seed of the Geant4 configuration.
DIRECTION = (0.3, -0.2, 0.93)
OFFSET_M = 10.0
CONFIG_SEED = 1


def route_kernel(data: Path) -> lh.TransportKernel:
    """The Baikal-GVD kernel with the tables of the data bundle."""
    model = lh.load_model(data / "model" / "bgvd-model.npz")
    return model.kernel(lh.KernelConfig(omega_per_ns=np.linspace(0.0, 1.2, 65),
                                        readout_omega_per_ns=np.linspace(0.0, 1.2, 321),
                                        relative_time_edges_ns=np.arange(-60.0, 745.0, 5.0),
                                        cache_directory=data / "tables" / "rte-cache", cache_policy="require"))


def electrons(kernel: lh.TransportKernel) -> list:
    """Spectral-cone steps of the Geant4 electrons of :data:`ELECTRONS` beside the centre of cluster 0."""
    from lighthit_g4 import Config, Primary, Simulation
    cluster = np.asarray(kernel.detector.identifiers["cluster_id"]) == 0
    centre = kernel.detector.positions_m[cluster].mean(axis=0)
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


def scan(route: ShowerTransport, steps: lh.SpectralLightElements) -> None:
    """Print the table of the module docstring for one source."""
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
    print("ratio  fine  widened  kappa   missed  lost (pe)  max (qe+q1)/T  seconds")
    default = receiver_prompt.SCREEN_THETA_RATIO
    for ratio in RATIOS:
        receiver_prompt.SCREEN_THETA_RATIO = ratio
        kernel.transport_prompt(steps, config, selection_extra_charge=extra_pe)
        began = perf_counter()
        screened = kernel.transport_prompt(steps, config, selection_extra_charge=extra_pe)
        seconds = perf_counter() - began
        level = np.asarray(screened.metadata["order1_level"])
        screen = screened.metadata["order1_global_screen"]
        dropped = screened.computed & (level < FULL_LEVEL)
        worst = float(np.max((extra_pe + q1)[dropped] / threshold)) if np.any(dropped) else 0.0
        print(f"{ratio:5.2f}  {int((level == FULL_LEVEL).sum()):4d}  {screen.get('widened_modules', 0):7d}  "
              f"{screen['coarse_over_fine_ratio_min']:.3f}  {int((above & (level < FULL_LEVEL)).sum()):6d}  "
              f"{q1[dropped].sum():9.3f}  {worst:13.3f}  {seconds:7.2f}")
    receiver_prompt.SCREEN_THETA_RATIO = default


def main() -> None:
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    route = ShowerTransport(route_kernel(data))
    for (energy_gev, _), steps in zip(ELECTRONS, electrons(route.kernel)):
        print(f"electron {energy_gev:g} GeV")
        scan(route, steps)


if __name__ == "__main__":
    main()
