r"""Direction spread inside Geant4 steps: simulate, fit and compare ``g4_source.StepSpread``.

Between two collisions a slow electron scatters many times inside one Geant4
step, so the light of the step is spread about its chord. The spread is
:math:`1 - r' = g(u)\,u` with :math:`u = 1 - s/t`, chord :math:`s` over true
path :math:`t` (:class:`lighthit.g4_source.StepSpread`). This script finds
:math:`g` from Geant4 alone:

1. **Reference**: electrons of 0.5-100 MeV and showers of 1 and 10 GeV in
   water with steps limited to 0.02 mm. Such a step is straight; its light
   goes on a sharp cone about its chord. The histogram of the cosine of the
   photons to the primary is the truth.
2. **Default steps**: the same electrons with the steps of Geant4. In every
   bin of :math:`u` the histogram is made with a constant :math:`g` on a grid.
3. **Fit**: the :math:`g` of every bin that brings the sum of the bins closest
   to the reference; the distance is half the L1 norm of the difference of
   the histograms normalised to unit light, summed over the energies.
4. **Smooth form**: ``base``, ``slope``, ``onset`` and ``decades`` of
   ``StepSpread``. Printed are the distances with the sharp chords, with the
   fitted bins and with the values in the package, each step with its own
   spread, and the best four numbers of a search around these values.

Needs lighthit-g4 with ``Config.max_step_m``. 4 minutes on 20 cores, most of
it the short steps::

    PYTHONPATH=src python scripts/msc_step_spread.py --output OUT --workers 20

Runs that ``OUT`` already holds are kept, so an interrupted run goes on, and a
second call only fits.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from lighthit.g4_source import STEP_SPREAD, StepSpread, step_light
from lighthit.vmf import kappa_of_spread, sample_cosine

#: Phase index at which the light is counted, that of the light threshold of lighthit-g4.
PHASE_INDEX = 1.35
#: Longest step of the reference, m.
FINE_STEP_M = 2e-5
#: Azimuths per Cherenkov cone, and directions drawn per spread step.
AZIMUTHS, DRAWS = 12, 6
#: Edges of the histogram: cosine of the photon to the primary.
COSINE_EDGES = np.linspace(-1.0, 1.0, 401)
#: Edges of the bins of :math:`u = 1 - s/t`.
U_EDGES = np.array([0.0, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0 + 1e-12])
#: Constant values of :math:`g` of the histograms.
FACTORS = np.array([0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2])


@dataclass(frozen=True)
class Sample:
    """Electrons of one energy: number of jobs and electrons per job, for default and short steps."""
    name: str
    energy_gev: float
    default_jobs: int
    default_events: int
    fine_jobs: int
    fine_events: int


SAMPLES = (
    Sample("0.5 MeV", 0.0005, 1, 20000, 1, 20000), Sample("1 MeV", 0.001, 1, 10000, 1, 20000),
    Sample("2 MeV", 0.002, 1, 8000, 1, 20000), Sample("5 MeV", 0.005, 1, 8000, 1, 10000),
    Sample("20 MeV", 0.02, 1, 4000, 1, 4000), Sample("100 MeV", 0.1, 1, 2000, 1, 1000),
    Sample("1 GeV", 1.0, 4, 250, 5, 200), Sample("10 GeV", 10.0, 2, 50, 5, 20))


# ---------------------------------------------------------------------------
# One job: Geant4 electrons to histograms (steps 1 and 2)
# ---------------------------------------------------------------------------

def across(direction, rng):
    """Two unit vectors across every direction, turned by a random angle."""
    helper = np.where(np.abs(direction[:, 2:3]) < 0.9, [[0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0]])
    first = np.cross(direction, helper)
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(direction, first)
    angle = rng.uniform(0.0, 2 * np.pi, len(direction))[:, None]
    return np.cos(angle) * first + np.sin(angle) * second, np.cos(angle) * second - np.sin(angle) * first


def cones(direction, cone_cosine, light, rng):
    """Histogram of the cosine to z of the photons on cones about the directions."""
    first, second = across(direction, rng)
    azimuth = 2 * np.pi * (np.arange(AZIMUTHS) + rng.uniform(size=(len(direction), 1))) / AZIMUTHS
    cosine = (direction[:, 2:3] * cone_cosine[:, None] + np.sqrt(1 - cone_cosine ** 2)[:, None]
              * (np.cos(azimuth) * first[:, 2:3] + np.sin(azimuth) * second[:, 2:3]))
    return np.histogram(cosine.ravel(), COSINE_EDGES, weights=np.repeat(light / AZIMUTHS, AZIMUTHS))[0]


def spread_cones(direction, spread, cone_cosine, light, rng):
    """The same for directions drawn from the von Mises-Fisher distribution of the given 1 - r'."""
    spread = np.repeat(np.minimum(spread, 1 - 1e-9), DRAWS)
    direction = np.repeat(direction, DRAWS, axis=0)
    cone_cosine, light = np.repeat(cone_cosine, DRAWS), np.repeat(light / DRAWS, DRAWS)
    turned = direction.copy()
    wide = spread > 0
    cosine = sample_cosine(kappa_of_spread(spread[wide]), rng.uniform(size=wide.sum()))
    turned[wide] = (cosine[:, None] * direction[wide]
                    + np.sqrt(np.clip(1 - cosine ** 2, 0, 1))[:, None] * across(direction[wide], rng)[0])
    return cones(turned, cone_cosine, light, rng)


def run_job(energy_gev, events, seed, fine, output):
    """Histograms of one job, written to ``output``."""
    from lighthit_g4.simulation import Config, Primary, Simulation
    simulation = Simulation(Config(max_step_m=FINE_STEP_M if fine else None, cherenkov_index=PHASE_INDEX))
    rng = np.random.default_rng(seed)
    bins = len(U_EDGES) - 1
    chord, package = np.zeros((2, len(COSINE_EDGES) - 1))
    by_factor = np.zeros((bins, len(FACTORS), len(COSINE_EDGES) - 1))
    for event in range(events):
        rows = simulation.run([Primary(11, energy_gev, direction=(0, 0, 1))], seed=seed + event).tracks
        end = np.flatnonzero((rows["uid"][1:] == rows["uid"][:-1]) & (rows["step_length_m"][1:] > 0)) + 1
        position = np.column_stack((rows["x_m"], rows["y_m"], rows["z_m"]))
        vector = position[end] - position[end - 1]
        length = np.linalg.norm(vector, axis=1)
        path = rows["step_length_m"][end]
        step = step_light(rows["beta"][end - 1], rows["beta"][end], path, PHASE_INDEX)
        light_path, inverse_beta2 = step.path_m, step.mean_inverse_beta2
        use = (length > 0) & (light_path > 0)
        direction = vector[use] / length[use, None]
        ratio = np.minimum(length[use] / path[use], 1.0)
        cone_cosine = np.minimum(np.sqrt(inverse_beta2[use]) / PHASE_INDEX, 1.0)
        light = light_path[use] * (1 - inverse_beta2[use] / PHASE_INDEX ** 2)
        chord += cones(direction, cone_cosine, light, rng)
        if fine or not len(direction):
            continue
        package += spread_cones(direction, STEP_SPREAD(ratio), cone_cosine, light, rng)
        u = 1 - ratio
        which = np.searchsorted(U_EDGES, u, side="right") - 1
        for b in np.unique(which):
            m = which == b
            for f, factor in enumerate(FACTORS):
                by_factor[b, f] += spread_cones(direction[m], factor * u[m], cone_cosine[m], light[m], rng)
    partial = output.with_suffix(".partial.npz")
    np.savez(partial, chord=chord, package=package, by_factor=by_factor, events=events)
    partial.rename(output)


def jobs(folder):
    """(file, arguments) of every job; the seeds of two jobs never overlap."""
    seed = 1_000_000
    for sample in SAMPLES:
        for fine, count, events in ((True, sample.fine_jobs, sample.fine_events),
                                    (False, sample.default_jobs, sample.default_events)):
            for k in range(count):
                name = f"{sample.energy_gev:g}-{'fine' if fine else 'default'}-{k}.npz"
                yield folder / name, [str(sample.energy_gev), str(events), str(seed), str(int(fine))]
                seed += events


def simulate(folder, workers):
    """Run the missing jobs, one process each: Geant4 has one configuration per process."""
    folder.mkdir(parents=True, exist_ok=True)

    def one(job):
        file, arguments = job
        subprocess.run([sys.executable, __file__, "--job", *arguments, str(file)], check=True,
                       stdout=subprocess.DEVNULL)
        print(f"  {file.name}", flush=True)

    missing = [job for job in jobs(folder) if not job[0].exists()]
    # the longest jobs first
    missing.sort(key=lambda job: float(job[1][0]) * int(job[1][1]) * (100 if job[1][3] == "1" else 1), reverse=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(one, missing))


# ---------------------------------------------------------------------------
# Fit and comparison (steps 3 and 4)
# ---------------------------------------------------------------------------

def distance(histogram, reference):
    """Half the L1 norm of the difference of two histograms of unit light."""
    return 0.5 * np.abs(histogram / histogram.sum() - reference / reference.sum()).sum()


def mix(by_factor, g):
    """Histogram with the factor g[b] in bin b, linear between the values of FACTORS."""
    total = np.zeros(by_factor.shape[-1])
    for b, value in enumerate(g):
        i = np.clip(np.searchsorted(FACTORS, value) - 1, 0, len(FACTORS) - 2)
        x = (value - FACTORS[i]) / (FACTORS[i + 1] - FACTORS[i])
        total += (1 - x) * by_factor[b, i] + x * by_factor[b, i + 1]
    return total


def summed(folder, sample, kind):
    """Histograms of all jobs of one kind, and the chord histogram of every job."""
    parts = [np.load(f) for f in sorted(folder.glob(f"{sample.energy_gev:g}-{kind}-*.npz"))]
    return ({key: sum(p[key] for p in parts) for key in ("chord", "package", "by_factor", "events")},
            [p["chord"] for p in parts])


def fit(folder):
    """Print the fitted factors and the distances of every sample."""
    samples = {}
    for sample in SAMPLES:
        default, _ = summed(folder, sample, "default")
        fine, parts = summed(folder, sample, "fine")
        noise = (np.mean([distance(p, fine["chord"]) for p in parts]) / np.sqrt(len(parts))
                 if len(parts) > 1 else np.nan)
        samples[sample.name] = (default, fine, noise)

    def total(g):
        return sum(distance(mix(d["by_factor"], g), f["chord"]) for d, f, _ in samples.values())

    # coordinate descent on a grid of 0.025, from the best constant
    grid = np.linspace(0.0, 1.2, 49)
    g = np.full(len(U_EDGES) - 1, min(grid, key=lambda v: total(np.full(len(U_EDGES) - 1, v))))
    constant = g[0]
    while True:
        before = g.copy()
        for b in range(len(g)):
            g[b] = min(grid, key=lambda v: total(np.r_[g[:b], v, g[b + 1:]]))
        if np.array_equal(g, before):
            break

    middle = np.sqrt(np.maximum(U_EDGES[:-1], U_EDGES[1] / 10) * U_EDGES[1:])

    def smooth(numbers):
        base, slope, log_onset, decades = numbers
        if not (0 <= base <= 1.2 and 0 <= base + slope <= 1.2 and decades > 0.05):
            return np.inf
        return total(StepSpread(base, slope, 10 ** log_onset, decades)(1 - middle) / middle)

    now = np.array([STEP_SPREAD.base, STEP_SPREAD.slope, np.log10(STEP_SPREAD.onset), STEP_SPREAD.decades])
    best = minimize(smooth, now, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=2000))

    print(f"\nbest constant g = {constant:.3f}")
    print("u of the bin   fitted g   g of the package")
    for low, high, value, m in zip(U_EDGES[:-1], U_EDGES[1:], g, middle):
        print(f"{low:.4f}-{high:.4f}   {value:7.3f}   {STEP_SPREAD(1 - m) / m:7.3f}")
    print(f"\npackage: base {now[0]:g}, slope {now[1]:g}, onset {10 ** now[2]:g}, decades {now[3]:g}: "
          f"sum of distances {smooth(now):.4f}")
    print(f"search:  base {best.x[0]:.3f}, slope {best.x[1]:.3f}, onset {10 ** best.x[2]:.4f}, "
          f"decades {best.x[3]:.2f}: {best.fun:.4f}; bins fitted one by one: {total(g):.4f}")
    print("\nhalf L1 distance to the short steps, %")
    print("electron   sharp chords   fitted bins   package   noise of the reference   light / reference")
    for name, (default, fine, noise) in samples.items():
        light = (default["chord"].sum() / default["events"]) / (fine["chord"].sum() / fine["events"])
        print(f"{name:>8}   {100 * distance(default['chord'], fine['chord']):12.2f}   "
              f"{100 * distance(mix(default['by_factor'], g), fine['chord']):11.2f}   "
              f"{100 * distance(default['package'], fine['chord']):7.2f}   {100 * noise:22.2f}   {light:17.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, help="folder of the histograms")
    parser.add_argument("--workers", type=int, default=8, help="processes at a time (default 8)")
    parser.add_argument("--job", nargs=5, metavar=("GEV", "EVENTS", "SEED", "FINE", "FILE"), help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.job:
        energy, events, seed, fine, file = arguments.job
        run_job(float(energy), int(events), int(seed), fine == "1", Path(file))
        return
    if arguments.output is None:
        parser.error("--output is required")
    simulate(arguments.output, arguments.workers)
    fit(arguments.output)


if __name__ == "__main__":
    main()
