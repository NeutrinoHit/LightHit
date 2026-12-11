"""Fit the shower-node basis (src/lighthit/assets/em_node_basis.json) on Geant4 showers.

    LIGHTHIT_G4_DATA=<Geant4 data> PYTHONPATH=src:<lighthit-g4>/src \
        python scripts/shower_nodes/fit_basis.py OUT.json [--sets 11:1:40 22:1:40 11:10:20 22:10:20]

Each set PDG:ENERGY_GeV:COUNT is COUNT showers along +z with seeds 1000, 1001, ...
(lighthit-g4 default world). For every bin of the step velocity beta the script
accumulates over the light-weighted charged steps

    M_l = <P_l(cos alpha) A_l(kappa_step)>,   l = 0..legendre_max,

(alpha the angle of the chord to the shower axis +z, kappa_step the spread inside
the step, the direction_kappa of G4Shower from lighthit.g4_source.STEP_SPREAD) and <1/(beta n)>, averages the sets
with equal weight, and fits each bin by a mixture of von Mises-Fisher
distributions about the axis: NNLS over a log grid of kappa picks the start,
then least squares in log kappa and log weight on M_1..M_L (weights normalised
in the bin). The velocity of a bin is 1/(n <1/(beta n)>).
"""
import argparse
import json

import numpy as np
from scipy.optimize import least_squares, nnls

from lighthit import vmf
from lighthit.sources import G4Shower
from lighthit_g4 import Config, Primary, Simulation

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("--sets", nargs="+", default=["11:1:40", "22:1:40", "11:10:20", "22:10:20"])
p.add_argument("--beta-edges", type=float, nargs="+",
               default=[0.74, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 1.0001])
p.add_argument("--components", type=int, nargs="+", default=[1, 1, 1, 2, 2, 2, 4])
p.add_argument("--legendre-max", type=int, default=40)
p.add_argument("--phase-index", type=float, default=1.35)
p.add_argument("--first-seed", type=int, default=1000)
args = p.parse_args()

edges = np.asarray(args.beta_edges)
bins = len(edges) - 1
if len(args.components) != bins:
    raise SystemExit("one component count per beta bin")
L, n_ref = args.legendre_max, args.phase_index
ells = np.arange(L + 1)


def legendre_p(x):
    """P_l(x), l = 0..L, by the three-term recurrence."""
    out = np.empty((L + 1,) + np.shape(x))
    out[0] = 1.0
    out[1] = x
    for ell in range(2, L + 1):
        out[ell] = ((2 * ell - 1) * x * out[ell - 1] - (ell - 1) * out[ell - 2]) / ell
    return out


def set_moments(pdg, energy, count, sim):
    """Per beta bin: light share, M_l and <1/(beta n)> of COUNT showers."""
    light = np.zeros(bins)
    moments = np.zeros((bins, L + 1))
    cone = np.zeros(bins)
    for k in range(count):
        rows = sim.run([Primary(pdg, energy, direction=(0, 0, 1))], seed=args.first_seed + k).tracks
        e = G4Shower.from_rows(rows).elements
        w = e.coefficient0 + e.coefficient2 / n_ref ** 2
        smeared = legendre_p(e.direction[:, 2]) * vmf.legendre(e.direction_kappa, L)
        b = np.clip(np.searchsorted(edges, e.beta, side="right") - 1, 0, bins - 1)
        light += np.bincount(b, w, bins)
        cone += np.bincount(b, w / (e.beta * n_ref), bins)
        for ell in ells:
            moments[:, ell] += np.bincount(b, w * smeared[ell], bins)
    total = light.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        return light / total, moments / light[:, None], cone / light


def fit_bin(target, count):
    """kappa and normalised weights of COUNT vMF components with the moments TARGET[1:]."""
    grid = np.logspace(-1, 6, 400)
    design = vmf.legendre(grid, L)[1:]
    big = 1e3
    w, _ = nnls(np.vstack([design, big * np.ones(len(grid))]), np.concatenate([target[1:], [big]]))
    start = np.argsort(w)[::-1][:count]
    x0 = np.concatenate([np.log(grid[start]), np.log(np.maximum(w[start], 1e-4))])

    def residual(x):
        kappa, weight = np.exp(x[:count]), np.exp(x[count:])
        return vmf.legendre(kappa, L)[1:] @ (weight / weight.sum()) - target[1:]

    x = least_squares(residual, x0).x
    kappa, weight = np.exp(x[:count]), np.exp(x[count:])
    order = np.argsort(kappa)
    return kappa[order], (weight / weight.sum())[order]


sim = Simulation(Config())
sets = [(int(a), float(b), int(c)) for a, b, c in (s.split(":") for s in args.sets)]
results = [set_moments(*s, sim) for s in sets]
for (pdg, energy, count), (share, _, _) in zip(sets, results):
    print(f"pdg {pdg} {energy:g} GeV x {count}: light share per bin {np.round(share, 4).tolist()}", flush=True)
moments = np.mean([r[1] for r in results], axis=0)
cone = np.mean([r[2] for r in results], axis=0)
beta = 1.0 / (n_ref * cone)

components = []
for b, count in enumerate(args.components):
    kappa, weight = fit_bin(moments[b], count)
    components += [dict(bin=b, beta=float(beta[b]), kappa=float(k), prior=float(w))
                   for k, w in zip(kappa, weight)]
    print(f"bin {b}: beta {beta[b]:.5f}, kappa {np.round(kappa, 3).tolist()}, prior {np.round(weight, 4).tolist()}")

described = ", ".join(f"{'electrons' if pdg == 11 else 'photons' if pdg == 22 else f'PDG {pdg}'} "
                      f"of {energy:g} GeV ({count} showers)" for pdg, energy, count in sets)
basis = dict(
    name="electromagnetic shower, smeared directions",
    provenance=(
        f"Geant4 11.4 FTFP_BERT showers in water (lighthit-g4): {described}, charged steps with "
        "their light (Frank-Tamm integral along the step) and the spread inside each step "
        f"(lighthit.g4_source.StepSpread). Per bin of the effective beta: the Legendre moments "
        f"(l <= {L}) of the smeared step directions about the shower axis, averaged over the "
        f"{len(sets)} sets, fitted by a mixture of von Mises-Fisher distributions about the axis "
        f"({', '.join(map(str, args.components))} components per bin; least squares on the "
        f"moments, weights normalised in the bin). beta of a bin is 1/({n_ref:g} <1/(beta n)>) "
        f"with n = {n_ref:g}. scripts/shower_nodes/fit_basis.py."),
    beta_edges=edges.tolist(),
    components=components,
)
with open(args.out, "w") as f:
    json.dump(basis, f, indent=1)
    f.write("\n")
