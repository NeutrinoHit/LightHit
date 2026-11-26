# Order 1 on the glass route and the muon route settings

Settings of the first-entry order 1 (`receiver_prompt.grouped_order1`, used by
the shower route and by the muon secondaries) and of `MuonTransport`, with the
measurements behind their defaults. Order 0 and the emission cells:
`direct-ring.md`.

## Width cubature of a pencil group

A pencil group is evaluated at its mean geometry; its angular width is
integrated by a 3 x 3 Gaussian cubature when the group's angular variance
exceeds `covariance_tolerance * (theta^2 + (R/r)^2)`
(`_receiver_first_groups.prepare`). The tolerance was `1/smoothing_factor^2 =
1/36`. The order-1 kernel is convex in theta, so a group evaluated at its mean
angle without the cubature carries less light than the mean of its members;
with 1/36 the order 1 of every shower checked is 0.31-0.40% low against the
converged value (tolerance 1e-4, which agrees with 1e-3 within 0.003%).
`PromptConfig.fine_covariance_tolerance` sets the tolerance of the detailed
pass (None: the former 1/36); the shower route and `MuonTransport` use 1e-3.

## Parent pixels

`PromptConfig.fine_parent_pixel_face` (0: off) sums the detailed pencils of
every position cell also into the pixels of a coarser cube face (it must
divide `pixel_face`). For an OM a parent stands for its children when its
direction is farther from the OM cone than `fine_parent_smoothing` times its
angular spread and the emission times of its children spread (rms) by at
most `fine_parent_time_spread_ns`; otherwise its children are grouped as
before (`prompt.compress(_parent_pixel_face=...)`,
`_prompt_screen.pack_pencils`, the hierarchy branch of `prepare`). The time
condition matters for hadronic showers: without it the order-1 bins of a
100 GeV pi+ differed by 0.32% from the converged ones, with it by 0.005%.
The shower route uses face 12 (fused pencils: face 96), the muon route face
16 (fused pencils: face 64), both with smoothing 25 and 1 ns.

## Muon route (`MuonTransport`, `muon.api.route_config`)

* `ballistic_method="ring"`: order 0 of every OM, charge and bins, from
  `direct_ring` on the original steps; detectors where the ring does not
  apply use the first-entry order 0.
* `ge2_fold=True`: the secondary >=2 of elements whose beta the prepared band
  fold (`ge2_band_fold` of `muon-data.json`, the shower route's fold)
  represents within `ge2_fold_tolerance = 1e-2` (relative column residual,
  `BandFold.residual`; it exceeds 1e-2 only below beta = 0.76) is compiled in
  the fold's three node bands and applied with the folded kernels; the other
  elements keep every wavelength node. The fold is checked as for the
  primary (`joint_muon.secondary_fold`).
* Joining the prompt secondary packets into 100 m pieces along the muon for
  the secondary order 1 was tried and dropped: 44% less order-1 time, but
  0.17% OM L1 and 0.32% bin L1 against the exact secondary order 1, against
  0.003% for the packets (Measured, below). Emission cells do not reduce the
  secondaries of a muon either (about one step per cell).
* `first_prompt`: the order-1 settings above, face 16.

`JointMuonConfig()` itself keeps the former choices.

## Measured

Order 1 of the shower route on the same steps and clock against the converged
order 1 (no parents, width tolerance 1e-4), glass tables of the kit, VM80
(`scripts/route_speed/order1_settings.py`, 2026-11-26):

| Event | Former: bias, bin L1 | Current: bias, OM L1, bin L1 |
|---|---|---|
| e 100 GeV | -0.37%, 0.39% | +0.0005%, 0.003%, 0.005% |
| e 1 TeV | -0.39%, 0.40% | +0.0001%, 0.004%, 0.005% |
| e 10 TeV | -0.39%, 0.40% | +0.0001%, 0.003%, 0.004% |
| pi+ 100 GeV | -0.31%, 0.32% | +0.003%, 0.003%, 0.005% |
| pi+ 1 TeV | -0.39%, 0.39% | +0.001%, 0.003%, 0.004% |
| nu_e CC | -0.35%, 0.37% | +0.002%, 0.004%, 0.005% |

The active sets are the same in all three. Orders 0 and >=2 do not change.

Order-1 time (`order1_eval`, detailed pass) on VM80, one thread, warm, one run
after another: former / width tolerance 1e-3 only / current (tolerance and
parent pixels).

| Event | Former | Tolerance only | Current | Whole route, former -> current |
|---|---:|---:|---:|---:|
| e 100 GeV | 9.6 s | 10.2 s | 6.4 s | 23.2 -> 20.4 s |
| e 1 TeV | 32.8 s | 34.2 s | 20.0 s | 80.0 -> 66.8 s |
| pi+ 100 GeV | 20.5 s | 21.4 s | 17.0 s | 57.1 -> 54.6 s |
| pi+ 1 TeV | 137.3 s | 145.7 s | 120.2 s | 303.2 -> 289.4 s |
| nu_e CC | 12.7 s | 13.4 s | 9.3 s | 37.2 -> 34.5 s |

(e 1 TeV: separate run of the same three settings; there the time limit of
the parents was 1 ns as in the default.)

Whole shower route, VM80 (64 cores), warm, `ShowerConfig()` of 2026-11-25
(commit 05433ba: ring order 0, emission cells) -> current:

| Event | 1 thread | 16 threads | 64 threads |
|---|---:|---:|---:|
| e 100 GeV | 24.2 -> 21.2 s | 5.0 -> 4.9 s | 6.7 -> 6.1 s |
| e 1 TeV | 83.0 -> 69.0 s | 15.3 -> 12.7 s | 20.2 -> 12.9 s |
| e 10 TeV | 346.1 -> 280.2 s | 68.0 -> 39.7 s | 70.1 -> 35.5 s |
| pi+ 1 TeV | 302.1 -> 289.4 s | 38.0 s | 34.8 s |

The route of LightHit 0.3.0a9 on the glass tables took 339 s (e 1 TeV) and
3227 s (e 10 TeV) on one thread of the same machine. Besides order 1 the
current times contain three exact rewrites: emission cells found by hashing
(`emission_cells._cell_index`; e 10 TeV 30 s -> 5 s), the axial-basis deposit
in at most `channels / 16` blocks (`_shower_basis.compile_axial_slices`) and the
basis compile of small parts (delayed groups) on fewer threads
(`shower.ge2.node_sources`, pi+ 1 TeV at 64 threads 21 s -> 14 s).

Muons, VM80, one thread, warm (`scripts/route_speed/muon_settings.py`):

| Muon | Former wall | Current wall | Order 0 | Secondary Q1 (CPU) | Secondary >=2 |
|---|---:|---:|---:|---:|---:|
| 1 TeV (`muon-1TeV-check`, 293,729 steps) | 400.9 s | 263.8 s | 33.9 -> 2.5 s | 154.8 -> 154.2 s | 146.0 -> 42.8 s |
| 100 GeV | 118.0 s | 107.3 s | 6.9 -> 0.6 s | 30.3 -> 29.9 s | 23.3 -> 8.1 s |

Against the former settings the current order 1 is +0.24% (1 TeV) and +0.08%
(100 GeV) higher, the width tolerance; order >=2 differs by 0.0001-0.0002% in
OM charge and 0.0007-0.0014% in bins. Against the exact secondary order 1
(packets without omission, width tolerance 1e-4; VM80, 16 threads, 1 TeV) the
former order 1 is -0.24% (OM L1 0.24%, bin L1 0.24%) and the current one
-0.0004% (OM L1 0.0013%, bin L1 0.0028%). The ring order 0 against the
first-entry order 0 (1 TeV, Mac): charge L1 0.022% (OMs above 1e-3 pe), bin
L1 0.36% on the 9 OMs above 0.05 pe. Variants one at a time (1 TeV, VM80, one
thread, fold tolerance 1e-3): ring 374.7 s, fold 324.4 s (secondary >=2
67.1 s), packets joined into 100 m pieces 382.5 s (secondary Q1 135.0 s;
rejected for its accuracy, above).
