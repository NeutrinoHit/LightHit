# Streamed showers: the light of steps that are not kept

`lighthit.streamed`. A step generator can hand every charged step once to a
*light sink* and keep nothing per step. The sink of lighthit-g4
(`lighthit_g4.LightSink`, C++, filled while Geant4 runs) keeps, per light
component and per OM,

* the direct light (order 0) of `lighthit.direct_ring` (`direct-ring.md`),
  charge and bins, on a provisional clock;
* the earliest-arrival bound of `lighthit.event.common_time_origins`;
* the sums of the finest emission cells (`lighthit.emission_cells.cell_sums`).

`StreamPlan.of(kernel, vertices, axis=..., components=...)` holds what the sink
needs: the ring tables of the kernel, the clock and the cell frame.
`streamed_showers(plan, result)` gives one `StreamedShower` per component;
`ShowerTransport` and `EventTransport` take it in place of steps.
`stream_elements(plan, steps, component)` is the same sink on stored steps
(numba, the reference of the C++ sink).

```mermaid
flowchart TD
    A["Primary vertices and times"] --> B["Cell frame and provisional OM clocks"]
    B --> C["Sink"]
    D["Charged steps with component and family labels"] --> C
    C --> E["Direct bins and earliest arrival"]
    C --> F["Shower cell sums"]
    C --> G["Primary muon steps and family cell sums"]
    E --> H["Common event clock in whole-bin shifts"]
    F --> I["Shower transport"]
    G --> J["Muon transport"]
    H --> I
    H --> J
```

The [shower route notebook](../notebooks/shower_route.ipynb) draws the
shower cells, primary muon steps and muon family cells of one mixed event
(it needs the prepared glass bundle).

```python
from lighthit.event import EventTransport, SourceComponent
from lighthit.streamed import StreamPlan, streamed_showers
from lighthit_g4 import Config, LightSink, Simulation

transport = EventTransport(kernel)
plan = StreamPlan.of(transport.shower_route().kernel, vertex, axis=direction, components=3)
sink = LightSink(plan)
sim = Simulation(Config(tau_decayer="pythia", center_m=vertex))
event = sim.run(primaries, light=sink, components=[0] * 5 + [1],
                decay_components=[None] * 5 + [2], tracks=False, particles="primaries")
showers = streamed_showers(plan, event.light)
response = transport([SourceComponent("shower", s) for s in showers])
```

## Steps

As `G4Shower.from_hdf5`: a step joins two consecutive vertices of one particle; its light is the
Frank-Tamm integral along the step (`lighthit.g4_source.step_light`): the
Lorentz factor, linear in the true path, runs between the values given by the
betas of the two vertices, the step radiates up to the point where
`beta * reference_phase_index` reaches 1, `c0 = 2 pi alpha 1e9 * radiating
path`, `c2 = -c0 <1/beta^2>` (closed form) and `beta =
<1/beta^2>^(-1/2)`; steps with zero chord or true path, or whose start is
below the threshold, are dropped. The earliest arrival uses
these steps; order 0 and the cells use those with `beta * n_max > 1` (`n_max`
the largest phase index of the kernel's wavelength nodes), as the shower
route does.

## Clock

The bins of order 0 need the origin of every OM while the steps are made,
before the earliest arrival is known. The sink bins on the provisional origin
`P_j = min_v (t_v + |y_j - x_v| n_g / c)` over the primary vertices
`(x_v, t_v)` (`n_g` the smallest group index of the kernel's wavelength nodes)
with `margin` extra bins before the window. Light moves no faster than `c`,
so the earliest arrival `E_j >= t_v + |y_j - x_v| / c` and
`P_j - E_j <= |y_j - x_v| (n_g - 1) / c`, which `margin` covers
(`early_margin_ns` adds room; the margin is
`m = ceil((max_j |y_j - x_v*| (n_g - 1)/c + early margin) / w) + 1`, the
last bin absorbing the rounding guard of `ceil`). The bound holds at the
vertex `v*` that minimises `t_v + |y_j - x_v|/c`, so the margin takes the
distance of that vertex; it is the nearest vertex when the vertex times are
equal, while for different times a later vertex can be nearer. The origin of the event is
`O_j = P_j - k_j w`, `k_j = max(0, ceil((P_j - E_j) / w))`, `w` the bin width:
a lower bound of the earliest arrival within one bin of it, on which the
order-0 bins are exact (whole-bin shifts). `common_time_origins` keeps this
clock and moves it earlier by whole bins where a stored source of the same
event arrives earlier; `StreamedShower.direct(origins)` reads order 0 on any
`P - k w` within the margin. The stored-step route on the clock `O` gives the
same order 0 (below).

## Cells

The cell frame is fixed before the event: the first vertex, the given axis
(the direction of the primaries) and the earliest vertex time as the delay
origin. The centre and the delay origin only shift the bin boundaries of
`EmissionCells.levels`. The sink keeps the finest level (`levels[0]`) as sums of
`c0`, `c2` and the `c0`-weighted midpoint, direction, mid time, length,
duration and direction products (`emission_cells.SUM_COLUMNS`), so a cell's
spectrum, effective `1/beta^2 = -sum c2 / sum c0`, mean position, time and
direction covariance (the stencil) are those of its steps.
`emission_cells.merge_sums` runs the levels of `EmissionCells` on these cells:
a finest cell with at least `min_fraction` of the light is kept, the others
pass on whole, keyed at the next level by their light-weighted position,
direction, emission delay and `1/beta`. `merge` passes the steps of such a cell
on one by one; with every finest cell kept both give the same cells (test).
A streamed shower always uses its cells (`min_reduction` needs the steps).

## Muons

A muon goes through the muon route (`muon-route.md`) with its steps not kept
either. Every step carries a *family*: 0 for showers; for a muon, -1 for the
muon's own steps and, for every other step, the uid of the daughter of the
muon it descends from, or `SOFT_FAMILY` (2^62) when that daughter is an
electron, positron or gamma of total energy below `StreamPlan.of(soft_family_GeV=0.1)`
not made in a nuclear process or a decay (the soft halo, one family, so its
cells merge; the muon route puts these steps into its soft packets in any
case). The sink keeps the steps of family -1 as they are
(`kept_steps`, columns `KEPT_COLUMNS`: the primary of the muon route, its
polyline and atlases), leaves them out of the cells and adds the family as the
last (eighth) column of the cell key; `merge_sums` keeps the family at every
level, so a cell never holds steps of two families, and its elements carry the
family as `uid`. Family 0 everywhere leaves the cells of a shower as they were.
A cut of 0.03 or 0.3 GeV instead of 0.1 changes a charge of muons of 300 GeV and
1 TeV by at most 1.6e-4 and a time bin by 8.1e-4 of the Poisson error
(`muon-route.md`, "What the settings are worth").

`streamed_sources(plan, result, muons={k: (particles, primary_uid)})` makes
component `k` a `StreamedMuon` (a `StreamedShower` with `ancestry` and
`primary_uid`): elements are the muon's steps (`uid = primary_uid`) followed by
the cells of its families; the family table of the muon route has
`element_family` equal to `uid` and the roots (the daughters of the muon:
`uid`, `pdgid`, total energy, start, time, creator) from the particle table of
lighthit-g4 (`family_roots`; `particles="primaries"` lists them). The muon
route partitions these elements as it partitions steps (late, shower, soft,
general packets; the 100 m axial pieces of order 1); order 0 and the event
clock come from the sink (`MuonTransport` passes them to
`transport_joint_muon(direct=...)`). `SourceComponent("muon", muon)` takes
ancestry and primary uid from it. `particle_ancestry(particles, uids,
primary_uid)` is the same family table for stored steps from a full particle
table (the reference of the check below).

```python
plan = StreamPlan.of(transport.muon_route().kernel, vertex, axis=direction)
sink = LightSink(plan)
event = sim.run([Primary(13, 10000.0, vertex, direction)], light=sink, families=[True],
                tracks=False, particles="primaries")
(muon,) = streamed_sources(plan, event.light, muons={0: (event.particles, 1)})
response = transport([SourceComponent("muon", muon)])
```

## lighthit-g4 sink

`lighthit_g4.LightSink(plan, threads=None, block=None)`; `Simulation.run(...,
light=sink, components=..., decay_components=..., tracks=..., particles=...)`
fills it (C++ backend). Light components: `components[k]` for primary `k`,
`decay_components[k]` for the decay products of primary `k` (`None`: as the
primary); every other particle has its parent's. `tracks=False` keeps no steps,
`particles="primaries"` keeps only the primaries and their daughters
(`decay_vertex` still works). `families[k]` true labels the steps of primary
`k` and its descendants as above (Muons); a decay product moved to another
component by `decay_components` has family 0. A primary with its family
flag needs a light component of its own: no other primary and no
`decay_components` entry may use it (the run refuses before Geant4 starts). Steps are collected in blocks of 2^18; a full
block is processed by worker threads while Geant4 fills the next one. The ring
of a block is summed in `RingConfig.chunks` chunks in a fixed order and the
cells are filled in step order, so the result does not depend on the threads.
The C++ code follows `_direct_ring_numba`, `_near_ring_numba` and `emission_cells.cell_keys` line by
line; against `stream_elements` on the same steps (tests of both packages):
equal step, pair and test counts and cell keys, charges and bins within
1e-14 relative.

## Measured: pseudo nu_tau CC 200 TeV

`scripts/route_speed/nutau_stream.py`, VM80 (64 cores), glass tables of the
kit, 2026-11-26. The event of 2026-11-25 (E_nu = 200 TeV, y = 0.25: five hadrons
of 50 TeV, tau of 150 TeV, Pythia 8 tau decay, seed 589) placed in cluster 0
(its centre plus (-15, 10, -60) m); light components: hadronic vertex, tau with
its own secondaries, tau decay products (34,545,991 / 3,116 / 60,513,182
steps; the tau flies 27.1 m).

| | streamed (light sink) | stored steps |
|---|---:|---:|
| Geant4 | 387 s, peak 17.2 GB, no steps kept | 509 s with the steps; file 17.8 GB, 156,494,989 rows |
| reading the steps | - | 81 s |
| emission cells | finest 17.2 M / 2,151 / 25.9 M cells -> 506,852 / 2,243 / 526,525 elements, 58 s | inside the route |
| `EventTransport`, 64 threads | 724 s | 1130 s |
| peak memory of the LightHit process | 83 GB | 90 GB |

Both on the clock of the streamed event. The same 170 OMs are active.
Against the stored steps: order 0 equal (OM L1 4e-15, bin L1 1.3e-14),
order 1 bias -0.08 %, OM L1 0.11 %, bin L1 1.5 %; order >=2 bias +0.19 %,
OM L1 0.20 %, bin L1 0.42 % (the difference of the two cell cascades). The
light of both Geant4 runs is the same bit for bit. 224 OMs have estimated
light beyond 300 m (at most 7e-4 pe, not computed), one OM is crossed by
source points (order 1 leaves those out for it, order >=2 uses the near-field
clamp, 0.0013 pe).

Memory of the LightHit process on this event: about 18 GB before the route
(the sink result and the cell cascade), then order 1 holds the groups of
every OM in flight (`_receiver_first_groups.pencil_groups`, up to about 1 GB per
OM near the shower): peak 69-72 GB with 64 threads (185-198 s), 31.5 GB with 8 threads (478 s)
(single component, the hadronic cascade). `threads=` of `EventTransport` and
`ShowerTransport` bounds it. The sink itself held 17 GB (43 million finest
cells).

Two changes of 2026-11-26 found on this event apply to every route: the
near-field clamp of order >=2 evaluates all near portions in one parallel
pass (`near_field._portion_spectra`; before, a Python loop over portions took
2065 s of a 2807 s run for 0.0013 pe), and the cubature rows of a pencil
group are allocated for the groups that need them (`prepare`); the hadronic
cascade alone took 185-198 s instead of 300 s on 64 threads.

## Measured: muons through the sink

`scripts/route_speed/muon_stream.py`, VM182 (Xeon Gold 5218, cores 0-15 of
32 shared with other jobs, so the times are only comparable within one row),
glass tables of the kit, 2026-11-28. An upward muon (direction (0.3, -0.2,
0.93)) starts 400 m before cluster 0 and passes 15 m from its centre; seed
41. The same Geant4 event through the sink with families and with its steps
and full particle table (reference: `particle_ancestry` and the muon route on
the steps), both on the clock of the streamed event; numba compiled before.

| event | threads | Geant4 steps | streamed elements | order 1: bias, OM L1 | order >=2: bias, OM L1 | total: bias, worst OM | LightHit streamed / stored | peak streamed / stored |
|---|---:|---:|---:|---|---|---|---:|---:|
| mu 1 TeV | 16 | 284,555 | 286,717 | -0.13 %, 0.54 % | -0.002 %, 0.03 % | -0.04 %, 0.7 % | 477 / 682 s | 7.6 / 8.2 GB |
| mu 7 TeV | 8 | 1,168,150 | 546,616 | -0.18 %, 0.73 % | -0.03 %, 0.09 % | -0.05 %, 1.2 % | 1254 / 1424 s | 8.3 / 10.2 GB |
| mu 10 TeV | 16 | 5,791,102 | 466,650 | -0.23 %, 0.80 % | -0.02 %, 0.14 % | -0.08 %, 2.6 % | 1890 / 3370 s | 9.0 / 15.0 GB |
| nu_mu CC: mu 7 TeV + pi+ 3 TeV | 16 | 2,500,149 + 1,934,596 | 507,191 + 180,424 | -0.53 %, 0.84 % | -0.03 %, 0.16 % | -0.17 %, 2.1 % | 2493 / 2371 s | 19.2 / 20.7 GB |

Order 0 is equal in every event (OM L1 below 5e-15) when the ring takes the
stored steps one by one, `RingConfig(cells=None)`; with its cells of wide steps
(`docs/direct-ring.md`) an OM differs by at most 5e-4. The streamed elements of
a muon are its own steps (44,648-45,680) and the cells of its families
(236-452 families; the soft halo, 73,000-79,000 finest cells, is one of them).
At 1 TeV the cells do not reduce the elements: the halo and the small showers
leave about one finest cell per step. The pi+ of the nu_mu event showers 400 m
before the cluster: alone (`pi3`, the shower route) it gives 0.013 pe on one
OM, so the order-1 difference of that event is the muon's. Geant4 takes the
same time with the sink and with the steps within 2 s (1.3-30.6 s). In the
mu 7 TeV run one OM is active in the stored event only (expected charge at
the threshold). The mu 7 TeV and pi+ runs are on this release; the other
three ran before decay electrons were taken out of the soft family, which
changes nothing here (no muon stops in the water).
