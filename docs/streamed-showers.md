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
showers = streamed_showers(plan, event.light, release_cells=True)
response = transport([SourceComponent("shower", s) for s in showers])
```

`release_cells=True` frees the finest cells of a component as soon as its elements
are made: `event.light["cell_key"]` and `["cell_sums"]` then hold None. The light, the
bins and the earliest arrivals stay. Without it the cells live as long as `event`.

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

The memory in this table is that of 2026-11-26. The next section has the present one.

Two changes of 2026-11-26 found on this event apply to every route: the
near-field clamp of order >=2 evaluates all near portions in one parallel
pass (`near_field._portion_spectra`; before, a Python loop over portions took
2065 s of a 2807 s run for 0.0013 pe), and the cubature rows of a pencil
group are allocated for the groups that need them (`prepare`); the hadronic
cascade alone took 185-198 s instead of 300 s on 64 threads.

## Memory of an event of 200 TeV

The pseudo nu_tau of the table with the tables of the Baikal bundle, 288 OMs, on
2026-12-28: 118,202,914 steps (43,746,672 / 4,077 / 74,452,165), 60,280,336 finest
cells (25,830,953 / 3,105 / 34,446,278) and 586,866 elements; server with two Xeon Gold
5218, 8 threads. GB is 2^30 bytes of the process's own memory (`RssAnon`). The tables
mapped from the disk are apart: 4.4-6.5 GB were resident, which the system takes
back when it needs them. The stages after the first read the cells from a file, so
they do not hold what Geant4 leaves.

| Stage | Peak before, GB | Peak now, GB | Grows with |
|---|---:|---:|---|
| Geant4 and the light sink | 25.8 | 13.9 | finest cells, 200 bytes each |
| cells to elements, with the cells in memory | 20.4 | 11.5 | finest cells |
| order 1: pencils of the largest component | 25.6 | 11.7 | elements: 56,318,339 pencils of 144 bytes from 285,888 elements |
| order 1: pencils and groups | 28.9 | 11.7 | the same, and groups of one OM per thread |
| source of order >=2 | 17.6 | 5.6 | elements |
| order >=2 | 16.7 | 4.4 | OMs and time bins |

The answer has the same bits before and after. What was done:

* the sink moves its cells to numpy instead of copying them
  (`LightSink.take_result`, used by `Simulation.run`);
* `release_cells=True` lets the finest cells go as they are merged, and `merge_sums`
  computes their coordinates and keys by blocks;
* a pencil takes 144 bytes instead of 240, and the table of the pencils is in memory
  once (`order1.md`);
* a table of groups has two integers per key instead of five and half the bytes per slot,
  and the first table of an OM is freed before the means of the second are made; an
  acceptance without the cubic term, unlike that of Baikal, needs 29 columns of 49;
* the time-contiguous copy of the first-entry tables, 3.6 GB, is made only when it
  takes at most 1/16 of the free memory (`receiver_first_atlas.TIME_LAYOUT_SHARE`).

Geant4, the cells and the transport in one process, the way of the example at the top
of this page, under a hard limit of the memory of the process without swap
(`systemd-run --scope -p MemoryMax=16G -p MemorySwapMax=0`; the limit counts the mapped
tables too):

| Limit, GB | Threads | Peak of the own memory, GB | Same bits |
|---:|---:|---:|---|
| 32 | 12 | 17.4 | yes |
| 16 | 8 | 14.4 | yes |

Before, the finest cells (11.2 GB) lived as long as the event, beside the 28.9 GB of
the transport. The time is not longer: a tau neutrino of 1 TeV takes 113.6 s instead of
119.7-119.9 s on 8 threads, and 118.2 s without the copy of the tables.

A thread holds the groups of one OM. The transport of the hadronic cascade alone takes
11.1 GB with 8 threads, 13.2 GB with 16 and 16.7 GB with 32, that is 0.2-0.3 GB per
thread, and gives the same bits: `threads=` of `EventTransport` bounds it. With 8 threads
the largest part is the sink, so the number of finest cells decides whether an event
fits: 60 million took 14.4 GB of the 16.

## Measured: muons through the sink

`scripts/route_speed/muon_stream.py`, a server with two Xeon Gold 5218 (32 cores),
tables `baikal-2021`, 288 OMs, 2026-12-26. An upward muon (direction (0.3, -0.2,
0.93)) starts 400 m before cluster 0 and passes 15 m from its centre; seed
41. The same Geant4 event through the sink with families and with its steps
and full particle table (reference: `particle_ancestry` and the muon route on
the steps), both on the clock of the streamed event; numba compiled before. The
first event shared the server with other jobs and the 7 TeV and nu_mu events ran
side by side, so the times are only comparable within one row.

| event | threads | Geant4 steps | streamed elements | order 1: bias, OM L1 | order >=2: bias, OM L1 | total: bias, worst OM | LightHit streamed / stored |
|---|---:|---:|---:|---|---|---|---:|
| mu 1 TeV | 6 | 349,701 | 305,150 | +0.06 %, 0.08 % | -0.0005 %, 0.007 % | +0.006 %, 0.6 % | 117 / 61 s |
| mu 7 TeV | 12 | 2,011,614 | 379,621 | -0.03 %, 0.15 % | +0.0005 %, 0.001 % | -0.006 %, 1.0 % | 127 / 122 s |
| mu 10 TeV | 20 | 2,404,089 | 369,067 | +0.02 %, 0.12 % | +0.0002 %, 0.001 % | +0.005 %, 0.6 % | 98 / 110 s |
| nu_mu CC: mu 7 TeV + pi+ 3 TeV | 12 | 1,587,528 + 2,380,066 | 377,071 + 140,406 | -0.007 %, 0.09 % | -0.0001 %, 0.001 % | -0.001 %, 0.7 % | 264 / 163 s |

The bias of order 1 has no common sign. In November it was -0.13 to -0.53 % and
the OM L1 0.5 to 0.8 %; since then the packets of the muon keep the spread of the
directions of their steps, and the water of the tables has changed as well.

Order 0 agrees to rounding at 1 and 7 TeV. In the other two events the cells of wide steps
(`docs/direct-ring.md`) differ, OM L1 6e-5 at 10 TeV and 5e-7 in the nu_mu event.
The streamed elements of a muon are its own steps (44,584-45,581) and the cells of its
families (258-470 families; the soft halo, 111,000-120,000 finest cells, is one of
them). At 1 TeV the cells hardly reduce the elements: the halo and the small showers
leave about one finest cell per step. The peak memory of the process is 16-18 GB
for a muon and 29 GB for the nu_mu event. Geant4 takes 5-19 s with the sink and
1-16 s with the steps. At 1 TeV one OM is active in the stored event only (expected
charge at the threshold).
