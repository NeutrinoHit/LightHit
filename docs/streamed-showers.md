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

As `G4Shower.from_hdf5`: a step joins two consecutive vertices of one particle,
`beta` is the mean of their betas, `c0 = 2 pi alpha 1e9 * true path`,
`c2 = -c0/beta^2`; steps with zero chord or true path or with
`beta * reference_phase_index <= 1` are dropped. The earliest arrival uses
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
(`early_margin_ns` adds room). The origin of the event is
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

## lighthit-g4 sink

`lighthit_g4.LightSink(plan, threads=None, block=None)`; `Simulation.run(...,
light=sink, components=..., decay_components=..., tracks=..., particles=...)`
fills it (C++ backend). Light components: `components[k]` for primary `k`,
`decay_components[k]` for the decay products of primary `k` (`None`: as the
primary); every other particle has its parent's. `tracks=False` keeps no steps,
`particles="primaries"` keeps only the primaries and their daughters
(`decay_vertex` still works). Steps are collected in blocks of 2^18; a full
block is processed by worker threads while Geant4 fills the next one. The ring
of a block is summed in `RingConfig.chunks` chunks in a fixed order and the
cells are filled in step order, so the result does not depend on the threads.
The C++ code follows `_direct_ring_numba` and `emission_cells._keys` line by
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
every OM in flight (`_receiver_first_groups.prepare`, up to about 1 GB per
OM near the shower): peak 69-72 GB with 64 threads (185-198 s), 31.5 GB with 8 threads (478 s)
(single component, the hadronic cascade). `threads=` of `EventTransport` and
`ShowerTransport` bounds it. The sink itself held 17 GB (43 million finest
cells).

Two changes of 2026-11-26 found on this event apply to every route: the
near-field clamp of order >=2 evaluates all near portions in one parallel
pass (`near_field._portions_numba`; before, a Python loop over portions took
2065 s of a 2807 s run for 0.0013 pe), and the cubature rows of a pencil
group are allocated for the groups that need them (`prepare`); the hadronic
cascade alone took 185-198 s instead of 300 s on 64 threads.
