# The secondaries of a muon

Most charged steps of a Geant4 muon are not its own. The 200 GeV muon of the
notebook below leaves 22 954 steps over 110 m of water: 4289 of the muon,
18 665 of 3872 families of secondaries (delta electrons, the showers of its
bremsstrahlung photons and pairs, hadronic and decay products). The muon
route (`muon-route.md`, fine evaluation) groups them into packets and
computes order 1 and orders >= 2 packet by packet. Four modules do it:

| Step | Module | What it gives |
|---|---|---|
| packets | `muon/muon_packets.py` | the steps grouped by ancestry, every step exactly once |
| order 1 | `muon/secondary_first.py` | order 1 of every packet by the grouped order-1 algorithm, summed |
| order 1 with omission | `muon/secondary_skip.py` | the same parts, weak packets left out under a certificate |
| order 1 of the halo | `muon/halo_line.py`, `muon/line_light.py` | order 1 of the electromagnetic families below 1 GeV, as one luminous line along the muon |
| source of orders >= 2 | `muon/joint_source.py` | the steps of a packet in sparse cells with the exact moments of their Cherenkov cones |

The formulas of every step are in the module docstrings (Why, Notation,
Method). Tests: `tests/test_muon_packets.py`, `tests/test_secondary_first.py`,
`tests/test_muon_axial_first.py`, `tests/test_packet_skip.py`, `tests/test_halo_line.py`, `tests/test_line_light.py`,
`tests/test_joint_source.py`, `tests/test_figures_muon_secondaries.py`.

```mermaid
flowchart LR
    S["steps of the event<br/>and their families"] --> P["packets<br/>primary, shower, general,<br/>late, soft, unknown"]
    P --> R["route: showers and general<br/>from 1 GeV stay,<br/>the rest in 100 m pieces"]
    R --> F["order 1<br/>one grouped call<br/>per packet and unit"]
    P --> H["order 1 of the halo<br/>electromagnetic families<br/>below 1 GeV as one line"]
    P --> J["joint source per packet<br/>cells in z, mu, tau, x, y<br/>cone moments per band"]
    J --> G["orders >= 2<br/>point Green function<br/>(point_ge2_blas)"]
```

## Packets

`partition_muon(elements, ancestry, primary_uid=..., config=PacketConfig())`
takes the family of every step (the daughter of the muon it descends from,
`lighthit.streamed.particle_ancestry`) and the roots of the families:

1. the axis of the muon, the light-weighted mean direction of its steps, and
   `z` of every step along it; the muon's steps are the packet `primary`;
2. a family missing from the table is one packet `unknown`;
3. steps later than `prompt_delay_ns` = 10 ns after the light cone of their
   root, `d = t - t_f - |m - x_f|/c`, form `late` packets of their family,
   one per `late_cell_ns` = 20 ns of `d`;
4. a family whose root is e+-, gamma, not made by a nuclear process and of at
   least `shower_energy_GeV` = 0.1 GeV is one `shower` (a compact
   quasi-shower); a softer electromagnetic family goes to the soft halo; any
   other family is one `general` packet;
5. the soft steps are grouped in cells of `soft_cell_m` = 5 m along the muon
   and 20 ns after its front, `t - t_0 - z/c`, one packet `soft` per cell.
   A family whose root starts more than `prompt_delay_ns` after the front (the
   electron of a stopped muon) has soft packets of its own, marked `born_late`;
6. every step is checked to be in exactly one packet.

A packet keeps the original steps: positions, directions, velocities,
clocks and light. The four scales are settings of the route, not
measurements (see "Numbers to measure"); `shower_energy_GeV` equals
`StreamPlan.of(soft_family_GeV=0.1)`, so the soft halo of a streamed muon
is the soft groups here. In the notebook the event gives 42 packets: the
primary, 19 showers (the largest from a 2.4 GeV root, 2349 steps) and 22
soft groups; it has no hadronic, late or unknown family.

For order 1 the route (`first_source='axial'`) regroups the packets
(`axial_packets`): the shower and general packets whose root has at least
`first_axial_family_GeV` = 1 GeV stay, every other secondary step is cut
into pieces of `first_axial_m` = 100 m along the muon (`axial_pieces`).
The measurements are made by `scripts/route_speed/muon_split.py`. In the notebook this
leaves 2 showers and 2 pieces.

The electromagnetic families below `first_halo_GeV` = 1 GeV join neither:
the route takes them out (`left_out` of `axial_packets`) and computes their
order 1 as one line ("The halo as a line").

## Order 1

`evaluate_secondary_first(kernel, full_source, packets, receiver_indices,
time_origin_ns, ...)` computes, per packet `p` and unit `u` of bands (one
per band, or with `fuse_bands` a fused unit of the steps above threshold in
every band followed by one unit per band for the others):

    E_pu   steps of p that emit in u, cone frozen at n_u
    J_pu = {j : |x_j - c_pu| - r_pu <= R}       OMs within R of the support sphere
    eps_pu = sum_{b in u} (eps/B) C0(E_pu) / C0_b
    q1 = sum_p sum_u q1_pu                      grouped prompt.order1 at J_pu

For one packet and spectral unit, the compressed pencils, angular cells
and table rows are shared by all selected OMs. Each OM forms its own
groups, chooses time grids within its budget and writes one row of bins.
The full-spectrum charge stays with its packet. The bands read that charge
when computing their allowances. Packets and bands contribute to the sum
in input order.

`C0_b` is the light `c0` of all steps above threshold at node `b`, the
muon's included. The packets are disjoint and a step emits in band `b` in
exactly one unit holding `b`, so the budgets of the secondaries add to at
most `eps` (`test_budgets_of_the_parts_add_to_at_most_epsilon`); the support
sphere holds every point of every chord
(`test_the_support_sphere_holds_every_point_of_every_chord`). A packet alone
gives exactly the `prompt.order1` of its steps
(`test_one_packet_equals_prompt_order1_of_its_steps`, bit for bit).

The time budget of a band in the grouped algorithm adds `1e-3 |Q_j| / B`
(`receiver_prompt.COMMON_CHARGE_BUDGET`), `Q_j` the last full-spectrum
charge of OM `j` stored on the kernel (`kernel._first_entry_common_charge`).
Every packet has its own `Q_pj`, zero at its first unit: its fused unit sets
it and its band units read it; without fusion it stays 0. After the call the
kernel keeps the array of the last packet. So the time budget of a band unit
depends on the full-spectrum charge of its own packet only, one array per
packet.

With `skip_epsilon > 0` (`first_source='packets'`, the default of
`JointMuonConfig` but not of `MuonTransport`) weak packets are left out
under a certified bound (`muon/secondary_skip.py`, bounds in `muon/packet_skip.py`): unit by unit, the packets
with the largest bounds covering `skip_seed_fraction` of the sum of the
bounds of an OM are computed first, others are left out while the sum of
their bounds stays below `skip_epsilon` times that computed charge.

Accuracy: on 4 OMs of the 1 TeV muon, the packets reproduce the order 1 of
the secondaries computed element by element within 0.68 % in charge and
1.35 % in bin L1 (`experiments/ideas/muon-packets.toml`, measured with the
former per-node packet sum `order1_packets`). The grouping itself converges
(`scripts/route_speed/muon_split.py`).

## The halo as a line

Delta electrons follow `dN/dT ~ 1/T^2`, and the path and the light of an
electron grow about in proportion to `T`, so every decade of energy shines
about equally. A muon of 100 GeV knocks out some 8 electrons of 1-20 MeV per
metre; with the electrons that these and their photons set free there are some
17. Around the track they are an almost
uniform glow with one angular distribution, and computing order 1 of each of
them repeats one answer thousands of times. `muon/halo_line.py` takes the
electromagnetic families below `first_halo_GeV` together:

1. `halo_steps`: the `soft` packets and the showers with a root below
   `first_halo_GeV`. Hadronic, late and unknown packets stay in the pieces,
   and so does a family born late: the line has the clock of the muon;
2. `compile_halo_line`: the steps of this event give the photons of every
   band, the share of the light `Lambda(z)` along the muon and the angular
   distribution `W(cos theta)` to it, averaged over the azimuth;
3. `line_order1`: the factors `1/s^2` and `1/rho^2` of the paths before and
   after the scattering cancel against the volume element. Order 1 becomes a smooth
   integral over the line, the scattering angle, the place of the scattering
   and one azimuth, with no tables. The formula is in the docstring.

Order 0 of the halo is exact for every step, and orders >= 2 keep the joint
sources of the packets.

Two properties of the single electrons are lost: their azimuth, and the change
of `W` along the track, since one `W` serves the whole muon. The notebook
separates them on rings of 12 OMs around its 200 GeV muon, 10 m below the
centre of the water. Order 1 of the halo, every step against the line:

| Radius of the ring, m | 5 | 12 | 25 | 40 |
|---|---:|---:|---:|---:|
| Spread of the steps over a ring, % | 8.0 | 5.0 | 4.8 | 8.2 |
| Line over the mean of the ring - 1, % | +15.0 | +5.1 | -11.7 | +4.4 |
| The same in cells of 2 m with their own `W`, % | 0.0 | -1.0 | -1.1 | +0.2 |

![](figures/muon_secondaries/06-halo-against-steps.png)

In cells the line returns to the mean, so the integral is right and the rest is
the fluctuation of one event. The route keeps one `W`: the azimuth alone
leaves an error of the same size. In the response of an OM the error is
diluted by order 0, which is exact, and by the light of the muon itself.

Against the same events with every step in order 1 (Baikal-GVD cluster,
14 cores, `first_halo_GeV` = 0 and 1):

| Muon | Wall, s | CPU, s | Total charge | Charge of an OM, median / largest error | Largest error over `sqrt(Q)` | 2 ln L |
|---|---|---|---|---|---|---|
| 100 GeV along a string | 52 -> 42 | 277 -> 133 | +0.05 % | 0.4 % / 1.1 % | 0.02 | 0.033 |
| 1 TeV, 1.5 m from a string | 119 -> 68 | 886 -> 362 | +0.02 % | 0.3 % / 5.0 % | 0.03 | 0.053 |
| 100 GeV, 20 m from a string | 29 -> 15 | 147 -> 44 | +0.1 % | 1.1 % / 3.4 % | 0.01 | 0.011 |
| 100 GeV, inclined | 24 -> 19 | 100 -> 43 | -1.1 % | 0.5 % / 2.0 % | 0.05 | 0.009 |

Compare times within a row: the runs of this table and of the cone table in
`muon-primary-transport.md` are separate series. `Q` is
the charge of the OM in pe, `sqrt(Q)` its Poisson fluctuation.
The errors of an OM are over the OMs above 0.1 pe (third row: above 0.01 pe).
The OMs above the threshold are the same in both answers.

`2 ln L` is twice the log-likelihood ratio of the two answers, summed over
the OMs and 5 ns bins, with the exact answer as the Poisson mean: the number
that tells whether data can distinguish them. Values far below 1 mean that
the difference is hidden in the fluctuations of the photoelectrons. The
inclined muon loses 0.12 pe of 6.2 pe at one OM: single electrons of 0.1-1 GeV
fly towards it.
`first_halo_GeV` = 0.1 keeps such electrons as steps; `0` switches the line
off:

    replace(route_config(), first_halo_GeV=0.1)

`tests/test_halo_line.py` compares the line with the mean of directed pencils
(`single_spectrum`) at three angles within 0.2 %, and with the grouped order 1
of 57 600 electrons in rings around a muon within 2 % in charge and 2 % in the
bins.

## Joint source of orders >= 2

`compile_joint_source(source, wavelength_nm, phase_index, z_step_m=...,
mu_step=..., tau_step_ns=..., transverse_step_m=..., degree=...,
azimuthal_degree=...)`:

1. the steps with `beta n_max > 1` and `c0 > 0`, and the frame of the packet
   (`AxisFrame.of`, the principal axis of its light);
2. two Gauss-Legendre nodes on every chord (`CHORD_ORDER`): exact light,
   centroid and covariance of a step that emits uniformly along its chord;
3. cells of `(xi_z, u'_z, tau, xi_x, xi_y)` in the frame, the nearest
   integer of each over its step, `tau = t - t_ref - xi_z/c`; the route
   uses 0.25 m, one cosine cell (`mu_step` = inf; any value above 2 gives one cell since |u'_z| <= 1), 0.5 ns and 0.1 m
   (`JointMuonConfig`);
4. the `c0`-weighted centroid of every cell, its clock, the covariance of its
   position and the variance of its `tau` (recorded and left unused);
5. per wavelength node `b` the light and the moments of the cones of its
   nodes,

       S_b = w_q max(0, c0 + c2/n_b^2)/lambda_b^2  [beta n_b > 1]
       A_b,lm = sum S_b P_l(1/(beta n_b)) Y_lm(u'),

   exact by the Funk-Hecke theorem for a cone uniform in azimuth,
   `l <= degree`, `|m| <= azimuthal_degree`;
6. the points `c + R^T xi_k` and clocks of the cells.

Exact: the light of every node and band with its own threshold, and its
angular moments at its own direction and cone; the cosine cells are labels.
Binned: positions and clocks are moved to the centroids of their cells.
Tests: one step gives `S P_l(1/(beta n)) Y_lm(u)` above the threshold and 0
below it; the sum over the cells keeps the light of every band; two nodes
give the centroid and the variance `l^2/12` of a step; a cell is the nearest
integer of every coordinate over its step; the centroid and spreads of a
cell are its light-weighted moments; the compiled kernels equal the numpy
sum. The error of the cells on the OM response (cell centroids against
direct point sources of the chord nodes) is measured by
`scripts/shower_basis/probe_joint_ge2.py` (row "cell steps" below).

For each OM, the joint transport predicts multiple-scattered charge from
the packet centroids. It considers distant packets in order of decreasing
point count per unit of predicted charge. Each omission must leave the sum
of absolute omitted estimates, multiplied by `ge2_skip_safety`, within
`ge2_skip_epsilon` times the magnitude of the total predicted charge.
This bounds the omitted estimates at that OM. Packets kept by any OM are
compiled for detailed transport. The retained points share calls in their
wavelength representation. Foldable points and points that retain all
their wavelength bands accumulate in separate queues, each flushed when
its point count reaches the batch target and again after the last packet.

The matrix products follow radial intervals in stable order. Within each
block, rows for a given OM form a linked list in pair order. Independent
OMs accumulate their own spectra in parallel, visiting the bands in order
and following the same list for every band. The block size and the order
of additions are independent of the thread count.

## Step by step

`notebooks/muon_secondaries.ipynb` runs the steps on a Geant4 muon of 200 GeV
(`lighthit-g4`) in the synthetic water of `direct_ring.example_kernel`, with
order-1 tables of the glass built in the notebook (16 OMs from 5 to 40 m;
about 45 s), and draws them with `lighthit.figures.muon_secondaries`. Its
figures (`scripts/figures.py muon_secondaries`):

| Step | Figure |
|---|---|
| packets along the muon | ![](figures/muon_secondaries/01-packets-along-track.png) |
| time after the front | ![](figures/muon_secondaries/02-packet-delays.png) |
| order 1 per packet | ![](figures/muon_secondaries/03-order1-per-packet.png) |
| one call against the sum of the packets | ![](figures/muon_secondaries/04-order1-sum-over-packets.png) |
| the halo as a line | ![](figures/muon_secondaries/05-halo-light.png) |
| the line against every step | ![](figures/muon_secondaries/06-halo-against-steps.png) |
| joint source cells | ![](figures/muon_secondaries/07-joint-source-cells.png) |
| cone moments of the cells | ![](figures/muon_secondaries/08-joint-source-moments.png) |

In the notebook one call on the 41 secondary packets and the sum of one call
per packet agree within 2.4e-15 relative on every OM; the 4698 chord nodes
of the largest shower become 98 cells, with the light of every band kept.
The numbers of the event on this page and in the module docstrings (steps,
families, packets, nodes, cells) are printed by the notebook; with
`lighthit-g4` importable:

    PYTHONPATH=$PWD/src:<lighthit-g4>/src python -m pytest --notebooks tests/test_notebooks.py -k muon_secondaries
    PYTHONPATH=$PWD/src:<lighthit-g4>/src python scripts/figures.py muon_secondaries

## Numbers to measure

Derived in the docstrings of their constants: `CHORD_ORDER` (exact moments
of a uniform step), `FRAME_ROUNDOFF`, `CERTIFICATE_ROUNDOFF` (two orders of a
sum of packets), `SMALLEST_AXIS_NORM` (a guard against cancelling steps);
`mu_step` = inf of the route (any value above 2 gives one cosine cell).
Measured: `chunk` = 4096 of `compile_joint_source` (54.8 ms at 512,
44.6 ms at 4096, no faster above; `NUMBA_NUM_THREADS=1 python
scripts/time_joint_source.py`). The numbers below are settings that no
measurement fixes yet; each keeps its value until it is measured, and a new
value is taken only if the golden cases stay bit for bit or are recorded
again. `S` stands for `scripts/muon_secondaries_settings.py` (order 1 of the
secondaries of a 200 GeV `lighthit-g4` muon against one packet per family,
about a minute per value); the `shower_basis` probes need the BGVD inputs
of `scripts/shower_basis/paths.py`.

| Number | Where | Command |
|---|---|---|
| `PacketConfig.shower_energy_GeV` = 0.1 | `muon_packets.py` | `python S --vary shower_energy_GeV --values 0.03 0.1 0.3 1`. The route uses `JointMuonConfig.packet_config`, whose default threshold equals that of `StreamPlan.of(soft_family_GeV)`. |
| `PacketConfig.soft_cell_m` = 5 | `muon_packets.py` | `python S --vary soft_cell_m --values 2.5 5 10 20`; orders >= 2: `python scripts/shower_basis/probe_joint_ge2.py --energy 1000 --kinds soft --families 5 --output <folder>` |
| `PacketConfig.prompt_delay_ns` = 10 | `muon_packets.py` | `python S --vary prompt_delay_ns --values 5 10 20 40 --energy 0.3` (a stopping muon and its decay electron) |
| `PacketConfig.late_cell_ns` = 20 | `muon_packets.py` | `python S --vary late_cell_ns --values 5 10 20 40 --energy 0.3` |
| `radius_m` = 400 (`JointMuonConfig.prompt_radius_m`) | `secondary_first.py`, `joint_muon.py` | `python S --vary radius_m --values 50 100 200 400` |
| `skip_seed_fraction` = 0.5 (`JointMuonConfig.first_skip_seed_fraction`) | `secondary_first.py`, `secondary_skip.py`, `joint_muon.py` | `python S --vary skip_seed_fraction --values 0.1 0.3 0.5 0.7 0.9` (the certificate holds for any value; the time changes) |
| `batch_charge_tolerance_pe` = 1e-6, the default `PromptConfig` of `evaluate_secondary_first` | `secondary_first.py` | `python S --vary batch_charge_tolerance_pe --values 1e-4 1e-5 1e-6 1e-7` |
| `first_axial_family_GeV` = 1 | `joint_muon.py` (`JointMuonConfig`) | `python S --vary first_axial_family_GeV --values 0.3 1 3 10`; the pencil memory of the 10 TeV muon: `scripts/route_speed/muon_split.py` |
| `first_halo_GeV` = 1 (`route_config`) | `joint_muon.py` (`JointMuonConfig`) | measured above, "The halo as a line"; above 1 GeV the families stay packets of their own |
| `first_axial_m` = 100 | `joint_muon.py` (`JointMuonConfig`) | `python S --vary first_axial_m --values 25 50 100 200` |
| cell steps 0.25 m, 0.5 ns, 0.1 m (`JointMuonConfig.ge2_*_step_*`) | `joint_muon.py` | `python scripts/shower_basis/probe_joint_ge2.py --energy 1000 --kinds shower --resolutions .25,.5,.1,inf .5,.5,.1,inf .25,.25,.1,inf --output <folder>` |
| `max_payload_bytes` = 512 MiB | `joint_source.py` | `python S --payload --energy 10000` (the largest payload of the packets of a 10 TeV muon, against the memory of the machine) |

Classes and calls of the modules: [diagrams/muon.md](diagrams/muon.md).
