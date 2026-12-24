# The shower route

A shower is a compact source with $10^5$ to $10^8$ charged Geant4 steps and no
dominant muon: an electron, a photon, a hadron, the vertex of a $\nu_e$ event.
The shower route turns the steps of one such source into the expected
photoelectrons of every OM on a time grid, in all scattering orders. It chooses the OMs worth a full
calculation, sets each OM's clock and adds the orders per bin. The code is {py:mod}`lighthit.shower`
({py:class}`~lighthit.shower.api.ShowerTransport`, {py:class}`~lighthit.shower.api.ShowerConfig`)
and, for steps that are not kept, {py:mod}`lighthit.streamed`. The notebook
[From Geant4 steps to the OM clock](../../notebooks/shower_route.ipynb) follows a
Geant4 electron of 10 GeV through the route and then builds the streamed parts
of a mixed event; the notebook [Order $\ge 2$ of a shower on the node bands](../../notebooks/shower_ge2.ipynb)
runs the stages of order $\ge 2$ in synthetic water.

## What goes in

The source is a set of steps with spectral cones
(`cone_model="spectral"`, chapter 3; the route refuses any other model), or a
{py:class}`~lighthit.streamed.StreamedShower` (last section). The tables are
those of chapters 4 and 5: the kernel with its cache and a pack of order
$\ge 2$ kernels by wavelength.
{py:class}`~lighthit.shower.data.ShowerData` names them in a manifest
`shower-data.json`, or in the environment variable `LIGHTHIT_SHOWER_DATA`;
{py:func}`~lighthit.shower.api.shower_kernel` rebuilds the kernel on the frequency grid of
the route when the given one differs.

A step of velocity $\beta_i$ gives, per nanometre of wavelength,

$$
\frac{c_{0i} + c_{2i}/n^2(\lambda)}{\lambda^2}
= c_{0i}\,\frac{\sin^2\theta_c}{\lambda^2},
\qquad c_{2i} = -\frac{c_{0i}}{\beta_i^2},
\qquad \sin^2\theta_c = 1 - \frac{1}{\beta_i^2 n^2},
$$

with $c_{0i}$ the Frank–Tamm coefficient of the radiating path (chapter 3). Only the open
cones, $\beta_i\, n_{\max} > 1$, with $n_{\max}$ the largest phase index of the
wavelength quadrature, enter the route
(`test_cherenkov_weight_equals_c0_plus_c2_over_n_squared`).

## One route, three orders

The three orders are computed by different means and meet only in the bins.

| Order | Computed by | Input |
|---|---|---|
| 0 | the Cherenkov ring on the OM sphere, chapter 6 | the original steps |
| 1 | pencils of once-scattered light, chapter 7 | emission cells |
| $\ge 2$ | an axial source on three spectral bands, chapter 8 | emission cells |

Order 0 uses the original steps. {py:class}`~lighthit.emission_cells.EmissionCells` merges the
$N_{\rm step}$ steps into cells of $N_{\rm el}$ elements (chapter 3). When
$N_{\rm el}\, r_{\min} \le N_{\rm step}$, with `ShowerConfig.cells.min_reduction` =
$r_{\min} = 2$, the cells replace the steps for orders 1 and $\ge 2$. Otherwise the
steps stay. The 200 TeV $\nu_\tau$ event of the last section has 156,494,989
steps and 1,035,620 elements after the merge
(`scripts/route_speed/nutau_stream.py stream`).
Order 0 can also run on shower nodes, `ShowerConfig(nodes=NodeConfig())`,
which is off by default (chapter 6).

```{figure} ../figures/shower_nodes/06-node-light.png
:width: 70%

With nodes, order 0 sees the light of a shower of 100 GeV in slices of its axis:
100,846 steps are replaced by 423 nodes, and the light of each slice agrees
(`notebooks/shower_nodes.ipynb`). The OM clock and orders 1 and $\ge 2$ do not
change.
```

## Late steps

Hadronic showers emit light long after the front: neutron captures and decays
reach milliseconds. The tables of the route hold 65 frequencies up to
$1.2\ \text{rad/ns}$, dense at small $\omega$
({py:func}`~lighthit.readout.table_frequencies`). They resolve light up to a few
hundred nanoseconds behind the time origin, and later light would spill over the window. Let $(\mathbf x_0, t_0)$
be the start of the earliest step. The delay of step $i$ behind the light front is

$$
\delta_i = t_i - t_0 - \frac{|\mathbf x_i - \mathbf x_0|}{c}.
$$

A step with $\delta_i \le$ `prompt_delay_ns` = 20 ns is prompt. A later step is
placed in a cell of `delayed_cell_ns` = 20 ns, and each cell is read out
on its own shifted clock. A step whose light cannot reach the readout window
at any OM (its bound $\delta_i - (n_{g,\max} - 1)|\mathbf x_i - \mathbf x_0|/c$
lies beyond the window) adds to the charge at $\omega = 0$ only
({py:func}`~lighthit.shower.ge2.delay_groups`). Orders 0 and 1 are computed in physical time. The test
`test_delayed_copy_is_the_same_light_on_a_shifted_clock` adds a copy of a
source emitted 250 ns later: the order $\ge 2$ waveform of the copy equals the
original shifted by exactly 50 bins of 5 ns, to $10^{-6}$ of its largest bin.

A hadronic shower fills many delay cells, and each is dim: the 37 cells of a
$\pi^+$ of 10 TeV bring 0.55 pe of 3288, none more than 0.003 pe to any OM. The
charge $q_{gd}$ of every cell $g$ at every OM $d$ is computed; its pulse shape is
common. Let $T_d(\omega)$ be the spectrum of the steps of all cells, each on the
clock of its cell. Then

$$
N_{gd}(\omega) \approx \frac{q_{gd}}{T_d(0)}\,T_d(\omega).
$$

A cell that brings `delayed_exact_pe` = 0.01 pe or more to an OM is computed by
itself there and taken out of $T_d$
({py:func}`~lighthit.shower.ge2.delayed_spectra`). For this pion the bins move by at
most $1.3\times10^{-3}$ pe, $3\times10^{-3}$ of their Poisson error.

```{figure} ../figures/shower_ge2/01-step-delays.png
:width: 70%

Delays $\delta_i$ of the steps of a Geant4 electron of 10 GeV
(`notebooks/shower_ge2.ipynb`). All lie within a few ns of the front, far
below the 20 ns limit: the electron has only prompt light.
```

## Which OMs are computed

A detector has thousands of OMs and most of them see almost nothing. The route
computes order $\ge 2$ in full only where the result matters, in four steps.

1. **Predict.** The axial basis (chapter 8) is collapsed into one point per
   cube of side `predictor_cell_m` = 2 m, and its charge at $\omega = 0$ is
   predicted for every OM within reach of the tables.
2. **Select.** An OM is a candidate for the exact charge when
   $$
   Q_0 + Q_1 + s\,|\hat Q_{\ge 2}| + Q^{\rm delayed}_{\ge 2} + Q_{\rm other}
   \ge Q_{\rm thr},
   $$
   with $\hat Q_{\ge 2}$ the prediction, $s$ = `predictor_safety` = 2,
   $Q_{\rm other}$ the charge of other sources of the same event
   (`selection_extra_charge`, chapter 11) and $Q_{\rm thr}$ =
   `KernelConfig.threshold_pe` = 0.01 pe. The threshold 0 selects every OM in reach.
3. **Check.** The exact charge is computed for the candidates. If one exceeds
   $s$ times its prediction, the exact charge is computed for every OM in
   reach, and `metadata["ge2_predictor"]["fallback_to_exact"]` is true. A
   prediction never activates an OM; the test
   `test_predicted_charge_never_activates_an_om` spoils the prediction by a
   factor $10^{-6}$ and sees the fallback, with every reachable OM exact.
4. **Resolve.** The active OMs get the full spectrum. The others keep their
   charge and have `active` false.

```{figure} ../figures/shower_ge2/03-predictor-cubes.png
:width: 80%

The basis of one node band, 102 points, collapses to 10 predictor points
(`notebooks/shower_ge2.ipynb`, electron of 10 GeV). The red markers grow with
the light of the cube.
```

With `KernelConfig.detail_threshold_pe` below the threshold, every decision above
uses the lower value, and `active` is narrowed to the OMs that reach
`threshold_pe` afterwards. The OMs in between keep their full bins.

Points of the basis closer than the lowest distance $r_{\min}$ of the tables
leave order $\ge 2$, and
{py:func}`lighthit.near_field.add_near_field` adds the light of the steps
there. Light beyond the highest distance is not computed. It is estimated for
each OM, and an OM above $10^{-4}$ pe is reported with a `RuntimeWarning` and in
`metadata["radial_tail"]`. An emitter inside the glass of an OM gives that OM
no order 0 and no order 1.

## The OM clock and the time bins

Every OM has its own origin $O_j$ of time. For stored steps it is the earliest
possible arrival, the earliest step start plus the flight at the fastest group
speed, so that the bins of a distant OM start where its light starts. A caller
may supply the origins (`time_origin_ns`), as the event route of chapter 11
does. The bin edges are relative to $O_j$ and common to all OMs.

Order 0 and order 1 are integrated into these bins in physical time. Order
$\ge 2$ comes as a spectrum $N_j(\omega)$ for the emission time of the source.
The route demodulates it by the OM origin, $N_j(\omega)\, e^{-i\omega O_j}$,
interpolates it by cubic splines from the 65 table frequencies to 321 readout
frequencies on the same range, and inverts it to bins with
{py:func}`~lighthit.readout.inverse_bins` (chapter 4). The charge of OM $j$
in a bin is

$$
Q_j = Q_{j0} + Q_{j1} + Q_{j,\ge 2}.
$$

`test_one_step_is_the_sum_of_the_three_orders` finds the route equal to the sum
of the three orders computed separately, to relative $10^{-12}$ in charge and bins.

```{figure} ../figures/shower_ge2/05-time-profiles.png
:width: 80%

Order $\ge 2$ of an electron of 10 GeV at three OMs, 45° from the axis, in
synthetic water (`notebooks/shower_ge2.ipynb`). Lines: the three node bands;
dots: every wavelength node. The two agree. The negative lobes and the light
before the readout origin come from the coarse tables of the notebook ($k_{\max}$ = 2/m, $L = 6$); they are the same in both ways of computing.
```

`test_shower_route_matches_the_per_band_basis_route` compares the route with the
per-band basis route of the same tables: orders 0 and 1 are equal bit for
bit, the order $\ge 2$ charge of every OM agrees within 2 % (plus an absolute
$10^{-12}$ pe) and the sum of its absolute bin differences is below 5 % of the sum of its
absolute bins. These are test bounds.

## Streamed showers

An event of $10^8$ steps does not fit in memory. A Geant4 run of the package
`lighthit-g4` hands every step once to a light sink and keeps none. The sink
holds, per light component and per OM, the direct light on a provisional
clock, the earliest-arrival bound and sums of the finest emission cells.
{py:class}`~lighthit.streamed.StreamPlan` holds what the sink needs: the ring
tables of the kernel, the clock and the frame of the cells.
{py:func}`~lighthit.streamed.streamed_showers` turns the result into one
{py:class}`~lighthit.streamed.StreamedShower` per component, and
`ShowerTransport` takes it in place of steps.
{py:func}`~lighthit.streamed.stream_elements` runs the same sink on stored steps;
it is the numba reference of the C++ sink.

The order-0 bins must be made before the earliest arrival $E_j$ is known. The
sink bins on the provisional origin

$$
P_j = \min_v\left(t_v + |y_j - x_v|\, n_g/c\right),
$$

over the primary vertices $(x_v, t_v)$, $y_j$ the centre of OM $j$ and $n_g$ the
smallest group index of the wavelength nodes, and keeps
$m$ extra bins before the window. Light is no faster than $c$, so
$P_j - E_j \le |y_j - x_{v^*}|(n_g - 1)/c$ at the vertex $v^*$ that
minimises $t_v + |y_j - x_v|/c$, and $m$ covers this gap
(`test_margin_is_ceil_of_the_flight_gap_over_the_bin_width_plus_one_bin`,
`test_margin_covers_the_light_front_for_different_vertex_times`). After the
event the origin is

$$
O_j = P_j - k_j w, \qquad k_j = \max\!\big(0, \lceil (P_j - E_j)/w \rceil\big),
$$

with $w$ the bin width: a lower bound of $E_j$ within one bin, reached by a
shift of whole bins, on which the order-0 bins stay exact. A stored source of
the same event that arrives earlier moves the clock further by whole bins
({py:func}`~lighthit.event.common_time_origins`).
`test_sink_on_stored_steps_gives_the_ring_on_its_own_clock` finds the
streamed order 0 equal to the ring on the steps, to relative $10^{-12}$ in
charge, and `test_pure_electron_stream_matches_the_same_stored_steps` finds
the whole route on a streamed electron equal to the route on its steps within
relative $10^{-10}$.

The sink keeps the finest level of
{py:class}`~lighthit.emission_cells.EmissionCells` as sums of the light and of its
weighted position, direction and time, so that a cell has the spectrum, mean
position and direction covariance of its steps. A streamed shower always uses
its cells.

On a 200 TeV $\nu_\tau$ event with a tau decay, 156,494,989 steps in three
light components, the streamed route is compared with the same event from
stored steps on one clock (`scripts/route_speed/nutau_stream.py stream` and
`steps`, 64 cores, tables of the experiment's glass bundle). The same 170
OMs are active. Order 0 is equal, with OM L1 difference $4\times10^{-15}$.
Order 1 differs by a bias of $-0.08$ % and an OM L1 of 0.11 %; order $\ge 2$ by $+0.19$ % and
0.20 %. The differences are those of the two cell cascades. Geant4 with the
sink takes 387 s at a peak of 17.2 GB; with the steps it takes 509 s and writes 17.8 GB.

Streamed muons, with the steps of the muon kept and its secondaries in cells
by family, are the subject of chapter 10.
