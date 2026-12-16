# Several sources and the laser

One Geant4 event can hold a shower and a muon, several showers, or a muon with
its secondaries. Light adds, so the response of the event is the sum of the
responses of its sources, provided that every source reads out on the same
clock and that the optical modules (OMs) chosen for detailed readout are chosen
on the summed light. {py:class}`~lighthit.event.EventTransport` does this for
the shower route (chapter 11) and the muon route (chapter 12). The same module
holds the kernel of a calibration laser. The notebook
[A shower and a muon on one OM clock](../../notebooks/event_route.ipynb) runs a
10 GeV electron and a 300 GeV muon of one Geant4 event on one clock and adds
their charges.

## Components

A source of the event is a {py:class}`~lighthit.event.SourceComponent`: a kind
(`"shower"` or `"muon"`), the light elements `source` with
`cone_model="spectral"` (chapter 5), and a free `label`. A muon also needs the
family table `ancestry` and its `primary_uid`, which tell the muon route which
steps belong to the primary track and which to its secondaries. The notebook
cuts the stored steps by primary: the muon and its descendants form the muon
component, the other steps the shower component. A streamed source
(chapter 11) is a component as well.

The call `EventTransport(kernel)(components)` has three cases.

* **One component.** Its route is called directly with its own clock. The
  response is that of the route, with `event_components` and `route_fallbacks`
  added to its metadata.
* **Several components.** The composition below.
* **An {py:class}`~lighthit.sources.IsotropicFlash`.** It goes to the laser
  kernel alone. The call raises an error when the transport has no
  `laser_kernel` or when a flash is listed together with components
  (`test_component_and_flash_arguments_are_checked`,
  `test_flash_goes_through_the_laser_kernel`).

## One clock

The routes bin the light relative to an origin $t_{0,d}$ of each OM $d$; bins
of different sources add only when the origins agree.
{py:func}`~lighthit.event.common_time_origins` takes, for each OM, the earliest
arrival from any step of any component,

$$
t_{0,d} = \min_i \left( t_i + \frac{n_{g,\min}\, d_i}{c} \right),
$$

where $t_i$ is the start time of step $i$, $d_i$ the distance from the OM to the
segment of the step, $n_{g,\min}$ the smallest group index of the wavelength
quadrature of the kernel and $c$ the speed of light in vacuum. Every route is
called with these origins and the transport checks that each response carries them; otherwise it raises an error. In
`test_common_origin_is_the_earliest_of_all_sources` the origin of two sources
is the elementwise minimum of the origins of each.

Streamed showers bring their own clock. It is kept, and moved earlier by whole
bins where a stored source arrives earlier, so that their direct light stays on
the bin grid it was built for. All streamed showers of one event share it. A
caller can pass its own clock with
`time_origin_ns`, also for one component; the notebook does this.

## One OM selection

A route computes the time bins only for OMs whose charge reaches the threshold
`KernelConfig.threshold_pe`; for the other OMs it keeps an estimate of the
charge (chapters 11 and 12). A source whose light at an OM is below the
threshold can still matter when the other sources add to it. The composition
therefore selects on the sum.

```{mermaid}
flowchart TD
    clock[Common clock] --> shower[Shower route]
    shower -->|charge so far| muon[Muon route]
    shower --> complete[Completion rounds]
    muon --> complete
    complete --> sum[Sum charges and bins by order]
```

**First pass.** Showers run first, then muons. Each route receives the summed
charge of the components already run as `selection_extra_charge`, so that its
threshold test sees the light of the others. An OM counts as detailed for a
component when the route marks it `active`, when the muon route lists it in its
`fine_charge_mask`, or when the component gives it exactly zero charge, which is
the case outside the radial range of its tables.

**Completion rounds.** Let $Q_{a,d,o}$ be the charge of component $a$ at OM $d$
in the order $o$ = 0, 1, $\ge 2$. For a detailed component it is exact; for
the others the scattered orders are estimates. The screening charge of the OM is

$$
Q^{\rm screen}_d = \sum_a \begin{cases}
  \sum_o Q_{a,d,o} & \text{detailed},\\[2pt]
  \max(Q_{a,d,0}, 0) + f\,\big(|Q_{a,d,1}| + |Q_{a,d,\ge2}|\big) & \text{estimated,}
\end{cases}
$$

with the safety factor $f$ = `safety` = 3 ($f \ge 1$). An OM is a candidate when
$Q^{\rm screen}_d \ge \min(Q_{\min}, Q_{\rm detail})$, where
$Q_{\min}$ = `threshold_pe` and $Q_{\rm detail}$ = `detail_threshold_pe`
(default `None`, which means $Q_{\min}$). A candidate that is not
detailed in a component with light at it is recomputed there at full detail
(`receivers=`, threshold 0), and the round repeats. The loop ends
when a round recomputes nothing. After `max_rounds` = 4 rounds without
convergence it raises `RuntimeError`.
`test_screening_charge_inflates_only_estimated_scattered_charge` checks the
formula: a detailed component of charges (1, 0.5, 0.5) pe and an estimated one
of (−1, 0.5, −0.5) pe at $f = 3$ give 2 + 3 = 5 pe.

**Result.** The charges and the bins add, order by order:
$Q_{d,o} = \sum_a Q_{a,d,o}$ and $H_{d,b,o} = \sum_a H_{a,d,b,o}$ for bin $b$.
An OM is active when its summed charge reaches the threshold and every
component has it in detail; with $Q_{\min} = 0$ it is active when all
components have it in detail and its charge is not zero. An OM above the
threshold that lacks a detailed charge raises `RuntimeError`
(`test_sum_refuses_an_om_above_threshold_that_is_not_detailed`).
`test_om_active_only_in_the_sum_gets_both_sources` builds two sources that are
each below the threshold at an OM and above it together: the OM is completed in
both and its charges are the sum of theirs.

With a detail threshold $Q_{\rm detail} < Q_{\min}$, every route computes in
detail each OM whose estimate reaches $Q_{\rm detail}$, and the completion
rounds use it as well. The response keeps the bins of the OMs between the two
thresholds, and `active` is set back to $Q_{\min}$.

**A muon on the shower route.** A muon whose primary line passes through the
centre of an OM has no validated solution in the muon route, which raises an
error containing "unvalidated inner". The event transport then sends this muon
to the shower route, in the first pass and in later rounds, and lists it in
`route_fallbacks`.

## Check on real routes

`test_shower_and_muon_routes_add_on_the_same_clock` needs the prepared route
tables (`LIGHTHIT_DATA`). A mixed event equals the sum of the two route
responses. In the notebook, with a zero threshold, every selected OM is
detailed, and `np.testing.assert_allclose(response.charge_components_pe,
summed_charge_pe)` checks the sum in each order.

## The laser kernel

A calibration laser emits isotropically. An
{py:class}`~lighthit.sources.IsotropicFlash` of $N$ photons at a position and a
wavelength, made by `IsotropicFlash.monochromatic(position, photons,
wavelength_nm)`, is a pure $\ell = 0$ source. Nothing in the kernel is
monochromatic; the wavelength comes from the flash.

{py:func}`~lighthit.event.laser_config` returns the {py:class}`~lighthit.transport.KernelConfig`
for a flash on a whole detector, and {py:func}`~lighthit.event.laser_kernel`
wraps it in a {py:class}`~lighthit.transport.TransportKernel`. The settings are:

* **Radial range** from the detector centroid: $[3\ {\rm m},\ \max(300\ {\rm m},\ 1.05\,d_{\max})]$,
  with $d_{\max}$ the distance of the farthest OM
  ({py:func}`~lighthit.geometry.point_source_radial_range`). The range is
  the same for every flash position; `max_radius_m` replaces the upper end.
* **k-space panel** $\Delta k = \min(0.04\ {\rm m^{-1}},\ 2\pi/r_{\max})$, so that
  the oscillation $\sin(kr)/(kr)$ is resolved up to $r_{\max}$.
* **Readout** in bins of `bin_ns` = 5 ns from −60 ns to 740 ns relative to the
  flash (`LASER_WINDOW_NS`).
* **Table.** `cache_policy="require"` reads a prepared table and refuses a
  directory without `laser-data.json`; `"build"` builds it.
  `laser_settings` reads the kernel settings declared in that file (schema
  `lighthit/laser-data/1`), and `kernel_settings` replaces them. The table is
  built by `tools/tables/build_glass_laser.py`.

The notebook [Calibration laser](../../notebooks/laser.ipynb) runs one flash in
the detector of the data bundle, step by step from the table to files: the
charge of every OM by order and its time bins in CSV, the whole response in NPZ
and the viewer.

### Building the laser table

One table serves one wavelength and one detector: its radial range is taken
from the centroid of the OMs of the model. A new wavelength, or a model with
other clusters, needs a new table. Two files are read:

* the model, `model/bgvd-model.npz` of the data bundle: water, OM response and
  detector geometry;
* `tables/shower-data.json` of the same bundle: the numerics of the glass
  sphere, so that the flash sees the same receiver as the shower and muon
  routes.

From the repository root:

```bash
PYTHONPATH=src python tools/tables/build_glass_laser.py \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-glass-532 --wavelength 532 --jobs 3
```

`--wavelength` is the line in nm and `--jobs` the number of worker processes.
The frequency grid (321 frequencies up to 1.2 rad/ns) and the 5 ns bin are the
defaults of the laser kernel, so the table matches `laser_kernel` without
further options. The 532 nm table of the 1440 OMs of the bundle took 4187 s
with three processes (its `build.json`). The frequencies are built in blocks
and saved as they finish: a stopped run resumes when the same command is
repeated. The output directory then holds

* `directional-<key>.npz`: the table;
* `laser-data.json`: the kernel settings that select it;
* `cache-manifest.json`: the tables of the directory with their keys;
* `build.json`: wavelength, radial range, frequencies, wall time and workers.

At the end the script reloads the table with `cache_policy="require"` and checks
the source degree and the receiver. The directory is then passed to
`laser_kernel(..., cache_directory=...)`, or set as `LIGHTHIT_LASER_DATA` for the
notebook.

### The receiver of the flash

Scattered light is counted at the first entry into the glass sphere of the OM,
the receiver of the shower and muon routes (chapter 7). The code is `lighthit._flash_receiver`.
Let $d$ be the distance of the flash to the OM
centre, $R$ the sphere radius, $c$ the cosine of the angle between the OM axis
and the direction to the flash, $a$ the angular acceptance with Legendre
coefficients $\alpha_\lambda$, $N$ the photon count of a band, $\eta$ the
efficiency and $A$ the effective area.

**Orders 1 and $\ge 2$.** A flash is a pure $\ell = 0$ source, so the table is
built with `source_degree=0` and only the entries $t_{0\lambda 0,o}$ of the
first-entry directional table (chapter 7) are read:

$$
G_o(d,\omega) = \sum_\lambda \frac{\alpha_\lambda \sqrt{2\lambda+1}}{4\pi}\,
  t_{0\lambda 0,o}(d,\omega)\, P_\lambda(c), \qquad q_o = N\eta A\, G_o .
$$

The sum runs over the bands and the two scattered orders are read out in time
from their spectra (chapter 6).
`test_contraction_is_the_generic_directional_response_of_an_l0_source` compares
this contraction with the general directional response of an $\ell = 0$ source
on a first-entry table: the two agree within $10^{-12}$ of the largest value.
`test_glass_table_is_not_the_centre_table` shows that the glass table differs
from a table referenced to the OM centre by more than $10^{-3}$ at some point
of its grid, and by less than 5 % at every point (4 to 40 m, a test medium);
that is the bound of the test.

**Order 0.** The direct flux into the sphere is integrated over the cap that
the sphere subtends. A ray at angle $\theta$ to the line of centres has the
impact parameter $b = d\sin\theta = R\sin\psi$ and enters after the path
$s = d\cos\theta - R\cos\psi$. Then

$$
q_0 = \frac{N\eta A}{4\pi^2 R^2}\Big(\frac{R}{d}\Big)^2
  \int_0^{\pi/2}\!\frac{\sin\psi\cos\psi}{\cos\theta}\,d\psi
  \int_0^{2\pi}\! e^{-\mu_t s}\,
  a\big(c\cos\theta + \sqrt{1-c^2}\sin\theta\cos\phi\big)\,d\phi ,
$$

with $\mu_t$ the attenuation coefficient. The code uses Gauss-Legendre
nodes in $\psi$ and the periodic trapezoid in $\phi$; `direct_nodes` returns the
weights and the entry paths. Each ray carries the clock to its entry point,
$t_e + s/v$ with $v$ the group speed, and the weight $A/(\pi R^2)$ per entering
photon. For an acceptance cubic in $c$ the trapezoid in $\phi$ is exact. With 24 nodes
in $\psi$ and 16 in $\phi$ and the synthetic acceptance $a(x) = e^x$, the worst
spectral error of the sweep of `scripts/measure_flash_quadrature.py` is
$1.52\times10^{-10}$ of the direct charge. This is the error of that sweep; it
is no bound for other acceptances or for $d$ close to $R$.

Two tests fix the integral.
`test_direct_flux_matches_an_independent_polar_integral` compares it, at 0.5,
3 and 40 m, with an adaptive integral over the polar angle: they agree within
$10^{-9}$. `test_direct_flux_tends_to_the_centre_formula_for_a_small_sphere`
shows that for $R \to 0$ the integral tends to the point-OM formula
$N\eta A\, a(c)\, e^{-\mu_t d}/(4\pi d^2)$, and that for a small sphere it
exceeds it by $e^{2\mu_t R/3}$ within $10^{-8}$. The factor is the mean entry
depth of the projected disk, $2R/3$.

An OM outside the radial range of the table receives order 0 only.

```{figure} ../figures/transport_kernel/04-flash-orders.png
:width: 75%

Charge per emitted photon of one flash at OMs on a radial line, 2 to 20 m, for
the three orders. Order 0 is the largest and falls fastest; orders 1 and $\ge 2$
lie below it and fall more slowly. The notebook
[Transport kernel and a laser flash](../../notebooks/transport_kernel.ipynb)
makes the figure in its synthetic section.
```

### Time reference

The bins are relative to the origin $t_e + d\, n_{g,\min}/c$, the fastest flight
to the OM centre; the scattered spectra are read out after the phase
$e^{-i\omega(t_e + d\,n_{g,\min}/c)}$. The emission time $t_e$ leaves the bins
relative to the origin unchanged
(`test_emission_time_leaves_the_bins_relative_to_the_origin_unchanged`, within
$10^{-6}$ absolute and relative). In
`test_glass_flash_bins_hold_the_charge_of_every_order` the order-0 bins sum to
the order-0 charge within $10^{-12}$.
