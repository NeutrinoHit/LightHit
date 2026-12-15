# What LightHit computes

LightHit computes the expected number of photoelectrons (pe) that the light of
a source produces in every optical module (OM) of a neutrino telescope, in each
time bin. The light is Cherenkov light of charged particles or the flash of a
calibration laser. It travels through water that absorbs and scatters it, and
it is counted where it enters the glass sphere of an OM. The result is a mean,
a Poisson rate: no photon is sampled and no random number is drawn. The package
is {py:mod}`lighthit`; the notebook
[LightHit stand-alone](../../notebooks/lighthit-standalone.ipynb) computes the
response of a synthetic 48-OM array to a flash and plots it.

## The quantity

Let a detector have $D$ OMs and let the readout have $B$ time bins. For OM $i$,
bin $k$ and collision order $m \in \{0, 1, \ge 2\}$ the code returns the
expected number of photoelectrons $n^{(m)}_{ik}$, and for each OM and order
the all-time charge $Q^{(m)}_i$. The charge of an OM is the sum over orders,

$$
Q_i = \sum_m Q^{(m)}_i ,
$$

and the content of a bin is $b_{ik} = \sum_m n^{(m)}_{ik}$. The bins of OM $i$
count from its own clock origin $t_{0,i}$, a lower bound of the earliest
arrival of light at that OM, so bin $k$ covers
$[t_{0,i} + e_k,\ t_{0,i} + e_{k+1})$ for the edges $e_k$ of the readout. The
default readout has 160 bins of 5 ns from $-60$ to $740$ ns
({py:class}`~lighthit.transport.KernelConfig`, `relative_time_edges_ns`). The
sum of the bins of an OM falls short of $Q_i$ by the light outside this window.

An OM is called active when $Q_i$ reaches `threshold_pe` = 0.01 pe. The
threshold decides how much work an OM receives: what is computed for an
inactive OM depends on the route (chapter 3).

The orders count scatterings. Order 0 is light that reaches the OM without any
scattering. Order 1 is light scattered exactly once. Order $\ge 2$ is all the
rest. The medium is homogeneous, with absorption, scattering and a
Henyey-Greenstein (HG) phase function (chapter 4), and the OMs are glass
spheres of one radius. Every order is counted at the first entry of a photon
into that sphere, so the detector needs a
{py:class}`~lighthit.receiver.SphereSurface` with one common radius.

## The sources

A source is a set of emitters with a time and a spectrum. LightHit takes four
kinds (chapter 5 describes them).

* **Geant4 steps.** The charged steps of a simulated event, for instance an
  electron shower, are read with {py:meth}`lighthit.sources.G4Shower.from_hdf5`
  or built as {py:class}`~lighthit.sources.SpectralLightElements`. Each step
  has a start, a direction, a chord, a velocity $\beta$ and a time, and emits
  the Frank-Tamm spectrum on the Cherenkov cone of each wavelength.
* **A point flash.** {py:class}`~lighthit.sources.IsotropicFlash` emits a
  number of photons isotropically from one point, in one line or in a spectrum.
* **A muon.** A muon track with its secondaries, given as steps and a table of
  ancestry.
* **Several sources.** An event of a muon neutrino has a muon and a hadronic
  shower. They are computed each by its own route and summed on one clock.

The laser is the flash. A track made from a line and a velocity,
{py:class}`~lighthit.sources.CherenkovTrack`, serves tests and examples.

Four entry points carry the sources to a response:

| Source | Entry point |
|---|---|
| shower: electron, photon, hadrons, $\nu_e$ | {py:class}`~lighthit.shower.api.ShowerTransport` |
| muon with its secondaries | {py:class}`~lighthit.muon.api.MuonTransport` |
| several sources | {py:class}`~lighthit.event.EventTransport` |
| isotropic flash | {py:meth}`~lighthit.transport.TransportKernel.transport` |

A {py:class}`~lighthit.transport.TransportKernel` binds a medium, a detector and
the prepared tables; the three event routes take it as their argument. Showers
and muons need steps with `cone_model="spectral"`, a separate cone for every
band of wavelengths.

## Three orders and three methods

The three orders have different angular and temporal structure, and each is
computed by the method that suits it.

**Order 0** is sharp in angle and in time. A step radiates on a cone of
half-angle $\arccos[1/(\beta n)]$, and the cap of an OM at 10 m has an
angular radius of $1.24^\circ$ (chapter 8). The light crosses the OM sphere without a table: the code
integrates over the geometry of the cone and the sphere, in physical time
(chapter 8, {py:mod}`lighthit.direct_ring`).

**Order 1** keeps the forward peak of the HG phase function, with the photon
leaving its emitter on the cone and scattering once on the way. A truncated
angular series describes this peak badly. LightHit therefore integrates it in
coordinate space and physical time over groups of light elements, with the
glass entry taken from tables of the first entry into the sphere
(chapter 9, {py:mod}`lighthit.prompt`).

**Order $\ge 2$** is diffuse. The photon has forgotten its first direction, and
the radiative transfer equation (RTE) of a point flash is solved in the
frequency domain, with the angle expanded in Legendre polynomials
(chapter 6, {py:mod}`lighthit.green`, {py:mod}`lighthit.angular`). The
solutions are tabulated against distance and frequency, and a source is
folded onto them (chapter 10). The time bins come from an inverse
transform of a finite frequency band ({py:mod}`lighthit.readout`).

The split follows the physics. Light that is sharp in direction and in time
is computed in coordinates, and light that is smooth in direction and in time
is computed in frequency. The orders are defined by the number of scatterings,
so their sum is the whole response.

```{figure} ../figures/transport_kernel/04-flash-orders.png
:width: 75%

The charge per emitted photon of an OM that faces a flash, against the
distance, in the synthetic kernel of the notebook
[Transport kernel](../../notebooks/transport_kernel.ipynb). The lines are
orders 0, 1 and $\ge 2$. Order 0 is the largest at every distance. At 2 m,
read from the plot, order 1 is about 15 times and order $\ge 2$ about 60 times
below it, and the scattered orders fall more slowly with distance.
```

```{figure} ../figures/order1/04-time-profile.png
:width: 70%

Order-1 light per nanosecond at one OM, for a source of the notebook
[Order 1](../../notebooks/order1.ipynb). The light starts at a sharp edge
near 12 ns, peaks within a few nanoseconds and decays in a tail to 80 ns.
Groups of pencils and single pencils give the same histogram.
```

The time profile of order 1 shows what the readout holds. Orders 0 and 1
arrive as a front with a tail. Order $\ge 2$ arrives behind them, smoothed in
time. Because order $\ge 2$ comes from a band of frequencies, its bins can be a little
negative; the code does not clip them (`readout.py`, {py:func}`~lighthit.readout.inverse_bins`).

## What a response holds

A flash gives a {py:class}`~lighthit.transport.TransportResponse` and the
shower, muon and event routes give a
{py:class}`~lighthit.transport.HybridTransportResponse`. Both are filled from
the same fields (the `OrderSums` mixin):

```python
response.charge_pe             # (D,)       Q_i, all-time pe
response.charge_components_pe  # (D, 3)     Q_i by order 0, 1, >=2
response.bins_pe               # (D, B)     b_ik, pe in each bin
response.components_pe         # (D, B, 3)  the same by order
response.relative_time_edges_ns  # (B + 1,)  edges e_k
response.time_origin_ns        # (D,)       clock origin t_0,i of each OM
response.active                # (D,)       Q_i >= threshold_pe
response.metadata              # route, timings, selection details
```

In `test_isotropic_public_api_and_cache_reuse` a flash on two OMs with six
bins gives `charge_components_pe` of shape (2, 3) and `components_pe` of
shape (2, 6, 3), and `response.select("0+1")` is the sum of the first two
orders: {py:meth}`~lighthit.transport.OrderSums.select` sums the stored
components and does not solve again. `"0+1"` is the prompt light, the part
that arrives first and points to the source.

The two classes differ in the spectrum that they keep. The laser response
stores `spectrum_pe` of shape $(F, D, 3)$, the complex spectrum of each
order on the frequency grid. The hybrid response stores `spectrum_ge2_pe` of
shape $(F, D)$: only order $\ge 2$ lives in frequency, and orders 0 and 1
are integrated in physical time. `response.save("event.npz")` writes the
fields and the metadata to a file, and
{py:func}`~lighthit.viewer.viewer_payload` with
{py:func}`~lighthit.viewer.write_event_viewer` turns a response into an
offline HTML viewer (chapter 2).

```{figure} ../figures/direct_ring/11-cluster-charge.png
:width: 80%

One column of the response: the charge per OM, here the direct light of a
Geant4 electron of 10 GeV at the eight strings of a cluster, 4.55 pe in all
(notebook [Direct light](../../notebooks/direct_ring.ipynb), synthetic
water). Each point is one OM; the colour is $Q^{(0)}_i$ on a logarithmic
scale. The bright OMs lie in a band of height of about 300 to 400 m.
```

Which OMs carry which fields depends on the route. The shower route gives
direct light to every OM within reach and detailed orders 1 and $\ge 2$ and
bins to the active ones. The muon route gives direct light to every OM and
detailed scattered light to a selected set, recorded in
`metadata["fine_charge_mask"]`; the other OMs carry a preview estimate. The laser
route has no estimates: it computes every order inside the radial range of
its table and order 0 outside it. Chapter 3 lists the rules and the metadata
keys that qualify a number.

## Limits

* The medium is homogeneous with an HG phase function, and the OMs are glass
  spheres of one radius. Boundaries, shadowing, electronics, noise and the
  trigger are outside the code.
* The tables of orders 1 and $\ge 2$ begin at 3 m from an OM. Source points
  closer than that get a near-field correction, and the OMs that used it are
  listed in `metadata["near_field"]`.
* The laser is an isotropic flash. A collimated beam is not represented.
* Tables belong to one medium and one OM response. A change of either needs new
  tables (chapter 7).
* Every route needs Numba; the first run of a route compiles its kernels.

## A map of the book

Part I uses the code. Chapter 2 installs the package, builds the synthetic
tables, computes a flash and reads the response with the viewer. Chapter 3
runs showers, muons, several sources and the laser on a detector, with the
optical cache and its check.

Part II explains the methods in the order of the physics. Chapter 4 is the
water and the OM: absorption, scattering, the HG phase function, the
refractive index, the glass sphere and the spectra. Chapter 5 is the sources:
Geant4 steps, the spread of their directions, light elements and emission
cells. Chapter 6 is the point Green function of the RTE, which carries order
$\ge 2$. Chapter 7 is the tables and the glass receiver: the directional
tables, the first entry into the sphere and the transport kernel. Chapter 8 is
order 0, chapter 9 order 1 and chapter 10 order $\ge 2$ with its source basis
and band fold.

Part III follows a source to a response. Chapter 11 is the shower route,
chapter 12 the muon route, and chapter 13 several sources on one clock and the
laser. Chapter 14 is accuracy: analytic limits, an independent photon Monte
Carlo and the places where the approximations fail. The appendices list the
research modules, the command line, the modules generated from their
docstrings and the diagrams.
