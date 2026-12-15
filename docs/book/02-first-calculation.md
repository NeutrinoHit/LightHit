# A first calculation

This chapter runs LightHit once, end to end, on inputs that ship with the
package: a synthetic water, an array of 48 glass spheres and a calibration
flash. It installs the package, prepares the tables of the flash, transports
the flash to the array, reads the response and opens it in the viewer. What the
response means is the subject of chapter 1; the events of a real detector are
the subject of chapter 3. The code is
{py:mod}`lighthit.examples.synthetic`; the notebooks
[LightHit stand-alone](../../notebooks/lighthit-standalone.ipynb) and
[Building the synthetic glass tables](../../notebooks/synthetic_glass_tables.ipynb)
run the same steps.

## Install

LightHit needs Python 3.11 or newer. Every route needs Numba, so the
`accelerate` extra is part of the installation:

```bash
python -m pip install 'lighthit[accelerate]'
lighthit-selftest
```

`lighthit-selftest` ({py:func}`~lighthit.selftest.main`) is the check of the
installation. It transports an isotropic flash of $10^6$ photons at 450 nm to
two OMs at 10 m and 20 m in water of constant absorption 0.03 m$^{-1}$ and
scattering 0.02 m$^{-1}$, and tests that the response has the axes
(OM, bin, order), is finite, has positive charge and has no negative bin of
order 1. It tests no accuracy. The first call of each route compiles its Numba
kernels; the compiled code stays on disk and is reused.

From a checkout, for development:

```bash
python -m pip install -e '.[accelerate,viewer,test]'
```

## The synthetic inputs

The three inputs of a calculation are independent: the water, the detector and
the source.

**Water.** {py:func}`~lighthit.examples.synthetic.synthetic_medium_model`
returns a {py:class}`~lighthit.model.SpectralMedium` with three knots, in m$^{-1}$
for the coefficients, and the Henyey-Greenstein mean cosine $g = 0.9$.
Linear interpolation gives the other wavelengths.

| $\lambda$ (nm) | absorption | scattering | phase index | group index |
|---:|---:|---:|---:|---:|
| 400 | 0.030 | 0.030 | 1.344 | 1.386 |
| 450 | 0.020 | 0.022 | 1.339 | 1.374 |
| 500 | 0.040 | 0.017 | 1.336 | 1.367 |

**Detector.** {py:func}`~lighthit.examples.synthetic.baikal_like_detector`
returns a {py:class}`~lighthit.model.DetectorArray` of one cluster: 8 strings on a
circle of radius 25 m, at azimuth $2\pi s/8$, with 6 OMs each, 15 m apart and
centred on the plane $z = 0$. All OMs look down. Each is a glass sphere of
radius $R = 0.20$ m with effective area $\pi R^2$. The angular acceptance of
the arrival cosine $x$ and the spectral efficiency are

$$
A(x) = 0.45 + 0.45\,x + 0.10\,x^2, \qquad
\eta(\lambda) = \eta_0\, e^{-(\lambda - \lambda_f)^2/(2\sigma_\eta^2)},
$$

with $\eta_0 = 0.20$, $\sigma_\eta = 90$ nm and $\lambda_f = 450$ nm the
wavelength of the flash. They give $A(1) = 1$, $A(0) = 0.45$ and
$A(-1) = 0.10$
(`test_acceptance_limits_are_head_on_transverse_and_rear`), and $\eta$ falls by
$e^{-1/2}$ one $\sigma_\eta$ from the peak
(`test_efficiency_peaks_at_the_flash_and_falls_by_exp_minus_half_at_one_sigma`).
Chapter 4 explains how LightHit models the water and the OM.

**Source.** {py:func}`~lighthit.examples.synthetic.example_sources` returns
the key `"laser"`: an {py:class}`~lighthit.sources.IsotropicFlash` of
$10^{10}$ photons at 450 nm, 30 m above the centroid of the array
(`test_the_flash_is_30_m_above_the_centre_with_1e10_photons`).

## The tables

Orders 1 and $\ge 2$ of a flash come from tables that depend only on the water
and on the OM (chapters 6 and 7); the number of photons scales the result. They are built
once, in a cache directory, with the command line of the example:

```sh
lighthit-demo geometry
lighthit-demo cache --cache demo-cache
lighthit-demo run --cache demo-cache --output demo-output
```

`geometry` prints the bounds and the cluster centres of the array as JSON.
`cache` integrates the four first-entry products of the glass and solves the
radiative transfer equation at the wavelength of the flash
({py:func}`~lighthit.examples.synthetic.prepare_demo_cache`). It reuses a
compatible cache. `run` needs the cache; it writes the response, a manifest and
the viewer.

The build is the slow step. With four Numba threads the first-entry tables took
424 s and the directional table 787 s, and the cache occupies
1.48 GiB. The command that measures them on your machine
is `NUMBA_NUM_THREADS=4 python scripts/synthetic_measurements.py --cache
measured-cache`; the directory must not exist.

The notebook on the glass tables opens the four products. The figures show the
cumulative charge of the light that first enters the glass, against a
transformed time or path $u$, for the first and the last angular row at the
smallest stored distance.

```{figure} ../figures/synthetic_glass_tables/01-cumulative-rows.png
:width: 70%

The reference pencil profile: the fraction of the asymptotic charge of a row
against the transformed time $u$. The first angular row (blue) reaches 1 at
$u \approx 1$; the last row (orange) needs $u \approx 5$.
```

```{figure} ../figures/synthetic_glass_tables/02-adaptive-profile.png
:width: 70%

The adaptive grid keeps the knots (orange) where the profile of the reference
row (blue) rises and thins them where it is flat.
```

```{figure} ../figures/synthetic_glass_tables/03-cumulative-rows.png
:width: 70%

The geometry of straight paths, before the water and the OM are applied. The
two rows have the shape of the reference rows, with a longer tail in $u$.
```

```{figure} ../figures/synthetic_glass_tables/04-cumulative-rows.png
:width: 70%

The same paths weighted by attenuation and by the response of the OM at 450 nm.
The profiles end at smaller $u$ than those of the geometry alone.
```

## Transporting the flash

With the cache in `demo-cache`, three calls give the response:

```python
from lighthit.examples.synthetic import baikal_like_detector, example_sources, load_demo_kernel

detector = baikal_like_detector()
kernel = load_demo_kernel("demo-cache", detector)   # cache policy "require"
flash = example_sources(detector)["laser"]
response = kernel.transport(flash)
response.save("laser-response.npz")
```

{py:func}`~lighthit.examples.synthetic.load_demo_kernel` opens a
{py:class}`~lighthit.transport.TransportKernel` whose cache policy is `"require"`: it
raises `FileNotFoundError` with the `lighthit-demo cache` command when a table
is missing. {py:meth}`~lighthit.transport.TransportKernel.transport` computes the three
orders of the flash. The time bins are those of
{py:func}`~lighthit.examples.synthetic.standard_config`: edges from $-60$ ns to
$740$ ns in steps of 5 ns, 160 bins, relative to the time origin of each OM.
The threshold of an active OM is `KernelConfig.threshold_pe` = 0.01 pe.

## Reading a response

The response is a {py:class}`~lighthit.transport.TransportResponse`. Let $D$
be the number of OMs and $B$ the number of bins.

```python
response.charge_pe             # (D,)       all-time expected photoelectrons
response.bins_pe               # (D, B)     photoelectrons in each bin
response.components_pe         # (D, B, 3)  the same split into orders 0, 1, >=2
response.charge_components_pe  # (D, 3)     all-time charge by order
response.active                # (D,)       bool: total charge >= threshold
response.time_origin_ns        # (D,)       time of bin zero of each OM
response.relative_time_edges_ns  # (B + 1,) bin edges, ns, relative to the origin
response.metadata              # route and numerical details
```

All charges are expected numbers of photoelectrons, in pe: means over many
events of the same source. The charge is linear in the number of photons
of the flash.

The last axis of `components_pe` holds the collision orders 0, 1 and $\ge 2$
of chapter 1. `bins_pe` and `charge_pe` are their sums over that axis. The
bins of an OM refer to its own clock. Its origin `time_origin_ns[m]` is a lower
bound of the earliest light arrival at that OM. In the installation check,
whose flash is at $t = 0$, the origins of the two OMs at 10 m and 20 m are $r\, n_g/c$ = 45.70 and 91.40 ns, with
$n_g = 1.37$. To place a bin on the clock of the detector, add its edge to the
origin. A bin holds the charge integrated over its width, so the rate is
`components_pe[m] / np.diff(edges_ns)[:, None]`, in pe/ns.

Three properties of the numbers need care.

* The sum of the bins can be smaller than `charge_pe`: the charge counts all
  light, the bins only the window. In the installation check the bins of the
  OM at 10 m hold 5.56 pe of its 5.96 pe, and those of the OM at 20 m hold
  0.98 pe of 1.09 pe (the calculation of `lighthit.selftest`, run with its
  constants).
* Order $\ge 2$ comes from a band of frequencies and can show small ringing of
  either sign in the bins. LightHit does not clip it.
* The shower, muon and event routes may give estimates without bins to OMs
  below the threshold (chapter 3). The flash route has bins for every OM.

The notebook plots the sorted charges of all OMs and the rate of the brightest
OM by order:

```python
import numpy as np
import matplotlib.pyplot as plt

edges_ns = kernel.config.relative_time_edges_ns
centres_ns = (edges_ns[1:] + edges_ns[:-1]) / 2
brightest = np.argmax(response.charge_pe)
rates_pe_ns = response.components_pe[brightest] / np.diff(edges_ns)[:, None]

figure, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].plot(np.sort(response.charge_pe)[::-1], marker=".")
axes[0].set(xlabel="Module rank", ylabel="Charge [pe]")
for order, label in enumerate(("0", "1", ">=2")):
    axes[1].plot(centres_ns, rates_pe_ns[:, order], label=label)
axes[1].set(xlabel="Time relative to OM origin [ns]", ylabel="Rate [pe/ns]")
axes[1].legend(title="Order")
plt.show()
```

`response.save("event.npz")` writes the three order spectra, the bins and the
metadata to a compressed NPZ file with the keys `active`,
`charge_components_pe`, `components_pe`, `metadata`, `omega_per_ns`,
`relative_time_edges_ns`, `spectrum_pe` and `time_origin_ns`.

## The interactive viewer

A response becomes one HTML file that needs no network and no plotting
library. The payload is a JSON-ready dictionary of the schema
`lighthit/event-viewer/1`: the OM positions and identifiers, the bin edges, the
origins, the active flags, the binned components and the sources.

```python
import lighthit as lh

payload = lh.viewer_payload(response, source=flash, event_id="laser",
                            label="synthetic flash")
lh.write_event_viewer(payload, "lighthit-viewer.html")   # and lighthit-viewer.json
```

{py:func}`~lighthit.viewer.viewer_payload` accepts one source or a list of them: a
flash, a Cherenkov track, the steps of a shower or a muon.
{py:func}`~lighthit.viewer.write_event_viewer` writes the page and a JSON companion
beside it. Compatible payloads of the same detector share one page through
{py:func}`~lighthit.viewer.merge_event_viewers`, which rejects duplicate event
identifiers (`test_compatible_events_merge_and_duplicate_ids_are_rejected`):

```python
combined = lh.merge_event_viewers(payload, other_payload)
lh.write_event_viewer(combined, "multi-event-viewer.html")
```

`lighthit-demo run` writes the same viewer for the flash. Open the page in a
current Chrome, Edge or Safari. It shows

* every OM as a glow of the expected photoelectrons accumulated on the detector
  clock, that is `time_origin_ns` plus the relative time, uniform within each
  stored bin; the colour gives the first-light time, the mixture of orders or
  the charge;
* the source: a point and an expanding light sphere for a flash, a track with a
  Cherenkov front, a spindle along the light-weighted axis for a shower. The
  front is an illustration;
* the Module tab: the signed waveform of the selected OM by order and a time map
  of all lit OMs. The 3 ns Gaussian of this display redistributes the bin
  integrals and never changes the stored data;
* the Movie tab: frame-by-frame MP4 export and PNG stills.

The viewer takes a response of any route. A Plotly page,
`write_event_viewer(..., legacy=True)`, needs the extra `viewer`.

## What to read next

The methods behind the three orders are chapters 8 (order 0), 9 (order 1) and
10 (orders $\ge 2$); the events of a detector are chapter 3.
