# Synthetic flash and glass tables

The public demonstration places a line flash 30 m above the centre of an
array of down-looking glass spheres. The inputs define a deterministic
optical example. Its attenuation and response curves are synthetic.

```sh
lighthit-demo geometry
lighthit-demo cache --cache demo-cache
lighthit-demo run --cache demo-cache --output demo-output
```

`cache` integrates four first-entry products and solves the radiative transfer
equation (RTE) for the flash. Compatible tables are reused on subsequent calls.
`run` requires the cache and writes the photoelectron response, viewer and a
manifest. The [stand-alone notebook](../notebooks/lighthit-standalone.ipynb)
uses the same prepared inputs.

```python
from lighthit.examples.synthetic import baikal_like_detector, example_sources, load_demo_kernel

detector = baikal_like_detector()
kernel = load_demo_kernel("demo-cache", detector)
flash = example_sources(detector)["laser"]
response = kernel.transport(flash)
response.save("laser-response.npz")
```

## Model

`synthetic_medium_model` defines its visible-band samples in
the table below. The coefficients are per metre. Linear interpolation
between the knots gives the water at other wavelengths. The HG scattering
law uses mean cosine 0.9, also used in the synthetic point Green example.

| Wavelength (nm) | Absorption | Scattering | Phase index | Group index |
|---:|---:|---:|---:|---:|
| 400 | 0.030 | 0.030 | 1.344 | 1.386 |
| 450 | 0.020 | 0.022 | 1.339 | 1.374 |
| 500 | 0.040 | 0.017 | 1.336 | 1.367 |

The default detector has one cluster. Eight strings sit at azimuth
`2π j / 8` on a 25 m radius. Each string carries six OMs spaced 15 m apart
and centred vertically. Additional clusters use a 180 m pitch along x.

The 0.20 m glass radius gives the projected area πR². A quadratic arrival
acceptance `A(x)=0.45 + 0.45x + 0.10x²` has `A(−1)=0.10`, `A(0)=0.45`, and `A(1)=1`. The spectral efficiency is a Gaussian
centred at the flash line with peak 0.20 and width 90 nm. The flash emits
10¹⁰ photons. The inputs and pose are the definitions of the synthetic
fixture in `examples/synthetic.py`.

## Full grids

The directional calculation uses the standard spatial quadrature and 220 spline
radii. The standard transport grids solve at 65 frequencies, dense at small
frequency (`readout.table_frequencies`), and interpolate to 321 equally spaced
ones for time readout. Both grids extend to 1.2 rad/ns. An isotropic
emitter contributes only the source monopole, so its angular source basis has
degree zero. The scattering basis retains degree 96. A line at 450 nm needs a single exact
wavelength. The first-entry tables use the full angular, path integration and
time grids, with logarithmic radial spacing at most 0.05 as studied in
[Order-1 tables](order1-tables.md#lookup).

On 2026-12-25 with four Numba threads of an Apple M4 Pro, the first-entry tables
took 6 minutes and the directional table 13 minutes, 19 minutes in total. The
complete cache occupied 1,588,312,480 bytes (1.48 GiB). Measure the complete build in a
fresh directory with

```sh
NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/synthetic_measurements.py --cache measured-cache
```

The flash uses the directional RTE table for both scattered contributions.
The four pencil products supply the first-entry profiles used in track and
shower calculations. The [table-building notebook](../notebooks/synthetic_glass_tables.ipynb)
reads rows from those full grids.

```mermaid
flowchart LR
    flash[Flash and OM positions] --> direct[Order 0 arrival]
    flash --> single[Order 1 first entry]
    flash --> multiple[Order ≥2 transport]
    directional[Directional RTE table] --> single
    directional[Directional RTE table] --> multiple
    direct --> bins[Photoelectrons per OM and time bin]
    single --> bins
    multiple --> bins
```

| Product | Construction |
|---|---|
| `q1-reference` | Integrate incoming pencils over paths that first reach the glass. |
| `q1-adaptive` | Store a downsampled time CDF for fast interpolation, with error bounds. |
| `geometry` | Store cumulative straight-path geometry moments before applying the optics. |
| `q1-bands` | Fold the geometry with attenuation and detector response at the flash line. |
| Directional RTE | Solve the directional response at the flash line for order 1 and order ≥2. |

![Reference pencil profiles](figures/synthetic_glass_tables/01-cumulative-rows.png)
![Adaptive time grid](figures/synthetic_glass_tables/02-adaptive-profile.png)
![Straight-path geometry](figures/synthetic_glass_tables/03-cumulative-rows.png)
![Optically weighted path profiles](figures/synthetic_glass_tables/04-cumulative-rows.png)
