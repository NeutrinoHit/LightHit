# A laser flash with tables of its own

The demonstration places a flash of 450 nm 30 m above the centre of one
cluster of Baikal-GVD, `lighthit.baikal_model()`. A flash of one wavelength
needs small tables, so a laptop goes through all the steps, from the water to
the page of the event.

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
import lighthit as lh
from lighthit.examples.flash import example_sources, load_demo_kernel

detector = lh.baikal_model().detector
kernel = load_demo_kernel("demo-cache", detector)
laser = example_sources(detector)["laser"]
response = kernel.transport(laser)
response.save("laser-response.npz")
```

## Model

The water and the optical module (OM) are those of `lighthit.baikal_model`; their
numbers and origin are in `src/lighthit/assets/baikal-2021.json`. At the line
of the flash, 450 nm:

| Quantity | Value |
|---|---|
| Absorption | 0.0760 1/m, length 13.2 m |
| Scattering | 0.0190 1/m, length 52.6 m |
| Phase index | 1.3413 |
| Group index | 1.3713 |
| Efficiency of the OM | 0.2525 |
| Radius of the glass | 0.216 m |
| Acceptance head-on, from the side, from behind | 0.999 / 0.308 / 0.014 |

Scattering follows the Henyey–Greenstein law with the mean cosine 0.9. One
cluster has a string in the centre and seven on a circle of 60 m, with 36 OMs on
a string at steps of 15 m, 288 OMs in all. The flash emits 10¹⁰ photons.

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
took 6 min 38 s and the directional table 23 s, 7 minutes in total. The
complete cache occupied 1,588,792,283 bytes (1.48 GiB). Measure the complete build in a
fresh directory with

```sh
NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/flash_demo_measurements.py --cache measured-cache
```

The flash uses the directional RTE table for both scattered contributions.
The four pencil products supply the first-entry profiles used in track and
shower calculations. The [table-building notebook](../notebooks/flash_tables.ipynb)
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

![Reference pencil profiles](figures/flash_tables/01-cumulative-rows.png)
![Adaptive time grid](figures/flash_tables/02-adaptive-profile.png)
![Straight-path geometry](figures/flash_tables/03-cumulative-rows.png)
![Optically weighted path profiles](figures/flash_tables/04-cumulative-rows.png)
