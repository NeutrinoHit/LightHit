# Directed flash: a laser with a diffuser

`lighthit.directed_flash` computes the light of a point flash whose brightness
is any function of the angle to an axis, in all orders of scattering: order 0
and order 1 as integrals, the orders >= 2 from a directional table with source
harmonics. The table does not depend on the diffuser, on its axis or on the
place of the laser.

Code: `src/lighthit/emission.py` (the laws), `directed_flash.py` (the eight
steps with their formulas), `_directed_flash_numba.py` (order 1),
`_flash_receiver.py` (order 0, shared with the isotropic flash). Tests:
`tests/test_emission.py`, `test_directed_flash.py`,
`test_figures_directed_flash.py`; the table in `test_table_builders.py`.
Notebook: `notebooks/directed_flash.ipynb`. Chapter:
[A laser with a diffuser](book/11a-laser-with-diffuser.md). Every number of
this page is printed by `scripts/directed_flash_accuracy.py`.

```python
import lighthit as lh

laser = lh.DirectedFlash(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0,
                         axis=[0.0, 0.0, 1.0], emission=lh.LambertianEmission())
charge_pe = lh.Detector.open().flash_charge(laser)                    # no table
response = lh.Detector.open(laser="laser-450-directed").response(laser)   # with time
```

## The laws

| Class | Law | Parameters |
|---|---|---|
| `LambertianEmission()` | `cos(theta)/pi` in the forward half | |
| `GaussianEmission(width_deg)` | `exp(-theta^2/(2 sigma^2))`, normalised on the sphere | `sigma` |
| `EmissionTable(angle_deg, relative)` | linear between the measured angles | relative brightness, zeros allowed |
| `EmissionFunction(function, breaks_deg)` | any function of the angle in rad | angles of its edges |
| `HenyeyGreenstein(0.0)` | isotropic | |

Every phase function is an emission law: both are densities on the sphere that
depend on one angle. A law is normalised to one photon, so `photons` is the
number of photons that leave the diffuser.

## What is computed where

| Order | Method | Table |
|---|---|---|
| 0 | integral over the cap of the glass, the law on every ray | none |
| 1 | integral over the angle at the source and the angle of scattering; the azimuth is a finite sum of moments | none |
| >= 2 | one cell of the shower route with the channels `sqrt((2l + 1)/(4 pi)) f_l F_l` | `lighthit-laser-table --source-degree 64` |

The table is built once per wavelength:

```sh
lighthit-laser-table --model MODEL --settings SHOWER_DATA \
    --output laser-450-directed --wavelength 450 --source-degree 64 --jobs 4
```

It has 65 frequencies up to 1.2 rad/ns, dense at zero
(`lighthit.readout.table_frequencies`), and is read out on 321 uniform ones; the
orders >= 2 are smooth in time, and the sharp orders 0 and 1 do not go through it. With 4 processes the build took 72 min (Intel
Xeon Gold 5218 with other jobs running, December 2026; glass vertex of 96 and 192
angular pairs with the extrapolation); the file has 171 MB. The table of an isotropic flash has the same
frequencies and one harmonic. The directed table also serves an isotropic law.

`Detector.flash_charge` solves the zero frequency alone, in memory: 76 s for
the 288 OMs of the synthetic model with 14 threads of a MacBook Pro M4 Pro.

## Errors

Synthetic water at 450 nm: absorption 0.020 1/m, scattering 0.022 1/m,
Henyey-Greenstein `g = 0.9`; glass radius 0.2 m. "Look" is the cosine between
the OM axis turned to the light and the direction from the laser: 1 faces the
laser, -1 looks away.

The tables behind these numbers have the glass vertex of 96 angular pairs. The
orders >= 2 of an OM that looks away from the source are then 2.2 % high at
10 m and 18 % at 3 m for an isotropic source. The builder takes the vertex from
the settings of the bundle; `--angular-extrapolation` turns the extrapolation on
for a bundle built without it ("Near OMs that look away" below).

**Quadrature of order 1** against three times more nodes in every angle, OMs
at 3 to 200 m, 0 to 180 degrees to the axis, three looks:

| Law | charge: median, largest | 5 ns bins, L1 over the charge: median, largest |
|---|---|---|
| isotropic | 1.1e-5, 3.5e-5 | 6.8e-5, 1.2e-4 |
| matte | 5.0e-6, 3.7e-5 | 1.1e-4, 6.2e-3 |
| disc of 60 degrees, sharp edge | 1.7e-5, 2.2e-4 | 1.2e-4, 7.6e-3 |
| Gaussian 15 degrees | 4.7e-6, 4.5e-5 | 4.5e-4, 8.2e-3 |
| Gaussian 5 degrees | 4.8e-6, 7.2e-5 | 1.2e-3, 8.4e-3 |
| Gaussian 2 degrees | 6.1e-6, 1.2e-4 | 1.5e-3, 8.5e-3 |

Two details of the nodes carry this accuracy. Panels inside the cone of the
glass resolve the forward peak of the phase function: with Fournier-Forand
scattering their absence cost 1.6 % on the axis of a 5 degree beam at 20 m. A
ring of azimuths that crosses an edge of the law is cut there: without the cut
the disc of 60 degrees lost 0.7 %.

**Order 0** against four times finer rings: 7.4e-6 for the matte law at 3 m,
less for the others.

**Order 1 of an isotropic law** against the glass table of the isotropic
flash, two methods with nothing in common but the water:

| r, m | look 1 | look 0 | look -1 |
|---|---|---|---|
| 3 | -3.1e-3 | -2.8e-3 | +4.6e-3 |
| 5 | +6.2e-5 | -3.7e-4 | -2.1e-3 |
| 10 | -2.4e-5 | -1.2e-4 | -4.2e-4 |
| 20 | -1.5e-5 | -3.8e-5 | -1.3e-4 |
| 200 | -5.1e-6 | -4.9e-6 | -8.0e-6 |

The spectra agree within 0.4 to 0.8 % of the charge up to 0.6 rad/ns from 5 m
on. At higher frequencies the taper of the table damps its order 1; the integral has no
such limit, and its front is sharp.

**Orders >= 2 of an isotropic law** from the directed table (65 frequencies)
against an isotropic one with 321 equal steps on the 288 OMs at 30 to 300 m: charge equal to
2e-15, 5 ns bins within 1.1e-5 (L1 over the charge).

**Source harmonics.** Largest change of the orders >= 2 when the series ends at
32 or 48 instead of 64, r = 5 to 200 m:

| Law | L | 0 deg | 10 | 45 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|
| matte | 32 | 2.1e-7 | 9.8e-8 | 8.2e-6 | 6.8e-3 | 1.5e-4 | 6.5e-6 |
| | 48 | 3.1e-10 | 1.6e-10 | 1.7e-7 | 1.5e-3 | 4.1e-6 | 1.8e-8 |
| Gaussian 15 | 32 | 5.3e-5 | 1.5e-5 | 9.5e-6 | 1.3e-6 | 1.3e-8 | 9.5e-9 |
| Gaussian 5 | 32 | 5.0e-2 | 3.5e-2 | 1.7e-2 | 1.3e-4 | 2.3e-6 | 4.1e-5 |
| | 48 | 5.1e-3 | 1.7e-3 | 3.3e-4 | 1.5e-7 | 6.4e-9 | 4.2e-6 |
| Gaussian 2 | 48 | 9.3e-2 | 9.0e-2 | 2.7e-3 | 2.6e-6 | 1.2e-5 | 2.2e-4 |

**Photon Monte Carlo.** The script follows photons with a code of its own and
counts the length of their paths in rings about the axis (a shell of +-10 % in
the distance, 3 to 10 degrees in the angle); LightHit is averaged over the same
rings. The OMs look at 53 degrees to the line from the laser. 6.4e7 photons per
law. LightHit over the Monte Carlo minus one, %, a part of the 60 rings:

| Law | r, m | ring, deg | order 1 at a point | order 1 | >= 2 | share of >= 2 |
|---|---|---|---|---|---|---|
| matte | 10 | 5-15 | -0.1 +- 0.1 | -0.9 +- 0.1 | -2.1 +- 0.4 | 0.02 |
| matte | 40 | 40-50 | +0.1 +- 0.1 | +0.3 +- 0.1 | -0.2 +- 0.1 | 0.22 |
| matte | 40 | 85-95 | -0.1 +- 0.2 | +0.4 +- 0.2 | +0.2 +- 0.2 | 0.43 |
| matte | 40 | 130-140 | -0.2 +- 0.2 | +0.3 +- 0.2 | +0.3 +- 0.2 | 0.72 |
| matte | 100 | 5-15 | -0.1 +- 0.1 | +0.4 +- 0.1 | +0.3 +- 0.1 | 0.62 |
| matte | 100 | 40-50 | -0.0 +- 0.1 | +0.4 +- 0.1 | +0.1 +- 0.1 | 0.62 |
| matte | 100 | 130-140 | -0.7 +- 0.4 | -0.1 +- 0.4 | -0.0 +- 0.2 | 0.93 |
| Gaussian 15 | 10 | 0-3 | -0.0 +- 0.3 | -1.1 +- 0.3 | -1.1 +- 1.0 | 0.02 |
| Gaussian 15 | 10 | 5-15 | -0.0 +- 0.1 | -1.0 +- 0.1 | -2.6 +- 0.2 | 0.02 |
| Gaussian 15 | 40 | 0-3 | +0.0 +- 0.2 | +0.2 +- 0.2 | -0.2 +- 0.3 | 0.17 |
| Gaussian 15 | 40 | 40-50 | -0.0 +- 0.1 | +0.4 +- 0.1 | -0.0 +- 0.1 | 0.39 |
| Gaussian 15 | 40 | 85-95 | -0.1 +- 0.2 | +0.4 +- 0.2 | +0.1 +- 0.1 | 0.70 |
| Gaussian 15 | 40 | 130-140 | +0.2 +- 0.2 | +0.7 +- 0.2 | +0.2 +- 0.2 | 0.74 |
| Gaussian 15 | 100 | 0-3 | -0.1 +- 0.2 | +0.2 +- 0.2 | +0.2 +- 0.2 | 0.55 |
| Gaussian 15 | 100 | 5-15 | +0.0 +- 0.1 | +0.4 +- 0.1 | +0.1 +- 0.1 | 0.56 |
| Gaussian 15 | 100 | 40-50 | +0.0 +- 0.1 | +0.5 +- 0.1 | +0.3 +- 0.1 | 0.79 |
| Gaussian 15 | 100 | 130-140 | -0.9 +- 0.4 | -0.3 +- 0.4 | +0.2 +- 0.2 | 0.94 |
| Gaussian 5 | 10 | 0-3 | -0.0 +- 0.1 | -1.7 +- 0.1 | -4.2 +- 0.4 | 0.01 |
| Gaussian 5 | 10 | 5-15 | +0.0 +- 0.1 | -0.8 +- 0.1 | -2.6 +- 0.1 | 0.02 |
| Gaussian 5 | 40 | 0-3 | +0.0 +- 0.1 | +0.0 +- 0.1 | -0.6 +- 0.2 | 0.10 |
| Gaussian 5 | 40 | 40-50 | +0.1 +- 0.1 | +0.7 +- 0.1 | +0.1 +- 0.1 | 0.64 |
| Gaussian 5 | 40 | 85-95 | +0.0 +- 0.2 | +0.6 +- 0.2 | +0.2 +- 0.1 | 0.71 |
| Gaussian 5 | 40 | 130-140 | -0.5 +- 0.2 | +0.1 +- 0.2 | +0.1 +- 0.2 | 0.74 |
| Gaussian 5 | 100 | 0-3 | -0.0 +- 0.1 | +0.3 +- 0.1 | +0.1 +- 0.1 | 0.40 |
| Gaussian 5 | 100 | 5-15 | -0.1 +- 0.0 | +0.3 +- 0.0 | +0.1 +- 0.0 | 0.56 |
| Gaussian 5 | 100 | 40-50 | +0.3 +- 0.2 | +0.9 +- 0.2 | +0.2 +- 0.1 | 0.91 |
| Gaussian 5 | 100 | 130-140 | -0.6 +- 0.4 | -0.0 +- 0.4 | +0.2 +- 0.1 | 0.94 |
| Gaussian 2 | 10 | 0-3 | +0.1 +- 0.1 | -2.7 +- 0.1 | -8.9 +- 0.3 | 0.00 |
| Gaussian 2 | 10 | 5-15 | -0.1 +- 0.1 | +0.4 +- 0.1 | -1.4 +- 0.2 | 0.08 |
| Gaussian 2 | 40 | 0-3 | -0.0 +- 0.1 | -0.3 +- 0.1 | -3.4 +- 0.1 | 0.06 |
| Gaussian 2 | 40 | 40-50 | +0.1 +- 0.1 | +0.7 +- 0.1 | +0.1 +- 0.1 | 0.65 |
| Gaussian 2 | 40 | 85-95 | +0.0 +- 0.1 | +0.6 +- 0.1 | +0.2 +- 0.1 | 0.71 |
| Gaussian 2 | 40 | 130-140 | -0.1 +- 0.2 | +0.4 +- 0.2 | +0.1 +- 0.2 | 0.74 |
| Gaussian 2 | 100 | 0-3 | +0.0 +- 0.1 | +0.2 +- 0.1 | -2.3 +- 0.1 | 0.27 |
| Gaussian 2 | 100 | 5-15 | -0.2 +- 0.0 | +0.3 +- 0.0 | +0.1 +- 0.0 | 0.74 |
| Gaussian 2 | 100 | 40-50 | +0.2 +- 0.2 | +0.8 +- 0.2 | +0.2 +- 0.1 | 0.91 |
| Gaussian 2 | 100 | 130-140 | -0.3 +- 0.5 | +0.2 +- 0.5 | +0.2 +- 0.1 | 0.94 |

* The Monte Carlo counts light at a point, LightHit at the glass. The glass
  takes away the scatterings of the last `2R/3 = 0.13 m` before the centre, in
  every order, and saves the extinction on them: about
  `-n (2R/3)/r + mu_t 2R/3` for order `n` close to the axis, that is -0.8 % for order 1
  and -2.1 % for order 2 at 10 m. This is the difference of the column "order
  1" at 10 m. With a sphere of 1 mm ("at a point") order 1 agrees within the
  statistical error of the Monte Carlo: over the 60 rings the deviations are 1.3
  of it (rms), and at most 0.2 % where it is below 0.1 %.
* From 40 m on the orders >= 2 agree within 0.7 % in every ring whose
  statistical error is below 0.5 %, except the axis of the 2 degree beam.
* On the axis of the 2 degree beam, within 3 degrees, the harmonics up to 64
  lose 2 to 3 % of the orders >= 2, and 9 % at 10 m. They are 6 % of the
  light there at 40 m and 27 % at 100 m, so the charge changes by less than
  0.7 %. Beams narrower than 2 degrees were not compared.

**Baikal water.** The same comparison with the BGVD model at 532 nm (absorption
0.0588 1/m, scattering 0.014 1/m, `g = 0.9`, glass radius 0.216 m), table with
the extrapolated vertex. The larger extinction shifts every order from 40 m on
by `mu_t 2R/3 = 1.0 %` minus `n (2R/3)/r`: order 1 is 0.1 to 1.4 % and the
orders >= 2 are -0.6 to +1.3 % off the light at a point, except the axis of
the 2 degree beam (-3.5 % at 40 m, 2 % of the light there). At a point order 1
agrees within 0.45 % in all 60 rings, and within 0.2 % where the statistical
error is below 0.1 %.

**Near OMs that look away.** `near` follows photons into whole glass spheres and
counts the first entry. Baikal water of the BGVD model at 532 nm (absorption
0.0588 1/m, scattering 0.014 1/m, `g = 0.9`), glass radius 0.216 m, 5.6e8 photons
per distance. Orders >= 2 of LightHit over the Monte Carlo minus one, %, for an
OM that looks away from the laser, with the glass vertex of 96 angular pairs
and with the extrapolation from 96 and 192:

| Law | angle to the axis | 3.05 m: 96, extrapolated | 5 m | 10 m |
|---|---|---|---|---|
| isotropic | | +11.3, -2.8 (+- 0.6) | +5.0, -1.5 (+- 0.5) | +1.6, -0.6 (+- 0.5) |
| matte | 0 | +15.5, -3.4 (+- 0.7) | +6.1, -1.9 (+- 0.6) | +1.8, -0.7 (+- 0.6) |
| matte | 90 | +0.2, -1.0 (+- 0.6) | +0.5, -0.2 (+- 0.7) | +0.4, +0.1 (+- 0.7) |
| Gaussian 15 | 0 | +33.3, -7.3 (+- 0.9) | +11.9, -3.5 (+- 0.7) | +2.9, -1.4 (+- 0.8) |
| Gaussian 15 | 45 | +3.1, +0.1 (+- 0.8) | +0.7, -0.6 (+- 0.8) | +0.6, +0.0 (+- 0.8) |
| Gaussian 15 | 90 | -14.8, -7.6 (+- 1.0) | +1.2, +1.1 (+- 1.1) | +0.1, +0.0 (+- 1.5) |

The extrapolation makes the excess on the axis 2 to 5 times smaller and turns
its sign. On the axis at 3 m the orders >= 2 are 3 to 6 % of the scattered light
of such an OM, so what remains is about 0.2 % of its scattered light. An OM that faces
the laser within 45 degrees of the axis agrees within 1.4 % at 3 m and 0.3 %
from 5 m on, with either vertex. Behind a matte plate at 3 m the orders >= 2 of an OM that
looks away are 15 to 17 % high with both vertices, and 2 +- 2 % at 5 m.

The extrapolation takes 2.6 times the time and up to 6.5 GB of memory per
process: `--jobs 2` on a computer with 24 GB. The table for Baikal water at
532 nm, 3 to 488 m, took 85 min with two processes on the M4 Pro and has 284 MB.
Its charges of an isotropic flash at the centre of the array agree with the
isotropic table of the same model within 0.1 % on all 1440 OMs.

## Time

One flash on the 288 OMs with bins, best of five, 6 threads of an M4 Pro with
other jobs running:

| Law | all orders | order 0 | order 1 | orders >= 2 |
|---|---|---|---|---|
| isotropic | 58 ms | 1.5 ms | 45 ms | 8.6 ms |
| matte | 52 ms | 1.8 ms | 39 ms | 8.4 ms |
| Gaussian 15 degrees | 66 ms | 1.7 ms | 52 ms | 8.1 ms |
| Gaussian 2 degrees | 80 ms | 1.7 ms | 66 ms | 8.3 ms |

The 1440 OMs of the BGVD model with the table for 532 nm take 187 ms for the
matte law, 229 ms for 15 degrees and 282 ms for 2 degrees.

Reading the table takes 1.6 s, once. The isotropic route takes 51 ms for its
flash on the same machine.

## Limits

* The law depends on one angle. A diffuser without symmetry about its axis
  needs the channels `m != 0`; the table already holds them, the law classes
  and order 1 do not.
* The laser is a point. Its housing casts no shadow.
* The flash is instantaneous and has one wavelength. A pulse shape is a
  convolution of the bins.
* An OM outside the radial range of the table gets the orders 0 and 1 only
  if its light is below the threshold; otherwise the call raises an error.

## Figures

| Step | Figure |
|---|---|
| the laws | ![](figures/directed_flash/01-emission-laws.png) |
| charge at 20 m around a beam of 15 degrees, by order | ![](figures/directed_flash/02-charge-around.png) |
| map of the charge, isotropic source | ![](figures/directed_flash/03-charge-map.png) |
| map of the charge, beam of 15 degrees | ![](figures/directed_flash/04-charge-map.png) |
| light in time on the axis | ![](figures/directed_flash/05-waveforms.png) |
| at 90 degrees | ![](figures/directed_flash/06-waveforms.png) |
| behind the laser | ![](figures/directed_flash/07-waveforms.png) |
