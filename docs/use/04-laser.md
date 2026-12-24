# A laser flash

A calibration laser sends a short flash of one wavelength in all directions.

```{viewer} laser
```

## The charge

```python
import lighthit as lh

detector = lh.Detector.open()
flash = lh.IsotropicFlash.monochromatic(
    position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)
charge_pe = detector.flash_charge(flash)
print(charge_pe.sum(), charge_pe.max())
```

The flash emits $10^8$ photons of 450 nm at 20 m from the centre of the
array. `flash_charge` returns the expected photoelectrons of every OM with all
scatterings. It solves the transport of this one wavelength in memory, which
took 64 s on a MacBook Pro M4 Pro for the 288 OMs. The array
receives 502 pe, and the charge grows in proportion to the number of photons.

## The time profile

The signal in time needs a table for the wavelength of the laser. Build it
once, next to the directory of {doc}`03-tables`:

```sh
lighthit-laser-table \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-450 --wavelength 450 --jobs 3
export LIGHTHIT_LASER_DATA="$PWD/laser-450"
```

This took 100 min with three processes on an Intel Xeon Gold 5218 that ran twice as
many jobs as it has cores (December 2026); a free machine is faster. The table is built
once for a wavelength and serves every position of the flash inside the array. For a
flash far outside, add `--max-radius` with the distance in metres from the flash to the
farthest OM. An interrupted build continues when the command is repeated.

```python
import matplotlib.pyplot as plt

detector = lh.Detector.open(laser="laser-450")
response = detector.response(flash)
om = response.charge_pe.argmax()
time_ns = response.time_origin_ns[om] + response.relative_time_edges_ns
for order, label in enumerate(["direct", "scattered once", "scattered twice or more"]):
    plt.stairs(response.components_pe[om, :, order], time_ns, label=label)
plt.xlim(time_ns[0], time_ns[0] + 200)
plt.xlabel("time after the flash, ns")
plt.ylabel("photoelectrons per bin")
plt.legend()
plt.savefig("flash.png")
```

```{figure} ../figures/use/flash.png
:width: 75%

The brightest OM, by the number of scatterings.
```

The charges agree with `flash_charge` to 2 parts in $10^9$. With the table one
flash takes 0.014 s. With `LIGHTHIT_LASER_DATA` set, `lh.Detector.open()`
finds the table by itself.

## A laser with a diffuser

The brightness of a diffuser depends on the angle to its axis. Give the axis and
the law: a matte plate, a beam, or your own measured table.

```python
diffuser = lh.EmissionTable(angle_deg=[0, 20, 40, 60, 80, 180],
                            relative=[1.0, 0.97, 0.80, 0.45, 0.08, 0.0])
laser = lh.DirectedFlash(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0,
                         axis=[0.0, 0.0, 1.0], emission=diffuser)
print(detector.flash_charge(laser).sum())
```

The angles are in degrees, the brightness in any unit. `lh.LambertianEmission()`
is a matte plate and `lh.GaussianEmission(width_deg=5.0)` a beam. The charge of
the 288 OMs took 76 s. All orders of scattering are included.

The time profile needs a larger table. The law of the diffuser is a sum of Legendre
polynomials of the angle to the axis, and the table holds the light of each of them up
to degree 64, so one table serves every diffuser, axis and position:

```sh
lighthit-laser-table \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-450-directed --wavelength 450 --source-degree 64 --jobs 4
```

This takes about an hour (72 min on 4 processes of an Intel Xeon Gold 5218 with other
jobs running, December 2026).

Then
`lh.Detector.open(laser="laser-450-directed").response(laser)` returns the charge
and the time bins in less than 0.1 s, after 1.3 s for reading the table. The
[chapter on the laser with a diffuser](../book/11a-laser-with-diffuser.md)
explains the method.

`LIGHTHIT_DATA` may hold two files of a bundle alone, `model/bgvd-model.npz` and
`tables/shower-data.json`: a laser needs nothing else. Both builds take up to
6.5 GB of memory per process, so use fewer processes if memory is short.

The notebook [Laser in a detector](../../notebooks/laser_workshop.ipynb) goes the
whole way for a detector of your own: the table, seven lasers, plots of the
charge and time, the 3D viewer and the files with the numbers.

## Save and look

```python
import numpy as np

np.savetxt("flash-charge.csv",
           np.column_stack((np.arange(detector.n_oms), response.charge_pe)),
           fmt=["%d", "%.6g"], delimiter=",", header="om,charge_pe", comments="")
response.save("flash.npz")
page = lh.write_event_viewer(lh.viewer_payload(response, source=flash), "flash.html")
print(page)
```

Open `flash.html` in a browser.
