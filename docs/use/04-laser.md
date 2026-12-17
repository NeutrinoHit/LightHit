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
took 17 s on a MacBook Pro M4 Pro for the 288 OMs. The array
receives 502 pe, and the charge grows in proportion to the number of photons.

## The time profile

The signal in time needs a table for the wavelength of the laser. Build it
once, next to the directory of {doc}`03-tables`:

```sh
python LightHit/tools/tables/build_glass_laser.py \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-450 --wavelength 450 --jobs 3
export LIGHTHIT_LASER_DATA="$PWD/laser-450"
```

This took 41 min on the same computer with three processes. The table holds for
every position of the flash inside the array. For a flash far outside, add
`--max-radius` with the distance in metres from the flash to the farthest OM.
An interrupted build continues when the command is repeated.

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
flash takes 0.05 s. With `LIGHTHIT_LASER_DATA` set, `lh.Detector.open()`
finds the table by itself.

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
