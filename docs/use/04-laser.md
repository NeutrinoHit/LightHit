# How much light does a laser flash produce?

```python
import numpy as np
import lighthit as lh

detector = lh.Detector.open()
flash = lh.IsotropicFlash.monochromatic(
    [-62.0, -385.0, 361.0], 1e15, 532.0, time_ns=0.0
)
distance = np.linalg.norm(detector.model.detector.positions_m - flash.position_m,
                          axis=1)
nearest = np.argsort(distance)
for count in (1, 10):
    oms = nearest[:count]
    charge = detector.subset(oms).flash_charge(flash)
    print(oms, charge)
```

This is the calibration flash from the [laser notebook](../../notebooks/laser.ipynb).
It emits $10^{15}$ photons isotropically at 532 nm. The coordinates are in
metres and the emission time is in nanoseconds. The output pairs OM
indices with expected photoelectrons.

## What it looks like

```{viewer} laser
```

Press play, drag to turn the array, click the scene and use the wheel to
zoom. Each OM glows with its expected signal on the detector clock.
{doc}`These pages <index>` use the layout of Baikal-GVD in 2021 with
synthetic water and OMs, so this flash is at 450 nm.

## A few OMs without a laser table

`flash_charge` adds direct light, light scattered once and light scattered
two or more times. It reads the model and the glass settings from
`tables/shower-data.json`. The integrated charge is the spectrum at
zero frequency, so LightHit solves for that frequency alone in memory.

| Nearest OMs | Time | Largest relative charge difference from production |
|---:|---:|---:|
| 1 | 27.9 s | $3.78 \times 10^{-11}$ |
| 10 | 27.7 s | $1.36 \times 10^{-9}$ |

The times are for a MacBook Pro M4 Pro with 24 GB of memory. Each call
solves for a range of distances extending past the farthest selected OM.
Much of the work is common to both sizes. For each OM the comparison
uses the absolute charge difference divided by its production charge.

## Repeated flashes across the array

```sh
NUMBA_NUM_THREADS=1 PYTHONPATH=src python tools/tables/build_glass_laser.py \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-charge-532 --wavelength 532 --frequencies 1 --jobs 1
```

Run this once from the checkout in a fresh output directory. The command
took **31.0 s** on the Mac, including startup and the final check.
The directory occupied 48 KiB. The table keeps the production glass
settings and stores only zero frequency. You can move the flash and
reuse the table at the same wavelength within its distance range.

```python
charge_detector = lh.Detector.open(laser="laser-charge-532")
charge = charge_detector.response(flash).charge_pe
print(charge.shape, charge.sum())
```

The builder declares the one-frequency grid in `laser-data.json`, so the
reader uses the same grid. Keep the production directory separate.

With four threads the first call on the 1440 OMs took 0.121 s.
The median of the next five was **0.00959 s**. Every charge matched the
production result exactly for this flash. Use only `charge_pe` here.
The scattered time bins are empty.

Adding a few frequencies can give misleading arrival times. In a test
with four frequencies, the charges still matched exactly. The Fourier
sum repeated every 15.708 ns inside an 800 ns window. Late light folded
back into earlier bins. This is time aliasing.

## The production waveform

```{warning}
The production table at 532 nm took **4187 s** with three worker
processes, according to its `build.json`. Skip the build if you have the
matching table. The finished directory occupied about 8.9 MB.
```

```sh
PYTHONPATH=src python tools/tables/build_glass_laser.py \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --settings "$LIGHTHIT_DATA/tables/shower-data.json" \
    --output laser-glass-532 --wavelength 532 --jobs 3
export LIGHTHIT_LASER_DATA="$PWD/laser-glass-532"
```

The default grid has 321 frequencies. The builder takes the distance
range from the centre of the array to its farthest OM and records it in
`laser-data.json`, so a subset of the OMs reads the same table. Two
distant OMs in this example lay outside the range and received direct
light alone. For a flash away from the centre, give the largest distance
from the flash to an OM, in metres, with `--max-radius`.

```python
import os
from pathlib import Path

laser = Path(os.environ.get("LIGHTHIT_LASER_DATA", "laser-glass-532"))
detector = lh.Detector.open(laser=laser)
response = detector.response(flash)
print(response.active.sum(), response.bins_pe.shape)
```

The explicit path also works if Python was running before the shell
export. With the environment from {doc}`the environment setup <02-environment>` already set,
`lh.Detector.open()` finds the production table directly.

On the Mac the production flash calculation took **0.312 s** warm with
four threads, excluding model and kernel setup. Of 1440 OMs, 937 were
active. Each waveform has 160 bins
of 5 ns. The integrated charge covers all arrival times. The bins cover
a finite window and an inactive OM may have no detailed waveform.

## Save the charges and open the viewer

```python
import webbrowser

np.savez_compressed(
    "laser-response.npz",
    uid=detector.model.detector.identifiers["uid"],
    charge_pe=response.charge_pe,
    bins_pe=response.bins_pe,
    active=response.active,
    time_origin_ns=response.time_origin_ns,
    relative_time_edges_ns=response.relative_time_edges_ns,
)
om = response.charge_pe.argmax()
edges_ns = response.time_origin_ns[om] + response.relative_time_edges_ns
print(edges_ns, response.bins_pe[om])

payload = lh.viewer_payload(response, source=flash, event_id="laser")
page = lh.write_event_viewer(payload, "laser.html")
webbrowser.open(page.resolve().as_uri())
```

Row `om` identifies the same module in every per-OM array. Add its time
origin to the relative edges to read the bins on the detector clock.
Small negative values in the tails can come from ringing in the finite
Fourier sum. Use `charge_pe` for the integrated signal.

Open `laser.html` in a browser if it does not open automatically.
The page works offline and `laser.json` holds the viewer data.
For light from a charged track, continue with {doc}`the muon calculation <05-muon>`.
