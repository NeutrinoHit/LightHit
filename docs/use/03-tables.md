# Tables for the scattered light

Scattered light depends on the water and on the OM, and is the same for every
event. LightHit computes it once, writes it to a directory and reads it
afterwards. One directory serves electrons, muons, neutrinos and any
arrangement of the OMs.

```{admonition} What it costs
:class: note

The build runs for several hours. For the water and the OM of
{doc}`02-first-light` it took **6 h 30 min** with 30 processes on a Linux server
with 32 cores (Intel Xeon Gold 5218, 25 December 2026), and wrote 39 GB. If somebody gave
you a directory for your water and OM, go to [its check](#check-the-directory).
```

## Build

The programs that build tables are in the repository. Take the version you
installed:

```sh
git clone --branch v0.4.0a6 https://github.com/neutrinohit/LightHit.git
python LightHit/tools/tables/build_receiver_bundle.py \
    --model baikal-2021.npz --output baikal-2021 --jobs 32
```

`--jobs` is the number of processes; take the number of cores, or fewer if
memory is short. In water clearer than that of Baikal add `--far-step 6`: it puts
the rows of the muon tables 6 m apart beyond 60 m from the track. Without it the
build may then stop at its own check of the interpolation.

The build runs 22 stages and names each one. If it stops, repeat the same
command: it continues from the last finished stage. With `--plan` added it
prints the stages and computes nothing.

## Check the directory

```sh
python LightHit/tools/tables/build_receiver_bundle.py --output baikal-2021 --check
export LIGHTHIT_DATA="$PWD/baikal-2021"
```

The check compares every file with the checksum written at the end of the
build. The variable `LIGHTHIT_DATA` tells LightHit where the directory is; set
it in every new shell. The directory holds the model and the tables:

```text
baikal-2021/
    model/bgvd-model.npz     the water and the OMs
    tables/                  the scattered light
    bundle.json              checksums
```

## The whole light of the electron

Now repeat the electron of {doc}`02-first-light`, with scattering:

```python
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open()
sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
electron = Primary(11, 100.0, (30.0, 0.0, 0.0), (0.30, -0.20, 0.93))
event = sim.run([electron], seed=3, particles="all")
response = detector.response(event)
print(response.charge_pe.sum(), "pe,", response.active.sum(), "OMs")
print(response.charge_components_pe.sum(axis=0))
```

The array receives {{ "%.1f" % ch03.total_pe }} pe, and {{ ch03.active }} OMs get at least 0.01 pe.
The last line splits the sum by the number of scatterings on the way:
{{ "%.1f, %.1f and %.1f" % (ch03.orders_pe[0], ch03.orders_pe[1], ch03.orders_pe[2]) }} pe for none, one, and two or more.

```python
import matplotlib.pyplot as plt

om = response.charge_pe.argmax()
time_ns = response.time_origin_ns[om] + response.relative_time_edges_ns
for order, label in enumerate(["direct", "scattered once", "scattered twice or more"]):
    plt.stairs(response.components_pe[om, :, order], time_ns, label=label)
plt.yscale("log")
plt.ylim(1e-4, 10)
plt.xlim(time_ns[0], time_ns[0] + 400)
plt.xlabel("time after the start of the electron, ns")
plt.ylabel("photoelectrons per bin of 5 ns")
plt.legend()
plt.savefig("electron.png")
```

```{figure} ../figures/use/electron.png
:width: 75%

The brightest OM. Direct light comes within two bins; scattered light took longer
paths and forms the tail. The weak green light before the front and the waves
at $10^{-3}$ and below are not physical: this part is computed at frequencies up to
1.2 rad/ns, and a sharp front needs higher ones.
```

## Reading a response

Every calculation returns the same arrays. $D$ is the number of OMs and $B$
the number of time bins.

| Array | Shape | Meaning |
|---|---|---|
| `charge_pe` | $(D)$ | expected photoelectrons at all times |
| `charge_components_pe` | $(D, 3)$ | the same by scatterings: none, one, two or more |
| `bins_pe` | $(D, B)$ | photoelectrons in each time bin |
| `components_pe` | $(D, B, 3)$ | the bins by scatterings |
| `relative_time_edges_ns` | $(B + 1)$ | edges of the bins from the zero of the OM |
| `time_origin_ns` | $(D)$ | zero of time of each OM |
| `active` | $(D)$ | true for a charge of at least 0.01 pe |
| `metadata` | | how the numbers were obtained |

Three things to know:

* The bins cover 800 ns. Light that comes later is in `charge_pe` only. For bins
  of another width write `lh.Detector.open(bin_ns=2.5)`; the charge stays the same.
* The OMs that are not active may have a charge and empty bins.
* Light scattered twice or more comes from a finite band of frequencies. Its
  bins can be slightly negative; take the sum from `charge_pe`.

`response.save("event.npz")` writes everything to a file.

## Look at it

```python
import webbrowser

source = detector.components(event)
page = lh.write_event_viewer(lh.viewer_payload(response, source=source), "electron.html")
webbrowser.open(page.resolve().as_uri())
```

The page works without a network. Press play: the OMs light up in the order in
which the light reaches them. Drag to turn the array, use the wheel to zoom,
click an OM to see its signal in time.

## A compact copy for a colleague

```sh
lighthit-tables pack --bundle baikal-2021 --output baikal-2021-exact --deflate
lighthit-tables unpack --input baikal-2021-exact --output copy-of-baikal-2021
lighthit-tables verify --bundle copy-of-baikal-2021
```

`pack` leaves out every table that can be computed from the others: 38 GB
became 20 GB in 10 min on the same server. `unpack` computes them again, 17 min and
up to 15 GB of memory, and `verify` compares the result with the checksums.
