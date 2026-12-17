# Where does LightHit look for data?

```sh
export LIGHTHIT_DATA="$PWD/data/lighthit-glass-data"
export LIGHTHIT_LASER_DATA="$PWD/laser-glass-532"
unset LIGHTHIT_SHOWER_DATA LIGHTHIT_MUON_DATA
export NUMBA_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
python -c 'import lighthit as lh; print(lh.Detector.open().n_oms)'
```

Run this from the directory containing `data/`. Adjust the paths to
your unpacked bundle and production laser directory. The last command
prints the number of optical modules (OMs). It checks that LightHit can
open the model. The optical tables open on the first response.

The laser table is read on the first flash only, so the variable may
point at a table that is still to be built. Clearing the route overrides
lets LightHit find the tables belonging to the selected bundle.

## Which variables can I set?

The source paths below start at `src/lighthit/` unless they name a tool,
a dependency or a notebook. Notebook settings apply only to the named
notebooks.

| Variable | Value | Reader | Without it |
|---|---|---|---|
| `LIGHTHIT_DATA` | Bundle directory containing `model/bgvd-model.npz` | `detector.py:Detector.open` via `_environment_path` | Pass the directory to `Detector.open(path)` or it raises `ValueError` |
| `LIGHTHIT_LASER_DATA` | Laser directory containing `laser-data.json` and the directional table | `detector.py:Detector.open` via `_environment_path` | Supply `laser=` for a waveform or use `flash_charge` for total charge |
| `LIGHTHIT_SHOWER_DATA` | Shower manifest or its directory | `shower/data.py:ShowerData.find` | Searches `tables/rte-cache/` and its parent for `shower-data.json`, then `muon-data.json` |
| `LIGHTHIT_MUON_DATA` | Muon manifest or its directory | `muon/data.py:MuonData.find` | Searches the same directories for `muon-data.json` |
| `NUMBA_NUM_THREADS` | Numba thread pool size | `numba/core/config.py:_EnvReloader.process_environ` | Uses the available CPU count |
| `OPENBLAS_NUM_THREADS` | Threads of one matrix product in the NumPy wheels for Linux | OpenBLAS library of NumPy | Uses the available CPU count |
| `PYTHONPATH` | Extra Python import directories | `tools/tables/build_receiver_bundle.py:Builder.execute` | Prepends the checkout's `src/` to an empty search path extension |
| `LIGHTHIT_DEMO_CACHE` | Synthetic table directory | `synthetic_glass_tables.ipynb` and `lighthit-standalone.ipynb` setup cells | `demo-cache` |
| `LIGHTHIT_DEMO_OUTPUT` | Synthetic result directory | `lighthit-standalone.ipynb` setup cell | `lighthit-demo-output` |
| `LIGHTHIT_LASER_OUTPUT` | Flash result directory | `laser.ipynb` setup cell | `laser-output` |

Both route searches raise `FileNotFoundError` if no suitable manifest
exists. `flash_charge` always reads the glass settings directly from
`$LIGHTHIT_DATA/tables/shower-data.json`.

Set `NUMBA_NUM_THREADS` before starting Python. For example,
`lh.Detector.open(threads=4)` requests four threads for muons and
showers, up to the pool size. The bundle builder sets its own worker
environment. Its `--jobs` counts processes.

### One thread for the matrix library

LightHit computes many small matrix products at once, one on each of its
threads. On Linux the OpenBLAS library inside NumPy would split every
product over all CPUs again, and the two sets of threads would wait for
each other. Set `OPENBLAS_NUM_THREADS=1` before starting Python. With a
NumPy that uses MKL, set `MKL_NUM_THREADS=1`.

A 1 TeV muon that lit 297 OMs of the synthetic array took 1096 s on a Linux
server with 32 threads without this setting and **640 s** with it. The total
charges agreed to 1e-10.

Continue with {doc}`the detector examples <03-medium-and-detector>` to inspect the model or
{doc}`the laser example <04-laser>` to calculate a flash.
