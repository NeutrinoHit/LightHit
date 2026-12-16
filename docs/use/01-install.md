# What do I need to install?

```sh
python -m pip install --pre 'lighthit[accelerate]'
lighthit-selftest
```

Use Python 3.11 or newer for LightHit. Choose Python 3.12 or newer
if you also plan to run Geant4. The self-test runs a small flash with
public inputs. The first calculation can take longer while Numba compiles
the numerical routines.

| If you want to… | Install or prepare |
|---|---|
| Read a model and inspect the OMs | `python -m pip install --pre lighthit` brings in NumPy and SciPy |
| Calculate light and write the offline viewer | `python -m pip install --pre 'lighthit[accelerate]'` adds Numba |
| Use the optional Plotly viewer | `python -m pip install --pre 'lighthit[accelerate,viewer]'` adds Plotly for `legacy=True` |
| Generate charged tracks in water | Also run `python -m pip install --pre lighthit-g4` |
| Decay polarised taus with Pythia 8 | Install the separate package with `python -m pip install --pre 'lighthit-g4[pythia]'` |
| Build optical tables | From the root of a LightHit checkout, run `python -m pip install -e '.[accelerate]'` to use the scripts under `tools/tables/` |

The default HTML viewer works offline without Plotly. The Linux and
macOS wheels of `lighthit-g4` include Geant4. On first use the package
looks for the Geant4 datasets and downloads any that are missing.
The examples use LightHit 0.4.0a1 and `lighthit-g4` 0.1.0a3. Check that
your installations expose the interfaces used here.

```sh
python -c 'from lighthit import Detector; print(Detector.open)'
python -c 'from lighthit_g4 import Primary, Simulation; print(Simulation.run)'
```

Run the second check only for the Geant4 chapters.

## Which data do I need?

A runtime bundle is a directory containing the water, OM response and
geometry in `model/bgvd-model.npz` and precomputed optical responses
under `tables/`. Manifests there describe the tables and their settings.
The bundle is supplied separately. You can try the
{doc}`synthetic detector <03-medium-and-detector>` with the package alone.

For direct light you need the model alone. A flash without a laser table
also reads `tables/shower-data.json` for the glass settings. A flash
waveform needs a separate laser table at the chosen wavelength.
The full muon and shower calculations share the same runtime bundle.

## How do I prepare the bundle?

```sh
lighthit-tables verify --bundle data/lighthit-glass-data
```

Use this check for a supplied runtime directory. If you received a compact
copy, first unpack it as described in {doc}`the bundle guide <../build-receiver-bundle>`.
Then follow {doc}`the environment setup <02-environment>`.

```{warning}
Build from scratch only if you need new tables. The recorded cold build
on Linux took about 5 h 8 min with 48 workers. The runtime bundle occupied
about 25 GB on a MacBook Pro M4 Pro with 24 GB of memory. Preparation
needs extra space for temporary files and checkpoints.
```

```sh
PYTHONPATH=src python tools/tables/build_receiver_bundle.py \
    --model "$LIGHTHIT_DATA/model/bgvd-model.npz" \
    --output data/new-bundle --jobs 48
PYTHONPATH=src python tools/tables/build_receiver_bundle.py \
    --output data/new-bundle --check
```

Run these commands from the checkout. Set `LIGHTHIT_DATA` as in
{doc}`the environment setup <02-environment>` or pass the path to
your own saved model. Choose fewer workers if memory is limited.
After the check, point `LIGHTHIT_DATA` at the new directory.
