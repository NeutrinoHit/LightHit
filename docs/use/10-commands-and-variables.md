# Commands and variables

## Commands

Each prints its options with `--help`.

| Command | What it does |
|---|---|
| `lighthit-selftest` | checks the installation with a small flash |
| `lighthit-tables` | `pack`, `unpack`, `verify`, `compare` for a directory of tables |
| `lighthit-laser-table` | builds the table of one laser line, {doc}`04-laser` |
| `lighthit-pencil-check` | the laboratory of {doc}`one directed photon </docs/pencil-validation>` |
| `lighthit` | light of a point source at a given distance, from a TOML file |
| `lighthit-demo` | a flash in a 48-OM array with its own small tables |

In the repository, `tools/tables/build_receiver_bundle.py` builds the tables of
{doc}`03-tables`.

## Variables

Set them in the shell before Python starts.

| Variable | Value | Without it |
|---|---|---|
| `LIGHTHIT_DATA` | directory with `model/` and `tables/` | pass it: `Detector.open("my-detector")` |
| `LIGHTHIT_LASER_DATA` | directory of the laser table | pass it: `Detector.open(laser="laser-450")` |
| `NUMBA_NUM_THREADS` | number of threads | all cores |
| `OPENBLAS_NUM_THREADS` | set to 1 on Linux ({doc}`05-muon`) | the matrix library starts threads of its own |
| `MKL_NUM_THREADS` | set to 1 when NumPy uses MKL | the same |
| `LIGHTHIT_SHOWER_DATA`, `LIGHTHIT_MUON_DATA` | another `shower-data.json` or `muon-data.json` | the files in `LIGHTHIT_DATA` |
| `LIGHTHIT_MUON_ROWS_GB` | limit of the muon table rows kept by one process, GB | 1; more does not make the muon faster ([Reading the rows](https://github.com/NeutrinoHit/LightHit/blob/main/docs/muon-primary.md)) |

## When something fails

| Message | What to do |
|---|---|
| `no data bundle: pass Detector.open(path) or set LIGHTHIT_DATA` | set the variable in this shell or give the directory |
| `... is missing: LIGHTHIT_DATA must hold model/bgvd-model.npz and tables/` | the variable points to another directory |
| `the waveform of a flash needs the laser table` | build the table of {doc}`04-laser` or use `flash_charge` |
| `the event needs the full particle table` | call `sim.run(..., particles="all")` |
| the first event is much slower than the next | Numba compiles once per installation |
