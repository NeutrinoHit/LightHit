# Command-line calculations

## Point Green function

`lighthit` and `python -m lighthit` run the same point solver. They read a TOML
file and compute response per unit effective area at one or more
displacements from the source. This synthetic charge example uses an
isotropic source and only the zero-frequency coefficient.

```toml
[medium]
kind = "synthetic"

[source]
kind = "isotropic"

[detector]
displacement_m = [10.0, 0.0, 0.0]
```

```sh
lighthit --config point.toml --charge-only --output point-charge
```

The solver writes `spectrum.npz` and `report.json`. Omitting `--charge-only`
evaluates the frequency grid and writes raw and Gaussian-smoothed time
profiles into `profiles.npz`. `--plots` adds spectrum and time figures to that
calculation. The `--preset` option replaces the TOML `[solver]` settings.
The default directed pencil points along +z, and its default observation
lies 20 m away at 60° to that direction. See [Green function](green-function.md)
for the derivation and solver settings.

Set the medium kind to `parameters` to pass coefficients explicitly, or
`bgvd_water` to use locally supplied water. The latter looks first at the
explicit `[medium].path` (the package or checkout directory). If the path is
omitted, the provider looks up the locally importable `bgvd_model` package.
The point calculation uses the water optics with unit detector efficiency.

`g` selects the Henyey-Greenstein phase function. A table
`[medium.phase_function]` in place of `g` selects another one by its `kind`
(`henyey_greenstein`, `rayleigh`, `fournier_forand`, `tabulated`, `mixture`)
and its parameters; see [Phase functions](phase-functions.md):

```toml
[medium]
kind = "parameters"
absorption_per_m = 0.02
scattering_per_m = 0.022
group_index = 1.37

[medium.phase_function]
kind = "fournier_forand"
particle_index = 1.10
size_slope = 3.58
```

## Installed checks

`lighthit-selftest` builds and reads a small synthetic flash table. It checks
positive charge in both modules, finite bins and nonnegative single
scattering. An explicit `--output` preserves the cache. `--viewer` also
writes the offline event display. On the measurement machine with four
threads, the first and second calls took 1.57 s and 1.20 s. Reproduce the
measurement with

```sh
NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/flash_demo_measurements.py
```

`lighthit-pencil-check --output pencil` solves a directed pencil by the RTE
and compares the result with exact low orders, independent quadrature and
Monte Carlo. The quick profile uses a smaller experiment than the full
profile and both write JSON and Markdown reports. `--strict` reports a
physical discrepancy with status 1 and unresolved precision with status 2.

## Exact and reduced optical bundles

```mermaid
flowchart LR
    runtime[Full runtime] --> primary[Primary tables]
    primary --> archive[Checksummed transport]
    archive --> restored[Restore primary tables]
    restored --> rebuild[Rebuild derived tables]
    rebuild --> check[Verify exact files]
```

`lighthit-tables pack` stores the primary tables of a full runtime and
records which derived arrays to rebuild. With `--tolerance`, it can also
reduce primary arrays by row-scaled single precision or a shared
proper-orthogonal-decomposition (POD) basis. Each CDF keeps its endpoints
and preserves monotonicity or nonnegativity when present in the input.
Muons' row files are transported exactly, because their table loaders verify
their checksums.

The `--drop-rte-order1` option is for shower and muon transport, where order 1
comes from the pencil tables. The flash requires the RTE order-1 coefficients.

`lighthit-tables unpack` verifies the transport hashes, restores the primary
tables, rebuilds the derived arrays and verifies the hashes of exactly copied
files. `lighthit-tables verify` checks a runtime against the source manifest and
reports reduced or rebuilt files separately. `lighthit-tables compare` writes
array differences between two runtimes. See the [compact tables notebook](../notebooks/compact.ipynb)
for the analytic CDF family used below. At a tolerance of 10⁻⁶, five
single-precision POD components gave a maximum normalized error of
1.64 × 10⁻⁷. The same measurement command reproduces this error.

![Signed row-normalized error of the reduced analytic CDFs](figures/compact/01-encoding-error.png)

[Command layer diagram](diagrams/commands.md)
