# Table builders

Prepare the optical tables once per serialized water and optical module (OM)
model. Run these commands from the checkout with `PYTHONPATH=src`. The first-entry
recipe requires exactly the same effective area in square metres for all OMs.
The glass spheres share a radius `R` with `1.001 R < 3 m`. The OM acceptance
polynomial has degree at most 3. Use a fresh output directory or resume a matching build.

```sh
PYTHONPATH=src python tools/tables/build_receiver_bundle.py \
  --model "$MODEL" --output "$BUNDLE" --jobs "$JOBS"
PYTHONPATH=src python tools/tables/build_receiver_bundle.py \
  --output "$BUNDLE" --check
```

Use `--plan` with the build arguments to list the commands. The check verifies
the declared inventory and opens the route manifests. See the
[receiver bundle guide](../../docs/build-receiver-bundle.md) for use and validation.

## Build order

Q1 is single scattering. GE2 covers scattering order two and higher. Paths
below are relative to the output directory. Under `tables/`, `first-entry/`
contains the Q1 response and `muon/` contains the track atlases.

| Stage(s) | Inputs | Procedure | Output |
|---|---|---|---|
| `inputs` | Serialized model | `build_receiver_bundle.py` copies the model and defines the radial grids and wavelength fold | `model/`, radial grids and fold template under `.prepare/` |
| `q1-reference`, `q1-adaptive` | Model, radial grid | `receiver_surface.py q1`, then `q1-time` | `first-entry/q1-reference/`, `q1-adaptive/` |
| `geometry`, `geometry-primary`, `q1-bands` | Model and both radial grids | `receiver_surface.py geometry`, then `q1-bands` and `q1-band-time` | `first-entry/geometry/`, extended `geometry-primary/`, spectral charge and CDFs in `q1-bands/` |
| `rte-bank`, `fast-packs` | Model, Q1 tables and fold template | `receiver_surface.py bank` calls `prepare_receiver_bank`, then `prepare_receiver_route.py` saves the route packs | `rte-cache/`, `ge2-pack/`, `ge2-band-fold/` and pending shower manifest |
| `point-reference-bank`, `point-reference-pack` | Model and Q1 tables | Prepare a separate stationary point-cone bank and pack | `.prepare/point-route/` |
| `preview-proposal` | Model | `build_positive_fluence.py --model MODEL` samples the proposal | `muon/preview-proposal.npz` |
| `surface-preview` | Proposal axes, spectral Q1 and stationary point pack | `build_surface_preview.py` integrates arrival moments and checks orientation positivity | `muon/surface-preview/surface-preview.npz` |
| `primary-q1`, `primary-ge2` | Q1 geometry and spectral tables, full GE2 pack and cache | `build_track_first_atlas.py` and `build_track_ge2_atlas.py` | `muon/q1-atlas/`, `muon/ge2-atlas/` |
| `charge-cubature`, `glass-cubature` | Model and Q1 tables | `build_response_cubature.py` fits positive wavelength rules, then `validate_receiver_cubature.py` checks the rank-24 candidate independently | `.prepare/cubature/basis-rank*.npz`, `muon/surface-rule.npz` and its report |
| `first-beta`, `ge2-beta` | Matching primary atlases, Q1 wavelength rule, GE2 pack and cache | `build_first_beta_charge.py` and `build_ge2_beta_charge.py` | `muon/first-beta/first-beta-charge.npz`, `muon/ge2-beta/beta-charge.npz` |
| `time-beta1`, `time-beta0999`, `time-validation`, `time-manifest` | Model and Q1 tables, then both time atlases | `build_track_first_atlas.py` at the two physical speeds, then `validate_receiver_time_beta.py` checks the interpolation in `beta` between them | `muon/time-beta1/`, `muon/time-beta0999/`, `muon/time-validation.json`, `muon/first-time-beta.json` |
| Publication | Completed and validated tables | `build_receiver_bundle.py` opens route manifests and hashes their products | `tables/shower-data.json`, `tables/muon-data.json`, `bundle.json` |

### Independent commands

- `build_ge2_charge_pack.py --source PACK --output OUT` writes
  `charge-*.npy`, the exact stationary slice, and a `pack.json` with a relative
  reference to the full tensor. The audit records the stationary SHA256.
- `build_positive_fluence.py --template OLD.npz --output NEW.npz` reuses
  the template's optical inputs and cell edges. The atlas stores positive
  density, ten angular moments for cubic acceptance, and the sampling
  standard error.
- `export_receiver_bundle.py --source-root ROOT --model MODEL --shower-data
  SHOWER --muon-data MUON --output OUT` relocates prepared tables and publishes
  verified route manifests. Use `--plan` to list the inventory and size.
- the installed command `lighthit-laser-table --model MODEL --settings SHOWER --output OUT` builds a
  source-degree-zero directional table for the specified line and writes
  `laser-data.json` and the cache manifest. It uses the glass boundary
  settings of the shower manifest. See the [flash route](../../docs/event-and-laser.md).
  With `--source-degree 64` the table serves a laser with a diffuser, see the
  [directed flash](../../docs/directed-flash.md). `--angular-extrapolation` is for
  bundles built before 0.4.0a5 only: it lowers the error of near OMs that look away and
  takes up to 6.5 GB per process.

Q1 row manifests record the optical contract, longitudinal and time axes,
storage layout and row checksums. The GE2 manifest also records per-interval
checks against direct quadrature. Beta payloads pin their base manifest. Q1
also pins the wavelength rule. GE2 stores two signed modes obtained from
quadratic interpolation of the exact cone harmonics at zero, half the maximum,
and the maximum of `delta = 1/beta - 1`. Its checkpoints pin the cone-mode
hash. The GE2 loader also accepts legacy Taylor payloads.

## Accuracy of the finished tables

The grids, cells and nodes of a recipe are settings, and their common worth is
the error of the finished table between its nodes. Every builder measures it: it
computes charges at radii, speeds, pieces and looks that are not nodes by
direct quadrature, reads the same from the table and writes both into its
report. The Baikal-GVD bundle (model `bgvd-model.npz`), error relative to the
charge, or to 1e-5 pe where the charge is smaller:

| Table | Compared | Charges | Median | 95 % | Largest | Report |
|---|---|---:|---:|---:|---:|---|
| order 1, charge at `beta` 0.999-1 | charge | 540 | 1.4e-4 | 2.6e-3 | 7.1e-3 | `first-beta/report.json` |
| order 1, time atlases | charge | 288 | 3.9e-4 | 4.7e-3 | 7.2e-3 | `time-validation.json` |
| | time bins, L1 | 288 | 9.2e-4 | 4.7e-3 | 7.2e-3 | |
| orders >= 2, track atlas | charge | 570 | 2.9e-5 | 1.3e-3 | 7.2e-3 | `ge2-atlas/manifest.json` |
| | time bins, L1, over the whole track | 570 | 3.9e-4 | 3.7e-3 | 9.5e-3 | |
| orders >= 2, charge at `beta` 0.99-1 | charge | 567 | 5e-5 | 1.4e-3 | 5.6e-3 | `ge2-beta/report.json` |
| wavelength rule of rank 24 | charge | 108 | | 3.9e-4 | 4.0e-4 | `.prepare/cubature/report.json` |

A build whose largest error exceeds 1 % (0.2 % for the wavelength rule) does not
pass, and the remedy is a finer grid: `--far-step` for the radii,
`--passes` for the rows of the orders >= 2. 1 % of the charge is
below the Poisson error of an OM up to 10,000 pe. The rule of rank 16 is
off by 8.5e-3, so 24 is the smallest rank of the list that passes.

Single settings are varied on rows of the atlases by
`python scripts/atlas_settings.py` (panels and Gauss orders of the orders >= 2,
order of the wavelength rule, round-off, shortest piece;
[muon-ge2.md](../../docs/muon-ge2.md)) and in the directional tables by
`python scripts/directional_convergence.py`
([directional-tables.md](../../docs/directional-tables.md)).

The fluence proposal and the surface preview only select the OMs that get the
full calculation. Their sampling count, cells and seed change which OMs are
computed needlessly; the OMs that they would lose are measured in
[muon-preview.md](../../docs/muon-preview.md), "Selection".

## Reference-machine build times

A previous complete production build is described in the
[receiver bundle guide](../../docs/build-receiver-bundle.md). Separate
reference-machine runtimes for the individual builders and each bank stage
remain open. Cold and warm runs use different amounts of compilation time.
