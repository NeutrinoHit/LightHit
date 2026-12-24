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
| `q1-reference`, `q1-adaptive` | Model, radial grid | `experiments/receiver_surface.py q1`, then `q1-time` | `first-entry/q1-reference/`, `q1-adaptive/` |
| `geometry`, `geometry-primary`, `q1-bands` | Model and both radial grids | `receiver_surface.py geometry`, then `q1-bands` and `q1-band-time` | `first-entry/geometry/`, extended `geometry-primary/`, spectral charge and CDFs in `q1-bands/` |
| `rte-bank`, `fast-packs` | Model, Q1 tables and fold template | `receiver_surface.py bank` calls `prepare_receiver_bank`, then `prepare_receiver_route.py` saves the route packs | `rte-cache/`, `ge2-pack/`, `ge2-band-fold/` and pending shower manifest |
| `point-reference-bank`, `point-reference-pack` | Model and Q1 tables | Prepare a separate stationary point-cone bank and pack | `.prepare/point-route/` |
| `preview-proposal` | Model | `build_positive_fluence.py --model MODEL` samples the proposal | `muon/preview-proposal.npz` |
| `surface-preview` | Proposal axes, spectral Q1 and stationary point pack | `build_surface_preview.py` integrates arrival moments and checks orientation positivity | `muon/surface-preview/surface-preview.npz` |
| `primary-q1`, `primary-ge2` | Q1 geometry and spectral tables, full GE2 pack and cache | `build_track_first_atlas.py` and `build_track_ge2_atlas.py` | `muon/q1-atlas/`, `muon/ge2-atlas/` |
| `charge-cubature`, `glass-cubature` | Model and Q1 tables | `build_response_cubature.py` fits positive wavelength rules, then `validate_receiver_cubature.py` checks the rank-24 candidate independently | `.prepare/cubature/basis-rank*.npz`, `muon/surface-rule.npz` and its report |
| `first-beta`, `ge2-beta` | Matching primary atlases, Q1 wavelength rule, GE2 pack and cache | `build_first_beta_charge.py` and `build_ge2_beta_charge.py` | `muon/first-beta/first-beta-charge.npz`, `muon/ge2-beta/beta-charge.npz` |
| `time-beta1`, `time-beta0999`, `time-validation`, `time-manifest` | Model and Q1 tables, then both time atlases | `build_track_first_atlas.py` at the two physical speeds, then `validate_receiver_time_beta.py` checks alignment to the glass front | `muon/time-beta1/`, `muon/time-beta0999/`, `muon/time-validation.json`, `muon/first-time-beta.json` |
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
  [directed flash](../../docs/directed-flash.md). `--angular-extrapolation` lowers
  the error of near OMs that look away and takes up to 6.5 GB per process.

Q1 row manifests record the optical contract, longitudinal and time axes,
storage layout and row checksums. The GE2 manifest also records per-interval
checks against direct quadrature. Beta payloads pin their base manifest. Q1
also pins the wavelength rule. GE2 stores two signed modes obtained from
quadratic interpolation of the exact cone harmonics at zero, half the maximum,
and the maximum of `delta = 1/beta - 1`. Its checkpoints pin the cone-mode
hash. The GE2 loader also accepts legacy Taylor payloads.

## Open numerical choices

Each reference below identifies the first line of a setting or group of
related settings. The formulas explain how the grids, modes, estimates and
checks use these values. The optimal settings and their convergence budgets
remain open.

| Component | Choices with open justification |
|---|---|
| Full recipe | Primary and time radial nodes, longitudinal cells and holdout radii ([build_receiver_bundle.py:125](build_receiver_bundle.py#L125))<br>geometry spacing and near/far limits ([build_receiver_bundle.py:168](build_receiver_bundle.py#L168))<br>profile and CDF resolutions, extension, fold bands, bank degrees, cubature rank, validation domain and time anchors ([build_receiver_bundle.py:152](build_receiver_bundle.py#L152))<br>frequency block size ([receiver_bank.py:59](../../src/lighthit/receiver_bank.py#L59)) |
| Q1 track | Cherenkov-centred grid scale and extent, front time grid and tail count ([build_track_first_atlas.py:160](build_track_first_atlas.py#L160))<br>held-out looks, charge floor and segment cuts ([build_track_first_atlas.py:240](build_track_first_atlas.py#L240))<br>default radial nodes, cells, time step and time extent ([build_track_first_atlas.py:272](build_track_first_atlas.py#L272))<br>reference radius for the scaled time axis ([build_track_first_atlas.py:229](build_track_first_atlas.py#L229)) |
| GE2 track and pack | Frequency grid and optical comparison margins ([build_track_ge2_atlas.py:744](build_track_ge2_atlas.py#L744), [build_track_ge2_atlas.py:695](build_track_ge2_atlas.py#L695))<br>radii, refinement budget, quadrature order and validation thresholds ([build_track_ge2_atlas.py:165](build_track_ge2_atlas.py#L165))<br>validation frequency and time grids and viewing directions ([build_track_ge2_atlas.py:170](build_track_ge2_atlas.py#L170))<br>direct reference panels, order and cuts ([build_track_ge2_atlas.py:1122](build_track_ge2_atlas.py#L1122))<br>stationary-slice source frequency count ([build_ge2_charge_pack.py:75](build_ge2_charge_pack.py#L75)) |
| Q1 and GE2 beta | Speed domains and check radii and speeds ([build_first_beta_charge.py:176](build_first_beta_charge.py#L176), [build_ge2_beta_charge.py:155](build_ge2_beta_charge.py#L155))<br>viewing directions, reference cuts, weak-signal scales and validation tolerances ([build_first_beta_charge.py:205](build_first_beta_charge.py#L205), [build_ge2_beta_charge.py:174](build_ge2_beta_charge.py#L174)) |
| Wavelength cubature | Training and held-out looks, track shapes, radii, speeds, wavelength order, candidate ranks, charge tolerance and waveform grid ([build_response_cubature.py:156](build_response_cubature.py#L156), [build_response_cubature.py:201](build_response_cubature.py#L201)) |
| Fluence proposal | Sample count and cell resolution ([build_positive_fluence.py:173](build_positive_fluence.py#L173), [build_receiver_bundle.py:219](build_receiver_bundle.py#L219))<br>radial scale, axial grid and speed nodes ([build_positive_fluence.py:157](build_positive_fluence.py#L157)). Changing the seed changes sampled flight lengths, directions and endpoints, and therefore the cell density, angular moments and estimated standard error. The size of that variation for the delivered grid remains open. |
| Surface preview | Azimuth and spatial panel sizes, sampling count and seed ([build_surface_preview.py:152](build_surface_preview.py#L152))<br>optical comparison tolerances ([build_surface_preview.py:179](build_surface_preview.py#L179))<br>azimuth quadrature order and proposal floor ([build_surface_preview.py:147](build_surface_preview.py#L147))<br>floating-point guards for the certificate ([_preview_positivity.py:128](../../src/lighthit/muon/_preview_positivity.py#L128))<br>isotropic-limit and frame-switch thresholds for prefix sampling ([_surface_preview_mc.py:176](../../src/lighthit/muon/_surface_preview_mc.py#L176)). Changing the reference seed changes the collision prefixes and directions, hence the fallback moments and their standard error. The variation across seeds and its effect on certification remain open. |
| Glass flash | Default frequency grid, wavelength and solve block size ([laser_table.py:107](../../src/lighthit/laser_table.py#L107), [laser_table.py:119](../../src/lighthit/laser_table.py#L119)) |

## Reference-machine build times

A previous complete production build is described in the
[receiver bundle guide](../../docs/build-receiver-bundle.md). Separate
reference-machine runtimes for the individual builders and each bank stage
remain open. Cold and warm runs use different amounts of compilation time.
