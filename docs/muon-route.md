# Muon route (`lighthit.muon`)

Build the optical cache before the first event with the
[unified model-to-cache command](build-receiver-bundle.md). It prepares the
primary, beta, time and preview tables together and publishes the route
manifest only after component validation.

`MuonTransport(kernel, data=None, *, config=None, screen=None, threads=None)`
returns the response of one muon with all its descendants:
`muon(steps, ancestry, primary_uid=0)`. Exported from `lighthit`: `MuonTransport`,
`MuonData` (loaded lazily, they need Numba). `lighthit.muon` also exports
`MuonConfig` (= `JointMuonConfig`), `transport_muon`, `muon_kernel`,
`independent_preview`, `write_manifest`, `FREQUENCIES_PER_NS`, `READOUT_PER_NS`.

For the geometry of each piece, the omitted charge bound and a comparison of
the direct rules, see [Primary transport](muon-primary-transport.md).

## Inputs

* `steps`: `SpectralLightElements` with `cone_model="spectral"`, all charged
  steps of the muon and its secondaries, `coefficient2 = -coefficient0/beta^2`.
* `ancestry`: a dict with `element_family` (one entry per step: the index of
  the first-generation secondary it descends from, or the primary) and the
  family roots: `uid`, `pdgid`, `energy_GeV`, `start_m`, `start_ns`, optional
  `creator`. `lighthit.streamed.particle_ancestry` builds it from the full
  particle table of lighthit-g4.
* `primary_uid`: the UID of the muon's own steps.
* Or a `lighthit.streamed.StreamedMuon` (steps not kept, `streamed-showers.md`,
  Muons) in place of `steps`, with `ancestry=None`: its elements are the
  muon's own steps and the emission cells of its families, it brings the
  family table, the primary uid, the event clock and order 0 (the sink's
  direct ring), which replace steps 1 and 2 below.

## Slow muons

`Detector.components` gives a muon to this route from a kinetic energy at birth of
`MUON_ROUTE_MIN_GEV` = 50 GeV on (`lighthit.detector`); a slower one stays in the
shower component. The route puts the halo and the Cherenkov light of a muon on
straight lines, and a muon that stops bends. Synthetic array, 14 cores, second
call, 2026-12-22; error is the largest difference of the charge of an OM from
that of single steps, in units of its Poisson error:

| Muon, GeV | seed | Shower route: s | error | Muon route: s | error | error without the halo line |
|---:|---:|---:|---:|---:|---:|---:|
| 5 | 1 | 0.6 | 0.004 | 3.3 | 0.011 | 0.006 |
| 20 | 1 | 3.2 | 0.012 | 7.2 | 0.023 | 0.020 |
| 30 | 1 | 5.6 | 0.017 | 10.2 | 0.055 | 0.009 |
| 30 | 2 | 5.5 | 0.013 | 11.4 | 0.031 | 0.008 |
| 45 | 1 | 10.4 | 0.009 | 12.5 | 0.010 | 0.010 |
| 45 | 2 | 9.2 | 0.013 | 14.3 | 0.022 | 0.008 |
| 62 | 1 | 14.8 | 0.015 | 9.9 | 0.014 | |
| 100 | 1 | 23.4 | 0.009 | 8.3 | 0.021 | |
| 200 | 1 | 27.5 | 0.011 | 7.1 | 0.014 | |

The rows from 62 GeV were measured with a bend limit of 2 degrees, the others
with 1 ([The cone as a line](muon-primary-transport.md#the-cone-as-a-line));
from 62 GeV the limit makes no difference. The last column switches the halo line
off with a limit of 2 degrees. A list of `SourceComponent` made by hand is used as
it is, at any energy.

## Tables: `muon-data.json`

Found like the shower manifest: `$LIGHTHIT_MUON_DATA`, `<cache>/muon-data.json`,
`<cache>/../muon-data.json`. The first seven keys of the table are required,
`ge2_band_fold` is optional (`MuonData.ge2_band_fold`); paths are
relative to the manifest. `MuonData.load` checks that every named table
exists.

| Key | Content | Used for |
|---|---|---|
| `rte_cache` | RTE tables, 65 frequencies (`readout.table_frequencies`) | `muon_kernel` (policy "require") |
| `ge2_pack` | `Ge2KernelStore` pack | secondaries order >=2; direct fallback of the primary |
| `primary_first_atlas` | finite-track order-1 atlas (beta = 1), `TrackFirstAtlasStore` | primary order 1 |
| `primary_ge2_atlas` | finite-track order >=2 atlas (beta = 1), `DiskTrackGe2Atlas` | primary order >=2 |
| `primary_first_beta` | beta < 1 correction of the order-1 atlas | primary order 1, slow pieces |
| `primary_ge2_beta` | beta < 1 polynomial modes of the order >=2 charge | primary order >=2, slow pieces |
| `preview_atlas` | Monte-Carlo positive fluence atlas | OM preselection |
| `ge2_band_fold` (optional) | the >=2 pack folded onto 3 node bands (the shower route's fold) | direct >=2 fallback of the primary, nearly relativistic pieces |

The atlases are built once per medium and OM response by build functions in
`muon/track_first_atlas.py`, `muon/track_ge2_primitive.py`,
`muon/first_charge_beta_atlas.py`, `muon/ge2_charge_beta_atlas.py` and
`muon/positive_fluence.py`; the driver scripts are in `tools/tables/` (build
order, arguments and what each bundle file records: `tools/tables/README.md`). The prepared atlases are shipped in the data bundle
(`sources-and-models.md`). The order-1 and order >=2 atlases store their
optical contract (spectral tables, acceptance, area, medium samples) and its
SHA-256 fingerprint; a kernel is accepted when its contract has that
fingerprint or agrees within relative 1e-9 with the stored values that have
it (`muon/optics_contract.py: contract_matches`), because another platform
reproduces the interpolated values only to the last bits. The beta tables
check their base atlas, the preview atlas its optical tables within relative
1e-9 (`muon/preview.py: check_atlas_optics`).

## Settings

`MuonTransport` uses `muon.api.route_config()` order 0
from the direct ring, the secondary >=2 of foldable elements in the band fold and the
order-1 pencils of the shower route (`prompt.ROUTE_PENCILS`).
`JointMuonConfig()` keeps its own choices; the steps below describe both,
with the differences noted.

Emission cells for stored steps (since 2026-12-01): `MuonTransport(cells=EmissionCells())`
(default) puts the steps of the muon's families into the cells of a streamed
muon (`lighthit.streamed.muon_cells`: families as the sink gives them, the
soft halo one family, cell frame at the muon's first step); the muon's own
steps, the clock (step 1) and order 0 (step 2) stay on the original steps.
`cells=None` keeps every step. Stored events of `streamed-showers.md`
(seed 41, VM182, one thread, numba compiled before, both on one clock;
measured on 2026-12-11, before the faster routes of 0.4.0a3):

| event | steps -> elements | CPU steps / cells | order 1: bias, OM L1 | order >=2: bias, OM L1 | total: bias, worst OM, bin L1 |
|---|---|---:|---|---|---|
| mu 1 TeV | 284,555 -> 286,717 | 768 / 729 s | -0.10 %, 0.55 % | -0.002 %, 0.03 % | -0.03 %, 0.7 %, 0.35 % |
| mu 10 TeV | 5,791,102 -> 466,650 | 3680 / 1924 s | -0.45 %, 0.99 % | -0.02 %, 0.14 % | -0.16 %, 2.5 %, 0.53 % |

Order 0 is equal (bins identical). The largest charge difference in
Poisson units is 0.024 sigma (an OM of 1.9 pe). With cells the 10 TeV event
spends 1199 s in the secondary order 1 and 676 s in order >=2 (cProfile); on
the steps (cProfile of the route before the batched atlas queries) 2051 s and 1926 s.

### What the settings are worth

`python scripts/settings_scan.py --muon EVENT.npz ...` puts other values of one
setting in place, runs the route and compares the light with that of the default.
Two Geant4 muons, 2026-12-26: 300 GeV (3.7 pe, 24 active OMs) and 1 TeV (77 pe, 54
active OMs). Each number is the largest change, over the OMs or their time bins, in
units of the Poisson error (a bin counted as at least 0.1 pe). No value moved an OM
across the threshold.

| Setting | Default | Tried | Charge | Bins |
|---|---|---|---:|---:|
| `prompt_radius_m` | 400 | 100, 200, 800 | 8.7e-4 | 3.7e-3 |
| `ge2_z_step_m` | 0.25 | 0.125, 0.5 | 6.1e-4 | 6.9e-4 |
| `ge2_tau_step_ns` | 0.5 | 0.25, 1 | 5.5e-6 | 4.9e-5 |
| `ge2_transverse_step_m` | 0.1 | 0.05, 0.2 | 4.9e-5 | 7.9e-4 |
| `ge2_skip_epsilon` | 1e-3 | 0, 3e-4, 3e-3 | 4.6e-5 | 1.1e-4 |
| `ge2_skip_safety` | 3 | 1, 6 | 4.6e-5 | 1.1e-4 |
| `ge2_skip_near_factor` | 3 | 1, 2, 6 | 8.1e-7 | 6.2e-5 |
| `ge2_batch_points` | 2000 | 500, 8000 | 3e-10 | 5e-9 |
| soft family, GeV (`DEFAULT_SOFT_FAMILY_GEV`) | 0.1 | 0.03, 0.3 | 1.6e-4 | 8.1e-4 |
| chord of the primary, `max_length_m` | 250 | 60, 1000 | 1.6e-4 | 2.8e-3 |
| `position_tolerance_m` | 0.01 | 0.0025, 0.04 | 2.6e-4 | 2.8e-3 |
| `time_tolerance_ns` | 0.01 | 0.0025, 0.04 | 0 | 0 |
| `direction_rms_tolerance_rad` | 0.003 | 0.0015, 0.006 | 0 | 0 |
| `beta_tolerance` | 2e-4 | 5e-5, 8e-4 | 0 | 0 |
| `yield_relative_tolerance` | 1e-3 | 2.5e-4, 4e-3 | 0 | 0 |
| `RESIDUAL_CLOCK_NS` | 1e-3 | 1e-4, 1e-5 | 1.6e-6 | 4.0e-6 |
| selection of the OMs, ten settings | | [muon-preview.md](muon-preview.md) | 3e-12 | 3e-12 |

The times of the runs differ by less than the load of the shared machine, with two
exceptions: a radius of 100 m saves about a fifth, and a clock of 1e-5 ns takes 1.7
times as long, because more pieces leave the atlas. `first_axial_m`,
`first_skip_epsilon` and its seed change nothing here: the route takes the
electromagnetic families below 1 GeV as a line and omits no pair in axial mode.

## One event (`muon/joint_muon.py: transport_joint_muon`)

`MuonTransport.__call__` (`muon/api.py`) makes four calls: the source of the event
(`event_source.muon_source`), the preview (`preview.independent_preview`), the
transport of the scattered light (`joint_muon.transport_joint_muon`) and the near
field (`near_field.add_near_field`). Each module of the scattered light holds one
step:

| Step | Module of `lighthit.muon` | Main function |
|---|---|---|
| Elements, OM clock, order 0 | `event_source` | `muon_source`, `event_clock`, `direct_light` |
| OM selection | `adaptive_screen` | `AdaptiveSelection` |
| Sum of the sources on every OM | `joint_muon` | `transport_joint_muon` |
| Primary | `universal_primary` | `transport_universal_primary` |
| &nbsp;&nbsp;pieces and their geometry at an OM | `track_pieces` | `TrackPieces`, `piece_frame`, `split_source` |
| &nbsp;&nbsp;what a table holds, what is left | `primary_paths` | `primary_paths` |
| &nbsp;&nbsp;order 1 | `primary_order1`, `direct_order1` | `order1_charge`, `order1_profiles` |
| &nbsp;&nbsp;orders ≥2 | `primary_ge2`, `direct_ge2` | `ge2_charge`, `ge2_spectra`, `ge2_bins` |
| Secondaries | `secondary_light` | `secondary_joint_transport` |
| &nbsp;&nbsp;packets, units, budgets | `muon_packets`, `secondary_parts` | `partition_muon`, `packet_part` |
| &nbsp;&nbsp;order 1 | `secondary_first`, `halo_line` | `evaluate_secondary_first` |
| &nbsp;&nbsp;weak packets left out, order 1 | `secondary_skip` | `PacketOmission` |
| &nbsp;&nbsp;point sources of a packet | `packet_points`, `joint_source` | `packet_points` |
| &nbsp;&nbsp;weak packets left out, orders ≥2 | `ge2_omission` | `omission_plan` |
| &nbsp;&nbsp;orders ≥2 | `secondary_ge2`, `axial_band` | `secondary_ge2` |
| Prepared wavelength fold | `prepared_fold` | `prepared_fold` |
| Settings | `settings`, `primary_limits` | `JointMuonConfig`, `PrimaryLimits` |

```mermaid
flowchart LR
    Steps["Muon steps and ancestry"] --> Ring["OM clock and order 0"]
    Steps --> Preview["Preview and OM selection"]
    Steps --> Primary["Primary track pieces"]
    Steps --> Families["Secondary packets"]
    Preview --> Primary
    Preview --> Families
    Primary --> First["Order 1"]
    Primary --> Multiple["Orders ≥2"]
    Families --> First
    Families --> Multiple
    Ring --> Sum["Sum on each OM clock"]
    First --> Sum
    Multiple --> Sum
```

1. **Time origin** per OM: `earliest_element_arrival` over all steps at the
   fastest group speed, or the caller's `time_origin_ns`.
2. **Order 0 for all OMs**: charge and bins of every OM from `direct_ring`
   on the original steps (`direct-ring.md`), light counted at the first entry
   into the OM sphere. A detector whose OMs are not spheres of one radius, or
   non-uniform time bins, is refused (`direct_ring.require_ring`).
3. **Preview** (`muon/preview.py`): steps are grouped (4 m cells, direction and
   beta classes) and the positive fluence atlas gives a cheap order 1 and >=2
   estimate per OM. It is an estimate, not a bound. Step by step, with
   figures: [muon-preview.md](muon-preview.md).
4. **OM selection** (`muon/adaptive_screen.py: AdaptiveSelection`): score
   `q0 + margin * (q1 + q2)` plus light of other sources
   (`selection_extra_charge`), with the preview's scattered charges at the
   maximum of the acceptance; one sentinel OM per string; after each fine
   round clusters with surprises are reopened and the margin recalibrated.
   Rounds 0-2 evaluate the newly wanted OMs; in round 3 (`max_rounds`), or at
   threshold 0, every OM of the detector is evaluated if any wanted OM is
   still left (`wanted[:] = True`). `MuonTransport` uses `scatter_margin=2`.
   An optional final complete audit (`audit_all_rejected=True`) evaluates
   the remaining OMs; it is disabled by default. Unselected OMs keep the
   preview-based scattered-charge estimate described below.
   The threshold of these decisions is `KernelConfig.detail_threshold_pe`
   when it is set below `threshold_pe` (Detail threshold, below).
5. **Fine evaluation** of every OM in the scheduled batches (threshold 0 on a subset kernel):
   * **Primary** (`muon/universal_primary.py`): fitted by a connected polyline
     (`muon/primary_polyline.py`, chords up to 250 m with tolerances on
     position, time, direction and beta).
     * Order 1: the finite-track atlas where the piece is inside its radii and
       has beta = 1; remaining pieces are ranked by analytic upper bounds
       (`muon/track_first_bounds.py`) and dropped while the cumulative bound
       stays <= 1e-6 pe; the rest from the beta atlas or the direct segment
       integral. Time bins from the atlas, or from `order1_integrals`. With
       `primary_cone_line` the direct pieces at 0.5 m and more from the OM
       shine as one line (`muon/cone_line.py`; `muon-primary-transport.md`,
       "The cone as a line").
     * Order >=2: the disk atlas for beta = 1 pieces in its validated range;
       otherwise the beta atlas, a batched axial-basis evaluation of slow pieces
       (`muon/ge2_beta_response.py`) or the direct pack evaluation with Filon
       panels (`muon/filon_ge2.py: backward_ge2_filon_many`). With a prepared
       fold (`ge2_band_fold`) the Filon batch (`direct_ge2.py:
       DirectGe2.many`) applies the folded kernels in the fold's 3 node bands
       (`spectral=`: their wavelengths, weights, phase indices and
       efficiencies) to every piece whose fold residual at its beta
       (`BandFold.residual`, worst over degrees) is at most `fold_tolerance`
       = 1e-3; the other pieces, and the single-piece charge evaluations, use
       every wavelength node. The batch records `fold_unused` and uses every node when its
       frequencies, degree or bands do not fit the pack and kernel or its
       design residual recomputed for this kernel differs from the stored one
       by more than relative 1e-9. Without a fold every piece uses every
       node. Accuracy and speed: measured in experiments/REPORT.md
       (photon-mc-matrix).
   * **Secondaries** (`muon/muon_packets.py`): steps are partitioned by family:
     delayed emission (> 10 ns after the root's light-cone time) into 20 ns
     packets; e+-/gamma above 0.1 GeV (not nuclear) into showers; softer EM into
     5 m x 20 ns packets; other particles separately. The steps, formulas,
     tests and figures of the secondaries: `muon-secondaries.md`.
     * Order 1 (`muon/secondary_first.py`): the grouped physical-time solver
       with fused bands (`first_prompt`: the grouped solver settings).
       With `first_source='packets'` (before 2026-11-27) one call per
       packet; packets are skipped while a certified upper bound
       (`muon/packet_skip.py`) stays below 1e-3 of the seed packets' charge.
       Rings are compressed into pencils by ranges of whole position cells,
       so a large shower packet needs about the memory of its final pencil
       table (`prompt_pencils.compress`).
       With `first_source='axial'` (`route_config()` since 2026-11-27) order 1 keeps a
       packet only for the shower and hadronic (general) families whose root
       has at least `first_axial_family_GeV` = 1 GeV; every other secondary
       step (soft EM, smaller showers and hadrons, delayed and unknown
       packets) is one source cut along the muon into pieces of
       `first_axial_m` = 100 m (`muon_packets.axial_packets`,
       `axial_pieces`: by the midpoint of a step on the primary's
       light-weighted axis), one grouped call per piece, no packet omission.
       The electromagnetic families below `first_halo_GeV` = 1 GeV are taken out
       of the pieces and shine as one line along the muon
       (`muon/halo_line.py`; `muon-secondaries.md`, "The halo as a line").
       The pieces bound the pencil table of one call: all secondaries of a
       1 TeV muon in one call would need 15.5 GB of scratch per OM block, a
       100 m piece of a 10 TeV muon that also holds its large families 7 GB.
       Large families inside a piece also coarsen the time bins of nearby OMs
       (10 TeV, families from 10 GeV kept: bin L1 up to 1.6% on the nearest
       OMs, 0.1% with the 1 GeV cut). Measured by `scripts/route_speed/muon_split.py`.
     * Order >=2 (`muon/secondary_ge2.py`): each packet becomes sparse joint source cells
       (`muon/joint_source.py`) applied to the pack with BLAS in float32
       batches (`muon/point_ge2_blas.py`). A per-OM budget bounds the omitted
       centroid predictions and estimates the charge loss. With `ge2_fold` the elements
       whose beta the band fold represents within `ge2_fold_tolerance` are
       compiled in its three node bands and applied with the folded kernels.
6. Readout from 65 to 321 frequencies and inversion to bins.

The response has `metadata["route"] = "lighthit.muon"` and
`method = "joint-muon"`. Order 0 (charge and bins) is computed for every OM
on its original steps with the finite-window approximation above.
The adaptive preview selects OMs for the detailed order 1 and >=2 calculation,
including bins. `metadata["fine_charge_mask"]` identifies those OMs. Other OMs
retain a charge estimate from the same grouped sources and the preview atlas's
arrival-direction moments (`muon/angular_preview.py`). Ten moments in the
local radial/axial frame contract with the cubic OM acceptance, including
tilted OMs. The polynomial contraction is exact for the mirror-symmetric
sampled ensemble; finite cells, beta interpolation, source grouping and
sampling remain approximations. No isotropic acceptance factor is applied.
The maximum-acceptance scalar preview still controls selection. Existing
scalar-only preview atlases need rebuilding with
`tools/tables/build_positive_fluence.py`; detailed primary atlases are reused.

## Times and counters

The functions of the physics hold no clocks and no counters. A step returns its
result with a `metadata` dict, and the wrapper `step_time.timed` around it writes the
seconds of the call there. The records are made from finished results in separate
modules: `route_record` (event), `primary_record` (primary) and
`secondary_first_record` (order 1 of the secondaries).

| Key of `metadata` | Meaning |
|---|---|
| `elapsed_seconds`, `cpu_seconds` | the whole call after the preview |
| `ballistic_seconds` | order 0 |
| `batches[i]["primary"]["timings"]` | primary: `geometry_bounds_seconds`, then `q1_charge_seconds`, `ge2_charge_seconds`, `q1_time_seconds`, `ge2_time_seconds` |
| `batches[i]["primary"]["ge2_direct_timings"]` | direct integrals of orders ≥2, `full_batch_work`, `fold_unused` |
| `batches[i]["secondary"]["first_metadata"]` | order 1 of the secondaries: `wall_s`, `cpu_s`, packets, bands |
| `batches[i]["secondary"]["ge2_batched_apply_cpu_s"]` | matrix products of the point sources |

`cpu_seconds` and `cpu_s` are seconds of the whole process, summed over its threads.

## Detail threshold

`MuonTransport.__call__` runs inside `transport.py: detail_threshold`: when
`KernelConfig.detail_threshold_pe` is set below `threshold_pe`, the route
kernel's threshold is that value for the whole call, so the preview forcing,
the sentinels and the adaptive candidates evaluate every OM whose estimate
reaches the detail threshold. Afterwards `active` is narrowed to evaluated OMs
whose charge plus `selection_extra_charge` reaches `threshold_pe`, and the
metadata record `threshold_pe` and `detail_threshold_pe`. Evaluated OMs below
`threshold_pe` keep their full charges and bins with `active` false. A value
at or above `threshold_pe`, or None (default), changes nothing.

## Near passes

Only the part of a primary piece that comes closer to an OM than the 3 m radial
minimum of the order >=2 tables leaves the tables' sums: the distance is taken
to the piece itself, not to its line, so the scattered centimetre pieces at the
end of a stopping muon are computed as usual (the direct fallback accepts an
impact below 3 m as long as every point is outside). The near part of the
primary, the near secondary points (skipped by the point kernels) and the near
points of the beta < 1 tail (`transport_hybrid_basis(near_points="exclude")`)
are then added by the near-field clamp of `near_field.py`
(`transport-kernel.md`); the OMs are listed in `metadata["near_field"]` and a
`RuntimeWarning` names them. A primary line through the very centre of an OM
raises `MuonTrackRefused` (a `ValueError` of `muon/primary_paths.py`);
`EventTransport` then re-runs that source with the shower route
(`route_fallbacks`). Other near-field errors (`first_charge_only`,
`muon_integral`) are not caught.

## Step by step

[The muon route notebook](../notebooks/muon_route.ipynb) transports a 300 GeV
Geant4 muon and its secondaries to the three OMs closest to the incoming ray.
It runs the full event and the primary alone on the same OM clock. The
secondary contribution is their difference for each scattering order.
The point-call plot reads the packet indices from the transport progress.

The [muon route notebook](../notebooks/muon_route.ipynb) draws the charge by
source and scattering order, the arrival times at the nearest OM and the
secondary packets sharing a multiple-scattering call. It needs `lighthit-g4`
and the prepared glass bundle; `python scripts/figures.py muon_route` writes
the same figures.

## Tests

The building blocks are tested (`test_event_source`, `test_joint_muon`,
`test_universal_primary`, `test_track_pieces`, `test_primary_paths`,
`test_primary_order1`, `test_primary_ge2`, `test_direct_ge2`, `test_prepared_fold`,
`test_adaptive_screen`, `test_packet_skip`, `test_secondary_first`,
`test_secondary_parts`, `test_secondary_light`, `test_secondary_ge2`,
`test_ge2_omission`, `test_packet_points`, `test_step_time`,
`test_point_ge2*`, `test_track_*`, `test_filon_ge2`, `test_*_beta_atlas`,
`test_positive_fluence`, `test_primary_polyline`, `test_joint_source`,
`test_muon_integral`, `test_first_charge_only`). The analytic route tests
compare primary-only transport with the universal primary, reproduce one
packet with separate order-1 and point calls, and check the predicted
omission budget independently for each OM. For coincident packets, they also
compare the charge with and without omission. The notebook uses the public
`MuonTransport` entry point.

Old import names `lighthit.experimental.<module>` of every `lighthit.muon`
module still work in the repository (aliases), not in the wheel.
