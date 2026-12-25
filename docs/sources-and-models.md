# Sources, models and prepared data

## Source objects (`sources.py`, all exported from `lighthit`)

| Object | Content |
|---|---|
| `SourcePose(position_m, direction, time_ns=0)` | where to place a source |
| `IsotropicFlash.monochromatic(position_m, photons, wavelength_nm, *, time_ns=0)`, `IsotropicFlash(position_m, photons, spectral_shape=...)` | isotropic point flash (laser) |
| `SpectralLightElements` | charged steps: start, direction, chord and true length, beta, start/end times, `coefficient0`, `coefficient2 <= 0`, `uid`, `row_index`, `cone_model` |
| `CherenkovTrack.centered(position_m, direction, length_m, *, beta=1.0, time_ns=0, reference_phase_index=1.35, cone_model="frozen")` | one straight track; `to_elements(step_m=0.5)` |
| `G4Shower.from_hdf5(path, event=0, *, reference_phase_index=1.35, max_elements=None)` | Geant4 steps of a stored event |
| `SyntheticShower.gaussian(pose, *, charged_track_length_m=100.0, longitudinal_sigma_m=1.2, transverse_sigma_m=0.08, elements=64, beta=0.999, reference_phase_index=1.35, seed=0)` | deterministic artificial cascade |

**Spectrum of a step.** `dN/dlambda = C0/lambda^2 + C2/(lambda^2 n^2)` with
`C2 = -C0/beta^2` for a charge-one particle; each band applies its own
Cherenkov threshold and cone `cos theta = 1/(beta n)`.

**Cone model.** `SpectralLightElements`, `CherenkovTrack` and `SyntheticShower`
default to `cone_model="frozen"` (one cone at `reference_phase_index`);
`G4Shower.from_hdf5` and `SyntheticShower.gaussian` have no `cone_model` argument. The shower, muon and event
routes require `cone_model="spectral"` and refuse other sources, so use
`dataclasses.replace(source.elements, cone_model="spectral")`.

**Placement.** `placed(pose)` rotates the light-weighted principal axis onto
`pose.direction`, moves the light centroid to `pose.position_m` and shifts the
earliest start to `pose.time_ns`; the transform is recorded in `provenance`.

**Reading Geant4 steps.** `G4Shower.from_hdf5` reads `event_<n>/tracks`;
`G4Shower.from_rows` takes the same rows in memory (`Event.tracks` of
lighthit-g4). The method is in the docstring of `lighthit.g4_source`:

1. *Steps* (`g4_source.steps_of_rows`): a step joins consecutive rows with the
   same uid; the chord is the emission line, `step_length_m` of the second row
   its true path `t`.
2. *Radiating part* (`g4_source.radiating_fraction`): the Lorentz factor is
   linear in the true path between the values given by the betas of the two
   rows; the step radiates where `beta * reference_phase_index > 1`: from its
   start up to the threshold when it slows down, from the threshold to its end
   when it speeds up (`f = (gamma_max - gamma_th)/(gamma_max - gamma_min)`).
   A step that is nowhere above the threshold, also one at the threshold
   throughout, gives no light.
3. *Light* (`g4_source.step_light`): `C0 = K x radiating path`
   (`K = 2 pi alpha 1e9`, `constants.FRANK_TAMM_PREFACTOR_NM_PER_M`),
   `C2 = -C0 <1/beta^2>` over it; the step's beta is `<1/beta^2>^(-1/2)`.
   `<1/beta^2>` has the closed form
   `1 + [1/2 ln((gamma - 1)/(gamma + 1))] from gamma_s to gamma_e, over gamma_e - gamma_s`
   (`gamma_s` at the radiating end, `gamma_e` where the radiation stops);
   the code takes it with 16 Gauss-Legendre nodes, which for steps that cross
   the threshold of n = 1.30-1.40 give it low by less than 2e-7 for
   gamma0 <= 10, by 1.8e-5 at gamma0 = 30 and by up to 6.8e-4 at
   gamma0 = 350-440 (the light of such a step high by up to 7.2e-4;
   `tests/test_g4_source.py::test_the_step_quadrature_against_the_closed_form`).
   The coefficients hold at the phase index of the threshold: at a wavelength
   with a smaller `n(lambda)` the end of the radiating part, where
   `beta n(lambda) < 1`, adds negative light. The mean beta of the two rows
   used before 2026-12-02 dropped the last step of every slowing electron
   whose mean fell below the threshold.
4. *Spread* (`g4_source.StepSpread`): `s/t` (chord over true path) is the mean
   resultant of the particle directions inside the step (for a Gaussian random
   walk of the direction `1 - s/t = theta0^2/6`, `theta0` the projected rms
   angle at the end of the step); the step direction is a von Mises-Fisher
   distribution about the chord with `1 - r' = g(u) u`, `u = 1 - s/t`, `g` an
   empirical factor 0.4-0.65 (`direction_kappa`; docs/direct-ring.md,
   "Emission cells").

Pass the largest phase index of the medium as `reference_phase_index` so that
no step that radiates in some band is dropped. Without `h5py` the built-in
`hdf5_minimal` reader is used (superblock v0, version-1 headers, 1-D datasets;
deflate, shuffle and fletcher32 decoded, the checksum not verified).
`g4_source.load_event` reads the same steps as photons of one wavelength band
(`SourceContract`), for checks of stored files.

**Step by step.** `notebooks/light_sources.ipynb` follows a Geant4 electron of
10 GeV and a muon of 100 GeV (lighthit-g4) from the rows to the light elements
and to the emission cells, with `lighthit.figures.sources` and
`lighthit.figures.emission_cells` (`python scripts/figures.py light_sources`).
The electron:

| Step | Figure |
|---|---|
| 1. chord over true path | ![](figures/light_sources/01-chord-over-path.png) |
| 2. radiating part | ![](figures/light_sources/03-radiating-share.png) |
| 3. light by velocity | ![](figures/light_sources/05-beta-distribution.png) |
| 4. spread inside the steps | ![](figures/light_sources/07-spread-kappa.png) |
| elements: light along the axis | ![](figures/light_sources/09-light-along-axis.png) |
| cells 1-2. steps in the frame | ![](figures/light_sources/11-steps-in-frame.png) |
| cells 3-4. cells per level | ![](figures/light_sources/13-cells-per-level.png) |
| cells 5. light of the cells | ![](figures/light_sources/15-light-per-cell.png) |
| cells 6. directions of the light | ![](figures/light_sources/17-direction-of-light.png) |
| cells 7. light along the axis | ![](figures/light_sources/19-light-along-axis.png) |

The muon: the even-numbered figures of the same folder. Classes and calls of
`g4_source`, `sources` and `emission_cells`: [diagrams/sources.md](diagrams/sources.md).

## Medium and detector (`model.py`, `medium.py`)

`SpectralMedium(wavelength_nm, absorption_per_m, scattering_per_m, phase_index,
group_index, g=0.9, provenance=...)` interpolates its tables linearly;
`band(lambda)` returns a single-band `Medium`. `DetectorArray(positions_m,
orientations, effective_area_m2, angular_acceptance, spectral_efficiency,
identifiers={}, provenance=..., receiver_surface=None)`: OMs with one angular
shape (a callable of the head-on cosine) and one spectral efficiency (a
callable of wavelength; an optional `wavelength_knots_nm` attribute is used by
the continuous-spectrum quadratures). Every route counts light at the first
entry into the OM sphere and needs `receiver_surface=SphereSurface(R)` with
one common radius; the BGVD loaders supply it.

## Water and optical module

The water of one band is `lighthit.medium.Medium`: absorption `mu_a`,
scattering `mu_s`, the phase function ([Phase functions](phase-functions.md);
`g` for Henyey-Greenstein), the group index `n_g`
(light pulses travel at `c / n_g`, `c` from `lighthit.constants`). Its
docstring gives the model with its formulas: free path `mu_t exp(-mu_t r)`,
`mu_t = mu_a + mu_s`; Henyey-Greenstein function
`p(cos theta) = (1 - g^2) / (4 pi (1 + g^2 - 2 g cos theta)^(3/2))`
(`lighthit.single.hg_phase`); `n_g = n - lambda dn/dlambda`. The stored `n_g`
of the Baikal model satisfies this relation (`tests/test_medium.py`).
`lighthit.model` holds the tables over the wavelength (`SpectralMedium`), the
Gauss-Legendre rule over the wavelength (`WavelengthQuadrature`) and the OMs
(`DetectorArray`: a photon counts with `A a(cos eta) eps(lambda)`).
`lighthit.receiver.SphereSurface` is the glass sphere where the light is
counted; `lighthit.vmf` the von Mises-Fisher spread of a step direction.

`notebooks/water_and_om.ipynb` goes through the default model
(`lighthit.baikal_model`) with `lighthit.figures.medium` and `lighthit.figures.vmf`.
`python scripts/figures.py water_and_om` draws its figures:

| Step | Figure |
|---|---|
| absorption, scattering and attenuation lengths | ![](figures/water_and_om/01-attenuation-lengths.png) |
| phase function | ![](figures/water_and_om/02-phase-function.png) |
| refractive indices | ![](figures/water_and_om/04-refractive-indices.png) |
| spectral quadrature | ![](figures/water_and_om/05-quadrature-nodes.png) |
| angular acceptance | ![](figures/water_and_om/06-angular-acceptance.png) |
| spectral efficiency | ![](figures/water_and_om/07-spectral-efficiency.png) |
| vmf 1, 6. density and sampled directions | ![](figures/water_and_om/08-densities.png) |
| vmf 5. Legendre coefficients | ![](figures/water_and_om/09-legendre-coefficients.png) |

The classes and calls of these modules: `docs/diagrams/base.md`.

## Baikal-GVD (`baikal.py`, `bgvd.py`)

* `lh.baikal_model()` is the default model: the water and the OM of `bgvd_model`
  0.2.1 with regular clusters. The numbers are in `assets/baikal-2021.json`; new water or
  a new OM is a new record with its own name.
* `lh.load_bgvd_model` reads the water, geometry and optical-module response
  from the supplied `bgvd_model` package. The geometric collection area comes
  from the receiving sphere. LightHit checks the portable angular acceptance
  and spectral efficiency against the supplied package's functions bit for bit.
* `model.save(path)` writes one `.npz` (arrays and the OM response tables, no
  code); `lh.load_model(path)` reads it without the package.
* `lh.OMResponse` holds the tabulated OM response; `model.kernel(config)` returns
  a `TransportKernel`.

## Prepared tables and manifests

A route finds its tables from the kernel's `cache_directory` through a manifest
next to it (or in its parent directory):

* `shower-data.json`: `rte_cache`, `ge2_pack`, optional `ge2_band_fold`;
* `muon-data.json`: the seven required keys of `muon-route.md` and the
  optional `ge2_band_fold` (a superset; the shower route also accepts it).
  The data bundle's manifest names the fold; the shower route loads it as its
  band fold and the muon route (`MuonData.ge2_band_fold`) for the direct >=2
  fallback of the primary.

Tables follow the physics, not labels (`transport-kernel.md`, cache keys), so
one table set serves `baikal_model`, `load_bgvd_model` and the telescope of NTSim alike.
The laser table also depends on the detector extent (its radial range).

## The internal data bundle `lighthit-glass-data`

Not distributed publicly. Every order is referenced to the first entry into
the glass. Layout:

```text
model/bgvd-model.npz        clusters 1-5 (1440 OMs)
tables/rte-cache/           first-entry RTE tables, 65 frequencies, 32 wavelengths
tables/first-entry/         order-1 glass tables (q1-reference, q1-adaptive, q1-bands, geometry)
tables/ge2-pack/            order >=2 pack
tables/ge2-band-fold/       the pack folded onto 3 node bands (folded.json, folded.npy)
tables/muon/                the five muon atlases
tables/shower-data.json     shower manifest with the kernel settings of the glass
tables/muon-data.json       muon manifest (relative paths)
validation/                 fixed events and their references for check.py
check.py, bundle.json       recomputation check and file list
```

Point `LIGHTHIT_DATA` to it. The laser needs its own
table directory (`lighthit-laser-table`).
