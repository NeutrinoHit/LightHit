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
`dataclasses.replace(source.elements, cone_model="spectral")`. NTSim's
`source_from_event` produces spectral cones by default.

**Placement.** `placed(pose)` rotates the light-weighted principal axis onto
`pose.direction`, moves the light centroid to `pose.position_m` and shifts the
earliest start to `pose.time_ns`; the transform is recorded in `provenance`.

**Reading Geant4 steps.** `G4Shower.from_hdf5` reads `event_<n>/tracks`: a
step joins consecutive rows with the same uid; the chord is the emission line.
Its light is the Frank-Tamm integral along the step (`g4_source.step_light`):
the Lorentz factor is linear in the true path between the values given by the
betas of the two rows, the step radiates up to the point where
`beta * reference_phase_index` reaches 1, `C0 = 2 pi alpha 1e9 x radiating
path`, `C2 = -C0 <1/beta^2>` over it (16 Gauss-Legendre nodes, exact for every
phase index of the two-field spectrum) and the step's beta is
`<1/beta^2>^(-1/2)`. A step whose start is below the threshold gives no light.
The mean beta of the two rows used before 2026-12-02 dropped the last step of
every slowing electron whose mean fell below the threshold. Pass the largest phase
index of the medium as `reference_phase_index` so that no step that radiates in
some band is dropped. Without `h5py` the built-in `hdf5_minimal` reader is used
(superblock v0, version-1 headers, 1-D datasets; deflate, shuffle and fletcher32
decoded, the checksum not verified).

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
scattering `mu_s`, the Henyey-Greenstein anisotropy `g`, the group index `n_g`
(light pulses travel at `c / n_g`, `c` from `lighthit.constants`). Its
docstring gives the model with its formulas: free path `mu_t exp(-mu_t r)`,
`mu_t = mu_a + mu_s`; phase function
`p(cos theta) = (1 - g^2) / (4 pi (1 + g^2 - 2 g cos theta)^(3/2))`
(`lighthit.single.hg_phase`); `n_g = n - lambda dn/dlambda`. In the Baikal
model `n` is a polynomial of degree 6 in `lambda`, and the stored `n_g`
satisfies this relation to `1e-12` (`tests/test_medium.py`).
`lighthit.model` holds the tables over the wavelength (`SpectralMedium`), the
Gauss-Legendre rule over the wavelength (`WavelengthQuadrature`) and the OMs
(`DetectorArray`: a photon counts with `A a(cos eta) eps(lambda)`).
`lighthit.receiver.SphereSurface` is the glass sphere where the light is
counted; `lighthit.vmf` the von Mises-Fisher spread of a step direction.

`notebooks/water_and_om.ipynb` goes through the Baikal-GVD model of the data
bundle with `lighthit.figures.medium` and `lighthit.figures.vmf`.
The figures of the water and the OM (attenuation lengths, phase function, refractive indices, spectral quadrature, angular acceptance and spectral efficiency) come from the Baikal-GVD calibration of the data bundle, which is not public; `python scripts/figures.py water_and_om` renders them locally into `docs/figures/water_and_om/`. The figures of the vMF spread:

| Step | Figure |
|---|---|
| vmf 1, 6. density and sampled directions | ![](figures/water_and_om/07-densities.png) |
| vmf 5. Legendre coefficients | ![](figures/water_and_om/08-legendre-coefficients.png) |

The classes and calls of these modules: `docs/diagrams/base.md`.

## Baikal-GVD (`bgvd.py`)

* `lh.load_bgvd_model(package_path, *, dataset="2021", clusters="all", g=0.9)`
  reads a private `bgvd_model` checkout: `BaikalWater` (HG with `g`), the
  geometry CSV `data/median_om_coordinates_<dataset>.csv`, effective area
  `pi r^2`, angular acceptance `max(sum p_n (-cos)^n, 0)`, spectral efficiency
  `efficiency (linear) x gel/glass transmission (log-linear)`, checked bit for
  bit against the package's own functions.
* `model.save(path)` writes one `.npz` (arrays and the OM response tables, no
  code); `lh.load_model(path)` reads it without the private package. Models
  from NTSim (`bgvd_model_from_ntsim`) cannot be saved yet (no tabulated
  response attached).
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
one table set serves `load_model`, `load_bgvd_model` and NTSim's model alike.
The laser table also depends on the detector extent (its radial range).

## The internal data bundle `lighthit-glass-data`

Not distributed publicly. Every order is referenced to the first entry into
the glass. Layout:

```text
model/bgvd-model.npz        clusters 1-5 (1440 OMs), the model NTSim builds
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

Point `LIGHTHIT_DATA` to it; the notebooks and the NTSim command line use
`$LIGHTHIT_DATA/tables/rte-cache` as the cache. The laser needs its own
table directory (`tools/tables/build_glass_laser.py`).
