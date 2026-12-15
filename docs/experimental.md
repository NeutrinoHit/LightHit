# `lighthit.experimental`

References and research variants kept for comparison. The finite-receiver
kernels of the routes live in the core package; their data contracts and
validation scope are described in
[Scattered light at the glass surface](receiver-surface.md).

No default route imports a module of this package with default settings
(checked by importing `lighthit`, `lighthit.shower`, `lighthit.muon`,
`lighthit.event` and the core modules and inspecting `sys.modules`). Every
module imports and every test of it passes.

**Shipped in the wheel** (`packaging_filter.REQUIRED_EXPERIMENTAL`, same list in
`MANIFEST.in`): `__init__` and, since 0.3.0a8, the P_N eigenmode references
`stationary_modes` and `plane_parallel`. Everything else exists only in the
repository. The learned wavelength cubature of the muon route, formerly
`spectral_response_basis` here, is `lighthit.muon.response_cubature`.

## Modules

| Module | What it does | Status | Tests |
|---|---|---|---|
| `segment_reference` | coordinate-space single-scattering reference for flashes and segments (quadrature and MC) | reference, tested | test_segment_reference |
| `crossing_mc` | surface-crossing Monte Carlo of fluence and current per order for a flash | reference, tested | test_crossing_mc |
| `halfspace`, `halfspace_boundary`, `halfspace_mc` | half-space volume RTE, true collimated boundary beams, Fresnel input/output, external aperture, reciprocal ports, frequency/time readout and absorption sensitivity; [mathematics and scope](halfspace.md) | synthetic reference, tested; independent full-HG MC and local path-length checks | test_halfspace, test_halfspace_boundary, test_halfspace_mc |
| `shell_mc` | track-length Monte Carlo of shell-averaged fluence (Numba) | reference, tested | test_shell_mc |
| `stationary_modes` | stationary P_N eigenmode check of charge and current for a flash | reference, tested, shipped | test_stationary_modes |
| `plane_parallel` | the same P_N eigenmodes for a collimated plane source in an infinite medium: unscattered beam, E_d, E_u, E_0, radiance, K_d, K_inf (below) | reference, tested, shipped | test_plane_parallel |
| `directional_reference` | slow independent references of the directional kernel | reference, tested | test_directional |

## Independent checks

```mermaid
flowchart LR
    Flash[Isotropic flash] --> Chord[Integrate tracks in a finite shell]
    Flash --> Crossing[Tally crossings at a fixed radius]
    Chord --> Radial[Radial fluence and current]
    Crossing --> Radial
    Segment[Cone segment] --> Integral[Integrate over emission and first flight]
    Segment --> Sample[Sample backward from the receiver]
    Integral --> Signal[Once-scattered signal]
    Sample --> Signal
    Segment --> Count[Count rays through a receiver sphere]
    Count --> Field[Check the unscattered cone field]
    Field --> Sample
```

### Shell tracks and sphere crossings

`shell_mc.shell_estimate` intersects each flight with the inner and outer
shell boundaries and integrates survival along the resulting chords. Dividing
the chord tallies by shell volume gives a volume average. Its radial
alignment moments distinguish total fluence, radial current and the second
angular moment.

`crossing_mc.crossing_estimate` instead intersects the flight with a sphere
of zero thickness. Each crossing contributes `exp(-mu_a s)/abs(mu)` to
fluence and `exp(-mu_a s) sign(mu)` to current, with spherical-area
normalization. Here `s` is cumulative path and `mu` is the direction
cosine against the outward normal. The unscattered crossing fluence is
`exp(-mu_a r)/(4 pi r^2)` at radius `r`. The unscattered shell average
tends to this value as the shell width tends to zero. Both references can
reuse the same paths across absorption coefficients through the survival
weights. Check the path cutoff separately from the spread across batches.

### Directional point response

`directional_reference` provides three ways to check the angular contraction.
The wavevector-direction quadrature rotates the source and acceptance into
each wavevector's frame before contracting the angular blocks. The dense
reference quadratures the streaming matrix and solves in the lab frame at
each wavevector node. Restrict it to small degrees and an acceptance degree
at most equal to the source degree. The axisymmetric reference uses a single
polar integral and retains the nonzero azimuthal orders in each wavevector's
frame. These three checks share the radial Fourier rule, whose resolution and
cutoff must also be checked.

### Once-scattered cone segment

`segment_reference` first integrates the two flights and the scattering
turn for each directed ray. The default segment quadrature puts a polar grid
around the ballistic emission root, keeping the emission time at every node.
Its radial Jacobian cancels the near-ray peak. The tensor rule offers a check
away from that peak. The independent Monte Carlo samples the last flight
backward from the receiver and weights it with the analytic unscattered cone
field. Ray counting tests that field separately by counting hits on a finite
sphere. Its sphere radius and sampling windows control additional geometric
errors.

## `stationary_modes`: an isotropic flash in an infinite medium

`StationaryModes.build(medium, degree=129)` truncates the angular moments of
the stationary transport equation at degree `N` (the `P_N` method) and
diagonalizes the symmetric tridiagonal matrix with zero diagonal and
`S_{l-1,l} = l / sqrt((4 l^2 - 1) A_{l-1} A_l)`, `A_l = mu_t - mu_s g^l`.
Its positive eigenvalues `lambda_n` are lengths; with the weights
`w_n = U_{0n}^2` the time-integrated fluence and the outward radial current
of a flash of one photon are sums of exponentials (the module docstring
derives them):

* `scalar_current(r)`: `Q(r) = sum_n w_n exp(-r/lambda_n) / (2 pi mu_a r lambda_n^2)`
  and `F(r) = sum_n mu_a lambda_n (1 + lambda_n/r) Q_n(r)`, which solves the
  photon balance `r^-2 d(r^2 F)/dr = -mu_a Q`; at `N = 1` the diffusion
  fluence and Fick's law;
* `leading_attenuation_per_m` (`1/lambda_max`), `leading_mean_cosine`
  (`mu_a lambda_max`, the large-`r` limit of `F/Q`) and
  `isolated_leading_mode` (`1/lambda_max < mu_t`, below the transport
  continuum);
* `single_scalar_current(r, medium)`: the once-scattered `Q_1`, `F_1`, an
  integral in prolate coordinates about the flash and the receiver,
  independent of the modes;
* `collision_components(r, modes)`: columns for the orders 0, 1 and `>= 2`,
  the last one as the difference from the total.

Degrees 128 and 256 agree to 4.1e-9 in the fluence on the synthetic medium,
the default 129 and 255 to 3.6e-9; convergence is slowest within a few metres
of the flash. The default degree is odd: an even one keeps a zero mode that
holds 0.94 % of the photons at the origin (`N = 128`). Tests:
`test_stationary_modes.py` (diffusion limit, photon balance, the order 1
against a plain three-dimensional integral and against `lighthit.single`, the
total against the Fourier route), `test_crossing_mc.py`.

## `plane_parallel`: a collimated beam in an infinite medium

`PlaneParallelModes.build(medium, degree=255)` (`DEFAULT_DEGREE`; degrees 127
and 255 agree to 2e-7 in E_d, E_u, E_0 at 3-1000 m) diagonalizes the tridiagonal
matrix of `stationary_modes` (`A_l = mu_t - mu_s g^l`) and projects the
first-collision source of a beam crossing `z = 0` along `+z` onto its modes.
In plane geometry every mode is an explicit exponential, so the field is a sum
of non-negative terms per mode (the docstring derives the P_N equations, the
projection and the closed forms, with references). Per unit injected flux:

* `unscattered(z)`: `exp(-mu_t z)`, exact;
* `irradiance(z)`: `Irradiance` with `downward`, `upward`, `scalar`, `net`
  (beam included) and the `*_scattered` parts;
* `radiance(z, mu)`: scattered radiance in sr^-1 (the beam is a delta along
  `mu = 1`); `angular_basis(mu)` can be reused for many depths;
* `diffuse_attenuation(z)`: `K_d = -d ln E_d/dz`, analytic derivative;
* `leading_attenuation_per_m` (`K_inf`, identical to
  `StationaryModes.leading_attenuation_per_m` at the same degree),
  `asymptotic_radiance(mu)`, `asymptotic_mean_cosine`;
* `integrated_scalar()`: analytic `int E_0 dz` over all z and the part at
  `z < 0`; `mu_a` times the first is 1 (energy balance);
* `cancellation(z)`: `ModeCancellation` with the `sum|term| / |sum|` of the
  mode sums for `downward`, `upward` and `scalar`;
* `single_scattered_radiance(z, mu, medium)`: exact once-scattered radiance,
  independent of the modes.

There is no boundary at `z = 0`: the medium continues above the entry plane
and light scattered there is absorbed there (`integrated_scalar`). Use odd
degrees. Convergence in the degree is slowest within a few metres of the entry
plane and for the radiance near `mu = 1`; tests: `test_plane_parallel.py`.

## Registry and measurements

Each module above belongs to an idea of the registry `experiments/ideas/`
(for example `flash-references`), which records its status (default, used by default, tool,
superseded, rejected, open, not reproducible, removed), how to run it and its measured
result; `experiments/REPORT.md` is the table. Decisions about keeping or
retiring a module start from that record. Which functions the default routes
execute is measured in `usage-map.md`.
