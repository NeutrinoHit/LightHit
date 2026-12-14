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

## `stationary_modes`: an isotropic flash in an infinite medium

`StationaryModes.build(medium, degree=128)` truncates the angular moments of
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

Degrees 128 and 256 agree to 4.1e-9 in the fluence on the synthetic medium;
convergence is slowest within a few metres of the flash. Tests:
`test_stationary_modes.py` (diffusion limit, photon balance, the order 1
against a plain three-dimensional integral and against `lighthit.single`, the
total against the Fourier route), `test_crossing_mc.py`.

## `plane_parallel`: a collimated beam in an infinite medium

`PlaneParallelModes.build(medium, degree=255)` diagonalizes the tridiagonal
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
* `cancellation(z)`: `sum|term| / |sum|` of the mode sums;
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
