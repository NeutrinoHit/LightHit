# First-entry receiver profiles

`lighthit.receiver_first.first_entry_profile` builds one row of the
first-scattering Green function for the glass boundary supplied by
`SphereSurface`. This is a table-building primitive: the order-1 glass
tables of the routes (`receiver_first_atlas.FirstEntryAtlas`,
`receiver_geometry.ReceiverGeometry`) are built from its rows.

The input is an outside point source emitting a pencil along the local z
axis. The receiver centre is in the xz plane at distance r and angle theta.
The radius R comes from the detector geometry, independently of its effective
collection area. For total optical path S, the kernel integrates the first
scattering site and outgoing directions that first enter the receiver at S.
If the initial pencil intersects the receiver, its first flight stops at that
intersection. Integrating unrestricted inward flux on the surface would also
count photons that had already entered and returned, which is a different
observable.

## Stored quantities

The output is ten cumulative moments of the arrival direction:

```
1, x, z, xx, xz, zz, xxx, xxz, xzz, zzz
```

Reflection in the xz plane removes odd powers of y. The remaining y moments
follow from x² + y² + z² = 1, so these ten fields suffice for an arbitrary
cubic angular acceptance and receiver orientation. The fields carry no
wavelength-dependent attenuation, scattering coefficient, photon yield or
detector efficiency. For one wavelength, fold their path increments with
mu_s exp(-mu_t S), the source yield, angular acceptance and effective area.
The arrival clock is t_emit + n_group S/c. Detector transit time is a separate
response.

The geometry is evaluated on a unit sphere. At physical radius R, paths scale
by R, the path density by R^-2 and the cumulative moments by R^-1. A shared
geometry table can therefore serve different radii without making 32 copies
for the wavelength nodes. Its shape still depends on the scattering
asymmetry g.

## Integration and finite table extent

At a fixed total path, the outgoing azimuth is integrated analytically using
complete elliptic integrals of the Henyey–Greenstein phase function. Positive
quadrature remains over the first-flight length and the total path. The path
grid splits at the glass front r-R, the initial pencil's direct entry, and
the tangent length sqrt(r²-R²). The direct entry is an internal logarithmic
singularity when the pencil hits the receiver. A grid with only the front and
tangent endpoints can miss its contribution.

For a pencil that hits the receiver, the first-order profile vanishes after
the tangent length. Other pencils have an infinite tail. `max_path_m` is an
explicit table extent: the builder does not choose an attenuation cutoff or
claim that the omitted spectral tail is zero. The consumer must supply its
tail bound. `path_nodes`, `path_order` and `scatter_order` control numerical
resolution and must be checked by convergence when building interpolated
tables.

`tests/test_receiver_first.py` compares all ten attenuated moments with an
independent integral over the scattering site and visible surface cap. It
also checks first-entry termination, near-glass and far-forward geometry,
and the physical-radius scaling. These row checks do not establish the
accuracy or speed of a future interpolated table in an event route.

## Analytic checks

- Head on (`direction_cosine = 1`) with isotropic scattering, the total
  `F_1(∞)` is the solid angle `Ω(D) = 2π(1 - sqrt(1 - R²/D²))` of the sphere
  seen from the pencil at distance `D`, integrated along it:
  `[(r - R) - sqrt(r² - R²) + R arccos(R/r)] / (2πR²)`. With the HG phase
  function the same holds with the share of the phase function on the
  visible cap (`tests/test_receiver_first.py`).
- The fold of a flat angular response weighs the moment `1` only; its charge
  is the integral of the profile, `mu_s ∫ exp(-mu_t S) dF_1`
  (`tests/test_receiver_first_fold.py`).
- Order 0 of the exterior importance (`lighthit.receiver_adjoint`) is the
  solid angle of the glass with attenuation; order 1 at distance r is the
  folded profile of the pencil started there with source and receiver
  exchanged (reciprocity, `tests/test_receiver_adjoint.py`).
- The first return of the boundary vertex (`lighthit.receiver_vertex`) with
  isotropic scattering is the attenuated solid angle of the glass seen from
  every point of a ray that leaves it (`tests/test_receiver_vertex.py`).

The tables take the return to the glass after two and more scatterings as zero
(`ReceiverVertexConfig.later_return`): it is 1.7 % of the first return, and the
exterior solve errs by more than that.

The default resolutions of the profile, the fold, the exterior solve and the
vertex are measured by `scripts/glass_entry_settings.py`; the numbers are in
the docstrings of the classes that hold them.

## Step by step

`notebooks/glass_entry.ipynb` goes through the steps in the synthetic medium
with a glass radius of 0.216 m. Its figures (`scripts/figures.py glass_entry`):

| Step | Figure |
|---|---|
| first entry 1. pencil, front, tangents, entry | ![](figures/glass_entry/01-pencil.png) |
| first entry 2. nodes of the path grid | ![](figures/glass_entry/02-path-grid-nodes.png) |
| first entry 3-4. profiles F_1(S) | ![](figures/glass_entry/03-entry-profiles.png) |
| first entry 4. ten moments over the directions | ![](figures/glass_entry/04-profile-over-directions.png) |
| fold 1. path density | ![](figures/glass_entry/05-path-density.png) |
| fold 3-4. cumulative light of three responses | ![](figures/glass_entry/06-fold-in-time.png) |
| adjoint 3-7. exterior importance by order | ![](figures/glass_entry/07-exterior-orders.png) |
| vertex 2-4. vertex on the glass by order | ![](figures/glass_entry/08-local-vertex.png) |
| vertex 5. vertex in the frame of k | ![](figures/glass_entry/09-wave-frame-vertex.png) |

## Negative response next to the glass

The solve of `lighthit.receiver_adjoint` keeps `angular_pairs` Legendre pairs.
Next to the glass the response of orders 1 and >= 2 changes sharply with the
direction, and a finite series can swing below zero there. The values are
stored as computed: clipping them would add light. For an OM of 0.216 m and a
flat acceptance the angular mean is negative up to this distance from the
glass:

| `angular_pairs` | order 1 | orders >= 2 |
|---:|---:|---:|
| 24 | 0.112 m | 0.401 m |
| 48 | 0.030 m | 0.132 m |
| 96 | 0.005 m | 0.033 m |
| 192 | 0 | nowhere |

(`python scripts/glass_entry_settings.py near_glass`). The tables of the routes
start at 3 m. A table that starts inside the negative layer is built with a
warning that names the distance.
