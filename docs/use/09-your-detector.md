# Your own detector

Everything above used `lh.baikal_model()`, one cluster of Baikal-GVD. Another water, another OM or other
positions go into the same kind of file.

## Other positions

```python
import numpy as np
import lighthit as lh

model = lh.baikal_model(clusters=2)
detector = lh.Detector(model, data="baikal-2021")
print(detector.n_oms)
```

The tables know the water and the OM, and nothing about the positions, so the
tables of {doc}`03-tables` serve this array of two clusters as well. Only the
table of the laser depends on the size of the array. Any other positions replace
those of the model:

```python
from dataclasses import replace

one = lh.baikal_model()
shifted_m = one.detector.positions_m + [0.0, 0.0, 100.0]
higher = replace(one, detector=replace(one.detector, positions_m=shifted_m))
print(higher.detector.positions_m[:, 2].min())
```

## Other water and OMs

```python
water = lh.SpectralMedium(
    wavelength_nm=[400.0, 450.0, 500.0],
    absorption_per_m=[0.030, 0.020, 0.040],
    scattering_per_m=[0.030, 0.022, 0.017],
    phase_index=[1.344, 1.339, 1.336],
    group_index=[1.386, 1.374, 1.367],
    g=0.9,
)
response = lh.OMResponse(
    angular_parameters=[0.45, -0.45, 0.10],
    efficiency_wavelength_nm=[400.0, 450.0, 500.0],
    efficiency=[0.17, 0.20, 0.17],
    transmission_wavelength_nm=[400.0, 500.0],
    transmission=[1.0, 1.0],
)
angular, spectral = response.functions()
radius_m = 0.20
oms = lh.DetectorArray(
    positions_m=[[0.0, 0.0, -15.0], [0.0, 0.0, 0.0], [0.0, 0.0, 15.0]],
    orientations=[[0.0, 0.0, -1.0]] * 3,
    effective_area_m2=np.pi * radius_m**2,
    angular_acceptance=angular,
    spectral_efficiency=spectral,
    receiver_surface=lh.SphereSurface(radius_m),
)
mine = lh.BGVDModel(medium=water, detector=oms, dataset="mine", fingerprint="",
                    om_response=response)
mine.save("mine.npz")
print(len(lh.load_model("mine.npz").detector))
```

| Input | Meaning |
|---|---|
| `absorption_per_m`, `scattering_per_m` | inverse mean free paths, 1/m |
| `phase_index` | sets the Cherenkov angle |
| `group_index` | sets the speed of the light pulse |
| `g` | mean cosine of the scattering angle (Henyey-Greenstein law) |
| `phase_function` | another law of scattering in place of `g`, see below |
| `angular_parameters` | acceptance as a polynomial $\sum_k a_k x^k$ of degree at most 3, where $x=-1$ is light that hits the OM head-on |
| `efficiency`, `transmission` | their product is the probability that a photon entering the glass gives a photoelectron |
| `orientations` | direction in which each OM looks |
| `receiver_surface` | radius of the glass sphere, the same for all OMs |

Values between the given wavelengths are interpolated linearly. New water or a
new OM needs new tables: pass `mine.npz` to the command of {doc}`03-tables`.

## Scattering in your water

If you know more about the scattering than its mean cosine, replace `g` in
`SpectralMedium` by one of these:

```python
dust = lh.FournierForand(particle_index=1.10, size_slope=3.58)      # suspended particles
dust = lh.FournierForand.from_backscatter(0.0183)                   # from the share beyond 90 degrees
both = lh.Mixture([lh.Rayleigh(), dust], shares=[0.1, 0.9])         # with molecules
```

A measured curve enters as
`lh.TabulatedPhaseFunction(angle_deg=angles, values=p, below_first_angle="power")`:
the last argument continues the curve below the first measured angle. Then
build the tables as before. The model file and the tables remember the
function, and tables of another function are refused.

## Baikal-GVD

The clusters of `lh.baikal_model()` are regular. Members of the collaboration have
the package `bgvd_model` with the measured positions; the water and the OM are the
same, and so are the tables:

```{code-block} python
:class: needs-bgvd-model

full = lh.load_bgvd_model(dataset="2021", clusters="all")
full.save("gvd-2021.npz")
```

The season of 2021 has eight clusters with 2304 OMs.
