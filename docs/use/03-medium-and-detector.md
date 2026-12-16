# How do I choose the water and optical modules?

```python
import lighthit as lh
from lighthit.examples import synthetic

water = synthetic.synthetic_medium_model()
oms = synthetic.baikal_like_detector()
print(water.wavelength_nm, water.absorption_per_m, water.scattering_per_m)
print(len(oms), oms.positions_m[0], oms.orientations[0])
print(oms.angular_acceptance(1.0), oms.spectral_efficiency(450.0))
```

These public inputs give you synthetic water and 48 optical modules
(OMs) on eight strings. The water tables give absorption and scattering
coefficients per metre and the phase and group indices as functions of
wavelength. The phase index sets the Cherenkov angle. The group index
sets the travel time.

The array gives each OM a position in metres, an orientation, an
effective area and a glass sphere. The last line evaluates the angular
acceptance for head-on light and the spectral efficiency at 450 nm.

## Which detector is in my bundle?

```python
import lighthit as lh

detector = lh.Detector.open()
model = detector.model
print(model.dataset, detector.n_oms)
print(model.detector.identifiers.keys())
```

The bundle used for the calculations here contains five clusters with
1440 OMs in total. It includes the water and the OM response. Reading
the saved model needs no access to the original geometry files.

## How do I read all Baikal-GVD clusters?

```python
from importlib.util import find_spec
import lighthit as lh

if find_spec("bgvd_model") is not None:
    full = lh.load_bgvd_model(dataset="2021", clusters="all")
    print(type(full).__name__, full.detector.positions_m.shape)
else:
    print("The full geometry requires the bgvd_model package.")
```

This call returns a `BGVDModel`. The `2021` geometry checked here
contains eight clusters and 2304 OMs. The loader reads `BaikalWater.py`,
`OpticalModule.py` and `data/median_om_coordinates_2021.csv` from that
package. You can also pass its directory as the first argument.
The dataset name selects the coordinate file.

## How do I save my own model?

```python
from dataclasses import replace
import numpy as np
import lighthit as lh
from lighthit.examples import synthetic

water = synthetic.synthetic_medium_model()
grid = water.wavelength_nm
response = lh.OMResponse(
    angular_parameters=[0.45, -0.45, 0.10],
    efficiency_wavelength_nm=grid,
    efficiency=synthetic.spectral_efficiency(grid),
    transmission_wavelength_nm=grid,
    transmission=np.ones_like(grid),
)
angular, spectral = response.functions()
array = replace(synthetic.baikal_like_detector(),
                angular_acceptance=angular, spectral_efficiency=spectral)
custom = lh.BGVDModel(medium=water, detector=array, dataset="example",
                      fingerprint="", om_response=response)
path = custom.save("example/model/bgvd-model.npz")
restored = lh.load_model(path)
print(restored.dataset, len(restored.detector))
```

This example samples the synthetic efficiency at the water wavelengths,
uses linear interpolation between them and sets transmission to unity.
The angular polynomial uses the negative of the head-on cosine, hence
the negative linear coefficient. Supply your own measured tables and
array to describe another instrument.

`save` needs a tabulated `OMResponse`. It checks that the functions
on the array reproduce those tables. The archive holds the model alone.
For different water or OM optics, prepare matching tables as in
{doc}`the installation guide <01-install>`. The {doc}`laser table <04-laser>` also depends on the extent
of the array.
