# LightHit

LightHit computes the light that charged particles, or a calibration laser,
send to every optical module (OM) of a neutrino telescope: the expected number
of photoelectrons in each time bin. It solves the transport of light in
scattering water instead of following single photons. The charged particles
come from Geant4.

**The book <https://neutrinohit.github.io/LightHit/> goes from the installation
to a neutrino event step by step and explains the method.**

## Install

Python 3.11 or newer; 3.12 or newer for the Geant4 package.

```bash
python -m pip install --pre 'lighthit[accelerate]' 'lighthit-g4[pythia]'
lighthit-selftest
```

## First light

The light of a 100 GeV electron that reaches 288 OMs without scattering. The
water and the OMs are synthetic and come with the package.

```python
import lighthit as lh
from lighthit.examples import synthetic
from lighthit_g4 import Config, Primary, Simulation

model = synthetic.baikal_like_model(strings=8, modules=36, string_radius_m=60.0)
detector = lh.Detector(model)

sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
electron = Primary(11, 100.0, (30.0, 0.0, 0.0), (0.30, -0.20, 0.93))
event = sim.run([electron], seed=3, particles="all")

light = detector.direct(event)
print(light.charge_pe.sum(), "photoelectrons")
```

## All the light

Scattered light needs tables, built once for a water and an OM
([how](https://neutrinohit.github.io/LightHit/docs/use/03-tables.html)). With
them one call serves every source:

```python
detector = lh.Detector.open("my-detector")
response = detector.response(event)
```

| Source | Book |
|---|---|
| electron, photon, hadrons | [A shower](https://neutrinohit.github.io/LightHit/docs/use/06-shower.html) |
| muon with its secondaries | [A muon](https://neutrinohit.github.io/LightHit/docs/use/05-muon.html) |
| neutrino interaction of any flavour | [A neutrino interaction](https://neutrinohit.github.io/LightHit/docs/use/07-neutrinos.html) |
| calibration flash | [A laser flash](https://neutrinohit.github.io/LightHit/docs/use/04-laser.html) |

`response.charge_pe` holds the expected photoelectrons of every OM,
`response.bins_pe` the same in time bins of 5 ns, and `response.components_pe`
splits the bins into light that came directly, after one scattering, and after
two or more. `lh.write_event_viewer(lh.viewer_payload(response), "event.html")`
writes an interactive page of the event.

## Limits

* The OMs are glass spheres of one radius in homogeneous water. The scattering
  follows the Henyey-Greenstein, Rayleigh or Fournier-Forand law, a table of
  measured values or a mixture of them. Boundaries, shadows, electronics, noise
  and the trigger are left out.
* The result is a mean: no photon is sampled.
* The laser is a point; its brightness depends on the angle to one axis only.

The [last chapter](https://neutrinohit.github.io/LightHit/docs/book/12-checks-and-limits.html)
of the method lists the checks and the places where the approximations fail.

## Development

```bash
python -m pip install -e '.[accelerate,viewer,test]'
python -m pytest -q tests src/lighthit/tests
```

The notes on the code are in
[docs](https://github.com/NeutrinoHit/LightHit/blob/main/docs/README.md), the
use inside NTSim in
[docs/ntsim.md](https://github.com/NeutrinoHit/LightHit/blob/main/docs/ntsim.md).
LightHit has the BSD 3-Clause licence.
