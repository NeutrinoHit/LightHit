# A tau and its decay

A tau lepton of 20 GeV is born together with two hadrons and decays after a flight
of the order of a millimetre. This chapter follows its light. Start a fresh Python process.

```python
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open()
sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0, tau_decayer="pythia"))
vertex = (30.0, 0.0, 0.0)
tau = Primary(15, 20.0, vertex, polarization=-1.0)
pion = Primary(211, 3.0, vertex, (0.3, 0.5, 0.8))
proton = Primary(2212, 0.5, vertex, (-0.4, 0.2, 0.9))
event = sim.run([tau, pion, proton], seed=1, particles="all")
print(event.daughters(1)["pdgid"])
response = detector.response(event)
print([part["kind"] for part in response.metadata["event_components"]])
print(response.charge_pe.sum())
```

As in {doc}`the neutrino examples <07-neutrinos>`, a generator or a list written by hand
supplies the products of the charged-current interaction. Here the first primary
is a 20 GeV negative tau, followed by a positive pion and a proton.
The first primary has particle ID `1` in this event, so `daughters(1)`
shows the immediate decay products by PDG code.

## What it looks like

```{viewer} nutau
```

A tau neutrino of 1 TeV interacts in the {doc}`array in the windows <index>`.

## Who decays the tau?

`Config(tau_decayer="pythia")` sends tau decays to Pythia 8.
`Primary.polarization` is longitudinal polarisation along the direction
of motion. It ranges from −1 to +1, with zero for an unpolarised tau.
Use the value from your generator when available. The default Geant4
decay option uses unpolarised decays.

In the example run the tau decayed to an electron, an electron
antineutrino and a tau neutrino. Geant4 follows the charged products
in water. The neutrinos carry away energy. The array receives {{ "%.1f" % ch08.total_pe }} pe.

## What does the response contain?

Light can come from the hadronic shower at the vertex, the tau along
its flight path and the cascade at the decay point. Their positions
and times come from the same event. For these primaries, and this decay
to an electron, LightHit returns **one shower component** containing all
of those steps.

When the tau decays to a muon of 50 GeV or more, that muon and everything it knocks out form
a **muon component** of their own. It starts at the decay point and at the
decay time, and goes through {doc}`the muon calculation <05-muon>`. The
light of the tau itself and of the hadrons at the vertex stays in the
shower component. Both share one clock per OM, so the response is a single
sum as before. Keep the decay daughters out of the input list so the
simulation counts them once.
