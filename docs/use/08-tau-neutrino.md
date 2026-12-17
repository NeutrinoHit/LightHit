# How do I include a polarised tau decay?

```python
import os
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open(threads=int(os.environ["NUMBA_NUM_THREADS"]))
sim = Simulation(Config(tau_decayer="pythia"))
vertex = (-200.0, -400.0, 350.0)
tau = Primary(15, 20.0, vertex, polarization=-1.0)
pion = Primary(211, 3.0, vertex, (0.3, 0.5, 0.8))
proton = Primary(2212, 0.5, vertex, (-0.4, 0.2, 0.9))
event = sim.run([tau, pion, proton], seed=1, particles="all")
print(event.daughters(1)["pdgid"])
response = detector.response(event)
print([part["kind"] for part in response.metadata["event_components"]])
print(response.charge_pe.sum())
```

Start a fresh Python process with the Pythia extra from {doc}`the installation guide <01-install>`.
As in {doc}`the neutrino examples <07-neutrinos>`, an external generator or a hand-set list supplies
the products of the charged-current interaction. Here the first primary
is a 20 GeV negative tau, followed by a positive pion and a proton.
The first primary has particle ID `1` in this event, so `daughters(1)`
shows the immediate decay products by PDG code.

## What it looks like

```{viewer} nutau
```

A tau neutrino of 1 TeV interacts in the {doc}`synthetic array <index>`.

## Who decays the tau?

`Config(tau_decayer="pythia")` sends tau decays to Pythia 8.
`Primary.polarization` is longitudinal polarisation along the direction
of motion. It ranges from −1 to +1, with zero for an unpolarised tau.
Use the value from your generator when available. The default Geant4
decay option uses unpolarised decays.

In the example run the tau decayed to an electron, an electron
antineutrino and a tau neutrino. Geant4 follows the charged products
in water. The neutrinos carry away energy.

## What does the response contain?

Light can come from the hadronic shower at the vertex, the tau along
its flight path and the cascade at the decay point. Their positions
and times come from the same event. For these primaries LightHit
returns **one shower component** containing all of those steps.

Only a primary muon starts a separate muon component. A muon born in
a tau decay stays in the shower component. Keep the decay daughters
out of the input list so the simulation counts them once.
