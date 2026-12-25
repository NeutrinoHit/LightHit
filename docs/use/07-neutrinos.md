# A neutrino interaction

```python
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

ENERGY_GEV = 100.0
VERTEX = (30.0, 0.0, 0.0)
sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0, tau_decayer="pythia"))

import pythia8mc


def charged_current(neutrino, seed=1):
    """Final state of neutrino + proton at rest -> lepton + hadrons, along z."""
    pythia = pythia8mc.Pythia("", False)
    for line in ("Print:quiet = on", "Beams:frameType = 3",
                 f"Beams:idA = {neutrino}", "Beams:idB = 2212",
                 f"Beams:pzA = {ENERGY_GEV}", "Beams:pzB = 0",
                 "WeakBosonExchange:ff2ff(t:W) = on", "PhaseSpace:Q2Min = 4",
                 "PDF:lepton = off", "SpaceShower:dipoleRecoil = on",
                 "ParticleDecays:limitTau0 = on", "ParticleDecays:tau0Max = 10",
                 "15:mayDecay = off", "Random:setSeed = on", f"Random:seed = {seed}"):
        assert pythia.readString(line), line
    assert pythia.init()
    while not pythia.next():
        pass
    return [Primary(p.id(), p.e() - p.m(), VERTEX, (p.px(), p.py(), p.pz()),
                    polarization=-1.0 if p.id() == 15 else 0.0)
            for p in pythia.event if p.isFinal() and abs(p.id()) not in (12, 14, 16)]


outgoing = charged_current(12)
print([(p.pdgid, round(p.energy_GeV, 1)) for p in outgoing])
event = sim.run(outgoing, seed=1, particles="all")

detector = lh.Detector.open()
response = detector.response(event)
print([part["kind"] for part in response.metadata["event_components"]])
print(response.charge_pe.sum())
```

The electron neutrino of this example gives one shower and {{ "%.1f" % ch07.total_pe }} pe in the array.

`lighthit-g4` carries particles through water and starts from the products
of the interaction. Here Pythia 8 makes them: the neutrino of 100 GeV
exchanges a W boson with a quark of a proton at rest. Use `12` for an
electron neutrino, `14` for a muon neutrino and `16` for a tau neutrino.
Any other generator serves as well: pass its final particles with their
kinetic energies in GeV, directions, positions in metres and times.

The example leaves out soft collisions and the nucleus around the nucleon.
Soft means $Q^2$ below 4 GeV², where $Q^2$ is the square of the four-momentum
that the W boson carries to the quark, taken with a minus sign. Take a neutrino generator with a nuclear
model when the hadrons themselves are the subject of the study.

`Simulation` comes before `import pythia8mc` because it tells Pythia where
its particle data are. Particles that fly more than 10 mm on average, and
the tau, are left undecayed for Geant4 to follow.

## Electron neutrino: one shower

```{viewer} nue
```

## Muon neutrino: a shower and a track

```{viewer} numu
```

## Which particles go in one call?

| Interaction | Pass to `sim.run` | LightHit components |
|---|---|---|
| Electron neutrino, charged current (CC) | Electron and outgoing hadrons | One vertex shower |
| Muon neutrino, CC | Muon and outgoing hadrons | Vertex shower and one muon with its descendants |
| Tau neutrino, CC | Tau and outgoing hadrons | One shower with the tau and its decay; if the tau decays to a muon of 50 GeV or more, that muon is a second component |
| Neutral current (NC), any flavour | Recoil hadrons | One vertex shower |

In an NC event the outgoing neutrino carries energy away. Leave it out of
the list.

Pass the entire final state to **one** `sim.run`. With `particles="all"`,
`detector.response(event)` follows the ancestry of every charged step. Each
primary muon, and the muon of a tau decay, goes with its descendants through
{doc}`the muon calculation <05-muon>` if it is born with 50 GeV or more.
All remaining steps go through {doc}`the shower calculation <06-shower>`.
The contributions share one time origin per OM, so their bins can be
added directly. For a tau at the vertex, see {doc}`the tau example <08-tau-neutrino>`.
