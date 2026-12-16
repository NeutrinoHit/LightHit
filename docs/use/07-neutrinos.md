# How do I simulate a neutrino interaction?

```python
import os
import lighthit as lh
from lighthit_g4 import Primary, Simulation

detector = lh.Detector.open(threads=int(os.environ["NUMBA_NUM_THREADS"]))
vertex = (-200.0, -400.0, 350.0)
hadrons = [
    Primary(211, 3.0, vertex, (0.3, 0.5, 0.8)),
    Primary(2212, 0.5, vertex, (-0.4, 0.2, 0.9)),
]
outgoing = {
    "nu_e CC": [Primary(11, 10.0, vertex), *hadrons],
    "nu_mu CC": [Primary(13, 100.0, vertex), *hadrons],
    "NC": hadrons,
}
sim = Simulation()
event = sim.run(outgoing["nu_mu CC"], seed=1, particles="all")
response = detector.response(event)
print([part["kind"] for part in response.metadata["event_components"]])
print(response.charge_pe.sum())
```

**Supply the interaction yourself.** Use an external neutrino generator
or set the outgoing particles by hand. `lighthit-g4` transports those
particles through water. It has no neutrino interaction generator.
An incoming neutrino alone gives no charged steps in this example.

The hand-set event uses a positive pion and a proton to illustrate the
hadronic system. The energies are kinetic energies in GeV. The positions
are in metres in the detector frame. Each particle starts at the same
vertex and time. For a generated event, take the full list, directions,
energies, positions and times from the generator.

## Which particles go in one call?

| Interaction | Pass to `sim.run` | LightHit components |
|---|---|---|
| Electron neutrino, charged current (CC) | Electron and outgoing hadrons | One vertex shower |
| Muon neutrino, CC | Muon and outgoing hadrons | Vertex shower and one muon with its descendants |
| Neutral current (NC), any flavour | Recoil hadrons | One vertex shower |

Choose the key in `outgoing` for the channel you want. In an NC event
the outgoing neutrino carries energy away. Leave it out of the list.

Pass the entire final state for light production to **one** `sim.run`.
With `particles="all"`, `detector.response(event)` follows the ancestry
of every charged step. Each primary muon and its descendants go through
{doc}`the muon calculation <05-muon>`. All remaining steps go through {doc}`the shower calculation <06-shower>`.
The contributions share one time origin per OM, so their bins can be
added directly. For a tau at the vertex, see {doc}`the tau example <08-tau-neutrino>`.
