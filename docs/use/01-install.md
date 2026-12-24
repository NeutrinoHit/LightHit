# Install

LightHit needs Python 3.11 or newer, the Geant4 package Python 3.12 or
newer. Two packages do everything in this part: `lighthit` computes the
light and `lighthit-g4` makes the charged particles with Geant4.

```sh
python -m pip install --pre 'lighthit[accelerate]' 'lighthit-g4[pythia]' matplotlib
lighthit-selftest
```

The last line is a check. It transports a small flash to two optical modules
(OMs) and prints `self-test passed`.

The first calculation of every kind takes longer, because Numba then compiles
its routines: on a MacBook Pro M4 Pro the first run of the next chapter took
about 1 min and the second 2 s. The compiled code stays on disk.

| Name | What it brings |
|---|---|
| `lighthit` | NumPy and SciPy; the water, the OMs, the viewer |
| `[accelerate]` | Numba, which every calculation of light needs |
| `lighthit-g4` | Geant4 itself, in the wheels for Linux and macOS; on first use it downloads the Geant4 datasets that are missing |
| `[pythia]` | Pythia 8, for neutrino interactions and decays of polarised taus |
| `matplotlib` | the plot of the next chapter |

This is enough for {doc}`the first light <02-first-light>`.
