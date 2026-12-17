# Part I. Using LightHit

How much light reaches each optical module, and when does it arrive?
Start with {doc}`installation <01-install>` and
{doc}`environment setup <02-environment>`. You can inspect synthetic
water and optical modules with the package alone. With a model and
charged steps you can already calculate direct light.

Choose a flash, a muon or a shower below. Each example starts with a
small calculation and shows when prepared tables help. Run the Python
blocks of each chapter in order in a fresh process. Unless specified
otherwise, the timings are for a MacBook Pro M4 Pro with 24 GB of memory.
A warm median uses repeated calls after the first on the same object.

```{toctree}
:maxdepth: 1

01-install
02-environment
03-medium-and-detector
04-laser
05-muon
06-shower
07-neutrinos
08-tau-neutrino
```

## The events in the windows

Chapters 4 to 8 show events of 1 TeV in an interactive window. Their array
has the positions of Baikal-GVD in 2021: 8 clusters with 2304 OMs, taken
from the package `bgvd_model`. The water and the OMs are the synthetic ones of
`lighthit.examples.synthetic`. All scattering orders are included.

The events travel along one line through two neighbouring clusters. The
electron, the neutrinos and the laser flash share a vertex in the first of
them. The muon enters at the lowest level of OMs. Pythia 8 makes the
neutrino interactions; each window shows the one of 2000 whose hadrons
take the fraction of the neutrino energy closest to the mean.

`scripts/viewer_gallery/` holds the three programs that write the array,
the events and the pages. The glow of an OM is the expected number of
photoelectrons.
