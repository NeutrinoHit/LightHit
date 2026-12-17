# Part I. Using LightHit

How much light reaches each optical module (OM), and when does it arrive?
Follow the chapters in order: every one starts where the previous one ended.

1. {doc}`Install <01-install>` two packages.
2. {doc}`First light <02-first-light>`: an electron and its direct light.
3. {doc}`Tables <03-tables>` for the scattered light, built once.
4. Calculate {doc}`a laser flash <04-laser>`, {doc}`a muon <05-muon>`,
   {doc}`a shower <06-shower>`, {doc}`a neutrino interaction <07-neutrinos>` and
   {doc}`a tau <08-tau-neutrino>`, in any order.
5. Describe {doc}`your own detector <09-your-detector>`.

All inputs are public and synthetic, so you can repeat every number on these
pages. Work in one directory. Run the Python blocks of a chapter in order in a
fresh Python process.

```{toctree}
:maxdepth: 1

01-install
02-first-light
03-tables
04-laser
05-muon
06-shower
07-neutrinos
08-tau-neutrino
09-your-detector
10-commands-and-variables
```

## The events in the windows

Chapters 4 to 8 open with an event in an interactive window, the particles at
1 TeV. Their array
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
