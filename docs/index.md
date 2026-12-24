# LightHit

*Dmitry V. Naumov*

LightHit computes the light that charged particles, or a calibration laser,
send to every optical module (OM) of a neutrino telescope: the expected number
of photoelectrons in each time bin. It solves the transport of light in water
instead of following single photons.

* **Part I** takes you from the installation to a neutrino event, step by step,
  with public inputs.
* **Part II** explains how the light is computed.
* **Part III** is the reference of the modules.

```{toctree}
:caption: "Part I. Using LightHit"
:maxdepth: 2

use/index
```

```{toctree}
:caption: "Part II. How it works"
:maxdepth: 2
:glob:

book/*
pencil-validation
```

```{toctree}
:caption: "Notebooks of Part II"
:maxdepth: 1

/notebooks/water_and_om
/notebooks/light_sources
/notebooks/green_function
/notebooks/directional_tables
/notebooks/glass_entry
/notebooks/transport_kernel
/notebooks/direct_ring
/notebooks/shower_nodes
/notebooks/order1
/notebooks/order1_tables
/notebooks/prompt
/notebooks/axial_source
/notebooks/shower_basis
/notebooks/shower_ge2
/notebooks/shower_route
/notebooks/muon_primary
/notebooks/muon_primary_transport
/notebooks/muon_ge2
/notebooks/muon_secondaries
/notebooks/muon_preview
/notebooks/muon_route
/notebooks/event_route
/notebooks/directed_flash
/notebooks/laser_workshop
```

```{toctree}
:caption: "Part III. Reference"
:maxdepth: 1

reports
api/index
```
