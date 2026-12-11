r"""Physical constants of LightHit.

Why
---
A constant written in several modules can drift apart. Here each constant
has one name, its unit in the name and its source; every module imports it
from here, the Numba kernels at module level (Numba freezes a module-level
float into the compiled code).

Notation
--------
=====================  =================================  ======
symbol                 name in the code                   unit
=====================  =================================  ======
:math:`c`              ``C_VACUUM_M_PER_NS``              m/ns
:math:`\alpha`         ``FINE_STRUCTURE``                 1
:math:`K`              ``FRANK_TAMM_PREFACTOR_NM_PER_M``  nm/m
=====================  =================================  ======

Source
------
CODATA 2018: E. Tiesinga, P. J. Mohr, D. B. Newell, B. N. Taylor,
"CODATA recommended values of the fundamental physical constants: 2018",
Rev. Mod. Phys. 93, 025010 (2021), doi:10.1103/RevModPhys.93.025010; the
values as listed in NIST SP 961 (May 2019).
"""
from __future__ import annotations

import math

#: Speed of light in vacuum :math:`c`, m/ns. Exact by the definition of the
#: metre: :math:`c = 299\,792\,458` m/s (CODATA 2018, see the module docstring).
C_VACUUM_M_PER_NS = 0.299792458

#: Fine-structure constant :math:`\alpha = e^2/(4\pi\varepsilon_0\hbar c)`,
#: dimensionless. CODATA 2018: :math:`7.297\,352\,5693(11)\times 10^{-3}`.
#: It sets the Frank-Tamm yield of Cherenkov light
#: (:func:`lighthit.g4_source.step_light`).
FINE_STRUCTURE = 7.2973525693e-3

#: Frank-Tamm prefactor :math:`K = 2\pi\alpha\cdot 10^9`, nm/m. The Frank-Tamm
#: formula :math:`d^2N/(dx\,d\lambda) = 2\pi\alpha\,(1 - 1/(\beta^2 n^2))/\lambda^2`
#: holds with :math:`x` and :math:`\lambda` in one unit, the metre. With
#: :math:`\lambda = 10^{-9}\lambda_\mathrm{nm}` m and
#: :math:`d\lambda = 10^{-9}\,d\lambda_\mathrm{nm}` m, per metre of path and per
#: nanometre of wavelength it reads
#: :math:`2\pi\alpha\cdot 10^{-9}\cdot 10^{18}/\lambda_\mathrm{nm}^2
#: = K/\lambda_\mathrm{nm}^2` times :math:`1 - 1/(\beta^2 n^2)`. A track of
#: length :math:`L` m thus has :math:`dN/d\lambda = C_0/\lambda^2 + C_2/(n^2\lambda^2)`
#: with :math:`C_0 = KL` and :math:`C_2 = -KL/\beta^2`. The product is taken in
#: the order ``2 * pi * alpha * 1e9`` of the modules that write it out.
FRANK_TAMM_PREFACTOR_NM_PER_M = 2 * math.pi * FINE_STRUCTURE * 1e9

__all__ = ["C_VACUUM_M_PER_NS", "FINE_STRUCTURE", "FRANK_TAMM_PREFACTOR_NM_PER_M"]
