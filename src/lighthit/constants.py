r"""Physical constants of LightHit.

Why
---
A constant written in several modules can drift apart: before this module the
speed of light was defined or written as a bare number in 27 places. Here each
constant has one name, its unit in the name and its source; every module
imports it from here, the Numba kernels at module level (Numba freezes a
module-level float into the compiled code).

Notation
--------
=====================  =====================  ======================================
symbol                 name in the code       unit
=====================  =====================  ======================================
:math:`c`              ``C_VACUUM_M_PER_NS``  m/ns
:math:`\alpha`         ``FINE_STRUCTURE``     1
=====================  =====================  ======================================

Source
------
CODATA 2018: E. Tiesinga, P. J. Mohr, D. B. Newell, B. N. Taylor,
"CODATA recommended values of the fundamental physical constants: 2018",
Rev. Mod. Phys. 93, 025010 (2021), doi:10.1103/RevModPhys.93.025010; the
values as listed in NIST SP 961 (May 2019).
"""
from __future__ import annotations

#: Speed of light in vacuum :math:`c`, m/ns. Exact by the definition of the
#: metre: :math:`c = 299\,792\,458` m/s (CODATA 2018, see the module docstring).
C_VACUUM_M_PER_NS = 0.299792458

#: Fine-structure constant :math:`\alpha = e^2/(4\pi\varepsilon_0\hbar c)`,
#: dimensionless. CODATA 2018: :math:`7.297\,352\,5693(11)\times 10^{-3}`.
#: It sets the Frank-Tamm yield of Cherenkov light
#: (:func:`lighthit.g4_source.step_light`).
FINE_STRUCTURE = 7.2973525693e-3

__all__ = ["C_VACUUM_M_PER_NS", "FINE_STRUCTURE"]
