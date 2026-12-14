"""Build a reusable transport kernel from explicit model objects.

Why
---
Applications can prepare light transport for several media and detector
arrays in one program. Each kernel owns its model, readout and table
configuration.

Notation
--------
==============================  ===================  ===========
Quantity                        Public argument      Unit
==============================  ===================  ===========
Water optical properties        ``medium``           by property
OM geometry and response        ``detector``         by property
Table wavelengths               ``wavelengths_nm``   nm
==============================  ===================  ===========

Method
------
1. Construct a kernel with the supplied model and configuration.
2. Prepare tables at the explicit wavelengths, the source wavelengths,
   or the kernel quadrature, in that order of precedence.
3. Return the kernel so subsequent transports can use those tables.
"""
from numpy.typing import ArrayLike

from .model import DetectorArray, SpectralMedium
from .transport import KernelConfig, LightSource, TransportKernel


def build(medium: SpectralMedium, detector: DetectorArray, source: LightSource | None = None,
          *, config: KernelConfig | None = None,
          wavelengths_nm: ArrayLike | None = None) -> TransportKernel:
    """Create a reusable transport kernel and prebuild the tables it needs.

    Parameters are explicit objects rather than process-global configuration,
    so several media and detector arrays can safely coexist in one program.
    When ``source`` is supplied, its wavelength support selects the tables
    that a later transport of it reads.

    Returns
    -------
    TransportKernel
        The configured kernel with its table build report.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> setup = example_kernel([[3., 0., 0.]])
    >>> kernel = build(setup.medium, setup.detector, config=setup.config, wavelengths_nm=[])
    >>> kernel.last_build_report.entries
    ()
    """
    kernel = TransportKernel(medium, detector, config)
    return kernel.build(wavelengths_nm, source=source)


__all__ = ["build"]
