"""Small, stateless convenience entry points for the public API."""

from .transport import TransportKernel


def build(medium, detector, source=None, *, config=None, wavelengths_nm=None):
    """Create a reusable transport kernel and prebuild the tables it needs.

    Parameters are explicit objects rather than process-global configuration,
    so several media and detector arrays can safely coexist in one program.
    When ``source`` is supplied, its wavelength support selects the tables
    that a later transport of it reads.
    """
    kernel = TransportKernel(medium, detector, config)
    return kernel.build(wavelengths_nm, source=source)


__all__ = ["build"]
