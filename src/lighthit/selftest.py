r"""Installed-package check using a synthetic isotropic flash.

Why
---
A small optical calculation checks the installed package, including the
directional table writer, time-bin response and optional HTML viewer.
The check uses only synthetic inputs. The measured first and second calls
took 2.02 and 1.47 s with four threads. The measurement command is in
``docs/command-line.md``.

Notation
--------
=====================================  ==========================  =======
quantity                               code                        unit
=====================================  ==========================  =======
charge per module, time bin, order     ``components_pe``           pe
charge per module                      ``charge_pe``               pe
angular frequency of the modulation    ``omega_per_ns``            1/ns
edges of the relative time bins        ``relative_time_edges_ns``  ns
absorption coefficient                 ``absorption_per_m``        1/m
scattering coefficient                 ``scattering_per_m``        1/m
=====================================  ==========================  =======

The response axes are optical module, relative time bin and collision order.
The last axis contains orders 0, 1 and ≥2 (``ORDERS`` = 3 entries).

Method
------
1. Build a directional table for a monochromatic flash in constant water.
2. Transport the flash to two modules and check the response shape,
   finiteness, positive charge and nonnegative order 1.
3. Optionally write an offline viewer of the response.

Synthetic inputs
----------------
No value below is measured. All are round numbers chosen so that the response
is finite and positive; accuracy is not tested here.

* Water: absorption length :math:`1/a = 1/0.03 = 33` m, scattering length
  :math:`1/b = 1/0.02 = 50` m, constant on the band 440–460 nm centred on the
  450 nm wavelength of the flash; indices :math:`n_\mathrm{phase}` = 1.34,
  :math:`n_\mathrm{group}` = 1.37.
* Modules: effective area 0.05 m², flat angular acceptance, efficiency 0.2,
  sphere radius 0.2 m, at 10 m and 20 m from the flash on the x axis.
* Kernel grids: the radial range 2–30 m contains both module distances;
  the time edges −10…60 ns in 5 ns steps are relative to the time origin of
  each module (``KernelConfig.relative_time_edges_ns``);
  the k grid and the degrees are the smallest that still run every code path.
"""
import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

import lighthit as lh

#: Collision orders in the last response axis: 0, 1 and ≥ 2.
ORDERS = 3
#: Index of collision order 1 in the last response axis.
ORDER_1 = 1
#: Synthetic water, 1/m (see the module docstring).
ABSORPTION_PER_M = .03
SCATTERING_PER_M = .02
#: Synthetic phase and group refractive indices.
PHASE_INDEX = 1.34
GROUP_INDEX = 1.37
#: Flash wavelength, nm, and the band of constant water around it.
FLASH_WAVELENGTH_NM = 450.
WATER_BAND_NM = [440., 460.]
#: Photons emitted by the flash.
FLASH_PHOTONS = 1e6
#: Synthetic module: effective area, m², efficiency and sphere radius, m.
MODULE_AREA_M2 = .05
MODULE_EFFICIENCY = .2
MODULE_RADIUS_M = .2
#: Radial range of the kernel, m; it must contain the module distances 10 and 20 m.
RADIAL_RANGE_M = (2., 30.)


@dataclass(frozen=True)
class FlashCalculation:
    """Transport kernel of the synthetic flash and the flash itself."""

    kernel: lh.TransportKernel
    source: lh.IsotropicFlash


def _build_flash(root: Path) -> FlashCalculation:
    """Method step 1: build the kernel of a flash in constant water.

    Parameters
    ----------
    root : Path
        Directory that receives the table cache ``root / "cache"``.
    """
    # The water is constant on the band 440-460 nm, centred on the flash wavelength.
    medium = lh.SpectralMedium(
        wavelength_nm=WATER_BAND_NM,
        absorption_per_m=[ABSORPTION_PER_M] * 2, scattering_per_m=[SCATTERING_PER_M] * 2,
        phase_index=[PHASE_INDEX] * 2, group_index=[GROUP_INDEX] * 2)
    # Flat acceptance a(cos eta) = 1 and constant efficiency, both synthetic.
    detector = lh.DetectorArray(
        positions_m=[[10., 0., 0.], [20., 0., 0.]], orientations=[[-1., 0., 0.], [-1., 0., 0.]],
        effective_area_m2=MODULE_AREA_M2,
        angular_acceptance=lambda cos_eta: np.ones_like(np.asarray(cos_eta, float)),
        spectral_efficiency=lambda wavelength_nm: np.full_like(
            np.asarray(wavelength_nm, float), MODULE_EFFICIENCY),
        receiver_surface=lh.SphereSurface(radius_m=MODULE_RADIUS_M))
    source = lh.IsotropicFlash.monochromatic(
        position_m=[0., 0., 0.], photons=FLASH_PHOTONS, wavelength_nm=FLASH_WAVELENGTH_NM)
    # omega = 0 gives the time-integrated charge; omega = 0.04 /ns tests the
    # time-dependent part of the kernel. The short time and radius grids
    # exercise interpolation and binning of a small installation check.
    config = lh.KernelConfig(
        omega_per_ns=np.array([0., .04]),
        relative_time_edges_ns=np.arange(-10., 61., 5.),
        wavelength_nodes=2, scattering_degree=4, source_degree=4,
        k_max_per_m=2., k_panel_per_m=.2, k_order=4,
        radial_range_m=RADIAL_RANGE_M, radial_nodes=8,
        angular_backend="numpy", threshold_pe=0,
        cache_directory=root / "cache")
    kernel = lh.build(medium, detector, source, config=config)
    return FlashCalculation(kernel=kernel, source=source)


def _check_response(response: lh.TransportResponse, kernel: lh.TransportKernel) -> None:
    """Method step 2: check shape, finiteness, positive charge and order 1 >= 0.

    Parameters
    ----------
    response : TransportResponse
        Response of the modules to the flash; ``components_pe`` has shape
        ``(modules, time bins, ORDERS)``.
    kernel : TransportKernel
        Kernel that produced the response; it gives the expected axes.

    Raises
    ------
    AssertionError
        If any of the four checks fails.
    """
    bins = len(kernel.config.relative_time_edges_ns) - 1
    if response.components_pe.shape != (len(kernel.detector), bins, ORDERS):
        raise AssertionError("Unexpected module, time or collision-order axes")
    if not np.isfinite(response.components_pe).all():
        raise AssertionError("A photoelectron bin is nonfinite")
    if not np.all(response.charge_pe > 0):
        raise AssertionError("Each module must have positive charge")
    if not np.all(response.components_pe[:, :, ORDER_1] >= 0):
        raise AssertionError("Order-1 photoelectron bins must be nonnegative")


def _run_at(root: Path, *, viewer: bool) -> None:
    """Run the three steps of the Method with the table cache in ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    # 1. Prepare the transport kernel of the flash.
    calculation = _build_flash(root)
    # 2. Compute photoelectrons per time bin and check the response.
    response = calculation.kernel.transport(calculation.source)
    _check_response(response, calculation.kernel)
    # 3. Write the viewer if requested.
    if viewer:
        payload = lh.viewer_payload(response, source=calculation.source, event_id="selftest")
        lh.write_event_viewer(payload, root / "viewer.html")


def run(output: str | Path | None = None, *, viewer: bool = False) -> Path:
    """Check the synthetic flash and optionally write a viewer.

    Parameters
    ----------
    output : str or Path, optional
        Directory that keeps the table cache after the run. A temporary
        directory is used when omitted.
    viewer : bool
        Write ``viewer.html`` into the directory; a temporary directory is
        then kept, not removed.

    Returns
    -------
    Path
        Directory of the run. A temporary cache is removed on return when
        both ``output`` and ``viewer`` are omitted.

    Example
    -------
    >>> run().exists()
    False
    """
    keep_output = output is not None or viewer
    if keep_output:
        directory = mkdtemp(prefix="lighthit-selftest-") if output is None else output
        root = Path(directory).resolve()
        _run_at(root, viewer=viewer)
    else:
        with TemporaryDirectory(prefix="lighthit-selftest-") as directory:
            root = Path(directory).resolve()
            _run_at(root, viewer=False)
    logging.info("LightHit %s: self-test passed", lh.__version__)
    if keep_output:
        logging.info("Output: %s", root)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    """Run the synthetic installation check from the command line.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments (``--output DIR``, ``--viewer``);
        ``sys.argv`` is used when omitted.

    Returns
    -------
    None
        A failed numerical check raises an exception.

    Example
    -------
    >>> main(["--help"])  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    SystemExit: 0
    """
    parser = argparse.ArgumentParser(description="Check LightHit with a synthetic flash.")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--viewer", action="store_true")
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    run(arguments.output, viewer=arguments.viewer)


if __name__ == "__main__":
    main()
