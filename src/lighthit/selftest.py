"""Installed-package check using a synthetic isotropic flash.

Why
---
A small optical calculation checks the installed package, including the
directional table writer, time-bin response and optional HTML viewer.
The check uses only synthetic inputs. The measured first and second calls
took 2.02 and 1.47 s with four threads. The measurement command is in
``docs/command-line.md``.

Notation
--------
The response axes are optical module, relative time bin and collision order.
The last axis contains orders 0, 1 and ≥2. Charge is in photoelectrons.

Method
------
1. Build a directional table for a monochromatic flash in constant water.
2. Transport the flash to two modules and check the response shape,
   finiteness, positive charge and nonnegative order 1.
3. Optionally write an offline viewer of the response.
"""
import argparse
from collections.abc import Sequence
import logging
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from typing import NamedTuple

import numpy as np

import lighthit as lh


class _FlashCalculation(NamedTuple):
    kernel: lh.TransportKernel
    source: lh.IsotropicFlash


def _build_flash(root: Path) -> _FlashCalculation:
    # The water is constant across a band symmetric around the flash line.
    medium = lh.SpectralMedium(
        wavelength_nm=[440., 460.], absorption_per_m=[.03, .03], scattering_per_m=[.02, .02],
        phase_index=[1.34, 1.34], group_index=[1.37, 1.37])
    detector = lh.DetectorArray(
        positions_m=[[10., 0., 0.], [20., 0., 0.]], orientations=[[-1., 0., 0.], [-1., 0., 0.]],
        effective_area_m2=.05, angular_acceptance=lambda x: np.ones_like(np.asarray(x, float)),
        spectral_efficiency=lambda w: np.full_like(np.asarray(w, float), .2),
        receiver_surface=lh.SphereSurface(.2))
    source = lh.IsotropicFlash.monochromatic([0., 0., 0.], 1e6, 450.)
    # Two frequencies exercise DC and AC. The short time/radius grids
    # exercise interpolation and binning of a small installation check.
    config = lh.KernelConfig(
        omega_per_ns=np.array([0., .04]),
        relative_time_edges_ns=np.arange(-10., 61., 5.),
        wavelength_nodes=2, scattering_degree=4, source_degree=4,
        k_max_per_m=2., k_panel_per_m=.2, k_order=4,
        radial_range_m=(2., 30.), radial_nodes=8,
        angular_backend="numpy", threshold_pe=0,
        cache_directory=root / "cache")
    kernel = lh.build(medium, detector, source, config=config)
    return _FlashCalculation(kernel, source)


def _check_response(response: lh.TransportResponse, kernel: lh.TransportKernel) -> None:
    bins = len(kernel.config.relative_time_edges_ns) - 1
    if response.components_pe.shape != (len(kernel.detector), bins, 3):
        raise AssertionError("Unexpected module, time or collision-order axes")
    if not np.isfinite(response.components_pe).all():
        raise AssertionError("A photoelectron bin is nonfinite")
    if not np.all(response.charge_pe > 0):
        raise AssertionError("Each module must have positive charge")
    if not np.all(response.components_pe[:, :, 1] >= 0):
        raise AssertionError("Order-1 photoelectron bins must be nonnegative")


def _run_at(root: Path, *, viewer: bool) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # 1. Prepare the flash transport at its line.
    kernel, source = _build_flash(root)
    # 2. Compute photoelectrons per time bin and check the response.
    response = kernel.transport(source)
    _check_response(response, kernel)
    # 3. Write the viewer if requested.
    if viewer:
        payload = lh.viewer_payload(response, source=source, event_id="selftest")
        lh.write_event_viewer(payload, root / "viewer.html")


def run(output: str | Path | None = None, *, viewer: bool = False) -> Path:
    """Check the synthetic flash and optionally write a viewer.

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
    if output is None and not viewer:
        with TemporaryDirectory(prefix="lighthit-selftest-") as directory:
            root = Path(directory).resolve()
            _run_at(root, viewer=False)
    else:
        root = Path(mkdtemp(prefix="lighthit-selftest-") if output is None else output).resolve()
        _run_at(root, viewer=viewer)
    logging.info("LightHit %s: self-test passed", lh.__version__)
    if output is not None or viewer:
        logging.info("Output: %s", root)
    return root


def main(argv: Sequence[str] | None = None) -> None:
    """Run the synthetic installation check from the command line.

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
