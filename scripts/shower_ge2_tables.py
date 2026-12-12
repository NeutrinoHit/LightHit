r"""What sets the oscillation and the light before the front of the coarse order >=2 tables of ``notebooks/shower_ge2.ipynb``.

The tables of the notebook and of ``scripts/shower_ge2_settings.py`` are
coarse: the water of :func:`lighthit.direct_ring.example_kernel` (scattering
with :math:`g = 0.9`), degrees :math:`L = L_s = 6`, :math:`k_{max}` = 2/m,
65 frequencies up to 1.2 rad/ns, 24 radii from 3 to 60 m. Here one point
source (1 mm of track at the origin along :math:`z`, field 0) is read by two
OMs 20 m and 35 m from it at 45 degrees from the track, on the first of two
wavelength nodes, through the 321 readout frequencies of the route; the bins
are 2 ns wide from -10 ns to 290 ns after the front :math:`r n_g / c` with
:math:`n_g = 1.36`. One setting at a time is changed: radial nodes 48,
:math:`k_{max}` = 4/m, :math:`L = L_s` = 10 and 14, 129 frequencies up to
2.4 rad/ns.

Printed per setting and OM: the order >=2 charge (:math:`\omega = 0`, in the
units of the point), the sum of the bins, the share of the bins before the
front, the negative bins over the sum, and the times (ns after the front) at
which the bins change sign.

    PYTHONPATH=src python scripts/shower_ge2_tables.py [setting ...]
"""
import sys
import tempfile
import time
from dataclasses import replace

import numpy as np
from scipy.interpolate import CubicSpline

import lighthit as lh
from lighthit.axial_slices import compile_axial_slices
from lighthit.basis_response import response_two_fields
from lighthit.direct_ring import example_kernel
from lighthit.readout import inverse_bins
from lighthit.spectral_bands import band_bundle
from lighthit.transport import TransportKernel

ANGLE = np.radians(45.0)
DISTANCES_M = (20.0, 35.0)
#: Group index of the front, the largest speed of the two nodes' light.
FRONT_GROUP_INDEX = 1.36
VARIANTS = {"base": {}, "L=10": dict(scattering_degree=10, source_degree=10),
            "L=14": dict(scattering_degree=14, source_degree=14),
            "kmax=4": dict(k_max_per_m=4.0), "radial=48": dict(radial_nodes=48),
            "omega 129 to 2.4": dict(omega_per_ns=np.linspace(0.0, 2.4, 129))}


def main(settings: list[str]) -> None:
    positions = np.array([[d * np.sin(ANGLE), 0.0, d * np.cos(ANGLE)] for d in DISTANCES_M])
    edges = np.arange(-10.0, 291.0, 2.0)
    for name in settings:
        with tempfile.TemporaryDirectory() as cache:
            base = example_kernel(positions, edges_ns=edges)
            settings_ = dict(wavelength_nodes=2, omega_per_ns=np.linspace(0.0, 1.2, 65),
                             scattering_degree=6, source_degree=6, azimuthal_degree=2,
                             acceptance_degree=0, k_max_per_m=2.0, k_panel_per_m=0.1, k_order=6,
                             radial_range_m=(3.0, 60.0), radial_nodes=24, cache_directory=cache,
                             threshold_pe=0.0)
            settings_.update(VARIANTS[name])
            kernel = TransportKernel(base.medium, base.detector, replace(base.config, **settings_))
            omega = kernel.config.omega_per_ns
            began = time.perf_counter()
            bundle = kernel.ge2_kernel_store().bundle(kernel, np.arange(len(omega)))
            steps = lh.CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1e-3).to_elements(step_m=1e-3)
            source = compile_axial_slices(steps.field(0), int(kernel.config.source_degree), omega,
                                          azimuthal_degree=2, stencil_threshold_m=0.03)
            spectrum = response_two_fields(
                band_bundle(bundle, 0), source, source, receivers_m=positions,
                look_directions=-kernel.detector.orientations, alpha=kernel.acceptance()["alpha"],
                first_scale=np.ones(1), second_scale=np.zeros(1), out_scale=np.ones((1, 2)))
            readout = np.linspace(0.0, omega[-1], 321)
            fine = (CubicSpline(omega, spectrum.real, axis=0)(readout)
                    + 1j * CubicSpline(omega, spectrum.imag, axis=0)(readout))
            for om, distance in enumerate(DISTANCES_M):
                front_ns = distance * FRONT_GROUP_INDEX / 0.299792458
                bins = inverse_bins(readout, fine[:, om:om + 1], edges + front_ns)[0]
                sign = np.sign(bins)
                crossings = edges[1:-1][np.nonzero(sign[1:] != sign[:-1])[0]]
                before = bins[edges[1:] <= 0].sum()
                print(f"{name:18s} {time.perf_counter() - began:6.0f} s  r={distance:4.0f} m  "
                      f"charge {spectrum[0, om].real:.4e}  bins {bins.sum():.4e}  "
                      f"before front {before / bins.sum():+.3f}  "
                      f"negative {-bins[bins < 0].sum() / bins.sum():.3f}  "
                      f"sign changes at {np.round(crossings[:8], 0)}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(VARIANTS))
