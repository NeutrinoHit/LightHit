r"""What the settings of order >=2 on the shower route are worth: thin slices, predictor cells, store precision and the far-light margin.

The shower is a Geant4 electron of 10 GeV (``lighthit-g4``, seed 1) from the
origin along :math:`(0.35, -0.20, 0.915)`. The water and the OMs are those of
:func:`lighthit.direct_ring.example_kernel` (synthetic water, OMs that
accept every direction); twelve OMs lie 10-50 m from the point 2.5 m along
the axis, at 0, 45, 90 and 135 degrees from the axis. The order >=2 tables have eight
wavelength nodes, degrees :math:`L = L_s = 6`, :math:`M = 2`, 65 frequencies
up to 1.2 rad/ns and 24 radii from 3 to 60 m. The node bands are those of
``BandFold.of(kernel, rank=3)``, the bins 2 ns wide from -10 ns to 290 ns
after the earliest arrival, read through the 321 frequencies of the route
(``shower.api.READOUT_PER_NS``); the table frequency step 0.01875 rad/ns repeats the
time profile every :math:`2\pi/0.01875` = 335 ns, longer than the 300 ns
of the bins.

Printed:

1. ``ShowerBasis.stencil_threshold_m`` :math:`\rho_{thin}` = 0, 0.03 and
   0.1 m: points of the first node band, time of :func:`node_sources` (all
   frequencies), and order >=2 against :math:`\rho_{thin} = 0`: the bin L1
   (summed over the OMs, over the summed bins) and the largest relative
   change of the charge of a *counted* OM, with the distance and angle of
   that OM. Counted are the OMs whose order >=2 charge is positive and at
   least ``COUNTED_SHARE`` = 1e-2 of the largest: the coarse tables of this
   measurement (:math:`L = 6` for scattering with :math:`g = 0.9`) give the
   OMs on the axis a negative or a nearly vanishing charge, and a relative
   change of such a charge measures the tables. The OMs left out are listed.
2. ``ShowerConfig.predictor_cell_m`` :math:`h_c` = 0.5, 1, 2 and 4 m:
   collapsed points and the range of exact over predicted charge on the
   counted OMs.
3. The store in ``complex64`` against ``complex128``: bin L1 and largest
   relative change of the charge of a counted OM.
4. ``TAIL_MARGIN``: with the window cut at 20 m, the far-light estimate of
   every OM over the order >=2 charge that the tables give for the points
   beyond 20 m (window 20-60 m), per OM; the smallest and largest ratio over
   the OMs whose far light is positive, and the smallest ratio without the
   margin (estimate over :math:`F`). An OM whose far light from the tables
   is zero or negative has no ratio; it is listed with its values.

The centre of the OM layout, ``CENTRE_M`` = 2.5 m along the axis, is
compared with the shower: the script prints the depth of the 0.25 m slice of
the axis with the most light (:math:`c_0`) of the steps.

    PYTHONPATH=src:<lighthit-g4>/src:<lighthit-g4>/.work/pydeps python scripts/shower_ge2_settings.py
"""
from __future__ import annotations

import tempfile
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np

import lighthit.shower.ge2 as ge2
from lighthit.axial_source import AxisFrame
from lighthit.band_fold import BandFold, fold_bundle, zero_frequency
from lighthit.direct_ring import example_kernel
from lighthit.ge2_kernel_store import Ge2KernelStore
from lighthit.hybrid_orders import ge2_bins, readout_origins
from lighthit.radial_tail import TAIL_MARGIN, radial_window_counts, spectral_attenuation
from lighthit.shower.api import READOUT_PER_NS
from lighthit.shower_basis import ShowerBasis
from lighthit.sources import G4Shower
from lighthit.transport import TransportKernel

ENERGY_GEV = 10.0
DIRECTION = np.array([0.35, -0.20, 0.915]) / np.linalg.norm([0.35, -0.20, 0.915])
#: Centre of the OM layout on the axis, m: past the 0.25 m slice with the
#: most light of this electron, 1.25-1.50 m (printed by the script), within
#: the light of the shower.
CENTRE_M = 2.5
#: Share of the largest order >=2 charge from which an OM is counted.
COUNTED_SHARE = 1e-2
DISTANCES_M = (10.0, 20.0, 35.0, 50.0)
ANGLES_DEG = (0.0, 45.0, 90.0, 135.0)
RADIAL_RANGE_M = (3.0, 60.0)
CUT_M = 20.0


@dataclass(frozen=True)
class Response:
    """Node sources, their compile time (s), and the order >=2 charge and bins (pe) of every OM."""
    sources: list
    seconds: float
    charge_pe: np.ndarray
    bins_pe: np.ndarray


def oms() -> np.ndarray:
    """Twelve OM positions: three distances at each of four angles from the axis."""
    normal = np.cross(DIRECTION, [1.0, 0.0, 0.0])
    normal /= np.linalg.norm(normal)
    centre = CENTRE_M * DIRECTION
    positions = []
    for number, angle in enumerate(np.radians(ANGLES_DEG)):
        for distance in DISTANCES_M[number % 2:number % 2 + 3]:
            positions.append(centre + distance * (np.cos(angle) * DIRECTION + np.sin(angle) * normal))
    return np.asarray(positions)


def kernel_of(cache_directory: str) -> TransportKernel:
    """The kernel of the measurement (module docstring)."""
    base = example_kernel(oms(), edges_ns=np.arange(-10.0, 291.0, 2.0))
    config = replace(base.config, wavelength_nodes=8, omega_per_ns=np.linspace(0.0, 1.2, 65),
                     scattering_degree=6, source_degree=6, azimuthal_degree=2, acceptance_degree=0,
                     k_max_per_m=2.0, k_panel_per_m=0.1, k_order=6, radial_range_m=RADIAL_RANGE_M,
                     radial_nodes=24, cache_directory=cache_directory, threshold_pe=0.0)
    return TransportKernel(base.medium, base.detector, config)


def electron():
    """The Geant4 steps of the electron, spectral cones."""
    from lighthit_g4 import Config, Primary, Simulation
    simulation = Simulation(Config(center_m=(0.0, 0.0, 0.0), water_radius_m=700.0,
                                   water_height_m=1400.0, seed=1))
    rows = simulation.run([Primary(pdgid=11, energy_GeV=ENERGY_GEV, position_m=(0.0, 0.0, 0.0),
                                     direction=tuple(DIRECTION))], seed=1).tracks
    steps = replace(G4Shower.from_rows(rows).elements, cone_model="spectral")
    return steps


def l1(bins, reference) -> float:
    """Summed absolute difference over the summed absolute reference."""
    return float(np.abs(bins - reference).sum() / np.abs(reference).sum())


def counted(reference) -> np.ndarray:
    """The OMs with a positive charge of at least ``COUNTED_SHARE`` of the largest."""
    return reference >= COUNTED_SHARE * reference.max()


def place(om: int) -> str:
    """Distance from the centre of the layout and angle from the axis of an OM."""
    offset = oms()[om] - CENTRE_M * DIRECTION
    angle = np.degrees(np.arccos(offset @ DIRECTION / np.linalg.norm(offset)))
    return f"{np.linalg.norm(offset):.0f} m, {angle:.0f} deg"


def worst(charge, reference) -> float:
    """Largest relative change of the charge of a counted OM."""
    seen = counted(reference)
    return float(np.max(np.abs(charge[seen] / reference[seen] - 1)))


def worst_om(charge, reference) -> str:
    """Place of the OM of :func:`worst` and its share of the largest charge."""
    change = np.where(counted(reference), np.abs(charge / reference - 1), -1.0)
    om = int(np.argmax(change))
    return f"OM at {place(om)}, {reference[om] / reference.max():.2f} of the largest charge"


def main() -> None:
    with tempfile.TemporaryDirectory() as cache:
        kernel = kernel_of(cache)
        steps = electron()
        sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
        max_phase = float(np.max(sample["phase_index"]))
        steps = steps.subset(steps.beta * max_phase > 1)
        frame = AxisFrame.of(steps.field(0, phase_index=max_phase))
        omega = kernel.config.omega_per_ns
        edges = kernel.config.relative_time_edges_ns
        every = np.arange(len(omega))
        fold = BandFold.of(kernel, rank=3)
        positions = kernel.detector.positions_m
        arguments = dict(receivers_m=positions, look_directions=-kernel.detector.orientations,
                         alpha=kernel.acceptance()["alpha"],
                         area_m2=kernel.detector.effective_area_m2, radial_window_m=RADIAL_RANGE_M)
        origins = readout_origins(steps, positions, group_index=float(np.min(sample["group_index"])),
                                  radial_high_m=RADIAL_RANGE_M[1],
                                  relative_time_edges_ns=edges).time_origin_ns
        print(f"{len(steps)} steps above threshold, node bands {fold.bands}")
        depth = (steps.start_m + 0.5 * steps.length_m[:, None] * steps.direction) @ DIRECTION
        light, slice_edges = np.histogram(depth, bins=np.arange(-1.0, 20.0, 0.25),
                                          weights=steps.coefficient0)
        brightest = int(np.argmax(light))
        print(f"most light in the slice {slice_edges[brightest]:.2f}-{slice_edges[brightest + 1]:.2f} m "
              f"of the axis (CENTRE_M = {CENTRE_M} m)")
        stores = {}
        folded = {}
        for dtype in (np.complex64, np.complex128):
            stores[dtype] = Ge2KernelStore(dtype=dtype)
            folded[dtype] = fold_bundle(stores[dtype].bundle(kernel, every), fold)
        zero = zero_frequency(folded[np.complex64])

        def response(basis, dtype=np.complex64):
            began = perf_counter()
            sources = ge2.node_sources(kernel, steps, basis=basis, fold=fold, omega_per_ns=omega,
                                       frame=frame)
            seconds = perf_counter() - began
            spectrum = ge2.apply_folded(folded[dtype], sources, **arguments)
            bins = ge2_bins(spectrum, omega_per_ns=omega, output_omega_per_ns=READOUT_PER_NS,
                            time_origin_ns=origins, relative_time_edges_ns=edges)
            return Response(sources=sources, seconds=seconds, charge_pe=spectrum[0].real, bins_pe=bins)

        reference = response(ShowerBasis(stencil_threshold_m=0.0))
        left_out = np.flatnonzero(~counted(reference.charge_pe))
        print(f"OMs not counted (charge below {COUNTED_SHARE:g} of the largest, "
              f"{reference.charge_pe.max():.3f} pe): "
              + "; ".join(f"{place(om)}: {reference.charge_pe[om]:+.4f} pe" for om in left_out))
        print("\n1. thin slices: rho_thin (m), points, node_sources (s), bin L1, worst counted OM charge")
        for rho in (0.0, 0.03, 0.1):
            result = response(ShowerBasis(stencil_threshold_m=rho))
            print(f"   {rho:5.2f} {len(result.sources[0].z_m):7d} {result.seconds:7.2f} "
                  f"{l1(result.bins_pe, reference.bins_pe):.2e} "
                  f"{worst(result.charge_pe, reference.charge_pe):.2e} "
                  f"({worst_om(result.charge_pe, reference.charge_pe)})")

        print("\n2. predictor: h_c (m), points, exact/predicted min, max")
        sources = ge2.node_sources(kernel, steps, basis=ShowerBasis(), fold=fold,
                                   omega_per_ns=omega[:1], frame=frame)
        exact = ge2.apply_folded(zero, sources, **arguments)[0].real
        for cell in (0.5, 1.0, 2.0, 4.0):
            collapsed = ge2.collapse(sources, cell)
            predicted = ge2.apply_folded(zero, collapsed, **arguments)[0].real
            ratio = (exact / predicted)[counted(exact)]
            print(f"   {cell:4.1f} {len(collapsed[0].z_m):6d} {ratio.min():.4f} {ratio.max():.4f}")

        print("\n3. store precision: complex64 against complex128, bin L1, worst counted OM charge")
        single = response(ShowerBasis())
        double = response(ShowerBasis(), np.complex128)
        print(f"   {l1(single.bins_pe, double.bins_pe):.2e} {worst(single.charge_pe, double.charge_pe):.2e}")

        print(f"\n4. far-light margin: window cut at {CUT_M:g} m, estimate over tables, min, max")
        efficiency = np.asarray(kernel.detector.spectral_weight(kernel.wavelength.wavelength_nm), float)
        weight_ratio = float(np.sum(fold.scale) / np.sum(fold.scale[list(fold.bands)]))
        attenuation = spectral_attenuation(kernel)
        tail = np.zeros(len(positions))
        for band, item in zip(fold.bands, sources):
            photons = np.sqrt(4 * np.pi) * np.abs(item.channels[:, 0, 0]) / efficiency[band]
            tail += weight_ratio * radial_window_counts(
                kernel, points_m=item.points_m(), photons=photons, receivers_m=positions,
                radial_window_m=(RADIAL_RANGE_M[0], CUT_M), attenuation=attenuation,
                efficiency=float(efficiency[band])).tail_pe
        far_arguments = dict(arguments, radial_window_m=(CUT_M, RADIAL_RANGE_M[1]))
        far_light = ge2.apply_folded(zero, sources, **far_arguments)[0].real
        for om in range(len(positions)):
            print(f"   OM at {place(om)}: estimate {tail[om]:.3e} pe, tables {far_light[om]:+.3e} pe")
        seen = far_light > 0
        ratio = tail[seen] / far_light[seen]
        print(f"   {int(seen.sum())} OMs with positive far light: estimate/tables {ratio.min():.2f} "
              f"to {ratio.max():.1f}; without the margin from {ratio.min() / TAIL_MARGIN:.2f}")


if __name__ == "__main__":
    main()
