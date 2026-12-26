"""Order 1 of the secondaries of a Geant4 muon against one setting of the packets.

The muon, water, OMs and order-1 tables of ``notebooks/muon_secondaries.ipynb``
(``lighthit-g4``, synthetic water of ``direct_ring.example_kernel``, 16 OMs from
5 to 40 m, glass tables built in a temporary folder). The reference is the
finest grouping: one packet per secondary family, ``radius_m`` beyond every OM and
``batch_charge_tolerance_pe`` 100 times smaller than the default. For every
value of the setting ``--vary`` the script prints the time of
``evaluate_secondary_first``, the number of packets, the largest relative
error of the charge over the OMs, the largest error of a charge in units of
its Poisson error (``pull``, a charge counted as at least the threshold) and
the largest relative L1 of the bins against the reference. All other settings keep their defaults.

Settings (``--vary``):

* ``shower_energy_GeV``, ``soft_cell_m``, ``prompt_delay_ns``,
  ``late_cell_ns``: :class:`lighthit.muon.muon_packets.PacketConfig`;
* ``radius_m``, ``skip_seed_fraction`` (with ``skip_epsilon`` = 1e-3,
  ``JointMuonConfig.first_skip_epsilon``), ``batch_charge_tolerance_pe``:
  :func:`lighthit.muon.secondary_first.evaluate_secondary_first`;
* ``first_axial_family_GeV``, ``first_axial_m``: the packets of the route,
  :func:`lighthit.muon.muon_packets.axial_packets`.

With ``--payload`` it prints instead the largest ``summary["payload_bytes"]``
of :func:`lighthit.muon.joint_source.compile_joint_source` over the packets,
on the cells of the route (``JointMuonConfig``) at L = 32, M = 4, to set
``max_payload_bytes``.

Usage::

    python scripts/muon_secondaries_settings.py --vary soft_cell_m --values 2.5 5 10 20
    python scripts/muon_secondaries_settings.py --vary late_cell_ns --values 5 10 20 40 --energy 0.3
    python scripts/muon_secondaries_settings.py --payload --energy 10000

Needs ``lighthit-g4`` importable; a 200 GeV muon takes about a minute per value.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

import lighthit as lh
from lighthit.direct_ring import example_kernel
from lighthit.examples.glass_tables import ACCEPTANCE_DEGREE, EXAMPLE_ATLAS, EXAMPLE_GEOMETRY, build_first_entry_tables
from lighthit.muon.muon_packets import PacketConfig, SourcePacket, axial_packets, partition_muon
from lighthit.muon.secondary_first import evaluate_secondary_first
from lighthit.streamed import particle_ancestry
from lighthit.transport import TransportKernel

PACKET_SETTINGS = ("shower_energy_GeV", "soft_cell_m", "prompt_delay_ns", "late_cell_ns")
CALL_SETTINGS = ("radius_m", "skip_seed_fraction", "batch_charge_tolerance_pe")
ROUTE_SETTINGS = ("first_axial_family_GeV", "first_axial_m")
#: Defaults of the route (JointMuonConfig): first_axial_m, first_axial_family_GeV, first_skip_epsilon.
ROUTE_DEFAULTS = dict(first_axial_m=100.0, first_axial_family_GeV=1.0)
SKIP_EPSILON = 1e-3
#: Radius of the reference, m: beyond every OM (the farthest is within 60 m of the track).
REFERENCE_RADIUS_M = 1e4


def muon_event(energy_GeV: float, seed: int):
    """Steps and ancestry of a muon from (0, 0, -50) m along +z in a water cylinder of 60 m by 120 m."""
    from lighthit_g4 import Config, Primary, Simulation

    simulation = Simulation(Config(center_m=(0.0, 0.0, 0.0), water_radius_m=60.0, water_height_m=120.0,
                                   seed=seed))
    event = simulation.run([Primary(13, energy_GeV, (0.0, 0.0, -50.0), (0.0, 0.0, 1.0))], seed=seed)
    steps = replace(lh.G4Shower.from_rows(event.tracks).elements, cone_model="spectral")
    return steps, particle_ancestry(event.particles, steps.uid, 1)


def largest_payload(kernel: TransportKernel, steps, ancestry: dict) -> None:
    """Print the largest joint-source payload over the packets, on the cells of the route."""
    from lighthit.muon.joint_muon import JointMuonConfig
    from lighthit.muon.joint_source import compile_joint_source

    route = JointMuonConfig()
    sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
    largest = (0, None)
    for packet in partition_muon(steps, ancestry, primary_uid=1):
        if packet.kind == "primary":
            continue
        joint = compile_joint_source(packet.source(steps), kernel.wavelength.wavelength_nm, sample["phase_index"],
                                     z_step_m=route.ge2_z_step_m, mu_step=np.inf, tau_step_ns=route.ge2_tau_step_ns,
                                     transverse_step_m=route.ge2_transverse_step_m, degree=32, azimuthal_degree=4,
                                     max_payload_bytes=2 ** 62)
        largest = max(largest, (joint.summary["payload_bytes"], f"{packet.kind} of {len(packet.indices)} steps"))
    print(f"largest payload {largest[0] / 2 ** 20:.1f} MiB: {largest[1]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vary", choices=PACKET_SETTINGS + CALL_SETTINGS + ROUTE_SETTINGS)
    parser.add_argument("--values", type=float, nargs="+")
    parser.add_argument("--payload", action="store_true", help="largest joint-source payload of the packets")
    parser.add_argument("--energy", type=float, default=200.0, help="muon energy, GeV")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not args.payload and (args.vary is None or not args.values):
        parser.error("--vary and --values, or --payload")

    strings_m = np.array([5.0, 12.0, 25.0, 40.0])
    azimuths = np.array([0.3, 1.9, 3.5, 5.1])
    heights_m = np.array([-30.0, -10.0, 10.0, 30.0])
    oms = np.array([[r * np.cos(a), r * np.sin(a), z] for r, a in zip(strings_m, azimuths) for z in heights_m])
    tables = TemporaryDirectory(prefix="muon-secondaries-settings-")
    build_first_entry_tables(example_kernel(np.zeros((1, 3))), Path(tables.name), np.geomspace(0.5, 150.0, 13),
                             atlas=EXAMPLE_ATLAS, geometry=EXAMPLE_GEOMETRY)
    base = example_kernel(oms)
    kernel = TransportKernel(medium=base.medium, detector=base.detector,
                             config=replace(base.config, acceptance_degree=ACCEPTANCE_DEGREE,
                                            first_entry_tables=Path(tables.name)))
    steps, ancestry = muon_event(args.energy, args.seed)
    if args.payload:
        largest_payload(kernel, steps, ancestry)
        tables.cleanup()
        return
    origins = lh.CherenkovTrack([0.0, 0.0, -50.0], [0.0, 0.0, 1.0], 110.0).earliest_arrival_ns(
        oms, kernel.medium.group_index.min())
    om_indices = np.arange(len(oms))
    settings = lh.PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6)

    family = ancestry["element_family"]
    finest = [SourcePacket("primary", np.flatnonzero(steps.uid == 1))]
    finest += [SourcePacket("general", np.flatnonzero((family == f) & (steps.uid != 1)))
               for f in np.unique(family[steps.uid != 1])]
    reference = evaluate_secondary_first(kernel, steps, finest, om_indices, origins, radius_m=REFERENCE_RADIUS_M,
                                         config=replace(settings, batch_charge_tolerance_pe=1e-8),
                                         fuse_bands=True)
    print(f"muon {args.energy} GeV, seed {args.seed}: {len(steps)} steps, {len(finest) - 1} families, "
          f"reference order 1 {reference.charge_pe.sum():.6g} pe")
    for value in args.values:
        packets = partition_muon(steps, ancestry, primary_uid=1, config=(
            PacketConfig(**{args.vary: value}) if args.vary in PACKET_SETTINGS else PacketConfig()))
        if args.vary in ROUTE_SETTINGS:
            route = dict(ROUTE_DEFAULTS, **{args.vary: value})
            packets = axial_packets(steps, packets, primary_uid=1, length_m=route["first_axial_m"],
                                    family_GeV=route["first_axial_family_GeV"])
        options = dict(radius_m=400.0, config=settings, fuse_bands=True)
        if args.vary == "radius_m":
            options["radius_m"] = value
        if args.vary == "skip_seed_fraction":
            options.update(skip_epsilon=SKIP_EPSILON, skip_seed_fraction=value)
        if args.vary == "batch_charge_tolerance_pe":
            options["config"] = replace(settings, batch_charge_tolerance_pe=value)
        started = perf_counter()
        result = evaluate_secondary_first(kernel, steps, packets, om_indices, origins, **options)
        seconds = perf_counter() - started
        lit = reference.charge_pe > 0
        charge_error = np.max(np.abs(result.charge_pe[lit] / reference.charge_pe[lit] - 1), initial=0.0)
        bins_l1 = np.max(np.abs(result.bins_pe - reference.bins_pe).sum(axis=1)[lit]
                         / np.abs(reference.bins_pe).sum(axis=1)[lit], initial=0.0)
        pull = np.max(np.abs(result.charge_pe - reference.charge_pe)
                      / np.sqrt(np.maximum(reference.charge_pe, kernel.config.threshold_pe)))
        print(f"{args.vary} = {value:g}: {len(packets) - 1} packets, {seconds:.2f} s, "
              f"charge error {charge_error:.2e}, pull {pull:.1e}, bins L1 {bins_l1:.2e}")
    tables.cleanup()


if __name__ == "__main__":
    main()
