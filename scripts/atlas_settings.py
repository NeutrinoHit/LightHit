r"""Round-off limits and panels of the finite-track atlases, measured on rows of their builders.

``first``  Order 1 (``tools/tables/build_track_first_atlas.py``). For every impact radius a row of the bundle
           is integrated again and three numbers of its cells are printed: the most negative time bin over
           :math:`\epsilon q_k`, against ``NEGATIVE_ROUNDOFF_ULPS``; the largest
           :math:`\sum_m b_{km}/q_k - 1`, against ``WINDOW_CHARGE_RTOL``; and the largest sum of bins of a
           cell with :math:`q_k = 0`, pe, against ``WINDOW_CHARGE_ATOL_PE``.
``ge2``    Orders >= 2 (``tools/tables/build_track_ge2_atlas.py``). The five pieces of the check of the
           builder are integrated with other panels (``MAX_PANEL_M``, ``ASINH_STEP``) and Gauss orders
           (``PANEL_ORDER``) and compared with panels of half the size and order 14: ``charge`` is the
           largest relative error of a piece, ``spectrum`` the largest error at any frequency over the
           charge of the piece.

``spectral`` The Gauss order of the wavelengths of the primary (``PRIMARY_SPECTRAL_ORDER``): order-1 charge of
           pieces of the track at :math:`\beta = 1` with orders 1 to 4 against order 8.
``span``   The shortest piece read from the :math:`\beta` mode (``minimum_span_over_rho``): pieces at the cone
           point, just past it and in front of it, at :math:`\beta = 0.9995`, against the direct integral;
           relative error of the brightest look.

    NUMBA_NUM_THREADS=1 PYTHONPATH=src python scripts/atlas_settings.py first|ge2|spectral|span TABLES [--radii 5 50] [--workers 8]

``TABLES`` is the folder of the prepared bundle (``bundle.json``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "tables"))
import build_first_beta_charge as beta_builder  # noqa: E402
import build_track_first_atlas as first_builder  # noqa: E402
import build_track_ge2_atlas as ge2_builder  # noqa: E402

from lighthit.constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M  # noqa: E402
from lighthit.muon import track_first_primitive  # noqa: E402
from lighthit.muon.first_charge_beta_atlas import FirstChargeBetaAtlas  # noqa: E402
from lighthit.muon.optics_contract import primary_spectral_quadrature  # noqa: E402
from lighthit.muon.track_first_atlas import TrackFirstAtlasStore  # noqa: E402
from lighthit.muon.track_ge2_primitive import SegmentPrimitive, track_ge2_axial_edges  # noqa: E402

#: (longest panel, m; step of the angle variable, rad; Gauss order) of the ``ge2`` part.
PANELS = ((4.0, 0.15, 6), (4.0, 0.15, 8), (4.0, 0.15, 10), (4.0, 0.15, 12), (8.0, 0.15, 10), (4.0, 0.30, 10),
          (8.0, 0.30, 10), (2.0, 0.075, 10))
REFERENCE = (2.0, 0.075, 14)


def first(tables: Path, radii: list[float], workers: int) -> None:
    model = next((tables / "model").glob("*.npz"))
    settings = json.loads((tables / "tables" / "muon" / "q1-atlas" / "manifest.json").read_text())
    kernel = first_builder.optical_kernel(model, tables / "tables" / "first-entry")
    x, t = np.asarray(settings["x_edges"]), np.asarray(settings["time_over_rho_edges"])
    seen: list = []
    clip = track_first_primitive.clip_negative_roundoff

    def record(charge_pe, bins_pe):
        seen.append((charge_pe, bins_pe))
        return clip(charge_pe, bins_pe)

    track_first_primitive.clip_negative_roundoff = record
    for radius in radii:
        seen.clear()
        began = perf_counter()
        first_builder.build_row(kernel, radius=radius, x=x, t=t, beta=1.0,
                                speed_m_per_ns=C_VACUUM_M_PER_NS, workers=workers)
        negative, excess, dark = 0.0, -np.inf, 0.0
        for charge, bins in seen:
            lit = charge > 0
            negative = min(negative, float((bins[lit] / charge[lit][:, None]).min()))
            total = np.maximum(bins, 0.0).sum(axis=-1)
            excess = max(excess, float((total[lit] / charge[lit] - 1).max()))
            dark = max(dark, float(total[~lit].max(initial=0.0)))
        print(f"rho {radius:6g} m: most negative bin {-negative / np.finfo(float).eps:9.3g} eps q, "
              f"sum of bins / charge - 1 {excess:9.2e}, dark cell {dark:9.2e} pe, {perf_counter() - began:.0f} s",
              flush=True)


def ge2(tables: Path, radii: list[float], workers: int) -> None:
    model = next((tables / "model").glob("*.npz"))
    with TemporaryDirectory(prefix="atlas-settings-") as output:
        arguments = ge2_builder._argument_parser().parse_args([
            "--model", str(model), "--pack", str(tables / "tables" / "ge2-pack"),
            "--cache", str(tables / "tables" / "rte-cache"), "--output", output])
        optics = ge2_builder.load_optics(arguments.pack, arguments.cache, arguments.model)
        build = ge2_builder._open_atlas(ge2_builder.AtlasBuildSettings.from_arguments(arguments),
                                        optics.bundle, optics.metadata)
        for rho in radii:
            point_response = build._point_response(rho, build.looks[0])
            cuts = ge2_builder.validation_cuts(rho, float(np.sqrt(build.radius_max_m ** 2 - rho ** 2)))

            def pieces(panel_m, step, order):
                edges = track_ge2_axial_edges(rho, build.radius_max_m, max_panel_m=panel_m, asinh_step=step)
                row = SegmentPrimitive.build(point_response, edges, build.omega, order=order,
                                             clock_ns_per_m=build.clock_ns_per_m)
                return row.segment(cuts[:, 0], cuts[:, 1], closest_time_ns=-rho * build.front_ns_per_m,
                                   coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M), len(edges) - 1

            exact, _ = pieces(*REFERENCE)
            charge = np.abs(exact[:, :1])
            for panel_m, step, order in PANELS:
                found, panels = pieces(panel_m, step, order)
                error = np.abs(found - exact) / charge
                print(f"rho {rho:6g} m, panels {panel_m:g} m, {step:g} rad, order {order:2d} ({panels:3d}): "
                      f"charge {error[:, 0].max():8.1e}, spectrum {error.max():8.1e}", flush=True)


def direct_charge(kernel, wavelength, rho: float, low: float, high: float, beta: float) -> np.ndarray:
    """Order-1 charge of the piece ``[low, high]`` (units of rho) at the looks of the builder's check."""
    local = beta_builder.scenario_kernel(kernel, rho, beta_builder.TEST_LOOKS)
    local.wavelength = wavelength
    length = (high - low) * rho
    source = beta_builder.uniform_segment(high * rho, length, beta, start_ns=0.0, end_ns=length / C_VACUUM_M_PER_NS)
    return beta_builder.first_scattering_charge_only(local, source).charge_pe


def spectral(tables: Path, radii: list[float], workers: int) -> None:
    kernel = first_builder.optical_kernel(next((tables / "model").glob("*.npz")), tables / "tables" / "first-entry")
    root = beta_builder.cone_root(kernel, 1.0)
    for rho in radii:
        for name, low, high in (("wide", -3.0, 6.0), ("at the cone point", root - 0.05, root + 0.05),
                                ("past the OM", -2.0, -0.5)):
            charge = {order: direct_charge(kernel, primary_spectral_quadrature(kernel.medium, kernel.detector, order=order),
                                           rho, low, high, 1.0) for order in (1, 2, 3, 4, 8)}
            print(f"rho {rho:6g} m, {name:18}: " + ", ".join(
                f"order {order} {np.max(np.abs(charge[order] / charge[8] - 1)):8.1e}" for order in (1, 2, 3, 4)), flush=True)


def span(tables: Path, radii: list[float], workers: int) -> None:
    kernel = first_builder.optical_kernel(next((tables / "model").glob("*.npz")), tables / "tables" / "first-entry")
    muon = tables / "tables" / "muon"
    base = TrackFirstAtlasStore(muon / "q1-atlas")
    model = FirstChargeBetaAtlas(muon / "first-beta" / "first-beta-charge.npz", base)
    rule = primary_spectral_quadrature(kernel.medium, kernel.detector)
    beta, looks = 0.9995, beta_builder.TEST_LOOKS
    root = beta_builder.cone_root(kernel, beta)
    for rho in radii:
        for width in (0.01, 0.02, 0.05, 0.1, 0.2):
            errors = []
            for centre in (root, root + 0.04, root - 0.3):
                low, high = centre - width / 2, centre + width / 2
                exact = direct_charge(kernel, rule, rho, low, high, beta)
                count = len(looks)
                found = model.query_charge_many(rho=np.full(count, rho), look=looks, lo=np.full(count, low * rho),
                                                hi=np.full(count, high * rho), beta=np.full(count, beta),
                                                enforce_span=False)
                bright = int(np.argmax(exact))
                errors.append(abs(found[bright] / exact[bright] - 1))
            print(f"rho {rho:6g} m, piece of {width:5g} rho: at the cone point {errors[0]:8.1e}, "
                  f"past it {errors[1]:8.1e}, before it {errors[2]:8.1e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("part", choices=("first", "ge2", "spectral", "span"))
    parser.add_argument("tables", type=Path)
    parser.add_argument("--radii", type=float, nargs="+", default=[5.0, 50.0])
    parser.add_argument("--workers", type=int, default=8)
    arguments = parser.parse_args()
    dict(first=first, ge2=ge2, spectral=spectral, span=span)[arguments.part](arguments.tables, arguments.radii, arguments.workers)


if __name__ == "__main__":
    main()
