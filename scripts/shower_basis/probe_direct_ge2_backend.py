"""Direct multiple scattering on exactly the intervals requested by two muons.

NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/shower_basis/probe_direct_ge2_backend.py INPUTS

INPUTS holds bundle-muon-1TeV.pkl and g4-muon-300GeV.pkl (trusted event
inputs as in check_primary_bounds.py, with rows and particles for Geant4).
LIGHTHIT_DATA selects the glass bundle. Only aggregate diagnostics are
written. The reference doubles the order of the fixed rule, on the same
RTE pack. The relative error is sum |S-Sref| / sum |Sref| over all
intervals and frequencies. Each rule is warmed on the first interval.
"""
from __future__ import annotations

import logging
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from check_primary_bounds import stored_muon
from harness.context import Context
import lighthit as lh
from lighthit.muon.filon_ge2 import RULE, TrackIntegral, gauss_points
from lighthit.muon.primary_polyline import fit_primary_polyline
from lighthit.muon.universal_primary import DirectGe2, LIMITS
from lighthit.streamed import particle_ancestry

log = logging.getLogger(__name__)


def gauss_spectra(direct, queries, *, order, backend):
    """Apply the reference point contraction on the same panels as the direct rule."""
    from lighthit.muon.track_ge2_primitive import cone_point_evaluator
    kernel = direct.kernel
    wave = kernel.wavelength
    bundle = direct.bundle
    omega = bundle["omega"]
    spectra = []
    for piece in queries:
        sample = kernel.medium.sample(wave.wavelength_nm)
        evaluate = cone_point_evaluator(
            bundle, impact_m=piece.rho_m, look=piece.look, beta=piece.beta,
            alpha=kernel.acceptance()["alpha"], wavelength_nm=wave.wavelength_nm,
            wavelength_weight_nm=wave.weight_nm, phase_index=sample["phase_index"],
            efficiency=kernel.detector.spectral_weight(wave.wavelength_nm),
            effective_area_m2=float(kernel.detector.effective_area_m2[0]), backend=backend)
        points = gauss_points(piece.low_m, piece.high_m, order)
        values = evaluate(points.u_m)
        phase = np.exp(-1j * points.u_m[:, None] * piece.clock_ns_per_m * omega)
        integral = (points.weights_m[:, None] * values * phase).sum(0)
        spectra.append(integral * piece.density * np.exp(1j * piece.closest_ns * omega))
    return np.stack(spectra)


def compare(route, queries):
    """Wall time in seconds after loading and warming, and complex spectral error."""
    if not queries:
        log.info("No direct intervals")
        return
    direct = DirectGe2(route.kernel, route.data.ge2_pack, quadrature="filon")
    folded = DirectGe2(route.kernel, route.data.ge2_pack, quadrature="filon", folded=route.data.ge2_band_fold)
    direct.many(queries[:1])
    reference = None
    for backend in ("fused-looks", "generic"):
        for order in (2 * RULE.fixed_order, RULE.fixed_order, None):
            gauss_spectra(direct, queries[:1], order=order, backend=backend)
            start = perf_counter()
            spectra = gauss_spectra(direct, queries, order=order, backend=backend)
            seconds = perf_counter() - start
            if reference is None:
                reference = spectra
            log.info("%s %s %.4g %.4g s", backend, order or "adaptive",
                     abs(spectra - reference).sum() / abs(reference).sum(), seconds)
    for name, method in (("Filon", direct), ("Filon folded", folded)):
        method.many(queries[:1])
        start = perf_counter()
        spectra = method.many(queries)
        seconds = perf_counter() - start
        log.info("%s %.4g %.4g s", name, abs(spectra - reference).sum() / abs(reference).sum(), seconds)
        work = method.timings["full_batch_work"]
        if "filon_queries" in work:
            log.info("Filon %d Gauss %d", work["filon_queries"], work["gauss_queries"])


def measure(route, source, ancestry, *, uid):
    """Capture all time guards and unsupported spectra, counting charge-only calls separately."""
    kernel = route.kernel
    phases = kernel.medium.phase_index
    pieces = fit_primary_polyline(source.subset(source.uid == uid), phase_indices=phases).elements
    defect = abs(-pieces.coefficient2 * pieces.beta**2 / pieces.coefficient0 - 1)
    angles = np.arccos(np.clip(1 / (pieces.beta[:, None] * phases), -1, 1))
    shift = abs(angles - np.arccos(1 / phases)).max(axis=1)
    log.info("%d chords, largest coefficient defect %.3g, cone and beta cuts reject %d and %d",
             len(pieces), defect.max(), (shift > LIMITS.cone_rad).sum(), (abs(pieces.beta - 1) > LIMITS.beta_gap).sum())
    queries = []
    many = DirectGe2.many

    def record(direct, batch):
        queries.extend(q if isinstance(q, TrackIntegral) else TrackIntegral(*q) for q in batch)
        return many(direct, batch)

    with patch.object(DirectGe2, "many", record):
        result = route(source, ancestry, primary_uid=uid)
    counts = [batch["primary"] for batch in result.metadata["batches"]]
    log.info("%d direct charge and %d spectral intervals, largest omitted bound %.3g pe",
             sum(c["ge2_direct_charge_pairs"] for c in counts), len(queries),
             max(max(c["q1_omitted_bound_pe"]) for c in counts))
    compare(route, queries)


def main(folder: Path) -> None:
    """Run the stored and Geant4 muons with their own primary identifiers."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    log.info("muon-1TeV")
    measure(*stored_muon(folder / "bundle-muon-1TeV.pkl"), uid=0)
    log.info("muon-300GeV")
    with (folder / "g4-muon-300GeV.pkl").open("rb") as stream:
        event = pickle.load(stream)
    steps = replace(lh.G4Shower.from_rows(event["rows"]).elements, cone_model="spectral", direction_kappa=None)
    ancestry = particle_ancestry(event["particles"], steps.uid, 1)
    selected = ancestry["element_family"] >= 0
    measure(lh.MuonTransport(Context().kernel()), steps.subset(selected),
            dict(ancestry, element_family=ancestry["element_family"][selected]), uid=1)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
