"""Build the complete receiver bundle and use it for charged particles and a flash.

Pass --bundle-e2e to run this test. The smaller grids exercise the file and
physics checks at their usual tolerances. They do not establish convergence.
"""
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

import numba
import numpy as np
import pytest

import lighthit as lh
from lighthit.event import SourceComponent
from lighthit.examples import synthetic

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "tools/tables"
WORKERS = 6  # Each builder worker runs a single numerical thread.
IMPACT_M = 10.0  # The central track crosses the array at the radius of the time check.
NOISE_PE = 1e-12  # Allow roundoff twelve decimal places below one photoelectron.


def _model(path):
    """Place two pairs of down-looking OMs on opposite sides of the track."""
    from synthetic_gvd_model import synthetic_response

    water = synthetic.synthetic_medium_model()
    response = synthetic_response(water)
    angular, spectral = response.functions()
    array = synthetic.baikal_like_detector(strings=2, modules=2, string_radius_m=IMPACT_M)
    array = replace(array, angular_acceptance=angular, spectral_efficiency=spectral)
    return lh.BGVDModel(medium=water, detector=array, dataset="synthetic",
                        fingerprint="", om_response=response).save(path)


def _reduce(monkeypatch, recipe):
    """Reduce the work of the recipe while keeping the frequency grid read by both routes."""
    settings = dict(
        # About three rows per e-fold resolve both radial grids. Four extra
        # intervals cover the extension to the far end of the primary track.
        GRID_LOG_STEP=0.32, PRIMARY_EXTENSION_INTERVALS=4,
        # Use a quarter of the angular intervals and a quarter of the path
        # grid. Its 128 intervals divide evenly into the 64 time intervals.
        FIRST_ENTRY_OPTIONS=("--hit-nodes", 9, "--miss-nodes", 25, "--path-grid-nodes", 129),
        PATH_NODES=32,  # Use one eighth of the path integration rule.
        # Keep four wavelengths and fold onto the first three.
        BANK_BANDS=4, FOLD_BANDS=(0, 1, 2),
        # Use half the scattering degree for the route and three quarters
        # for the stationary reference. The angular pairs cover both.
        BANK_DEGREE=8, POINT_BANK_DEGREE=12, RADIAL_NODES=32,
        # A third of the wavenumber range and 64 radial samples suffice for
        # the nearby OMs. The vertex has two radial nodes per angular pair.
        BANK_OPTIONS=("--scattering-degree", 16, "--angular-pairs", 16, "--k-max", 4, "--radii", 64),
        # Use the smallest proposal grid and about thirty paths per cell.
        # Two Gauss nodes per axis integrate cubics in the cell coordinates.
        PREVIEW_COUNT=2000, PREVIEW_RHO_BINS=8, PREVIEW_Z_BINS=8, PREVIEW_SPATIAL_ORDER=2,
        # Keep the near, array and far rows of the charge check. The far row
        # extends the geometry past the longest segments of the cubature.
        PRIMARY_RADII=[4, IMPACT_M, 180], FIRST_BETA_OPTIONS=("--check-radii", 4, IMPACT_M, 180),
        # Half the usual cell counts still resolve the charge and time checks.
        PRIMARY_CELLS=48, TIME_CELLS=96,
        # Bracket the held-out radius within one percent and add a row ten percent above it.
        TIME_RADII=[9.9, 10.1, 11], TIME_CHECK_RADII=[IMPACT_M],
        # One pass tests interpolation near 14 m and leaves a wide interval
        # containing 40 m for the direct fallback. Six Gauss nodes per panel
        # keep the close pair within the charge tolerance.
        GE2_ATLAS_OPTIONS=("--nodes", 9, IMPACT_M, 13.9, 14.1, 50, "--passes", 1, "--order", 6),
        GE2_BETA_OPTIONS=("--check-radii", 14, 40),
    )
    for name, value in settings.items():
        monkeypatch.setattr(recipe, name, value)


def _sources():
    """The short shower illuminates the lower OMs and the muon crosses both levels."""
    # At 10 m impact the cone meets the lower OMs about 11 m above emission.
    # Two metre-long steps around z = -19 m span this point. Tilt the second
    # branch by a transverse slope of 0.1 to split the two cones.
    tracks = [lh.CherenkovTrack.centered([0, 0, -19], direction, 2, cone_model="spectral")
              for direction in ([0, 0, 1], [0, 0.1, 1])]
    yield lh.SpectralLightElements.joined(*(track.to_elements(step_m=1) for track in tracks))

    # The 50 m track extends beyond both cone points. Five equal steps
    # share the primary identifier and there are no daughter families.
    track = lh.CherenkovTrack.centered([0, 0, 0], [0, 0, 1], 50, cone_model="spectral")
    muon = track.to_elements(step_m=10)
    ancestry = dict(element_family=muon.uid, uid=[], pdgid=[], creator=[], energy_GeV=[])
    yield SourceComponent("muon", muon, ancestry=ancestry, primary_uid=int(muon.uid[0]))


def _check_response(response, count):
    """Check each order separately so that cancellation cannot hide a bad charge."""
    charges = response.charge_components_pe
    assert charges.shape == (count, 3)  # Direct, single and multiple scattering contribute.
    for values in (charges, response.charge_pe, response.components_pe, response.time_origin_ns, response.bins_pe):
        assert np.isfinite(values).all()
    assert (charges >= -NOISE_PE).all()
    assert (charges.sum(axis=0) > 0).all()
    assert response.bins_pe.sum() > 0
    assert response.active.any()


def test_bundle_end_to_end(request, tmp_path, monkeypatch):
    """Build every stage and read the published tables through the public detector."""
    if not request.config.getoption("--bundle-e2e"):
        pytest.skip("pass --bundle-e2e to build the receiver tables")
    previous = numba.get_num_threads()
    request.addfinalizer(lambda: numba.set_num_threads(previous))
    numba.set_num_threads(1)
    for variable in ("VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(variable, "1")
    for variable in ("LIGHTHIT_DATA", "LIGHTHIT_SHOWER_DATA", "LIGHTHIT_MUON_DATA", "LIGHTHIT_LASER_DATA"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.syspath_prepend(str(SCRIPTS))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/viewer_gallery"))
    import build_receiver_bundle as recipe

    model = _model(tmp_path / "model.npz")
    root = tmp_path / "bundle"
    _reduce(monkeypatch, recipe)
    stages = recipe.preparation(model, root, jobs=WORKERS)
    recipe._prepare_bundle(root, model, stages)
    recipe.check(root)
    record = json.loads((root / ".prepare/build.json").read_text())
    assert list(record["completed"]) == [stage.name for stage in stages]
    beta = json.loads((root / "tables/muon/ge2-beta/report.json").read_text())
    assert beta["metadata"]["radii_outside_base_check_m"] == [40]  # Only the wide interval needs fallback.

    detector = lh.Detector.open(root, threads=1)
    for source in _sources():
        direct = detector.direct(source)
        assert np.isfinite(direct.time_origin_ns).all()
        assert np.isfinite(direct.bins_pe).all()
        assert np.isfinite(direct.charge_pe).all()
        assert (direct.charge_pe >= 0).all() and direct.charge_pe.sum() > 0
        full = detector.response(source)
        _check_response(full, detector.n_oms)
        assert (full.charge_pe >= direct.charge_pe).all()

    laser = tmp_path / "laser"
    # Use the peak efficiency wavelength. With 160 intervals up to 1.2 rad/ns
    # the Fourier period is 838 ns and covers the 800 ns readout.
    subprocess.run([sys.executable, SCRIPTS / "build_glass_laser.py", "--model", root / "model/bgvd-model.npz",
                    "--settings", root / "tables/shower-data.json", "--output", laser,
                    "--jobs", str(WORKERS), "--frequencies", "161",
                    "--wavelength", str(synthetic.FLASH_WAVELENGTH_NM)], check=True,
                   env=dict(os.environ, NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))
    flash = lh.IsotropicFlash.monochromatic([0, 0, 0], synthetic.FLASH_PHOTONS, synthetic.FLASH_WAVELENGTH_NM)
    _check_response(lh.Detector.open(root, laser=laser).response(flash), detector.n_oms)
