"""Record the centroid-stencil basis of a small synthetic shower, the reference of tests/test_axial_slices.py.

The golden events compile the axial-slice basis with the stencil on the axis;
the centroid stencil (``stencil_center="centroid"``) and the common geometry
of the spectral bands (``geometry_reference``) are compiled only by the
spectral route. This script writes their channels for four settings, so that a
rewrite of the compiler can be checked bit for bit against the code that was
in use when the reference was recorded.

The reference in tests/data/centroid_stencil_reference.npz was recorded at
commit f297e98, where the compiler was ``lighthit._shower_basis``:

    PYTHONPATH=src python scripts/shower_basis/record_centroid_reference.py \\
        --module lighthit._shower_basis tests/data/centroid_stencil_reference.npz

Usage (any later commit)::

    PYTHONPATH=src python scripts/shower_basis/record_centroid_reference.py out.npz
"""
from __future__ import annotations

import argparse
import importlib
from dataclasses import replace

import numpy as np

import lighthit as lh
from lighthit.axial_source import AxisFrame

#: Settings of the recorded compilations; every one has the centroid stencil.
CASES = {
    "linear-thin": dict(axial_order=1, time_deposit="linear", stencil_threshold_m=0.03),
    "cubic-all-wide": dict(axial_order=3, time_deposit="nearest", stencil_threshold_m=0.0),
    "cubic-time": dict(axial_order=3, time_deposit="cubic", stencil_threshold_m=0.03),
    "reference-clock": dict(axial_order=3, time_deposit="cubic", stencil_threshold_m=0.03,
                            reference=True, axial_clock_ns_per_m=1 / 0.299792458),
}


def shower_fields() -> tuple:
    """The two yield fields of a 60-element, 1.5 m Gaussian shower and the frame of the first."""
    source = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [.1, .2, .97], 0.),
                                         charged_track_length_m=1.5, elements=60, seed=11).elements
    first, second = source.field(0), source.field(2)
    return first, second, AxisFrame.of(first)


def record(module_name: str) -> dict:
    """Channels, points and reference times of every case in :data:`CASES`."""
    compile_axial_slices = importlib.import_module(module_name).compile_axial_slices
    first, second, frame = shower_fields()
    out = {}
    for name, case in CASES.items():
        options = dict(case)
        fields = [first, second]
        if options.pop("reference", False):
            # the second field loses its first ten rows: a band below threshold there
            keep = np.arange(len(second)) >= 10
            fields = [first, replace(second, **{key: getattr(second, key)[keep] for key in (
                "start_m", "direction", "length_m", "photons", "cone_cosine", "start_ns",
                "end_ns", "row_index", "uid")})]
            options["geometry_reference"] = first
        sources = compile_axial_slices(fields, 3, np.array([0., 1.1]), azimuthal_degree=1,
                                       cell_m=.5, stencil_center="centroid", frame=frame,
                                       time_step_ns=.05, **options)
        # the second field differs from the first only with a geometry reference
        for f, source in enumerate(sources if "geometry_reference" in options else sources[:1]):
            out[f"{name}/{f}/channels"] = source.channels
            out[f"{name}/{f}/points_m"] = source.points_m()
            out[f"{name}/{f}/reference_ns"] = np.array(source.reference_ns)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("--module", default="lighthit.axial_slices",
                        help="module that holds compile_axial_slices")
    arguments = parser.parse_args()
    np.savez_compressed(arguments.output, **record(arguments.module))


if __name__ == "__main__":
    main()
