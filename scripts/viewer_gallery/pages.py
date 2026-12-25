"""Viewer pages of the book: the responses of eight Baikal-GVD clusters to six sources.

Method
------
1. Place :func:`lighthit.baikal_model` with ``CLUSTERS`` clusters on the tables
   of the same water and OM (``tools/tables/build_receiver_bundle.py``) and on a
   laser table that reaches the farthest OM.
2. For every event of ``events.py`` compute :meth:`lighthit.Detector.response`,
   all scattering orders at all OMs.
3. The flash: ``FLASH_PHOTONS`` isotropic photons at the vertex of the electron.
4. Write one offline viewer page per source and ``gallery.json`` with the
   charge, the active OMs, the wall time and the machine of every calculation.

Example (repository root)::

    PYTHONPATH=src python scripts/viewer_gallery/pages.py --bundle BUNDLE \
        --laser LASER_TABLE --events events --output docs/viewers --threads 30
"""
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import argparse
import json

import numpy as np

import lighthit as lh

from events import CLUSTERS

#: Photons of the flash and its wavelength (nm).
FLASH_PHOTONS = 1e15
FLASH_WAVELENGTH_NM = 450.0
LABELS = {"muon": "Muon, 1 TeV", "electron": "Electron, 1 TeV", "nue": "Electron neutrino CC, 1 TeV",
          "numu": "Muon neutrino CC, 1 TeV", "nutau": "Tau neutrino CC, 1 TeV", "laser": "Laser flash, 450 nm"}


def read_event(path: Path) -> tuple[SimpleNamespace, dict]:
    """Track rows and particle table of an event of ``events.py``, and its header."""
    with np.load(path) as data:
        return (SimpleNamespace(tracks=data["tracks"], particles=data["particles"]),
                json.loads(str(data["header"])))


def component_roots(components: list, count: int) -> list[dict]:
    """Primary particles of each component; primary ``k`` has the particle number ``k + 1``."""
    muons = {int(part.primary_uid) - 1 for part in components if part.kind == "muon"}
    return [dict(roots=[int(part.primary_uid) - 1] if part.kind == "muon"
                 else [k for k in range(count) if k not in muons]) for part in components]


def write_page(response, *, name: str, output: Path, seconds: float, **options) -> dict:
    """Write the page of one source and return its record for ``gallery.json``."""
    payload = lh.viewer_payload(response, event_id=name, label=LABELS[name],
                                detector_label="Baikal-GVD, eight clusters", **options)
    page = lh.write_event_viewer(payload, output / f"{name}.html", json_path=output / f"{name}.json")
    (output / f"{name}.json").unlink()      # the page embeds the same data
    return dict(charge_pe=float(response.charge_pe.sum()), active=int(response.active.sum()),
                seconds=seconds, bytes=page.stat().st_size)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--laser", type=Path)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int)
    parser.add_argument("--only", nargs="+", choices=sorted(LABELS), default=list(LABELS))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    detector = lh.Detector(lh.baikal_model(clusters=CLUSTERS), data=args.bundle, laser=args.laser, threads=args.threads)
    record_path = args.output / "gallery.json"
    records = json.loads(record_path.read_text()) if record_path.exists() else {}
    for name in args.only:
        if name == "laser":
            _, header = read_event(args.events / "electron.npz")
            source = lh.IsotropicFlash.monochromatic(header["vertex_m"], FLASH_PHOTONS, FLASH_WAVELENGTH_NM)
            options = {}
        else:
            event, header = read_event(args.events / f"{name}.npz")
            source = detector.components(event)
            options = dict(header=dict(header, parts=component_roots(source, len(header["particles"]))))
        began = perf_counter()
        response = detector.response(source)
        records[name] = write_page(response, name=name, output=args.output, source=source,
                                   seconds=perf_counter() - began, **options)
        record_path.write_text(json.dumps(records, indent=2) + "\n")
        print(name, records[name], flush=True)


if __name__ == "__main__":
    main()
