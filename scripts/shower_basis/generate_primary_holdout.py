#!/usr/bin/env python3
"""Generate an independent, uncompressed primary-only G4 validation source.

Uses already installed Geant4 data, and fails rather than downloading data.
No transport cache is read or created. Geometry and all source arrays are saved
under the requested private output directory; existing sources are preserved.
"""
from __future__ import annotations

import paths  # inputs and outputs: scripts/shower_basis/paths.py
import argparse
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--energy', type=float, default=1000.)
    parser.add_argument('--seed', type=int, default=43)
    parser.add_argument('--position', type=float, nargs=3, default=(-120., -900., 330.))
    parser.add_argument('--direction', type=float, nargs=3, default=(.02, 1., .01))
    parser.add_argument('--output', type=Path,
                        default=paths.work('primary-universal-20261009/holdout'))
    args = parser.parse_args()
    if args.energy <= 0 or not np.isfinite(args.energy):
        parser.error('energy must be finite and positive')
    direction = np.asarray(args.direction, float)
    if not np.isfinite(direction).all() or np.linalg.norm(direction) <= 0:
        parser.error('finite nonzero direction required')
    direction /= np.linalg.norm(direction)
    target = args.output/f'muon{args.energy:g}-seed{args.seed}-primary.npz'
    if target.exists():
        parser.error(f'preserve existing source: {target}')
    import geant4_event
    import lighthit as lh
    model = paths.model()
    event = geant4_event.run([(13, args.energy, tuple(direction))], vertex_m=args.position, seed=args.seed)
    all_source = event.elements
    source = all_source.subset(all_source.uid == 0)
    if np.any(np.diff(source.start_ns) < 0):
        raise ValueError('primary chronology is not ordered')
    arrays = {name: getattr(source, name) for name in geant4_event.step_fields(source)}
    packages = {}
    for name in ('lighthit', 'lighthit-g4'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = 'distribution metadata unavailable'
    meta = dict(
        energy_GeV=args.energy, seed=args.seed, clusters=[1, 2, 3, 4, 5], pdg=13,
        position_m=list(args.position), direction=direction.tolist(),
        requested_direction=list(args.direction),
        model_fingerprint=model.fingerprint, purpose='independent holdout, no source fitting or transport',
        source_scope='original primary-only SpectralLightElements, UID 0',
        original_elements_all_particles=len(all_source), primary_elements=len(source),
        primary_chord_length_m=float(source.length_m.sum()),
        original_first_point_m=source.start_m[0].tolist(),
        original_last_point_m=(source.start_m[-1]+source.length_m[-1]*source.direction[-1]).tolist(),
        start_ns=float(source.start_ns[0]), end_ns=float(source.end_ns[-1]),
        beta_min=float(source.beta.min()), beta_max=float(source.beta.max()),
        generated_seconds=event.seconds,
        provenance=source.provenance, cone_model='spectral', packages=packages,
        original_secondary_arrays_saved=False,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    d = model.detector
    geometry_path = target.with_name(target.stem+'-detector.npz')
    np.savez_compressed(geometry_path, positions_m=d.positions_m,
                        orientations=d.orientations, effective_area_m2=d.effective_area_m2,
                        **{f'id_{key}': value for key, value in d.identifiers.items()})
    meta['detector_file'] = str(geometry_path)
    meta['detector_sha256'] = hashlib.sha256(geometry_path.read_bytes()).hexdigest()
    np.savez_compressed(target, **arrays, metadata=json.dumps(meta))
    meta['source_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    meta['source_file'] = str(target)
    target.with_suffix('.json').write_text(json.dumps(meta, indent=2))
    with np.load(target, allow_pickle=False) as saved:
        check = lh.SpectralLightElements(**{k: saved[k] for k in arrays}, cone_model='spectral')
        for key, value in arrays.items():
            np.testing.assert_array_equal(getattr(check, key), value)
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == '__main__':
    main()
