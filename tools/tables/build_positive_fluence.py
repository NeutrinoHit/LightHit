#!/usr/bin/env python3
"""Build spectral cone fluence and arrival-direction moments; preserve RTE caches.

Why
---
Estimate the coarse spatial fluence used to propose muon receivers.

Notation
--------
rho and z are cylindrical source coordinates. A cell has volume
pi times the difference of squared radial edges times its axial width.

Method
------
Read a serialized model or an existing proposal template. Draw paths with
``lighthit.muon.positive_fluence.photon_endpoints``, reweight each band by its
scattering albedo, and bin the cone-rotated endpoints using
``lighthit.muon.angular_preview.angular_histogram``. Normalize by the
sample count and cell volume and save ``preview-proposal.npz``. Report
weighted path mass against its analytic integral, the fraction in the map
and the sampling uncertainty. Changing the seed changes the finite-sample
histograms and their estimated uncertainties.
See the table builders README for reference-machine timings.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from lighthit.muon.positive_fluence import (
    PositiveFluenceAtlas, cell_fluence, cell_volumes_m3, endpoint_histogram, path_weights, photon_endpoints)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=3000000)
    parser.add_argument('--seed', type=int, default=71)
    parser.add_argument('--rho-bins', type=int, default=64)
    parser.add_argument('--z-bins', type=int, default=256)
    parser.add_argument('--extent-m', type=float, default=500.)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--template', type=Path, help='reuse axes and optical tables of this atlas')
    parser.add_argument('--model', type=Path, help='serialized model; no NTSim import is needed')
    parser.add_argument('--resume',action='store_true',help='reuse a complete output only when its inputs match')
    parser.add_argument('--scalar-only', action='store_true', help='omit arrival-direction moments')
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        parser.error('choose a new output path')
    if args.count < 100 or min(args.rho_bins, args.z_bins) < 8 or args.extent_m < 10:
        parser.error('invalid sampling/grid size')
    import numba
    from lighthit.muon.angular_preview import angular_histogram
    if numba.get_num_threads() != 1:
        parser.error('NUMBA_NUM_THREADS=1 required')
    if args.template is not None:
        template = PositiveFluenceAtlas.load(args.template)
        tables = {key: np.asarray(value) for key, value in template.metadata['tables'].items()}
        g = float(template.metadata['g'])
        fingerprint = template.metadata['model_fingerprint']
        rho, z, beta = template.rho_edges_m, template.z_edges_m, template.beta_nodes
    else:
        import lighthit as lh
        from lighthit.prompt import spectral_tables
        if args.model is not None:
            model=lh.load_model(args.model)
        else:
            import ntsim
            from ntsim.LightTransport import bgvd_model_from_ntsim
            model = bgvd_model_from_ntsim(ntsim.bgvd.Telescope(n_clusters=(1,2,3,4,5)), ntsim.bgvd.Water())
        tables = spectral_tables(model.kernel(lh.KernelConfig()))
        g, fingerprint = float(model.medium.g), model.fingerprint
        rho = np.r_[0., np.geomspace(.1, args.extent_m, args.rho_bins)]
        z = np.sinh(np.linspace(-np.arcsinh(args.extent_m), np.arcsinh(args.extent_m), args.z_bins+1))
        beta = np.array([.735, .745, .76, .8, .9, .97, 1.])
    if args.output.exists():
        old=PositiveFluenceAtlas.load(args.output)
        expected_angular=not args.scalar_only
        if (old.metadata['count_per_order']!=args.count or old.metadata['seed']!=args.seed
                or old.metadata['model_fingerprint']!=fingerprint or old.metadata['g']!=g
                or (old.angular_moments is not None)!=expected_angular
                or not all(np.array_equal(a,b) for a,b in [(old.rho_edges_m,rho),(old.z_edges_m,z),(old.beta_nodes,beta)])
                or any(not np.array_equal(np.asarray(old.metadata['tables'][key]),value) for key,value in tables.items())):
            raise ValueError('completed preview has different inputs')
        print('REUSED',args.output,flush=True)
        return
    volume = cell_volumes_m3(rho, z)
    density = np.zeros((len(beta), 2, len(rho)-1, len(z)-1))
    sigma = np.zeros_like(density)
    angular = None if args.scalar_only else np.zeros(density.shape+(10,))
    rows = []
    # Compile before timing sampling and binning.
    sample, _, _ = photon_endpoints(count=4, order=1, seed=0, g=g)
    endpoint_histogram(xyz=sample, weights=np.ones(4), cone_cos=.75, scale=1., rho_edges=rho, z_edges=z)
    began, cpu = perf_counter(), process_time()
    for kind, order in enumerate((1, 2)):
        xyz, n, directions = photon_endpoints(count=args.count, order=order, seed=args.seed+kind, g=g)
        for lam in range(len(tables['wavelength_nm'])):
            mut = tables['mut'][lam]
            p = tables['mus'][lam]/mut
            weights = path_weights(n, order=order, albedo=p, extinction_per_m=mut)
            for ib, b in enumerate(beta):
                cosine = 1/(b*tables['phase_index'][lam])
                if cosine >= 1:
                    continue
                spectral = tables['s0w'][lam]*(1-cosine*cosine)
                if angular is None:
                    hist, squares = endpoint_histogram(xyz=xyz, weights=weights, cone_cos=cosine, scale=1/mut,
                                                       rho_edges=rho, z_edges=z)
                else:
                    moments, squares = angular_histogram(xyz=xyz, directions=directions, weights=weights,
                                                         cone_cos=cosine, scale=1/mut, rho_edges=rho, z_edges=z)
                    hist = moments[..., 0]
                    angular[ib, kind] += spectral*moments/(args.count*volume[..., None])
                fluence, spread = cell_fluence(hist, squares, count=args.count, volumes_m3=volume, light=spectral)
                density[ib, kind] += fluence
                # Sum per-wavelength SDs: does not assume reweighted samples independent.
                sigma[ib, kind] += spread
                exact = p/mut if order == 1 else p*p/tables['mua'][lam]
                rows.append(dict(order=order, wavelength_nm=float(tables['wavelength_nm'][lam]),
                                 beta=float(b), mass_mc=float(weights.mean()), mass_exact=float(exact),
                                 in_map_fraction=float(hist.sum()/weights.sum())))
            print('ORDER', order, 'LAMBDA', tables['wavelength_nm'][lam],
                  'elapsed', perf_counter()-began, flush=True)
    metadata = dict(kind='positive-spectral-cone-histogram-v2' if angular is not None else 'positive-spectral-cone-histogram-v1', count_per_order=args.count,
                    seed=args.seed, g=g, proposal_p=.5, model_fingerprint=fingerprint,
                    tables={key: value.tolist() for key, value in tables.items()},
                    units='m^-2 per source coefficient0; multiply receiver area and acceptance',
                    coefficient_contract='coefficient2=-coefficient0/beta^2',
                    error_scope='sampling SD envelope only; no interpolation, beta or grouping error bound',
                    zero_cells_are_not_certified=True, inactivity_certified=False,
                    wall_seconds=perf_counter()-began, cpu_seconds=process_time()-cpu,
                    checks=rows)
    metadata['angular_moments'] = None if angular is None else '1 x z xx xz zz xxx xxz xzz zzz; meridian frame; mirror-symmetric'
    atlas = PositiveFluenceAtlas(rho_edges_m=rho, z_edges_m=z, beta_nodes=beta, density=density, sigma=sigma,
                                 metadata=metadata, angular_moments=angular)
    from tempfile import TemporaryDirectory
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='fluence-',dir=args.output.parent) as directory:
        temporary=Path(directory)/'atlas.npz'
        atlas.save(temporary)
        temporary.replace(args.output)
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    print(json.dumps({key: metadata[key] for key in ['wall_seconds','cpu_seconds','count_per_order']}, indent=2))


if __name__ == '__main__':
    main()
