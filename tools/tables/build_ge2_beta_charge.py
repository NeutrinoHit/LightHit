#!/usr/bin/env python3
"""Two signed omega-zero beta modes on an existing universal radial atlas.

The existing directional RTE and optical provider are the only build inputs.
Synthetic held-out beta/interval checks precede event evaluation.

Why
---
Reuse the stationary order >=2 radial atlas at speeds near beta=1.

Notation
--------
The two signed modes multiply powers of the change in inverse
speed, with beta the particle speed divided by the speed of light.

Method
------
Read the serialized model, directional cache, RTE pack and base atlas.
Integrate the changes in source yield and cone angle with
``lighthit.muon.ge2_beta_response.cone_beta_quadratic`` and use the base
atlas panel boundaries. Store the stationary coefficients and prefixes in
``beta-charge.npz``. The report compares segment charges with direct
source integration at held-out impact radii, speeds and cuts.
See the table builders README for reference-machine timings.
"""
import argparse,json,hashlib
from pathlib import Path
from time import perf_counter,process_time
import numpy as np
from _atomic import savez
from numpy.polynomial.legendre import leggauss


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',type=Path,required=True)
    p.add_argument('--pack',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--beta-min',type=float,default=.99)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path)
    p.add_argument('--check-radii',type=float,nargs='+',default=[3.5,14.,40.,80.,200.,290.])
    p.add_argument('--check-betas',type=float,nargs='+',default=[1.,.9999,.999,.9975,.995,.9925,.99,.98,.95])
    p.add_argument('--check-cuts',type=int,nargs='+',choices=range(5),default=list(range(5)))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    import numba
    from build_track_ge2_atlas import load_optics
    from lighthit.muon.ge2_beta_response import cone_beta_quadratic
    from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
    from lighthit.muon.track_ge2_primitive import (cone_point_evaluator,
        orientation_basis_looks,build_track_ge2_orientation_row)
    from lighthit.muon.ge2_charge_beta_atlas import Ge2ChargeBetaAtlas,ge2_beta_payload
    if numba.get_num_threads()!=1:
        p.error('one Numba thread required')
    prepared = load_optics(args.pack, args.cache, args.model)
    kernel, bundle, optics = prepared.kernel, prepared.bundle, prepared.metadata
    if not np.isfinite(args.beta_min) or not 0<args.beta_min<=1 or args.beta_min*np.min(optics['phase_index'])<=1:
        p.error('beta-min must stay above all spectral Cherenkov thresholds and at most1')
    bundle=dict(bundle,omega=bundle['omega'][:1],coefficients=bundle['coefficients'][...,:1])
    base=DiskTrackGe2Atlas(args.base)
    base.validate_kernel(kernel)
    digest=hashlib.sha256((args.base/'manifest.json').read_bytes()).hexdigest()
    harmonics=cone_beta_quadratic(optics['wavelength_nm'],optics['phase_index'],bundle['degree'],args.beta_min)
    cone_digest=hashlib.sha256(np.ascontiguousarray(harmonics).tobytes()).hexdigest()
    looks=orientation_basis_looks()
    common={k:optics[k] for k in ('alpha','wavelength_nm','wavelength_weight_nm','phase_index','efficiency','effective_area_m2')}
    begin,cpu=perf_counter(),process_time()
    coefficients=[[],[]]
    prefix=[[],[]]
    timings=[]
    (args.output/'rows').mkdir(exist_ok=True)
    for i,(rho,base_row) in enumerate(zip(base.impact_nodes_m,base.charge_rows)):
        path=args.output/f'rows/{i:03d}.npz'
        if path.exists():
            with np.load(path) as data:
                if str(data['base_manifest_sha256'])!=digest:
                    raise ValueError('resume base differs')
                if 'cone_modes_sha256' not in data or str(data['cone_modes_sha256'])!=cone_digest:
                    raise ValueError('resume cone approximation differs; choose a new output directory')
                for mode in range(2):
                    coefficients[mode].append(data['coefficients'][mode].copy())
                    prefix[mode].append(data['prefix'][mode].copy())
                timings.append(float(data['cpu_seconds']))
            continue
        row_cpu,row_wall=process_time(),perf_counter()
        cc=[]
        pp=[]
        for mode in [1,2]:
            evaluator=cone_point_evaluator(bundle,impact_m=float(rho),look=looks,
                source_harmonics=harmonics[mode],backend='fused-looks',**common)
            row=build_track_ge2_orientation_row(evaluator,base_row.edges_m,np.array([0.]),
                order=base_row.integrated_coefficients.shape[1]-1)
            norm=base.manifest['rows'][i]['normalization']
            cc.append(row.integrated_coefficients.real/norm)
            pp.append(row.prefix.real/norm)
        elapsed=process_time()-row_cpu
        timings.append(elapsed)
        savez(path,coefficients=np.array(cc),prefix=np.array(pp),base_manifest_sha256=digest,
              cone_modes_sha256=cone_digest,cpu_seconds=elapsed)
        for mode in range(2):
            coefficients[mode].append(cc[mode])
            prefix[mode].append(pp[mode])
        print('ROW',json.dumps(dict(index=i,rho_m=float(rho),cpu_s=elapsed,wall_s=perf_counter()-row_wall)),flush=True)
    metadata=dict(optics_fingerprint=optics['optics_fingerprint'],base_manifest_sha256=digest,beta_min=args.beta_min,
        parameter='delta=1/beta-1',polynomial_order=2,cone_approximation='quadratic exact-cone interpolation',
        cone_delta_nodes=[0.,(1/args.beta_min-1)/2,1/args.beta_min-1],charge_only=True,scattering_order='>=2',event_input=False,
        cone_modes_sha256=cone_digest,
        source_degree=int(bundle['degree']),wavelength_nodes=len(optics['wavelength_nm']),
        threshold_crossings_supported=False,source_clock_used=False,error_certified=False,
        interpolation='signed modes normalized by frozen base amplitude; same scaled quadratic radial interpolation')
    payload=ge2_beta_payload(base,coefficients=coefficients,prefix=prefix,metadata=metadata)
    path=args.output/'beta-charge.npz'
    savez(path,**payload)
    model=Ge2ChargeBetaAtlas(path,base,require_validated=False)
    # Independent quadrature at radii not used to build correction rows.
    test_looks=np.array([[0.,0.,1.],[.6,0.,.8],[-.5,np.sqrt(.5),.5]])
    gx,gw=leggauss(14)
    scale=2*np.pi/137.035999084*1e9
    details=[]
    validation_betas=sorted(set(args.check_betas+[args.beta_min]),reverse=True)
    metadata['synthetic_validation_domain']=dict(radii_m=args.check_radii,betas=validation_betas,cuts=args.check_cuts)
    for rho in args.check_radii:
        reach=np.sqrt(300**2-rho*rho)
        cuts=np.array([[reach,-reach],[rho,-rho],[1.5*rho,.5*rho],[1.1*rho,.9*rho],[-.5*rho,-1.5*rho]])
        cuts=np.clip(cuts,-reach,reach)
        for beta in validation_betas:
            exact=cone_point_evaluator(bundle,impact_m=rho,look=test_looks,beta=beta,backend='fused-looks',**common)
            delta=1/beta-1
            response=cone_point_evaluator(bundle,impact_m=rho,look=test_looks,source_harmonics=harmonics[0]+delta*harmonics[1]+delta**2*harmonics[2],backend='fused-looks',**common)
            for cut,(a,b) in enumerate(cuts):
                if cut not in args.check_cuts:
                    continue
                if a<=b:
                    continue
                edges=np.linspace(b,a,max(1,int(np.ceil((a-b)/2)))+1)
                half=np.diff(edges)/2
                u=(edges[:-1,None]+half[:,None]*(gx+1)).ravel()
                weights=(half[:,None]*gw).ravel()*scale
                qref=np.einsum('p,lpf->l',weights,exact(u)).real
                qt=np.einsum('p,lpf->l',weights,response(u)).real
                qa=(model.segment_charge_many(np.full(3,rho),test_looks,np.full(3,a),np.full(3,b),np.full(3,beta),coefficient0_per_m=scale)
                    if beta>=args.beta_min else np.full(3,np.nan))
                for look in range(3):
                    floor=max(abs(qref[look]),1e-5)
                    details.append(dict(rho_m=rho,beta=beta,cut=cut,look=look,reference_pe=float(qref[look]),
                        cone_scaled_error=float(abs(qt[look]-qref[look])/floor),
                        atlas_scaled_error=None if beta<args.beta_min else float(abs(qa[look]-qref[look])/floor)))
            print('VALIDATION',json.dumps(dict(rho_m=rho,beta=beta)),flush=True)
    summary=[]
    for beta in validation_betas:
        rows=[r for r in details if r['beta']==beta]
        summary.append(dict(beta=beta,max_cone_scaled_error=max(r['cone_scaled_error'] for r in rows),
            max_atlas_scaled_error=None if beta<args.beta_min else max(r['atlas_scaled_error'] for r in rows)))
    passed=max(r['max_cone_scaled_error'] for r in summary if r['beta']>=args.beta_min)<=.002
    passed &= max(r['max_atlas_scaled_error'] for r in summary if r['beta']>=args.beta_min)<=.01
    metadata['synthetic_validation_passed']=bool(passed)
    payload['metadata']=json.dumps(metadata)
    savez(path,**payload)
    report=dict(metadata=metadata,summary=summary,details=details,build_cpu_seconds=sum(timings),
        elapsed_seconds=perf_counter()-begin,process_cpu_seconds=process_time()-cpu,
        disk_bytes=path.stat().st_size,resident_bytes=model.resident_bytes)
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print('SUMMARY',json.dumps({k:v for k,v in report.items() if k!='details'}),flush=True)


if __name__=='__main__':
    main()
