#!/usr/bin/env python3
"""Build event-independent beta=1 >=2 finite-track optical response rows.

The optical input is a serialized model or an installed optical provider,
together with existing directional RTE splines. The segment geometry uses
a generic straight source and test receivers. Saved events are unnecessary.

Why
---
Integrate multiple-scattering spectra along a finite straight track.

Notation
--------
rho is impact radius and omega is angular frequency. The source clock
for beta=1 advances by the inverse vacuum light speed per metre.

Method
------
Read the directional cache and a matching RTE pack. Integrate cone
response on axial panels with
``lighthit.muon.track_ge2_primitive.build_track_ge2_orientation_row``. Store
frequency and stationary rows in the GE2 atlas with their manifest. Test
charge and reconstructed time bins at geometric radial midpoints against
finer direct quadrature, and add nodes where front or charge accuracy fails.
See the table builders README for reference-machine timings.
"""
import argparse,json,hashlib
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter,process_time,thread_time
from typing import TYPE_CHECKING, NamedTuple
import numpy as np
from lighthit.constants import C_VACUUM_M_PER_NS
from _atomic import savez
from numpy.polynomial.legendre import leggauss

if TYPE_CHECKING:
    from lighthit import TransportKernel


class PreparedOptics(NamedTuple):
    """Model kernel, matching directional coefficients, and their optical contract."""

    kernel: "TransportKernel"
    bundle: dict
    metadata: dict


def load_optics(
    pack: Path, cache: Path, model_path: Path | None = None, *, frequency_nodes: int = 65,
) -> PreparedOptics:
    """Pair the model's optics with a directional bank on its recorded grid.

    Parameters
    ----------
    pack, cache : pathlib.Path
        Packed GE2 tensors and the directional files that define their bands.
    model_path : pathlib.Path, optional
        Serialized optical model. If omitted, use the installed optical provider.
    frequency_nodes : int
        Select the matching frequency axis. The stationary pack uses one node;
        the time-dependent pack uses the full frequency axis.

    Returns
    -------
    PreparedOptics
        Single-receiver kernel, the pack entry it can evaluate, and a contract
        containing the verified optical coefficients and radial window.
    """
    import lighthit as lh
    from lighthit.ge2_kernel_store import Ge2KernelStore
    from lighthit.muon.track_ge2_atlas import track_ge2_optics_metadata
    config=lh.KernelConfig(omega_per_ns=np.linspace(0,1.2,frequency_nodes),cache_policy='require')
    if model_path is not None:
        kernel=lh.load_model(model_path).kernel(config)
    else:
        from bgvd_model.BaikalWater import BaikalWater
        from bgvd_model import OpticalModule
        water=BaikalWater()
        parameters=np.asarray(OpticalModule.angular_parameters,float)
        medium=lh.SpectralMedium(np.asarray(water.wavelength),np.asarray(water.absorption_inv_length),
            np.asarray(water.scattering_inv_length),np.asarray(water.phase_refraction_index),
            np.asarray(water.group_refraction_index),g=.9,provenance='installed optical provider only')
        def angular(x):
            return np.maximum(sum(parameters[k]*(-np.asarray(x))**k for k in range(len(parameters))),0.)
        def efficiency(w):
            return OpticalModule.efficiency(w)*OpticalModule.transmission_gel_glass(w)
        detector=lh.DetectorArray(np.zeros((1,3)),np.array([[0.,0.,1.]]),np.pi*OpticalModule.radius**2,angular,efficiency)
        kernel=lh.TransportKernel(medium,detector,config)
    store=Ge2KernelStore.load(pack)
    key,bundle=next((key,b) for key,b in store.bundles.items() if len(b['omega'])==frequency_nodes)
    if bundle.get('receiver_contract'):
        from dataclasses import replace
        from lighthit.receiver import SphereSurface
        from lighthit.receiver_vertex import ReceiverVertexConfig
        with np.load(cache/f'directional-{key[0][0]}.npz',allow_pickle=False) as z:
            m=json.loads(str(z['metadata']))
            radii=z['radii_m'].copy()
        boundary=m['receiver_contract']
        settings=m['settings']
        if model_path is not None:
            surface=kernel.detector.receiver_surface
            if not isinstance(surface,SphereSurface) or not np.allclose(surface.radii(len(kernel.detector)),boundary['radius_m'],rtol=1e-12,atol=0):
                raise ValueError('model glass differs from prepared bank')
        detector=replace(kernel.detector.subset(np.array([0])),receiver_surface=SphereSurface(boundary['radius_m']))
        config=replace(kernel.config,cache_directory=cache,wavelength_nodes=len(key[0]),
            receiver_vertex=ReceiverVertexConfig(**boundary['numerics']),scattering_degree=settings['scattering_degree'],
            source_degree=settings['spatial_degree'],k_max_per_m=settings['k_max_per_m'],k_panel_per_m=settings['k_panel_per_m'],
            k_order=settings['k_order'],acceptance_degree=bundle['acceptance_degree'],radial_range_m=(float(radii[0]),float(radii[-1])),radial_nodes=len(radii))
        kernel=lh.TransportKernel(kernel.medium,detector,config)
        if not kernel.bundle_matches(bundle):
            raise ValueError('bank source/receiver contract differs')
    metadata=track_ge2_optics_metadata(kernel)
    recorded=[]
    for name in key[0]:
        with np.load(cache/f'directional-{name}.npz',allow_pickle=False) as z:
            recorded.append(json.loads(str(z['metadata']))['medium'])
    wavelengths=np.array([r['wavelength_nm'] for r in recorded])
    if not np.array_equal(wavelengths,np.asarray(metadata['wavelength_nm'])):
        raise ValueError('cached wavelength mismatch')
    for field in ('absorption_per_m','scattering_per_m','group_index'):
        if not np.allclose([r[field] for r in recorded],metadata[field],rtol=1e-12,atol=0):
            raise ValueError('cached optical coefficients mismatch: '+field)
    if not np.allclose([r['g'] for r in recorded],metadata['g'],rtol=0,atol=1e-14):
        raise ValueError('HG mismatch')
    if kernel.acceptance()['degree']>3:
        raise ValueError('ten-component atlas requires acceptance degree<=3')
    metadata.update(cache_keys=list(key[0]),source_degree=int(bundle['degree']),acceptance_degree=int(bundle['acceptance_degree']),
        radius_window_m=np.exp(bundle['log_r'][[0,-1]]).tolist(),
        normalization='positive orientation-average local-infinite-track charge; fallback absolute channel norm',
        physical_limitations=[f'{len(key[0])} Gauss-Legendre wavelength nodes of the RTE cache (the kernel quadrature)',
            'same finite angular/frequency RTE approximation; no new independent transport solver',
            'local radial cutoff300m is not a bound on omitted physical light',
            'fixed beta=1 and clock1/c; nonrelativistic sources need direct fallback'],
        source_dependency='none: water and OM response only',
        interpolation_phase='individual cumulative endpoint causal front, with scaled u/rho',
        runtime_source_guard='beta=1 reference; near-beta1 clock mismatch needs explicit bound/fallback')
    return PreparedOptics(kernel=kernel, bundle=bundle, metadata=metadata)


from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas,row_normalization
from lighthit.muon.track_ge2_primitive import (ASINH_STEP,MAX_PANEL_M,SegmentPrimitive,
    cone_point_evaluator,orientation_basis_looks,build_track_ge2_orientation_row,track_ge2_axial_edges)
from lighthit.readout import inverse_bins
from scipy.interpolate import CubicSpline


def main(argv: list[str] | None = None) -> None:
    """Build, check, and publish an order >=2 finite-track atlas."""
    parser = _argument_parser()
    args = parser.parse_args(argv)
    _check_workers(parser, args)

    # 1. Read the directional bank and fix the radial and frequency domains.
    optics = load_optics(args.pack, args.cache, args.model)
    atlas = _open_atlas(args, optics.bundle, optics.metadata)

    # 2. Integrate the angular response into a primitive at each impact radius.
    atlas.build_nodes()

    # 3. Compare geometric midpoints with direct quadrature and refine.
    atlas.validate_interpolation()

    # 4. Publish the full and stationary rows.
    atlas.finish()
    atlas.report()


def _argument_parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pack',type=Path,required=True)
    p.add_argument('--cache',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,help='serialized model; its glass must match the bank')
    p.add_argument('--workers',type=int,default=1,help='independent rows; the parent alone writes the manifest')
    p.add_argument('--nodes',type=float,nargs='+',default=[3.01,5,8,12,18,25,35,50,70,100,150,220,299])
    p.add_argument('--passes',type=int,default=3)
    p.add_argument('--max-nodes',type=int,default=65)
    p.add_argument('--order',type=int,default=10)
    p.add_argument('--tolerance',type=float,default=.01)
    p.add_argument('--bright-charge-pe',type=float,default=1e-5)
    p.add_argument('--build-only',action='store_true')
    p.add_argument('--backward-absolute-pe',type=float,default=1e-6)
    return p


def _check_workers(p, args):
    import numba
    if args.workers < 1:
        p.error('positive worker count required')
    if numba.get_num_threads() != 1:
        p.error('requires NUMBA_NUM_THREADS=1')


def _open_atlas(args, bundle, metadata):
    omega=bundle['omega']
    clock=metadata['clock_ns_per_m']
    high=metadata['radius_window_m'][1]
    front=float(np.sqrt((metadata['group_index'][len(metadata['group_index'])//2]/C_VACUUM_M_PER_NS)**2-clock**2))
    output_omega=np.linspace(0,omega[-1],321)
    time_edges=np.arange(-60.,745.,5.)
    looks=np.array([[0.,0.,1.],[.6,0.,.8],[-.5,np.sqrt(.5),.5]])
    c0=2*np.pi/137.035999084*1e9
    kwargs={k:metadata[k] for k in ['alpha','wavelength_nm','wavelength_weight_nm','phase_index','efficiency','effective_area_m2','beta']}
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'rows').mkdir(exist_ok=True)
    (args.output/'references').mkdir(exist_ok=True)
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if manifest['metadata']['optics_fingerprint']!=metadata['optics_fingerprint']:
            raise ValueError('resume optics mismatch')
        rows={float(item['impact_m']):item for item in manifest['rows']}
        manifest['status']='building'
        manifest['metadata']=metadata
    else:
        rows={}
        manifest=dict(schema='lighthit/track-ge2-disk-atlas/1',status='building',metadata=metadata,
            omega_per_ns=omega.tolist(),front_ns_per_m=front,rows=[],validation=[])
    return _AtlasBuild(args=args, bundle=bundle, metadata=metadata, omega=omega,
                       clock=clock, high=high, front=front, output_omega=output_omega,
                       time_edges=time_edges, looks=looks, c0=c0, kwargs=kwargs,
                       manifest_path=manifest_path, manifest=manifest, rows=rows,
                       began=perf_counter(), cpu_began=process_time())


@dataclass
class _AtlasBuild:
    args: argparse.Namespace
    bundle: dict
    metadata: dict
    omega: np.ndarray
    clock: float
    high: float
    front: float
    output_omega: np.ndarray
    time_edges: np.ndarray
    looks: np.ndarray
    c0: float
    kwargs: dict
    manifest_path: Path
    manifest: dict
    rows: dict
    began: float
    cpu_began: float

    def _factory(self, rho, look):
        return cone_point_evaluator(self.bundle, impact_m=float(rho), look=look,
                                    backend='fused-looks', **self.kwargs)

    def _to_bins(self, spectrum):
        interpolated = CubicSpline(self.omega, spectrum)(self.output_omega)[:, None]
        return inverse_bins(self.output_omega, interpolated, self.time_edges)[0]

    def build_nodes(self) -> None:
        self._factory(10.,self.looks[:1])(np.array([0.,1.]))  # warmup separate from row cost
        pending=[float(r) for r in sorted(set(self.args.nodes)) if float(r) not in self.rows]
        if self.args.workers==1:
            for rho in pending:
                self._build(rho)
        elif pending:
            from concurrent.futures import ThreadPoolExecutor,as_completed
            with ThreadPoolExecutor(max_workers=min(self.args.workers,len(pending))) as pool:
                futures={pool.submit(self._compute,r):r for r in pending}
                for future in as_completed(futures):
                    self._save_row(futures[future],future.result())

    def _save_manifest(self):
        self.manifest['rows']=[self.rows[rho] for rho in sorted(self.rows)]
        temporary=self.manifest_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(self.manifest,indent=2))
        temporary.replace(self.manifest_path)

    def _compute(self, rho):
        rho=float(rho)
        edges=track_ge2_axial_edges(rho,self.high,max_panel_m=MAX_PANEL_M,asinh_step=ASINH_STEP)
        cpu=thread_time()
        wall=perf_counter()
        row=build_track_ge2_orientation_row(self._factory(rho,orientation_basis_looks()),edges,self.omega,order=self.args.order,clock_ns_per_m=self.clock)
        norm=row_normalization(row)
        row.integrated_coefficients/=norm
        row.prefix/=norm
        return row,norm,thread_time()-cpu,perf_counter()-wall

    def _save_row(self, rho,result):
        row,norm,build_cpu,build_wall=result
        edges=row.edges_m
        cpu=thread_time()
        wall=perf_counter()
        stem=f'rows/rho-{rho:.9f}'
        savez(self.args.output/(stem+'.npz'),edges_m=row.edges_m,integrated_coefficients=row.integrated_coefficients,prefix=row.prefix)
        savez(self.args.output/(stem+'-charge.npz'),edges_m=row.edges_m,
            integrated_coefficients=row.integrated_coefficients.reshape(len(edges)-1,self.args.order+1,10,len(self.omega))[...,0].real.copy(),
            prefix=row.prefix.reshape(len(edges),10,len(self.omega))[...,0].real.copy())
        item=dict(impact_m=rho,file=stem+'.npz',charge_file=stem+'-charge.npz',normalization=norm,
            cpu_seconds=build_cpu+thread_time()-cpu,wall_seconds=build_wall+perf_counter()-wall,panels=len(edges)-1,
            full_bytes=row.integrated_coefficients.nbytes+row.prefix.nbytes,
            charge_bytes=(row.integrated_coefficients.nbytes+row.prefix.nbytes)//(2*len(self.omega)),order=self.args.order,
            sha256=hashlib.sha256((self.args.output/(stem+'.npz')).read_bytes()).hexdigest(),
            charge_sha256=hashlib.sha256((self.args.output/(stem+'-charge.npz')).read_bytes()).hexdigest())
        self.rows[rho]=item
        self._save_manifest()
        print(json.dumps(dict(event='row',**item)),flush=True)

    def _build(self, rho):
        rho=float(rho)
        if rho not in self.rows:
            self._save_row(rho,self._compute(rho))

    def _reference(self, rho):
        path=self.args.output/f'references/rho-{rho:.9f}.npz'
        if path.exists():
            with np.load(path,allow_pickle=False) as z:
                return {k:z[k].copy() for k in z.files}
        cpu=process_time()
        edges=track_ge2_axial_edges(rho,self.high,max_panel_m=MAX_PANEL_M/2,asinh_step=ASINH_STEP/2)
        nodes,_=leggauss(14)
        half=np.diff(edges)/2
        u=(edges[:-1,None]+half[:,None]*(nodes+1)).ravel()
        values=self._factory(rho,self.looks)(u)
        reach=float(np.sqrt(self.high*self.high-rho*rho))
        cuts=np.array([[reach,-reach],[rho,-rho],[1.5*rho,.5*rho],[1.1*rho,.9*rho],[-.5*rho,-1.5*rho]])
        spectra=[]
        for i in range(len(self.looks)):
            row=SegmentPrimitive.build(lambda x:values[i],edges,self.omega,order=14,clock_ns_per_m=self.clock)
            spectra.append(row.segment(cuts[:,0],cuts[:,1],closest_time_ns=-rho*self.front,coefficient0_per_m=self.c0))
        data=dict(spectra=np.asarray(spectra),looks=self.looks,cuts=cuts,rho=np.array(rho),cpu_seconds=np.array(process_time()-cpu))
        savez(path,**data)
        return data

    def _validate(self, rho,atlas):
        ref=self._reference(rho)
        details=[]
        passed=True
        front_ok=True
        charge_ok=True
        back_ok=True
        for i,look in enumerate(self.looks):
            for j,(a,b) in enumerate(ref['cuts']):
                q=atlas.segment(rho,look,a,b,closest_time_ns=-rho*self.front,coefficient0_per_m=self.c0)
                r=ref['spectra'][i,j]
                qb,rb=self._to_bins(q),self._to_bins(r)
                errorq=float(abs(q[0]-r[0]))
                errorb=float(abs(qb-rb).sum())
                relq=errorq/max(abs(r[0]),self.args.bright_charge_pe)
                relb=errorb/max(abs(rb).sum(),self.args.bright_charge_pe)
                ok=max(relq,relb)<=self.args.tolerance
                passed &= ok
                charge_ok &= relq<=self.args.tolerance
                if j==4:
                    back_ok &= errorb<=max(self.args.backward_absolute_pe,self.args.tolerance*max(abs(rb).sum(),self.args.bright_charge_pe))
                else:
                    front_ok &= max(relq,relb)<=self.args.tolerance
                whole_bins=self._to_bins(ref['spectra'][i,0])
                whole_relative=errorb/max(abs(whole_bins).sum(),self.args.bright_charge_pe)
                details.append(dict(orientation=i,cut=j,charge_pe=float(r[0].real),charge_error_pe=errorq,
                    bins_l1_error_pe=errorb,charge_scaled_error=relq,bins_scaled_l1=relb,
                    bins_l1_over_whole_track=whole_relative,passed=bool(ok)))
        result=dict(impact_m=float(rho),passed=bool(passed),front_passed=bool(front_ok),
            charge_passed=bool(charge_ok),backward_passed=bool(back_ok),max_charge_scaled=max(x['charge_scaled_error'] for x in details),
            max_bins_scaled=max(x['bins_scaled_l1'] for x in details),details=details)
        print(json.dumps({k:v for k,v in result.items() if k!='details'}),flush=True)
        return result

    def validate_interpolation(self) -> None:
        if not self.args.build_only:
            for iteration in range(self.args.passes):
                nodes=np.array(sorted(self.rows))
                atlas=DiskTrackGe2Atlas(self.args.output,require_complete=False,require_validated=False)
                checks=[]
                failed=[]
                for lo,hi in zip(nodes[:-1],nodes[1:]):
                    rho=float(np.sqrt(lo*hi))
                    result=self._validate(rho,atlas)
                    result.update(low_m=float(lo),high_m=float(hi))
                    checks.append(result)
                    if not result['front_passed'] or not result['charge_passed']:
                        failed.append(rho)
                self.manifest['validation']=checks
                self.manifest['validation_settings']=dict(tolerance=self.args.tolerance,bright_charge_pe=self.args.bright_charge_pe,
                    meaning='relative charge/L1bins on bright cuts; absolute tolerance=tolerance*bright_charge_pe on weak cuts',
                    reference='direct source quadrature same RTE cache; generic cuts,3look directions',iteration=iteration,
                    backward_absolute_tolerance_pe=self.args.backward_absolute_pe,
                    unsupported_region='fully backward segment u_start<=0 when interval.backward_passed isfalse',
                    strict_results_retained=True,production_approved=False)
                self._save_manifest()
                if not failed or iteration+1>=self.args.passes:
                    break
                allowance=max(0,self.args.max_nodes-len(self.rows))
                if allowance==0:
                    break
                for rho in failed[:allowance]:
                    self._build(rho)

    def finish(self) -> None:
        for item in self.rows.values():
            for file_key,hash_key in [('file','sha256'),('charge_file','charge_sha256')]:
                item[hash_key]=hashlib.sha256((self.args.output/item[file_key]).read_bytes()).hexdigest()
            with np.load(self.args.output/item['charge_file']) as charge:
                item['charge_bytes']=charge['integrated_coefficients'].real.nbytes+charge['prefix'].real.nbytes
        self.manifest['status']='complete'
        self._save_manifest()

    def report(self) -> None:
        report=dict(rows=len(self.rows),build_cpu_seconds=sum(r['cpu_seconds'] for r in self.rows.values()),
            process_cpu_seconds=process_time()-self.cpu_began,wall_seconds=perf_counter()-self.began,
            full_disk_bytes=sum((self.args.output/r['file']).stat().st_size for r in self.rows.values()),
            charge_preload_bytes=sum(r['charge_bytes'] for r in self.rows.values()),
            largest3rows_ram_bytes=sum(sorted([r['full_bytes'] for r in self.rows.values()],reverse=True)[:3]),
            passed_intervals=sum(x['passed'] for x in self.manifest.get('validation',[])),
            front_passed_intervals=sum(x.get('front_passed',x['passed']) for x in self.manifest.get('validation',[])),
            charge_passed_intervals=sum(x.get('charge_passed',x['passed']) for x in self.manifest.get('validation',[])),
            backward_passed_intervals=sum(x.get('backward_passed',x['passed']) for x in self.manifest.get('validation',[])),
            total_intervals=len(self.manifest.get('validation',[])),optics_fingerprint=self.metadata['optics_fingerprint'])
        (self.args.output/'report.json').write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
