#!/usr/bin/env python3
"""Build q1 track-response rows from optical properties only; no G4/event input.

The synthetic single OM supplies response functions and area; its position and
orientation are excluded from the cache contract. Every radius is resumable and
checksummed. Charge prefixes stay small/eager; time CDF rows load lazily.

Why
---
Integrate one-scattering charge and arrival-time response along a straight track.

Notation
--------
rho is the impact radius, x is axial distance in units of rho, and the
arrival-time grid is referred to the radius-dependent first-entry front.

Method
------
Read the serialized model and first-entry geometry. Use
``lighthit.muon.track_first_primitive.build_track_first_rows`` to assemble the
source-cell integrals and charge prefixes. Write a manifest, one NPZ per
radius and ``charges.npz`` in the Q1 or beta-time atlas directory. Check
selected segments and held-out radial midpoints against direct quadrature.
See the table builders README for reference-machine timings.
"""
import argparse
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from time import perf_counter,process_time
import hashlib,json,os,subprocess,sys,shutil
import numpy as np
from lighthit.constants import C_VACUUM_M_PER_NS


def optical_kernel(model_path,first_entry_tables):
    """One-OM kernel of the model optics, scattered light counted at the first glass entry."""
    import lighthit as lh
    from lighthit.receiver_vertex import ReceiverVertexConfig
    if model_path is None or first_entry_tables is None:
        raise ValueError('order 1 is counted at the first entry into the glass: '
                         'pass --model and --first-entry-tables')
    kernel=lh.load_model(model_path).kernel(lh.KernelConfig(omega_per_ns=np.array([0.]),cache_policy='require',
        first_entry_tables=first_entry_tables,scattering_degree=96,k_max_per_m=12.,
        receiver_vertex=ReceiverVertexConfig(angular_pairs=96,radial_nodes=400)))
    kernel.receiver_contract()
    kernel.detector=kernel.detector.subset(np.array([0]))
    return kernel


def contract(kernel,cells,time_step_ns,reference_rho,min_radius,max_time_ns,beta=1.):
    from lighthit.muon.optics_contract import primary_spectral_quadrature
    from lighthit.prompt import spectral_tables
    local=copy(kernel)
    local.wavelength=primary_spectral_quadrature(kernel.medium,kernel.detector,order=2,
        wavelength_range_nm=kernel.config.wavelength_range_nm)
    tables=spectral_tables(local)
    photon_c=C_VACUUM_M_PER_NS
    speed=beta*photon_c
    roots=1/np.sqrt((beta*kernel.medium.phase_index)**2-1)
    root=float(np.mean(roots))
    scale=.1
    x=root+scale*np.sinh(np.linspace(np.arcsinh((-8.5-root)/scale),np.arcsinh((8.5-root)/scale),cells+1))
    x[0]=-8.5
    x[-1]=8.5
    fronts=np.sqrt((kernel.medium.group_index/photon_c)**2-1/speed**2)
    front=float(fronts.min())
    fine_end=float(fronts.max()+40/reference_rho)
    # The scaled glass front depends on R/rho. Cover its earliest value
    # over the actual radius axis rather than smearing it into the anchor.
    radius=kernel.receiver_contract()['radius_m']
    front-=float(np.max(kernel.medium.group_index))*radius/(photon_c*min_radius)
    dt=time_step_ns/reference_rho
    maximum=max_time_ns/min_radius
    early=np.arange(front-2/reference_rho,fine_end,dt)
    # Fine near the cone/front, geometric excess time in the broad positive tail.
    tail=front+np.geomspace(fine_end-front,maximum-front,240)
    t=np.unique(np.r_[-5.,early,tail,maximum])
    physics=dict(beta=beta,speed_m_per_ns=speed,scattering_order=1,
        acceptance_alpha=np.asarray(kernel.acceptance()['alpha']).tolist(),
        effective_area_m2=float(kernel.detector.effective_area_m2[0]),g=float(kernel.medium.g),
        spectral_nodes=len(local.wavelength.wavelength_nm),spectral_order=2,
        spectral_tables={k:np.asarray(v).tolist() for k,v in tables.items()},
        source_model='unit C0 per metre; C2=-C0/beta²; homogeneous optical medium',
        event_input=False,geometry_input=False,accuracy_certified=False)
    physics['receiver_contract']=kernel.receiver_contract()
    physics['geometry_input']='glass radius only'
    settings=dict(format_version=1,physics=physics,x_edges=x.tolist(),time_over_rho_edges=t.tolist(),
        interpolation='linear positive normalized CDF; log row amplitude; exact cubic acceptance',
        reference_rho_m=reference_rho,near_front_time_step_at_reference_ns=time_step_ns,
        max_time_at_min_radius_ns=max_time_ns)
    digest=hashlib.sha256(json.dumps(settings,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    from lighthit.muon.optics_contract import track_first_optical_contract
    _,optical_hash=track_first_optical_contract(kernel)
    settings['physics'].update(optical_fingerprint=optical_hash,causal_zero_before_tau0=True)
    return settings,digest


def atomic_json(path,data):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data,indent=2,allow_nan=False))
    os.replace(temporary,path)


def build_row(kernel,radius,x,t,physics,progress=None,workers=1):
    from lighthit.muon.track_first_primitive import build_track_first_rows
    from lighthit.muon.track_first_atlas import monomial_coefficients, orientation_nodes
    basis=orientation_nodes()
    rows=build_track_first_rows(kernel,rho_m=radius,orientations=basis.looks,beta=physics['beta'],
        speed_m_per_ns=physics['speed_m_per_ns'],u_edges_m=radius*x,tau_edges_ns=radius*t,progress=progress,workers=workers)
    result=monomial_coefficients(rows,basis)
    return result,rows[0].metadata


def row_query(row,radius,x,t,powers,look,lo,hi,edges,*,radial_time_origin_ns=0.):
    from lighthit.muon.track_first_atlas import TrackFirstAtlas
    # Zero radial weight at this stored node isolates u/time/angular accuracy.
    view=SimpleNamespace(radii_m=np.array([radius,radius*(1+1e-9)]),x_edges=x,
        time_over_rho_edges=t,powers=powers,metadata={'causal_zero_before_tau0':True},
        **{key:[value,value] for key,value in row.items()})
    return TrackFirstAtlas.query(view,radius,look,lo,hi,edges,radial_time_origin_ns=radial_time_origin_ns)


def check_geometry(kernel,query,radius,root,*,full=True,beta=1.):
    from lighthit.muon.track_first_primitive import build_track_first_rows
    look=np.array([.23,.61,np.sqrt(1-.23**2-.61**2)])
    intervals=[(-1.,4.),(root-.25,root+.2),(root+.6,root+3.)]
    result=[]
    for j,(a,b) in enumerate(intervals if full else intervals[:1]):
        lo,hi=a*radius,b*radius
        edges=np.arange(-5.,806.,5.)+.37*j
        direct=build_track_first_rows(kernel,rho_m=radius,orientations=[look],beta=beta,speed_m_per_ns=beta*C_VACUUM_M_PER_NS,
            u_edges_m=[lo,hi],tau_edges_ns=edges)[0]
        q,bins=query(radius,look,lo,hi,edges)
        qr,br=direct.charge_cells[0],direct.bins_cells[0]
        # A distant interval may have no support in this finite time window.
        # Keep that exact zero check instead of reporting an undefined 0/0.
        if (qr==0 and q!=0) or (not np.any(br) and np.any(bins)):
            raise ValueError('nonzero prediction outside the reference support')
        result.append(dict(rho_m=radius,interval_x=[a,b],orientation=look.tolist(),charge=q,reference_charge=qr,
            charge_relative_error=float(abs(q-qr)/qr) if qr else 0.,
            bins_l1_relative=float(abs(bins-br).sum()/br.sum()) if np.any(br) else 0.,
            reference_cpu_s=direct.metadata['build_cpu_s']))
    return result


def _write_row(path,row,storage):
    """Retain identical NPY members; choose whether ZIP inflation is needed."""
    if storage not in ('compressed','stored'):
        raise ValueError('unknown row storage')
    temporary=path.with_suffix('.tmp')
    with temporary.open('wb') as stream:
        (np.savez if storage=='stored' else np.savez_compressed)(stream,**row)
    os.replace(temporary,path)


def _parallel_rows(args,radii,selected,digest,manifest,records,manifest_path,*,script=None):
    """Build independent radius checkpoints; only the parent joins manifests."""
    from concurrent.futures import ThreadPoolExecutor,as_completed
    script=Path(__file__).resolve() if script is None else Path(script)
    missing=[float(r) for r in selected if float(r) not in records]
    def build(radius):
        index=int(np.flatnonzero(radii==radius)[0])
        directory=args.output/'blocks'/f'radius-{index:04d}'
        directory.mkdir(parents=True,exist_ok=True)
        command=[sys.executable,str(script),'--output',str(directory),'--radii',*map(str,radii),
            '--build-radii',str(radius),'--beta',str(args.beta),'--cells',str(args.cells),
            '--time-step',str(args.time_step),'--max-time-ns',str(args.max_time_ns),'--workers',str(args.workers),
            '--row-storage',getattr(args,'row_storage','compressed')]
        command.extend(['--model',str(args.model),'--first-entry-tables',str(args.first_entry_tables)])
        if args.check_rows:
            command.append('--check-rows')
        log=directory/'build.log'
        with log.open('ab') as stream:
            result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'radius {radius} build failed; see {log}')
        part=json.loads((directory/'manifest.json').read_text())
        if part['optics_grid_hash']!=digest or part['radii_m']!=radii.tolist():
            raise ValueError('parallel row has a different optics/grid contract')
        rows=[r for r in part['rows'] if float(r['rho_m'])==radius]
        if len(rows)!=1:
            raise ValueError('parallel radius checkpoint is incomplete')
        record=rows[0]
        name=record['file']
        if Path(name).name!=name:
            raise ValueError('parallel row path must be local')
        source=directory/name
        if hashlib.sha256(source.read_bytes()).hexdigest()!=record['sha256']:
            raise ValueError('parallel row checksum differs')
        checks=part.get('row_checks',{}).get(str(radius))
        if args.check_rows and checks is None:
            raise ValueError('parallel row checks are missing')
        return source,record,checks
    with ThreadPoolExecutor(max_workers=min(args.radius_workers,max(1,len(missing)))) as pool:
        futures=[pool.submit(build,r) for r in missing]
        errors=[]
        for future in as_completed(futures):
            try:
                source,record,checks=future.result()
            except Exception as error:
                errors.append(error)
                continue
            target=args.output/record['file']
            if target.exists():
                if hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']:
                    raise FileExistsError('different parallel row already exists')
            else:
                temporary=target.with_suffix('.join.tmp')
                if temporary.exists():
                    temporary.unlink()
                try:
                    os.link(source,temporary)
                except OSError:
                    shutil.copyfile(source,temporary)
                if hashlib.sha256(temporary.read_bytes()).hexdigest()!=record['sha256']:
                    raise ValueError('joined parallel row checksum differs')
                os.replace(temporary,target)
            radius=float(record['rho_m'])
            records[radius]=record
            if checks is not None:
                manifest['row_checks'][str(radius)]=checks
            manifest['rows']=[records[r] for r in sorted(records)]
            atomic_json(manifest_path,manifest)
            print(json.dumps(dict(radius_completed=record,checks=checks)),flush=True)
        if errors:
            raise errors[0]


def main(argv: list[str] | None = None) -> None:
    """Build first-scattering CDF rows and publish their charge prefixes."""
    parser = _argument_parser()
    args = parser.parse_args(argv)

    # 1. Fix the optics, dimensionless track coordinates, and common time grid.
    kernel, radii, selected = _optical_inputs(parser, args)
    grid = _track_grid(kernel, args, radii)

    # 2. Integrate order 1 for the selected impact radii.
    build = _open_atlas(args=args, parser=parser, kernel=kernel, radii=radii,
                        selected=selected, grid=grid)
    build.reuse_rows(parser)
    build.build_rows()

    # 3. Assemble stationary prefixes and check the interpolation.
    if len(build.records) == len(radii):
        build.finish()
        build.validate_midpoints()
    build.report()


def _argument_parser() -> argparse.ArgumentParser:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--model',type=Path,required=True,help='serialized optics and actual glass radius; positions are not used')
    p.add_argument('--first-entry-tables',type=Path,required=True,help='geometry CDF for first glass entry')
    p.add_argument('--workers',type=int,default=1,help='independent source cells; each keeps its complete wavelength sum')
    p.add_argument('--radius-workers',type=int,default=1,help='independent radius processes; each uses --workers source-cell threads')
    p.add_argument('--row-storage',choices=['compressed','stored'],default='compressed',
        help='stored ZIP members avoid repeated time-row inflation; numerical arrays are unchanged')
    p.add_argument('--beta',type=float,default=1.,help='actual source cone and emission-clock speed')
    p.add_argument('--radii',type=float,nargs='+',default=[3,5,8,12,18,25,35,50,70,100,150,220,300])
    p.add_argument('--build-radii',type=float,nargs='+',help='Build only this subset, leaving a resumable incomplete store')
    p.add_argument('--cells',type=int,default=96)
    p.add_argument('--time-step',type=float,default=.1)
    p.add_argument('--max-time-ns',type=float,default=900.)
    p.add_argument('--check-rows',action='store_true')
    p.add_argument('--reuse-rows-from',type=Path)
    p.add_argument('--validate-midpoints',type=float,nargs='*')
    return p


def _optical_inputs(p, args):
    if args.workers<1 or args.radius_workers<1:
        p.error('positive worker counts required')
    import numba
    if numba.get_num_threads()!=1:
        p.error('NUMBA_NUM_THREADS=1 required')
    radii=np.asarray(args.radii,float)
    if not np.isfinite(radii).all() or len(radii)<2 or np.any(np.diff(radii)<=0) or radii[0]<3:
        p.error('increasing positive radii >=3m required')
    if args.cells<16 or args.time_step<=0:
        p.error('positive time step and at least16 source cells required')
    selected=radii if args.build_radii is None else np.asarray(args.build_radii,float)
    if any(not np.any(radii==r) for r in selected):
        p.error('build radii must occur in full radius axis')
    try:
        kernel=optical_kernel(args.model,args.first_entry_tables)
    except ValueError as error:
        p.error(str(error))
    if not 0<args.beta<=1 or np.any(args.beta*kernel.medium.phase_index<=1):
        p.error('beta must emit throughout the atlas spectrum')
    return kernel, radii, selected


@dataclass
class _TrackGrid:
    settings: dict
    digest: str
    x: np.ndarray
    t: np.ndarray
    powers: np.ndarray


def _track_grid(kernel, args, radii) -> _TrackGrid:
    from lighthit.muon.track_first_atlas import orientation_nodes
    settings,digest=contract(kernel, cells=args.cells, time_step_ns=args.time_step, reference_rho=30.,
                             min_radius=radii[0], max_time_ns=args.max_time_ns, beta=args.beta)
    x=np.asarray(settings['x_edges'])
    t=np.asarray(settings['time_over_rho_edges'])
    _,powers,matrix=orientation_nodes()
    settings.update(radii_m=radii.tolist(),powers=powers.tolist(),optics_grid_hash=digest,row_storage=args.row_storage,
        orientation_condition_number=float(np.linalg.cond(matrix)))
    return _TrackGrid(settings=settings, digest=digest, x=x, t=t, powers=powers)


def _open_atlas(*, args, parser, kernel, radii, selected, grid):
    p = parser
    settings = grid.settings
    digest = grid.digest
    args.output.mkdir(parents=True,exist_ok=True)
    manifest_path=args.output/'manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text())
        if (manifest['optics_grid_hash']!=digest or manifest['radii_m']!=radii.tolist()
                or manifest.get('row_storage','compressed')!=args.row_storage):
            p.error('frozen cache contract differs; choose a new directory')
    else:
        manifest={**settings,'status':'building','rows':[], 'row_checks':{}}
        atomic_json(manifest_path,manifest)
    records={float(v['rho_m']):v for v in manifest['rows']}
    root = float(np.mean(1 / np.sqrt((args.beta * kernel.medium.phase_index)**2 - 1)))
    return _AtlasBuild(args=args, kernel=kernel, radii=radii, selected=selected,
                       grid=grid, root=root, manifest=manifest, records=records,
                       manifest_path=manifest_path)


@dataclass
class _AtlasBuild:
    args: argparse.Namespace
    kernel: object
    radii: np.ndarray
    selected: np.ndarray
    grid: _TrackGrid
    root: float
    manifest: dict
    records: dict
    manifest_path: Path

    def reuse_rows(self, p):
        if self.args.reuse_rows_from:
            import shutil
            old=json.loads((self.args.reuse_rows_from/'manifest.json').read_text())
            if old['optics_grid_hash']!=self.grid.digest:
                p.error('reused rows have a different optics/grid contract')
            if old.get('row_storage','compressed')!=self.args.row_storage:
                p.error('reused rows have a different storage layout')
            for record in old['rows']:
                radius=float(record['rho_m'])
                if radius not in self.records and np.any(self.radii==radius):
                    source=self.args.reuse_rows_from/record['file']
                    if hashlib.sha256(source.read_bytes()).hexdigest()!=record['sha256']:
                        raise ValueError('reused row checksum mismatch')
                    target=self.args.output/record['file']
                    if target.exists():
                        if hashlib.sha256(target.read_bytes()).hexdigest()!=record['sha256']:
                            raise FileExistsError('different row already exists at reuse target')
                    else:
                        try:
                            os.link(source,target)
                        except OSError:
                            shutil.copyfile(source,target)
                    self.records[radius]={**record,'reused_from':str(self.args.reuse_rows_from)}
                    if str(radius) in old.get('row_checks',{}):
                        self.manifest['row_checks'][str(radius)]=old['row_checks'][str(radius)]
            self.manifest['rows']=[self.records[r] for r in sorted(self.records)]
            atomic_json(self.manifest_path,self.manifest)

    def build_rows(self):
        print(json.dumps(dict(contract_hash=self.grid.digest,source_cells=len(self.grid.x)-1,time_edges=len(self.grid.t),radii=self.radii.tolist(),
                             event_inputs=False,geometry_inputs=self.grid.settings['physics']['geometry_input'])),flush=True)
        if self.args.radius_workers > 1:
            _parallel_rows(args=self.args, radii=self.radii, selected=self.selected, digest=self.grid.digest,
                           manifest=self.manifest, records=self.records, manifest_path=self.manifest_path)
        for radius in self.selected:
            radius=float(radius)
            if radius in self.records:
                path=self.args.output/self.records[radius]['file']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=self.records[radius]['sha256']:
                    raise ValueError('existing row checksum mismatch')
                if self.args.check_rows and str(radius) not in self.manifest['row_checks']:
                    with np.load(path,allow_pickle=False) as data:
                        row={k:data[k].copy() for k in data.files}
                    query=lambda r,look,lo,hi,edges:row_query(row,r,self.grid.x,self.grid.t,self.grid.powers,look,lo,hi,edges)
                    self.manifest['row_checks'][str(radius)]=check_geometry(self.kernel,query,radius,self.root,beta=self.args.beta)
                    atomic_json(self.manifest_path,self.manifest)
                print(json.dumps(dict(reused_radius_m=radius)),flush=True)
                continue
            start,cpu=perf_counter(),process_time()
            def progress(completed,total):
                if completed%8==0 or completed==total:
                    print(json.dumps(dict(rho_m=radius,source_cells_completed=completed,source_cells_total=total,
                        elapsed_seconds=perf_counter()-start)),flush=True)
            row,info=build_row(self.kernel,radius,self.grid.x,self.grid.t,self.grid.settings['physics'],progress=progress,workers=self.args.workers)
            filename=f'rho-{radius:010.6f}.npz'
            path=self.args.output/filename
            _write_row(path,row,self.args.row_storage)
            record=dict(rho_m=radius,file=filename,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                build_cpu_s=process_time()-cpu,build_wall_s=perf_counter()-start,
                direct_cpu_s=info['build_cpu_s'],bytes_arrays=sum(v.nbytes for v in row.values()),bytes_file=path.stat().st_size)
            self.records[radius]=record
            self.manifest['rows']=[self.records[r] for r in sorted(self.records)]
            if self.args.check_rows:
                query=lambda r,look,lo,hi,edges:row_query(row,r,self.grid.x,self.grid.t,self.grid.powers,look,lo,hi,edges)
                self.manifest['row_checks'][str(radius)]=check_geometry(self.kernel,query,radius,self.root,beta=self.args.beta)
            atomic_json(self.manifest_path,self.manifest)
            print(json.dumps(dict(radius_completed=record,checks=self.manifest['row_checks'].get(str(radius)))),flush=True)
            del row

    def finish(self):
        if self.manifest['status']!='complete':
            qleft=[]
            qright=[]
            for radius in self.radii:
                with np.load(self.args.output/self.records[float(radius)]['file'],allow_pickle=False) as data:
                    qleft.append(data['charge_left'])
                    qright.append(data['charge_right'])
            path=self.args.output/'charges.npz'
            with path.with_suffix('.tmp').open('wb') as stream:
                np.savez_compressed(stream,charge_left=np.array(qleft),charge_right=np.array(qright))
            os.replace(path.with_suffix('.tmp'),path)
            self.manifest['charge_file']=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            self.manifest['status']='complete'
            self.manifest['rows']=[self.records[float(r)] for r in self.radii]
            atomic_json(self.manifest_path,self.manifest)
        else:
            path=self.args.output/self.manifest['charge_file']['file']
            if hashlib.sha256(path.read_bytes()).hexdigest()!=self.manifest['charge_file']['sha256']:
                raise ValueError('completed charge cache checksum mismatch')

    def validate_midpoints(self):
        from lighthit.muon.track_first_atlas import TrackFirstAtlasStore
        if self.args.validate_midpoints is not None:
            midpoints=self.args.validate_midpoints or np.sqrt(self.radii[:-1]*self.radii[1:]).tolist()
            store=TrackFirstAtlasStore(self.args.output)
            checks=[]
            for radius in midpoints:
                found=check_geometry(self.kernel,store.query,float(radius),self.root,beta=self.args.beta)
                checks.extend(found)
                print(json.dumps(dict(held_out_rho_m=radius,checks=found)),flush=True)
            atomic_json(self.args.output/'midpoint-checks.json',dict(checks=checks,time_rows_loaded=store.time_row_loads,
                max_resident_rows=store.max_resident_rows,resident_bytes=store.resident_bytes))

    def report(self):
        print(json.dumps(dict(status=self.manifest['status'],finished_radii=len(self.records),total_radii=len(self.radii))),flush=True)


if __name__=='__main__':
    main()
