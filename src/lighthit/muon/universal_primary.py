"""Event-independent primary-only atlas application with explicit fallbacks.

Charge is accumulated over the complete source before selecting time profiles.
The q1 omitted-tail budget is rigorous for its positive spectral quadrature.
The >=2 radial window and numerical-kernel limitations remain explicit.
"""
from copy import copy
from dataclasses import dataclass, replace
from time import perf_counter, process_time
from functools import lru_cache
import numpy as np

from ..ballistic_interval import ballistic_interval
from ..prompt import PromptConfig
from .primary_polyline import fit_primary_polyline, primary_spectral_quadrature
from .muon_integral import order1_integrals
from .first_charge_only import first_scattering_charge_only
from .track_first_bounds import combined_first_scattering_segment_bounds


def subset_kernel(kernel, ids):
    """Shallow kernel copy restricted to the OMs ``ids``."""
    ids = np.asarray(ids, int)
    local = copy(kernel)
    d = kernel.detector
    local.detector = d.subset(ids)
    return local


class _Pairs:
    """Columns of (OM, piece) pairs; every column has one row per pair."""
    def __init__(self, **columns):
        self.__dict__.update(columns)

    def __len__(self):
        return len(self.om)

    def take(self, rows):
        """Pairs selected by a mask or an index array."""
        return _Pairs(**{k: v[rows] for k, v in vars(self).items()})

    @classmethod
    def concat(cls, blocks):
        """Rows of several blocks with the same columns, in block order."""
        return cls(**{k: np.concatenate([getattr(b, k) for b in blocks]) for k in vars(blocks[0])})


def _ordered_parts(*groups):
    """Concatenate (piece, low, high[, slot]) groups, ordered by piece, then slot."""
    ids = np.concatenate([np.asarray(g[0], int) for g in groups])
    lo = np.concatenate([np.asarray(g[1], float) for g in groups])
    hi = np.concatenate([np.asarray(g[2], float) for g in groups])
    slot = np.concatenate([np.full(len(g[0]), g[3] if len(g) > 3 else 0) for g in groups])
    order = np.lexsort((slot, ids))
    return ids[order], lo[order], hi[order]


def _count_parts(parts):
    """Number of parts in a list of (piece, low, high) or in three arrays."""
    return len(parts[0]) if isinstance(parts, tuple) else len(parts)


def split_source(source, parts):
    """Split uniform fitted chords without changing either spectral field.

    ``parts`` is a list of (piece, low, high) or a tuple of three arrays.
    """
    from ..sources import SpectralLightElements
    if isinstance(parts, tuple):
        ids = np.asarray(parts[0], int); lo = np.asarray(parts[1], float); hi = np.asarray(parts[2], float)
    else:
        ids = np.array([p[0] for p in parts], int)
        lo = np.array([p[1] for p in parts], float); hi = np.array([p[2] for p in parts], float)
    fraction = (hi-lo)/source.length_m[ids]
    dt = source.end_ns[ids]-source.start_ns[ids]
    return SpectralLightElements(source.start_m[ids]+lo[:,None]*source.direction[ids], source.direction[ids],
        hi-lo, source.coefficient0[ids]*fraction, source.coefficient2[ids]*fraction, source.beta[ids],
        source.start_ns[ids]+lo/source.length_m[ids]*dt,
        source.start_ns[ids]+hi/source.length_m[ids]*dt, np.arange(len(ids)), source.uid[ids], cone_model='spectral')


@lru_cache(maxsize=12)
def _legendre_rule(order):
    """Gauss-Legendre nodes and weights."""
    return np.polynomial.legendre.leggauss(order)


def _direct_ge2_order(span_m):
    """Candidate rule for short smooth >=2 intervals; independently checked."""
    for span,order in ((.03,2),(.1,3),(.25,4),(.6,6),(1.,8)):
        if span_m<=span:return order
    return 12


class DirectGe2:
    """Lazy existing-RTE fallback. Does not participate in atlas construction.

    With ``folded`` (a prepared band fold of the pack, ``band_fold.save_folded``)
    the Filon batch applies the folded kernels in the fold's node bands to the
    pieces whose band-interpolation residual at their beta is at most
    ``fold_tolerance`` (relative, worst over degrees: ``BandFold.residual``);
    the other pieces use every wavelength node.
    """
    def __init__(self, kernel, directory, *, backend='fused-looks', quadrature='fixed12',
                 folded=None, fold_tolerance=1e-3):
        """Direct >=2 evaluator on the RTE pack in ``directory``; the pack is loaded lazily."""
        self.kernel = kernel; self.directory = directory; self.bundle = None
        self.folded_directory = folded; self.folded = None; self.fold = None
        self.fold_tolerance = float(fold_tolerance)
        if backend not in ('generic','fused-looks'):raise ValueError('unknown direct RTE backend')
        self.backend=backend
        if quadrature not in ('fixed12','fixed24','adaptive','filon'):raise ValueError('unknown direct quadrature')
        if quadrature=='filon' and backend!='fused-looks':raise ValueError('Filon batch requires fused-looks backend')
        self.quadrature=quadrature
        self.timings=dict(load_wall_seconds=0.,load_cpu_seconds=0.,
            full_eval_wall_seconds=0.,full_eval_cpu_seconds=0.,
            charge_eval_wall_seconds=0.,charge_eval_cpu_seconds=0.,full_calls=0,charge_calls=0,full_points=0,charge_points=0)

    def _load_bundle(self):
        """Load the pack once and keep its bundle."""
        from ..shower_basis import Ge2KernelStore
        if self.bundle is None:
            if self.directory is None:
                raise ValueError('direct >=2 fallback needs a pack: pass fallback_pack '
                                 '(MuonTransport passes the ge2_pack of muon-data.json)')
            wall,cpu=perf_counter(),process_time()
            store = Ge2KernelStore.load(self.directory)
            self.bundle = (store.bundle(self.kernel,np.arange(len(self.kernel.config.omega_per_ns)))
                           if self.kernel.config.scattered_receiver!='centre' else
                           next(b for b in store._bundles.values() if len(b['omega']) == 65))
            if not self.kernel._receiver_matches(self.bundle.get('receiver_contract') or {}):
                raise ValueError('primary >=2 pack has another receiver boundary')
            self.charge_bundle=next((b for b in store._bundles.values() if len(b['omega'])==1 and b['omega'][0]==0),None)
            self.timings['load_wall_seconds']+=perf_counter()-wall
            self.timings['load_cpu_seconds']+=process_time()-cpu

    def _load_fold(self):
        """Load the prepared fold once. A fold made for other frequencies, degree,
        wavelength nodes or optics is not used (every node is then applied) and
        the reason is recorded in ``timings['fold_unused']``."""
        from ..band_fold import BandFold, load_folded
        if self.folded is not None or self.folded_directory is None or 'fold_unused' in self.timings:
            return
        prepared = load_folded(self.folded_directory)
        bands = [int(b) for b in prepared['band_fold']['bands']]
        reason = None
        if not self.kernel._bundle_matches(prepared):
            reason = 'folded for another receiver boundary'
        elif (prepared['omega'].shape != self.bundle['omega'].shape
                or not np.allclose(prepared['omega'], self.bundle['omega'], rtol=0, atol=1e-12)
                or int(prepared['degree']) != int(self.bundle['degree'])
                or int(prepared.get('subdivide', 1)) != 1):
            reason = 'folded for other frequencies, degree or subdivision'
        elif max(bands) >= len(self.kernel.wavelength.wavelength_nm):
            reason = 'folded for other wavelength nodes'
        else:
            fold = BandFold.of(self.kernel, rank=len(bands), bands=bands)
            if not np.isclose(fold.metadata()['worst_residual_design'],
                              prepared['band_fold']['worst_residual_design'], rtol=1e-9, atol=0):
                reason = 'folded for another medium or detector'
        if reason is not None:
            self.timings['fold_unused'] = f'{self.folded_directory}: {reason}'
            return
        self.folded, self.fold = prepared, fold

    def foldable(self, beta):
        """True when the fold represents a beta cone within ``fold_tolerance``."""
        if self.fold is None:
            return False
        order = np.argsort(self.fold.residual_beta)
        residual = np.interp(float(beta), self.fold.residual_beta[order], self.fold.residual[order])
        return bool(residual <= self.fold_tolerance)

    def many(self,queries):
        """Apply full-frequency fallback in bounded spectral-plane batches."""
        from .filon_ge2 import backward_ge2_filon_many
        self._load_bundle();self._load_fold();wall,cpu=perf_counter(),process_time()
        folded=[i for i,q in enumerate(queries) if self.foldable(q[2])]
        if folded:
            wave=self.kernel.wavelength;bands=list(self.fold.bands)
            sample=self.kernel.medium.sample(wave.wavelength_nm)
            spectral=dict(wavelength_nm=np.asarray(wave.wavelength_nm)[bands],
                weight_nm=np.asarray(wave.weight_nm)[bands],
                phase_index=np.asarray(sample['phase_index'])[bands],
                efficiency=np.broadcast_to(np.asarray(self.kernel.detector.spectral_weight(
                    wave.wavelength_nm)),wave.wavelength_nm.shape)[bands])
            values=np.zeros((len(queries),len(self.bundle['omega'])),complex)
            part,meta_folded=backward_ge2_filon_many(self.kernel,self.folded,[queries[i] for i in folded],
                order=6,allow_gauss=True,spectral=spectral)
            values[folded]=part
            rest=np.setdiff1d(np.arange(len(queries)),folded).tolist()
            meta=dict(folded_queries=len(folded),folded=meta_folded)
            if rest:
                part,meta_full=backward_ge2_filon_many(self.kernel,self.bundle,[queries[i] for i in rest],
                    order=6,allow_gauss=True)
                values[rest]=part;meta['full']=meta_full
        else:
            values,meta=backward_ge2_filon_many(self.kernel,self.bundle,queries,order=6,allow_gauss=True)
        self.timings['full_batch_wall_seconds']=self.timings.get('full_batch_wall_seconds',0.)+perf_counter()-wall
        self.timings['full_batch_cpu_seconds']=self.timings.get('full_batch_cpu_seconds',0.)+process_time()-cpu
        self.timings['full_calls']+=len(queries);self.timings['full_batch_work']=meta
        return values

    def __call__(self, rho, look, beta, clock, lo, hi, density, closest, full):
        """>=2 spectrum (or charge) of one piece by direct quadrature over the track."""
        from .track_ge2_primitive import cone_point_evaluator
        if full and self.quadrature=='filon':
            return self.many([(rho,look,beta,clock,lo,hi,density,closest)])[0]
        self._load_bundle()
        bundle = self.bundle
        if not full:
            bundle = getattr(self,'charge_bundle',None) or dict(bundle,
                omega=bundle['omega'][:1], coefficients=bundle['coefficients'][...,:1])
        wave = self.kernel.wavelength
        sample = self.kernel.medium.sample(wave.wavelength_nm)
        from .._portable import RTOL
        if not np.allclose(sample['absorption_per_m'], bundle['absorption'], rtol=RTOL, atol=0):
            raise ValueError('fallback RTE optics differ')
        evaluator = cone_point_evaluator(bundle, impact_m=rho, look=look, beta=beta,
            alpha=self.kernel.acceptance()['alpha'], wavelength_nm=wave.wavelength_nm,
            wavelength_weight_nm=wave.weight_nm, phase_index=sample['phase_index'],
            efficiency=self.kernel.detector.spectral_weight(wave.wavelength_nm),
            effective_area_m2=float(self.kernel.detector.effective_area_m2[0]),backend=self.backend)
        edges = np.linspace(lo,hi,max(1,int(np.ceil((hi-lo)/2)))+1)
        half = np.diff(edges)/2
        order=(_direct_ge2_order(float(2*half.max())) if self.quadrature in ('adaptive','filon') else
            24 if self.quadrature=='fixed24' else 12)
        gx,gw = _legendre_rule(order)
        u = (edges[:-1,None]+half[:,None]*(gx+1)).ravel()
        wall,cpu=perf_counter(),process_time();point_values=evaluator(u)
        kind='full' if full else 'charge'
        self.timings[kind+'_eval_wall_seconds']+=perf_counter()-wall
        self.timings[kind+'_eval_cpu_seconds']+=process_time()-cpu
        self.timings[kind+'_calls']+=1;self.timings[kind+'_points']+=len(u)
        spectrum = ((half[:,None]*gw).ravel()[:,None]*point_values
                    *np.exp(-1j*u[:,None]*clock*bundle['omega'])).sum(0)
        return spectrum*density*np.exp(1j*closest*bundle['omega'])


@dataclass
class UniversalPrimaryResult:
    """Primary-only orders 0, 1 and >=2 on the supplied OMs, with metadata."""
    charge_orders_pe: np.ndarray
    bins_orders_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray | None = None


def transport_universal_primary(kernel, source, first_store, ge2_store, *, primary_uid=0,
        tail_budget_pe=1e-6, fallback_pack=None, fallback_fold=None,
        selection_margin=1.05, time_origin_ns=None, progress=None,
        batch_beta_charge=True, beta_cell_m=.25, first_cubature=None, ge2_beta_atlas=None, first_beta_atlas=None,
        direct_ge2_quadrature='fixed12',q1_charge_gauss_order=0,q1_charge_panel_width=1.5,first_time_beta_atlas=None,
        skip_ballistic=False):
    """Compute all primary charges, then time bins for selected OMs only.

    Stored beta=1/clock=c is used only below explicit cone/clock error guards.
    Unsupported or negative-reconstruction cases fall back to direct transport.
    No previous event response enters the selection or evaluation.
    """
    from .._shower_basis import earliest_element_arrival
    from ..readout import inverse_bins
    from scipy.interpolate import CubicSpline
    from .track_ge2_primitive import track_ge2_optics_match
    if not np.isfinite(tail_budget_pe) or tail_budget_pe < 0 or selection_margin < 1:
        raise ValueError('invalid omission budget or selection margin')
    begin,cpu = perf_counter(),process_time(); timings = {}
    if skip_ballistic and kernel.config.threshold_pe != 0:
        raise ValueError('skip_ballistic requires an externally selected receiver set and threshold_pe=0')
    first_store.validate_kernel(kernel)
    if first_time_beta_atlas is not None:first_time_beta_atlas.validate_kernel(kernel)
    first_beta_requested=first_beta_atlas is not None
    first_beta_payload_bytes=0 if first_beta_atlas is None else first_beta_atlas.resident_bytes
    if first_beta_atlas is not None:first_beta_atlas.validate_kernel(kernel)
    if not track_ge2_optics_match(kernel, ge2_store.metadata):
        raise ValueError('>=2 optical contract differs')
    beta_charge_requested=ge2_beta_atlas is not None
    beta_charge_payload_bytes=0 if ge2_beta_atlas is None else ge2_beta_atlas.resident_bytes
    if ge2_beta_atlas is not None:ge2_beta_atlas.validate_kernel(kernel)
    mask = source.uid == primary_uid
    if not mask.any(): raise ValueError('primary UID absent')
    original = source if mask.all() else source.subset(mask)
    fitted = fit_primary_polyline(original, phase_indices=kernel.medium.phase_index)
    pieces = fitted.elements; det=kernel.detector; n=len(det.positions_m)
    if first_beta_atlas is not None:
        phases=kernel.medium.phase_index
        above=pieces.beta[:,None]*phases[None,:]>1
        angles=np.max(abs(np.arccos(np.clip(1/(pieces.beta[:,None]*phases[None,:]),-1,1))-
            np.arccos(1/phases)[None,:]),axis=1)
        needs=((pieces.beta>=first_beta_atlas.metadata['beta_min'])&np.all(above,axis=1)&(angles>1e-6))
        if not needs.any():first_beta_atlas=None
    if ge2_beta_atlas is not None:
        needs_modes=((abs(pieces.beta-1)>1e-5)&(pieces.beta>=ge2_beta_atlas.metadata['beta_min'])
            &np.isclose(-pieces.coefficient2*pieces.beta**2,pieces.coefficient0,rtol=1e-10,atol=0.))
        if not needs_modes.any():ge2_beta_atlas=None
    if time_origin_ns is None:
        origins = earliest_element_arrival(np.ascontiguousarray(det.positions_m), original.start_m,
            original.direction, original.length_m, original.start_ns, float(kernel.medium.group_index.min()))
    else:
        origins=np.asarray(time_origin_ns,float)
        if origins.shape!=(n,) or not np.isfinite(origins).all():raise ValueError('invalid time origin')
    edges=np.asarray(kernel.config.relative_time_edges_ns); nb=len(edges)-1
    charge=np.zeros((n,3));bins=np.zeros((n,nb,3))
    stage=perf_counter()
    if not skip_ballistic:
        direct0=ballistic_interval(kernel,original,time_origin_ns=origins,relative_edges_ns=edges)
        charge[:,0]=direct0.charge_pe;bins[:,:,0]=direct0.bins_pe
    timings['ballistic_seconds']=perf_counter()-stage
    if progress:progress('ballistic complete',dict(seconds=timings['ballistic_seconds']))
    local=copy(kernel)
    local.wavelength=primary_spectral_quadrature(kernel.medium,kernel.detector,order=2,
        wavelength_range_nm=kernel.config.wavelength_range_nm)
    reduced=None
    if first_cubature is not None:
        first_cubature.validate_optics(kernel,recorded_contract=first_store.metadata)
        reduced=copy(local);reduced.wavelength=first_cubature.quadrature
    waveform_cubature=(None if first_cubature is None else first_cubature.metadata.get('first_entry_waveform_validation'))
    def direct_first_time(om,part):
        options=dict(time_origin_ns=origins[[om]],config=prompt)
        if reduced is None or not waveform_cubature or not waveform_cubature.get('passed',False):
            return order1_integrals(subset_kernel(local,[om]),part,**options)[:2]
        eligible=(part.beta>=max(first_cubature.metadata['beta_min'],min(waveform_cubature['betas'])))
        eligible &= np.isclose(-part.coefficient2*part.beta**2,part.coefficient0,rtol=1e-10,atol=0.)
        q=np.zeros(1);b=np.zeros((1,nb))
        for selected,spectral in ((eligible,reduced),(~eligible,local)):
            if selected.any():
                v,h,_=order1_integrals(subset_kernel(spectral,[om]),part.subset(selected),**options)
                q+=v;b+=h
        return q,b
    direct_ge2=DirectGe2(kernel,fallback_pack,quadrature=direct_ge2_quadrature,folded=fallback_fold)
    prompt=PromptConfig(element_method='segment',screen=False)
    charge_options=(dict(gauss_order=q1_charge_gauss_order,panel_width=q1_charge_panel_width)
        if q1_charge_gauss_order else {})
    q1_fallback=[];near_oms=set()
    bound_sum=np.zeros(n)
    # Only the stationary pass is batched: on a few selected OMs direct
    # segment integration is faster than compiling all 65 frequencies.
    beta_tail=(abs(pieces.beta-1)>1e-5) if batch_beta_charge else np.zeros(len(pieces),bool)
    physical_beta=np.isclose(-pieces.coefficient2*pieces.beta**2,pieces.coefficient0,rtol=1e-10,atol=0.)
    if ge2_beta_atlas is not None:
        beta_tail &= (~physical_beta | (pieces.beta<ge2_beta_atlas.metadata['beta_min']))
    beta_batch_metadata=None
    phases=kernel.medium.phase_index; alpha0=1/first_store.metadata['speed_m_per_ns']
    alpha2=float(ge2_store.metadata['clock_ns_per_m'])
    low,high=map(float,ge2_store.metadata.get('radius_window_m',[3.,300.]))
    lengths=pieces.length_m
    clocks=(pieces.end_ns-pieces.start_ns)/lengths
    densities=pieces.coefficient0/lengths
    above=pieces.beta[:,None]*phases[None,:]>1
    cone_angles=np.max(abs(np.arccos(np.clip(1/(pieces.beta[:,None]*phases[None,:]),-1,1))-
        np.arccos(1/phases)[None,:]),axis=1)
    cone_angles[~np.all(above,axis=1)]=np.inf
    radius_lo,radius_hi=float(first_store.radii_m[0]),float(first_store.radii_m[-1])
    x_lo,x_hi=float(first_store.x_edges[0]),float(first_store.x_edges[-1])
    impact_lo,impact_hi=float(ge2_store.impact_nodes_m[0]),float(ge2_store.impact_nodes_m[-1])
    relativistic=abs(pieces.beta-1)<=1e-5
    piece_index=np.arange(len(pieces))
    q1_blocks=[];ge2_blocks=[]
    stage=perf_counter()
    for om in range(n):
        pos=det.positions_m[om]; normal=det.orientations[om]
        # Every piece against this OM at once: frames, the order-1 atlas
        # interval, the pieces left to the exact order 1 and the >=2 intervals.
        delta=pos[None,:]-pieces.start_m
        zs=np.einsum('ij,ij->i',delta,pieces.direction)
        radial=delta-zs[:,None]*pieces.direction
        rhos=np.linalg.norm(radial,axis=1)
        exs=np.divide(radial,rhos[:,None],out=np.zeros_like(radial),where=rhos[:,None]>0)
        eys=np.cross(pieces.direction,exs)
        orientations=np.column_stack((exs@normal,eys@normal,pieces.direction@normal))
        closest=pieces.start_ns+zs*clocks-origins[om]
        axial=rhos==0
        if np.any(axial&(zs>=-high)&(zs-lengths<=high)):
            raise ValueError('primary enters unvalidated inner >=2 radius; separate near-field solver required')
        lo=np.maximum(zs-lengths,x_lo*rhos);hi=np.minimum(zs,x_hi*rhos)
        good=(~axial)&(radius_lo<=rhos)&(rhos<=radius_hi)&(lo<hi)&(cone_angles<=1e-6)
        g=np.flatnonzero(good)
        q1_blocks.append(_Pairs(om=np.full(len(g),om),i=g,rho=rhos[g],orientation=orientations[g],lo=lo[g],hi=hi[g],
            density=densities[g],shift=closest[g]+(alpha0-clocks[g])*(lo[g]+hi[g])/2))
        whole=~good;before=good&(zs-hi>0);after=good&(zs-lo<lengths)
        ids,starts,stops=_ordered_parts((piece_index[whole],np.zeros(whole.sum()),lengths[whole]),
            (piece_index[before],np.zeros(before.sum()),(zs-hi)[before]),
            (piece_index[after],(zs-lo)[after],lengths[after],1))
        # Only the part of the piece itself closer than the radial minimum
        # (not its line) leaves the tables; lighthit.near_field adds it.
        reach=np.sqrt(np.maximum(high*high-rhos*rhos,0.))
        top=np.minimum(zs,reach);bottom=np.maximum(zs-lengths,-reach)
        candidate=(~axial)&(rhos<high)&(top>bottom)
        inner=np.sqrt(np.maximum(low*low-rhos*rhos,0.))
        split=candidate&(rhos<low);plain=candidate&~split
        back=split&(np.minimum(top,-inner)>bottom);ahead=split&(top>np.maximum(bottom,inner))
        if np.any(split&~((top<=-inner)|(bottom>=inner))):near_oms.add(om)
        sel,ub,ua=_ordered_parts((piece_index[plain],bottom[plain],top[plain]),
            (piece_index[back],bottom[back],np.minimum(top,-inner)[back]),
            (piece_index[ahead],np.maximum(bottom,inner)[ahead],top[ahead],1))
        ge2_blocks.append(_Pairs(om=np.full(len(sel),om),i=sel,rho=rhos[sel],look=-orientations[sel],a=ua,b=ub,
            density=densities[sel],closest=closest[sel],clock=clocks[sel],beta=pieces.beta[sel]))
        if len(ids):
            partial=split_source(pieces,(ids,starts,stops))
            bounds,_=combined_first_scattering_segment_bounds(local,partial,pos,
                effective_area_m2=float(det.effective_area_m2[om]))
            ranked=np.argsort(bounds);acc=np.cumsum(bounds[ranked]);omit=np.zeros(len(ids),bool)
            omit[ranked[acc<=tail_budget_pe]]=True
            bound_sum[om]=float(bounds[omit].sum())
            if not omit.all():q1_fallback.append((om,partial.subset(~omit)))
    q1_pairs=_Pairs.concat(q1_blocks);ge2_all=_Pairs.concat(ge2_blocks)
    supported=(impact_lo<=ge2_all.rho)&(ge2_all.rho<=impact_hi)&relativistic[ge2_all.i]
    if supported.any():
        supported[supported]=ge2_store.query_supported_many(ge2_all.rho[supported],ge2_all.a[supported],
            ge2_all.b[supported],charge_only=True)
    ge2_pairs=ge2_all.take(supported);ge2_fallback=ge2_all.take(~supported)
    timings['geometry_bounds_seconds']=perf_counter()-stage
    partition_stage=perf_counter()
    first_beta_blocks=[];first_direct_charge=list(q1_fallback);first_fallback_charge=np.zeros(n)
    first_beta_failed=0;first_beta_refinement=np.zeros(n)
    if first_beta_atlas is not None:
        first_direct_charge=[]
        for om,part in q1_fallback:
            pos=det.positions_m[om];normal=det.orientations[om];axis=part.direction
            delta=pos[None,:]-part.start_m;z=np.einsum('ij,ij->i',delta,axis)
            radial=delta-z[:,None]*axis;rho=np.linalg.norm(radial,axis=1);length=part.length_m
            lo=np.maximum(z-length,x_lo*rho);hi=np.minimum(z,x_hi*rho)
            physical=np.isclose(-part.coefficient2*part.beta**2,part.coefficient0,rtol=1e-10,atol=0.)
            usable=(rho>0)&physical
            usable[usable]=first_beta_atlas.supports_many(rho[usable],part.beta[usable],lo[usable],hi[usable])
            u=np.flatnonzero(usable)
            ex=radial[u]/rho[u,None];ey=np.cross(axis[u],ex)
            start,end=z[u]-hi[u],z[u]-lo[u]
            first_beta_blocks.append((om,part,_Pairs(om=np.full(len(u),om),i=u,rho=rho[u],
                orientation=np.column_stack((ex@normal,ey@normal,axis[u]@normal)),lo=lo[u],hi=hi[u],
                density=part.coefficient0[u]/length[u],beta=part.beta[u],start=start,end=end)))
            whole=~usable;keep_before=start>0;keep_after=end<length[u]
            leftovers=_ordered_parts((np.flatnonzero(whole),np.zeros(whole.sum()),length[whole]),
                (u[keep_before],np.zeros(keep_before.sum()),start[keep_before]),
                (u[keep_after],end[keep_after],length[u][keep_after],1))
            if len(leftovers[0]):first_direct_charge.append((om,split_source(part,leftovers)))
    first_beta_pairs=_Pairs.concat([block for _,_,block in first_beta_blocks]) if first_beta_blocks else None
    timings['q1_beta_partition_seconds']=perf_counter()-partition_stage
    negative_beta_reconstructions=0;beta_charge_count=0
    negative_beta_mass=np.zeros(n);beta_nonfinite_fallbacks=0
    stage=perf_counter()
    if len(q1_pairs):
        values=first_store.query_charge_many(q1_pairs.rho,q1_pairs.orientation,q1_pairs.lo,q1_pairs.hi,
            coefficient0_per_m=q1_pairs.density)
        np.add.at(charge[:,1],q1_pairs.om,values)
    if first_beta_pairs is not None and len(first_beta_pairs):
        P=first_beta_pairs
        values=first_beta_atlas.query_charge_many(P.rho,P.orientation,P.lo,P.hi,P.beta,coefficient0_per_m=P.density)
        valid=np.isfinite(values)&(values>=0);first_beta_failed=int((~valid).sum())
        np.add.at(charge[:,1],P.om[valid],values[valid])
        np.add.at(first_fallback_charge,P.om[valid],values[valid])
        offset=0
        for om,part,block in first_beta_blocks:
            bad=~valid[offset:offset+len(block)];offset+=len(block)
            if bad.any():first_direct_charge.append((om,split_source(part,(block.i[bad],block.start[bad],block.end[bad]))))
    if len(ge2_pairs):
        args=(ge2_pairs.rho,ge2_pairs.look,ge2_pairs.a,ge2_pairs.b)
        if ge2_beta_atlas is None:
            values=ge2_store.segment_charge_many(*args,coefficient0_per_m=ge2_pairs.density)
        else:
            values=ge2_beta_atlas.segment_charge_many(*args,ge2_pairs.beta,coefficient0_per_m=ge2_pairs.density)
        np.add.at(charge[:,2],ge2_pairs.om,values)
    beta_charged=np.zeros(len(ge2_fallback),bool)
    if ge2_beta_atlas is not None and len(ge2_fallback):
        F=ge2_fallback
        candidate=physical_beta[F.i]&~beta_tail[F.i]
        candidate[candidate]=ge2_beta_atlas.supports_many(F.rho[candidate],F.beta[candidate],F.a[candidate],F.b[candidate])
        rows=np.flatnonzero(candidate)
        if len(rows):
            values=ge2_beta_atlas.segment_charge_many(F.rho[rows],F.look[rows],F.a[rows],F.b[rows],F.beta[rows],
                coefficient0_per_m=F.density[rows])
            # The underlying finite RTE approximation can itself give signed
            # weak segment contributions. Preserve those values, as the base
            # atlas/direct solver do; sign alone is not a failed beta expansion.
            valid=np.isfinite(values)
            negative=valid&(values<0)
            negative_beta_reconstructions=int(negative.sum())
            beta_nonfinite_fallbacks=int((~valid).sum())
            np.add.at(negative_beta_mass,F.om[rows][negative],abs(values[negative]))
            np.add.at(charge[:,2],F.om[rows][valid],values[valid])
            codes=F.om*len(pieces)+F.i;charged=np.unique(codes[rows][valid])
            beta_charged=np.isin(codes,charged);beta_charge_count=len(charged)
    timings['atlas_charge_seconds']=perf_counter()-stage
    if progress:progress('charge atlas pass',dict(q1_pairs=len(q1_pairs),ge2_pairs=len(ge2_pairs),
        q1_fallback_oms=len(q1_fallback),ge2_fallback_pairs=len(ge2_fallback)))
    stage=perf_counter()
    # Joint-muon fine batches already contain only selected receivers and
    # set threshold=0. Their time pass computes this same all-time charge;
    # defer it rather than integrating each unsupported segment twice.
    defer_first_direct_charge=first_time_beta_atlas is not None and kernel.config.threshold_pe==0
    charge_work=[] if defer_first_direct_charge else first_direct_charge
    for k,(om,part) in enumerate(charge_work):
        if reduced is None:
            q,_=first_scattering_charge_only(subset_kernel(local,[om]),part,config=prompt,**charge_options)
        else:
            eligible=part.beta>=first_cubature.metadata['beta_min']
            eligible &= np.isclose(-part.coefficient2*part.beta**2,part.coefficient0,rtol=1e-10,atol=0.)
            q=np.zeros(1)
            if eligible.any():
                q+=first_scattering_charge_only(subset_kernel(reduced,[om]),part.subset(eligible),config=prompt,**charge_options)[0]
            if not eligible.all():
                q+=first_scattering_charge_only(subset_kernel(local,[om]),part.subset(~eligible),config=prompt,**charge_options)[0]
        charge[om,1]+=q[0]
        first_fallback_charge[om]+=q[0]
        if progress and k%20==0:progress('q1 fallback',dict(done=k+1,total=len(first_direct_charge)))
    F=ge2_fallback
    direct_charge_rows=np.flatnonzero(~beta_tail[F.i]&~beta_charged)
    # Each remaining pair is a separate direct quadrature over its track.
    for r in direct_charge_rows:
        charge[F.om[r],2]+=direct_ge2(F.rho[r],F.look[r],F.beta[r],F.clock[r],F.b[r],F.a[r],F.density[r],F.closest[r],False)[0].real
    if beta_tail.any():
        from .ge2_beta_response import transport_ge2_tail_batch
        tail_result=transport_ge2_tail_batch(kernel,pieces.subset(beta_tail),fallback_pack,
            cell_m=beta_cell_m,time_origin_ns=origins)
        charge[:,2]+=tail_result.charge_pe
        beta_batch_metadata=tail_result.metadata
    timings['fallback_charge_seconds']=perf_counter()-stage
    score=np.maximum(charge,0).sum(1)
    active=score>=kernel.config.threshold_pe
    compute=score*selection_margin>=kernel.config.threshold_pe
    if progress:progress('time selection',dict(active=int(active.sum()),computed=int(compute.sum())))
    stage=perf_counter()
    substage=perf_counter()
    q1_fallback_time_oms=0
    q1_time_beta_pieces=0
    for om,part in q1_fallback:
        if compute[om]:
            total_q=0.;total_b=np.zeros(len(edges)-1);remaining=part;cached=0
            if first_time_beta_atlas is not None:
                from .first_time_beta import supported_time_part
                total_q,total_b,leftovers,cached=supported_time_part(local,part,det.positions_m[om],
                    det.orientations[om],float(origins[om]),edges,first_time_beta_atlas)
                q1_time_beta_pieces+=cached
                remaining=split_source(part,leftovers) if _count_parts(leftovers) else None
            if remaining is not None:
                exact,b=direct_first_time(om,remaining)
                total_q+=exact[0];total_b+=b[0];q1_fallback_time_oms+=1
            if first_beta_atlas is not None or cached or defer_first_direct_charge:
                first_beta_refinement[om]=total_q-first_fallback_charge[om]
                charge[om,1]+=first_beta_refinement[om]
            bins[om,:,1]+=total_b
    timings['q1_direct_time_seconds']=perf_counter()-substage
    substage=perf_counter()
    S=q1_pairs.take(compute[q1_pairs.om])
    time_fallbacks=0
    if len(S):
        clock=clocks[S.i];beta=pieces.beta[S.i];ideal=1/(beta*.299792458)
        reference_clock=ideal if first_time_beta_atlas is not None else alpha0
        u=np.flatnonzero(abs(clock-reference_clock)*(S.hi-S.lo)/2<=1e-3)
        ok=np.zeros(len(S),bool);profiles=np.zeros((len(S),nb))
        if len(u):
            if first_time_beta_atlas is not None:
                beta_shift=S.shift[u]+(ideal[u]-alpha0)*(S.lo[u]+S.hi[u])/2
                q,profiles[u],ok[u]=first_time_beta_atlas.query_many(S.rho[u],S.orientation[u],S.lo[u],S.hi[u],
                    edges,beta_shift,beta[u],coefficient0_per_m=S.density[u])
                done=ok[u]
                oldq=first_store.query_charge_many(S.rho[u][done],S.orientation[u][done],S.lo[u][done],S.hi[u][done],
                    coefficient0_per_m=S.density[u][done])
                np.add.at(charge[:,1],S.om[u][done],q[done]-oldq);q1_time_beta_pieces+=int(done.sum())
            else:
                _,profiles[u],ok[u]=first_store.query_many(S.rho[u],S.orientation[u],S.lo[u],S.hi[u],edges,S.shift[u],
                    coefficient0_per_m=S.density[u])
        np.add.at(bins[:,:,1],S.om[ok],profiles[ok])
        failed=np.flatnonzero(~ok);time_fallbacks=len(failed)
        # Refused pairs: one exact order-1 integral per OM over all its refused pieces.
        for om in np.unique(S.om[failed]):
            r=failed[S.om[failed]==om];idx=S.i[r]
            z=np.einsum('ij,ij->i',det.positions_m[om][None,:]-pieces.start_m[idx],pieces.direction[idx])
            q,b=direct_first_time(om,split_source(pieces,(idx,z-S.hi[r],z-S.lo[r])))
            oldq=first_store.query_charge_many(S.rho[r],S.orientation[r],S.lo[r],S.hi[r],coefficient0_per_m=S.density[r])
            charge[om,1]+=q[0]-oldq.sum()
            bins[om,:,1]+=b[0]
    timings['q1_atlas_time_seconds']=perf_counter()-substage
    substage=perf_counter()
    omega=ge2_store.omega_per_ns;spectra=np.zeros((n,len(omega)),complex)
    ge2_time_fallbacks=0
    pending=[]
    guard_wall=guard_cpu=query_wall=query_cpu=0.
    G=ge2_pairs.take(compute[ge2_pairs.om])
    if len(G):
        shift=G.closest+(alpha2-G.clock)*(G.a+G.b)/2
        usable=abs(G.clock-alpha2)*(G.a-G.b)/2<=1e-3
        if usable.any():
            usable[usable]=ge2_store.query_supported_many(G.rho[usable],G.a[usable],G.b[usable],charge_only=False)
        u=np.flatnonzero(usable)
        if len(u):
            wall,used=perf_counter(),process_time()
            values=ge2_store.segment_many(G.rho[u],G.look[u],G.a[u],G.b[u],closest_time_ns=shift[u],
                coefficient0_per_m=G.density[u])
            np.add.at(spectra,G.om[u],values)
            query_wall+=perf_counter()-wall;query_cpu+=process_time()-used
        guards=np.flatnonzero(~usable);ge2_time_fallbacks=len(guards)
        if len(guards):
            wall,used=perf_counter(),process_time()
            args=(G.rho[guards],G.look[guards],G.a[guards],G.b[guards])
            oldq=(ge2_store.segment_charge_many(*args,coefficient0_per_m=G.density[guards]) if ge2_beta_atlas is None else
                ge2_beta_atlas.segment_charge_many(*args,G.beta[guards],coefficient0_per_m=G.density[guards]))
            for r,old in zip(guards,oldq):
                query=(G.rho[r],G.look[r],G.beta[r],G.clock[r],G.b[r],G.a[r],G.density[r],G.closest[r])
                if direct_ge2_quadrature=='filon':pending.append((G.om[r],query,old))
                else:
                    direct=direct_ge2(*query,True)
                    charge[G.om[r],2]+=direct[0].real-old;spectra[G.om[r]]+=direct
            guard_wall+=perf_counter()-wall;guard_cpu+=process_time()-used
    timings.update(ge2_cached_query_wall_seconds=query_wall,ge2_cached_query_cpu_seconds=query_cpu,
        ge2_guard_direct_wall_seconds=guard_wall,ge2_guard_direct_cpu_seconds=guard_cpu)
    timings['ge2_atlas_time_seconds']=perf_counter()-substage
    substage=perf_counter()
    rows=np.flatnonzero(compute[F.om]);ge2_direct_time_pairs=len(rows)
    for r in rows:
        query=(F.rho[r],F.look[r],F.beta[r],F.clock[r],F.b[r],F.a[r],F.density[r],F.closest[r])
        if direct_ge2_quadrature=='filon':pending.append((F.om[r],query,None))
        else:spectra[F.om[r]]+=direct_ge2(*query,True)
    timings['ge2_direct_time_seconds']=perf_counter()-substage
    if pending:
        wall,used=perf_counter(),process_time()
        values=np.asarray(direct_ge2.many([p[1] for p in pending]))
        oms=np.array([p[0] for p in pending],int)
        old=np.array([np.nan if p[2] is None else p[2] for p in pending],float)
        np.add.at(spectra,oms,values)
        known=~np.isnan(old)
        np.add.at(charge[:,2],oms[known],values[known,0].real-old[known])
        timings['ge2_batch_wall_seconds']=perf_counter()-wall
        timings['ge2_batch_cpu_seconds']=process_time()-used
    substage=perf_counter()
    indices=np.flatnonzero(compute)
    outomega=getattr(kernel.config,'readout_omega_per_ns',None)
    outomega=omega if outomega is None else np.asarray(outomega)
    if len(indices):
        values=CubicSpline(omega,spectra[indices].T,axis=0)(outomega)
        bins[indices,:,2]=inverse_bins(outomega,values,edges)
    bins[~compute,:,1:]=0
    timings['ge2_readout_seconds']=perf_counter()-substage
    active=np.maximum(charge,0).sum(1)>=kernel.config.threshold_pe
    timings['atlas_time_and_fallback_seconds']=perf_counter()-stage
    metadata=dict(primary_only=True,computed_orders=[0,1,'>=2'],secondaries_computed=False,
        source_steps=len(original),source_pieces=len(pieces),modules=n,active=int(active.sum()),
        time_computed_mask=compute.tolist(),timings=timings,elapsed_seconds=perf_counter()-begin,cpu_seconds=process_time()-cpu,
        q1_cached_pairs=len(q1_pairs),ge2_cached_pairs=len(ge2_pairs),q1_fallback_oms=len(q1_fallback),
        ge2_fallback_pairs=len(ge2_fallback),q1_time_fallback_pairs=time_fallbacks,
        ge2_time_fallback_pairs=ge2_time_fallbacks,
        ge2_direct_time_pairs=ge2_direct_time_pairs,
        ge2_direct_backend=direct_ge2.backend,ge2_direct_quadrature=direct_ge2_quadrature,
        ge2_direct_timings=direct_ge2.timings,
        ge2_row_io_statistics=getattr(ge2_store,'io_statistics',{}),ge2_row_io_log=getattr(ge2_store,'row_io_log',[]),
        q1_fallback_time_oms=q1_fallback_time_oms,
        q1_time_beta_cached_pieces=q1_time_beta_pieces,
        q1_charge_deferred_to_time=defer_first_direct_charge,
        beta_charge_batch=beta_batch_metadata,
        q1_charge_response_cubature=(None if first_cubature is None else first_cubature.metadata),
        q1_charge_gauss_order=int(q1_charge_gauss_order),q1_charge_panel_width=float(q1_charge_panel_width),
        q1_beta_charge_metadata=None if first_beta_atlas is None else first_beta_atlas.metadata,
        q1_beta_charge_requested=first_beta_requested,q1_beta_charge_active=first_beta_atlas is not None,
        q1_beta_charge_pairs=(0 if first_beta_pairs is None else len(first_beta_pairs))-first_beta_failed,q1_beta_failed_pairs=first_beta_failed,
        q1_direct_charge_oms=len(first_direct_charge),q1_beta_selected_charge_refinement_pe=first_beta_refinement.tolist(),
        ge2_beta_charge_metadata=(None if ge2_beta_atlas is None else ge2_beta_atlas.metadata),
        ge2_beta_charge_requested=beta_charge_requested,ge2_beta_charge_active=ge2_beta_atlas is not None,
        ge2_beta_charge_pairs=beta_charge_count,ge2_beta_negative_reconstructions=negative_beta_reconstructions,
        ge2_beta_negative_pair_mass_pe=negative_beta_mass.tolist(),ge2_beta_nonfinite_fallbacks=beta_nonfinite_fallbacks,
        ge2_direct_charge_pairs=len(direct_charge_rows),
        q1_omitted_bound_pe=bound_sum.tolist(),q1_tail_budget_pe=tail_budget_pe,
        ge2_near_field_oms=sorted(near_oms),ge2_near_field_radius_m=low,
        negative_charge_counts=(charge<0).sum(0).tolist(),selection_margin=selection_margin,
        q1_time_row_loads=first_store.time_row_loads,ge2_time_row_loads=ge2_store.full_row_loads,
        atlas_resident_bytes=first_store.resident_bytes+ge2_store.resident_bytes+beta_charge_payload_bytes+
            first_beta_payload_bytes,
        limits=['>=2 inherits finite radial window and original RTE spectral/angular errors',
                'atlas interpolation is validated numerically, not a certified transport error bound',
                'time profiles outside the computed mask are not evaluated'])
    # Keep the actual sampled >=2 spectrum for composition with secondary
    # sources. It is expressed on the global clock, as HybridTransportResponse.
    absolute_spectrum=spectra.T*np.exp(1j*omega[:,None]*origins[None,:])
    return UniversalPrimaryResult(charge,bins,origins,edges,active,metadata,absolute_spectrum)
