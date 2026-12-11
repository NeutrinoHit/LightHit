"""Prepared physical-cone/clock Q1 time responses between beta anchors."""
from pathlib import Path
import json,hashlib
import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from .track_first_primitive import TrackFirstAtlasStore


class FirstTimeBetaAtlas:
    def __init__(self,path):
        path=Path(path);self.manifest=json.loads(path.read_text());self.path=path
        if self.manifest.get('schema')!='lighthit/first-time-beta/1':raise ValueError('unsupported beta-time atlas')
        if not self.manifest.get('validation_passed'):raise ValueError('beta-time interpolation requires validation')
        nodes=self.manifest['nodes'];self.beta=np.array([n['beta'] for n in nodes],float)
        if len(nodes)<2 or np.any(np.diff(self.beta)<=0):raise ValueError('ordered beta anchors required')
        self.stores=[]
        for node in nodes:
            root=(path.parent/node['directory']).resolve();data=root/'manifest.json'
            if hashlib.sha256(data.read_bytes()).hexdigest()!=node['manifest_sha256']:raise ValueError('beta-time anchor changed')
            store=TrackFirstAtlasStore(root)
            if store.metadata['beta']!=node['beta']:raise ValueError('beta-time anchor parameter differs')
            if not np.isclose(store.metadata['speed_m_per_ns'],node['beta']*C_VACUUM_M_PER_NS,rtol=64*np.finfo(float).eps,atol=0):
                raise ValueError('beta-time anchor has another emission clock')
            self.stores.append(store)
        self.radii_m=self.stores[0].radii_m
        if any(not np.array_equal(s.radii_m,self.radii_m) for s in self.stores):raise ValueError('beta-time radial axes differ')

    def validate_kernel(self,kernel):
        for store in self.stores:store.validate_kernel(kernel)

    def supports(self,rho,beta,lo,hi):
        return (self.beta[0]<=beta<=self.beta[-1] and self.radii_m[0]<=rho<=self.radii_m[-1]
            and lo<hi and all(lo>=s.x_edges[0]*rho and hi<=s.x_edges[-1]*rho for s in self.stores))

    def query(self,rho,orientation,lo,hi,edges,beta,*,coefficient0_per_m=1.):
        if not self.supports(rho,beta,lo,hi):raise ValueError('piece outside beta-time atlas')
        j=min(max(int(np.searchsorted(self.beta,beta,side='right')-1),0),len(self.beta)-2)
        s=1/beta**2-1;s0=1/self.beta[j]**2-1;s1=1/self.beta[j+1]**2-1
        w=(s-s0)/(s1-s0)
        def node(store):
            metadata=getattr(store,'metadata',{});boundary=metadata.get('receiver_contract')
            options=dict(coefficient0_per_m=coefficient0_per_m)
            if boundary is not None:
                options['radial_time_origin_ns']=boundary['radius_m']/max(metadata['spectral_tables']['speed'])
            return store.query(rho,orientation,lo,hi,edges,**options)
        if w==0:return node(self.stores[j])
        if w==1:return node(self.stores[j+1])
        q0,b0=node(self.stores[j]);q1,b1=node(self.stores[j+1])
        return (1-w)*q0+w*q1,(1-w)*b0+w*b1

    def supports_many(self,rho,beta,lo,hi):
        """:meth:`supports` of N pieces."""
        rho,beta,lo,hi=np.broadcast_arrays(*(np.asarray(v,float) for v in (rho,beta,lo,hi)))
        good=(self.beta[0]<=beta)&(beta<=self.beta[-1])&(self.radii_m[0]<=rho)&(rho<=self.radii_m[-1])&(lo<hi)
        for s in self.stores:good&=(lo>=s.x_edges[0]*rho)&(hi<=s.x_edges[-1]*rho)
        return good

    def query_many(self,rho,orientation,lo,hi,edges,shift,beta,*,coefficient0_per_m=1.):
        """:meth:`query` of N pieces with time edges ``edges - shift``; returns q, bins, accepted."""
        rho=np.asarray(rho,float);n=len(rho)
        beta=np.broadcast_to(np.asarray(beta,float),(n,));lo=np.broadcast_to(np.asarray(lo,float),(n,))
        hi=np.broadcast_to(np.asarray(hi,float),(n,))
        ok=self.supports_many(rho,beta,lo,hi)
        j=np.clip(np.searchsorted(self.beta,beta,side='right')-1,0,len(self.beta)-2)
        s=1/beta**2-1;s0=1/self.beta[j]**2-1;s1=1/self.beta[j+1]**2-1
        w=(s-s0)/(s1-s0)
        q=np.zeros(n);bins=np.zeros((n,len(edges)-1))
        for k,store in enumerate(self.stores):
            weight=np.where(j==k,1-w,0.)+np.where(j+1==k,w,0.)
            rows=np.flatnonzero(ok&(weight!=0))
            if not len(rows):continue
            metadata=getattr(store,'metadata',{});boundary=metadata.get('receiver_contract')
            origin=0. if boundary is None else boundary['radius_m']/max(metadata['spectral_tables']['speed'])
            density=np.broadcast_to(np.asarray(coefficient0_per_m,float),(n,))[rows]
            value,profile,good=store.query_many(rho[rows],np.asarray(orientation,float)[rows],lo[rows],hi[rows],
                edges,np.broadcast_to(np.asarray(shift,float),(n,))[rows],coefficient0_per_m=density,
                radial_time_origin_ns=origin)
            # Weight 1 at w==0 or w==1 reproduces one anchor exactly, as in query.
            q[rows]+=weight[rows]*value;bins[rows]+=weight[rows,None]*profile
            ok[rows]&=good
        q[~ok]=0;bins[~ok]=0
        return q,bins,ok


def supported_time_part(kernel,part,position,normal,origin,edges,atlas):
    """Cached time contribution and remaining exact source intervals.

    The existing 1e-3 ns residual clock guard is retained. Cone and ideal
    beta-dependent clock are both contained in the prepared response.
    Leftovers are three arrays (piece, low, high) for ``split_source``.
    """
    axis=part.direction;delta=position[None,:]-part.start_m;z=np.einsum('ij,ij->i',delta,axis)
    radial=delta-z[:,None]*axis;rho=np.linalg.norm(radial,axis=1);length=part.length_m;beta=part.beta
    lo=np.maximum(z-length,max(s.x_edges[0] for s in atlas.stores)*rho)
    hi=np.minimum(z,min(s.x_edges[-1] for s in atlas.stores)*rho)
    clock=(part.end_ns-part.start_ns)/length;ideal=1/(beta*C_VACUUM_M_PER_NS)
    physical=np.isclose(-part.coefficient2*beta**2,part.coefficient0,rtol=1e-10,atol=0)
    usable=(rho>0)&physical&(abs(ideal-clock)*(hi-lo)/2<=1e-3)
    usable[usable]=atlas.supports_many(rho[usable],beta[usable],lo[usable],hi[usable])
    u=np.flatnonzero(usable)
    ex=radial[u]/rho[u,None];ey=np.cross(axis[u],ex)
    orientation=np.column_stack((ex@normal,ey@normal,axis[u]@normal))
    closest=part.start_ns[u]+z[u]*clock[u]-origin;shift=closest+(ideal[u]-clock[u])*(lo[u]+hi[u])/2
    q,bins,ok=atlas.query_many(rho[u],orientation,lo[u],hi[u],edges,shift,beta[u],
        coefficient0_per_m=part.coefficient0[u]/length[u])
    cached=u[ok];start=z[cached]-hi[cached];end=z[cached]-lo[cached]
    whole=np.ones(len(part),bool);whole[cached]=False
    before=start>0;after=end<length[cached]
    ids=np.concatenate((np.flatnonzero(whole),cached[before],cached[after]))
    low=np.concatenate((np.zeros(whole.sum()),np.zeros(before.sum()),end[after]))
    high=np.concatenate((length[whole],start[before],length[cached][after]))
    order=np.lexsort((np.repeat([0,0,1],[whole.sum(),before.sum(),after.sum()]),ids))
    return float(q[ok].sum()),bins[ok].sum(0),(ids[order],low[order],high[order]),int(ok.sum())
