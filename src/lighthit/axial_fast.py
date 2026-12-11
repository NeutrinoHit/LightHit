"""Numba compilation of the sparse axial source (:class:`lighthit.axial_source.AxialSource`).

:func:`compile_axial_source_fast` deposits light elements on the axial cells
with the same layout as :meth:`lighthit.axial_source.AxialSource.of`, its numpy
reference. No fastmath is used.
"""
import numpy as np
try:
    from numba import njit
except ImportError as exc:
    raise ImportError("axial_fast requires the optional 'accelerate' extra") from exc


@njit(cache=True, nogil=True)
def _harmonics_into(x, y, z, degree, max_m, starts, aa, bb, out):
    """Real spherical harmonics of the direction (x, y, z) up to ``degree``, written into ``out``."""
    radius=np.sqrt(x*x+y*y+z*z)
    mu=z/radius
    # This form avoids cancellation for angles near the polar axis.
    transverse=np.sqrt(x*x+y*y)
    sine=transverse/radius
    cp=1.0 if transverse == 0.0 else x/transverse
    sp=0.0 if transverse == 0.0 else y/transverse
    cm=1.0; sm=0.0
    diagonal=1.0/np.sqrt(4*np.pi)
    for m in range(max_m+1):
        if m:
            diagonal *= np.sqrt((2.0*m+1)/(2.0*m))*sine
            cm,sm=cm*cp-sm*sp,sm*cp+cm*sp
        v0=diagonal
        for ell in range(m,degree+1):
            if ell == m:
                value=v0
            elif ell == m+1:
                value=np.sqrt(2*m+3)*mu*v0
                v1=value
            else:
                value=aa[ell,m]*mu*v1-bb[ell,m]*v0
                v0,v1=v1,value
            centre=starts[ell]+min(ell,max_m)
            if m == 0:
                out[centre]=value
            else:
                out[centre-m]=np.sqrt(2)*value*sm
                out[centre+m]=np.sqrt(2)*value*cm
    return radius


def _layout(degree,max_m):
    """Start index of every degree and the kept (l, m) channels for azimuthal order ``max_m``."""
    starts=[0]; kept=[]; ell_of=[]
    for ell in range(degree+1):
        for m in range(-min(ell,max_m),min(ell,max_m)+1):
            kept.append(ell*ell+ell+m); ell_of.append(ell)
        starts.append(len(kept))
    aa=np.zeros((degree+1,max_m+1)); bb=aa.copy()
    for m in range(max_m+1):
        for ell in range(m+2,degree+1):
            aa[ell,m]=np.sqrt((4*ell*ell-1)/(ell*ell-m*m))
            bb[ell,m]=np.sqrt(((2*ell+1)*((ell-1)**2-m*m))/((2*ell-3)*(ell*ell-m*m)))
    return np.asarray(starts,np.int64),aa,bb,np.asarray(kept,np.int64),np.asarray(ell_of,np.int64)


@njit(cache=True,nogil=True)
def _element_angular(vectors,cones,starts,aa,bb,max_m):
    """Angular coefficients of every element from its direction and cone cosine."""
    degree=len(starts)-2
    result=np.empty((len(vectors),starts[-1]),np.float64)
    for i in range(len(vectors)):
        _harmonics_into(vectors[i,0],vectors[i,1],vectors[i,2],degree,max_m,
                        starts,aa,bb,result[i])
        prev=1.0; current=cones[i]
        for ell in range(degree+1):
            if ell==0: p=1.0
            elif ell==1: p=current
            else:
                p=((2*ell-1)*cones[i]*current-(ell-1)*prev)/ell
                prev,current=current,p
            for c in range(starts[ell],starts[ell+1]):
                result[i,c]*=p
    return result


def accumulate_cell_gemm(spread, angular, node_elements, times_ns, omega_per_ns,
                         reference_ns, out, *, link_chunk=8192):
    """Accumulate D[b,n] H[element(n),c] exp(i*w*t[n]) without n*c*w payload.

    D is a CSR deposit matrix with the photon counts AND chord quadrature
    weights. This is precisely the current cloud-in-cell sum, reordered into
    small dense matrix products per populated cell. No time binning or fit.
    ``out`` is updated in place. Caller may invoke this per element chunk.
    """
    omega=np.asarray(omega_per_ns,float)
    times=np.asarray(times_ns,float)
    phase=np.exp(1j*(times[:,None]-reference_ns)*omega[None,:])
    for cell in range(spread.shape[0]):
        lo,hi=spread.indptr[cell:cell+2]
        for begin in range(lo,hi,link_chunk):
            end=min(begin+link_chunk,hi)
            node=spread.indices[begin:end]
            weight=spread.data[begin:end,None]
            h=angular[node_elements[node]]
            out[cell].real += h.T @ (weight*phase[node].real)
            out[cell].imag += h.T @ (weight*phase[node].imag)


def compile_axial_source_fast(elements, degree, omega_per_ns, *, azimuthal_degree=0,
                              cell_m=None,bins=512,transverse_m=None,
                              deposit='linear',element_order=2,frame=None,
                              chunk=16384,link_chunk=8192,axial_only=False):
    """Compile the SAME lattice, chord rule, m band and absolute emission phases.

    This opt-in alternative changes only evaluation order. It avoids the
    element*channel*frequency payload; a small GEMM is made per touched cell.
    ``chunk`` and ``link_chunk`` limit work arrays, NOT the final dense source.
    The output still has the original possibly large (cell,channel,frequency)
    shape. Arrays produced from actual G4 must be compared with AxialSource.of.

    ``axial_only=True`` keeps the requested longitudinal ``cell_m`` but omits
    transverse CIC cells.  It is exact for a source known to lie on the chosen
    axis, in particular a straight Cherenkov track.
    """
    from itertools import product
    from scipy.sparse import coo_matrix
    from .axial_source import AxisFrame,AxialSource
    if deposit not in ('linear','nearest'): raise ValueError('Invalid deposit')
    if not isinstance(degree,(int,np.integer)) or degree<0: raise ValueError('Invalid degree')
    if not isinstance(azimuthal_degree,(int,np.integer)) or azimuthal_degree<0:
        raise ValueError('Invalid azimuthal degree')
    if not isinstance(element_order,(int,np.integer)) or element_order<1:
        raise ValueError('Invalid chord quadrature order')
    if not isinstance(chunk,(int,np.integer)) or chunk<1 or link_chunk<1:
        raise ValueError('Chunk sizes must be positive')
    if not isinstance(axial_only,(bool,np.bool_)):
        raise ValueError('axial_only must be boolean')
    frame=frame or AxisFrame.of(elements)
    omega=np.atleast_1d(np.asarray(omega_per_ns,float))
    if omega.ndim!=1 or not len(omega) or not np.isfinite(omega).all():
        raise ValueError('Invalid frequency array')
    photons=np.asarray(elements.photons,float)
    if not len(photons) or not np.isfinite(photons).all() or np.any(photons<0) or photons.sum()<=0:
        raise ValueError('Invalid photon weights')
    max_m=min(degree,int(azimuthal_degree))
    starts,aa,bb,kept,channel_degree=_layout(degree,max_m)
    nodes,node_weights=np.polynomial.legendre.leggauss(element_order)
    nodes,node_weights=(nodes+1)/2,node_weights/2
    z,transverse,_,_=frame.coordinates(elements)
    local_transverse=np.stack((transverse@frame.first,transverse@frame.second),axis=-1)
    along=(z.max()-z.min()+1e-9)/int(max(1,bins)) if cell_m is None else float(cell_m)
    flat=bool(axial_only) or (cell_m is None and transverse_m is None)
    across=np.inf if flat else (along if transverse_m is None else float(transverse_m))
    if not np.isfinite(along) or along<=0 or (not flat and (not np.isfinite(across) or across<=0)):
        raise ValueError('Grid spacing must be finite and positive')
    spacing=np.array([along,1.0 if flat else across,1.0 if flat else across])
    origin=np.array([z.min()-along,0.0 if flat else local_transverse[:,0].min()-across,
                     0.0 if flat else local_transverse[:,1].min()-across])
    axes=(0,) if flat else (0,1,2)
    steps=list(product(*[(0,1) if a in axes else (0,) for a in range(3)]))
    geometry=[]
    for fraction,node_weight in zip(nodes,node_weights):
        zf,transverse_f,_,time_f=frame.coordinates(elements,fraction)
        position=np.stack((zf,transverse_f@frame.first if not flat else np.zeros(len(zf)),
                            transverse_f@frame.second if not flat else np.zeros(len(zf))),axis=-1)
        lattice=(position-origin)/spacing
        if deposit=='nearest':
            corners=[(np.rint(lattice).astype(np.int64),np.full(len(zf),float(node_weight)))]
        else:
            base=np.floor(lattice).astype(np.int64); remainder=lattice-base
            corners=[]
            for step in steps:
                shift=np.array(step,dtype=np.int64)
                weight=np.full(len(zf),float(node_weight))
                for a in axes:
                    weight=weight*(remainder[:,a] if shift[a] else 1-remainder[:,a])
                corners.append((base+shift[None,:],weight))
        geometry.append((corners,time_f))
    keys=np.concatenate([key for corners,_ in geometry for key,_ in corners],axis=0)
    unique,flat_inverse=np.unique(keys,axis=0,return_inverse=True)
    del keys
    flat_inverse=flat_inverse.reshape(-1,len(elements))
    centres=origin[None,:]+unique*spacing[None,:]
    table=np.zeros((len(unique),len(kept),len(omega)),complex)
    reference=float(np.asarray(elements.start_ns).min())
    # Compute cone harmonics once per original element chunk, shared by all
    # chord nodes. Evaluate P_l only once per l, never once per m.
    for begin in range(0,len(elements),int(chunk)):
        piece=slice(begin,begin+int(chunk)); size=len(photons[piece])
        angular=_element_angular(np.ascontiguousarray(frame.rotate(elements.direction[piece])),
                                 np.asarray(elements.cone_cosine[piece]),starts,aa,bb,max_m)
        rows=[];cols=[];data=[];times=[];row=0
        for n,(corners,time_f) in enumerate(geometry):
            targets=flat_inverse[row:row+len(corners)];row+=len(corners)
            rows.extend([target[piece] for target in targets])
            cols.extend([n*size+np.arange(size) for _ in corners])
            data.extend([photons[piece]*weight[piece] for _,weight in corners])
            times.append(time_f[piece])
        spread=coo_matrix((np.concatenate(data),(np.concatenate(rows),np.concatenate(cols))),
                          shape=(len(unique),size*len(nodes))).tocsr()
        # The output is updated one cell at a time; there is never a second
        # dense source-shaped result from a sparse @ dense operation.
        accumulate_cell_gemm(spread,angular,np.tile(np.arange(size),len(nodes)),
                             np.concatenate(times),omega,reference,table,
                             link_chunk=int(link_chunk))
    summary=dict(elements=len(elements),photons=float(photons.sum()),degree=int(degree),
                 cells=len(unique),cell_m=along,transverse_m=None if flat else across,
                 azimuthal_degree=int(azimuthal_degree),channels=len(kept),
                 channels_if_full=(degree+1)**2,deposit=deposit,element_order=int(element_order),
                 axial_only=bool(axial_only),coefficients=int(table.size),
                 compiler='cell_gemm_no_new_approximation')
    return AxialSource(frame,centres[:,0],np.zeros((len(unique),2)) if flat else centres[:,1:],
                       table,kept,channel_degree,int(degree),int(azimuthal_degree),reference,summary)
