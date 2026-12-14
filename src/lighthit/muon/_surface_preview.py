"""Stationary cone Q1 arrival moments on prepared first-entry pencil kernels."""
import math
import numpy as np
from numba import njit
from .._receiver_first_lookup import atlas_cell
from .._receiver_acceptance_moments import second_moment,third_moment


@njit(cache=True,nogil=True)
def cone_first_moments(
    rho: float, z: np.ndarray, beta: float, R: float, g: float,
    log_r: np.ndarray, hit: np.ndarray, miss: np.ndarray, mu: np.ndarray,
    ms: np.ndarray, speed: np.ndarray, s0: np.ndarray, s2: np.ndarray,
    phase: np.ndarray, gx: np.ndarray, gw: np.ndarray, panel_width: float,
) -> np.ndarray:
    """Integrate stationary first-entry moments over the emission-cone azimuth.

    The band weight is (s0 - s2 / beta²) times the one-scatter pencil
    normalization ms exp[-mu (r - R)] / r. Integrate half the azimuth using
    reflection and the coordinate phi = scale sinh(w). Split at the ray
    tangent to the sphere, where the pencil lookup switches branches.

    Parameters
    ----------
    rho, z : float and array
        Cylindrical coordinates of the sphere centre relative to emission, in metres.
    beta, R, g : float
        Relative source speed, sphere radius in metres and scattering asymmetry.
    log_r, hit, miss : arrays
        Log radii and meridian moment tables for crossing and missing pencils.
    mu, ms, speed, s0, s2, phase : arrays
        Band extinction, scattering, group speed, cone weights and phase index.
    gx, gw, panel_width : arrays and float
        Gauss nodes and weights on [-1, 1] and maximum transformed panel width.

    Returns
    -------
    (len(z), 10) array
        Arrival moments in the track meridian. Positions at or below the
        inner table radius have zero output and require the near-source guard.
    """
    result=np.zeros((len(z),10))
    raw=np.zeros(20)
    q=np.empty(10)
    for iz in range(len(z)):
        r=math.hypot(rho,z[iz])
        # The interior is outside this exterior kernel's domain. These cells
        # must force detailed evaluation through the preview's near-source guard.
        if r<=math.exp(log_r[0]):
            continue
        if r>math.exp(log_r[-1]):
            raise ValueError('preview point outside prepared Q1 range')
        hx=rho/r
        hz=z[iz]/r
        gamma=math.atan2(rho,z[iz])
        cap=math.asin(R/r)
        for band in range(len(mu)):
            if beta*phase[band]<=1:
                continue
            cs=1/(beta*phase[band])
            sn=math.sqrt(1-cs*cs)
            physical=(s0[band]-s2[band]/(beta*beta))*ms[band]*math.exp(-mu[band]*(r-R))/r
            if physical==0:
                continue
            kp=math.sqrt(max(0.,hx*sn))
            gap=abs(gamma-math.acos(cs))
            scale=math.sqrt(gap*gap+cap*cap)/kp if kp>0 else math.pi
            maximum=math.asinh(math.pi/scale)
            cross=0.
            if kp>0:
                c=(math.sqrt((1-R/r)*(1+R/r))-hz*cs)/(kp*kp)
                if -1<c<1:
                    cross=math.asinh(math.acos(c)/scale)
            breaks=np.array([0.,cross,maximum])
            for interval in range(2):
                low,high=breaks[interval],breaks[interval+1]
                if high<=low:
                    continue
                panels=max(1,int(math.ceil((high-low)/panel_width)))
                for p in range(panels):
                    a=low+(high-low)*p/panels
                    b=low+(high-low)*(p+1)/panels
                    for n in range(len(gx)):
                        w=(a+b)/2+(b-a)/2*gx[n]
                        phi=scale*math.sinh(w)
                        weight=physical*scale*math.cosh(w)*(b-a)/2*gw[n]/math.pi
                        dx=sn*math.cos(phi)
                        dy=sn*math.sin(phi)
                        dz=cs
                        cosine=min(1.,max(-1.,hx*dx+hz*dz))
                        ex=hx-cosine*dx
                        ey=-cosine*dy
                        ez=hz-cosine*dz
                        sine=math.sqrt(ex*ex+ey*ey+ez*ez)
                        theta=math.atan2(sine,cosine)
                        if sine>0:
                            ex/=sine
                            ey/=sine
                            ez/=sine
                        else:
                            ex=cs
                            ey=0.
                            ez=-sn
                        X=np.array([ex,dy*ez-dz*ey,dx])
                        Z=np.array([ez,dx*ey-dy*ex,dz])
                        interpolate_pencil_moments(
                            radius=r, theta=theta, R=R, log_r=log_r, hit=hit,
                            miss=miss, g=g, speed=speed, band=band, q=q,
                        )
                        expand_meridian_moments(q, raw)
                        result[iz,0]+=weight*q[0]
                        result[iz,1]+=weight*(X[0]*q[1]+X[2]*q[2])
                        result[iz,2]+=weight*(Z[0]*q[1]+Z[2]*q[2])
                        result[iz,3]+=weight*second_moment(raw,X,X)
                        result[iz,4]+=weight*second_moment(raw,X,Z)
                        result[iz,5]+=weight*second_moment(raw,Z,Z)
                        result[iz,6]+=weight*third_moment(raw,X,X,X)
                        result[iz,7]+=weight*third_moment(raw,X,X,Z)
                        result[iz,8]+=weight*third_moment(raw,X,Z,Z)
                        result[iz,9]+=weight*third_moment(raw,Z,Z,Z)
    return result


@njit(cache=True, inline="always")
def interpolate_pencil_moments(radius: float, theta: float, R: float,
                               log_r: np.ndarray, hit: np.ndarray,
                               miss: np.ndarray, g: float, speed: np.ndarray,
                               band: int, q: np.ndarray) -> None:
    """Bilinearly interpolate the meridian moments into the supplied buffer.

    The radial coordinate is logarithmic. The angular coordinate and the
    crossing branch come from the first-entry pencil geometry.

    Returns
    -------
    None
        The ten interpolated moments occupy q.
    """
    branch,i,j,fr,fa,_,_=atlas_cell(radius,theta,R,log_r,hit.shape[2],miss.shape[2],g,speed[band])
    table=hit if branch else miss
    for moment in range(10):
        q[moment]=((1-fr)*((1-fa)*table[band,i,j,moment]+fa*table[band,i,j+1,moment])
            +fr*((1-fa)*table[band,i+1,j,moment]+fa*table[band,i+1,j+1,moment]))


@njit(cache=True, inline="always")
def expand_meridian_moments(q: np.ndarray, raw: np.ndarray) -> None:
    """Fill the even transverse entries of the full cubic moment vector.

    Reflection about the pencil meridian makes moments odd in its transverse
    coordinate zero. Recover the three remaining entries with the trace
    identities y² = 1 - x² - z², xy² = x - x³ - xz², and
    zy² = z - x²z - z³. The caller initializes the odd entries to zero.

    Returns
    -------
    None
        The full moment vector is written into raw.

    Examples
    --------
    A ray in the positive x direction has zero transverse variance.

    >>> raw = np.zeros(20)
    >>> expand_meridian_moments(np.array([1., 1., 0., 1., 0., 0., 1., 0., 0., 0.]), raw)
    >>> float(raw[7])
    0.0
    """
    raw[0]=q[0]
    raw[1]=q[1]
    raw[3]=q[2]
    raw[4]=q[3]
    raw[6]=q[4]
    raw[7]=q[0]-q[3]-q[5]
    raw[9]=q[5]
    raw[10]=q[6]
    raw[12]=q[7]
    raw[13]=q[1]-q[6]-q[8]
    raw[15]=q[8]
    raw[17]=q[2]-q[7]-q[9]
    raw[19]=q[9]
