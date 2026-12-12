r"""Fold of a first-entry profile with the water, the spectrum and the angular response of the OM.

Why
---
A profile of :mod:`lighthit.receiver_first` holds only geometry: the
cumulative direction moments :math:`F_{ij}(S)` of the first entries of a
pencil scattered once. The water enters through :math:`\mu_s` and
:math:`e^{-\mu_t S}` at every wavelength, the clock through the group
velocity :math:`v`, the OM through its spectral efficiency (in the weights
of the wavelengths) and its angular acceptance (a cubic polynomial in the
cosine to its axis). This module folds them, in time bins referred to the
emission of the pencil, and bounds the light beyond the table extent.

Notation
--------
==================================  ============================  =======================
symbol                              name in the code              unit
==================================  ============================  =======================
:math:`b`                           band (wavelength node)        1
:math:`\mu_{t,b}`                   ``extinction_per_m``          1/m
:math:`\mu_{s,b}`                   ``scattering_per_m``          1/m
:math:`v_b = c/n_{g,b}`             ``speed_m_per_ns``            m/ns
:math:`w_{b,f}`                     ``spectral_weights``          see below
:math:`F_{ij}(S)`                   ``profile.cumulative_m_inv``  m\ :sup:`-1`
:math:`Q_{f,ij}`                    ``charge``                    m\ :sup:`-2` per photon
:math:`C_{f,ij}(t)`                 ``cumulative``                m\ :sup:`-2` per photon
:math:`A(\eta) = \sum_n a_n\eta^n`  ``polynomial``                1
:math:`\eta = \hat\ell\cdot\hat d`  cosine to ``look``            1
==================================  ============================  =======================

The two source fields :math:`f = 0, 1` are the two terms of the Cherenkov
spectrum, :math:`dN/d\lambda \propto c_0/\lambda^2 + c_2/(\lambda^2 n^2)`:
:math:`w_{b,0}` is the quadrature weight of band :math:`b` times the
spectral efficiency of the OM over :math:`\lambda_b^2`, and :math:`w_{b,1}`
the same over :math:`\lambda_b^2 n_b^2`; the caller makes them from its
wavelength nodes, as the prompt route of :mod:`lighthit.prompt` does. The
source coefficients
:math:`c_0, c_2`, the photon yield and the effective area stay with the
caller.

Method
------
1. **Density in the path** (:func:`path_density`): :math:`dF/dS` from the
   monotone cubic (PCHIP) interpolant of :math:`F(S)`, at
   Gauss-Legendre nodes in every interval of the profile.
2. **Charge** (:func:`attenuated_prefix`): for every band

   .. math::
       Q_{f,ij} = \sum_b w_{b,f}\,\mu_{s,b}
       \int_{S_0}^{S_{max}} e^{-\mu_{t,b} S}\, \frac{dF_{ij}}{dS}\, dS .

3. **Time** (:func:`attenuated_at_paths`): the light that arrived by the
   time :math:`t` after the emission has the path :math:`S \le v_b t`, so

   .. math::
       C_{f,ij}(t) = \sum_b w_{b,f}\,\mu_{s,b}
       \int_{S_0}^{\min(v_b t,\, S_{max})} e^{-\mu_{t,b} S}\,
       \frac{dF_{ij}}{dS}\, dS ;

   the bins are its differences (:attr:`FoldedFirstEntry.bins`).
4. **Tail bound** (:func:`tail_bound`): the light beyond :math:`S_{max}`.
5. **Angular response** (:func:`acceptance_moment_weights`): the moments
   are contracted with the weights of a cubic acceptance and of the
   direction of the OM axis; the caller does it once per OM.

Approximations: the PCHIP derivative of the stored profile; time measured
from the emission of the pencil, without the transit time of the OM.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import roots_legendre

from .receiver_first import FirstEntryProfile


def acceptance_moment_weights(look: np.ndarray, polynomial: np.ndarray) -> np.ndarray:
    r"""Step 5: weights :math:`c_{ij}` with :math:`\langle A(\hat\ell\cdot\hat d)\rangle = \sum c_{ij} \langle d_x^i d_z^j\rangle`.

    The acceptance :math:`A(\eta) = a_0 + a_1\eta + a_2\eta^2 + a_3\eta^3`
    of the cosine :math:`\eta = \ell_x d_x + \ell_y d_y + \ell_z d_z`
    between the photon direction and the look :math:`\hat\ell` is expanded
    in :math:`d_x, d_y, d_z`. The profile is symmetric in :math:`y \to -y`,
    so odd powers of :math:`d_y` drop, and
    :math:`d_y^2 = 1 - d_x^2 - d_z^2` turns the even ones into the stored
    moments:

    .. math::
        \eta^2 &\to \ell_y^2 + (\ell_x^2 - \ell_y^2) d_x^2 + 2\ell_x\ell_z d_x d_z
        + (\ell_z^2 - \ell_y^2) d_z^2, \\
        \eta^3 &\to 3\ell_y^2(\ell_x d_x + \ell_z d_z)
        + \ell_x(\ell_x^2 - 3\ell_y^2) d_x^3 + 3\ell_z(\ell_x^2 - \ell_y^2) d_x^2 d_z \\
        &\quad + 3\ell_x(\ell_z^2 - \ell_y^2) d_x d_z^2 + \ell_z(\ell_z^2 - 3\ell_y^2) d_z^3 .

    Parameters
    ----------
    look : (3,) array
        Unit vector :math:`\hat\ell` of the accepted photon direction in
        the pencil frame (:math:`z` along the pencil, :math:`x` to the
        sphere centre). For an OM that looks along :math:`\hat a`, a photon
        entering head-on travels along :math:`-\hat a`.
    polynomial : (n,) array, n <= 4
        :math:`a_0, \dots, a_{n-1}`.

    Returns
    -------
    (10,) array
        :math:`c_{ij}` in the order of
        :data:`lighthit.receiver_first.MOMENT_POWERS`.

    Example
    -------
    A flat response weighs only the moment :math:`1`; :math:`A = \eta`
    along :math:`z` only :math:`d_z`:

    >>> acceptance_moment_weights(np.array([0.0, 0.0, 1.0]), np.array([1.0])).tolist()
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    >>> acceptance_moment_weights(np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0]))[:3].tolist()
    [0.0, 0.0, 1.0]
    """
    look=np.asarray(look,float)
    polynomial=np.asarray(polynomial,float)
    if (look.shape!=(3,) or not np.isfinite(look).all()
            or not np.isclose(np.linalg.norm(look),1.,rtol=0,atol=1e-12)):
        raise ValueError('one finite unit receiver look required')
    if (polynomial.ndim!=1 or not 1<=len(polynomial)<=4
            or not np.isfinite(polynomial).all()):
        raise ValueError('finite monomial acceptance of degree <=3 required')
    a=np.pad(polynomial,(0,4-len(polynomial)))
    x,y,z=look
    y2=y*y
    return np.array([a[0]+a[2]*y2,
        a[1]*x+3*a[3]*x*y2,a[1]*z+3*a[3]*z*y2,
        a[2]*(x*x-y2),2*a[2]*x*z,a[2]*(z*z-y2),
        a[3]*(x*x*x-3*x*y2),3*a[3]*z*(x*x-y2),
        3*a[3]*x*(z*z-y2),a[3]*(z*z*z-3*z*y2)])


@dataclass(frozen=True)
class FoldedFirstEntry:
    r"""Charge and cumulative light of one profile, by source field and moment.

    Attributes
    ----------
    time_edges_ns : (T,) array
        Times after the emission, ns.
    charge : (2, 10) array
        :math:`Q_{f,ij}` up to the table extent, m\ :sup:`-2` per photon
        and unit source coefficient.
    cumulative : (T, 2, 10) array
        :math:`C_{f,ij}(t)` at ``time_edges_ns``.
    tail_bound : (2,) array
        Bound of the absolute light beyond the extent, for each field and
        for every one of the ten moments, the all-time charge included.
        After the contraction with acceptance weights multiply it by
        :math:`\sum |c_{ij}|`.
    path_extent_m : float
        :math:`S_{max}`, m.
    quadrature_order : int
        Gauss-Legendre nodes per path interval.
    """
    time_edges_ns: np.ndarray
    charge: np.ndarray
    cumulative: np.ndarray
    tail_bound: np.ndarray
    path_extent_m: float
    quadrature_order: int

    @property
    def bins(self) -> np.ndarray:
        """Light in each time bin, ``(T - 1, 2, 10)``."""
        return np.diff(self.cumulative,axis=0)


@dataclass(frozen=True)
class PathDensity:
    r"""Step 1: :math:`dF/dS` at the Gauss nodes of every interval of the profile.

    Attributes
    ----------
    path_m : (P,) array
        Path grid :math:`S_n` of the profile, m.
    nodes_m : (P - 1, q) array
        Gauss-Legendre nodes in every interval, m.
    half_width_m : (P - 1,) array
        Half-widths :math:`(S_{n+1} - S_n)/2`, m.
    gauss_nodes, gauss_weights : (q,) arrays
        The rule on :math:`[-1, 1]`.
    density : (P - 1, q, 10) array
        :math:`dF_{ij}/dS` at the nodes, m\ :sup:`-2`.
    derivative : scipy.interpolate.PPoly
        :math:`dF/dS` as a function of :math:`S`, for partial intervals.
    """
    path_m: np.ndarray
    nodes_m: np.ndarray
    half_width_m: np.ndarray
    gauss_nodes: np.ndarray
    gauss_weights: np.ndarray
    density: np.ndarray
    derivative: object


def fold_first_entry(profile: FirstEntryProfile, *, extinction_per_m: np.ndarray,
                     scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray,
                     spectral_weights: np.ndarray, time_edges_ns: np.ndarray = (),
                     quadrature_order: int = 8) -> FoldedFirstEntry:
    r"""Charge, cumulative light in time and the tail bound of one profile (steps 1-4).

    Parameters
    ----------
    profile : FirstEntryProfile
        The geometry, :mod:`lighthit.receiver_first`.
    extinction_per_m, scattering_per_m : (B,) arrays
        :math:`\mu_t > 0` and :math:`0 \le \mu_s \le \mu_t` of every band, 1/m.
    speed_m_per_ns : (B,) array
        Group velocity :math:`v_b > 0`, m/ns.
    spectral_weights : (B, 2) array
        :math:`w_{b,f} \ge 0` (module docstring), without area or photon
        yield.
    time_edges_ns : (T,) array
        Increasing times after the emission, ns; none for the charge only.
    quadrature_order : int
        Gauss-Legendre nodes per interval; a higher order checks the fold
        apart from the quadratures of the profile. 16 against the default 8
        changes the charge by :math:`10^{-16}`
        (``scripts/glass_entry_settings.py fold``).

    Returns
    -------
    FoldedFirstEntry

    Example
    -------
    The charge of the moment :math:`1` is the attenuated integral of the
    profile:

    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.2, direction_cosine=0.0,
    ...                               g=0.9, max_path_m=10.0, path_nodes=16)
    >>> folded = fold_first_entry(profile, extinction_per_m=[0.1], scattering_per_m=[0.02],
    ...                           speed_m_per_ns=[0.22], spectral_weights=[[1.0, 0.0]],
    ...                           time_edges_ns=[0.0, 5.0, 50.0])
    >>> folded.charge.shape, folded.cumulative.shape
    ((2, 10), (3, 2, 10))
    >>> prefix = attenuated_prefix(path_density(profile, quadrature_order=8), extinction_per_m=0.1)
    >>> bool(folded.charge[0, 0] == 0.02 * prefix[-1, 0]), bool(folded.cumulative[-1, 0, 0] == folded.charge[0, 0])
    (True, True)
    """
    mu=np.asarray(extinction_per_m,float)
    mus=np.asarray(scattering_per_m,float)
    speed=np.asarray(speed_m_per_ns,float)
    weights=np.asarray(spectral_weights,float)
    times=np.asarray(time_edges_ns,float)
    if (mu.ndim!=1 or not len(mu) or mus.shape!=mu.shape or speed.shape!=mu.shape
            or weights.shape!=(len(mu),2) or not np.isfinite(mu).all()
            or not np.isfinite(mus).all() or not np.isfinite(speed).all()
            or not np.isfinite(weights).all() or np.any(mu<=0) or np.any(mus<0)
            or np.any(mus>mu) or np.any(speed<=0) or np.any(weights<0)):
        raise ValueError('positive extinction/speed, 0<=scattering<=extinction and nonnegative two-field weights required')
    if times.ndim!=1 or not np.isfinite(times).all() or (len(times) and (len(times)<2 or np.any(np.diff(times)<=0))):
        raise ValueError('provide no edges or increasing finite time edges')
    if isinstance(quadrature_order,(bool,np.bool_)) or not isinstance(quadrature_order,(int,np.integer)) or quadrature_order<2:
        raise ValueError('quadrature_order must be an integer >=2')

    # 1. dF/dS at the Gauss nodes
    density = path_density(profile, quadrature_order=quadrature_order)
    charge=np.zeros((2,10))
    cumulative=np.zeros((len(times),2,10))
    for band,(extinction,scattering,speed_band) in enumerate(zip(mu,mus,speed)):
        # 2. attenuated profile at the path nodes; its end gives the charge
        prefix = attenuated_prefix(density, extinction_per_m=extinction)
        charge+=weights[band,:,None]*scattering*prefix[-1]
        # 3. light that arrived by each time edge
        if len(times):
            value = attenuated_at_paths(density, prefix, extinction_per_m=extinction,
                                        path_m=times*speed_band)
            cumulative+=scattering*value[:,None,:]*weights[band,None,:,None]
    # 4. light beyond the table extent
    tail = tail_bound(profile, extinction_per_m=mu, scattering_per_m=mus, spectral_weights=weights)
    return FoldedFirstEntry(time_edges_ns=times.copy(), charge=charge, cumulative=cumulative,
                            tail_bound=tail, path_extent_m=float(density.path_m[-1]),
                            quadrature_order=int(quadrature_order))


def path_density(profile: FirstEntryProfile, *, quadrature_order: int) -> PathDensity:
    r"""Step 1: :math:`dF/dS` of the PCHIP interpolant at Gauss-Legendre nodes of every interval.

    The interval :math:`[S_n, S_{n+1}]` gets the nodes
    :math:`\bar S_n + h_n x_q`, :math:`h_n = (S_{n+1} - S_n)/2`. PCHIP keeps
    the interpolant monotone where :math:`F` is, so the density is not
    negative where the profile does not decrease.

    Parameters
    ----------
    profile : FirstEntryProfile
    quadrature_order : int
        Nodes per interval.

    Returns
    -------
    PathDensity

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(np.array([1.0, 2.0, 4.0]), np.outer([0.0, 1.0, 3.0], np.ones(10)),
    ...                          1.0, 2.0, 0.0, 0.0)
    >>> density = path_density(line, quadrature_order=2)
    >>> density.density.shape, np.round(density.density[:, :, 0], 12).tolist()
    ((2, 2, 10), [[1.0, 1.0], [1.0, 1.0]])
    """
    path=np.asarray(profile.path_m,float)
    derivative=PchipInterpolator(path,profile.cumulative_m_inv,axis=0).derivative()
    x,w=roots_legendre(quadrature_order)
    half=np.diff(path)/2
    nodes=(path[1:]+path[:-1])[:,None]/2+half[:,None]*x
    return PathDensity(path_m=path, nodes_m=nodes, half_width_m=half, gauss_nodes=x,
                       gauss_weights=w, density=derivative(nodes), derivative=derivative)


def attenuated_prefix(density: PathDensity, *, extinction_per_m: float) -> np.ndarray:
    r"""Step 2: :math:`\int_{S_0}^{S_n} e^{-\mu_t S}\,dF_{ij}` at every node :math:`S_n` of the profile.

    .. math::
        \int_{S_n}^{S_{n+1}} e^{-\mu_t S}\,\frac{dF}{dS}\,dS
        \approx h_n \sum_q w_q\, e^{-\mu_t S_{nq}}\, \frac{dF}{dS}(S_{nq}),

    summed from the first node.

    Parameters
    ----------
    density : PathDensity
        Step 1.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.

    Returns
    -------
    (P, 10) array
        Zero at the first node; the last row times :math:`\mu_s` is the
        charge of the band.

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(np.array([1.0, 2.0]), np.outer([0.0, 1.0], np.ones(10)),
    ...                          1.0, 2.0, 0.0, 0.0)
    >>> prefix = attenuated_prefix(path_density(line, quadrature_order=8), extinction_per_m=1.0)
    >>> round(float(prefix[-1, 0]), 12), round(float(np.exp(-1) - np.exp(-2)), 12)
    (0.232544157935, 0.232544157935)
    """
    increments=np.einsum('pq,pqm->pm',
                         density.half_width_m[:,None]*density.gauss_weights
                         *np.exp(-extinction_per_m*density.nodes_m),density.density)
    return np.concatenate((np.zeros((1,10)),np.cumsum(increments,axis=0)))


def attenuated_at_paths(density: PathDensity, prefix: np.ndarray, *, extinction_per_m: float,
                        path_m: np.ndarray) -> np.ndarray:
    r"""Step 3: :math:`\int_{S_0}^{S} e^{-\mu_t S'}\,dF_{ij}` at arbitrary paths :math:`S`.

    :math:`S` is clipped to the profile; the whole intervals below it come
    from ``prefix``, the partial one :math:`[S_n, S]` from a Gauss-Legendre
    rule of the same order on it.

    Parameters
    ----------
    density : PathDensity
        Step 1.
    prefix : (P, 10) array
        Step 2 with the same :math:`\mu_t`.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    path_m : (T,) array
        :math:`S = v t`, m.

    Returns
    -------
    (T, 10) array

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(np.array([1.0, 2.0]), np.outer([0.0, 1.0], np.ones(10)),
    ...                          1.0, 2.0, 0.0, 0.0)
    >>> density = path_density(line, quadrature_order=8)
    >>> prefix = attenuated_prefix(density, extinction_per_m=1.0)
    >>> value = attenuated_at_paths(density, prefix, extinction_per_m=1.0, path_m=np.array([0.5, 1.5, 9.0]))
    >>> np.round(value[:, 0], 12).tolist()
    [0.0, 0.144749281023, 0.232544157935]
    """
    path=density.path_m
    stop=np.clip(path_m,path[0],path[-1])
    index=np.clip(np.searchsorted(path,stop,side='right')-1,0,len(path)-2)
    width=(stop-path[index])/2
    partial_nodes=(stop+path[index])[:,None]/2+width[:,None]*density.gauss_nodes
    partial=np.einsum('tq,tqm->tm',width[:,None]*density.gauss_weights
                      *np.exp(-extinction_per_m*partial_nodes),density.derivative(partial_nodes))
    return prefix[index]+partial


def tail_bound(profile: FirstEntryProfile, *, extinction_per_m: np.ndarray,
               scattering_per_m: np.ndarray, spectral_weights: np.ndarray) -> np.ndarray:
    r"""Step 4: bound of the light of each field beyond the table extent :math:`S_{max}`.

    For every moment, :math:`|d_x^i d_z^j| \le 1` and

    .. math::
        \int_{S > S_{max}} e^{-\mu_t S}\,|dF_{ij}| \le e^{-\mu_t S_{max}}\, F_{00}(\infty)
        \le e^{-\mu_t S_{max}}\, \frac{2\pi\, p_{max}}{R},

    because the visible cap of the sphere from a distance :math:`D` has the
    solid angle :math:`2\pi(1 - \sqrt{1 - R^2/D^2}) \le 2\pi R^2/D^2`, so
    per collection area :math:`\pi R^2` at most :math:`2/D^2`, and along
    the pencil up to its entry :math:`\int d\ell/D^2 \le \pi/R`;
    :math:`p_{max} = (1+|g|)/(4\pi(1-|g|)^2)` is the largest value of the
    HG phase function. The bound is

    .. math::
        T_f = \sum_b w_{b,f}\, \mu_{s,b}\, e^{-\mu_{t,b} S_{max}}\, \frac{2\pi p_{max}}{R},

    and zero for a pencil that hits the sphere if :math:`S_{max}` reaches
    the tangent path, after which it has no order 1.

    Parameters
    ----------
    profile : FirstEntryProfile
    extinction_per_m, scattering_per_m : (B,) arrays
        1/m.
    spectral_weights : (B, 2) array

    Returns
    -------
    (2,) array
        :math:`T_f`, m\ :sup:`-2` per photon.

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> far = FirstEntryProfile(np.array([1.0, 2.0]), np.zeros((2, 10)), 1.0, 2.0, 0.0, 0.0)
    >>> bound = tail_bound(far, extinction_per_m=np.array([1.0]), scattering_per_m=np.array([0.5]),
    ...                    spectral_weights=np.array([[1.0, 0.0]]))
    >>> np.round(bound / (0.5 * np.exp(-2.0) / 2), 12).tolist()
    [1.0, 0.0]
    """
    mu=np.asarray(extinction_per_m,float)
    mus=np.asarray(scattering_per_m,float)
    weights=np.asarray(spectral_weights,float)
    path=np.asarray(profile.path_m,float)
    g=abs(profile.g)
    phase_max=(1+g)/(4*np.pi*(1-g)**2)
    geometry_bound=2*np.pi*phase_max/profile.receiver_radius_m
    tail=np.sum(weights*mus[:,None]*np.exp(-mu[:,None]*path[-1])*geometry_bound,axis=0)
    R=profile.receiver_radius_m
    r=profile.distance_m/R
    c=profile.direction_cosine
    if c>0 and r*np.sqrt((1-c)*(1+c))<=1 and path[-1]/R>=np.sqrt((r-1)*(r+1)):
        tail[:]=0.
    return tail
