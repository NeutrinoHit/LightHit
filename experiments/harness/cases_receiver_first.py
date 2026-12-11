"""Geometry-only first-entry rows, independently checked on a visible cap."""
import time

import numpy as np
from scipy.integrate import quad
from scipy.interpolate import PchipInterpolator

from .cases import case


def _cap_charge(r, theta, g, mu):
    rho, z = r*np.sin(theta), r*np.cos(theta)
    upper = z-np.sqrt(1-rho*rho) if z > 0 and rho < 1 else np.inf
    x, w = np.polynomial.legendre.leggauss(48)
    q, qw = (x+1)/2, w/2
    phi, pw = np.pi*(x+1), np.pi*w

    def integrand(ell):
        axial = z-ell
        distance = np.hypot(rho, axial)
        root = np.sqrt(distance**2-1+q*q)
        c = root/distance
        s = np.sqrt(np.maximum(0., 1-c*c))
        dz = c[:, None]*axial/distance+s[:, None]*rho/distance*np.cos(phi)
        phase = (1-g*g)/(4*np.pi*(1+g*g-2*g*dz)**1.5)
        entry = (distance**2-1)/(root+q)
        jac = q/(distance*root)
        return np.sum(np.exp(-mu*(ell+entry))*qw*jac*(phase@pw))/np.pi

    return quad(integrand, 0., upper, epsabs=1e-10, epsrel=2e-8)[0]


@case('first-entry-receiver', 'geometry-rows', kind='metrics',
      notes='Three geometry rows against independent first-flight cap integration; no event route or table interpolation')
def geometry_rows(ctx):
    from lighthit.receiver import SphereSurface
    from lighthit.receiver_first import first_entry_profile
    r, g, mu = 6., .9, .12
    rows = []
    x, w = np.polynomial.legendre.leggauss(8)
    for theta in (0., .7, 2.8):
        start = time.perf_counter()
        profile = first_entry_profile(SphereSurface(1.), distance_m=r,
                                      direction_cosine=np.cos(theta), g=g,
                                      max_path_m=r+200)
        build_seconds = time.perf_counter()-start
        p = profile.path_m
        half = np.diff(p)/2
        nodes = (p[:-1]+p[1:])[:, None]/2+half[:, None]*x
        derivative = PchipInterpolator(p, profile.cumulative_m_inv[:, 0]).derivative()
        value = np.sum(half[:, None]*w*np.exp(-mu*nodes)*derivative(nodes))
        reference = _cap_charge(r, theta, g, mu)
        rows.append(dict(theta_rad=theta, attenuated_m_inv=float(value),
                         cap_reference_m_inv=float(reference), relative_error=float(value/reference-1),
                         minimum_mass_increment=float(np.diff(profile.cumulative_m_inv[:, 0]).min()),
                         path_nodes=len(p), build_seconds=build_seconds))
    return dict(headline=dict(rows=len(rows),
                             maximum_relative_error=max(abs(v['relative_error']) for v in rows),
                             geometry_build_seconds=sum(v['build_seconds'] for v in rows)),
                rows=rows, g=g, extinction_times_radius=mu,
                event_route_changed=False)
