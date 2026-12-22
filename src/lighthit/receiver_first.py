r"""Order 1 at the glass: the profile of first entries of a pencil after one scattering.

Why
---
LightHit counts light where it first enters the glass sphere of an OM. For
order 1 (light scattered exactly once) the response of a photon pencil to a
sphere depends on the geometry (distance and angle of the sphere, its
radius), on the HG asymmetry :math:`g`, and on the water through
:math:`\mu_s e^{-\mu_t S}` only, where :math:`S` is the total path. The
geometry is therefore integrated once, as a cumulative profile in
:math:`S`, and the water and the spectrum are folded in later
(:mod:`lighthit.receiver_first_fold`). The order-1 tables of the routes
(:class:`lighthit.receiver_geometry.ReceiverGeometry`,
:class:`lighthit.receiver_first_atlas.FirstEntryAtlas`) are made of these
profiles: 130 per radius with the defaults of
:class:`~lighthit.receiver_geometry.ReceiverGeometryConfig` (33 angles of
pencils that hit, 97 that miss).

Why the glass
-------------
A table that counts light at a point at the centre of the OM counts light
that crosses the sphere region wherever it goes, including photons that
have already entered the glass, left it and returned, and its clock runs to
the centre, about :math:`R/v` later than the entry. At the
glass a photon is counted once, at its first entry, with the clock of that
entry: :math:`t = t_e + n_g S/c`. A pencil that hits the sphere stops there:
its first flight is cut at the entry, so it gives no order 1 after the
tangent path :math:`\sqrt{r^2 - R^2}`.

Geometry
--------
The pencil starts at the origin along :math:`\hat z`. The centre of the
sphere of radius :math:`R` lies in the :math:`xz` plane at distance
:math:`r` and angle :math:`\theta` from the pencil, :math:`x` pointing to
the centre side. Lengths are in units of :math:`R` inside the integrals,
so that one unit-sphere profile serves every radius:

.. math::
    S = R\,s, \qquad F(S) = F_1(s)/R

(path and cumulative profile of the unit sphere :math:`s, F_1`).

Notation
--------
=================================  ======================  ==================
symbol                             name in the code        unit
=================================  ======================  ==================
:math:`R`                          ``receiver_radius_m``   m
:math:`r`                          ``distance_m``          m
:math:`\cos\theta`                 ``direction_cosine``    1
:math:`g`                          ``g``                   1
:math:`S`                          ``path_m``              m
:math:`\hat d = (d_x, d_y, d_z)`   arrival direction       pencil frame
:math:`F_{ij}(S)`                  ``cumulative_m_inv``    m\ :sup:`-1`
:math:`s_f = r/R - 1`              ``front``               glass radii
:math:`s_t = \sqrt{(r/R)^2 - 1}`   ``tangent``             glass radii
:math:`s_e`                        ``entry``               glass radii
=================================  ======================  ==================

:math:`S` is the total path from the pencil start to the first entry,
:math:`s_e` the entry of a pencil that hits the sphere.

Method
------
The profile is the cumulative entry rate per unit area of the sphere's
cross-section, with the moments :math:`d_x^i d_z^j` of the arrival
direction (:data:`MOMENT_POWERS`):

.. math::
    F_{ij}(S) = \frac{1}{\pi R^2}\int_0^S dS' \int d\ell_2
    \Big|\frac{\partial\cos\alpha}{\partial\ell_2}\Big|
    \int_0^{2\pi} p(d_z)\, d_x^i d_z^j\, d\varphi ,

where the photon scatters after :math:`\ell_1 = S' - \ell_2`, flies
:math:`\ell_2` to the glass on the cone of half-angle :math:`\alpha` about
the line to the centre, and :math:`p` is the phase function
(derivation: :mod:`lighthit._receiver_first_numba`). A pencil of
:math:`N_\gamma` photons then gives :math:`N_\gamma\,\mu_s\int e^{-\mu_t S}\,dF_{ij}(S)`
entries per m\ :sup:`2`; times an effective area this is the detected
light.

1. **Pencil geometry** (:func:`pencil_geometry`): :math:`r/R`, the front
   :math:`s_f`, the tangent :math:`s_t`, whether the pencil hits and its
   entry :math:`s_e`.
2. **Path grid** (:func:`path_grid`): the cuts :math:`s_f, s_e, s_t,
   s_{max}` split the path range where the density is singular or ends;
   each piece gets ``path_nodes`` intervals.
3. **Cumulative moments** on the unit sphere
   (:func:`lighthit._receiver_first_numba.cumulative_entry_moments`).
4. **Physical units** (:func:`physical_profile`): :math:`S = R s`,
   :math:`F = F_1/R`.

The moments :math:`d_y^{2n}` are not stored: they follow from
:math:`d_x^2 + d_y^2 + d_z^2 = 1`, and odd powers of :math:`d_y` vanish by
the reflection :math:`y \to -y`; the ten moments suffice for any cubic
angular acceptance and any orientation of the OM
(:func:`lighthit.receiver_first_fold.acceptance_moment_weights`).

Approximations: single scattering in a homogeneous medium; a sphere that
absorbs every photon it receives; the total path :math:`S \le` ``max_path_m``
(the table extent; :func:`lighthit.receiver_first_fold.fold_first_entry`
bounds the tail beyond it).
``docs/receiver-first-entry.md`` has the figures and the checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .phase_functions import PhaseFunction, chosen_phase_function
from .receiver import SphereSurface

#: Powers :math:`(i, j)` of the ten stored moments :math:`d_x^i d_z^j`.
MOMENT_POWERS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1),
                (0, 2), (3, 0), (2, 1), (1, 2), (0, 3))


#: Nearest and farthest extra path node from the entry of a pencil that hits,
#: in units of the distance (:func:`entry_offsets`). Without these nodes the
#: light of a pencil aimed at the centre from 6 radii is 0.37 % off for
#: Fournier-Forand water (n = 1.10, slope 3.58), with them 1e-5
#: (``tests/test_phase_function_glass.py``).
NEAREST_ENTRY_NODE = 1e-10
FARTHEST_ENTRY_NODE = 3e-3


@dataclass(frozen=True)
class FirstEntryProfile:
    r"""Cumulative moments :math:`F_{ij}(S)` of the arrival direction of one pencil.

    The pencil points along the local :math:`z` axis and :math:`x` points to
    the side of the sphere centre. To get a response, fold the increments of
    ``cumulative_m_inv`` with :math:`\mu_s e^{-\mu_t S}`, the spectrum and
    the effective area (:func:`lighthit.receiver_first_fold.fold_first_entry`).
    The clock of a path is :math:`t_e + n_g S/c`, with no further shift; the
    transit time of the OM is separate.

    Attributes
    ----------
    path_m : (P,) array
        Increasing total paths :math:`S`, m, from the front :math:`r - R`.
    cumulative_m_inv : (P, 10) array
        :math:`F_{ij}(S)` in the order of :data:`MOMENT_POWERS`, m\ :sup:`-1`.
    receiver_radius_m : float
        :math:`R`, m.
    distance_m : float
        :math:`r`, m.
    direction_cosine : float
        :math:`\cos\theta`.
    g : float
        HG asymmetry; the mean cosine of another function.
    phase_function : lighthit.phase_functions.PhaseFunction or None
        The phase function; None is HG with ``g``.
    """
    path_m: np.ndarray
    cumulative_m_inv: np.ndarray
    receiver_radius_m: float
    distance_m: float
    direction_cosine: float
    g: float
    phase_function: PhaseFunction | None = None


@dataclass(frozen=True)
class PencilGeometry:
    r"""The pencil and the unit sphere (step 1); lengths in glass radii.

    Attributes
    ----------
    r : float
        :math:`r/R`.
    direction_cosine : float
        :math:`\cos\theta`.
    theta : float
        :math:`\theta = \arccos(\cos\theta)`, rad.
    rho : float
        Distance of the centre from the pencil line, :math:`(r/R)\sin\theta`.
    front : float
        :math:`s_f = r/R - 1`, the shortest path to the glass.
    tangent : float
        :math:`s_t = \sqrt{(r/R)^2 - 1}`, the path to the glass along a
        tangent line from the start.
    maximum : float
        :math:`s_{max}`, the table extent.
    hits : bool
        The pencil hits the sphere: :math:`\cos\theta > 0`, :math:`\rho \le 1`.
    entry : float
        :math:`s_e = (r/R)\cos\theta - \sqrt{1-\rho^2}` if the pencil hits,
        else NaN.
    """
    r: float
    direction_cosine: float
    theta: float
    rho: float
    front: float
    tangent: float
    maximum: float
    hits: bool
    entry: float


def first_entry_profile(surface: SphereSurface, *, distance_m: float, direction_cosine: float,
                        g: float | None = None, max_path_m: float, receiver: int = 0, path_nodes: int = 256,
                        path_order: int = 8, scatter_order: int = 16,
                        outgoing_boundary: bool = False,
                        phase_function: PhaseFunction | None = None) -> FirstEntryProfile:
    r"""Cumulative direction moments of the first entries of one pencil, scattered once.

    Parameters
    ----------
    surface : SphereSurface
        The glass; its radius ``surface.radius_m[receiver]`` is :math:`R`.
    distance_m : float
        :math:`r`, m; outside the glass, :math:`r > R`.
    direction_cosine : float
        :math:`\cos\theta` of the centre seen from the pencil start.
    g : float
        HG asymmetry, :math:`|g| < 1`.
    max_path_m : float
        Table extent :math:`S_{max}`, m: the largest total path, longer than
        the front :math:`r - R`. It is a numerical limit; the caller bounds
        the tail beyond it.
    receiver : int
        OM whose radius is used when ``surface`` has one radius per OM.
    path_nodes : int
        Intervals per piece of the path grid (step 2). Doubling the default
        changes the ten folded moments by :math:`3\times10^{-7}`
        (``scripts/glass_entry_settings.py profile``: synthetic medium,
        :math:`R = 0.216` m, three pencils at 6 and 20 radii).
    path_order : int
        Gauss-Legendre nodes per path interval (step 3); 16 against the
        default 8 changes them by :math:`4\times10^{-7}` (same script).
    scatter_order : int
        Gauss-Legendre nodes per unit panel of :math:`\ln\ell_2` (step 3);
        32 against the default 16 changes them by :math:`3\times10^{-15}`.
    outgoing_boundary : bool
        Allow a pencil that starts on the glass, :math:`r = R`, and leaves
        it, :math:`\cos\theta \le 0`: the first return of light that left
        the sphere (:mod:`lighthit.receiver_vertex`).
    phase_function : lighthit.phase_functions.PhaseFunction, optional
        Any phase function, in place of ``g``.

    Returns
    -------
    FirstEntryProfile

    Notes
    -----
    The defaults of the grid and of the two rules are those of the tables
    (:class:`lighthit.receiver_geometry.ReceiverGeometryConfig`). On a
    pencil 6 R away at :math:`\theta = 0.7` with :math:`g = 0.9` they give
    the ten folded moments within :math:`4\times10^{-6}` of the
    independent integral over the scattering point and the visible cap
    (``tests/test_receiver_first.py``).

    Example
    -------
    A pencil that passes the sphere at :math:`90^\circ`, 6 radii away:

    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.2, direction_cosine=0.0,
    ...                               g=0.9, max_path_m=10.0, path_nodes=16)
    >>> round(float(profile.path_m[0]), 12), profile.cumulative_m_inv.shape
    (1.0, (33, 10))
    >>> round(float(profile.cumulative_m_inv[-1, 0]), 4)
    0.0038
    """
    if not isinstance(surface, SphereSurface):
        raise ValueError('first-entry profiles require SphereSurface geometry')
    radius_m = float(surface.radius_m if surface.radius_m.ndim == 0
                     else surface.radius_m[receiver])
    on_glass = (outgoing_boundary and distance_m==radius_m and direction_cosine<=0)
    if not np.isfinite(distance_m) or (distance_m <= radius_m and not on_glass):
        raise ValueError('the source must be outside the receiver surface')
    if not np.isfinite(direction_cosine) or abs(direction_cosine) > 1:
        raise ValueError('direction_cosine must be finite and in [-1, 1]')
    phase = chosen_phase_function(g, phase_function)
    # g is the asymmetry of HG; for another function the mean cosine, which
    # only grades the path grid
    g, table = phase.kernel()
    if not np.isfinite(max_path_m) or max_path_m <= distance_m-radius_m:
        raise ValueError('max_path_m must exceed the glass path front')
    for name, value in (('path_nodes', path_nodes), ('path_order', path_order),
                        ('scatter_order', scatter_order)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < 2):
            raise ValueError(f'{name} must be an integer of at least 2')

    # 1. the pencil and the unit sphere
    pencil = pencil_geometry(distance_m/radius_m, direction_cosine=direction_cosine,
                             maximum=max_path_m/radius_m)
    # 2. path grid with the cuts at the front, the entry and the tangent
    paths = path_grid(pencil, g=g, path_nodes=path_nodes, sharp_peak=table is not None)
    # 3. cumulative moments on the unit sphere (the compiled kernel is imported
    #    here: Numba is optional, and lighthit imports this module without it)
    from ._receiver_first_numba import cumulative_entry_moments
    sx, sw = np.polynomial.legendre.leggauss(path_order)
    ex, ew = np.polynomial.legendre.leggauss(scatter_order)
    cumulative = cumulative_entry_moments(r=pencil.r, cosine=direction_cosine, paths=paths, g=g,
                                          sx=sx, sw=sw, ex=ex, ew=ew, table=table)
    # 4. metres
    physical = physical_profile(paths, cumulative, radius_m=radius_m)
    return FirstEntryProfile(path_m=physical.path_m, cumulative_m_inv=physical.cumulative_m_inv,
                             receiver_radius_m=radius_m, distance_m=float(distance_m),
                             direction_cosine=float(direction_cosine), g=float(g), phase_function=phase)


def pencil_geometry(r: float, *, direction_cosine: float, maximum: float) -> PencilGeometry:
    r"""Step 1: the front, the tangent and the entry of a pencil for the unit sphere.

    .. math::
        \rho = r\sqrt{(1-\cos\theta)(1+\cos\theta)}, \quad s_f = r - 1, \quad
        s_t = \sqrt{(r-1)(r+1)}, \quad s_e = r\cos\theta - \sqrt{1 - \rho^2},

    the last if the pencil hits, :math:`\cos\theta > 0` and :math:`\rho \le 1`.

    Parameters
    ----------
    r : float
        Distance of the centre, glass radii.
    direction_cosine : float
        :math:`\cos\theta`.
    maximum : float
        Table extent, glass radii.

    Returns
    -------
    PencilGeometry

    Example
    -------
    >>> pencil = pencil_geometry(5.0, direction_cosine=1.0, maximum=20.0)
    >>> pencil.hits, pencil.front, float(pencil.entry), round(float(pencil.tangent), 6)
    (True, 4.0, 4.0, 4.898979)
    """
    rho = r*np.sqrt((1-direction_cosine)*(1+direction_cosine))
    hits = bool(direction_cosine > 0 and rho <= 1)
    entry = r*direction_cosine-np.sqrt(max(0., 1-rho*rho)) if hits else np.nan
    return PencilGeometry(r=r, direction_cosine=direction_cosine,
                          theta=np.arccos(direction_cosine), rho=rho, front=r-1,
                          tangent=np.sqrt((r-1)*(r+1)), maximum=maximum, hits=hits, entry=entry)


def entry_offsets(r: float) -> np.ndarray:
    r"""Distances from the entry of the extra path nodes of a sharp forward peak, glass radii.

    They double from :data:`NEAREST_ENTRY_NODE` to :data:`FARTHEST_ENTRY_NODE`,
    both in units of the distance :math:`r`.

    Example
    -------
    >>> offsets = entry_offsets(5.0)
    >>> len(offsets), bool(offsets[1] / offsets[0] < 2.1)
    (25, True)
    """
    doublings = int(np.log2(FARTHEST_ENTRY_NODE / NEAREST_ENTRY_NODE))
    return r * np.geomspace(NEAREST_ENTRY_NODE, FARTHEST_ENTRY_NODE, doublings + 1)


def path_grid(pencil: PencilGeometry, *, g: float, path_nodes: int, sharp_peak: bool = False) -> np.ndarray:
    r"""Step 2: path grid of the unit sphere, split where the density changes its form.

    The cuts are :math:`s_f`, :math:`s_e` (a pencil that hits),
    :math:`s_t` and :math:`s_{max}`, clipped to :math:`[s_f, s_{max}]`. With
    :math:`x_n = n/N`, :math:`N` = ``path_nodes``, each piece
    :math:`[s_a, s_b]` gets

    * before the tangent: :math:`s_a + (s_b - s_a)\sin^2(\pi x_n/2)`, dense
      at both ends, where the density has integrable singularities;
    * after the tangent: :math:`s_a + \sigma\sinh(x_n\,\mathrm{arsinh}((s_b - s_a)/\sigma))`,
      uniform up to :math:`\sigma` and then logarithmic, for the slowly
      falling tail, with the width
      :math:`\sigma = 1 + r(1 - \cos\theta + \tfrac{1-|g|}{1+|g|}\sin\theta)`;
    * after the tangent of a pencil that hits: its two ends only (the
      profile is flat there).

    :math:`g` only grades the mesh; it changes no weight.

    With ``sharp_peak`` a pencil that hits gets the nodes
    :func:`entry_offsets` on both sides of :math:`s_e`. A photon scattered by
    a small :math:`\chi` on the way to the glass enters at
    :math:`|S - s_e| \propto \chi^2`, so a density
    :math:`p \propto \chi^{-1.4}` at small angles (Fournier-Forand) is an
    integrable power :math:`|S - s_e|^{-0.7}` there.

    Parameters
    ----------
    pencil : PencilGeometry
        Step 1.
    g : float
        HG asymmetry.
    path_nodes : int
        :math:`N`, intervals per piece.
    sharp_peak : bool
        Refine at the entry; used for every function but HG.

    Returns
    -------
    (P,) array
        Increasing paths, glass radii, from :math:`s_f` to :math:`s_{max}`.

    Example
    -------
    >>> pencil = pencil_geometry(5.0, direction_cosine=0.0, maximum=20.0)
    >>> grid = path_grid(pencil, g=0.9, path_nodes=4)
    >>> len(grid), float(grid[0]), float(grid[-1])
    (9, 4.0, 20.0)
    """
    x = np.linspace(0., 1., path_nodes+1)
    cuts = [pencil.front]
    if pencil.hits:
        cuts.append(pencil.entry)
    cuts.extend((pencil.tangent, pencil.maximum))
    cuts = np.unique(np.clip(cuts, pencil.front, pencil.maximum))
    pieces = []
    absolute_g = abs(g)
    sigma = 1+pencil.r*(1-np.cos(pencil.theta)
                        +(1-absolute_g)/(1+absolute_g)*np.sin(pencil.theta))
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        if lo >= pencil.tangent and pencil.hits:
            piece = np.array([lo, hi])
        elif lo >= pencil.tangent:
            piece = lo+sigma*np.sinh(np.arcsinh((hi-lo)/sigma)*x)
        else:
            piece = lo+(hi-lo)*np.sin(np.pi*x/2)**2
        pieces.append(piece)
    if sharp_peak and pencil.hits:
        offsets = entry_offsets(pencil.r)
        near = np.concatenate((pencil.entry-offsets, pencil.entry+offsets))
        pieces.append(near[(near > pencil.front) & (near < pencil.maximum)])
    return np.unique(np.concatenate(pieces))


@dataclass(frozen=True)
class PhysicalProfile:
    r"""Step 4: the profile in metres.

    Attributes
    ----------
    path_m : (P,) array
        Strictly increasing :math:`S`, m.
    cumulative_m_inv : (P, 10) array
        :math:`F_{ij}(S)`, m\ :sup:`-1`.
    """
    path_m: np.ndarray
    cumulative_m_inv: np.ndarray


def physical_profile(paths: np.ndarray, cumulative: np.ndarray, *,
                     radius_m: float) -> PhysicalProfile:
    r"""Step 4: :math:`S = R s` and :math:`F = F_1/R`, keeping the paths strictly increasing.

    Distinct unit-sphere nodes can round to the same float after the
    multiplication by :math:`R`. The integral is done on the unit-sphere
    grid, with its cuts; of equal physical paths the last cumulative value
    is kept, so no light of a short interval is lost. The first node keeps
    its exact zero, and the first representable interval carries all the
    light up to it.

    Parameters
    ----------
    paths : (P,) array
        Unit-sphere paths :math:`s`.
    cumulative : (P, 10) array
        :math:`F_1(s)`, per glass radius.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    PhysicalProfile

    Example
    -------
    >>> s = np.array([1.0, 1.0 + 1e-17, 2.0])
    >>> profile = physical_profile(s, np.array([[0.0], [1.0], [3.0]]), radius_m=0.5)
    >>> profile.path_m.tolist(), profile.cumulative_m_inv.ravel().tolist()
    ([0.5, 1.0], [0.0, 6.0])
    """
    path_m = paths*radius_m
    if np.any(np.diff(path_m) == 0):
        _, first = np.unique(path_m, return_index=True)
        keep = np.r_[first[1:]-1, len(paths)-1]
        keep[0] = 0
        path_m, cumulative = path_m[keep], cumulative[keep]
    return PhysicalProfile(path_m, cumulative/radius_m)
