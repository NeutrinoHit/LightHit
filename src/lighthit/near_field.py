r"""Order :math:`\ge 2` of source points inside the radial minimum of the RTE cache.

Why
---
The prepared tables start at the radial minimum :math:`R` (3 m for the cache
in docs/transport-kernel.md). The shower and muon routes exclude closer
points from their ordinary order >=2 sums. Here the original elements
supply those missing portions. Orders 0 and 1 use physical space and
are unaffected. For the primary, the shell cut uses fitted chords, while
the correction integrates original steps, so the two sets of points differ
slightly; the clamp below is a bounded estimate of the light of the added
set, not an exact complement of the excluded one.

Notation
--------
======================  =======================================  =====
symbol                  name in the code                         unit
======================  =======================================  =====
:math:`L`               element length, ``length_m``             m
:math:`s,z`             distance along the element               m
                        (``start_m``, ``end_m``), OM projection
                        ``z_m``
:math:`\rho,u`          impact ``rho_m``, z minus s ``u_m``      m
:math:`r,R`             actual distance, radial minimum          m
:math:`v`               band speed, ``bundle["speed"]``          m/ns
:math:`\alpha`          emission clock ``alpha_ns_per_m``,       ns/m
                        (end time - start time)/L
:math:`t_c`             emission time at the closest             ns
                        approach minus the OM time origin,
                        ``t_c_ns``
:math:`\omega`          angular frequency, ``omega``             1/ns
:math:`c_0/L`           light per unit length, ``yield_per_m``   nm/m
:math:`w_i`             Gauss weight of node :math:`u_i`         m
:math:`G_b(r)`          band response without flight phase       pe/nm
======================  =======================================  =====

``acceptance_alpha`` in the code is the acceptance coefficient table of
the OM (:meth:`lighthit.transport.TransportKernel.acceptance`), a different
quantity from the emission clock :math:`\alpha`.

Method
------
1. **Portions** (:func:`near_portions`). Solve
   :math:`\rho^2+(z-s)^2<R^2` on the finite element.
2. **Cones** (:func:`_radiating`, :func:`_frame`). At each wavelength keep
   the actual direction and positive yield of each open cone. Express the
   OM look in the element frame.
3. **Clamp** (:func:`near_field_ge2`). Integrate by Gauss panels with
   :math:`G_b(r)\simeq G_b(R)` along the same directions, including the
   flight and emission phase :math:`e^{i\omega(r/v+t_c-\alpha u)}`
   at the actual distance r:

   .. math::
       S(\omega) = \frac{c_0}{L}\, e^{i\omega t_c}
       \sum_i w_i\, e^{-i\omega\alpha u_i}\, g(u_i, \omega),

   where :math:`g` is the point response of
   :func:`lighthit.muon.track_ge2_primitive.cone_band_values` and the charge
   of an OM is :math:`Q = \mathrm{Re}\, S(0)`, summed over its portions
   (:func:`_sum_by_om`).
4. **Add** (:func:`add_near_field`). Record every affected OM and its
   charge in near_field metadata and issue a RuntimeWarning naming the OMs.
   Add charge on detailed receivers and bins on active detailed receivers.

Bound
-----
Two local scatterings within distance r have probability of order
:math:`r^2`, compensating the :math:`r^{-2}` geometric dilution of direct
light. This motivates a finite, slowly varying limit near the source.
It does not prove a flat response. At fixed directions the point error
is exactly :math:`|G_b(r)-G_b(R)|` since the phase has unit modulus.
For a differentiable continuation it is at most
:math:`(R-r)\sup_{[r,R]}|\partial_r G_b|`, zero on the boundary.
Integrating the bound against the nonnegative source density and summing
bands bounds the spectrum by the triangle inequality. The tables alone
cannot supply the derivative below R. See docs/transport-kernel.md,
"Near passes", and docs/muon-primary-transport.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import factorial
import warnings

import numpy as np
from numba import get_num_threads
from ._jit import njit

from ._directional_numba import wigner_start_norms
from .muon.track_ge2_primitive import cone_angular_rows, cone_band_values
from .sources import SpectralLightElements

if TYPE_CHECKING:
    from .transport import HybridTransportResponse, TransportKernel

#: Index of the order >= 2 component on the last axis of
#: ``HybridTransportResponse.charge_components_pe`` and ``components_pe``
#: (components are orders 0, 1 and >= 2).
ORDER_GE2 = 2


@dataclass(frozen=True)
class NearRule:
    """Numerical settings of the near-field integral.

    The Gauss resolution is measured in docs/muon-primary-transport.md,
    "Near passes" (``scripts/measure_primary_panels.py``).

    Attributes
    ----------
    panel_m : float
        Maximum width of a Gauss panel, m. Panels of 5 cm with 6 nodes agree
        with panels of half the width and twice the order to a relative
        spectral error below 2e-15.
    order : int
        Gauss-Legendre nodes per panel, same measurement.
    axial_m : float
        Impact, m, below which the line is taken to pass through the OM
        centre and is displaced transversely by this amount. One nm is far
        below any length of the problem and far above the rounding of a 1 m
        coordinate (1e-16 m). With this displacement the relative spectral
        error of the panel rule at zero impact is 6.95e-16 (same
        measurement).
    node_error : float
        Relative quadrature error of the highest harmonic below which a short
        portion takes fewer than ``order`` nodes (:func:`_node_orders`).
    frequency_atol_per_ns : float
        Absolute tolerance, 1/ns, when the bundle frequencies are compared
        with those of the response. The same value is used for the folded
        pack (docs/computation.md).
    """
    panel_m: float = .05
    order: int = 6
    axial_m: float = 1e-9
    node_error: float = 1e-8
    frequency_atol_per_ns: float = 1e-12


RULE = NearRule()

#: Quadrature nodes per block of one thread. The angular rows of a block take
#: ``8 (L + 1) K`` bytes per node, 5 MB for the L = 32, K = 10 tables.
BLOCK_POINTS = 2048


class Portion(NamedTuple):
    """One interval of an element, with endpoints measured from its start.

    Attributes
    ----------
    element : int
        Index of the element in the source.
    start_m, end_m : float
        :math:`s_0 < s_1`, m from the element start.
    """
    element: int
    start_m: float
    end_m: float


@dataclass
class NearFieldGe2:
    """Clamped order >=2 of the near source portions, per OM.

    Attributes
    ----------
    oms : (n,) int array
        OM indices that have near source points.
    charge_pe : (N,) array
        Clamped order >=2 charge :math:`Q = \\mathrm{Re}\\, S(0)` of every OM, pe.
    spectrum_pe : (W, N) array
        :math:`S(\\omega)` relative to ``time_origin_ns``, pe.
    metadata : dict
        Radius, OMs, charges and settings of the run.
    """
    oms: np.ndarray
    charge_pe: np.ndarray
    spectrum_pe: np.ndarray
    metadata: dict = field(default_factory=dict)


def near_portions(positions_m: np.ndarray, source: SpectralLightElements,
                  radius_m: float) -> dict[int, list[Portion]]:
    r"""Element portions inside the sphere around each OM (step 1).

    The element is :math:`x(s) = x_0 + s\,\hat d`, :math:`0 \le s \le L`. With
    :math:`\Delta` the vector from :math:`x_0` to the OM,
    :math:`z = \Delta\cdot\hat d` and :math:`\rho^2 = |\Delta|^2 - z^2`, the
    point is inside the sphere when :math:`\rho^2 + (z-s)^2 < R^2`, that is

    .. math::
        z - \sqrt{R^2-\rho^2} < s < z + \sqrt{R^2-\rho^2},

    intersected with :math:`[0, L]`. A line with :math:`\rho \ge R` misses
    the sphere. A midpoint farther than :math:`R + L/2` cannot contribute by
    the triangle inequality, so only the nearer elements are solved.

    Parameters
    ----------
    positions_m : (N, 3) array
        OM centres, m.
    source : SpectralLightElements
        Finite straight elements.
    radius_m : float
        Sphere radius R in m.

    Returns
    -------
    dict
        OM index to the positive-length portions (element, s0, s1) in m. OMs
        without a portion are absent.

    Example
    -------
    An OM on the axis of a 4 m element at s = 2 m, with R = 1 m, has the
    portion 2 - 1 to 2 + 1:

    >>> from lighthit.direct_ring import example_step
    >>> source = example_step(length_m=4.)
    >>> part = near_portions(np.array([[0., 0., 2.]]), source, 1.)[0][0]
    >>> float(part.start_m), float(part.end_m)
    (1.0, 3.0)

    An OM 1 m off the axis, R = 1 m: the line only touches the sphere
    (:math:`\rho = R`), so no portion of positive length remains:

    >>> near_portions(np.array([[1., 0., 2.]]), source, 1.)
    {}
    """
    from scipy.spatial import cKDTree
    positions = np.asarray(positions_m, float)
    start = np.asarray(source.start_m, float)
    direction = np.asarray(source.direction, float)
    length = np.asarray(source.length_m, float)
    middle = start + 0.5 * length[:, None] * direction
    tree = cKDTree(positions)
    nearest, _ = tree.query(middle, k=1)
    candidates = np.flatnonzero(nearest < radius_m + 0.5 * length)
    portions = {}
    for index in candidates:
        reach = radius_m + 0.5 * length[index]
        for om in tree.query_ball_point(middle[index], reach):
            delta = positions[om] - start[index]
            z = float(delta @ direction[index])
            rho2 = max(float(delta @ delta) - z * z, 0.)
            if rho2 >= radius_m * radius_m:
                continue
            half = np.sqrt(radius_m * radius_m - rho2)
            s0, s1 = max(z - half, 0.), min(z + half, float(length[index]))
            if s1 > s0:
                portions.setdefault(int(om), []).append(Portion(int(index), s0, s1))
    return portions


def _harmonics(source, index, wavelength_nm, phase_index, degree):
    r"""Spectral cone harmonics per unit coefficient0, shape (element, band, degree + 1).

    Frank-Tamm: a step with the coefficients :math:`c_0` and :math:`c_2`
    (``coefficient0``, ``coefficient2``; :math:`c_2 < 0`) emits
    :math:`c_0 (1 + c_2/(c_0 n^2))/\lambda^2 = (c_0 + c_2/n^2)/\lambda^2`
    photons per nm on the cone :math:`\cos\theta_c = 1/(\beta n)`, which
    exists only for :math:`\beta n > 1`. The axial harmonic of degree
    :math:`\ell` per unit :math:`c_0` is

    .. math::
        h_\ell = \sqrt{\tfrac{2\ell+1}{4\pi}}\, P_\ell\!\left(\tfrac{1}{\beta n}\right)
        \frac{1 + c_2/(c_0 n^2)}{\lambda^2}.

    A frozen cone uses its reference index for :math:`n` in both factors.
    A band with :math:`\beta n \le 1` or a non-positive yield gives zeros.
    For :math:`c_0 = 0` the ratio :math:`c_2/c_0` is set to 0 (no division by
    zero); the harmonics are then those of :math:`c_2 = 0`, and the step has
    no light because the integral multiplies them by :math:`c_0/L = 0`.

    Parameters
    ----------
    source : SpectralLightElements
        Elements with ``beta``, ``coefficient0``, ``coefficient2``,
        ``cone_model`` and ``reference_phase_index``.
    index : int or (E,) int array
        Elements to evaluate.
    wavelength_nm : (B,) array
        Band wavelengths :math:`\lambda`, nm.
    phase_index : (B,) array
        Phase index :math:`n` of each band.
    degree : int
        Highest degree :math:`\ell`.

    Returns
    -------
    (E, B, degree + 1) array
        :math:`h_\ell`, 1/nm\ :sup:`2`.

    Example
    -------
    A step with :math:`\beta = 1`, :math:`c_2 = 0` at :math:`\lambda = 2` nm
    and :math:`n = 2`: degree 0 is :math:`1/(\sqrt{4\pi}\cdot 4) = 0.0705`
    (:math:`P_0 = 1`, yield :math:`1/\lambda^2 = 1/4`):

    >>> from types import SimpleNamespace
    >>> step = SimpleNamespace(beta=[1.], coefficient0=[1.], coefficient2=[0.],
    ...                        cone_model="spectral", reference_phase_index=1.36)
    >>> h = _harmonics(step, 0, np.array([2.]), np.array([2.]), degree=1)
    >>> h.shape, round(float(h[0, 0, 0]), 4)
    ((1, 1, 2), 0.0705)
    """
    from scipy.special import eval_legendre
    index = np.atleast_1d(np.asarray(index, np.int64))
    ell = np.arange(degree + 1)
    norm = np.sqrt((2 * ell + 1) / (4 * np.pi))
    beta = np.asarray(source.beta, float)[index]
    c0 = np.asarray(source.coefficient0, float)[index]
    c2 = np.asarray(source.coefficient2, float)[index]
    has_light = c0 > 0
    c0_safe = np.where(has_light, c0, 1.)
    ratio = np.where(has_light, c2 / c0_safe, 0.)
    frozen = source.cone_model == "frozen"
    out = np.zeros((len(index), len(wavelength_nm), degree + 1))
    for band, (wavelength, phase) in enumerate(zip(wavelength_nm, phase_index)):
        cone_phase = source.reference_phase_index if frozen else phase
        yield_ = (1 + ratio / cone_phase ** 2) / wavelength ** 2
        ok = (beta * cone_phase > 1) & (yield_ > 0)
        if np.any(ok):
            out[ok, band] = norm[None, :] * eval_legendre(
                ell[None, :], 1 / (beta[ok, None] * cone_phase)) * yield_[ok, None]
    return out


@dataclass(frozen=True)
class _Radiating:
    """Parallel arrays of the portions with at least one open, bright band."""
    om: np.ndarray
    element: np.ndarray
    start_m: np.ndarray
    end_m: np.ndarray
    harmonics: np.ndarray


def _radiating(portions, source, kernel, *, degree):
    """Step 2. Gather the harmonics and discard rows with no light at any node."""
    om = np.array([om for om, parts in portions.items() for _ in parts], np.int64)
    flat = [part for parts in portions.values() for part in parts]
    element = np.array([part.element for part in flat], np.int64)
    start_m = np.array([part.start_m for part in flat], float)
    end_m = np.array([part.end_m for part in flat], float)
    wave = kernel.wavelength.wavelength_nm
    harmonics = _harmonics(source, element, wavelength_nm=wave,
                           phase_index=kernel.medium.sample(wave)["phase_index"], degree=degree)
    keep = np.any(harmonics.reshape(len(flat), -1) != 0, axis=1)
    return _Radiating(om=om[keep], element=element[keep], start_m=start_m[keep], end_m=end_m[keep],
                      harmonics=np.ascontiguousarray(harmonics[keep]))


@dataclass(frozen=True)
class _Frame:
    """Axial projection and impact in metres and the unit OM look in the track frame."""
    z_m: np.ndarray
    rho_m: np.ndarray
    looks: np.ndarray


def _frame(rows, source, detector):
    r"""Axial projection z, impact rho and OM look in the frame of each element (step 2).

    With :math:`\hat d` the element direction and :math:`\Delta` the vector
    from its start to the OM centre,

    .. math::
        z = \Delta\cdot\hat d, \qquad
        \hat e_x = \frac{\Delta - z\hat d}{\rho}, \qquad
        \hat e_y = \hat d \times \hat e_x, \qquad
        \hat e_z = \hat d,

    with :math:`\rho = |\Delta - z\hat d|`. The look is
    :math:`-\hat n_{OM}` written in this basis: the OM sees light that
    travels against its orientation, the convention of every caller
    (``-detector.orientations``).

    Where :math:`\rho` is below ``RULE.axial_m`` the line goes through the OM
    centre and :math:`\hat e_x` is not defined; then any transverse axis
    works. The coordinate axis least aligned with :math:`\hat d` has a
    projection of at most :math:`1/\sqrt{3}`, leaving a transverse norm of
    at least :math:`\sqrt{2/3}`, and :math:`\rho` is set to ``RULE.axial_m``.

    Parameters
    ----------
    rows : _Radiating
        Portions (OM and element indices).
    source : SpectralLightElements
        Elements with ``start_m`` and ``direction``.
    detector : DetectorArray
        OM ``positions_m`` and unit ``orientations``.

    Returns
    -------
    _Frame
        ``z_m`` (n,) and ``rho_m`` (n,) in m, ``looks`` (n, 3).
    """
    index, om = rows.element, rows.om
    positions = np.asarray(detector.positions_m, float)
    axis = np.asarray(source.direction, float)[index]
    delta = positions[om] - np.asarray(source.start_m, float)[index]
    z = np.einsum("ij,ij->i", delta, axis)
    radial = delta - z[:, None] * axis
    rho = np.linalg.norm(radial, axis=1)
    through = rho < RULE.axial_m
    if np.any(through):
        trial = np.eye(3)[np.argmin(abs(axis[through]), axis=1)]
        radial[through] = trial - np.einsum("ij,ij->i", trial, axis[through])[:, None] * axis[through]
        rho[through] = RULE.axial_m
    ex = radial / np.linalg.norm(radial, axis=1)[:, None]
    ey = np.cross(axis, ex)
    normal = np.asarray(detector.orientations, float)[om]
    looks = -np.stack([np.einsum("ij,ij->i", normal, ex), np.einsum("ij,ij->i", normal, ey),
                       np.einsum("ij,ij->i", normal, axis)], axis=1)
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.):
        raise ValueError("detector orientations must be unit vectors")
    return _Frame(z, rho, looks)


@dataclass(frozen=True)
class _Nodes:
    """Concatenated coordinates, Gauss weights in metres and offsets of each portion."""
    u_m: np.ndarray
    weights_m: np.ndarray
    first: np.ndarray


def _node_orders(rows, frame, *, bandwidth, clock_ns_per_m, panel_m, order):
    r"""Gauss nodes per panel of every portion: fewer on portions short against their distance (step 3).

    Along a portion of one panel the integrand turns by at most :math:`2h`,

    .. math::
        2h = (s_1 - s_0)\left(\frac{L + L_A}{r_{min}} + \omega_{max}\,
        \big(|\alpha| + 1/v_{min}\big)\right),

    from the highest angular harmonic at the closest distance :math:`r_{min}`
    of the portion and from the phase at the highest frequency. The n-node
    rule integrates :math:`e^{ihx}` on [-1, 1] with the error
    :math:`2^{2n}(n!)^4 h^{2n}/\big((2n+1)((2n)!)^3\big)` of its length; the
    smallest n below ``RULE.node_error`` is taken, at most ``order``. Longer
    portions keep ``order`` nodes per panel.

    Returns
    -------
    (n,) int array

    Example
    -------
    Portions of 1 mm, 1 cm and 1 m at 1 m from the OM, static light, 35 harmonics:

    >>> from types import SimpleNamespace
    >>> rows = SimpleNamespace(start_m=np.zeros(3), end_m=np.array([0.001, 0.01, 1.]))
    >>> frame = SimpleNamespace(rho_m=np.ones(3), z_m=np.zeros(3))
    >>> _node_orders(rows, frame, bandwidth=35, clock_ns_per_m=np.zeros(3), panel_m=.05, order=6).tolist()
    [2, 3, 6]
    """
    span = rows.end_m - rows.start_m
    axial = np.maximum(0., np.maximum(rows.start_m - frame.z_m, frame.z_m - rows.end_m))
    nearest = np.hypot(frame.rho_m, axial)
    h = span / 2 * (bandwidth / nearest + clock_ns_per_m)
    orders = np.full(len(span), int(order))
    for n in range(int(order) - 1, 1, -1):
        error = 2. ** (2 * n) * factorial(n) ** 4 / ((2 * n + 1) * factorial(2 * n) ** 3) * h ** (2 * n)
        orders[(span <= panel_m) & (error < RULE.node_error)] = n
    return orders


def _nodes(rows, z_m, *, panel_m, orders):
    r"""Gauss panels along each portion, in :math:`u = z - s`.

    The portion :math:`s_0 \le s \le s_1` maps to :math:`u` from
    :math:`z - s_1` to :math:`z - s_0`, in increasing :math:`u`. It is cut
    into :math:`\lceil (s_1 - s_0)/\text{panel}\rceil` panels (at least one).
    On a panel with half-width :math:`h` the nodes are
    :math:`u_a + h(x_j + 1)` and the weights :math:`h\,w_j`, with
    :math:`x_j, w_j` the Gauss-Legendre rule on [-1, 1].

    Parameters
    ----------
    rows : _Radiating
        Portions (``start_m``, ``end_m``).
    z_m : (n,) array
        OM projection :math:`z` of each portion, m.
    panel_m : float
        Maximum panel width, m.
    orders : (n,) int array
        Nodes per panel of each portion (:func:`_node_orders`).

    Returns
    -------
    _Nodes
        The nodes of portion k are ``u_m[first[k]:first[k + 1]]``.
    """
    span = rows.end_m - rows.start_m
    panels = np.maximum(1, np.ceil(span / panel_m).astype(np.int64))
    first = np.r_[0, np.cumsum(panels * orders)].astype(np.int64)
    u, w = np.empty(first[-1]), np.empty(first[-1])
    for count, order in np.unique(np.column_stack((panels, orders)), axis=0):
        same = np.flatnonzero((panels == count) & (orders == order))
        x, gauss = np.polynomial.legendre.leggauss(int(order))
        half = span[same] / (2 * count)
        # nodes of all panels of one portion, in units of the half-width from its low end
        offsets = (2 * np.arange(count)[:, None] + x + 1).ravel()
        target = first[same][:, None] + np.arange(len(offsets))
        u[target] = (z_m[same] - rows.end_m[same])[:, None] + half[:, None] * offsets
        w[target] = half[:, None] * np.tile(gauss, count)
    return _Nodes(u, w, first)


def _portion_spectra(rows, frame, source, kernel, *, bundle, origins_ns, weights, panel_m, order):
    r"""Step 3. :math:`S(\omega)` of every portion, in parallel, on the OM clock.

    Per portion, with :math:`\alpha = (t_{end} - t_{start})/L`,
    :math:`c_0/L` and :math:`t_c = t_{start} + z\alpha - t_0` (``t_0`` the
    time origin of the OM), the sum of the module docstring (step 3) is
    evaluated block by block (:func:`_add_block`).

    Parameters
    ----------
    rows : _Radiating
    frame : _Frame
        :func:`_frame` of ``rows``.
    source : SpectralLightElements
    kernel : TransportKernel
    bundle : dict
        The order >=2 tables, see :func:`near_field_ge2`.
    origins_ns : (N,) array
        Time origin of each OM, ns.
    weights : (B,) array
        :math:`w_b\eta_b`, nm.
    panel_m, order : float, int
        Gauss panels, see :func:`_nodes`.

    Returns
    -------
    (n, W) complex array
        :math:`S(\omega)` of each row, pe.
    """
    index, om = rows.element, rows.om
    length_m = np.asarray(source.length_m, float)[index]
    start_ns = np.asarray(source.start_ns, float)[index]
    alpha_ns_per_m = (np.asarray(source.end_ns, float)[index] - start_ns) / length_m
    yield_per_m = np.asarray(source.coefficient0, float)[index] / length_m
    t_c_ns = start_ns + frame.z_m * alpha_ns_per_m - origins_ns[om]
    orders = _node_orders(
        rows, frame, bandwidth=int(bundle["degree"]) + int(bundle["acceptance_degree"]),
        clock_ns_per_m=np.max(np.abs(bundle["omega"])) * (np.abs(alpha_ns_per_m) + 1 / np.min(bundle["speed"])),
        panel_m=panel_m, order=order)
    nodes = _nodes(rows, frame.z_m, panel_m=panel_m, orders=orders)
    areas = np.broadcast_to(np.asarray(kernel.detector.effective_area_m2, float), origins_ns.shape)
    points = _PointRows(
        portion=np.repeat(np.arange(len(om)), np.diff(nodes.first)), u_m=nodes.u_m,
        # (c_0/L) w_q and the emission time t_c - alpha u_q of every node
        weight=nodes.weights_m * np.repeat(yield_per_m * areas[om], np.diff(nodes.first)),
        emission_ns=np.repeat(t_c_ns, np.diff(nodes.first)) - nodes.u_m * np.repeat(alpha_ns_per_m, np.diff(nodes.first)))
    spectra = np.zeros((len(om), len(bundle["omega"])), complex)
    tables = _ClampedTables.of(bundle, weights=weights, alpha=np.asarray(kernel.acceptance()["alpha"], float))
    # Blocks of whole portions: each thread writes its own rows of ``spectra``.
    cuts = _portion_blocks(nodes.first, BLOCK_POINTS)
    with ThreadPoolExecutor(max(1, min(get_num_threads(), len(cuts) - 1))) as pool:
        list(pool.map(lambda block: _add_block(spectra, points, slice(nodes.first[block[0]], nodes.first[block[1]]),
                                               frame=frame, harmonics=rows.harmonics, tables=tables),
                      zip(cuts[:-1], cuts[1:])))
    return spectra


@dataclass(frozen=True)
class _PointRows:
    """The quadrature nodes of all portions: portion index, u (m), weight and emission time (ns)."""
    portion: np.ndarray
    u_m: np.ndarray
    weight: np.ndarray
    emission_ns: np.ndarray


@dataclass(frozen=True)
class _ClampedTables:
    r"""The table bundle of one near pass, with :math:`w_b\eta_b` and the acceptance coefficients."""
    bundle: dict
    weights: np.ndarray
    alpha: np.ndarray
    log_r: np.ndarray
    start_norm: np.ndarray

    @classmethod
    def of(cls, bundle, *, weights, alpha):
        return cls(bundle=bundle, weights=weights, alpha=alpha, log_r=np.asarray(bundle["log_r"], float),
                   start_norm=wigner_start_norms(int(bundle["acceptance_degree"])))


def _portion_blocks(first, points):
    """Cuts of the portions into consecutive blocks of about ``points`` nodes (one portion at least).

    >>> _portion_blocks(np.array([0, 6, 12, 18, 24]), 12).tolist()
    [0, 2, 4]
    """
    starts = np.arange(0, first[-1], points)
    return np.unique(np.r_[np.searchsorted(first, starts), len(first) - 1])


def _add_block(spectra, points, block, *, frame, harmonics, tables):
    r"""Step 3 for one block of nodes: :math:`g(u_q, \omega)` by matrix products, then the phases.

    Every node takes the table at :math:`\max(r, R)`; inside the sphere this
    is the first knot, so one coefficient matrix per band serves all nodes.
    The phase :math:`\omega(r/v_b + t_c - \alpha u_q)` uses the actual r.
    """
    bundle, log_r = tables.bundle, tables.log_r
    portion, u = points.portion[block], points.u_m[block]
    rho = frame.rho_m[portion]
    radius = np.hypot(rho, u)
    log_radius = np.maximum(np.log(radius), log_r[0])
    inside = log_radius <= log_r[-1]
    interval = np.clip(np.searchsorted(log_r, log_radius, side="right") - 1, 0, len(log_r) - 2)
    tau = np.minimum(log_radius, log_r[-1]) - log_r[interval]
    table_radius = np.exp(log_radius)
    angular = cone_angular_rows(
        rho, u, frame.looks[portion], alpha=tables.alpha, pair_lambda=bundle["pair_lambda"],
        pair_mu=bundle["pair_mu"], start_norm=tables.start_norm, degree=int(bundle["degree"]),
        max_out=int(bundle["acceptance_degree"]))
    omega = np.asarray(bundle["omega"], float)
    for band in np.flatnonzero(tables.weights):
        h = harmonics[portion, band]
        if not h.any():
            continue
        values = cone_band_values(angular, h, interval=interval, tau=tau, plane=bundle["coefficients"][band])
        scale = (points.weight[block] * tables.weights[band] * inside
                 * np.exp(-bundle["absorption"][band] * table_radius) / (4 * np.pi * table_radius ** 2))
        flight_ns = radius / bundle["speed"][band] if bundle["phase"] == "flight" else 0. * radius
        _add_phased(spectra, portion, values, scale, points.emission_ns[block] + flight_ns, omega)


@njit(cache=True, nogil=True)
def _add_phased(spectra, portion, values, scale, time_ns, omega):
    r"""Add :math:`s_q\, v_q(\omega)\, e^{i\omega t_q}` of every node to the row of its portion."""
    for q in range(len(portion)):
        row = spectra[portion[q]]
        for f in range(len(omega)):
            angle = omega[f] * time_ns[q]
            row[f] += scale[q] * values[q, f] * (np.cos(angle) + 1j * np.sin(angle))


def _check_time_origins(time_origin_ns, n_oms):
    """The time origins as an array, one finite value per OM."""
    origins = np.asarray(time_origin_ns, float)
    if origins.shape != (n_oms,) or not np.isfinite(origins).all():
        raise ValueError("one finite time origin per OM required")
    return origins


def _band_weights(kernel, bundle):
    r""":math:`w_b\eta_b`: quadrature weight (nm) times OM efficiency of each band."""
    wave = kernel.wavelength
    efficiency = kernel.detector.spectral_weight(wave.wavelength_nm)
    weights = np.asarray(wave.weight_nm, float) * np.asarray(efficiency, float)
    if len(weights) != len(bundle["absorption"]):
        raise ValueError("spectral arrays do not match cache")
    return weights


def _sum_by_om(rows, spectra, n_oms):
    r"""Add the portion spectra of each OM, in portion order: :math:`Q = \mathrm{Re}\,S(0)`.

    The charge is the real part of the first frequency column, which is
    :math:`\omega = 0` for every bundle of :class:`lighthit.ge2_kernel_store.Ge2KernelStore`.

    Returns
    -------
    tuple of arrays
        ``charge`` (N,) in pe and ``spectrum`` (W, N) in pe.
    """
    charge = np.zeros(n_oms)
    spectrum = np.zeros((spectra.shape[1], n_oms), complex)
    for i, om in enumerate(rows.om):
        spectrum[:, om] += spectra[i]
        charge[om] += spectra[i, 0].real
    return charge, spectrum


def _near_metadata(*, radius_m, low, oms, charge, elements, panel_m, gauss_order):
    """The record of one near-field run (``NearFieldGe2.metadata``)."""
    return dict(
        radius_m=radius_m, table_radial_minimum_m=low, oms=oms.tolist(),
        charge_pe=[float(charge[om]) for om in oms], elements=elements,
        approximation="order >=2 Green function clamped at the table radial minimum "
                      "along the same directions; flight time of the actual distance",
        panel_m=float(panel_m), gauss_order=int(gauss_order))


def near_field_ge2(kernel: TransportKernel, source: SpectralLightElements, bundle: dict, *,
                   time_origin_ns: np.ndarray, radius_m: float | None = None,
                   panel_m: float = RULE.panel_m, gauss_order: int = RULE.order) -> NearFieldGe2:
    r"""Integrate clamped order >=2 of the near portions (steps 1-3).

    For each OM the elements are cut to the sphere of radius :math:`R`
    (step 1), the light of each portion is integrated with the response
    clamped at :math:`R` (steps 2 and 3, formula in the module docstring) and
    the portions of an OM are added. The charge is :math:`Q = \mathrm{Re}\,S(0)`,
    the first frequency of the bundle being :math:`\omega = 0`.

    Parameters
    ----------
    kernel, source : TransportKernel, SpectralLightElements
        Receivers and original elements of the route.
    bundle : dict
        Flight-referenced Ge2KernelStore.bundle on the kernel frequencies.
    time_origin_ns : (N,) array
        Clock of the receiving response in ns.
    radius_m : float, optional
        Portion cut in m, the first table radius by default. The clamp
        always uses the table minimum, even with a different cut.
    panel_m, gauss_order : float, int
        Maximum width in m and nodes per panel.

    Returns
    -------
    NearFieldGe2
        Charge (N,) and relative spectrum (frequencies, N) in pe.

    Example
    -------
    The example OM sits at (10, 0, 0) m and the table minimum is 2 m. A
    step far from it has no near portion:

    >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
    >>> from lighthit.direct_ring import example_step
    >>> kernel = example_ge2_kernel()
    >>> bundle = Ge2KernelStore().bundle(kernel, np.arange(3))
    >>> near_field_ge2(kernel, example_step(), bundle, time_origin_ns=np.zeros(1)).oms.tolist()
    []

    A 4 m step passing 1 m from the OM has a portion inside the sphere. Its
    charge is additive over the element (the same light per metre, 2500 nm/m):
    two halves give the whole.

    >>> def charge(point_m, length_m):
    ...     step = example_step(point_m=point_m, length_m=length_m, light_coefficient=2500. * length_m)
    ...     return near_field_ge2(kernel, step, bundle, time_origin_ns=np.zeros(1)).charge_pe[0]
    >>> whole = charge((9., 0., -2.), 4.)
    >>> halves = charge((9., 0., -2.), 2.) + charge((9., 0., 0.), 2.)
    >>> bool(whole > 0), bool(np.isclose(whole, halves, rtol=1e-9))
    (True, True)
    """
    n_oms = len(kernel.detector.positions_m)
    low = float(np.exp(bundle["log_r"][0]))
    radius = low if radius_m is None else float(radius_m)
    origins = _check_time_origins(time_origin_ns, n_oms)
    weights = _band_weights(kernel, bundle)

    # 1. Intersect the original steps with the inner sphere.
    portions = near_portions(np.asarray(kernel.detector.positions_m, float), source, radius)
    oms = np.array(sorted(portions), int)
    charge, spectrum, elements = np.zeros(n_oms), np.zeros((len(bundle["omega"]), n_oms), complex), 0
    if portions:
        # 2. Keep the radiating portions; express each OM look in the element frame.
        rows = _radiating(portions, source, kernel, degree=int(bundle["degree"]))
        elements = len(rows.om)
        if elements:
            frame = _frame(rows, source, kernel.detector)
            # 3. Integrate the clamped response of every portion, then add them per OM.
            spectra = _portion_spectra(rows, frame, source, kernel, bundle=bundle, origins_ns=origins,
                                       weights=weights, panel_m=panel_m, order=gauss_order)
            charge, spectrum = _sum_by_om(rows, spectra, n_oms)
    metadata = _near_metadata(radius_m=radius, low=low, oms=oms, charge=charge, elements=elements,
                              panel_m=panel_m, gauss_order=gauss_order)
    return NearFieldGe2(oms=oms, charge_pe=charge, spectrum_pe=spectrum, metadata=metadata)


def _warn_near_oms(near, detector):
    """Warn which OMs have source points inside the radial minimum (by ``uid`` when known)."""
    ids = detector.identifiers.get("uid") if detector.identifiers else None
    named = near.oms.tolist() if ids is None else [int(np.asarray(ids)[i]) for i in near.oms]
    warnings.warn(
        f"{len(near.oms)} OMs have source points closer than the {near.metadata['radius_m']:g} m "
        f"radial minimum of the order >=2 tables (OM {'uid' if ids is not None else 'index'} "
        f"{named}); their order >=2 near part uses the near-field clamp "
        f"({sum(near.metadata['charge_pe']):.3g} pe), see metadata['near_field']",
        RuntimeWarning, stacklevel=3)


def add_near_field(response: HybridTransportResponse, kernel: TransportKernel, source: SpectralLightElements,
                   bundle: dict, *, label: str | None = None) -> HybridTransportResponse:
    r"""Add the clamped near-field order >=2 to a ``HybridTransportResponse``.

    Charges of the near OMs receive it where the response computed them in
    detail (``metadata['fine_charge_mask']`` when present, else every OM);
    time bins only where it is ``active``. The OMs are recorded in
    ``response.metadata['near_field']`` and named in a ``RuntimeWarning``.
    The absolute spectrum, when present, gets
    :math:`S_{abs}(\omega) = S_{rel}(\omega)\,e^{i\omega t_0}` with
    :math:`t_0` the time origin of the OM.

    Parameters
    ----------
    response : HybridTransportResponse
        Detailed charges, time bins and optional absolute spectrum.
    kernel, source, bundle
        Inputs of near_field_ge2 on the same OM and frequency grids.
    label : str, optional
        Route name recorded in metadata.

    Returns
    -------
    HybridTransportResponse
        The same response changed in place. The original active mask stays fixed.

    Raises
    ------
    ValueError
        When the bundle frequencies differ from ``response.omega_per_ns``.

    Example
    -------
    Without a near portion no fields beyond the clock are needed.

    >>> from types import SimpleNamespace
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
    >>> from lighthit.direct_ring import example_step
    >>> kernel = example_ge2_kernel()
    >>> bundle = Ge2KernelStore().bundle(kernel, np.arange(3))
    >>> response = SimpleNamespace(time_origin_ns=np.zeros(1))
    >>> add_near_field(response, kernel, example_step(), bundle=bundle) is response
    True
    """
    from .readout import readout_bins
    # 1. The near-field spectra of the OMs with source points inside the radial minimum.
    near = near_field_ge2(kernel, source, bundle, time_origin_ns=response.time_origin_ns)
    if not len(near.oms):
        return response
    omega = np.asarray(response.omega_per_ns, float)
    if not np.allclose(np.asarray(bundle["omega"], float), omega, rtol=0, atol=RULE.frequency_atol_per_ns):
        raise ValueError("near-field frequencies differ from the response")
    # 2. Charge only where the response computed it in detail.
    fine = response.metadata.get("fine_charge_mask")
    fine = np.ones(len(response.active), bool) if fine is None else np.asarray(fine, bool)
    oms = near.oms[fine[near.oms]]
    response.charge_components_pe[oms, ORDER_GE2] += near.charge_pe[oms]
    # 3. Time bins only on the active detailed OMs.
    active = np.asarray(response.active, bool)
    detailed = oms[active[oms]]
    if len(detailed):
        response.components_pe[detailed, :, ORDER_GE2] += readout_bins(
            omega, near.spectrum_pe[:, detailed], response.relative_time_edges_ns,
            readout_omega_per_ns=getattr(kernel.config, "readout_omega_per_ns", None))
    # 4. The absolute spectrum: S_abs(omega) = S_rel(omega) exp(i omega t_0).
    if response.spectrum_ge2_pe is not None:
        response.spectrum_ge2_pe[:, oms] += (
            near.spectrum_pe[:, oms]
            * np.exp(1j * omega[:, None] * np.asarray(response.time_origin_ns)[None, oms]))
    # 5. Record and warn.
    record = dict(near.metadata, label=label, charge_added_oms=oms.tolist(),
                  bins_added_oms=detailed.tolist())
    response.metadata.setdefault("near_field", []).append(record)
    _warn_near_oms(near, kernel.detector)
    return response
