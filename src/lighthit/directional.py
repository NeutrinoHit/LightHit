r"""Directional tables: the scattered light at a directional OM from a directed source, against distance.

Why
---
The routes need the light scattered once and two and more times that an OM
with an angular acceptance counts from a source cell with a directed emission
(a Cherenkov cone), for every pair (cell, OM) of an event. The angular system
(:mod:`lighthit.angular`) gives this light in :math:`\mathbf k`-space for
every frequency. Here it is brought back to space once per medium and stored
as a table :math:`t_{\ell\lambda|\mu|}(r, \omega)` of one variable, the
distance :math:`r` between the cell and the OM; the directions of the source,
of the OM axis and of the line between them enter only through rotations,
which are exact. The table of the routes holds 220 radii from 3 to 300 m,
the frequencies of ``KernelConfig.omega_per_ns`` (the shower and muon routes
use 65 from 0 to 1.2 rad/ns), source degrees :math:`\ell \le 32` and the 10 pairs
:math:`(\lambda, |\mu|)` of an acceptance of degree 3, per wavelength node
(``docs/computation.md``, section "Tables").

Three facts keep the table small: the OM index :math:`\lambda` is bounded by
the Legendre degree :math:`L_A` of the acceptance (3 for a cubic,
:func:`acceptance_bandwidth`), not by the source degree; the sum over the
azimuthal block :math:`\nu` about :math:`\hat k` is done before the table, so
it is indexed by a triple; and the coupling vanishes unless
:math:`\ell + \lambda + J` is even.

Notation
--------
===============================  ==============================================  ============
symbol                           name in the code                                unit
===============================  ==============================================  ============
:math:`\mathbf r = r\hat r`      OM minus source cell                            m
:math:`\omega`                   ``omega_per_ns``                                rad/ns
:math:`k,\ w_k`                  ``k_per_m``, ``weight_per_m``                   1/m
:math:`\ell,\ L_s`               source degree, ``degree``                       1
:math:`\lambda,\ L_A`            OM degree, ``acceptance_degree``                1
:math:`\mu`                      magnetic index about                            1
                                 :math:`\hat r`
:math:`\nu`                      azimuthal block about                           1
                                 :math:`\hat k` (``m`` in
                                 :mod:`lighthit.angular`)
:math:`J`                        degree of the plane wave                        1
:math:`c(\lambda,\ell,J,\mu)`    coupling, :class:`CouplingTable`                1
:math:`G^{(\nu)}_{\lambda\ell}`  angular rows,                                   m
                                 :func:`lighthit.angular.resolvent_rows`
:math:`h_\ell(k)`                Legendre coefficients of the                    m
                                 orders for an isotropic source,
                                 :func:`lighthit.angular.angular_components`
:math:`p_\ell`                   orthonormal Legendre,                           1
                                 :math:`\sqrt{(2\ell+1)/2}\,P_\ell`
:math:`g_{\lambda\ell J}(k)`     ``folded``                                      m
:math:`t_{\ell\lambda|\mu|}`     ``coefficients``                                m\ :sup:`-2`
:math:`s(r)`                     :func:`reference_amplitude`                     m\ :sup:`-2`
:math:`\mu_a,\ v`                ``medium.absorption_per_m``,                    1/m, m/ns
                                 ``medium.speed_m_per_ns``
:math:`\alpha_\lambda`           ``alpha``,                                      sr
                                 :func:`lighthit.cache.acceptance_coefficients`
:math:`S_{\ell\mu}(\omega)`      source channels                                 photons
:math:`\hat n`                   ``look_directions``, OM axis                    1
:math:`Y_{\ell\mu}`              real orthonormal harmonics                      1
===============================  ==============================================  ============

Method
------
In the frame whose polar axis is :math:`\hat r` the light counted by an OM is

.. math::
    R(\mathbf r, \omega) = \sum_{\ell \le L_s} \sum_{\lambda \le L_A}
    \sum_{|\mu| \le \min(\ell, \lambda)} \alpha_\lambda\,
    t_{\ell\lambda|\mu|}(r, \omega)\, Y_{\lambda\mu}(\hat n)\, S_{\ell\mu}(\omega),
    \qquad (*)

with :math:`\hat n` and the source channels :math:`S_{\ell\mu}` (the real
harmonic moments of the emission, :mod:`lighthit.axial_source`) expressed in
that frame, and

.. math::
    t_{\ell\lambda\mu}(r, \omega) = \frac{1}{2\pi^2} \sum_J i^J\,
    c(\lambda, \ell, J, \mu) \int_0^\infty k^2 j_J(kr)\, g_{\lambda\ell J}(k)\, dk,
    \qquad g_{\lambda\ell J} = \sum_\nu c(\lambda, \ell, J, \nu)\,
    G^{(\nu)}_{\lambda\ell}, \qquad
    c(\lambda, \ell, J, \mu) = (-1)^\mu \langle \lambda\,\mu;\ \ell\,{-\mu} \,|\, J\,0\rangle .

Derivation. About :math:`\hat k` the angular operator is diagonal in the
azimuthal index :math:`\nu`, with the rows :math:`G^{(\nu)}_{\lambda\ell}(k)`
between the OM harmonic :math:`\lambda` and the source harmonic :math:`\ell`.
Turning to the frame of :math:`\hat r` multiplies them by the Wigner
functions :math:`D^\lambda_{\mu\nu}(\hat k)\, D^{\ell}_{\mu'\nu}(\hat k)^*`.
In that frame the plane wave is
:math:`e^{i\mathbf k\cdot\mathbf r} = \sum_J i^J (2J+1)\, j_J(kr)\,
P_J(\hat k\cdot\hat r)`. The product of the two :math:`D` is a sum over
:math:`J` of :math:`D^J_{\mu-\mu',0}` with Clebsch-Gordan coefficients;
the integral over the direction of :math:`\mathbf k` against
:math:`P_J(\hat k\cdot\hat r)` keeps only :math:`\mu' = \mu`, and for
:math:`\mu' = \mu` these coefficients are
:math:`c(\lambda,\ell,J,\mu)\,c(\lambda,\ell,J,\nu)`. The angular
integral gives :math:`4\pi`, so that
:math:`(2\pi)^{-3} \cdot 4\pi = 1/(2\pi^2)`. The result
is checked against an explicit quadrature over :math:`\hat k`
(:mod:`lighthit.experimental.directional_reference`, ``tests/test_directional.py``).

The steps of :meth:`DirectionalCache.build`, in the order of the code:

1. **Couplings** (:meth:`CouplingTable.build`): the pairs
   :math:`(\lambda, |\mu|)`, the triples :math:`(\lambda, \ell, J)` with
   :math:`|\ell - \lambda| \le J \le \ell + \lambda` and
   :math:`\ell + \lambda + J` even, and :math:`c` by the Racah sum
   (:func:`lighthit.rotation.clebsch_gordan`).
2. **Bessel weights** (:func:`bessel_weights`, in blocks of radii held by
   :class:`BesselBlocks`), once for all frequencies:
   :math:`B_J(r, k) = \frac{w_k k^2}{2\pi^2}\, j_J(kr)` on the quadrature
   of :meth:`lighthit.green.SolverSettings.quadrature`.

   Then for every :math:`\omega`:

3. **Angular rows** (:func:`angular_rows`): the rows
   :math:`G^{(\nu)}_{\lambda\ell}(k)`, :math:`0 \le \nu \le \lambda \le L_A`,
   of both scattered orders, at a point OM
   (:func:`lighthit.angular.resolvent_rows`) or at the first entry into the
   glass sphere of the OM (:mod:`lighthit.receiver_vertex`).
4. **Fold of** :math:`\pm\nu` (:func:`fold_azimuthal_blocks`): the blocks
   :math:`\pm\nu` are equal and, for :math:`\ell + \lambda + J` even,
   :math:`c(\lambda,\ell,J,-\nu) = c(\lambda,\ell,J,\nu)`, so
   :math:`g_{\lambda\ell J} = \sum_{\nu=0}^{\min(\lambda,\ell)}
   (2 - \delta_{\nu 0})\, c(\lambda,\ell,J,\nu)\, G^{(\nu)}_{\lambda\ell}`.
5. **Bessel transform and pairs** (:func:`radial_coefficients`, block by block in
   :meth:`BesselBlocks.transform_into`):
   :math:`T_{\lambda\ell J}(r) = \sum_k B_J(r, k)\, g_{\lambda\ell J}(k)` and
   :math:`t_{\ell\lambda\mu}(r) = \sum_J i^J c(\lambda,\ell,J,\mu)\,
   T_{\lambda\ell J}(r)`.

The table is then read by

6. **Interpolation** (:meth:`DirectionalCache.coefficients_at`): a cubic
   spline (not-a-knot) in :math:`\ln r` of
   :math:`t(r)\, e^{-i\omega r/v} / s(r)`, :math:`s(r) = e^{-\mu_a r}/(4\pi r^2)`;
   the spreading, the absorption and, with ``radial_phase="flight"``, the
   phase of the flight time are divided out, so the spline sees a slowly
   varying function. With at least 4 radii
   (:data:`lighthit.cache.MIN_CUBIC_RADII`) the spline is cubic and for a
   smooth function its error falls as :math:`h^4`, :math:`h = \Delta\ln r`
   (``tests/test_directional.py``); with 2 or 3 radii it is the line or the
   parabola through them. The routes' table has
   :math:`h = \ln(100)/219 = 0.021`; halfway between its radii it is within
    1.1e-5 up to 100 m (``python scripts/directional_convergence.py``).
   In ``notebooks/directional_tables.ipynb`` (:math:`L_s = 16`) halving
   :math:`h` from 0.13 to 0.064 divides the error by 33, not 16: the channels
   of high :math:`\ell` oscillate in :math:`r` and are not yet in the
   :math:`h^4` regime there.
7. **Response** (:func:`directional_response`, the reference of the fused
   :class:`lighthit._directional_numba.PreparedDirectionalKernel`): equation
   :math:`(*)` for every (cell, OM) pair, with the source channels turned
   into the frame of :math:`\hat r` by
   :func:`lighthit.rotation.real_rotation_rows`.

Limit :math:`\mu_s \to 0`: no light is scattered, both scattered orders and
the table vanish; :meth:`DirectionalCache.build` then skips steps 2 to 5 and
returns zeros (``tests/test_directional.py``).

At :math:`\lambda = 0` the table is the response of an isotropic OM:
:math:`t_{\ell 0 0} = i^\ell \frac{1}{2\pi^2}\int k^2 j_\ell(kr)\,
h_\ell(k)/\sqrt2\, dk`, the Green function of :mod:`lighthit.green`
(``tests/test_directional.py``). The :math:`h_\ell` answer the isotropic
source :math:`1 = \sqrt2\, p_0`; the row :math:`\lambda = 0` answers a
unit coefficient of :math:`p_0`, hence :math:`1/\sqrt2`
(:func:`lighthit.angular.resolvent_rows`).

Key and file
------------
The routes find a table by :func:`table_key`: the first 20 hex digits of the
SHA-256 of the JSON of everything that changes its numbers: the medium of the
band without its provenance label, the solver settings, the frequencies, the
radial range and number of radii (the radii are geometric), the phase
removed before the spline, :math:`L_A`, the kind of
kernel and the glass boundary (``receiver_contract``: radius, vertex
numerics, scattering degree). The angular backend, the OM positions and
efficiency do not enter. The file ``directional-<key>.npz``
(:meth:`DirectionalCache.save`) holds ``radii_m`` (R,), ``omega_per_ns``
(W,), ``coefficients`` (W, R, :math:`L_s` + 1, P, 2) complex and
``metadata``, the JSON of :meth:`DirectionalCache.metadata`.

Approximations: infinite homogeneous medium; HG scattering truncated at
:math:`L`; :math:`k` integral on a tapered finite quadrature; source degrees
up to :math:`L_s`; the acceptance band-limited to :math:`L_A`. The pages
``docs/directional-tables.md`` and ``docs/transport-kernel.md`` describe the
tables and their use.
"""
from __future__ import annotations

import json
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Iterator, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn

from ._portable import same_values
from .angular import ResolventRows, check_angular_backend, check_degree, resolvent_rows
from .axial_source import real_spherical_harmonics
from .cache import MOMENT_ORDERS, CacheGrid, acceptance_coefficients
from .green import SolverSettings
from .medium import Medium
from .receiver import SphereSurface
from .rotation import clebsch_gordan, components_in_frame, pair_frame, real_rotation_rows

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .receiver_vertex import ReceiverVertexConfig

__all__ = ["acceptance_bandwidth", "AcceptanceBandwidth", "CouplingTable",
           "DirectionalCache", "directional_response", "table_key", "reference_amplitude",
           "first_entry_contract"]

#: Schema of the glass boundary of a first-entry table (``receiver_contract``).
FIRST_ENTRY_SCHEMA = "lighthit/first-entry-sphere/1"

#: Name of the boundary solver of :mod:`lighthit.receiver_vertex` in the
#: ``receiver_contract``.
FIRST_ENTRY_SOLVER = "boundary-jump-exact-free-tail"

#: Method that solved the numbers of a table. It enters :func:`table_key` and
#: the metadata of the file, and a table of another method is never read.
#: Every change of the solver that moves the numbers at equal settings takes a
#: new name here; ``test_directional.test_the_numbers_of_the_method`` fails
#: when they move and the name stays.
KERNEL_KIND = "directional_m_blocks"

#: Method of the files written before the metadata named it.
UNNAMED_KERNEL_KIND = "directional_m_blocks"

#: Length of the key, hex digits of the SHA-256: :math:`16^{20} \approx 10^{24}`
#: keys, far more than tables in a directory.
KEY_DIGITS = 20

#: Upper bound of one block of the Bessel table of step 2, bytes; larger
#: tables are written to a temporary directory block by block. The routes'
#: table (2000 nodes in :math:`k`, :math:`J \le 35`, 220 radii) needs
#: 1.15 MB per radius and fits in one block of 233 radii, in memory.
BESSEL_BLOCK_BYTES = 256 * 1024 * 1024

#: Bytes per value counted against :data:`BESSEL_BLOCK_BYTES`: 16, the size of
#: a complex double, although the Bessel table is real (8 bytes), so a block
#: takes half the bound. The count fixes the number of radii per block, and
#: with it the sizes of the matrix products of step 5 and the order of their
#: sums; the tables of the routes are reproduced bit for bit with 16.
BESSEL_BOUND_BYTES_PER_VALUE = 16

#: Tolerance of :math:`|\hat n| = 1` for the OM axes: an axis normalised in
#: double precision differs from 1 by a few times :math:`10^{-16}`; a
#: relative error of :math:`10^{-9}` in the axis changes the response by about
#: as much, far below any physical effect, while an axis that was never
#: normalised is refused.
UNIT_TOLERANCE = 1e-9

#: Defaults of :func:`acceptance_bandwidth`, for the acceptance of the OMs in
#: use, a polynomial of degree 3:
#:
#: * ``BANDWIDTH_PROBE_DEGREE = 64``: the highest degree probed, about twenty
#:   times the degree of that acceptance; a coefficient that is still above the
#:   tolerance at 64 marks an acceptance that is not band-limited.
#: * ``BANDWIDTH_TOLERANCE = 1e-10``: a coefficient below this fraction of the
#:   largest counts as zero, a few orders of magnitude above the rounding of
#:   the quadrature (:math:`10^{-16}`), far below the accuracy of the tables.
#: * ``BANDWIDTH_QUADRATURE_ORDER = 2048``: Gauss-Legendre nodes, exact for a
#:   polynomial acceptance up to degree :math:`4095 - 64`
#:   (:math:`2n - 1` for :math:`n` nodes, minus the probed degree).
BANDWIDTH_PROBE_DEGREE = 64
BANDWIDTH_TOLERANCE = 1e-10
BANDWIDTH_QUADRATURE_ORDER = 2048


# ---------------------------------------------------------------------------
# Step 1: couplings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CouplingTable:
    r"""The couplings :math:`c(\lambda, \ell, J, \mu)` of one pair :math:`(L_s, L_A)` (step 1).

    They depend on the degrees only and serve every medium, wavelength,
    frequency and OM.

    Attributes
    ----------
    source_degree : int
        :math:`L_s`.
    acceptance_degree : int
        :math:`L_A`.
    pair_lambda, pair_mu : (P,) int arrays
        The pairs :math:`(\lambda, |\mu|)`, :math:`0 \le |\mu| \le \lambda \le L_A`,
        in the order of the pair axis of a table;
        :math:`P = (L_A + 1)(L_A + 2)/2`.
    triple_lambda, triple_l, triple_J : (T,) int arrays
        The triples :math:`(\lambda, \ell, J)` with
        :math:`|\ell - \lambda| \le J \le \ell + \lambda` and
        :math:`\ell + \lambda + J` even.
    nu_weight : (T, L_A + 1) array
        :math:`(2 - \delta_{\nu 0})\, c(\lambda, \ell, J, \nu)` of step 4.
    pair_weight : (T, P) complex array
        :math:`i^J c(\lambda, \ell, J, \mu)` of step 5, nonzero where the
        pair has the :math:`\lambda` of the triple.

    Example
    -------
    >>> table = CouplingTable.build(source_degree=8, acceptance_degree=3)
    >>> table.pairs, table.triples
    (10, 80)
    """
    source_degree: int
    acceptance_degree: int
    pair_lambda: np.ndarray
    pair_mu: np.ndarray
    triple_lambda: np.ndarray
    triple_l: np.ndarray
    triple_J: np.ndarray
    nu_weight: np.ndarray
    pair_weight: np.ndarray

    @property
    def pairs(self) -> int:
        r"""Number :math:`P` of pairs :math:`(\lambda, |\mu|)`."""
        return len(self.pair_lambda)

    @property
    def triples(self) -> int:
        r"""Number :math:`T` of triples :math:`(\lambda, \ell, J)`."""
        return len(self.triple_lambda)

    @classmethod
    def build(cls, source_degree: int, acceptance_degree: int) -> "CouplingTable":
        r"""Pairs, triples and couplings for :math:`\ell \le L_s`, :math:`\lambda \le L_A`.

        Parameters
        ----------
        source_degree : int
            :math:`L_s`.
        acceptance_degree : int
            :math:`L_A`.

        Returns
        -------
        CouplingTable

        Example
        -------
        Triples with :math:`\ell + \lambda + J` odd are absent:

        >>> table = CouplingTable.build(source_degree=2, acceptance_degree=1)
        >>> [(int(a), int(b), int(c)) for a, b, c
        ...  in zip(table.triple_lambda, table.triple_l, table.triple_J)]
        [(0, 0, 0), (0, 1, 1), (0, 2, 2), (1, 0, 1), (1, 1, 0), (1, 1, 2), (1, 2, 1), (1, 2, 3)]
        """
        L_s = check_degree(source_degree, "source_degree")
        L_A = check_degree(acceptance_degree, "acceptance_degree")
        pair_lambda, pair_mu = [], []
        for lam in range(L_A + 1):
            for mu in range(lam + 1):
                pair_lambda.append(lam)
                pair_mu.append(mu)
        pair_index = {(lam, mu): i for i, (lam, mu) in enumerate(zip(pair_lambda, pair_mu))}

        triple_lambda, triple_l, triple_J = [], [], []
        for lam in range(L_A + 1):
            for l in range(L_s + 1):
                for J in range(abs(l - lam), l + lam + 1):
                    if (l + lam + J) % 2:
                        continue          # odd parity: the coupling vanishes
                    triple_lambda.append(lam)
                    triple_l.append(l)
                    triple_J.append(J)

        nu_weight = np.zeros((len(triple_lambda), L_A + 1))
        pair_weight = np.zeros((len(triple_lambda), len(pair_lambda)), dtype=complex)
        for t, (lam, l, J) in enumerate(zip(triple_lambda, triple_l, triple_J)):
            for nu in range(min(lam, l) + 1):
                # c(lam, l, J, nu) = (-1)^nu <lam nu; l -nu | J 0>
                coupling = (-1.0) ** nu * clebsch_gordan(j1=lam, m1=nu, j2=l, m2=-nu, J=J, M=0)
                nu_weight[t, nu] = coupling * (1.0 if nu == 0 else 2.0)
                pair_weight[t, pair_index[(lam, nu)]] = 1j ** J * coupling
        return cls(source_degree=L_s, acceptance_degree=L_A,
                   pair_lambda=np.asarray(pair_lambda, np.int64),
                   pair_mu=np.asarray(pair_mu, np.int64),
                   triple_lambda=np.asarray(triple_lambda, np.int64),
                   triple_l=np.asarray(triple_l, np.int64),
                   triple_J=np.asarray(triple_J, np.int64),
                   nu_weight=nu_weight, pair_weight=pair_weight)


# ---------------------------------------------------------------------------
# The OM acceptance
# ---------------------------------------------------------------------------

class AcceptanceBandwidth(NamedTuple):
    r"""Legendre bandwidth of an OM acceptance (:func:`acceptance_bandwidth`).

    Attributes
    ----------
    degree : int
        :math:`L_A`, the largest :math:`\lambda` with
        :math:`|\alpha_\lambda|` above the tolerance times the largest.
    alpha : (max_degree + 1,) array
        :math:`\alpha_\lambda`, sr.
    residual : float
        Largest :math:`|\alpha_\lambda|` above :math:`L_A`, relative to the
        largest.

    Notes
    -----
    A named tuple, not a dataclass: callers unpack it as
    ``degree, alpha, residual`` or take ``[0]``.
    """
    degree: int
    alpha: np.ndarray
    residual: float


def acceptance_bandwidth(acceptance: Callable[[np.ndarray], np.ndarray], *,
                         max_degree: int = BANDWIDTH_PROBE_DEGREE,
                         tolerance: float = BANDWIDTH_TOLERANCE,
                         quadrature_order: int = BANDWIDTH_QUADRATURE_ORDER) -> AcceptanceBandwidth:
    r"""Legendre bandwidth :math:`L_A` of an OM acceptance: the OM degree a table needs.

    :math:`L_A` is the largest :math:`\lambda \le` ``max_degree`` with
    :math:`|\alpha_\lambda| >` ``tolerance`` :math:`\max|\alpha|`
    (:func:`lighthit.cache.acceptance_coefficients`). ``degree ==
    max_degree`` means the coefficients never fell below the tolerance: the
    acceptance is not band-limited, as happens for a polynomial clipped at
    zero inside :math:`[-1, 1]`.

    Parameters
    ----------
    acceptance : callable
        :math:`A(x)`.
    max_degree : int
        Highest degree probed.
    tolerance : float
        Relative size below which a coefficient counts as zero.
    quadrature_order : int
        Gauss-Legendre nodes.

    Returns
    -------
    AcceptanceBandwidth

    Example
    -------
    >>> measured = acceptance_bandwidth(lambda x: 0.6 + 0.4 * x + 0.1 * x ** 3)
    >>> measured.degree, measured.residual < 1e-12
    (3, True)
    """
    alpha = acceptance_coefficients(acceptance, max_degree, quadrature_order=quadrature_order)
    peak = float(np.max(np.abs(alpha)))
    if peak <= 0:
        raise ValueError("acceptance is identically zero")
    significant = np.flatnonzero(np.abs(alpha) > tolerance * peak)
    degree = int(significant[-1]) if len(significant) else 0
    above = np.abs(alpha[degree + 1:])
    residual = float(np.max(above) / peak) if len(above) else 0.0
    return AcceptanceBandwidth(degree=degree, alpha=alpha, residual=residual)


# ---------------------------------------------------------------------------
# Steps 2-5: the table from the angular rows
# ---------------------------------------------------------------------------

def angular_rows(k_per_m: np.ndarray, omega_per_ns: float, medium: Medium, *,
                 settings: SolverSettings, table: CouplingTable, backend: str,
                 receiver: "FirstEntry | None" = None,
                 report: dict | None = None) -> ResolventRows:
    r"""Rows :math:`G^{(\nu)}_{\lambda\ell}(k)` of both scattered orders at one frequency (step 3).

    At a point OM they are :func:`lighthit.angular.resolvent_rows`; at the
    first entry into the glass sphere of the OM they are
    :func:`lighthit.receiver_vertex.receiver_rows` with the boundary vertex of
    :func:`lighthit.receiver_vertex.first_entry_vertex`.

    Parameters
    ----------
    k_per_m : (K,) array
        Wave numbers, 1/m.
    omega_per_ns : float
        :math:`\omega`, rad/ns.
    medium : Medium
    settings : SolverSettings
        :math:`L` = ``scattering_degree``.
    table : CouplingTable
        :math:`L_s` and :math:`L_A`.
    backend : {"numpy", "numba"}
        Backend of the free ratios.
    receiver : FirstEntry, optional
        The glass sphere; a point OM without it.
    report : dict, optional
        Point OM: filled by :func:`lighthit.angular.resolvent_rows`. Glass:
        the vertex diagnostics of this frequency are appended to
        ``report["receiver_boundary_runs"]``.

    Returns
    -------
    lighthit.angular.ResolventRows
        ``first`` and ``multiple``: dicts ``(nu, lam) -> (K, L_s + 1)``
        complex arrays indexed by :math:`\ell`, with :math:`L_s` =
        ``table.source_degree``, m.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> first, multiple = angular_rows(settings.quadrature().k_per_m, 0.0, synthetic_medium(),
    ...     settings=settings, table=CouplingTable.build(4, 1), backend="numpy")
    >>> sorted(first)
    [(0, 0), (0, 1), (1, 1)]
    """
    if receiver is None:
        return resolvent_rows(k_per_m, omega_per_ns, medium,
                              scattering_degree=settings.scattering_degree,
                              output_degree=table.source_degree,
                              acceptance_degree=table.acceptance_degree,
                              backend=backend, report=report)
    from .receiver_vertex import first_entry_vertex, receiver_rows
    # The boundary vertex of this frequency; its diagnostics go to ``details``.
    details = {}
    vertex_table, vertex = first_entry_vertex(
        k=k_per_m, omega_per_ns=omega_per_ns, medium=medium, surface=receiver.surface,
        scattering_degree=settings.scattering_degree, acceptance_degree=table.acceptance_degree,
        config=receiver.config, report=details,
        _minimum_return_degree=receiver.minimum_return_degree)
    first, multiple = receiver_rows(
        k=k_per_m, omega_per_ns=omega_per_ns, medium=medium, scattering_degree=settings.scattering_degree,
        source_degree=table.source_degree, acceptance_degree=table.acceptance_degree,
        vertex=vertex, table=vertex_table, backend=backend)
    # ``receiver_contract`` is the glass boundary, already stored with the
    # table by :meth:`FirstEntry.contract`; it is not a diagnostic of a run.
    details.pop("receiver_contract", None)
    if report is not None:
        report.setdefault("receiver_boundary_runs", []).append(
            dict(omega_per_ns=float(omega_per_ns), **details))
    return ResolventRows(first, multiple)


def fold_azimuthal_blocks(rows: ResolventRows, table: CouplingTable, k_count: int) -> np.ndarray:
    r"""Rows folded over the azimuthal blocks :math:`\pm\nu` (step 4).

    .. math::
        g_{\lambda\ell J}(k) = \sum_{\nu=0}^{\min(\lambda,\ell)}
        (2 - \delta_{\nu 0})\, c(\lambda, \ell, J, \nu)\, G^{(\nu)}_{\lambda\ell}(k).

    Parameters
    ----------
    rows : lighthit.angular.ResolventRows
        The rows of :func:`angular_rows`.
    table : CouplingTable
    k_count : int
        Number :math:`K` of wave numbers.

    Returns
    -------
    (K, T, 2) complex array
        :math:`g` of every triple, both orders, m.

    Example
    -------
    With :math:`L_A = 0` there is one block and :math:`g_{0\ell\ell} = G^{(0)}_{0\ell}`:

    >>> from lighthit.angular import ResolventRows
    >>> rows = ResolventRows({(0, 0): np.array([[1.0, 2.0]])}, {(0, 0): np.array([[3.0, 4.0]])})
    >>> fold_azimuthal_blocks(rows, CouplingTable.build(1, 0), k_count=1).real
    array([[[1., 3.],
            [2., 4.]]])
    """
    g = np.zeros((k_count, table.triples, len(MOMENT_ORDERS)), complex)
    for order, rows_of_order in enumerate(rows):
        for (nu, lam), block in rows_of_order.items():
            index = np.flatnonzero(table.triple_lambda == lam)
            if not len(index):
                continue
            g[:, index, order] += table.nu_weight[index, nu][None, :] * block[:, table.triple_l[index]]
    return g


def bessel_weights(k_per_m: np.ndarray, weight_per_m: np.ndarray, *, radii_m: np.ndarray,
                   top_J: int) -> np.ndarray:
    r"""Weights of the Bessel transform for one block of radii (step 2).

    .. math::
        B_J(r, k) = \frac{w_k k^2}{2\pi^2}\, j_J(kr), \qquad J \le J_{max}.

    Parameters
    ----------
    k_per_m, weight_per_m : (K,) arrays
        Nodes and weights of the :math:`k` quadrature, 1/m.
    radii_m : (R,) array
        Radii, m.
    top_J : int
        :math:`J_{max} = L_s + L_A`.

    Returns
    -------
    (R, K, J_max + 1) array
        :math:`B_J(r, k)`, m\ :sup:`-3`.

    Example
    -------
    >>> b = bessel_weights(np.array([1.0]), np.array([0.5]), radii_m=np.array([2.0]), top_J=1)
    >>> bool(np.allclose(b[0, 0], 0.5 / (2 * np.pi ** 2) * np.array([np.sin(2) / 2,
    ...      np.sin(2) / 4 - np.cos(2) / 2])))
    True
    """
    weight = (weight_per_m * k_per_m * k_per_m) / (2 * np.pi ** 2)
    degrees = np.arange(top_J + 1)
    return spherical_jn(degrees[None, None, :],
                        k_per_m[None, :, None] * radii_m[:, None, None]) * weight[None, :, None]


def radial_coefficients(bessel: np.ndarray, g: np.ndarray, table: CouplingTable) -> np.ndarray:
    r"""Table coefficients of one block of radii from the folded rows (step 5).

    .. math::
        T_{\lambda\ell J}(r) = \sum_k B_J(r, k)\, g_{\lambda\ell J}(k), \qquad
        t_{\ell\lambda\mu}(r) = \sum_J i^J c(\lambda,\ell,J,\mu)\, T_{\lambda\ell J}(r).

    Parameters
    ----------
    bessel : (R, K, J_max + 1) array
        :func:`bessel_weights`.
    g : (K, T, 2) complex array
        :func:`fold_azimuthal_blocks`.
    table : CouplingTable

    Returns
    -------
    (R, L_s + 1, P, 2) complex array
        :math:`t`, m\ :sup:`-2`.

    Example
    -------
    One triple :math:`(0, 0, 0)`: :math:`t = B_0\, g`:

    >>> table = CouplingTable.build(0, 0)
    >>> radial_coefficients(np.full((1, 1, 1), 2.0), np.ones((1, 1, 2), complex), table)
    array([[[[2.+0.j, 2.+0.j]]]])
    """
    moments = np.zeros((bessel.shape[0], table.triples, len(MOMENT_ORDERS)), complex)
    for J in range(bessel.shape[2]):
        index = np.flatnonzero(table.triple_J == J)
        if len(index):
            moments[:, index] = np.einsum("rk,kto->rto", bessel[:, :, J], g[:, index],
                                          optimize=True)
    out = np.zeros((bessel.shape[0], table.source_degree + 1, table.pairs,
                    len(MOMENT_ORDERS)), complex)
    for l in range(table.source_degree + 1):
        rows_l = np.flatnonzero(table.triple_l == l)
        if len(rows_l):
            out[:, l] = np.einsum("rto,tp->rpo", moments[:, rows_l],
                                  table.pair_weight[rows_l], optimize=True)
    return out


@dataclass(frozen=True)
class BesselBlock:
    r"""One block of radii of the Bessel weights :math:`B_J(r, k)` of step 2.

    The block is held in memory or, when the table of weights is larger than
    one block, written to a file and read back for every frequency.

    Attributes
    ----------
    first_radius : int
        Index in the grid of the first radius of the block.
    values : (R_b, K, J_max + 1) array, optional
        :func:`bessel_weights` of the block, if it is held in memory.
    path : Path, optional
        The ``.npy`` file of the block, if it was written to disk.
    """
    first_radius: int
    values: np.ndarray | None = None
    path: Path | None = None

    def load(self) -> np.ndarray:
        r"""The weights of the block, memory-mapped when they are on disk.

        Returns
        -------
        (R_b, K, J_max + 1) array

        Example
        -------
        >>> block = BesselBlock(first_radius=0, values=np.ones((1, 2, 3)))
        >>> block.load().shape
        (1, 2, 3)
        """
        if self.values is not None:
            return self.values
        return np.load(self.path, mmap_mode="r", allow_pickle=False)


@dataclass(frozen=True)
class BesselBlocks:
    r"""The Bessel weights of step 2 for all radii of the grid, in blocks of radii.

    Attributes
    ----------
    blocks : list of BesselBlock
        In the order of the radii.
    max_block_bytes : int
        Size of the largest block.
    scratch_bytes : int
        Bytes written to the temporary folder; zero when all stay in memory.

    Example
    -------
    Two radii in blocks of one radius are two blocks:

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     blocks = BesselBlocks.compute(np.array([1.0]), np.array([0.5]),
    ...         radii_m=np.array([1.0, 2.0]), top_J=1, radius_chunk=1, folder=Path(folder))
    ...     [b.first_radius for b in blocks.blocks], blocks.scratch_bytes > 0
    ([0, 1], True)
    """
    blocks: list
    max_block_bytes: int
    scratch_bytes: int

    @classmethod
    def compute(cls, k_per_m: np.ndarray, weight_per_m: np.ndarray, *, radii_m: np.ndarray,
                top_J: int, radius_chunk: int | None, folder: Path) -> "BesselBlocks":
        r"""Step 2 for every block of radii: :func:`bessel_weights`.

        Parameters
        ----------
        k_per_m, weight_per_m : (K,) arrays
            Nodes and weights of the :math:`k` quadrature, 1/m.
        radii_m : (R,) array
            All radii of the grid, m.
        top_J : int
            :math:`J_{max}`.
        radius_chunk : int, optional
            Radii per block; by default the most that fit
            :data:`BESSEL_BLOCK_BYTES` counted with
            :data:`BESSEL_BOUND_BYTES_PER_VALUE` per value.
        folder : Path
            Where blocks are written when the radii do not fit one block.

        Returns
        -------
        BesselBlocks
        """
        if radius_chunk is None:
            per_radius = max(len(k_per_m) * (top_J + 1) * BESSEL_BOUND_BYTES_PER_VALUE, 1)
            radius_chunk = max(1, int(BESSEL_BLOCK_BYTES // per_radius))
        radius_chunk = max(1, int(radius_chunk))
        blocks = []
        max_block_bytes = 0
        scratch_bytes = 0
        for low in range(0, len(radii_m), radius_chunk):
            bessel = bessel_weights(k_per_m, weight_per_m,
                                    radii_m=radii_m[low:low + radius_chunk], top_J=top_J)
            max_block_bytes = max(max_block_bytes, bessel.nbytes)
            if len(radii_m) <= radius_chunk:
                blocks.append(BesselBlock(first_radius=low, values=bessel))
            else:
                path = folder / f"{low}.npy"
                np.save(path, bessel, allow_pickle=False)
                blocks.append(BesselBlock(first_radius=low, path=path))
                scratch_bytes += path.stat().st_size
            del bessel
        return cls(blocks=blocks, max_block_bytes=max_block_bytes, scratch_bytes=scratch_bytes)

    def transform_into(self, coefficients: np.ndarray, g: np.ndarray, table: CouplingTable) -> None:
        r"""Step 5 for every block: :func:`radial_coefficients`, written in place.

        Parameters
        ----------
        coefficients : (R, L_s + 1, P, 2) complex array
            The table of one frequency; overwritten.
        g : (K, T, 2) complex array
            :func:`fold_azimuthal_blocks`.
        table : CouplingTable

        Example
        -------
        >>> table = CouplingTable.build(0, 0)
        >>> blocks = BesselBlocks([BesselBlock(0, values=np.full((1, 1, 1), 2.0))], 8, 0)
        >>> out = np.zeros((1, 1, 1, 2), complex)
        >>> blocks.transform_into(out, np.ones((1, 1, 2), complex), table)
        >>> out.real
        array([[[[2., 2.]]]])
        """
        for block in self.blocks:
            bessel = block.load()
            coefficients[block.first_radius:block.first_radius + bessel.shape[0]] = (
                radial_coefficients(bessel, g, table))
            del bessel


@dataclass(frozen=True)
class FirstEntry:
    r"""The glass sphere at whose first entry a table counts the light.

    Attributes
    ----------
    surface : SphereSurface
        One radius :math:`R_g`, smaller than the first radius of the grid.
    config : ReceiverVertexConfig
        Numerics of the boundary vertex.
    minimum_return_degree : int
        Lowest OM degree the vertex returns; above zero when the pairs of
        lower degree are taken from a reused table.
    """
    surface: SphereSurface
    config: "ReceiverVertexConfig"
    minimum_return_degree: int = 0

    def contract(self, settings: SolverSettings) -> dict:
        r"""The ``receiver_contract`` written into the table and its key.

        Parameters
        ----------
        settings : SolverSettings

        Returns
        -------
        dict
            Schema, radius, solver, vertex numerics, scattering degree, and
            ``convergence_verified``. A table is built with
            ``convergence_verified=False``: nothing in it records a check of
            the vertex numerics against finer ones. It is an annotation for
            the reader of the file; a kernel compares only the keys of its
            own contract and ignores it
            (:meth:`lighthit.transport.TransportKernel.receiver_matches`).

        Example
        -------
        >>> from lighthit.receiver_vertex import ReceiverVertexConfig
        >>> entry = FirstEntry(SphereSurface(0.2), ReceiverVertexConfig())
        >>> entry.contract(SolverSettings())["radius_m"]
        0.2
        """
        return dict(first_entry_contract(radius_m=float(self.surface.radius_m), config=self.config,
                                         scattering_degree=settings.scattering_degree),
                    convergence_verified=False)


def first_entry_contract(*, radius_m: float, config: "ReceiverVertexConfig",
                         scattering_degree: int) -> dict:
    r"""The glass boundary that enters :func:`table_key`: schema, radius, solver, vertex numerics, :math:`L`.

    The table stores it with ``convergence_verified`` added
    (:meth:`FirstEntry.contract`); a kernel compares its own with the stored
    one key by key.

    Parameters
    ----------
    radius_m : float
        Glass radius :math:`R_g`, m.
    config : ReceiverVertexConfig
        Numerics of the boundary vertex.
    scattering_degree : int
        :math:`L`.

    Returns
    -------
    dict

    Example
    -------
    >>> from lighthit.receiver_vertex import ReceiverVertexConfig
    >>> contract = first_entry_contract(radius_m=0.2, config=ReceiverVertexConfig(),
    ...                                 scattering_degree=96)
    >>> contract["schema"], contract["solver"]
    ('lighthit/first-entry-sphere/1', 'boundary-jump-exact-free-tail')
    """
    return dict(schema=FIRST_ENTRY_SCHEMA, radius_m=float(radius_m), solver=FIRST_ENTRY_SOLVER,
                numerics=config.record(), scattering_degree=scattering_degree)


def first_entry(receiver_surface: SphereSurface, receiver_config: "ReceiverVertexConfig | None",
                grid: CacheGrid) -> FirstEntry:
    r"""The glass sphere of a first-entry table, checked against the grid.

    Parameters
    ----------
    receiver_surface : SphereSurface
        One explicit radius.
    receiver_config : ReceiverVertexConfig or None
        The defaults if ``None``.
    grid : CacheGrid
        Its first radius must lie outside the glass.

    Returns
    -------
    FirstEntry

    Example
    -------
    >>> first_entry(SphereSurface(0.2), None, CacheGrid([1.0, 2.0], [0.0])).surface.radius_m
    array(0.2)
    """
    from .receiver_vertex import ReceiverVertexConfig
    if not isinstance(receiver_surface, SphereSurface) or receiver_surface.radius_m.ndim != 0:
        raise ValueError("one explicit spherical receiver radius required")
    if grid.radii_m[0] <= float(receiver_surface.radius_m):
        raise ValueError("cached sources must lie outside the glass")
    return FirstEntry(receiver_surface, receiver_config or ReceiverVertexConfig())


@dataclass(frozen=True)
class GlassBoundary:
    r"""The glass boundary of a build: the sphere and the contract written with the table.

    Attributes
    ----------
    receiver : FirstEntry or None
        ``None`` for a point OM.
    contract : dict
        :meth:`FirstEntry.contract`; empty for a point OM.
    """
    receiver: "FirstEntry | None"
    contract: dict


def glass_boundary(receiver_surface: SphereSurface | None,
                   receiver_config: "ReceiverVertexConfig | None", grid: CacheGrid,
                   settings: SolverSettings) -> GlassBoundary:
    r"""The glass boundary of a build, or the point OM if there is no surface.

    Parameters
    ----------
    receiver_surface : SphereSurface or None
        The glass sphere; ``None`` for a point OM.
    receiver_config : ReceiverVertexConfig or None
        Numerics of the vertex.
    grid : CacheGrid
        Checked by :func:`first_entry`.
    settings : SolverSettings

    Returns
    -------
    GlassBoundary

    Example
    -------
    >>> glass_boundary(None, None, CacheGrid([1.0, 2.0], [0.0]), SolverSettings()).contract
    {}
    """
    if receiver_surface is None:
        return GlassBoundary(receiver=None, contract={})
    receiver = first_entry(receiver_surface, receiver_config, grid)
    return GlassBoundary(receiver=receiver, contract=receiver.contract(settings))


# ---------------------------------------------------------------------------
# Step 6: interpolation in distance
# ---------------------------------------------------------------------------

def reference_amplitude(radii_m: ArrayLike, absorption_per_m: float) -> np.ndarray:
    r"""Spreading and absorption divided out of a table before interpolation (step 6).

    .. math::
        s(r) = \frac{e^{-\mu_a r}}{4\pi r^2}.

    Parameters
    ----------
    radii_m : array
        :math:`r`, m.
    absorption_per_m : float
        :math:`\mu_a`, 1/m.

    Returns
    -------
    array
        :math:`s(r)`, m\ :sup:`-2`.

    Example
    -------
    >>> reference_amplitude([1.0], 0.0) * 4 * np.pi
    array([1.])
    """
    radii = np.asarray(radii_m, float)
    return np.exp(-absorption_per_m * radii) / (4 * np.pi * radii ** 2)


def flight_phase(omega_per_ns: np.ndarray, radii_m: np.ndarray, speed_m_per_ns: float, *,
                 inverse: bool = False) -> np.ndarray:
    r"""Phase of the flight time, :math:`e^{i\omega r/v}`, or its inverse (step 6).

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    radii_m : (R,) array
        :math:`r`, m.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    inverse : bool
        :math:`e^{-i\omega r/v}` if true.

    Returns
    -------
    (W, R) complex array

    Example
    -------
    >>> np.round(flight_phase(np.array([np.pi]), np.array([1.0]), 1.0), 12) + 0.0
    array([[-1.+0.j]])
    """
    if inverse:
        return np.exp(-1j * omega_per_ns[:, None] * radii_m[None, :] / speed_m_per_ns)
    return np.exp(1j * omega_per_ns[:, None] * radii_m[None, :] / speed_m_per_ns)


# ---------------------------------------------------------------------------
# The table
# ---------------------------------------------------------------------------

@dataclass
class DirectionalCache:
    r"""The table :math:`t_{\ell\lambda|\mu|}(r, \omega)` of one medium, with its interpolation in distance.

    Attributes
    ----------
    grid : CacheGrid
        Radii :math:`r_i` and frequencies :math:`\omega_w`.
    medium : Medium
        The medium of one wavelength band.
    settings : SolverSettings
        :math:`L = ` ``scattering_degree``, :math:`L_s = ` ``spatial_degree``
        and the :math:`k` quadrature.
    table : CouplingTable
        :math:`L_s`, :math:`L_A` and the order of the pairs.
    coefficients : (W, R, L_s + 1, P, 2) complex array
        :math:`t` at the grid; the last axis is
        :data:`lighthit.cache.MOMENT_ORDERS`, m\ :sup:`-2`.
    timings_s : dict
        Times of the steps of the build, s, and the sizes.
    angular_backend : str
        Backend of the angular solve.
    radial_phase : {"none", "flight"}
        Whether :meth:`coefficients_at` removes :math:`e^{i\omega r/v}`
        before the spline.
    receiver_contract : dict
        The glass boundary (:meth:`FirstEntry.contract`); empty for a point
        OM.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> cache = DirectionalCache.build(synthetic_medium(), settings,
    ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6, omega_per_ns=[0.0]),
    ...                                acceptance_degree=1)
    >>> cache.coefficients.shape, cache.degree, cache.acceptance_degree
    ((1, 6, 5, 3, 2), 4, 1)
    """
    grid: CacheGrid
    medium: Medium
    settings: SolverSettings
    table: CouplingTable
    coefficients: np.ndarray
    timings_s: dict = field(default_factory=dict)
    angular_backend: str = "numpy"
    radial_phase: str = "none"
    receiver_contract: dict = field(default_factory=dict)
    _spline_cache: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        expected = (len(self.grid.omega_per_ns), len(self.grid.radii_m),
                    self.table.source_degree + 1, self.table.pairs, len(MOMENT_ORDERS))
        self.coefficients = np.asarray(self.coefficients, dtype=complex)
        if self.coefficients.shape != expected:
            raise ValueError(f"coefficients must have shape {expected}")
        if len(self.grid.radii_m) < 2:
            raise ValueError("Interpolation requires at least two radii")
        if not np.isfinite(self.coefficients).all():
            raise ValueError("coefficients must be finite")
        if self.radial_phase not in ("none", "flight"):
            raise ValueError("radial_phase must be 'none' or 'flight'")
        self.receiver_contract = dict(self.receiver_contract)
        if self.receiver_contract:
            radius = self.receiver_contract.get("radius_m", np.nan)
            if (self.receiver_contract.get("schema") != FIRST_ENTRY_SCHEMA
                    or not np.isscalar(radius) or not np.isfinite(radius)
                    or radius <= 0 or self.grid.radii_m[0] <= radius):
                raise ValueError("invalid first-entry receiver contract")

    @property
    def radius_range_m(self) -> tuple[float, float]:
        """First and last radius of the grid, m."""
        return float(self.grid.radii_m[0]), float(self.grid.radii_m[-1])

    @property
    def degree(self) -> int:
        r"""Source degree :math:`L_s`."""
        return self.table.source_degree

    @property
    def acceptance_degree(self) -> int:
        r"""OM degree :math:`L_A`."""
        return self.table.acceptance_degree

    # -- construction --------------------------------------------------------

    @classmethod
    def build(cls, medium: Medium, settings: SolverSettings, grid: CacheGrid,
              acceptance_degree: int, *, angular_backend: str = "numpy",
              radius_chunk: int | None = None, progress: Callable | None = None,
              scratch_dir: str | Path | None = None, radial_phase: str = "none",
              report: dict | None = None, receiver_surface: SphereSurface | None = None,
              receiver_config: "ReceiverVertexConfig | None" = None,
              reuse_receiver_cache: "DirectionalCache | None" = None) -> "DirectionalCache":
        r"""Build the table of one medium (steps 1-5 of the module docstring).

        Limit :math:`\mu_s \to 0`: no light is scattered, the table is zero
        and steps 2 to 5 are skipped.

        Parameters
        ----------
        medium : Medium
        settings : SolverSettings
            :math:`L`, :math:`L_s` = ``spatial_degree`` and the :math:`k`
            quadrature.
        grid : CacheGrid
        acceptance_degree : int
            :math:`L_A`.
        angular_backend : {"numpy", "numba"}
        radius_chunk : int, optional
            Radii per block of the Bessel table of step 2; by default the most that
            fit :data:`BESSEL_BLOCK_BYTES`. With more radii than one block
            the blocks go to a temporary directory.
        progress : callable, optional
            ``progress(done, total)`` after each frequency.
        scratch_dir : path, optional
            Parent of the temporary directory.
        radial_phase : {"none", "flight"}
            See :meth:`coefficients_at`.
        report : dict, optional
            Updated with :attr:`timings_s`.
        receiver_surface : SphereSurface, optional
            Count the light at the first entry into this glass sphere; a
            point OM without it.
        receiver_config : ReceiverVertexConfig, optional
            Numerics of the glass vertex; the defaults if omitted.
        reuse_receiver_cache : DirectionalCache, optional
            A first-entry table of the same physics, numerics and grid at a
            lower :math:`L_A`: its pairs are copied and the vertex returns
            only the higher OM degrees.

        Returns
        -------
        DirectionalCache

        Example
        -------
        See the class. Without scattering the table is zero:

        >>> from dataclasses import replace
        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=4, spatial_degree=2, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> clear = replace(synthetic_medium(), scattering_per_m=0.0)
        >>> cache = DirectionalCache.build(clear, settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0]),
        ...                                acceptance_degree=1)
        >>> bool(np.any(cache.coefficients))
        False
        """
        check_angular_backend(angular_backend)
        timer = StepTimer()
        glass = glass_boundary(receiver_surface, receiver_config, grid, settings)

        # 1. couplings
        table = CouplingTable.build(settings.spatial_degree, acceptance_degree)
        receiver = glass.receiver
        if reuse_receiver_cache is not None:
            receiver = reused_first_entry(
                reuse_receiver_cache, receiver=receiver, medium=medium, settings=settings,
                grid=grid, table=table, radial_phase=radial_phase,
                receiver_contract=glass.contract)

        k_per_m, weight_per_m = settings.quadrature()
        coefficients = np.zeros((len(grid.omega_per_ns), len(grid.radii_m),
                                 table.source_degree + 1, table.pairs, len(MOMENT_ORDERS)),
                                complex)
        solve_report = {}
        sizes = TableSizes()
        if medium.scattering_per_m > 0:
            with TemporaryDirectory(prefix="lighthit-bessel-", dir=scratch_dir) as block_folder:
                # 2. Bessel weights once for all frequencies, in blocks of radii
                with timer.step("spatial_weights"):
                    blocks = BesselBlocks.compute(
                        k_per_m, weight_per_m, radii_m=grid.radii_m,
                        top_J=int(table.triple_J.max()) if table.triples else 0,
                        radius_chunk=radius_chunk, folder=Path(block_folder))
                sizes = TableSizes(bessel_block_bytes=blocks.max_block_bytes,
                                   temporary_disk_bytes=blocks.scratch_bytes)
                for w, frequency in enumerate(grid.omega_per_ns):
                    # 3. angular rows
                    with timer.step("angular_solve"):
                        rows = angular_rows(k_per_m, frequency, medium, settings=settings,
                                            table=table, backend=angular_backend,
                                            receiver=receiver, report=solve_report)
                    with timer.step("contraction"):
                        # 4. fold of +-nu
                        g = fold_azimuthal_blocks(rows, table, len(k_per_m))
                        # 5. Bessel transform and pairs, block by block
                        blocks.transform_into(coefficients[w], g, table)
                    if progress is not None:
                        progress(w + 1, len(grid.omega_per_ns))

        if reuse_receiver_cache is not None:
            copy_reused_pairs(coefficients, table=table, old=reuse_receiver_cache)
        timings = build_report(
            timer, sizes=sizes, k_nodes=len(k_per_m), grid=grid, table=table,
            coefficients=coefficients, solve_report=solve_report, glass=receiver is not None,
            reused_degree=(None if reuse_receiver_cache is None
                           else reuse_receiver_cache.acceptance_degree))
        if report is not None:
            report.update(timings)
        return cls(grid=grid, medium=medium, settings=settings, table=table,
                   coefficients=coefficients, timings_s=timings, angular_backend=angular_backend,
                   radial_phase=radial_phase, receiver_contract=glass.contract)

    # -- step 6: interpolation -------------------------------------------------

    def coefficients_at(self, radii_m: ArrayLike) -> np.ndarray:
        r"""The table at any radii of the grid range, by a cubic spline in :math:`\ln r` (step 6).

        .. math::
            t(r) = s(r)\, e^{i\omega r/v}\,
            \mathrm{Spline}_{\ln r}\!\Big[\frac{t(r_i)\, e^{-i\omega r_i/v}}{s(r_i)}\Big](\ln r),

        the flight phase only with ``radial_phase="flight"``. The spline is
        not-a-knot (:class:`scipy.interpolate.CubicSpline`), built once and
        kept.

        Parameters
        ----------
        radii_m : (N,) array
            Radii within :attr:`radius_range_m`, m.

        Returns
        -------
        (W, N, L_s + 1, P, 2) complex array
            :math:`t`, m\ :sup:`-2`.

        Notes
        -----
        With at least :data:`lighthit.cache.MIN_CUBIC_RADII` radii the
        error of the not-a-knot cubic spline of a smooth function falls as
        :math:`h^4`, :math:`h = \Delta\ln r`, and a cubic in :math:`\ln r`
        is reproduced exactly (``tests/test_directional.py``); with 2 or 3
        radii the spline is the line or the parabola through them. There is no
        extrapolation.

        Example
        -------
        At a grid radius the spline returns the table:

        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> cache = DirectionalCache.build(synthetic_medium(), settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6, omega_per_ns=[0.0]),
        ...                                acceptance_degree=0)
        >>> bool(np.allclose(cache.coefficients_at([cache.grid.radii_m[2]])[:, 0],
        ...                  cache.coefficients[:, 2], rtol=1e-13, atol=0))
        True
        """
        radii = np.atleast_1d(np.asarray(radii_m, float))
        if (radii.ndim != 1 or not len(radii) or not np.isfinite(radii).all()
                or np.any(radii <= 0)):
            raise ValueError("radii_m must be a nonempty finite positive 1-D array")
        low, high = self.radius_range_m
        if np.any(radii < low) or np.any(radii > high):
            raise ValueError(f"radii_m outside the cached range [{low:g}, {high:g}] m; "
                             "extrapolation is not provided")
        key = ("spline", self.radial_phase)
        grid_r = self.grid.radii_m
        omega = self.grid.omega_per_ns
        absorption = self.medium.absorption_per_m
        if key not in self._spline_cache:
            scale = reference_amplitude(grid_r, absorption)
            if np.any(scale == 0):
                raise FloatingPointError("Reference amplitude underflow: reduce radius range")
            detrended = self.coefficients / scale[None, :, None, None, None]
            if self.radial_phase == "flight":
                detrended = detrended * flight_phase(
                    omega, grid_r, self.medium.speed_m_per_ns, inverse=True)[:, :, None, None, None]
            self._spline_cache[key] = CubicSpline(np.log(grid_r), detrended, axis=1)
        out = (self._spline_cache[key](np.log(radii))
               * reference_amplitude(radii, absorption)[None, :, None, None, None])
        if self.radial_phase == "flight":
            out = out * flight_phase(omega, radii,
                                     self.medium.speed_m_per_ns)[:, :, None, None, None]
        return out

    # -- file ------------------------------------------------------------------

    def metadata(self) -> dict:
        """The JSON part of the file: physics, settings, degrees, conventions.

        Returns
        -------
        dict

        Example
        -------
        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> cache = DirectionalCache.build(synthetic_medium(), settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0]),
        ...                                acceptance_degree=0)
        >>> cache.metadata()["detector_angular_model"], cache.metadata()["moment_orders"]
        ('exact_m_blocks', ['one_finite_L', 'two_or_more'])
        """
        return dict(kernel=KERNEL_KIND, medium=self.medium.record(), settings=asdict(self.settings),
                    acceptance_degree=self.table.acceptance_degree,
                    source_degree=self.table.source_degree,
                    timings_s=self.timings_s, angular_backend=self.angular_backend,
                    moment_orders=list(MOMENT_ORDERS), radial_phase=self.radial_phase,
                    receiver_contract=self.receiver_contract,
                    detector_angular_model="exact_m_blocks",
                    units="photons per m^2 effective area")

    def save(self, path: str | Path) -> None:
        """Write the table as ``.npz``: ``metadata`` (JSON), ``radii_m``, ``omega_per_ns``, ``coefficients``.

        Parameters
        ----------
        path : path
            The file; its folder is created.

        Returns
        -------
        None

        Example
        -------
        See :meth:`load`.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, metadata=json.dumps(self.metadata()),
                            radii_m=self.grid.radii_m, omega_per_ns=self.grid.omega_per_ns,
                            coefficients=self.coefficients)

    @classmethod
    def load(cls, path: str | Path) -> "DirectionalCache":
        """Read a table written by :meth:`save`.

        Parameters
        ----------
        path : path

        Returns
        -------
        DirectionalCache

        Example
        -------
        >>> import tempfile
        >>> from lighthit.medium import synthetic_medium
        >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
        ...                           k_panel_per_m=0.25, k_order=4)
        >>> cache = DirectionalCache.build(synthetic_medium(), settings,
        ...                                CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0]),
        ...                                acceptance_degree=0)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     cache.save(Path(folder) / "table.npz")
        ...     loaded = DirectionalCache.load(Path(folder) / "table.npz")
        >>> bool(np.array_equal(loaded.coefficients, cache.coefficients))
        True
        """
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"]))
            if tuple(metadata.get("moment_orders", MOMENT_ORDERS)) != MOMENT_ORDERS:
                raise ValueError("Unsupported cached scattering-order convention")
            if table_method(metadata) != KERNEL_KIND:
                raise ValueError(f"the table {path} was solved by the method {table_method(metadata)!r}, "
                                 f"this version of LightHit reads {KERNEL_KIND!r}: build the table again")
            grid = CacheGrid(data["radii_m"], data["omega_per_ns"])
            table = CouplingTable.build(metadata["source_degree"], metadata["acceptance_degree"])
            return cls(grid=grid, medium=Medium.from_record(metadata["medium"]),
                       settings=SolverSettings(**metadata["settings"]), table=table,
                       coefficients=data["coefficients"],
                       timings_s=metadata.get("timings_s", {}),
                       angular_backend=metadata.get("angular_backend", "numpy"),
                       radial_phase=metadata.get("radial_phase", "none"),
                       receiver_contract=metadata.get("receiver_contract", {}))


def table_method(metadata: dict) -> str:
    """The method that solved a stored table (:data:`KERNEL_KIND`).

    Parameters
    ----------
    metadata : dict
        :meth:`DirectionalCache.metadata` read from the file.

    Returns
    -------
    str

    Example
    -------
    >>> table_method({"kernel": "another"}), table_method({})
    ('another', 'directional_m_blocks')
    """
    return metadata.get("kernel", UNNAMED_KERNEL_KIND)


def check_reusable(old: DirectionalCache, *, medium: Medium, settings: SolverSettings,
                   grid: CacheGrid, table: CouplingTable, radial_phase: str,
                   receiver_contract: dict) -> None:
    r"""Refuse a table whose pairs cannot be reused by a build at a higher :math:`L_A`.

    The old table must be a first-entry table of the same medium (to the
    tolerance of :func:`lighthit._portable.same_values`), settings, glass,
    radial phase and grid, at a lower :math:`L_A`.

    Parameters
    ----------
    old : DirectionalCache
    medium, settings, grid, table, radial_phase, receiver_contract
        Those of the new build.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If any of them differs.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> grid = CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0])
    >>> old = DirectionalCache.build(synthetic_medium(), settings, grid, acceptance_degree=0)
    >>> check_reusable(old, medium=synthetic_medium(), settings=settings, grid=grid,
    ...                table=CouplingTable.build(4, 1), radial_phase="none", receiver_contract={})
    Traceback (most recent call last):
    ValueError: reused receiver cache must match physics, numerics and grids at lower acceptance degree
    """
    if (not receiver_contract or not isinstance(old, DirectionalCache)
            or old.acceptance_degree >= table.acceptance_degree
            or old.settings != settings or old.radial_phase != radial_phase
            or not same_values(old.medium.record(), medium.record())
            or not same_values({key: old.receiver_contract.get(key) for key in receiver_contract},
                               receiver_contract)
            or not np.array_equal(old.grid.radii_m, grid.radii_m)
            or not np.array_equal(old.grid.omega_per_ns, grid.omega_per_ns)):
        raise ValueError("reused receiver cache must match physics, numerics and grids "
                         "at lower acceptance degree")


def copy_reused_pairs(coefficients: np.ndarray, *, table: CouplingTable,
                      old: DirectionalCache) -> None:
    r"""Copy the pairs :math:`(\lambda, |\mu|)` of an old table into a new one, in place.

    Parameters
    ----------
    coefficients : (W, R, L_s + 1, P, 2) complex array
        The new table, overwritten where the old one has the pair.
    table : CouplingTable
        Pairs of the new table.
    old : DirectionalCache
        The table checked by :func:`check_reusable`.

    Returns
    -------
    None

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> old = DirectionalCache.build(synthetic_medium(), settings,
    ...                              CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0]),
    ...                                acceptance_degree=0)
    >>> new = np.zeros((1, 4, 5, 3, 2), complex)
    >>> copy_reused_pairs(new, table=CouplingTable.build(4, 1), old=old)
    >>> bool(np.array_equal(new[..., 0, :], old.coefficients[..., 0, :])), bool(new[..., 1:, :].any())
    (True, False)
    """
    for p, (lam, mu) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        indices = np.flatnonzero((old.table.pair_lambda == lam) & (old.table.pair_mu == mu))
        if len(indices):
            coefficients[:, :, :, p, :] = old.coefficients[:, :, :, indices[0], :]


def reused_first_entry(old: DirectionalCache, *, receiver: "FirstEntry | None",
                       medium: Medium, settings: SolverSettings, grid: CacheGrid,
                       table: CouplingTable, radial_phase: str,
                       receiver_contract: dict) -> "FirstEntry":
    r"""The glass sphere of a build that reuses the pairs of an old first-entry table.

    After :func:`check_reusable` the vertex has to return only the OM degrees
    above the old :math:`L_A`; the rest is copied by :func:`copy_reused_pairs`.

    Parameters
    ----------
    old : DirectionalCache
        The table to reuse.
    receiver : FirstEntry or None
        The glass sphere of the new build.
    medium, settings, grid, table, radial_phase, receiver_contract
        Those of the new build (:func:`check_reusable`).

    Returns
    -------
    FirstEntry
        ``receiver`` with ``minimum_return_degree`` = :math:`L_A^{old} + 1`.

    Raises
    ------
    ValueError
        If the old table cannot be reused.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> grid = CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0])
    >>> old = DirectionalCache.build(synthetic_medium(), settings, grid, acceptance_degree=0)
    >>> reused_first_entry(old, receiver=None, medium=synthetic_medium(), settings=settings,
    ...                    grid=grid, table=CouplingTable.build(4, 1), radial_phase="none",
    ...                    receiver_contract={})
    Traceback (most recent call last):
    ValueError: reused receiver cache must match physics, numerics and grids at lower acceptance degree
    """
    check_reusable(old, medium=medium, settings=settings, grid=grid, table=table,
                   radial_phase=radial_phase, receiver_contract=receiver_contract)
    return FirstEntry(receiver.surface, receiver.config,
                      minimum_return_degree=old.acceptance_degree + 1)


class StepTimer:
    r"""Seconds spent in the named steps of a build.

    Example
    -------
    >>> timer = StepTimer()
    >>> with timer.step("angular_solve"):
    ...     pass
    >>> sorted(timer.seconds), timer.total_s() >= timer.seconds["angular_solve"]
    (['angular_solve'], True)
    """

    def __init__(self) -> None:
        self.seconds: dict[str, float] = defaultdict(float)
        self._start = perf_counter()

    @contextmanager
    def step(self, name: str) -> Iterator[None]:
        r"""Add the time of the ``with`` block to the step ``name``.

        Parameters
        ----------
        name : str
            Key of :attr:`seconds`.
        """
        before = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] += perf_counter() - before

    def total_s(self) -> float:
        r"""Seconds since the timer was made."""
        return perf_counter() - self._start


@dataclass(frozen=True)
class TableSizes:
    r"""Sizes of the Bessel blocks of a build, bytes.

    Attributes
    ----------
    bessel_block_bytes : int
        Largest block of :class:`BesselBlocks`.
    temporary_disk_bytes : int
        Bytes written to the temporary folder.
    """
    bessel_block_bytes: int = 0
    temporary_disk_bytes: int = 0


def build_report(timer: StepTimer, *, sizes: TableSizes, k_nodes: int, grid: CacheGrid,
                 table: CouplingTable, coefficients: np.ndarray, solve_report: dict,
                 glass: bool, reused_degree: int | None) -> dict:
    r"""The record of a build stored in :attr:`DirectionalCache.timings_s`.

    Parameters
    ----------
    timer : StepTimer
        Steps ``spatial_weights`` (step 2), ``angular_solve`` (step 3) and
        ``contraction`` (steps 4 and 5).
    sizes : TableSizes
    k_nodes : int
        Number of :math:`k` nodes.
    grid : CacheGrid
    table : CouplingTable
    coefficients : (W, R, L_s + 1, P, 2) complex array
        The table, for its size.
    solve_report : dict
        Diagnostics of the angular solve; its ``receiver_boundary_runs`` is
        kept only for a glass build.
    glass : bool
        Whether the light is counted at the first entry into glass.
    reused_degree : int or None
        :math:`L_A` of the reused table, if any.

    Returns
    -------
    dict
        Seconds (the times of the steps and ``total``), counts and bytes.

    Example
    -------
    >>> timer = StepTimer()
    >>> table = CouplingTable.build(0, 0)
    >>> report = build_report(timer, sizes=TableSizes(), k_nodes=3,
    ...                       grid=CacheGrid([1.0, 2.0], [0.0]), table=table,
    ...                       coefficients=np.zeros((1, 2, 1, 1, 2), complex),
    ...                       solve_report={}, glass=False, reused_degree=None)
    >>> report["radii"], report["triples"], report["output_bytes"]
    (2, 1, 64)
    """
    solve_report = dict(solve_report)
    boundary_runs = solve_report.pop("receiver_boundary_runs", [])
    report = dict(spatial_weights=timer.seconds["spatial_weights"],
                  angular_solve=timer.seconds["angular_solve"],
                  contraction=timer.seconds["contraction"], total=timer.total_s(),
                  k_nodes=k_nodes, radii=len(grid.radii_m), source_degree=table.source_degree,
                  acceptance_degree=table.acceptance_degree, triples=table.triples,
                  pairs=table.pairs, frequencies=len(grid.omega_per_ns),
                  bessel_block_bytes=sizes.bessel_block_bytes,
                  temporary_disk_bytes=sizes.temporary_disk_bytes,
                  output_bytes=coefficients.nbytes, **solve_report)
    if glass:
        report["receiver_boundary_runs"] = boundary_runs
    if reused_degree is not None:
        report["reused_acceptance_degree"] = reused_degree
    return report


def table_key(*, band: dict, settings: SolverSettings, omega_per_ns: ArrayLike,
              radial_range_m: tuple, radial_nodes: int, radial_phase: str,
              acceptance_degree: int, receiver_contract: dict) -> str:
    r"""Name of the table file of one wavelength band: what changes its numbers, hashed.

    .. math::
        \mathrm{key} = \mathrm{SHA256}\big(\mathrm{JSON}(\text{band, settings},
        \omega, \text{range}, n_r, \text{phase}, L_A, \text{kind},
        \text{glass})\big)[:20].

    The radii are geometric (:meth:`lighthit.cache.CacheGrid.geometric`), so
    the range and their number fix them. The hashed payload is the JSON of a
    dict with the keys ``medium``, ``settings``, ``omega``, ``range``,
    ``nodes``, ``phase``, ``acceptance_degree``, ``kernel`` and
    ``receiver_contract``, sorted by name; a change in any value renames the
    file (``tests/test_directional.py``).

    Parameters
    ----------
    band : dict
        The medium of the band without its provenance label
        (``TransportKernel.band_key``).
    settings : SolverSettings
    omega_per_ns : (W,) array
        Frequencies, rad/ns.
    radial_range_m : (2,) sequence
        First and last radius, m.
    radial_nodes : int
        Number of radii.
    radial_phase : {"none", "flight"}
        Phase removed before the spline (:meth:`DirectionalCache.coefficients_at`).
    acceptance_degree : int
        :math:`L_A`.
    receiver_contract : dict
        The glass boundary (:func:`first_entry_contract`), empty for a point OM.

    Returns
    -------
    str
        :data:`KEY_DIGITS` hex digits.

    Example
    -------
    >>> key = table_key(band=dict(absorption_per_m=0.02), settings=SolverSettings(),
    ...                 omega_per_ns=[0.0], radial_range_m=(3.0, 300.0), radial_nodes=220,
    ...                 radial_phase="flight", acceptance_degree=3, receiver_contract={})
    >>> len(key)
    20
    """
    if radial_phase not in ("none", "flight"):
        raise ValueError("radial_phase must be 'none' or 'flight'")
    payload = {"medium": band, "settings": asdict(settings),
               "omega": np.asarray(omega_per_ns).tolist(),
               "range": list(radial_range_m), "nodes": radial_nodes, "phase": radial_phase,
               "acceptance_degree": acceptance_degree, "kernel": KERNEL_KIND,
               "receiver_contract": receiver_contract}
    return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:KEY_DIGITS]


# ---------------------------------------------------------------------------
# Step 7: the response, equation (*), in numpy
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ResponseInputs:
    r"""The checked arguments of :func:`directional_response`.

    Attributes
    ----------
    receivers_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes :math:`\hat n`, unit vectors.
    alpha : (>= L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    omega_per_ns : (W,) array
        Frequencies of the source, rad/ns.
    frequency_indices : (W,) int array
        Their positions in the frequency grid of the table.
    """
    receivers_m: np.ndarray
    look_directions: np.ndarray
    alpha: np.ndarray
    omega_per_ns: np.ndarray
    frequency_indices: np.ndarray


def check_response_inputs(cache: DirectionalCache, source: "AxialSource", *,
                          receivers_m: ArrayLike, look_directions: ArrayLike,
                          alpha: ArrayLike, source_omega_per_ns: ArrayLike,
                          frequency_indices: ArrayLike | None,
                          cell_chunk: int) -> ResponseInputs:
    r"""Arrays and checks of the arguments of :func:`directional_response`.

    Parameters
    ----------
    cache : DirectionalCache
    source : AxialSource
        Must carry at least the degree :math:`L_s` of the table and one
        channel column per frequency.
    receivers_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes; unit vectors to :data:`UNIT_TOLERANCE`.
    alpha : array
        :math:`\alpha_\lambda`, at least :math:`L_A + 1` values.
    source_omega_per_ns : (W,) array
        Must equal the table frequencies at ``frequency_indices``.
    frequency_indices : (W,) int array or None
        All frequencies of the table if ``None``.
    cell_chunk : int
        Positive integer.

    Returns
    -------
    ResponseInputs

    Raises
    ------
    ValueError
        For a shape, a norm, an index, a frequency grid or a degree that does
        not fit.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=2, spatial_degree=2, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> cache = DirectionalCache.build(synthetic_medium(), settings,
    ...                                CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0]),
    ...                                acceptance_degree=0)
    >>> source = SimpleNamespace(degree=2, channels=np.zeros((1, 1, 1)))
    >>> inputs = check_response_inputs(cache, source, receivers_m=[[5.0, 0.0, 0.0]],
    ...     look_directions=[[0.0, 0.0, 2.0]], alpha=[1.0], source_omega_per_ns=[0.0],
    ...     frequency_indices=None, cell_chunk=64)
    Traceback (most recent call last):
    ValueError: look_directions must be unit vectors
    """
    omega = np.asarray(source_omega_per_ns, float)
    receivers = np.atleast_2d(np.asarray(receivers_m, float))
    looks = np.atleast_2d(np.asarray(look_directions, float))
    alpha = np.asarray(alpha, float)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
        raise ValueError("receivers must be a nonempty (D,3) array")
    if looks.shape != receivers.shape:
        raise ValueError("look_directions must match receivers")
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.0, rtol=0, atol=UNIT_TOLERANCE):
        raise ValueError("look_directions must be unit vectors")
    if not isinstance(cell_chunk, (int, np.integer)) or cell_chunk < 1:
        raise ValueError("cell_chunk must be a positive integer")
    table_omega = np.asarray(cache.grid.omega_per_ns, float)
    if frequency_indices is None:
        indices = np.arange(len(table_omega))
    else:
        indices = np.asarray(frequency_indices)
        if indices.ndim != 1 or not len(indices) or indices.dtype.kind not in "iu":
            raise ValueError("frequency_indices must be a nonempty integer vector")
    if len(indices) != len(omega) or not np.array_equal(table_omega[indices], omega):
        raise ValueError("source and kernel frequency grids differ")
    if len(alpha) < cache.acceptance_degree + 1:
        raise ValueError("alpha must cover the acceptance degree of the cache")
    if source.degree < cache.degree:
        raise ValueError("the source carries fewer degrees than the cache")
    if np.asarray(source.channels).shape[2] != len(omega):
        raise ValueError("source and kernel frequency grids differ")
    return ResponseInputs(receivers_m=receivers, look_directions=looks, alpha=alpha,
                          omega_per_ns=omega, frequency_indices=indices)


def om_pair_weights(coefficients: np.ndarray, harmonics: np.ndarray, alpha_pair: np.ndarray, *,
                    table: CouplingTable) -> np.ndarray:
    r"""The OM factor of equation :math:`(*)`, :math:`\alpha_\lambda\, t_{\ell\lambda|\mu|}\, Y_{\lambda\mu}(\hat n)`, per signed :math:`\mu`.

    The table holds :math:`|\mu|` only; both signs of :math:`\mu` share
    :math:`t_{\ell\lambda|\mu|}` and differ in :math:`Y_{\lambda\mu}`.
    :math:`Y_{\lambda\mu}` is the column :math:`\lambda^2 + \lambda + \mu` of
    :func:`lighthit.axial_source.real_spherical_harmonics`; the output column of
    :math:`\mu` is :math:`\mu + L_A`.

    Parameters
    ----------
    coefficients : (W, N, L_s + 1, P, 2) complex array
        The table at the :math:`N` radii.
    harmonics : (N, (L_A + 1)^2) array
        :math:`Y_{\lambda\mu}(\hat n)` of the OM axis in the frame of
        :math:`\hat r`, of every pair.
    alpha_pair : (P,) array
        :math:`\alpha_\lambda` of the :math:`\lambda` of every pair, sr.
    table : CouplingTable

    Returns
    -------
    (W, N, L_s + 1, 2 L_A + 1, 2) complex array
        Weight of the channel :math:`S_{\ell\mu}` for :math:`-L_A \le \mu \le L_A`.

    Example
    -------
    With :math:`L_A = 0` the weight is :math:`\alpha_0\, t\, Y_{00}`:

    >>> table = CouplingTable.build(0, 0)
    >>> weight = om_pair_weights(np.full((1, 1, 1, 1, 2), 2.0 + 0j), np.full((1, 1), 0.5),
    ...                          np.array([3.0]), table=table)
    >>> weight.shape, float(weight[0, 0, 0, 0, 0].real)
    ((1, 1, 1, 1, 2), 3.0)
    """
    L_A = table.acceptance_degree
    weight = np.zeros(coefficients.shape[:3] + (2 * L_A + 1, len(MOMENT_ORDERS)), complex)
    for p, (lam, mu) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        for sign in ((0,) if mu == 0 else (+1, -1)):
            column = sign * mu + L_A
            factor = alpha_pair[p] * harmonics[:, lam * lam + lam + sign * mu]
            weight[:, :, :, column, :] += (coefficients[:, :, :, p, :]
                                           * factor[None, :, None, None])
    return weight


def dense_source_channels(source: "AxialSource", degree: int, max_m: int) -> np.ndarray:
    r"""Source channels :math:`S_{\ell m}(\omega)` as a dense block, :math:`\ell \le` ``degree``, :math:`|m| \le` ``max_m``.

    An :class:`lighthit.axial_source.AxialSource` stores
    :math:`2\min(\ell, M) + 1` channels per degree; here every degree gets
    :math:`2\,` ``max_m`` :math:`+ 1` columns, zero where it has none.

    Parameters
    ----------
    source : AxialSource
    degree : int
        Highest :math:`\ell` kept.
    max_m : int
        Largest :math:`|m|` kept.

    Returns
    -------
    (cells, degree + 1, 2 max_m + 1, W) complex array
        Column ``m + max_m``.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> source = SimpleNamespace(channels=np.arange(4.0)[None, :, None], degree=1,
    ...                          azimuthal_degree=1)
    >>> dense_source_channels(source, 1, 1)[0, :, :, 0].real
    array([[0., 0., 0.],
           [1., 2., 3.]])
    """
    channels = np.asarray(source.channels)
    dense = np.zeros((channels.shape[0], degree + 1, 2 * max_m + 1, channels.shape[2]),
                     dtype=complex)
    cursor = 0
    for l in range(source.degree + 1):
        width = 2 * min(l, source.azimuthal_degree) + 1
        if l <= degree:
            keep = min(l, max_m)
            middle = cursor + min(l, source.azimuthal_degree)
            dense[:, l, max_m - keep:max_m + keep + 1] = channels[:, middle - keep:middle + keep + 1]
        cursor += width
    return dense


def directional_response(cache: DirectionalCache, source: "AxialSource", receivers_m: ArrayLike,
                         look_directions: ArrayLike, alpha: ArrayLike, *,
                         source_omega_per_ns: ArrayLike,
                         frequency_indices: ArrayLike | None = None,
                         cell_chunk: int = 64) -> np.ndarray:
    r"""Light counted by directional OMs from a source, by equation :math:`(*)` in numpy (step 7).

    For every OM and every source cell: :math:`\mathbf r` in the source
    frame (:func:`lighthit.rotation.pair_frame`), the source channels turned into the frame of
    :math:`\hat r` (:func:`lighthit.rotation.real_rotation_rows`), the OM axis in that frame
    (:func:`lighthit.rotation.components_in_frame`) and its harmonics, the table at :math:`r`
    (:meth:`DirectionalCache.coefficients_at`), and the sum :math:`(*)`;
    finally the time origin of the source,
    :math:`e^{i\omega t_{ref}}`. This is the definition of the fused
    :meth:`lighthit._directional_numba.PreparedDirectionalKernel.apply`.

    Parameters
    ----------
    cache : DirectionalCache
    source : AxialSource
        Cells, channels of degree at least :math:`L_s`, frame and
        ``reference_ns``.
    receivers_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes :math:`\hat n`, unit vectors; a photon travelling along
        :math:`\hat n` has :math:`x = 1` in the acceptance.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`, sr.
    source_omega_per_ns : (W,) array
        Frequencies of the source, equal to those of the table at
        ``frequency_indices``.
    frequency_indices : (W,) int array, optional
        Frequencies of the table used; all by default.
    cell_chunk : int
        Cells per block of the loop over cells; it bounds the memory of the
        weights (:func:`om_pair_weights`) to ``W * cell_chunk * (L_s + 1) *
        (2 L_A + 1) * 2`` complex numbers and changes only the order of the
        sums. The default 64 is a convention, not a measured optimum.

    Returns
    -------
    (W, D, 2) complex array
        Both scattered orders, photons per m\ :sup:`2` of effective area.

    Example
    -------
    An isotropic OM (:math:`\alpha_0 = 4\pi`) and an isotropic flash
    (:math:`S_{00} = 1/\sqrt{4\pi}`) give :math:`R = t_{000}(r)`, the table
    itself; ``tests/test_directional.py`` checks the general case against a
    quadrature over :math:`\hat k`:

    >>> from lighthit.medium import synthetic_medium
    >>> from lighthit.axial_source import AxialSource, AxisFrame, channel_index
    >>> settings = SolverSettings(scattering_degree=2, spatial_degree=2, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> cache = DirectionalCache.build(synthetic_medium(), settings,
    ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6, omega_per_ns=[0.0]),
    ...                                acceptance_degree=0)
    >>> angular_channels = channel_index(2, 0)
    >>> kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    >>> channels = np.zeros((1, len(kept), 1), complex)
    >>> channels[0, 0, 0] = 1 / np.sqrt(4 * np.pi)
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> flash = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
    ...                     channels=channels, kept=kept, channel_degree=channel_degree,
    ...                     degree=2, azimuthal_degree=0, reference_ns=0.0, summary={})
    >>> response = directional_response(cache, flash, receivers_m=[[5.0, 0.0, 0.0]],
    ...                                 look_directions=[[0.0, 0.0, 1.0]], alpha=[4 * np.pi],
    ...                                 source_omega_per_ns=[0.0])
    >>> bool(np.allclose(response[0, 0], cache.coefficients_at([5.0])[0, 0, 0, 0], rtol=1e-12))
    True
    """
    inputs = check_response_inputs(
        cache, source, receivers_m=receivers_m, look_directions=look_directions, alpha=alpha,
        source_omega_per_ns=source_omega_per_ns, frequency_indices=frequency_indices,
        cell_chunk=cell_chunk)
    table = cache.table
    L_A = table.acceptance_degree
    degree = cache.degree
    max_m = min(int(source.azimuthal_degree), degree)

    # cells, OMs and axes in the source frame
    dense = dense_source_channels(source, degree, max_m)
    frame = source.frame
    centre = np.asarray(frame.centre_m, float)
    local_points = frame.rotate(np.asarray(source.points_m(), float) - centre)
    local_receivers = frame.rotate(inputs.receivers_m - centre)
    local_looks = frame.rotate(inputs.look_directions)
    alpha_pair = inputs.alpha[table.pair_lambda]
    cells = len(local_points)
    total = np.zeros((len(inputs.omega_per_ns), len(local_receivers), len(MOMENT_ORDERS)), complex)
    for index in range(len(local_receivers)):
        for low in range(0, cells, cell_chunk):
            chunk = slice(low, min(low + cell_chunk, cells))
            # r of every pair; the source channels turned into the frame of r-hat
            vectors = local_receivers[index][None, :] - local_points[chunk]
            radius, cosine, phi = pair_frame(vectors)
            rows = real_rotation_rows(degree, max_out=L_A, max_in=max_m, cos_theta=cosine, phi=phi)
            rotated = np.einsum("plnm,plmw->plnw", rows, dense[chunk], optimize=True)
            # the OM axis in that frame and its harmonics Y_(lam mu)(n-hat)
            axis_local = components_in_frame(
                np.broadcast_to(local_looks[index], vectors.shape), cosine, phi)
            harmonics = real_spherical_harmonics(L_A, axis_local)
            # alpha_lam t_(l lam |mu|)(r) Y_(lam mu)(n-hat), summed over lam
            coefficients = cache.coefficients_at(radius)[inputs.frequency_indices]
            weight = om_pair_weights(coefficients, harmonics, alpha_pair, table=table)
            # equation (*): the sum over l and mu with the rotated channels
            total[:, index] += np.einsum("wplno,plnw->wo", weight, rotated, optimize=True)
    carrier = np.exp(1j * inputs.omega_per_ns * source.reference_ns)
    return total * carrier[:, None, None]
