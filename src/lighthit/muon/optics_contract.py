r"""The optics that the order-1 atlas of the primary muon assumes, and the check of a kernel.

Why
---
The order-1 atlas of the primary (:mod:`lighthit.muon.track_first_atlas`)
is built once per medium and OM response. Its charges and time CDFs are
sums over wavelength with the water, the efficiency and the acceptance of
the OM and its area folded in. A kernel may read the atlas only if it has
the same optics. The atlas therefore stores these optics, the *contract*,
together with their SHA-256 fingerprint, and the route compares every
kernel with them before the first query
(:meth:`lighthit.muon.track_first_atlas.TrackFirstAtlasStore.validate_kernel`).

The contract values are computed from the medium by quadrature and
interpolation. Another CPU or another maths library reproduces them only to
the last bits, and then the fingerprint differs although the optics are the
same. The check accepts such a kernel when the values stored with the atlas
are the ones that were fingerprinted and the kernel's values agree with
them within a relative :math:`10^{-9}`.

Notation
--------
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\lambda_j`          knots of the water tables and of     nm
                           the OM efficiency, with the ends
                           of the range
:math:`h_j`                half width of the interval           nm
                           :math:`[\lambda_j, \lambda_{j+1}]`
:math:`x_i,\ v_i`          Gauss-Legendre nodes and weights     1
                           on :math:`[-1, 1]`, order ``order``
:math:`\lambda_b,\ w_b`    nodes and weights of the spectral    nm, nm
                           rule
:math:`F`                  fingerprint: SHA-256 of the          --
                           contract written as JSON
:math:`\epsilon`           relative tolerance ``rtol``,         1
                           :data:`lighthit._portable.RTOL`
=========================  ===================================  ==========

Method
------
1. **Spectral rule** (:func:`primary_spectral_quadrature`). The water
   tables are interpolated linearly between their wavelengths and the
   efficiency between its knots, so the integrand of a spectral sum is
   smooth only inside each interval between two knots. On every interval a
   Gauss-Legendre rule of order :math:`p`:

   .. math::
       \lambda_b = \lambda_j + h_j\,(x_i + 1), \qquad w_b = h_j\, v_i,
       \qquad h_j = \frac{\lambda_{j+1} - \lambda_j}{2},

   exact for a polynomial of degree :math:`2p - 1` inside every interval.
   On the Baikal-GVD model with :math:`p = 2` this gives 70 nodes
   (``docs/computation.md``, "Order 1, muon primary").
2. **Contract** (:func:`track_first_optical_contract`): the Legendre
   coefficients of the acceptance, the area of the first OM, the HG
   anisotropy :math:`g`, :math:`p` and the number of nodes, the spectral
   tables of :func:`lighthit.prompt.spectral_tables` on the rule of step 1
   and the receiver contract of the kernel (radius of the glass); and
   :math:`F` of these values.
3. **Check** (:func:`contract_matches`): a kernel is accepted when the
   fingerprint of its contract is :math:`F`, or when the values stored with
   the atlas have the fingerprint :math:`F` and every number of the kernel's
   contract agrees with the stored one within :math:`\epsilon`, every string
   exactly (:func:`lighthit._portable.same_values`).

The rule of step 1 resolves the known kinks of the interpolated tables. It
does not show that the response has converged in wavelength, and it cannot
see the structure of an efficiency given only as a function. Docs:
``docs/muon-primary.md``.
"""
from __future__ import annotations

import json
from copy import copy
from hashlib import sha256
from typing import TYPE_CHECKING, Mapping

import numpy as np

from .._portable import RTOL, fingerprint, same_values
from ..model import WavelengthQuadrature
from ..phase_functions import phase_record

if TYPE_CHECKING:
    from ..medium import Medium
    from ..model import DetectorArray
    from ..transport import TransportKernel

__all__ = ["primary_spectral_quadrature", "track_first_optical_contract", "contract_matches",
           "PRIMARY_SPECTRAL_ORDER"]

#: Gauss-Legendre order :math:`p` of the spectral rule of the primary, per
#: interval between knots: the order of the order-1 atlas of the data
#: bundle (its manifest records ``spectral_order``), which a kernel must
#: match. The charge of pieces at 5, 20 and 80 m from the track is within
#: 1.8e-2, 6.7e-5 and 4.2e-7 of order 8 for :math:`p` = 1, 2 and 3
#: (``python scripts/atlas_settings.py spectral``). A change needs a new atlas.
PRIMARY_SPECTRAL_ORDER = 2


def primary_spectral_quadrature(medium: Medium, detector: DetectorArray, *,
                                order: int = PRIMARY_SPECTRAL_ORDER,
                                efficiency_knots_nm: np.ndarray | None = None,
                                wavelength_range_nm: tuple[float, float] | None = None
                                ) -> WavelengthQuadrature:
    r"""Gauss-Legendre rule of order :math:`p` on every interval between the knots (step 1).

    .. math::
        \lambda_b = \lambda_j + h_j\,(x_i + 1), \qquad w_b = h_j\, v_i,
        \qquad h_j = \frac{\lambda_{j+1} - \lambda_j}{2} .

    The knots are the ends of the range, the wavelengths of the water tables
    inside it and the knots of the efficiency inside it.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Water tables: ``wavelength_nm``, ``wavelength_range_nm``.
    detector : lighthit.model.DetectorArray
        OMs; ``detector.spectral_efficiency.wavelength_knots_nm`` gives the
        knots of the efficiency when ``efficiency_knots_nm`` is omitted.
    order : int
        :math:`p`, nodes per interval.
    efficiency_knots_nm : (K,) array, optional
        Knots of the efficiency, nm. An empty array states that the
        efficiency is smooth over the range.
    wavelength_range_nm : (float, float), optional
        Range of the rule, nm, inside the range of the medium; that of the
        medium if omitted.

    Returns
    -------
    lighthit.model.WavelengthQuadrature
        :math:`p` nodes per interval, increasing, with their weights.

    Notes
    -----
    Exact for a polynomial of degree :math:`2p - 1` inside every interval;
    ``tests/test_optics_contract.py`` integrates a piecewise quadratic.

    Example
    -------
    A medium of two wavelengths and a smooth efficiency: one interval, two nodes.

    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> rule = primary_spectral_quadrature(kernel.medium, kernel.detector, efficiency_knots_nm=[])
    >>> rule.wavelength_nm.round(2), float(rule.weight_nm.sum())
    (array([404.94, 555.06]), 260.0)
    """
    if isinstance(order, bool) or not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("order must be a positive integer")
    if efficiency_knots_nm is None:
        efficiency_knots_nm = getattr(detector.spectral_efficiency, "wavelength_knots_nm", None)
    if efficiency_knots_nm is None:
        raise ValueError("provide known efficiency wavelength knots; no smoothness assumption is implicit")
    knots = np.asarray(efficiency_knots_nm, float)
    if knots.ndim != 1 or not np.isfinite(knots).all() or np.any(knots <= 0):
        raise ValueError("efficiency knots must be a finite positive vector")
    low, high = wavelength_range_nm or medium.wavelength_range_nm
    if not medium.wavelength_range_nm[0] <= low < high <= medium.wavelength_range_nm[1]:
        raise ValueError("quadrature range must lie within medium table")

    # knots lambda_j: the range, the water wavelengths and the efficiency knots inside it
    water = medium.wavelength_nm
    edges = np.unique(np.r_[low, high, water[(water > low) & (water < high)],
                            knots[(knots > low) & (knots < high)]])

    # lambda_b = lambda_j + h_j (x_i + 1), w_b = h_j v_i on every interval
    x, v = np.polynomial.legendre.leggauss(order)
    half = np.diff(edges) / 2
    wavelengths = edges[:-1, None] + half[:, None] * (x[None, :] + 1)
    weights = half[:, None] * v[None, :]
    return WavelengthQuadrature(wavelengths.ravel(), weights.ravel())


def track_first_optical_contract(kernel: TransportKernel, *,
                                 spectral_order: int = PRIMARY_SPECTRAL_ORDER) -> tuple[dict, str]:
    """Optics of the order-1 atlas of the primary and their fingerprint :math:`F` (step 2).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OM efficiency, acceptance and area (of the first OM), glass.
    spectral_order : int
        :math:`p` of :func:`primary_spectral_quadrature`.

    Returns
    -------
    values : dict
        ``acceptance_alpha``, ``effective_area_m2``, ``g``,
        ``spectral_order``, ``spectral_nodes``, ``spectral_tables`` (the
        arrays of :func:`lighthit.prompt.spectral_tables` as lists) and
        ``receiver_contract``.
    digest : str
        :math:`F`, the SHA-256 of ``values`` written as sorted JSON.

    Notes
    -----
    The contract does not depend on the positions or orientations of the
    OMs: the atlas is the same for every detector of these optics.

    Example
    -------
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    >>> values, digest = track_first_optical_contract(kernel)
    >>> values["spectral_nodes"], len(digest)
    (2, 64)
    """
    from ..prompt import spectral_tables
    local = copy(kernel)
    local.wavelength = primary_spectral_quadrature(kernel.medium, kernel.detector, order=spectral_order,
                                                   wavelength_range_nm=kernel.config.wavelength_range_nm)
    tables = spectral_tables(local)
    values = dict(acceptance_alpha=np.asarray(kernel.acceptance()["alpha"]).tolist(),
                  effective_area_m2=float(kernel.detector.effective_area_m2[0]), **phase_record(kernel.medium.phase_function),
                  spectral_order=int(spectral_order), spectral_nodes=len(local.wavelength.wavelength_nm),
                  spectral_tables={key: np.asarray(value).tolist() for key, value in tables.items()})
    values["receiver_contract"] = kernel.receiver_contract()
    text = json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return values, sha256(text.encode()).hexdigest()


def contract_matches(actual: Mapping, stored: Mapping | None, stored_fingerprint: str | None, *,
                     allow_nan: bool = True, rtol: float = RTOL) -> bool:
    r"""True when the contract ``actual`` of a kernel is the contract of a table (step 3).

    Parameters
    ----------
    actual : dict
        Contract of the kernel (:func:`track_first_optical_contract`).
    stored : dict or None
        The table's record that holds its contract values; keys that are
        not in ``actual`` are ignored.
    stored_fingerprint : str or None
        :math:`F` recorded with the table.
    allow_nan : bool
        Accept NaN and infinities in the values.
    rtol : float
        :math:`\epsilon`.

    Returns
    -------
    bool
        ``fingerprint(actual) == F``; otherwise True if the stored values
        have the fingerprint :math:`F` and agree with ``actual`` within
        :math:`\epsilon`.

    Example
    -------
    A contract that differs from the stored one in the last bits:

    >>> stored = {"g": 0.9, "weights": [0.1, 0.2]}
    >>> table = dict(stored, optical_fingerprint=fingerprint(stored))
    >>> other_platform = {"g": 0.9, "weights": [0.1 * (1 + 1e-14), 0.2]}
    >>> contract_matches(other_platform, table, table["optical_fingerprint"])
    True
    >>> contract_matches({"g": 0.8, "weights": [0.1, 0.2]}, table, table["optical_fingerprint"])
    False
    """
    if fingerprint(actual, allow_nan=allow_nan) == stored_fingerprint:
        return True
    if stored is None or not all(key in stored for key in actual):
        return False
    recorded = {key: stored[key] for key in actual}
    if fingerprint(recorded, allow_nan=allow_nan) != stored_fingerprint:
        return False
    return same_values(actual, recorded, rtol=rtol)
