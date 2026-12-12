r"""Order-1 charge of a straight piece slightly slower than light: the yield ratio and one mode in :math:`s = 1/\beta^2 - 1`.

Why
---
The order-1 atlas (:mod:`lighthit.muon.track_first_atlas`) holds
:math:`\beta = 1`. A slower piece emits less light, by a factor known
exactly from the spectrum, on a narrower cone, which shifts where the
light meets the OM. A direct order-1 integral of such a piece costs a
full spectral and angular quadrature. Taking the yield out exactly leaves
a small change of shape; one more table per radius, the *mode* of that
change at one anchor :math:`\beta_a`, gives the charge of every
:math:`\beta \in [\beta_a, 1]` by a line in :math:`s`. The time
response is outside this class (:mod:`lighthit.muon.first_time_beta`).

Notation
--------
As in :mod:`lighthit.muon.track_first_atlas`, and:

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`s`                  :math:`1/\beta^2 - 1`                1
:math:`\beta_a,\ s_a`      the anchor (``anchor``, equal to     1
                           ``beta_min``) and its :math:`s`
:math:`w_b,\ n_b`          weight and phase index of the        nm, 1
                           spectral rule of the yield
:math:`Y'`                 yield slope (``yield_slope``)        1
:math:`r(s)`               yield ratio :math:`1 - sY'`          1
:math:`D^m_{L,R}(r_j, x)`  prefixes of the mode (``left``,      pe
                           ``right``)
:math:`q_j,\ d_j`          base and mode charge of a piece at   pe
                           radius :math:`r_j`
=========================  ===================================  ==========

Method
------
1. **Yield.** A piece with :math:`c_2 = -c_0/\beta^2` emits at node
   :math:`b` the yield :math:`c_0(1 - 1/(\beta n_b)^2) = c_0(1 - 1/n_b^2)
   - c_0 s/n_b^2`, linear in :math:`s`. Summed over the rule,

   .. math::
       r(s) = \frac{Y(s)}{Y(0)} = 1 - sY', \qquad
       Y' = \frac{\sum_b w_b/n_b^2}{\sum_b w_b - \sum_b w_b/n_b^2},

   exact. ``tools/tables/build_first_beta_charge.py`` takes the sums from
   the spectral tables of the primary rule
   (:func:`lighthit.prompt.spectral_tables`, ``s0w`` and ``s2w``).
2. **Mode** (the builder): at every radius node and cell of the base atlas
   the charges :math:`q_0` at :math:`\beta = 1` and :math:`q_a` at the anchor
   for the ten looks, and

   .. math::
       d = \frac{q_a/r(s_a) - q_0}{s_a},

   turned into monomial coefficients and prefixes :math:`D^m_{L,R}` as
   the base charge (:func:`lighthit.muon.track_first_atlas.monomial_coefficients`).
   Dividing by :math:`r(s_a)` first leaves in :math:`d` only the change
   of the cone; the yield, much the larger part, stays exact.
3. **Query** (:meth:`FirstChargeBetaAtlas.query_charge_many`): at each of
   the three radius nodes :math:`r_j` around :math:`\rho`, the base charge
   :math:`q_j` and the mode charge :math:`d_j` of the piece from the
   prefixes in :math:`x = u/\rho`, interpolated by PCHIP in :math:`x` (left
   or right prefixes, whichever cancel less), and

   .. math::
       q(\beta) = c_0' \exp\Big(\sum_j L_j \ln\big[r(s)(q_j + s\,d_j)\big]\Big),

   with :math:`L_j` the Lagrange weights of the three nodes. The line
   in :math:`s` is exact at :math:`\beta = 1` and at the anchor. A piece
   whose charge at a node with a nonzero weight is not positive is NaN;
   the caller computes it directly.
4. **Validity** (:meth:`FirstChargeBetaAtlas.supports_many`):
   :math:`\beta \in [\beta_a, 1]`, :math:`\rho` inside the radius nodes,
   the piece inside the :math:`x` edges and not shorter than
   ``minimum_span_over_rho`` times :math:`\rho` (narrower pieces fall
   inside one cell of the base grid, where its error is larger).

The builder checks the charge against direct order-1 integrals at six radii,
three looks, the anchor and three values of :math:`\beta` between it and 1
on six cuts, within 1 % of :math:`\max(|q|, 10^{-5}\,\text{pe})`. For the
data bundle (:math:`\beta_a = 0.999`, :math:`Y' = 1.2532`) the largest
error is 0.712 % (``docs/build-receiver-bundle.md``). Docs:
``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.interpolate import PchipInterpolator

from .track_first_atlas import acceptance_features, checked_source_range, source_cells

__all__ = ["SCHEMA", "RADIAL_NODES", "NEGLIGIBLE_RADIAL_WEIGHT", "FirstChargeBetaAtlas", "yield_ratio",
           "example_first_beta_atlas"]

#: Schema of the file of the mode.
SCHEMA = 'lighthit/first-charge-beta/1'

#: Radius nodes of the interpolation (step 3): three-point Lagrange, quadratic
#: in :math:`\rho`, the same bracket as the order :math:`\ge 2` atlas
#: (:data:`lighthit.muon.track_ge2_atlas.ROW_BRACKET`). The interpolation
#: error of :math:`\ln q` is of third order in the node spacing; the builder
#: checks it on every interval (``docs/build-receiver-bundle.md``).
RADIAL_NODES = 3

#: A node whose Lagrange weight is at most this is not asked for a positive
#: charge (step 3). A node of non-positive charge enters the sum as
#: :math:`L_j \ln(\text{tiny})`, :math:`\text{tiny}` the smallest normal
#: float, and changes :math:`q` by the factor
#: :math:`e^{L_j \ln \text{tiny}}`; for
#: :math:`|L_j| \le \epsilon/|\ln \text{tiny}|` that factor is 1 within
#: :math:`\epsilon`. At a node the other weights are exactly 0.
NEGLIGIBLE_RADIAL_WEIGHT = np.finfo(float).eps / abs(np.log(np.finfo(float).tiny))


def yield_ratio(beta: np.ndarray, yield_slope: float) -> np.ndarray:
    r"""Yield ratio :math:`r(s) = 1 - sY'` with :math:`s = 1/\beta^2 - 1` (step 1).

    Parameters
    ----------
    beta : array
        :math:`\beta`.
    yield_slope : float
        :math:`Y'`.

    Returns
    -------
    array
        :math:`r`.

    Example
    -------
    One wavelength with :math:`n = 1.35`: :math:`Y' = n^{-2}/(1 - n^{-2})`,
    and :math:`r` is :math:`(1 - 1/(\beta n)^2)/(1 - 1/n^2)`:

    >>> slope = 1.35**-2 / (1 - 1.35**-2)
    >>> bool(np.isclose(yield_ratio(0.99, slope), (1 - 1 / (0.99 * 1.35)**2) / (1 - 1 / 1.35**2), rtol=1e-14))
    True
    """
    s = 1 / np.asarray(beta, float)**2 - 1
    return 1 - s * yield_slope


class FirstChargeBetaAtlas:
    r"""The base order-1 atlas and the prefixes of the mode (steps 2-4).

    Attributes
    ----------
    base : lighthit.muon.track_first_atlas.TrackFirstAtlasStore
        With ``radii_m``, ``x_edges``, ``powers``, ``charge_left``,
        ``charge_right``, ``directory`` and ``validate_kernel``.
    metadata : dict
        ``beta_min``, ``anchor``, ``yield_slope``, ``minimum_span_over_rho``,
        ``base_manifest_sha256``, ``synthetic_validation_passed`` and the
        build record.
    left, right : (J, K + 1, 10) arrays
        :math:`D^m_L`, :math:`D^m_R`.
    """

    def __init__(self, path: str | Path, base, *, require_validated: bool = True) -> None:
        """Read the mode, check that it belongs to ``base`` and make the PCHIP tables.

        Parameters
        ----------
        path : str or Path
            ``.npz`` with ``schema``, ``metadata``, ``left``, ``right``.
        base : TrackFirstAtlasStore
            Its SHA-256 of ``manifest.json`` must be the one recorded.
        require_validated : bool
            Refuse a mode whose check of the builder did not pass.
        """
        self.base = base
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA:
                raise ValueError('unsupported Q1 beta atlas')
            self.metadata = json.loads(str(data['metadata']))
            self.left = data['left'].copy()
            self.right = data['right'].copy()
        digest = hashlib.sha256((base.directory / 'manifest.json').read_bytes()).hexdigest()
        if digest != self.metadata['base_manifest_sha256']:
            raise ValueError('Q1 beta mode belongs to another base atlas')
        if require_validated and not self.metadata.get('synthetic_validation_passed', False):
            raise ValueError('Q1 beta mode has not passed validation')
        if (self.left.shape != base.charge_left.shape or self.right.shape != self.left.shape
                or not np.isfinite(self.left).all() or not np.isfinite(self.right).all()):
            raise ValueError('invalid Q1 beta mode payload')
        # PCHIP in x of every prefix: (radius, power of t, cell, monomial)
        self._cubic = {name: np.moveaxis(PchipInterpolator(base.x_edges, table, axis=1).c, 2, 0)
                       for name, table in (('mode_left', self.left), ('mode_right', self.right),
                                           ('base_left', base.charge_left), ('base_right', base.charge_right))}

    @property
    def resident_bytes(self) -> int:
        """Memory of the mode and of the four PCHIP tables."""
        return self.left.nbytes + self.right.nbytes + sum(a.nbytes for a in self._cubic.values())

    def validate_kernel(self, kernel) -> None:
        """The optics check of the base atlas.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        """
        self.base.validate_kernel(kernel)

    def supports_many(self, rho: np.ndarray, beta: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        r"""True where :math:`\beta`, :math:`\rho` and the piece lie in the validated region (step 4).

        Parameters
        ----------
        rho, beta : arrays
            :math:`\rho` (m) and :math:`\beta`.
        lo, hi : arrays
            :math:`u_1 < u_2`, m.

        Returns
        -------
        bool array

        Example
        -------
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_first_beta_atlas(directory)
        ...     inside = model.supports_many(rho=np.array([4.0, 4.0, 4.0]), beta=np.array([0.999, 0.998, 1.0]),
        ...                                  lo=np.array([-4.0, -4.0, 0.0]), hi=np.array([8.0, 8.0, 0.01]))
        >>> inside.tolist()
        [True, False, False]
        """
        rho, beta, lo, hi = np.broadcast_arrays(*(np.asarray(v, float) for v in (rho, beta, lo, hi)))
        base = self.base
        with np.errstate(divide='ignore', invalid='ignore'):
            return ((self.metadata['beta_min'] <= beta) & (beta <= 1) & (base.radii_m[0] <= rho)
                    & (rho <= base.radii_m[-1])
                    & ((hi - lo) / rho >= self.metadata.get('minimum_span_over_rho', 0.))
                    & (lo < hi) & (lo / rho >= base.x_edges[0]) & (hi / rho <= base.x_edges[-1]))

    def _charge_at_node(self, prefix: tuple[str, str], *, node: np.ndarray, cells: np.ndarray, bounds: np.ndarray,
                        features: np.ndarray) -> np.ndarray:
        r"""Charge of every piece at its radius node ``node`` from one pair of prefixes, PCHIP in :math:`x` (step 3)."""
        def at(name, end):
            """sum_m f_m Q^m(x_end) of the cubic of cell i."""
            cell = cells[:, end]
            t = (bounds[:, end] - self.base.x_edges[cell])[:, None]
            coefficients = self._cubic[name][node, :, cell, :]
            value = ((coefficients[:, 0] * t + coefficients[:, 1]) * t + coefficients[:, 2]) * t + coefficients[:, 3]
            return np.einsum('ij,ij->i', value, features)

        left_low, left_high = at(prefix[0], 0), at(prefix[0], 1)
        right_low, right_high = at(prefix[1], 0), at(prefix[1], 1)
        # the side that cancels less
        return np.where(abs(left_low) + abs(left_high) <= abs(right_low) + abs(right_high),
                        left_high - left_low, right_low - right_high)

    def query_charge_many(self, rho: np.ndarray, look: np.ndarray, lo: np.ndarray, hi: np.ndarray,
                          beta: np.ndarray, *, coefficient0_per_m: float | np.ndarray = 1.,
                          enforce_span: bool = True) -> np.ndarray:
        r"""All-time order-1 charge :math:`q(\beta)` of N pieces (step 3).

        Parameters
        ----------
        rho : (N,) array
            :math:`\rho`, m.
        look : (N, 3) array
            Unit looks.
        lo, hi : (N,) arrays
            :math:`u_1 < u_2`, m.
        beta : (N,) array
            :math:`\beta \in [\beta_a, 1]`.
        coefficient0_per_m : float or (N,) array
            :math:`c_0' \ge 0`.
        enforce_span : bool
            Refuse pieces shorter than ``minimum_span_over_rho`` times
            :math:`\rho` (the builder's check turns it off).

        Returns
        -------
        (N,) array
            Charges, pe; NaN where a node with a nonzero weight is not positive.

        Example
        -------
        The example mode is :math:`0.2\,q`, so :math:`q(\beta) = r(s)(1 + 0.2s)\,q(1)`:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_first_beta_atlas(directory)
        ...     piece = dict(rho=np.array([7.0]), look=np.array([[0.0, 0.0, 1.0]]), lo=np.array([-7.0]),
        ...                  hi=np.array([14.0]))
        ...     ratio = (model.query_charge_many(**piece, beta=np.array([0.999]))
        ...              / model.query_charge_many(**piece, beta=np.array([1.0])))
        >>> s = 1 / 0.999**2 - 1
        >>> bool(np.isclose(ratio[0], yield_ratio(0.999, 0.8) * (1 + 0.2 * s), rtol=1e-12))
        True
        """
        base = self.base
        rho = np.asarray(rho, float)
        look = np.asarray(look, float)
        beta = np.broadcast_to(np.asarray(beta, float), rho.shape)
        if not np.isfinite(beta).all() or np.any(beta < self.metadata['beta_min']) or np.any(beta > 1):
            raise ValueError('beta outside validated Q1 mode')
        density = np.broadcast_to(np.asarray(coefficient0_per_m, float), rho.shape)
        if (rho.ndim != 1 or look.shape != (len(rho), 3) or not np.isfinite(rho).all()
                or not np.isfinite(look).all() or not np.allclose(np.linalg.norm(look, axis=1), 1.)
                or np.any(rho < base.radii_m[0]) or np.any(rho > base.radii_m[-1])
                or not np.isfinite(density).all() or np.any(density < 0)):
            raise ValueError('invalid Q1 beta geometry/density')
        if enforce_span and np.any((np.asarray(hi) - np.asarray(lo)) / rho
                                   < self.metadata.get('minimum_span_over_rho', 0.)):
            raise ValueError('Q1 interval narrower than validated charge grid')
        bounds = checked_source_range(np.column_stack((lo, hi)) / rho[:, None], base.x_edges)
        cells = source_cells(base.x_edges, bounds).cells
        features = acceptance_features(look, base.powers)
        s = 1 / beta**2 - 1
        ratio = yield_ratio(beta, self.metadata['yield_slope'])
        start = np.clip(np.searchsorted(base.radii_m, rho) - 1, 0, len(base.radii_m) - RADIAL_NODES)
        logarithm = np.zeros(len(rho))
        valid = np.ones(len(rho), bool)
        for offset in range(RADIAL_NODES):
            node = start + offset
            radius = base.radii_m[node]
            # Lagrange weight L_j
            weight = np.ones(len(rho))
            for other in range(RADIAL_NODES):
                if other != offset:
                    other_radius = base.radii_m[start + other]
                    weight *= (rho - other_radius) / (radius - other_radius)
            where = dict(node=node, cells=cells, bounds=bounds, features=features)
            mode = self._charge_at_node(('mode_left', 'mode_right'), **where)
            charge = self._charge_at_node(('base_left', 'base_right'), **where)
            # r(s) (q_j + s d_j)
            actual = ratio * (charge + s * mode)
            used = abs(weight) > NEGLIGIBLE_RADIAL_WEIGHT
            valid &= (~used) | (np.isfinite(actual) & (actual > 0))
            logarithm += weight * np.log(np.maximum(actual, np.finfo(float).tiny))
        return np.where(valid, density * np.exp(logarithm), np.nan)


def example_first_beta_atlas(directory: str | Path) -> FirstChargeBetaAtlas:
    r"""A base with a closed form and the mode :math:`0.2\,Q` (examples and tests).

    The base has radii 3, 5, 8, 12 m and only the constant monomial,
    :math:`Q_L(r, x) = A(r)(x - x_0)`, :math:`A(r) = e^{-0.1r - 0.002r^2}`;
    :math:`\ln A` is quadratic in :math:`r`, so the radial interpolation is
    exact, and a piece :math:`[-\rho, 2\rho]` has the charge :math:`3A(\rho)`.
    :math:`Y' = 0.8`, :math:`\beta_a = 0.999`. The radii, :math:`A(r)`,
    :math:`Y'`, :math:`\beta_a` and ``minimum_span_over_rho`` = 0.05 are
    example values.

    Parameters
    ----------
    directory : str or Path
        ``manifest.json`` and ``beta.npz`` are written here.

    Returns
    -------
    FirstChargeBetaAtlas

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     model = example_first_beta_atlas(directory)
    ...     charge = model.query_charge_many(rho=np.array([7.0]), look=np.array([[0.6, 0.0, 0.8]]),
    ...                                      lo=np.array([-7.0]), hi=np.array([14.0]), beta=np.array([1.0]))
    >>> bool(np.isclose(charge[0], 3 * np.exp(-0.7 - 0.002 * 49), rtol=1e-12))
    True
    """
    from .track_first_atlas import orientation_nodes
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'manifest.json').write_text('synthetic optical test')
    radii = np.array([3., 5., 8., 12.])
    x = np.array([-8.5, -4., 0., 1., 2., 4., 8.5])
    left = np.zeros((len(radii), len(x), 10))
    amplitude = np.exp(-.1 * radii - .002 * radii**2)
    left[:, :, 0] = amplitude[:, None] * (x - x[0])
    right = left[:, -1:] - left
    base = SimpleNamespace(directory=directory, radii_m=radii, x_edges=x, powers=orientation_nodes().powers,
                           charge_left=left, charge_right=right, validate_kernel=lambda kernel: True)
    metadata = dict(base_manifest_sha256=hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest(),
                    beta_min=.999, anchor=.999, minimum_span_over_rho=.05, yield_slope=.8,
                    synthetic_validation_passed=True)
    np.savez(directory / 'beta.npz', schema=SCHEMA, metadata=json.dumps(metadata), left=.2 * left, right=.2 * right)
    return FirstChargeBetaAtlas(directory / 'beta.npz', base)
