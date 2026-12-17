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

============================  ============================================================  =====
symbol                        name in the code                                              unit
============================  ============================================================  =====
:math:`s`                     ``s``, :math:`1/\beta^2 - 1`                                  1
:math:`\beta_a,\ s_a`         anchor (``anchor``, equal to ``beta_min``) and its :math:`s`  1
:math:`w_b,\ n_b`             weight and phase index of the spectral yield rule             nm, 1
:math:`Y'`                    ``yield_slope``                                               1
:math:`r(s)`                  ``ratio``, yield ratio :math:`1 - sY'`                        1
:math:`Q^m_{L,R}(\rho_j, x)`  base prefixes (``base.charge_left``, ``base.charge_right``)     pe
:math:`D^m_{L,R}(\rho_j, x)`  prefixes of the mode (``left``, ``right``)                    pe
:math:`f_m`                   look monomials of the OM direction (``cuts.features``)         1
:math:`q_j,\ d_j`             base and mode charge of a piece at radius :math:`\rho_j`      pe
:math:`\rho_j`                radius node (``radii_m[node]``)                               m
:math:`c_0, c_2`              Frank–Tamm coefficients                                       nm
:math:`c_0'`                  ``coefficient0_per_m``                                        nm/m
============================  ============================================================  =====

Method
------
1. **Yield.** The Frank–Tamm yield per unit wavelength is
   :math:`c_0(1 - 1/(\beta n_b)^2) = c_0 + c_2/n_b^2` at node :math:`b`,
   with :math:`c_2 = -c_0/\beta^2`. With :math:`1/\beta^2 = 1 + s` this is
   :math:`c_0(1 - 1/n_b^2) - c_0 s/n_b^2`, linear in :math:`s`. Summed over
   the rule,

   .. math::
       r(s) = \frac{Y(s)}{Y(0)} = 1 - sY', \qquad
       Y' = \frac{\sum_b w_b/n_b^2}{\sum_b w_b - \sum_b w_b/n_b^2},

   exact. ``tools/tables/build_first_beta_charge.py`` takes the sums from
   the spectral tables of the primary rule
   (:func:`lighthit.prompt.spectral_tables`, ``s0w`` and ``s2w``).
2. **Mode** (the builder): at every radius node and cell of the base atlas
   the charges :math:`q_0` at :math:`\beta = 1` and :math:`q_a` at the anchor
   for the ten looks, one per monomial in the acceptance basis of
   :func:`lighthit.muon.track_first_atlas.orientation_nodes`. The mode is

   .. math::
       d = \frac{q_a/r(s_a) - q_0}{s_a},

   turned into monomial coefficients and prefixes :math:`D^m_{L,R}` as
   the base charge (:func:`lighthit.muon.track_first_atlas.monomial_coefficients`).
   Dividing by :math:`r(s_a)` first leaves in :math:`d` only the change
   of the cone; the yield, much the larger part, stays exact.
3. **Query** (:meth:`FirstChargeBetaAtlas.query_charge_many`): at each of
   the three radius nodes :math:`\rho_j` around :math:`\rho`, the base charge
   :math:`q_j` and the mode charge :math:`d_j` of the piece from the
   prefixes in :math:`x = u/\rho`, interpolated by PCHIP in :math:`x` (left
   or right prefixes, whichever cancel less), and

   .. math::
       q(\beta) = c_0' \exp\Big(\sum_j L_j \ln\big[r(s)(q_j + s\,d_j)\big]\Big),

   with :math:`L_j` the Lagrange weights of the three nodes. The line
   in :math:`s` is exact at :math:`\beta = 1` and at the anchor. A piece
   whose charge at a node with a weight above the roundoff cutoff is
   nonpositive or nonfinite returns NaN. The caller computes it directly.
4. **Validity** (:meth:`FirstChargeBetaAtlas.supports_many`):
   :math:`\beta \in [\beta_a, 1]`, :math:`\rho` inside the radius nodes,
   the piece inside the :math:`x` edges and not shorter than
   ``minimum_span_over_rho`` times :math:`\rho`. Such a narrow piece lies
   inside one cell of the :math:`x` grid, where the PCHIP error of the prefix
   difference is largest. The setting is ``MINIMUM_SPAN_OVER_RHO`` in
   ``tools/tables/build_first_beta_charge.py``; the measured error against
   direct order-1 integrals is in ``docs/muon-ge2.md``, section "Numbers to
   measure".

The builder checks the charge against direct order-1 integrals at six radii,
three looks, the anchor and three values of :math:`\beta` between it and 1
on six cuts set by ``tools/tables/build_first_beta_charge.py``, within 1 % of :math:`\max(|q|, 10^{-5}\,\text{pe})`. For the
data bundle (:math:`\beta_a = 0.999`, :math:`Y' = 1.2532`) the largest
error is 0.712 % (``docs/build-receiver-bundle.md``). Docs:
``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, NotRequired, Protocol, TypedDict

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import PchipInterpolator

from .track_first_atlas import acceptance_features, checked_source_range, orientation_nodes, source_cells

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["SCHEMA", "RADIAL_NODES", "NEGLIGIBLE_RADIAL_WEIGHT", "FirstChargeBetaAtlas", "yield_ratio", "s_from_beta",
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


def s_from_beta(beta: ArrayLike) -> np.ndarray:
    r"""The variable of the mode, :math:`s = 1/\beta^2 - 1`.

    Parameters
    ----------
    beta : array
        :math:`\beta > 0`.

    Returns
    -------
    array
        :math:`s`; zero at :math:`\beta = 1`, positive below.

    Example
    -------
    At :math:`\beta = 0.5`, :math:`s = 1/0.25 - 1 = 3`:

    >>> float(s_from_beta(0.5))
    3.0
    """
    return 1 / np.asarray(beta, float)**2 - 1


def yield_ratio(beta: ArrayLike, yield_slope: float) -> np.ndarray:
    r"""Yield ratio :math:`r(s) = 1 - sY'` with :math:`s = 1/\beta^2 - 1` (step 1).

    Parameters
    ----------
    beta : array
        :math:`\beta > 0`, with :math:`\beta n_b > 1` at each spectral node.
        The linear yield formula applies on that interval. At beta equal
        to one the ratio is one.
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
    return 1 - s_from_beta(beta) * yield_slope


class _FirstAtlasBase(Protocol):
    """The base atlas fields needed by the charge mode."""

    directory: Path
    radii_m: np.ndarray
    x_edges: np.ndarray
    powers: np.ndarray
    charge_left: np.ndarray
    charge_right: np.ndarray

    def validate_kernel(self, kernel: TransportKernel) -> object: ...


class _ModeMetadata(TypedDict):
    """Settings recorded in the order-1 mode file."""

    beta_min: float
    anchor: NotRequired[float]
    yield_slope: float
    minimum_span_over_rho: NotRequired[float]
    base_manifest_sha256: str
    synthetic_validation_passed: NotRequired[bool]


@dataclass(frozen=True)
class _SourceCuts:
    """The dimensionless ends of each piece, their cells, and look monomials."""

    bounds: np.ndarray
    cells: np.ndarray
    features: np.ndarray


@dataclass(frozen=True)
class _RadialStencil:
    """The index of the first of three consecutive radius nodes and their weights."""

    first_node: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class _PrefixCubics:
    """PCHIP cubics of the left and right prefixes (see :func:`_pchip_cubic`)."""

    left: np.ndarray
    right: np.ndarray

    @property
    def nbytes(self) -> int:
        return self.left.nbytes + self.right.nbytes


def _pchip_cubic(x_edges: np.ndarray, prefix: np.ndarray) -> np.ndarray:
    """Fit each prefix in x. Axes are radius, descending power, cell, monomial."""
    cubic = PchipInterpolator(x_edges, prefix, axis=1).c
    return np.moveaxis(cubic, 2, 0)


def _radial_stencil(rho_m: np.ndarray, radii_m: np.ndarray) -> _RadialStencil:
    r"""Three consecutive nodes and weights :math:`L_j` (step 3).

    Start one node before the insertion point, clipped to keep the full
    stencil. At each selected node :math:`\rho_j`,

    .. math::
        L_j = \prod_{k\ne j}\frac{\rho-\rho_k}{\rho_j-\rho_k} .

    At a node its weight is one and the other two are zero.
    """
    first_node = np.clip(np.searchsorted(radii_m, rho_m) - 1, 0, len(radii_m) - RADIAL_NODES)
    weights = np.ones((RADIAL_NODES, len(rho_m)))
    for j in range(RADIAL_NODES):
        rho_j_m = radii_m[first_node + j]
        for k in range(RADIAL_NODES):
            if k != j:
                rho_k_m = radii_m[first_node + k]
                weights[j] *= (rho_m - rho_k_m) / (rho_j_m - rho_k_m)
    return _RadialStencil(first_node, weights)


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
    minimum_span_over_rho : float
        Shortest accepted piece in units of :math:`\rho` (step 4); 0 when
        the file records none.
    left, right : (J, K + 1, M) arrays
        :math:`D^m_L`, :math:`D^m_R`. There are M look monomials, given
        by ``len(base.powers)``, and K cells per radius.
    """

    def __init__(self, path: str | Path, base: _FirstAtlasBase, *, require_validated: bool = True) -> None:
        """Read the mode, check that it belongs to ``base`` and make the PCHIP tables.

        Parameters
        ----------
        path : str or Path
            ``.npz`` with ``schema``, ``metadata``, ``left``, ``right``.
        base : TrackFirstAtlasStore
            Its SHA-256 of ``manifest.json`` must be the one recorded.
        require_validated : bool
            Refuse a mode whose check of the builder did not pass.

        Example
        -------
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_first_beta_atlas(directory)
        ...     loaded = FirstChargeBetaAtlas(Path(directory) / 'beta.npz', model.base)
        >>> np.array_equal(loaded.left, model.left)
        True
        """
        self.base = base
        self._read_mode(path)
        self._check_payload(require_validated=require_validated)
        self._mode_cubics = _PrefixCubics(left=_pchip_cubic(base.x_edges, self.left),
                                          right=_pchip_cubic(base.x_edges, self.right))
        self._base_cubics = _PrefixCubics(left=_pchip_cubic(base.x_edges, base.charge_left),
                                          right=_pchip_cubic(base.x_edges, base.charge_right))

    def _read_mode(self, path: str | Path) -> None:
        """Read the two prefixes and settings from the order-1 mode file."""
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA:
                raise ValueError(f'''unsupported order-1 beta mode schema {data['schema']}, expected {SCHEMA}''')
            self.metadata: _ModeMetadata = json.loads(str(data['metadata']))
            self.minimum_span_over_rho = self.metadata.get('minimum_span_over_rho', 0.)
            self.left = data['left'].copy()
            self.right = data['right'].copy()

    def _check_payload(self, *, require_validated: bool) -> None:
        """Check the base identity, validation status and both prefix tables."""
        if len(self.base.radii_m) < RADIAL_NODES or not np.all(np.diff(self.base.radii_m) > 0):
            raise ValueError(f'order-1 beta interpolation requires at least {RADIAL_NODES} increasing radii')
        digest = hashlib.sha256((self.base.directory / 'manifest.json').read_bytes()).hexdigest()
        if digest != self.metadata['base_manifest_sha256']:
            raise ValueError('order-1 beta mode belongs to another base atlas')
        if require_validated and not self.metadata.get('synthetic_validation_passed', False):
            raise ValueError('order-1 beta mode has not passed validation')
        if self.left.shape != self.base.charge_left.shape or self.right.shape != self.left.shape:
            raise ValueError('order-1 beta prefix shapes must both match the base charge table')
        if not np.isfinite(self.left).all() or not np.isfinite(self.right).all():
            raise ValueError('order-1 beta prefixes must be finite')

    @property
    def resident_bytes(self) -> int:
        """Memory of the mode and of the four PCHIP tables.

        Example
        -------
        Each cubic has four coefficients and one fewer cell than prefix edges.
        All arrays in the example use 8-byte floats.

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_first_beta_atlas(directory)
        >>> radii, edges, monomials = model.left.shape
        >>> model.resident_bytes == 8 * radii * monomials * (2 * edges + 4 * 4 * (edges - 1))
        True
        """
        return self.left.nbytes + self.right.nbytes + self._mode_cubics.nbytes + self._base_cubics.nbytes

    def validate_kernel(self, kernel: TransportKernel) -> None:
        """Raise ValueError if the optics of ``kernel`` differ from those the base atlas was built with.

        The check is the one of the base atlas
        (:func:`lighthit.muon.optics_contract.contract_matches`).

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
            Transport kernel whose optics are compared.

        Example
        -------
        The synthetic base accepts any optics. The check raises if a real
        base atlas rejects the kernel.

        >>> import tempfile
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_first_beta_atlas(directory)
        ...     model.validate_kernel(example_ge2_kernel()) is None
        True
        """
        self.base.validate_kernel(kernel)

    def supports_many(self, rho: ArrayLike, beta: ArrayLike, lo: ArrayLike, hi: ArrayLike) -> np.ndarray:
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
        rho_m, beta, u1_m, u2_m = np.broadcast_arrays(
            np.asarray(rho, float), np.asarray(beta, float), np.asarray(lo, float), np.asarray(hi, float),
        )
        with np.errstate(divide='ignore', invalid='ignore'):
            return (self._beta_in_range(beta) & self._radius_in_range(rho_m)
                    & (self._span_over_rho(u1_m=u1_m, u2_m=u2_m, rho_m=rho_m)
                       >= self.minimum_span_over_rho)
                    & (u1_m < u2_m) & (u1_m / rho_m >= self.base.x_edges[0])
                    & (u2_m / rho_m <= self.base.x_edges[-1]))

    def _beta_in_range(self, beta: np.ndarray) -> np.ndarray:
        return (self.metadata['beta_min'] <= beta) & (beta <= 1)

    def _radius_in_range(self, rho_m: np.ndarray) -> np.ndarray:
        return (self.base.radii_m[0] <= rho_m) & (rho_m <= self.base.radii_m[-1])

    @staticmethod
    def _span_over_rho(*, u1_m: np.ndarray, u2_m: np.ndarray, rho_m: np.ndarray) -> np.ndarray:
        return (u2_m - u1_m) / rho_m

    def _prefix_at_end(self, cubic: np.ndarray, *, node: np.ndarray, cuts: _SourceCuts, end: int) -> np.ndarray:
        r"""Evaluate :math:`\sum_m f_m Q^m(x_{end})` at one end of each cut.

        The PCHIP cubic is :math:`Q^m = ((c_0t+c_1)t+c_2)t+c_3`, with
        :math:`c_k` the coefficient of :math:`t^{3-k}` (descending powers, the
        order of the stored table), :math:`t = x_{end} - x_i` and :math:`i`
        the cell of the end.
        """
        cell = cuts.cells[:, end]
        t = (cuts.bounds[:, end] - self.base.x_edges[cell])[:, None]
        c = cubic[node, :, cell, :]
        c_0, c_1, c_2, c_3 = c[:, 0], c[:, 1], c[:, 2], c[:, 3]
        prefix = ((c_0 * t + c_1) * t + c_2) * t + c_3
        return np.einsum('ij,ij->i', prefix, cuts.features)

    def _charge_at_node(self, cubics: _PrefixCubics, *, node: np.ndarray, cuts: _SourceCuts) -> np.ndarray:
        r"""Charge at one radius node per piece, using the less cancelling side.

        .. math::
            q_j = \sum_m f_m[Q_L^m(x_2)-Q_L^m(x_1)]
                = \sum_m f_m[Q_R^m(x_1)-Q_R^m(x_2)] .

        Parameters
        ----------
        cubics : _PrefixCubics
            Cubic prefix tables of the base (:math:`q_j`) or of the mode
            (:math:`d_j`).
        node : (N,) int array
            Radius node for each piece.
        cuts : _SourceCuts
            Two cell indices and two dimensionless ends per piece and their
            M look monomials.

        Returns
        -------
        (N,) array
            Charge, pe, for a unit source coefficient per metre.
        """
        left_low = self._prefix_at_end(cubics.left, node=node, cuts=cuts, end=0)
        left_high = self._prefix_at_end(cubics.left, node=node, cuts=cuts, end=1)
        right_low = self._prefix_at_end(cubics.right, node=node, cuts=cuts, end=0)
        right_high = self._prefix_at_end(cubics.right, node=node, cuts=cuts, end=1)
        return np.where(abs(left_low) + abs(left_high) <= abs(right_low) + abs(right_high),
                        left_high - left_low, right_low - right_high)

    def query_charge_many(self, rho: ArrayLike, look: ArrayLike, lo: ArrayLike, hi: ArrayLike,
                          beta: ArrayLike, *, coefficient0_per_m: ArrayLike = 1.,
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
            Nonnegative Frank–Tamm source coefficient per metre of track,
            nm/m. The default gives charge per unit coefficient.
        enforce_span : bool
            Refuse pieces shorter than ``minimum_span_over_rho`` times
            :math:`\rho` (the builder's check turns it off).

        Returns
        -------
        (N,) array
            Charges, pe. A nonpositive or nonfinite charge at a node with a
            weight above the roundoff cutoff gives NaN.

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
        # 4. The piece, beta and rho lie in the validated region; 3. locate the ends in the x cells.
        rho_m = np.asarray(rho, float)
        beta = np.broadcast_to(np.asarray(beta, float), rho_m.shape)
        coefficient0_per_m = np.broadcast_to(np.asarray(coefficient0_per_m, float), rho_m.shape)
        cuts = self._checked_cuts(rho_m=rho_m, look=np.asarray(look, float), u1_m=lo, u2_m=hi,
                                  beta=beta, coefficient0_per_m=coefficient0_per_m, enforce_span=enforce_span)
        # 1. The exact yield ratio r(s), separated from the change of shape.
        s = s_from_beta(beta)
        ratio = yield_ratio(beta, self.metadata['yield_slope'])
        # 3. Lagrange weights of the three radius nodes, then the sum of ln[r (q_j + s d_j)].
        stencil = _radial_stencil(rho_m, self.base.radii_m)
        return self._radial_charge(stencil=stencil, cuts=cuts, s=s, ratio=ratio,
                                   coefficient0_per_m=coefficient0_per_m)

    def _checked_cuts(self, *, rho_m: np.ndarray, look: np.ndarray, u1_m: ArrayLike, u2_m: ArrayLike,
                      beta: np.ndarray, coefficient0_per_m: np.ndarray, enforce_span: bool) -> _SourceCuts:
        """Check each piece and locate its two ends in the base prefix grid."""
        if not (np.isfinite(beta) & self._beta_in_range(beta)).all():
            beta_min = self.metadata['beta_min']
            raise ValueError(f'beta outside validated interval [{beta_min}, 1]')
        if rho_m.ndim != 1 or not self._radius_in_range(rho_m).all():
            low, high = self.base.radii_m[0], self.base.radii_m[-1]
            raise ValueError(f'impact parameters must be a vector in [{low}, {high}] m')
        if look.shape != (len(rho_m), 3) or not np.allclose(np.linalg.norm(look, axis=1), 1.):
            raise ValueError('one unit look of shape (3,) per piece required')
        if not np.all(np.isfinite(coefficient0_per_m) & (coefficient0_per_m >= 0)):
            raise ValueError('coefficient0_per_m must be finite and nonnegative')
        if enforce_span:
            span = self._span_over_rho(u1_m=np.asarray(u1_m), u2_m=np.asarray(u2_m), rho_m=rho_m)
            if np.any(span < self.minimum_span_over_rho):
                raise ValueError(f'piece narrower than {self.minimum_span_over_rho} times its impact parameter')
        bounds = checked_source_range(np.column_stack((u1_m, u2_m)) / rho_m[:, None], self.base.x_edges)
        cells = source_cells(self.base.x_edges, bounds).cells
        return _SourceCuts(bounds=bounds, cells=cells, features=acceptance_features(look, self.base.powers))

    def _radial_charge(self, *, stencil: _RadialStencil, cuts: _SourceCuts, s: np.ndarray,
                       ratio: np.ndarray, coefficient0_per_m: np.ndarray) -> np.ndarray:
        r"""Sum :math:`L_j\ln[r(s)(q_j+s d_j)]` and restore the source coefficient."""
        log_q = np.zeros(len(s))
        valid = np.ones(len(s), bool)
        for j, weight in enumerate(stencil.weights):
            node = stencil.first_node + j
            d_j = self._charge_at_node(self._mode_cubics, node=node, cuts=cuts)
            q_j = self._charge_at_node(self._base_cubics, node=node, cuts=cuts)
            q_j_beta = ratio * (q_j + s * d_j)
            used = abs(weight) > NEGLIGIBLE_RADIAL_WEIGHT
            valid &= (~used) | (np.isfinite(q_j_beta) & (q_j_beta > 0))
            # A used node keeps any positive charge, subnormal included; only a
            # negligible node is floored at tiny, which bounds its factor (see
            # NEGLIGIBLE_RADIAL_WEIGHT).
            floored = np.maximum(q_j_beta, np.finfo(float).tiny)
            log_q += weight * np.log(np.where(used & (q_j_beta > 0), q_j_beta, floored))
        return np.where(valid, coefficient0_per_m * np.exp(log_q), np.nan)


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
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'manifest.json').write_text('synthetic optical test')
    radii = np.array([3., 5., 8., 12.])
    x = np.array([-8.5, -4., 0., 1., 2., 4., 8.5])
    powers = orientation_nodes().powers
    left = np.zeros((len(radii), len(x), len(powers)))
    amplitude = np.exp(-.1 * radii - .002 * radii**2)
    left[:, :, 0] = amplitude[:, None] * (x - x[0])
    right = left[:, -1:] - left
    base = SimpleNamespace(directory=directory, radii_m=radii, x_edges=x, powers=powers,
                           charge_left=left, charge_right=right, validate_kernel=lambda kernel: True)
    metadata = dict(base_manifest_sha256=hashlib.sha256((directory / 'manifest.json').read_bytes()).hexdigest(),
                    beta_min=.999, anchor=.999, minimum_span_over_rho=.05, yield_slope=.8,
                    synthetic_validation_passed=True)
    np.savez(directory / 'beta.npz', schema=SCHEMA, metadata=json.dumps(metadata), left=.2 * left, right=.2 * right)
    return FirstChargeBetaAtlas(directory / 'beta.npz', base)
