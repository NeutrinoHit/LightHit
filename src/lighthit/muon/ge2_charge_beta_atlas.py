r"""Order :math:`\ge 2` charge of a straight piece slower than light: the atlas of :math:`\beta = 1` and two modes in :math:`\delta = 1/\beta - 1`.

Why
---
The order :math:`\ge 2` atlas (:mod:`lighthit.muon.track_ge2_atlas`) holds
:math:`\beta = 1`. Near the end of its range a muon slows down; its cone
closes, :math:`\cos\theta_c = 1/(\beta n)`, and its yield
:math:`1 - 1/(\beta n)^2` falls. A direct primitive of such a piece costs as
much as a direct :math:`\beta = 1` one. The charge is linear in the
harmonics of the cone, and the harmonics are smooth in :math:`\beta` above
the threshold, so two more rows per radius, the charge rows of two
*modes*, give the charge of every :math:`\beta \in [\beta_{min}, 1]` by a
quadratic in :math:`\delta`. The spectrum in time is not corrected here:
the charge is what selects the OMs, and the time of a slow piece is
computed directly.

Notation
--------
As in :mod:`lighthit.muon.track_ge2_atlas`, and:

=========================  ==================================  ======  =====================================
symbol                     name in the code                    unit    definition
=========================  ==================================  ======  =====================================
:math:`\rho`               ``rho``, ``impact_m``               m       impact parameter
:math:`n_b`                ``phase_index``                     1       phase index at spectral node b
:math:`\delta`             ``delta``                           1       :math:`1/\beta - 1`
:math:`\delta_{max}`       from ``beta_min``                   1       :math:`1/\beta_{min} - 1`
:math:`h_{b\ell}(\delta)`  ``cone_harmonics``                  1/nm^2  cone harmonics at :math:`\delta`
:math:`h^{(1)}, h^{(2)}`   ``cone_beta_quadratic``             1/nm^2  the two modes of the cone
:math:`\tilde P^{(i)}_r`   ``coefficients``, ``prefix``        m^3/nm  row primitive divided by :math:`N_r`
:math:`\ln N_r`            ``lognorm``, ``log_normalization``  1       log of the base row normalization
:math:`c_0'`               ``coefficient0_per_m``              nm/m    spectral source coefficient per metre
=========================  ==================================  ======  =====================================

The cone harmonics and their modes are defined by
:func:`~lighthit.muon.track_ge2_primitive.cone_harmonics` and
:func:`~lighthit.muon.ge2_beta_response.cone_beta_quadratic`.

Method
------
1. **Modes of the cone.** Quadratic interpolation in :math:`\delta` of the
   exact harmonics through :math:`0`, :math:`\delta_{max}/2` and
   :math:`\delta_{max}`:

   .. math::
       h(\delta) \approx h(0) + \delta\, h^{(1)} + \delta^2 h^{(2)} .

   For :math:`\delta_{max} \le \sqrt{\epsilon}` the Taylor coefficients at
   :math:`\delta = 0` (:func:`~lighthit.muon.ge2_beta_response.cone_beta_taylor`)
   replace the divided differences, which would lose all digits. Here
   :math:`\epsilon` is float64 machine epsilon. The second divided difference
   divides by a quantity of order :math:`\delta_{max}^2`, then at roundoff scale.
2. **Rows of the modes** (``tools/tables/build_ge2_beta_charge.py``): the
   charge rows of :math:`h^{(1)}` and :math:`h^{(2)}` at every radius node
   of the base atlas on its panels and its looks, divided by the base
   :math:`N_r` and packed like
   :class:`~lighthit.muon.track_ge2_atlas.PackedChargeRows`
   (:func:`ge2_beta_payload`).
3. **Query** (:meth:`Ge2ChargeBetaAtlas.segment_charge_many`): the base
   charge and the two mode charges with the same three rows, the same
   :math:`\sigma_r` and the base :math:`\exp(\sum_r L_r\ln N_r)`
   (:func:`~lighthit.muon.track_ge2_atlas.charge_pairs`). Here
   :math:`\sigma_r = \rho_r/\rho` rescales the axial ends to row :math:`r`
   and :math:`L_r` is its three-point Lagrange weight at :math:`\rho`.

   .. math::
       q(\beta) = q^{(0)} + \delta\, q^{(1)} + \delta^2 q^{(2)} .

   At :math:`\beta = 1` this is the base charge exactly. No clock enters:
   the charge is the spectrum at :math:`\omega = 0`. The ends are clamped
   to the radial window of the base atlas; the light of the part of a
   piece beyond it is not computed.
4. **Validity** (:meth:`Ge2ChargeBetaAtlas.supports_many`): :math:`\beta`
   in :math:`[\beta_{min}, 1]` and :math:`\rho` at a node or in an interval
   whose charge check of the base atlas passed. :math:`\beta_{min} n_b > 1`
   at every node: a threshold crossing inside the range would make
   :math:`h` non-smooth and is refused when the modes are built.

The builder checks the modes against direct primitives of the exact cone at
six radii, five cuts, three looks and nine values of :math:`\beta` including
values between the nodes of step 1: cone error at most 0.2 %, total error at
most 1 % of :math:`\max(|q|, 10^{-5}\,\text{pe})`. The grid and acceptance
settings are defined in ``tools/tables/build_ge2_beta_charge.py``. For the data bundle
(:math:`\beta_{min} = 0.99`, :math:`\delta_{max} = 0.0101`) the largest cone
error is 0.00947 % and the largest total 0.563 %
(``docs/build-receiver-bundle.md``). On the 103 m stopping tail of the
300 GeV muon the two OMs with pairs have relative differences of
:math:`4.2\cdot 10^{-5}` and :math:`5.3\cdot 10^{-5}` in total charge.
Run ``PYTHONPATH=src python experiments/run.py run 'ge2-beta-atlas/*'``
as listed in ``experiments/ideas/ge2-beta-atlas.toml``.
Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, NotRequired, TypedDict

import numpy as np
from numpy.typing import ArrayLike

from .track_ge2_atlas import DiskTrackGe2Atlas, PackedChargeRows, charge_pairs, write_example_atlas
from .track_ge2_primitive import MONOMIALS

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["SCHEMA", "MODES", "Ge2ChargeBetaAtlas", "ge2_beta_payload", "example_beta_atlas"]

#: Schema of the file of the modes.
SCHEMA = 'lighthit/ge2-charge-beta/1'

#: Modes :math:`h^{(1)}, h^{(2)}` (step 1): quadratic in :math:`\delta`.
MODES = 2


class _ModeMetadata(TypedDict):
    """Settings recorded in the order-2 mode file."""

    beta_min: float
    optics_fingerprint: str | None
    base_manifest_sha256: str
    synthetic_validation_passed: NotRequired[bool]


@dataclass(frozen=True)
class _ChargePieces:
    """Flat piece geometry and light coefficient, with the shape of the queried beta."""

    impact_m: np.ndarray
    looks: np.ndarray
    u_start_m: np.ndarray
    u_end_m: np.ndarray
    beta: np.ndarray
    coefficient0_per_m: np.ndarray


def _manifest_sha256(base: DiskTrackGe2Atlas) -> str:
    """Identify the base rows and settings by the bytes of the manifest."""
    return hashlib.sha256((base.directory / 'manifest.json').read_bytes()).hexdigest()


def _charge_checked_intervals(nodes_m: np.ndarray, checks: list[dict]) -> np.ndarray:
    """Require a passing base check covering the full inter-node interval.

    Base manifests carry the aggregate flag ``passed``. When available,
    ``charge_passed`` gives the separate result of the charge check.
    """
    validated = []
    for low_m, high_m in zip(nodes_m[:-1], nodes_m[1:]):
        passed = any(
            check['low_m'] <= low_m and check['high_m'] >= high_m
            and check.get('charge_passed', check['passed'])
            for check in checks
        )
        validated.append(passed)
    return np.array(validated, bool)


class Ge2ChargeBetaAtlas:
    r"""The base atlas of :math:`\beta = 1` and the charge rows of the two modes (steps 2-4).

    Attributes
    ----------
    path : Path
    base : DiskTrackGe2Atlas
        The atlas whose rows and :math:`N_r` the modes share.
    metadata : dict
        ``beta_min``, ``optics_fingerprint``, ``base_manifest_sha256``,
        ``synthetic_validation_passed`` and the build record.
    nodes : (R,) array
        :math:`\rho_r`, m; equal to ``base.impact_nodes_m``.
    edge_offsets, panel_offsets, edges, lognorm : arrays
        As in :class:`~lighthit.muon.track_ge2_atlas.PackedChargeRows`.
    coefficients : (MODES, panels, p + 1, MONOMIALS) array
        Legendre coefficients of the modes, for panel degree p.
    prefix : (MODES, edges, MONOMIALS) array
        Prefixes of the modes.
    """

    def __init__(self, path: str | Path, base: DiskTrackGe2Atlas, *, require_validated: bool = True) -> None:
        """Read the modes and check that they belong to ``base``.

        Parameters
        ----------
        path : str or Path
            The ``.npz`` of :func:`ge2_beta_payload`.
        base : DiskTrackGe2Atlas
            Its SHA-256 of ``manifest.json`` must be the one recorded.
        require_validated : bool
            Refuse modes whose check of the builder did not pass.

        Example
        -------
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        ...     loaded = Ge2ChargeBetaAtlas(model.path, model.base)
        >>> np.array_equal(loaded.prefix, model.prefix)
        True
        """
        self.path = Path(path)
        self.base = base
        self._read_modes(path)
        self._check_base(require_validated=require_validated)
        self._check_shapes()
        self._validated = _charge_checked_intervals(self.nodes, base.manifest.get('validation', []))
        self._base_rows = base.packed_charge

    def _read_modes(self, path: str | Path) -> None:
        """Read both normalized mode rows and their metadata."""
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA:
                raise ValueError('unsupported beta charge atlas')
            self.metadata: _ModeMetadata = json.loads(str(data['metadata']))
            self.nodes = data['nodes_m'].copy()
            self.edge_offsets = data['edge_offsets'].copy()
            self.panel_offsets = data['panel_offsets'].copy()
            self.edges = data['edges_m'].copy()
            self.coefficients = data['coefficients'].copy()
            self.prefix = data['prefix'].copy()
            self.lognorm = data['lognorm'].copy()

    def _check_base(self, *, require_validated: bool) -> None:
        """Require the recorded base manifest, radius grid and validation status."""
        if require_validated and not self.metadata.get('synthetic_validation_passed', False):
            raise ValueError('beta response has not passed synthetic validation')
        if _manifest_sha256(self.base) != self.metadata['base_manifest_sha256']:
            raise ValueError('beta modes belong to another base atlas')
        if not np.array_equal(self.nodes, self.base.impact_nodes_m):
            raise ValueError('beta/base radius nodes differ')

    def _check_shapes(self) -> None:
        """Check both finite mode tables against the packed panel and edge counts."""
        if self.coefficients.shape[0] != MODES or self.prefix.shape[0] != MODES:
            raise ValueError('two correction modes required')
        if (not np.isfinite(self.coefficients).all() or not np.isfinite(self.prefix).all()
                or self.prefix.shape[1:] != (self.edge_offsets[-1], MONOMIALS)
                or self.coefficients.shape[1] != self.panel_offsets[-1]
                or self.coefficients.shape[-1] != MONOMIALS):
            raise ValueError('invalid beta response payload')

    def mode_rows(self, mode: int) -> PackedChargeRows:
        r"""The charge rows of mode :math:`q^{(mode + 1)}` (step 3).

        Parameters
        ----------
        mode : int
            0 for :math:`q^{(1)}`, 1 for :math:`q^{(2)}`.

        Returns
        -------
        PackedChargeRows
            On the panels of the base atlas.

        Example
        -------
        The two synthetic modes are twice and minus three times the base
        charge. The factor between the mode prefixes is therefore -1.5.

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        >>> np.allclose(model.mode_rows(1).prefix, -1.5 * model.mode_rows(0).prefix)
        True
        """
        return PackedChargeRows(edge_offsets=self.edge_offsets, panel_offsets=self.panel_offsets, edges_m=self.edges,
                                coefficients=self.coefficients[mode], prefix=self.prefix[mode],
                                log_normalization=self.lognorm)

    @property
    def resident_bytes(self) -> int:
        """Memory of the modes (the base counts its own).

        Example
        -------
        Coefficients and prefixes dominate the memory but the shared mode
        grid and its offsets also count.

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        >>> grid = model.nodes.nbytes + model.edges.nbytes + model.lognorm.nbytes
        >>> offsets = model.edge_offsets.nbytes + model.panel_offsets.nbytes
        >>> model.resident_bytes == grid + offsets + model.coefficients.nbytes + model.prefix.nbytes
        True
        """
        return sum(x.nbytes for x in (self.nodes, self.edge_offsets, self.panel_offsets, self.edges,
                                      self.coefficients, self.prefix, self.lognorm))

    def validate_kernel(self, kernel: TransportKernel) -> None:
        """Refuse a kernel with other optics than the base, or modes of other optics than the base.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel

        Example
        -------
        Assign the synthetic base and modes the same known optical contract.

        >>> import tempfile
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel
        >>> from lighthit.muon.track_ge2_atlas import track_ge2_optics_metadata
        >>> kernel = example_ge2_kernel()
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        ...     model.base.metadata.update(track_ge2_optics_metadata(kernel))
        ...     model.metadata['optics_fingerprint'] = model.base.metadata['optics_fingerprint']
        ...     model.validate_kernel(kernel) is None
        True
        """
        self.base.validate_kernel(kernel)
        if self.metadata['optics_fingerprint'] != self.base.metadata['optics_fingerprint']:
            raise ValueError('beta/base optical contract differs')

    def supports_many(self, rho: ArrayLike, beta: ArrayLike, a: ArrayLike, b: ArrayLike) -> np.ndarray:
        r"""True where :math:`\beta \in [\beta_{min}, 1]` and :math:`\rho` passed the base charge check (step 4).

        Parameters
        ----------
        rho, beta : arrays
            :math:`\rho` (m) and :math:`\beta` of N pieces.
        a, b : arrays
            The ends of the pieces in m, accepted as in the base atlas support
            interface. The charge query clamps them to the radial window.

        Returns
        -------
        (N,) bool array

        Example
        -------
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        ...     inside = model.supports_many(np.array([5.0, 5.0, 9.0]), np.array([0.995, 0.98, 1.0]), 0.0, -1.0)
        >>> inside.tolist()
        [True, False, False]
        """
        impact_m, beta = np.broadcast_arrays(np.asarray(rho, float), np.asarray(beta, float))
        return self._beta_in_range(beta) & self._radius_validated(impact_m)

    def _beta_in_range(self, beta: np.ndarray) -> np.ndarray:
        """The closed, validated velocity interval for both query paths."""
        return (self.metadata['beta_min'] <= beta) & (beta <= 1.)

    def _radius_validated(self, impact_m: np.ndarray) -> np.ndarray:
        """Accept a radius node itself or a radius in a charge-checked interval (step 4)."""
        inside = (self.nodes[0] <= impact_m) & (impact_m <= self.nodes[-1])
        interval = np.clip(np.searchsorted(self.nodes, impact_m) - 1, 0, len(self.nodes) - 2)
        return inside & (self._validated[interval] | np.isin(impact_m, self.nodes))

    def segment_charge_many(self, rho: ArrayLike, looks: ArrayLike, a: ArrayLike, b: ArrayLike,
                            beta: ArrayLike, *, coefficient0_per_m: ArrayLike = 1.) -> np.ndarray:
        r"""All-time charge :math:`q^{(0)} + \delta q^{(1)} + \delta^2 q^{(2)}` of N pieces (step 3).

        Parameters
        ----------
        rho : (N,) array
            :math:`\rho`, m.
        looks : (N, 3) array
            Unit looks.
        a, b : (N,) arrays
            :math:`u_s \ge u_e`, m; clamped to the radial window of the
            base atlas, and the light of the part beyond it is not computed.
        beta : (N,) array
            :math:`\beta \in [\beta_{min}, 1]`.
        coefficient0_per_m : float or (N,) array
            Nonnegative spectral source coefficient per metre of track, nm/m.
            The default gives charge per unit coefficient
            (:mod:`lighthit.muon.track_ge2_atlas`).

        Returns
        -------
        (N,) array
            Charges, pe, in the broadcast shape of the scalar inputs.

        Example
        -------
        At :math:`\beta = 1` the base charge, exactly:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     model = example_beta_atlas(directory)
        ...     look = np.array([[0.0, 0.0, 1.0]])
        ...     piece = dict(looks=look, a=np.array([3.0]), b=np.array([-2.0]))
        ...     same = (model.segment_charge_many(rho=np.array([5.5]), beta=np.array([1.0]), **piece)
        ...             == model.base.segment_charge_many(impact_m=np.array([5.5]), look=look, u_start_m=piece["a"],
        ...                                               u_end_m=piece["b"]))
        >>> same.tolist()
        [True]
        """
        # 4. Check the validated region before querying the rows.
        pieces = self._checked_pieces(impact_m=rho, looks=looks, u_start_m=a, u_end_m=b,
                                      beta=beta, coefficient0_per_m=coefficient0_per_m)
        # 3. Evaluate the base charge and add the two powers of delta.
        return self._quadratic_charge(pieces)

    def _checked_pieces(self, *, impact_m: ArrayLike, looks: ArrayLike, u_start_m: ArrayLike,
                        u_end_m: ArrayLike, beta: ArrayLike, coefficient0_per_m: ArrayLike) -> _ChargePieces:
        """Broadcast, validate and pack one set of pieces for the charge kernel."""
        impact_m, u_start_m, u_end_m, beta, coefficient0_per_m = np.broadcast_arrays(
            np.asarray(impact_m, float), np.asarray(u_start_m, float), np.asarray(u_end_m, float),
            np.asarray(beta, float), np.asarray(coefficient0_per_m, float),
        )
        looks = np.asarray(looks, float)
        if looks.shape != impact_m.shape + (3,) or not np.allclose(np.linalg.norm(looks, axis=-1), 1.):
            raise ValueError('one unit look of shape (3,) per piece required')
        if not (np.isfinite(beta) & self._beta_in_range(beta)).all():
            beta_min = self.metadata['beta_min']
            raise ValueError(f'beta outside validated interval [{beta_min}, 1]')
        if not np.all(np.isfinite(impact_m) & (self.nodes[0] <= impact_m) & (impact_m <= self.nodes[-1])):
            raise ValueError(f'impact parameter must be finite and in [{self.nodes[0]}, {self.nodes[-1]}] m')
        if not np.all(np.isfinite(u_start_m) & np.isfinite(u_end_m) & (u_start_m >= u_end_m)):
            raise ValueError('piece endpoints must be finite and u_start_m >= u_end_m')
        if not np.all(np.isfinite(coefficient0_per_m) & (coefficient0_per_m >= 0)):
            raise ValueError('coefficient0_per_m must be finite and nonnegative')
        if not self._radius_validated(impact_m).all():
            raise ValueError('base radial interval failed charge validation')
        return _ChargePieces(
            impact_m=impact_m.ravel().copy(), looks=looks.reshape(-1, 3),
            u_start_m=u_start_m.ravel().copy(), u_end_m=u_end_m.ravel().copy(),
            beta=beta, coefficient0_per_m=coefficient0_per_m.ravel().copy(),
        )

    def _row_charge(self, pieces: _ChargePieces, rows: PackedChargeRows) -> np.ndarray:
        """Integrate one set of normalized rows with the base radial interpolation."""
        return charge_pairs(rho=pieces.impact_m, looks=pieces.looks, u_start_m=pieces.u_start_m,
                            u_end_m=pieces.u_end_m, coefficient0_per_m=pieces.coefficient0_per_m,
                            nodes=self.nodes, rows=rows).reshape(pieces.beta.shape)

    def _quadratic_charge(self, pieces: _ChargePieces) -> np.ndarray:
        r"""Evaluate :math:`q = q^{(0)} + \sum_{i=1}^2 \delta^i q^{(i)}` in that order."""
        q = self._row_charge(pieces, self._base_rows)
        delta = 1 / pieces.beta - 1
        for power in range(1, MODES + 1):
            q_mode = self._row_charge(pieces, self.mode_rows(power - 1))
            q += delta**power * q_mode
        return q


def ge2_beta_payload(base: DiskTrackGe2Atlas, *, coefficients: list, prefix: list, metadata: dict) -> dict:
    r"""The arrays of the file of the modes (step 2), for ``np.savez``.

    Parameters
    ----------
    base : DiskTrackGe2Atlas
    coefficients, prefix : list of two lists
        Per mode, per radius node: the ``integrated_coefficients`` (panels,
        p + 1, MONOMIALS) and ``prefix`` (edges, MONOMIALS) of the charge row of the mode
        on the panels of the base charge row, real, divided by the base
        :math:`N_r`.
    metadata : dict
        ``beta_min``, ``optics_fingerprint``, ``base_manifest_sha256``,
        ``synthetic_validation_passed`` and the build record.

    Returns
    -------
    dict
        ``schema``, ``metadata`` (JSON), ``nodes_m``, ``edge_offsets``,
        ``panel_offsets``, ``edges_m``, ``coefficients``, ``prefix``, ``lognorm``.

    Example
    -------
    The example has 100 panels of degree 8 and ten look monomials.

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     model = example_beta_atlas(directory)
    >>> model.coefficients.shape
    (2, 100, 9, 10)
    """
    rows = base.charge_rows
    return dict(schema=SCHEMA, metadata=json.dumps(metadata), nodes_m=base.impact_nodes_m,
                edge_offsets=np.r_[0, np.cumsum([len(r.edges_m) for r in rows])].astype(np.int64),
                panel_offsets=np.r_[0, np.cumsum([len(r.edges_m) - 1 for r in rows])].astype(np.int64),
                edges_m=np.concatenate([r.edges_m for r in rows]),
                coefficients=np.stack([np.concatenate(c) for c in coefficients]),
                prefix=np.stack([np.concatenate(p) for p in prefix]),
                lognorm=np.log([r['normalization'] for r in base.manifest['rows']]))


def example_beta_atlas(directory: str | Path) -> Ge2ChargeBetaAtlas:
    r"""Modes :math:`2 q^{(0)}` and :math:`-3 q^{(0)}` on the atlas of :func:`~lighthit.muon.track_ge2_atlas.write_example_atlas` (examples).

    So :math:`q(\beta) = (1 + 2\delta - 3\delta^2)\, q^{(0)}`, with
    :math:`\beta_{min} = 0.99`. The factors 2 and -3 and
    :math:`\beta_{min}` are example values.

    Parameters
    ----------
    directory : str or Path
        The atlas is written here, the modes into ``beta.npz``.

    Returns
    -------
    Ge2ChargeBetaAtlas

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     model = example_beta_atlas(directory)
    ...     look = np.array([[0.0, 0.0, 1.0]])
    ...     slow = model.segment_charge_many(rho=np.array([5.5]), looks=look, a=np.array([3.0]), b=np.array([-2.0]),
    ...                                      beta=np.array([0.99]))
    ...     ratio = slow / model.base.segment_charge_many(impact_m=np.array([5.5]), look=look,
    ...                                                   u_start_m=np.array([3.0]), u_end_m=np.array([-2.0]))
    >>> delta = 1 / 0.99 - 1
    >>> bool(np.isclose(ratio[0], 1 + 2 * delta - 3 * delta**2, rtol=1e-13))
    True
    """
    directory = Path(directory)
    base = DiskTrackGe2Atlas(write_example_atlas(directory / 'atlas'))
    # the base charge rows are divided by N_r already, as the modes must be
    coefficients = [[factor * row.integrated_coefficients for row in base.charge_rows] for factor in (2., -3.)]
    prefix = [[factor * row.prefix for row in base.charge_rows] for factor in (2., -3.)]
    metadata = dict(beta_min=.99, synthetic_validation_passed=True, optics_fingerprint=None,
                    base_manifest_sha256=_manifest_sha256(base))
    np.savez(directory / 'beta.npz', **ge2_beta_payload(base, coefficients=coefficients, prefix=prefix,
                                                         metadata=metadata))
    return Ge2ChargeBetaAtlas(directory / 'beta.npz', base)
