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

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\delta`             :math:`1/\beta - 1`                  1
:math:`\delta_{max}`       :math:`1/\beta_{min} - 1`            1
:math:`h_{b\ell}(\delta)`  cone harmonics at :math:`\delta`     1/nm^2
                           (:func:`~lighthit.muon.
                           track_ge2_primitive.cone_harmonics`)
:math:`h^{(1)}, h^{(2)}`   the two modes of the cone            1/nm^2
                           (:func:`~lighthit.muon.
                           ge2_beta_response.cone_beta_quadratic`)
:math:`\tilde P^{(i)}_r`   charge primitive of row :math:`r`    m^3/nm
                           of mode :math:`i`, divided by the
                           :math:`N_r` of the base row
=========================  ===================================  ==========

Method
------
1. **Modes of the cone.** Quadratic interpolation in :math:`\delta` of the
   exact harmonics through :math:`0`, :math:`\delta_{max}/2` and
   :math:`\delta_{max}`:

   .. math::
       h(\delta) \approx h(0) + \delta\, h^{(1)} + \delta^2 h^{(2)} .

   For :math:`\delta_{max} \le \sqrt{\epsilon}` the Taylor coefficients at
   :math:`\delta = 0` (:func:`~lighthit.muon.ge2_beta_response.cone_beta_taylor`)
   replace the divided differences, which would lose all digits.
2. **Rows of the modes** (``tools/tables/build_ge2_beta_charge.py``): the
   charge rows of :math:`h^{(1)}` and :math:`h^{(2)}` at every radius node
   of the base atlas on its panels and its looks, divided by the base
   :math:`N_r` and packed like
   :class:`~lighthit.muon.track_ge2_atlas.PackedChargeRows`
   (:func:`ge2_beta_payload`).
3. **Query** (:meth:`Ge2ChargeBetaAtlas.segment_charge_many`): the base
   charge and the two mode charges with the same three rows, the same
   :math:`\sigma_r` and the base :math:`\exp(\sum_r L_r\ln N_r)`
   (:func:`~lighthit.muon.track_ge2_atlas.charge_pairs`),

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
most 1 % of :math:`\max(|q|, 10^{-5}\,\text{pe})`. For the data bundle
(:math:`\beta_{min} = 0.99`, :math:`\delta_{max} = 0.0101`) the largest cone
error is 0.00947 % and the largest total 0.563 %
(``docs/build-receiver-bundle.md``). On the 103 m stopping tail of the
300 GeV muon the atlas differs from the direct charge by :math:`4.2\cdot
10^{-5}` and :math:`5.3\cdot 10^{-5}` (``experiments/ideas/ge2-beta-atlas.toml``).
Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .track_ge2_atlas import DiskTrackGe2Atlas, PackedChargeRows, charge_pairs
from .track_ge2_primitive import MONOMIALS

__all__ = ["SCHEMA", "MODES", "Ge2ChargeBetaAtlas", "ge2_beta_payload", "example_beta_atlas"]

#: Schema of the file of the modes.
SCHEMA = 'lighthit/ge2-charge-beta/1'

#: Modes :math:`h^{(1)}, h^{(2)}` (step 1): quadratic in :math:`\delta`.
MODES = 2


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
    coefficients : (2, panels, p + 1, 10) array
        Legendre coefficients of the modes.
    prefix : (2, edges, 10) array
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
        """
        self.path = Path(path)
        self.base = base
        with np.load(path, allow_pickle=False) as data:
            if str(data['schema']) != SCHEMA:
                raise ValueError('unsupported beta charge atlas')
            self.metadata = json.loads(str(data['metadata']))
            self.nodes = data['nodes_m'].copy()
            self.edge_offsets = data['edge_offsets'].copy()
            self.panel_offsets = data['panel_offsets'].copy()
            self.edges = data['edges_m'].copy()
            self.coefficients = data['coefficients'].copy()
            self.prefix = data['prefix'].copy()
            self.lognorm = data['lognorm'].copy()
        if require_validated and not self.metadata.get('synthetic_validation_passed', False):
            raise ValueError('beta response has not passed synthetic validation')
        digest = hashlib.sha256((base.directory / 'manifest.json').read_bytes()).hexdigest()
        if digest != self.metadata['base_manifest_sha256']:
            raise ValueError('beta modes belong to another base atlas')
        if not np.array_equal(self.nodes, base.impact_nodes_m):
            raise ValueError('beta/base radius nodes differ')
        if self.coefficients.shape[0] != MODES or self.prefix.shape[0] != MODES:
            raise ValueError('two correction modes required')
        if (not np.isfinite(self.coefficients).all() or not np.isfinite(self.prefix).all()
                or self.prefix.shape[1:] != (self.edge_offsets[-1], MONOMIALS)
                or self.coefficients.shape[1] != self.panel_offsets[-1]
                or self.coefficients.shape[-1] != MONOMIALS):
            raise ValueError('invalid beta response payload')
        # charge flag of the base per interval [rho_r, rho_{r+1}]
        checks = base.manifest.get('validation', [])
        self._validated = np.array([any(c['low_m'] <= low and c['high_m'] >= high
                                        and c.get('charge_passed', c['passed']) for c in checks)
                                    for low, high in zip(self.nodes[:-1], self.nodes[1:])], bool)
        base.packed_charge  # the base charge rows packed once, here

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
        """
        return PackedChargeRows(edge_offsets=self.edge_offsets, panel_offsets=self.panel_offsets, edges_m=self.edges,
                                coefficients=self.coefficients[mode], prefix=self.prefix[mode],
                                log_normalization=self.lognorm)

    @property
    def resident_bytes(self) -> int:
        """Memory of the modes (the base counts its own)."""
        return sum(x.nbytes for x in (self.nodes, self.edge_offsets, self.panel_offsets, self.edges,
                                      self.coefficients, self.prefix, self.lognorm))

    def validate_kernel(self, kernel) -> None:
        """Refuse a kernel with other optics than the base, or modes of other optics than the base.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        """
        self.base.validate_kernel(kernel)
        if self.metadata['optics_fingerprint'] != self.base.metadata['optics_fingerprint']:
            raise ValueError('beta/base optical contract differs')

    def supports_many(self, rho: np.ndarray, beta: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        r"""True where :math:`\beta \in [\beta_{min}, 1]` and :math:`\rho` passed the base charge check (step 4).

        Parameters
        ----------
        rho, beta : arrays
            :math:`\rho` (m) and :math:`\beta` of N pieces.
        a, b : arrays
            The ends of the pieces; the charge does not restrict them.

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
        rho, beta = np.broadcast_arrays(np.asarray(rho, float), np.asarray(beta, float))
        inside = (self.metadata['beta_min'] <= beta) & (beta <= 1.) & (self.nodes[0] <= rho) & (rho <= self.nodes[-1])
        interval = np.clip(np.searchsorted(self.nodes, rho) - 1, 0, len(self.nodes) - 2)
        return inside & (np.asarray(self._validated, bool)[interval] | np.isin(rho, self.nodes))

    def segment_charge_many(self, rho: np.ndarray, looks: np.ndarray, a: np.ndarray, b: np.ndarray,
                            beta: np.ndarray, *, coefficient0_per_m: float | np.ndarray = 1.) -> np.ndarray:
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
            :math:`c_0' \ge 0`.

        Returns
        -------
        (N,) array
            Charges, pe.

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
        rho, a, b, beta, density = np.broadcast_arrays(np.asarray(rho, float), np.asarray(a, float),
                                                       np.asarray(b, float), np.asarray(beta, float),
                                                       np.asarray(coefficient0_per_m, float))
        looks = np.asarray(looks, float)
        if looks.shape != rho.shape + (3,) or not np.allclose(np.linalg.norm(looks, axis=-1), 1.):
            raise ValueError('one unit look per beta pair required')
        if not np.isfinite(beta).all() or np.any(beta < self.metadata['beta_min']) or np.any(beta > 1):
            raise ValueError('beta outside validated response region')
        if (not np.isfinite(rho).all() or np.any(rho < self.nodes[0]) or np.any(rho > self.nodes[-1])
                or not np.isfinite(a).all() or not np.isfinite(b).all() or np.any(a < b)
                or not np.isfinite(density).all() or np.any(density < 0)):
            raise ValueError('invalid beta response geometry/density')
        interval = np.clip(np.searchsorted(self.nodes, rho) - 1, 0, len(self.nodes) - 2)
        if not np.all(self._validated[interval] | np.isin(rho, self.nodes)):
            raise ValueError('base radial interval failed charge validation')
        pairs = dict(rho=rho.ravel().copy(), looks=looks.reshape(-1, 3), a=a.ravel().copy(), b=b.ravel().copy(),
                     density=density.ravel().copy(), nodes=self.nodes)
        packed = self.base.packed_charge
        # q^(0): the base atlas
        result = charge_pairs(**pairs, rows=packed).reshape(rho.shape)
        delta = 1 / beta - 1
        for mode in range(MODES):
            # + delta^i q^(i)
            correction = charge_pairs(**pairs, rows=self.mode_rows(mode)).reshape(rho.shape)
            result += delta**(mode + 1) * correction
        return result


def ge2_beta_payload(base: DiskTrackGe2Atlas, *, coefficients: list, prefix: list, metadata: dict) -> dict:
    r"""The arrays of the file of the modes (step 2), for ``np.savez``.

    Parameters
    ----------
    base : DiskTrackGe2Atlas
    coefficients, prefix : list of two lists
        Per mode, per radius node: the ``integrated_coefficients`` (panels,
        p + 1, 10) and ``prefix`` (edges, 10) of the charge row of the mode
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
    from .track_ge2_atlas import write_example_atlas
    directory = Path(directory)
    base = DiskTrackGe2Atlas(write_example_atlas(directory / 'atlas'))
    # the base charge rows are divided by N_r already, as the modes must be
    coefficients = [[factor * row.integrated_coefficients for row in base.charge_rows] for factor in (2., -3.)]
    prefix = [[factor * row.prefix for row in base.charge_rows] for factor in (2., -3.)]
    metadata = dict(beta_min=.99, synthetic_validation_passed=True, optics_fingerprint=None,
                    base_manifest_sha256=hashlib.sha256((base.directory / 'manifest.json').read_bytes()).hexdigest())
    np.savez(directory / 'beta.npz', **ge2_beta_payload(base, coefficients=coefficients, prefix=prefix,
                                                         metadata=metadata))
    return Ge2ChargeBetaAtlas(directory / 'beta.npz', base)
