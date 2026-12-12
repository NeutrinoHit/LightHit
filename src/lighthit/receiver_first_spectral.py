r"""Order-1 tables of the glass band by band: the geometry folded with the attenuation of each band.

Why
---
The atlas of :mod:`lighthit.receiver_first_atlas` is folded over the whole
spectrum of the kernel. A source that radiates in part of the spectrum (a
slow particle, a band of the fused shower route) needs order 1 band by
band. The geometry of the glass does not depend on the band
(:class:`lighthit.receiver_geometry.ReceiverGeometry`); a band adds its
attenuation. Here every row of the geometry is folded once per band of the
kernel and stored on a coarse grid of the path, with the bound of the
error of that grid; a group whose bins need more is folded again on the
full path grid of the geometry when it is read
(:func:`lighthit._receiver_band_first.sum_band_groups`).

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`r,\ \theta`         distance and angle of a pencil       m, rad
:math:`R`                  ``radius_m``, glass radius           m
:math:`b`                  band                                 1
:math:`\mu_{t,b},\         ``tables['mut']``, ``tables['mus']``  1/m
\mu_{s,b}`
:math:`v_b`                ``tables['speed']``                  m/ns
:math:`S_k`                path grid of a geometry row          m
                           (:func:`lighthit._receiver_band_first.node_paths`),
                           :math:`P` nodes
:math:`S_f`                :math:`r - R`, the front             m
:math:`D_m(S_k)`           geometry row (``ReceiverGeometry``   1
                           ``hit_cdf``, ``miss_cdf``)
:math:`G_{bm}(S_k)`        folded row of band :math:`b`         1
:math:`s`                  stride, :math:`(P - 1)/(K - 1)`      1
:math:`e_{bm}`             ``*_error``, total variation of the  1
                           coarse error
=========================  ===================================  ==================

Method
------
Building (:meth:`SpectralFirstEntry.build`), for every radial row of the
geometry that is kept (``geometry_indices``) and every angular row:

1. **Path grid** (:func:`lighthit._receiver_band_first.node_paths`): the
   :math:`S_k` of the geometry row.
2. **Fold** (:func:`lighthit._receiver_band_first.fold_row`): for every
   band, with the increments of :math:`D` uniform in :math:`S` on a panel,

   .. math::
       G_{bm}(S_k) = \sum_{k' \le k} e^{-\mu_{t,b}(S_{k'-1} - S_f)}\,
       \frac{1 - e^{-z}}{z}\,\big(D_m(S_{k'}) - D_m(S_{k'-1})\big),
       \qquad z = \mu_{t,b}(S_{k'} - S_{k'-1}),

   the exact integral :math:`\int_{S_f}^{S_k} e^{-\mu_{t,b}(S - S_f)}\,dD_m`
   of the piecewise linear :math:`D`; the charge is its last value; the
   factor :math:`\mu_{s,b} e^{-\mu_{t,b}(r - R)}/r` is applied when the
   table is read.
3. **Coarse grid and its error**: every :math:`s`-th node, and
   :math:`e_{bm} = \sum_k |\Delta_k (G - \tilde G)|` with :math:`\tilde G`
   the coarse fold linear between its nodes (as in
   :func:`lighthit.receiver_first_adaptive.time_grid_error`).
4. **Quadratic bounds** (:meth:`SpectralFirstEntry.prepare_quadratic`):
   :math:`\sum_k |\Delta_k \tilde G|\,V^c_k` on the coarse grid, and
   :math:`\sum_k |\Delta_k D|\,V^f_k` on the full grid: every panel of
   :math:`G` is a panel of :math:`D` times a factor in [0, 1], so the
   unattenuated geometry bounds every band.

Reading (:meth:`SpectralFirstEntry.sum_groups`), for the groups of one OM in
one band:

5. **Band** (:meth:`SpectralFirstEntry.band`): the stored band whose
   :math:`\mu_t, \mu_s, v` agree with the optics of the caller.
6. **Charge and bounds**
   (:func:`lighthit._receiver_band_first.charge_bounds`): charges on the
   full path grid, coarse bounds :math:`\sum_m |c_m|\,e_m`.
7. **Levels**: as in :meth:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry.sum_groups`:
   groups move to the full grid, largest bound first, until the bounds left
   fit the budget :math:`B_{abs} + \epsilon|\sum q|`.
8. **Bins** (:func:`lighthit._receiver_band_first.sum_band_groups`).

No light is left out: the charge is always that of the full path grid; only
the shape in time of the coarse groups carries the bounded error.

Files: one ``.npy`` per array and ``manifest.json`` with the settings, the
optics and ``geometry_signature`` (:func:`geometry_signature`), so that the
tables are read only with their own geometry. ``build_parallel`` reuses a
radial job only with the same builder (the SHA-256 of this file and of
:mod:`lighthit._receiver_band_first`). The method in full:
``docs/order1-tables.md``.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np

from .receiver_first_rows import BRANCHES, MOMENTS, optical_tables
from .receiver_geometry import ReceiverGeometry

#: Schema of the manifest.
SCHEMA = 'lighthit/first-entry-spectral-q1/1'

#: Arrays of the tables, one ``.npy`` file each.
ARRAY_NAMES = ('radii_m', 'geometry_indices', 'hit_charge', 'hit_cdf', 'hit_error', 'miss_charge', 'miss_cdf',
               'miss_error')

#: A band of the caller is a stored band when :math:`\mu_t`, :math:`\mu_s`
#: and :math:`v` agree to this relative difference. The JSON round trip is
#: exact; the caller's optics are computed again by the kernel
#: (:func:`lighthit.prompt._spectral_tables`), and in the glass bundle they
#: differ from the stored ones by at most 6.4e-16 (``LIGHTHIT_DATA=...
#: python scripts/order1_tables.py``, section 5). 2e-9 (about 1e7
#: epsilons) is a margin for other builds of the medium sampling; it was
#: chosen by hand, not measured against them.
BAND_RELATIVE_MATCH = 2e-9

#: Budget of the bin L1 error of one band, relative to its charge
#: (:math:`\epsilon` of :meth:`SpectralFirstEntry.sum_groups`). The band
#: charges add up to the charge :math:`Q` of the spectrum, so the bands
#: together err by at most :math:`0.003\,Q` (plus the share of
#: :data:`lighthit.receiver_prompt.COMMON_CHARGE_BUDGET`, :math:`0.004\,Q`
#: in all); :math:`1/\sqrt N = 0.004` for :math:`N = 6.25\cdot 10^4` pe, so
#: the error stays below the Poisson error of every OM with fewer
#: photoelectrons. Chosen by hand, as the twice looser partner of
#: :data:`lighthit.receiver_prompt.COMMON_RELATIVE_TOLERANCE`.
BAND_RELATIVE_TOLERANCE = .003


@dataclass(frozen=True)
class SpectralFirstEntryConfig:
    """Resolution of the band tables.

    Attributes
    ----------
    time_nodes : int
        Nodes :math:`K` of the coarse path grid; :math:`K - 1` must divide
        the :math:`P - 1` intervals of the geometry. 65 of the 513 nodes of
        the glass bundle's geometry is the coarse grid of the full-spectrum
        tables (:class:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry`,
        257 nodes with stride 4); its error is bounded, not measured.
    """
    time_nodes: int = 65

    def __post_init__(self):
        if (isinstance(self.time_nodes, (bool, np.bool_)) or not isinstance(self.time_nodes, (int, np.integer))
                or self.time_nodes < 2):
            raise ValueError('at least two integer time nodes required')


@dataclass(frozen=True)
class SpectralResponse:
    """Charge, time bins and the record of the refinement in one band (:meth:`SpectralFirstEntry.sum_groups`).

    Attributes
    ----------
    charge : float
        Charge of the groups, before the collection area.
    bins : (E - 1,) array
        Charge per time bin; empty without edges.
    numerics : dict
        ``coarse_groups``, ``fine_groups``, ``bin_l1_bound``,
        ``bin_l1_budget`` and, with edges, ``exact_groups``,
        ``guard_refinements``, ``quadratic_time`` and the node counts.
    """
    charge: float
    bins: np.ndarray
    numerics: dict


@dataclass(frozen=True)
class PreparedBand:
    """The band of a caller's optics, found once (:meth:`SpectralFirstEntry.band`).

    Attributes
    ----------
    band : int
        Stored band.
    tables : dict
        The caller's optics (:func:`lighthit.receiver_first_rows.optical_tables`);
        their weights :math:`s_0, s_2` are used.
    """
    band: int
    tables: dict


def geometry_signature(geometry: ReceiverGeometry) -> str:
    """SHA-256 of the geometry the band tables were folded from.

    It covers :math:`g`, the radial rows, the settings, :math:`u_{max}` and
    the largest excess path of the geometry.

    Parameters
    ----------
    geometry : ReceiverGeometry

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
    >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
    ...     config=config)
    >>> len(geometry_signature(geometry))
    64
    """
    data = dict(g=geometry.g, radii=geometry.radii_unit.tolist(), config=asdict(geometry.config),
                maximum=geometry.path_u_max, excess=geometry.max_excess_unit)
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class PrimitiveWeights:
    r"""Panel weights of the primitive in :math:`u` (:func:`primitive_weights`).

    Attributes
    ----------
    sinh : (K - 1,) array
        :math:`\sinh u_{k+1} - \sinh u_k`.
    linear : (K - 1,) array
        :math:`(\Delta u\sinh u_{k+1} - \cosh u_{k+1} + \cosh u_k)/\Delta u`.
    """
    sinh: np.ndarray
    linear: np.ndarray


@lru_cache(maxsize=16)
def primitive_weights(nodes: int, u_max: float) -> PrimitiveWeights:
    r"""Panel weights of the primitive in :math:`u` (step 6 of :mod:`lighthit.receiver_first_rows`).

    .. math::
        \sinh u_{k+1} - \sinh u_k, \qquad
        \frac{\Delta u\sinh u_{k+1} - \cosh u_{k+1} + \cosh u_k}{\Delta u} .

    Parameters
    ----------
    nodes : int
        Nodes of the grid :math:`u_k = k\,u_{max}/(K - 1)`.
    u_max : float
        :math:`u_{max}`.

    Returns
    -------
    PrimitiveWeights

    Example
    -------
    >>> weights = primitive_weights(3, 2.0)
    >>> bool(np.allclose(weights.sinh, np.diff(np.sinh([0.0, 1.0, 2.0]))))
    True
    """
    u = np.linspace(0., u_max, nodes)
    du = u_max / (nodes - 1)
    return PrimitiveWeights(sinh=np.diff(np.sinh(u)), linear=(du * np.sinh(u[1:]) - np.diff(np.cosh(u))) / du)


def builder_digest() -> str:
    """SHA-256 of the code that folds the bands: this file and :mod:`lighthit._receiver_band_first`.

    Returns
    -------
    str

    Example
    -------
    >>> len(builder_digest())
    64
    """
    from . import _receiver_band_first
    from ._table_checkpoint import source_fingerprint
    return source_fingerprint([__file__, _receiver_band_first.__file__])


@dataclass
class SpectralFirstEntry:
    r"""Folded geometry rows of every band on a coarse path grid, with their charges and error bounds.

    Attributes
    ----------
    radii_m : (I,) array
        Radial rows, m.
    geometry_indices : (I,) int64 array
        Row of the geometry of every radial row.
    radius_m : float
        :math:`R`, m.
    g : float
        HG asymmetry.
    tables : dict
        Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
    config : SpectralFirstEntryConfig
        Resolution.
    hit_charge, miss_charge : (B, I, J, 10) arrays
        :math:`G_{bm}` at the end of the path grid.
    hit_cdf, miss_cdf : (B, I, J, K, 10) arrays
        :math:`G_{bm}` on the coarse grid.
    hit_error, miss_error : (B, I, J, 10) arrays
        :math:`e_{bm}`.
    metadata : dict
        ``schema``, ``geometry_signature``, ``time_u_max``,
        ``reference_path_nodes`` and, after :meth:`prepare_quadratic`,
        ``quadratic_time``.
    """
    radii_m: np.ndarray
    geometry_indices: np.ndarray
    radius_m: float
    g: float
    tables: dict
    config: SpectralFirstEntryConfig
    hit_charge: np.ndarray
    hit_cdf: np.ndarray
    hit_error: np.ndarray
    miss_charge: np.ndarray
    miss_cdf: np.ndarray
    miss_error: np.ndarray
    metadata: dict

    @classmethod
    def build(cls, *, geometry: ReceiverGeometry, radius_m: float, tables: dict,
              geometry_indices: np.ndarray | None = None, config: SpectralFirstEntryConfig | None = None,
              progress: Callable[[int, int], None] | None = None) -> SpectralFirstEntry:
        """Fold the geometry rows with every band (steps 1-3).

        Parameters
        ----------
        geometry : ReceiverGeometry
            The unit-sphere geometry.
        radius_m : float
            Glass radius :math:`R`, m.
        tables : dict
            Optics of the bands (:func:`lighthit.receiver_first_rows.optical_tables`).
        geometry_indices : (I,) array, optional
            Increasing geometry rows to keep; all by default.
        config : SpectralFirstEntryConfig, optional
            Resolution.
        progress : callable, optional
            Called with (rows done, rows).

        Returns
        -------
        SpectralFirstEntry

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1, 0.2], mus=[0.02, 0.03], speed=[0.22, 0.21], s0w=[1.0, 1.0], s2w=[0.5, 0.5]),
        ...     config=SpectralFirstEntryConfig(5))
        >>> bands.hit_cdf.shape
        (2, 2, 3, 5, 10)
        """
        from ._receiver_band_first import fold_row, node_paths
        config = config or SpectralFirstEntryConfig()
        tables = optical_tables(tables)
        R = float(radius_m)
        indices = (np.arange(len(geometry.radii_unit)) if geometry_indices is None
                   else np.asarray(geometry_indices, np.int64))
        if (indices.ndim != 1 or len(indices) < 2 or indices[0] < 0 or indices[-1] >= len(geometry.radii_unit)
                or np.any(np.diff(indices) <= 0) or not np.isfinite(R) or R <= 0):
            raise ValueError('valid increasing geometry rows and radius required')
        reference = geometry.config.path_grid_nodes
        if (reference - 1) % (config.time_nodes - 1):
            raise ValueError('time grid must divide the geometry intervals')
        stride = (reference - 1) // (config.time_nodes - 1)
        radii = geometry.radii_unit[indices] * R
        position = np.arange(reference) / stride
        low = np.minimum(position.astype(int), config.time_nodes - 2)
        fraction = position - low
        rows = len(indices) * (geometry.config.hit_nodes + geometry.config.miss_nodes)
        done = 0
        data = {}
        for branch in BRANCHES:
            count = geometry.config.hit_nodes if branch == 'hit' else geometry.config.miss_nodes
            charge = np.empty((len(tables['mut']), len(indices), count, MOMENTS))
            cdf = np.empty((len(tables['mut']), len(indices), count, config.time_nodes, MOMENTS))
            error = np.empty_like(charge)
            raw = getattr(geometry, branch + '_cdf')
            for i, original in enumerate(indices):
                r = radii[i]
                for j in range(count):
                    # 1. the path grid of the row
                    paths = node_paths(r=r, R=R, hit=branch == 'hit', j=j, count=count, g=geometry.g,
                                       maximum=geometry.path_u_max, nodes=reference,
                                       excess=geometry.max_excess_unit)
                    # 2. the fold with every band
                    fine = fold_row(raw=raw[original, j], paths=paths, mu=tables['mut'], front=r - R)
                    # 3. the coarse grid and the total variation of its error
                    coarse = fine[:, ::stride]
                    reconstructed = (np.take(coarse, low, axis=1) * (1 - fraction)[None, :, None]
                                     + np.take(coarse, low + 1, axis=1) * fraction[None, :, None])
                    charge[:, i, j] = fine[:, -1]
                    cdf[:, i, j] = coarse
                    error[:, i, j] = np.sum(abs(np.diff(fine - reconstructed, axis=1)), axis=1)
                    done += 1
                    if progress is not None:
                        progress(done, rows)
            data[branch + '_charge'] = charge
            data[branch + '_cdf'] = cdf
            data[branch + '_error'] = error
        metadata = dict(schema=SCHEMA, geometry_signature=geometry_signature(geometry),
                        time_u_max=geometry.path_u_max, reference_path_nodes=reference, convergence_verified=False,
                        clock_interpolation='linear CDF in asinh path; positive uniform source-clock convolution')
        return cls(radii_m=radii, geometry_indices=indices, radius_m=R, g=geometry.g, tables=tables, config=config,
                   metadata=metadata, **data)

    def save(self, directory: str | Path) -> None:
        """Write one ``.npy`` per array, the quadratic bounds if prepared, then ``manifest.json``.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        None

        Example
        -------
        ``tests/test_receiver_spectral.py`` saves and loads the tables.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for name in ARRAY_NAMES:
            np.save(directory / (name + '.npy'), getattr(self, name), allow_pickle=False)
        if hasattr(self, '_deposition_coarse'):
            for branch in BRANCHES:
                for grid in ('coarse', 'fine'):
                    np.save(directory / (branch + '_quad_' + grid + '.npy'),
                            getattr(self, '_deposition_' + grid)[branch], allow_pickle=False)
        self._save_metadata(directory)

    def _manifest(self) -> dict:
        """The manifest: metadata, glass, phase function, settings and optics."""
        return dict(self.metadata, radius_m=self.radius_m, g=self.g, config=asdict(self.config),
                    tables={name: value.tolist() for name, value in self.tables.items()})

    def _save_metadata(self, directory: str | Path) -> None:
        """Write ``manifest.json``."""
        (Path(directory) / 'manifest.json').write_text(json.dumps(self._manifest(), indent=2) + '\n')

    @classmethod
    def load(cls, directory: str | Path) -> SpectralFirstEntry:
        """Read the tables, memory-mapped, with their quadratic bounds if the manifest has them.

        Parameters
        ----------
        directory : str or Path
            Folder written by :meth:`save` or :meth:`build_parallel`.

        Returns
        -------
        SpectralFirstEntry

        Example
        -------
        ``tests/test_receiver_spectral.py`` saves and loads the tables.
        """
        directory = Path(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        if manifest['schema'] != SCHEMA:
            raise ValueError('unknown spectral Q1 schema')
        arrays = {name: np.load(directory / (name + '.npy'), mmap_mode='r', allow_pickle=False)
                  for name in ARRAY_NAMES}
        result = cls(radius_m=manifest['radius_m'], g=manifest['g'], tables=optical_tables(manifest['tables']),
                     config=SpectralFirstEntryConfig(**manifest['config']), metadata=manifest, **arrays)
        bands = len(result.tables['mut'])
        for branch in BRANCHES:
            charge = getattr(result, branch + '_charge')
            cdf = getattr(result, branch + '_cdf')
            error = getattr(result, branch + '_error')
            if (charge.ndim != 4 or charge.shape[:2] != (bands, len(result.radii_m)) or charge.shape[-1] != MOMENTS
                    or cdf.shape != charge.shape[:3] + (result.config.time_nodes, MOMENTS)
                    or error.shape != charge.shape):
                raise ValueError('invalid spectral Q1 dimensions')
        if manifest.get('quadratic_time'):
            result._deposition_coarse = {}
            result._deposition_fine = {}
            for branch in BRANCHES:
                for grid in ('coarse', 'fine'):
                    value = np.load(directory / (branch + '_quad_' + grid + '.npy'), mmap_mode='r',
                                    allow_pickle=False)
                    if (value.shape != getattr(result, branch + '_charge').shape or not np.isfinite(value).all()
                            or np.any(value < 0)):
                        raise ValueError('invalid quadratic time bounds')
                    getattr(result, '_deposition_' + grid)[branch] = value
        return result

    def prepare_quadratic(self, geometry: ReceiverGeometry, directory: str | Path, *,
                          progress: Callable[[int, int], None] | None = None) -> None:
        r"""Add the bounds of the quadratic panels (step 4) and write them into ``directory``.

        The folded tables are not rewritten; the manifest is replaced last.

        Parameters
        ----------
        geometry : ReceiverGeometry
            The geometry the tables were folded from.
        directory : str or Path
            Folder of the tables.
        progress : callable, optional
            Called with (rows done, rows).

        Returns
        -------
        None

        Example
        -------
        ``tests/test_receiver_spectral.py`` prepares and reads them.
        """
        from .receiver_time import quadratic_rule
        if geometry_signature(geometry) != self.metadata['geometry_signature']:
            raise ValueError('original geometry reference required')
        coarse_rule = quadratic_rule(self.config.time_nodes, self.metadata['time_u_max'])
        fine_rule = quadratic_rule(geometry.config.path_grid_nodes, self.metadata['time_u_max'])
        if not coarse_rule.monotone or not fine_rule.monotone:
            raise ValueError('time mesh is too coarse for positive quadratic panels')
        self._deposition_coarse = {}
        self._deposition_fine = {}
        done = 0
        for branch in BRANCHES:
            cdf = getattr(self, branch + '_cdf')
            coarse_bound = np.empty_like(getattr(self, branch + '_charge'))
            fine_bound = np.empty_like(coarse_bound)
            raw = getattr(geometry, branch + '_cdf')
            for i, original in enumerate(self.geometry_indices):
                for j in range(cdf.shape[2]):
                    coarse_bound[:, i, j] = np.sum(abs(np.diff(cdf[:, i, j], axis=1))
                                                   * coarse_rule.total_variation[None, :, None], axis=1)
                    # every panel of a band is a panel of the geometry times a
                    # factor in [0, 1]: the geometry bounds every band
                    fine_bound[:, i, j] = np.sum(abs(np.diff(raw[original, j], axis=0))
                                                 * fine_rule.total_variation[:, None], axis=0)[None, :]
                done += 1
                if progress is not None:
                    progress(done, 2 * len(self.radii_m))
            self._deposition_coarse[branch] = coarse_bound
            self._deposition_fine[branch] = fine_bound
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        for branch in BRANCHES:
            for grid in ('coarse', 'fine'):
                np.save(directory / (branch + '_quad_' + grid + '.npy'), getattr(self, '_deposition_' + grid)[branch],
                        allow_pickle=False)
        self.metadata.update(quadratic_time=True,
                             deposition_rule='positive quadratic CDF panels with total-variation bounds',
                             fine_deposition_bound='unattenuated geometry variation, conservative for every band')
        temporary = directory / 'deposition-manifest'
        temporary.write_text(json.dumps(self._manifest(), indent=2) + '\n')
        temporary.replace(directory / 'manifest.json')

    def check_geometry(self, geometry: ReceiverGeometry) -> None:
        """Check that ``geometry`` is the one the bands were folded from; remember it once checked.

        Parameters
        ----------
        geometry : ReceiverGeometry
            The geometry of the kernel.

        Returns
        -------
        None
            Raises ``ValueError`` when its :func:`geometry_signature` is not
            the stored one. The check of the same object is not repeated.

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1], mus=[0.02], speed=[0.22], s0w=[1.0], s2w=[0.5]),
        ...     config=SpectralFirstEntryConfig(time_nodes=9))
        >>> bands.check_geometry(geometry)
        """
        if getattr(self, '_geometry_id', None) != id(geometry):
            if geometry_signature(geometry) != self.metadata['geometry_signature']:
                raise ValueError('spectral Q1 needs its original geometry reference')
            self._geometry_id = id(geometry)

    def band(self, tables: dict) -> int | None:
        """Step 5: the stored band of single-band optics, or None.

        Parameters
        ----------
        tables : dict
            Optics of one band (``mut``, ``mus``, ``speed``).

        Returns
        -------
        int or None
            The first band whose three values agree within
            :data:`BAND_RELATIVE_MATCH`; None for several bands or none.

        Example
        -------
        >>> from lighthit.receiver_geometry import ReceiverGeometryConfig
        >>> config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
        >>> geometry = ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=0.9, max_excess_unit=50.0,
        ...     config=config)
        >>> bands = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216,
        ...     tables=dict(mut=[0.1, 0.2], mus=[0.02, 0.03], speed=[0.22, 0.21], s0w=[1.0, 1.0], s2w=[0.5, 0.5]),
        ...     config=SpectralFirstEntryConfig(5))
        >>> bands.band(dict(mut=[0.2], mus=[0.03], speed=[0.21])), bands.band(dict(mut=[0.3], mus=[0.03], speed=[0.21]))
        (1, None)
        """
        if len(tables['mut']) != 1:
            return None
        key = tuple(float(tables[name][0]) for name in ('mut', 'mus', 'speed'))
        cache = getattr(self, '_band_cache', None)
        if cache is None:
            self._band_cache = {}
            cache = self._band_cache
        if key in cache:
            return cache[key]
        samples = np.stack([self.tables[name] for name in ('mut', 'mus', 'speed')], axis=1)
        found = np.flatnonzero(np.all(abs(samples - np.asarray(key)) <= BAND_RELATIVE_MATCH * abs(samples), axis=1))
        if len(found):
            cache[key] = int(found[0])
            return int(found[0])
        return None

    def _band_rows(self, band: int) -> dict:
        """Table rows of one band, sliced once (the tables may be memory maps)."""
        cache = self.__dict__.setdefault('_band_row_cache', {})
        if band not in cache:
            cache[band] = dict(log_radii=np.log(self.radii_m),
                               **{name: getattr(self, name)[band] for name in ('hit_charge', 'miss_charge',
                                                                                'hit_error', 'miss_error',
                                                                                'hit_cdf', 'miss_cdf')})
        return cache[band]

    def sum_groups(self, radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                   moments: np.ndarray, time_edges_ns: np.ndarray = (), *, tables: dict,
                   geometry: ReceiverGeometry, relative_tolerance: float = BAND_RELATIVE_TOLERANCE,
                   absolute_tolerance: float = 0.,
                   prepared: PreparedBand | None = None) -> SpectralResponse:
        r"""Charge and time bins of the groups of one OM in one band, the bins within the budget (steps 5-8).

        Parameters
        ----------
        radii, angles, clocks, spreads, moments
            Groups, as in :meth:`lighthit.receiver_first_atlas.FirstEntryAtlas.sum_groups`.
        time_edges_ns : (E,) array
            Bin edges, ns; none for the charge only.
        tables : dict
            Optics of one band of the caller.
        geometry : ReceiverGeometry
            The geometry of the tables, for the groups folded on the full
            path grid.
        relative_tolerance, absolute_tolerance : float
            :math:`\epsilon` and :math:`B_{abs}` of the budget; the default
            :math:`\epsilon` is the band budget :data:`BAND_RELATIVE_TOLERANCE`
            of the route, the default :math:`B_{abs}` none (the route passes
            its share of the full-spectrum charge).
        prepared : PreparedBand, optional
            The band and optics found before (they are then not checked
            again).

        Returns
        -------
        SpectralResponse

        Example
        -------
        ``tests/test_receiver_spectral.py`` reads the band tables against
        finer ones.
        """
        from ._receiver_band_first import charge_bounds, sum_band_groups
        from .receiver_time import greedy_count, quadratic_rule, time_levels
        self.check_geometry(geometry)
        # 5. the band
        band = self.band(tables) if prepared is None else prepared.band
        if band is None:
            raise ValueError('optical band is outside prepared spectral Q1 tables')
        optics = optical_tables(tables) if prepared is None else prepared.tables
        r = np.asarray(radii, float)
        angles = np.asarray(angles, float)
        clocks = np.asarray(clocks, float)
        spreads = np.asarray(spreads, float)
        moments = np.asarray(moments, float)
        edges = np.asarray(time_edges_ns, float)
        if (r.ndim != 1 or angles.shape != r.shape or clocks.shape != r.shape or spreads.shape != r.shape
                or moments.shape != (len(r), 2, MOMENTS)
                or any(not np.isfinite(x).all() for x in (r, angles, clocks, spreads, moments))
                or np.any(spreads < 0) or np.any(angles < 0) or np.any(angles > np.pi)):
            raise ValueError('finite group geometry, clocks and two-field moments required')
        if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (len(edges) < 2
                                                                             or np.any(np.diff(edges) <= 0))):
            raise ValueError('increasing finite time edges required')
        if not np.isfinite([relative_tolerance, absolute_tolerance]).all() or min(relative_tolerance,
                                                                                  absolute_tolerance) < 0:
            raise ValueError('nonnegative finite time tolerances required')
        extinction, scattering, speed = [float(self.tables[name][band]) for name in ('mut', 'mus', 'speed')]
        s0, s2 = [float(optics[name][0]) for name in ('s0w', 's2w')]
        has_quadratic = hasattr(self, '_deposition_coarse')
        rows = self._band_rows(band)

        # 6. charge on the full path grid, bounds of the coarse grid
        result = charge_bounds(radii=r, angles=angles, moments=moments, R=self.radius_m, g=self.g,
                               log_radii=rows['log_radii'], mu=extinction, mus=scattering, speed=speed, s0=s0, s2=s2,
                               hit_charge=rows['hit_charge'], miss_charge=rows['miss_charge'],
                               hit_error=rows['hit_error'], miss_error=rows['miss_error'])
        charges, bounds = result.charges, result.bounds
        charge = float(charges.sum())
        budget = absolute_tolerance + relative_tolerance * abs(charge)
        if not len(edges):
            return SpectralResponse(charge=charge, bins=np.empty(0),
                                    numerics=dict(fine_groups=0, coarse_groups=len(r), bin_l1_bound=0.,
                                                  bin_l1_budget=budget))

        # 7. levels
        remaining = float(bounds.sum())
        fine = np.zeros(len(r), bool)
        quadratic = np.zeros(len(r), bool)
        u_max = self.metadata['time_u_max']
        if has_quadratic:
            coarse_rule = quadratic_rule(self.config.time_nodes, u_max)
            fine_rule = quadratic_rule(geometry.config.path_grid_nodes, u_max)
            chosen = time_levels(bounds + np.max(coarse_rule.total_variation) * abs(charges),
                                 np.max(fine_rule.total_variation) * abs(charges), budget)
            remaining = chosen.remaining
            fine = chosen.level != 0
            quadratic = chosen.level != 2
        elif budget == 0:
            fine[:] = True
            remaining = 0.
        elif remaining > budget:
            order = np.argsort(bounds)[::-1]
            greedy = greedy_count(bounds[order], remaining, budget)
            fine[order[:greedy.count]] = True
            remaining = greedy.remaining

        # 8. bins
        coarse_weights = primitive_weights(self.config.time_nodes, u_max)
        fine_weights = primitive_weights(geometry.config.path_grid_nodes, u_max)
        if has_quadratic:
            panels = dict(coarse_u=coarse_rule.sinh_u, coarse_a=coarse_rule.linear, coarse_b=coarse_rule.quadratic,
                          fine_u=fine_rule.sinh_u, fine_a=fine_rule.linear, fine_b=fine_rule.quadratic,
                          coarse_tv=coarse_rule.total_variation, fine_tv=fine_rule.total_variation)
        else:
            panels = {name: np.empty(0) for name in ('coarse_u', 'coarse_a', 'coarse_b', 'fine_u', 'fine_a',
                                                     'fine_b', 'coarse_tv', 'fine_tv')}
        binned = sum_band_groups(radii=r, angles=angles, clocks=clocks, spreads=spreads, moments=moments, edges=edges,
                                 fine=fine, charges=charges, R=self.radius_m, g=self.g, log_radii=rows['log_radii'],
                                 mu=extinction, mus=scattering, speed=speed, s0=s0, s2=s2, maximum=u_max,
                                 hit_cdf=rows['hit_cdf'], miss_cdf=rows['miss_cdf'],
                                 geometry_indices=self.geometry_indices, raw_hit=geometry.hit_cdf,
                                 raw_miss=geometry.miss_cdf, raw_radii=geometry.radii_unit,
                                 raw_excess=geometry.max_excess_unit, coarse_sinh=coarse_weights.sinh,
                                 coarse_linear=coarse_weights.linear, fine_sinh=fine_weights.sinh,
                                 fine_linear=fine_weights.linear, quadratic=quadratic, **panels)
        numerics = dict(fine_groups=int(fine.sum()), coarse_groups=int((~fine).sum()),
                        bin_l1_bound=max(0., remaining), bin_l1_budget=budget,
                        reference_path_nodes=geometry.config.path_grid_nodes, coarse_time_nodes=self.config.time_nodes,
                        quadratic_time=bool(has_quadratic), exact_groups=int(np.sum(fine & ~quadratic)) + binned.guards,
                        guard_refinements=int(binned.guards))
        return SpectralResponse(charge=charge, bins=binned.bins, numerics=numerics)

    @classmethod
    def build_parallel(cls, *, geometry_directory: str | Path, radius_m: float, tables: dict, output: str | Path,
                       jobs: int = 1, config: SpectralFirstEntryConfig | None = None,
                       geometry_indices: np.ndarray | None = None, progress: Callable[[int, int], None] | None = None,
                       overwrite: bool = False, keep_blocks: bool = True) -> SpectralFirstEntry:
        """Fold the bands in radial jobs on worker processes and join them into ``output``.

        The joined arrays are bit for bit those of :meth:`build`. A finished
        table with the same inputs is returned as it is; a job already
        joined or written by the same builder (:func:`builder_digest`) with
        the same inputs is not folded again.

        Parameters
        ----------
        geometry_directory : str or Path
            Folder of the geometry (:meth:`ReceiverGeometry.load`).
        radius_m, tables, config, geometry_indices
            As in :meth:`build`.
        output : str or Path
            Folder of the joined tables; ``blocks/`` holds the jobs.
        jobs : int
            Worker processes.
        progress : callable, optional
            Called with (rows done, rows) after every job.
        overwrite : bool
            Return a finished table with the same inputs instead of
            refusing.
        keep_blocks : bool
            Keep the folders of the jobs.

        Returns
        -------
        SpectralFirstEntry
            Loaded from ``output``.

        Example
        -------
        ``tests/test_receiver_spectral.py`` builds on two workers and
        compares with :meth:`build`.
        """
        from ._portable import same_values
        from ._table_checkpoint import JoinedArrays, radial_blocks, run_blocks
        geometry = ReceiverGeometry.load(geometry_directory)
        config = config or SpectralFirstEntryConfig()
        tables = optical_tables(tables)
        indices = (np.arange(len(geometry.radii_unit)) if geometry_indices is None
                   else np.asarray(geometry_indices, np.int64))
        if (indices.ndim != 1 or len(indices) < 2 or np.any(np.diff(indices) <= 0) or indices[0] < 0
                or indices[-1] >= len(geometry.radii_unit)):
            raise ValueError('increasing geometry rows required')
        if isinstance(jobs, (bool, np.bool_)) or not isinstance(jobs, (int, np.integer)) or jobs < 1:
            raise ValueError('positive integer jobs required')
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'manifest.json').exists():
            if not overwrite:
                raise FileExistsError('completed spectral Q1 atlas exists')
            old = cls.load(output)
            if (old.metadata['geometry_signature'] != geometry_signature(geometry) or old.config != config
                    or old.radius_m != radius_m or not np.array_equal(old.geometry_indices, indices)
                    or not same_values(old.tables, tables)):
                raise ValueError('completed spectral Q1 has different inputs')
            return old
        blocks = [indices[block] for block in radial_blocks(len(indices))]
        workers = min(jobs, len(blocks))
        arguments = [dict(geometry_directory=str(geometry_directory), radius_m=radius_m, tables=tables,
                          geometry_indices=block, config=asdict(config),
                          output=str(output / 'blocks' / f'{number:04d}'))
                     for number, block in enumerate(blocks)]
        shapes = {}
        for branch in BRANCHES:
            count = geometry.config.hit_nodes if branch == 'hit' else geometry.config.miss_nodes
            shape = (len(tables['mut']), len(indices), count)
            shapes[branch + '_charge'] = shape + (MOMENTS,)
            shapes[branch + '_error'] = shape + (MOMENTS,)
            shapes[branch + '_cdf'] = shape + (config.time_nodes, MOMENTS)
        contract = dict(geometry=geometry_signature(geometry), indices=indices.tolist(), radius=radius_m,
                        config=asdict(config), tables={name: value.tolist() for name, value in tables.items()},
                        builder=builder_digest())
        joined = JoinedArrays(output, shapes, contract, axis=1)
        arrays = joined.arrays
        completed = 0
        reference = None

        def merge(number: int, result: None) -> None:
            """Copy the rows of a finished job into the joined tables (the job returns nothing)."""
            nonlocal completed, reference
            part = cls.load(arguments[number]['output'])
            locations = np.searchsorted(indices, part.geometry_indices)
            joined.merge(number, locations, {name: getattr(part, name) for name in arrays}, metadata=part.metadata)
            reference = part.metadata
            completed += len(locations)
            if not keep_blocks:
                joined.discard(arguments[number]['output'])
            if progress is not None:
                progress(completed, len(indices))

        pending = []
        for number, block in enumerate(blocks):
            locations = np.searchsorted(indices, block)
            if joined.contains(number, locations):
                reference = joined.metadata(number)
                completed += len(block)
            else:
                pending.append(number)
        run_blocks(build=build_spectral_block, arguments=arguments, pending=pending, workers=workers, merge=merge)
        for array in arrays.values():
            array.flush()
        np.save(output / 'radii_m.npy', geometry.radii_unit[indices] * radius_m, allow_pickle=False)
        np.save(output / 'geometry_indices.npy', indices, allow_pickle=False)
        atlas = cls(radii_m=geometry.radii_unit[indices] * radius_m, geometry_indices=indices,
                    radius_m=float(radius_m), g=geometry.g, tables=tables, config=config,
                    metadata=dict(reference, parallel_workers=workers), **arrays)
        atlas._save_metadata(output)
        return cls.load(output)


def build_spectral_block(arguments: dict) -> None:
    """Fold one radial job of :meth:`SpectralFirstEntry.build_parallel` into its folder, unless it is there.

    Parameters
    ----------
    arguments : dict
        ``geometry_directory``, ``radius_m``, ``tables``,
        ``geometry_indices``, ``config`` (as a dict) and ``output``.

    Returns
    -------
    None

    Example
    -------
    Called in worker processes by :meth:`SpectralFirstEntry.build_parallel`.
    """
    from ._portable import same_values
    options = dict(arguments)
    output = Path(options.pop('output'))
    config = SpectralFirstEntryConfig(**options.pop('config'))
    geometry = ReceiverGeometry.load(options.pop('geometry_directory'))
    builder = builder_digest()
    if (output / 'manifest.json').exists():
        old = SpectralFirstEntry.load(output)
        if (old.metadata.get('builder_sha256') == builder
                and old.metadata['geometry_signature'] == geometry_signature(geometry)
                and np.array_equal(old.geometry_indices, options['geometry_indices'])
                and old.radius_m == options['radius_m'] and old.config == config
                and same_values(old.tables, options['tables'])):
            return
    atlas = SpectralFirstEntry.build(geometry=geometry, config=config, **options)
    atlas.metadata['builder_sha256'] = builder
    atlas.save(output)
