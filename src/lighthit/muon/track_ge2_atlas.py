r"""The order :math:`\ge 2` atlas of the primary muon on disk: rows of a straight track over the distance of the OM.

Why
---
The route needs order :math:`\ge 2` of every pair of a straight piece of the
primary and an OM, as a charge for every pair and as a spectrum for the
selected OMs. A direct integral of the point response
(:mod:`lighthit.muon.track_ge2_primitive`) costs about 2.5 s per pair for
the 1 TeV muon of the data bundle; for a piece with :math:`\beta = 1` its
order :math:`\ge 2` depends only on the distance :math:`\rho` of the OM
from the line, its look, the part of the track and the time. The atlas
holds the primitives of one row per radius node, once per medium and OM
response, and answers every piece by interpolation in :math:`\rho`: on one
OM of that muon in 0.004 s, within 0.18 % in charge and 0.54 % in the time
bins (L1) of the direct primitive, and within 0.17 % and 1.0 % of the
original Geant4 steps (``experiments/ideas/track-ge2-atlas.toml``, run with
``PYTHONPATH=src python experiments/run.py run 'track-ge2-atlas/*'``).

Notation
--------
As in :mod:`lighthit.muon.track_ge2_primitive`, and:

=============================  ====================================  ==========
symbol                         name in the code                      unit
=============================  ====================================  ==========
:math:`\rho_r`                 radius nodes of the rows              m
                               (``impact_nodes_m``)
:math:`\tilde P_r(u, \omega)`  primitive of row :math:`r`, ten       1
                               monomials, divided by :math:`N_r`
                               (the quotient is dimensionless)
:math:`N_r`                    normalisation of row :math:`r`        m^3/nm
                               (``normalization``)
:math:`c_0'`                   yield :math:`c_0/L` per metre of      pe/[N_r]
                               the piece (``coefficient0_per_m``)
:math:`L_r(\rho)`              Lagrange weight of row :math:`r`      1
                               among three
:math:`\sigma_r`               scale :math:`\rho_r/\rho` of ``u``    1
                               (alignment ``"scaled"``)
:math:`\phi`                   slowness of the light front of an     ns/m
                               infinite track (``front_ns_per_m``),
                               :math:`\sqrt{(n_g/c)^2 - \kappa^2}`
:math:`T(u; R)`                earliest arrival from the part        ns
                               :math:`u' \le u` of the track at
                               distance :math:`R`, after
                               :math:`t_c`
:math:`r_{max}`                outer radius of the tables            m
                               (``radius_window_m``)
=============================  ====================================  ==========

The route computes :math:`c_0' = c_0/L` for a fitted piece of length :math:`L`
(``density`` of :mod:`lighthit.muon.universal_primary`; :math:`c_0` is the
yield constant of :mod:`lighthit.muon.track_ge2_primitive`). The stored rows
are divided by :math:`N_r`, so :math:`c_0' N_r \tilde P` is a number of
photoelectrons: the unit of :math:`c_0'` is pe divided by the unit of
:math:`N_r`, written ``pe/[N_r]`` above. The unit table of
:mod:`lighthit.muon.track_ge2_primitive` gives photons nm/m for :math:`c_0'`
and m^3/nm for :math:`P`, whose product is not pe; the atlas relies only on
the combination :math:`c_0' N_r` being in pe.

Method
------
1. **Rows** (``tools/tables/build_track_ge2_atlas.py``): at every node
   :math:`\rho_r` the row of
   :func:`lighthit.muon.track_ge2_primitive.build_track_ge2_orientation_row`
   for :math:`\beta = 1`, :math:`\kappa = 1/c`, on the panels of
   :func:`~lighthit.muon.track_ge2_primitive.track_ge2_axial_edges` from
   :math:`-\sqrt{r_{max}^2 - \rho_r^2}` to :math:`+\sqrt{r_{max}^2 - \rho_r^2}`,
   divided by

   .. math::
       N_r = \tilde Q^{1}_r + \frac{\tilde Q^{n_x^2}_r + \tilde Q^{n_z^2}_r}{3},

   the whole-row charge (:math:`\omega = 0`) averaged over the looks (the
   sphere mean of :math:`n_x^2` and :math:`n_z^2` is 1/3, of the odd
   monomials 0; :func:`row_normalization`, which falls back to the norm of
   the ten charges when this is not positive). Each row is two files: all
   frequencies, and the :math:`\omega = 0` columns alone (the *charge row*),
   each checked by its SHA-256.
2. **Bracket** (:func:`row_bracket`, :func:`lagrange_weights`): the three
   rows around :math:`\rho` and

   .. math::
       L_r(\rho) = \prod_{s \ne r} \frac{\rho - \rho_s}{\rho_r - \rho_s}.

3. **Spectrum** (:meth:`DiskTrackGe2Atlas.segment`, the reference;
   :meth:`DiskTrackGe2Atlas.segment_many` in
   :func:`lighthit.muon._atlas_batch_numba.ge2_bracket`): with
   :math:`f_m(\hat n)` the monomials of the look,

   .. math::
       S(\omega) = c_0' e^{i\omega t_c}\, \exp\Big(\sum_r L_r \ln N_r\Big)
           \sum_r L_r \sum_m f_m \Big[\tilde P^m_r(u_s\sigma_r) e^{i\omega\Delta_r(u_s)}
           - \tilde P^m_r(u_e\sigma_r) e^{i\omega\Delta_r(u_e)}\Big].

   The scale :math:`\sigma_r` keeps :math:`u/\rho` fixed: the cone reaches
   the OM at :math:`u = \rho\cot\theta_c`, so the rows look alike in
   :math:`u/\rho`. The front shift
   :math:`\Delta_r(u) = T(u; \rho) - T(u\sigma_r; \rho_r)` (:func:`front_time`)
   removes the arrival time, which changes fast with :math:`\rho`, before
   the rows are mixed; the normalisation is mixed in its logarithm, as the
   light falls nearly exponentially with :math:`\rho`. With the emitter at
   :math:`u'` passing at :math:`-\kappa u'` and the light at slowness
   :math:`s = n_g/c = \sqrt{\kappa^2 + \phi^2}`,

   .. math::
       T(u; R) = \begin{cases} s\sqrt{R^2 + u^2} - \kappa u, & u < R\kappa/\phi \\
                               R\phi, & \text{beyond,} \end{cases}

   the earliest arrival of the part :math:`u' \le u` (the minimum
   :math:`R\phi` is at :math:`u' = R\kappa/\phi`).

   The argument ``alignment`` selects how the rows are mixed: ``"scaled"``
   (the formula above), ``"front"`` (the front shift :math:`\Delta_r(u) =
   T(u; \rho) - T(u; \rho_r)` without the scale, :math:`\sigma_r = 1`) and
   ``"raw"`` (plain interpolation of :math:`\tilde P_r(u)` in :math:`\rho`
   at fixed :math:`u`, no shift). The two variants exist to measure how much
   each step of the alignment gains (``scripts/shower_basis/probe_track_ge2_primitive.py``
   and ``tests/test_atlas_batch.py`` compare all three); the route uses
   ``"scaled"``, and
   :meth:`DiskTrackGe2Atlas.segment_charge_many` refuses the others.
4. **Charge** (:meth:`DiskTrackGe2Atlas.segment_charge`, the reference;
   :meth:`DiskTrackGe2Atlas.segment_charge_many` in :func:`charge_pairs`):
   the same at :math:`\omega = 0` from the charge rows, which stay in
   memory; no front shift. The charge rows of all radii are packed into
   flat arrays once (:class:`PackedChargeRows`).
5. **Validity** (:meth:`DiskTrackGe2Atlas.query_supported`): the builder
   checks every interval :math:`[\rho_r, \rho_{r+1}]` at
   :math:`\sqrt{\rho_r\rho_{r+1}}` against direct primitives on five cuts
   of the track and three looks, within 1 % in charge and in L1 of the
   bins on cuts brighter than :math:`10^{-5}` pe and within
   :math:`10^{-7}` pe on weaker ones (``validation_settings`` of the
   manifest, set by the builder ``tools/tables/build_track_ge2_atlas.py``;
   the accuracy target of the route is in ``docs/muon-ge2.md``), and records
   three flags per interval: charge, front (time of the cuts that reach the
   closest point) and backward (time of a piece wholly past the OM,
   :math:`u_s \le 0`). A query at a radius node is always
   answered; between nodes only where its flag holds. Otherwise the route
   computes the piece directly.
6. **Store**: the full rows are read when a query needs them, at most
   ``max_loaded_rows`` (least recently used first out); the charge rows
   are read at once. A kernel with other optics is refused
   (:func:`track_ge2_optics_match`).

The rows hold :math:`\beta = 1`, the clock :math:`1/c`, one OM area and the
wavelength nodes of the tables. The rows cover the window :math:`|u| \le
\sqrt{r_{max}^2 - \rho^2}`, the points of the track within :math:`r_{max}`
of the OM; the light of points beyond :math:`r_{max}` is not computed.
Between nodes the scaled row :math:`r` ends at :math:`|u| =
(\rho/\rho_r)\sqrt{r_{max}^2 - \rho_r^2}`, not at
:math:`\sqrt{r_{max}^2 - \rho^2}`, so the window of an interpolated query
equals :math:`r_{max}` only up to the interpolation error that the
validation of step 5 includes. The data
bundle's atlas has 38 rows from 3.01 to 299 m; charge is validated on
every interval, the time spectra from 14.7 m (``manifest.json``). Slower
pieces take the correction of :mod:`lighthit.muon.ge2_charge_beta_atlas`.
Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, BinaryIO, NamedTuple

import numpy as np
from .._jit import njit

from ..constants import C_VACUUM_M_PER_NS
from ..phase_functions import phase_record
from .optics_contract import contract_matches
from .track_ge2_primitive import MONOMIALS, SegmentPrimitive, look_polynomials

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["MANIFEST_SCHEMA", "ALIGNMENTS", "ROW_BRACKET", "MIN_LOADED_ROWS", "RowBracket", "PackedChargeRows", "RowIoStatistics",
           "FullRowRead", "TrackGe2RowStore",
           "track_ge2_optics_metadata", "track_ge2_optics_match", "row_bracket", "bracket_start", "lagrange_weights",
           "front_time", "DiskTrackGe2Atlas", "charge_pairs", "row_normalization", "write_disk_atlas",
           "write_example_atlas"]

#: Schema of ``manifest.json``.
MANIFEST_SCHEMA = 'lighthit/track-ge2-disk-atlas/1'

#: Rows of an interpolation (step 2): three-point Lagrange, quadratic in
#: :math:`\rho`. The rows change smoothly with :math:`\rho` once :math:`u`
#: is scaled by :math:`\rho_r/\rho`; the error of three points is of third
#: order in the node spacing, and the builder checks it on every interval
#: (``validation`` of ``manifest.json``).
ROW_BRACKET = 3

#: Fewest full rows the store keeps: one bracket.
MIN_LOADED_ROWS = ROW_BRACKET

#: The variants of the interpolation of step 3 (see the Method).
ALIGNMENTS = ('raw', 'front', 'scaled')

#: Bytes read per step while hashing a row file; any size gives the same digest.
HASH_CHUNK_BYTES = 1 << 20


@dataclass(frozen=True)
class RowBracket:
    r"""The rows of an interpolation in :math:`\rho` (step 2).

    Attributes
    ----------
    rows : (3,) int array
        Indices :math:`r` of the rows, increasing.
    nodes_m : (3,) array
        :math:`\rho_r`, m.
    weights : (3,) array
        :math:`L_r(\rho)`.
    """
    rows: np.ndarray
    nodes_m: np.ndarray
    weights: np.ndarray


class PackedChargeRows(NamedTuple):
    r"""The charge rows of all radii in flat arrays, for :func:`charge_pairs` (step 4).

    A ``NamedTuple`` because the compiled :func:`charge_pairs` takes it as an
    argument; a dataclass is not accepted there.

    Attributes
    ----------
    edge_offsets : (R + 1,) int array
        Row :math:`r` has its edges at ``edges_m[edge_offsets[r]:edge_offsets[r + 1]]``.
    panel_offsets : (R + 1,) int array
        Row :math:`r` has its panels at ``coefficients[panel_offsets[r]:panel_offsets[r + 1]]``.
    edges_m : (sum of edges,) array
        Panel edges, m.
    coefficients : (sum of panels, p + 1, 10) array
        Legendre coefficients of :math:`G_k`, ten monomials.
    prefix : (sum of edges, 10) array
        :math:`\Pi_k`.
    log_normalization : (R,) array
        :math:`\ln N_r`.
    """
    edge_offsets: np.ndarray
    panel_offsets: np.ndarray
    edges_m: np.ndarray
    coefficients: np.ndarray
    prefix: np.ndarray
    log_normalization: np.ndarray


def track_ge2_optics_metadata(kernel: TransportKernel) -> dict:
    r"""The optics a row depends on, and their fingerprint (step 6).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, wavelength rule, OM efficiency, acceptance, one shared OM
        area, glass, solver settings and the grid of the tables.

    Returns
    -------
    dict
        The values as lists, with ``beta = 1``, ``clock_ns_per_m = 1/c`` and
        ``optics_fingerprint``, the SHA-256 of the others as sorted JSON.

    Notes
    -----
    Independent of the positions and orientations of the OMs.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> metadata = track_ge2_optics_metadata(example_ge2_kernel())
    >>> metadata["beta"], len(metadata["optics_fingerprint"])
    (1.0, 64)
    """
    wavelength = kernel.wavelength
    sample = kernel.medium.sample(wavelength.wavelength_nm)
    areas = np.asarray(kernel.detector.effective_area_m2, float)
    if not np.all(areas == areas[0]):
        raise ValueError('one shared OM area required')
    # the wavelength rule
    data = dict(wavelength_nm=wavelength.wavelength_nm.tolist(), wavelength_weight_nm=wavelength.weight_nm.tolist())
    # the water at the nodes
    data.update({name: np.asarray(value).tolist() for name, value in sample.items()})
    data.update(phase_record(kernel.medium.phase_function))
    # the OM response: acceptance, efficiency, area
    data['alpha'] = np.asarray(kernel.acceptance()['alpha']).tolist()
    data['efficiency'] = np.asarray(kernel.detector.spectral_weight(wavelength.wavelength_nm)).tolist()
    data['effective_area_m2'] = float(areas[0])
    # the track: beta = 1 and the clock 1/c
    data['beta'] = 1.
    data['clock_ns_per_m'] = 1 / C_VACUUM_M_PER_NS
    # the receiver, the solver and the grid of the tables
    data['receiver_contract'] = kernel.receiver_contract()
    data['transport_settings'] = asdict(kernel.solver_settings())
    data['cache_omega_per_ns'] = kernel.config.omega_per_ns.tolist()
    data['radial_grid'] = dict(range_m=list(kernel.config.radial_range_m), nodes=kernel.config.radial_nodes)
    data['optics_fingerprint'] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'))
                                                .encode()).hexdigest()
    return data


def track_ge2_optics_match(kernel: TransportKernel, metadata: dict) -> bool:
    """True when ``kernel`` has the optics recorded in the ``metadata`` of an atlas (step 6).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    metadata : dict
        The atlas record, with ``optics_fingerprint``.

    Returns
    -------
    bool
        :func:`lighthit.muon.optics_contract.contract_matches` of the two.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> kernel = example_ge2_kernel()
    >>> track_ge2_optics_match(kernel, track_ge2_optics_metadata(kernel))
    True
    """
    actual = track_ge2_optics_metadata(kernel)
    actual.pop('optics_fingerprint')
    return contract_matches(actual, metadata, metadata.get('optics_fingerprint'))


def bracket_start(nodes_m: np.ndarray, rho_m: float | np.ndarray) -> np.ndarray:
    r"""Index of the first of the three rows around :math:`\rho` (step 2).

    The node below :math:`\rho`, moved down so that :data:`ROW_BRACKET` rows
    exist, and not below 0.

    Parameters
    ----------
    nodes_m : (R,) array
        :math:`\rho_r`, increasing, m.
    rho_m : float or array
        :math:`\rho`, m.

    Returns
    -------
    int or int array
        Index of the first row; at most ``R - 3``.

    Example
    -------
    >>> bracket_start(np.array([1.0, 2.0, 4.0, 8.0]), np.array([0.5, 3.0, 7.0])).tolist()
    [0, 1, 1]
    """
    return np.clip(np.searchsorted(nodes_m, rho_m) - 1, 0, max(0, len(nodes_m) - ROW_BRACKET))


def row_bracket(nodes_m: np.ndarray, rho_m: float) -> RowBracket:
    r"""The three rows around :math:`\rho` and their Lagrange weights (step 2).

    The first row is the node below :math:`\rho`, moved down so that three
    rows exist; fewer rows when the atlas has fewer.

    Parameters
    ----------
    nodes_m : (R,) array
        :math:`\rho_r`, increasing, m.
    rho_m : float
        :math:`\rho`, m.

    Returns
    -------
    RowBracket

    Example
    -------
    >>> bracket = row_bracket(np.array([1.0, 2.0, 4.0, 8.0]), 3.0)
    >>> bracket.rows.tolist(), bracket.weights.round(4).tolist()
    ([1, 2, 3], [0.4167, 0.625, -0.0417])
    """
    begin = int(bracket_start(nodes_m, rho_m))
    rows = np.arange(begin, min(begin + ROW_BRACKET, len(nodes_m)))
    nodes = nodes_m[rows]
    return RowBracket(rows=rows, nodes_m=nodes, weights=lagrange_weights(nodes, rho_m))


def lagrange_weights(nodes_m: np.ndarray, rho_m: float) -> np.ndarray:
    r""":math:`L_r(\rho) = \prod_{s \ne r}(\rho - \rho_s)/(\rho_r - \rho_s)` (step 2).

    Parameters
    ----------
    nodes_m : (K,) array
        Distinct :math:`\rho_r`, m.
    rho_m : float
        :math:`\rho`, m.

    Returns
    -------
    (K,) array
        :math:`L_r`; they add to 1, and :math:`L_r = \delta_{rs}` at :math:`\rho = \rho_s`.

    Example
    -------
    >>> lagrange_weights(np.array([1.0, 2.0, 3.0]), 2.0).tolist()
    [-0.0, 1.0, 0.0]
    """
    weights = np.empty(len(nodes_m))
    for r, node_r in enumerate(nodes_m):
        # L_r = prod over s != r of (rho - rho_s) / (rho_r - rho_s)
        factors = [(rho_m - node_s) / (node_r - node_s) for s, node_s in enumerate(nodes_m) if s != r]
        weights[r] = np.prod(factors)
    return weights


def front_time(u_m: np.ndarray, *, radius_m: float, low_m: float, high_m: float, clock_ns_per_m: float,
               front_ns_per_m: float) -> np.ndarray:
    r"""Earliest arrival :math:`T(u; R)` of the part :math:`u' \le u` of the track (step 3).

    .. math::
        T(u; R) = \begin{cases} s\sqrt{R^2 + u^2} - \kappa u, & u < R\kappa/\phi \\
                                R\phi, & \text{beyond,} \end{cases}
        \qquad s = \sqrt{\kappa^2 + \phi^2},

    with :math:`u` clamped to ``[low_m, high_m]``. The numpy reference of
    :func:`lighthit.muon._atlas_batch_numba._front_at`.

    Parameters
    ----------
    u_m : array
        :math:`u`, m.
    radius_m : float
        :math:`R`, m.
    low_m, high_m : float
        The range of the row, m.
    clock_ns_per_m, front_ns_per_m : float
        :math:`\kappa`, :math:`\phi > 0`, ns/m.

    Returns
    -------
    array
        :math:`T`, ns after :math:`t_c`.

    Example
    -------
    Past the stationary point the arrival is :math:`R\phi`:

    >>> float(front_time(np.array(50.0), radius_m=10.0, low_m=-60.0, high_m=60.0,
    ...                  clock_ns_per_m=3.0, front_ns_per_m=4.0))
    40.0
    """
    slowness = np.hypot(clock_ns_per_m, front_ns_per_m)
    u = np.clip(u_m, low_m, high_m)
    stationary = radius_m * clock_ns_per_m / front_ns_per_m
    return np.where(u < stationary, slowness * np.hypot(radius_m, u) - clock_ns_per_m * u,
                    radius_m * front_ns_per_m)


class _ReadMeter:
    """A file object that counts the time and the bytes of its reads (the I/O statistics of the store)."""

    def __init__(self, stream: BinaryIO) -> None:
        self.stream = stream
        self.wall = 0.
        self.cpu = 0.
        self.bytes = 0

    def read(self, *args) -> bytes:
        """Read, and add the time and the size."""
        wall, cpu = perf_counter(), process_time()
        data = self.stream.read(*args)
        self.wall += perf_counter() - wall
        self.cpu += process_time() - cpu
        self.bytes += len(data)
        return data

    def __getattr__(self, name: str) -> object:
        """Everything else from the wrapped stream."""
        return getattr(self.stream, name)


@dataclass
class RowIoStatistics:
    """Times and bytes of hashing and reading the row files of the store (step 6).

    Attributes
    ----------
    verify_wall_seconds, verify_cpu_seconds : float
        Hashing of row files.
    verified_bytes : int
        Bytes hashed.
    row_wall_seconds, row_cpu_seconds : float
        Whole reads of full rows (``np.load`` included).
    read_wall_seconds, read_cpu_seconds : float
        The part of the reads spent in the file object.
    read_bytes : int
        Bytes read.

    Example
    -------
    >>> statistics = RowIoStatistics()
    >>> statistics.add_row_read(wall_s=0.5, cpu_s=0.25, meter=_ReadMeter(None))
    >>> statistics.row_wall_seconds, statistics.read_bytes
    (0.5, 0)
    """
    verify_wall_seconds: float = 0.
    verify_cpu_seconds: float = 0.
    verified_bytes: int = 0
    row_wall_seconds: float = 0.
    row_cpu_seconds: float = 0.
    read_wall_seconds: float = 0.
    read_cpu_seconds: float = 0.
    read_bytes: int = 0

    def add_verification(self, *, wall_s: float, cpu_s: float, size_bytes: int) -> None:
        """Add one hashed file."""
        self.verify_wall_seconds += wall_s
        self.verify_cpu_seconds += cpu_s
        self.verified_bytes += size_bytes

    def add_row_read(self, *, wall_s: float, cpu_s: float, meter: _ReadMeter) -> None:
        """Add one full row read: its total times and what ``meter`` counted."""
        self.row_wall_seconds += wall_s
        self.row_cpu_seconds += cpu_s
        self.read_wall_seconds += meter.wall
        self.read_cpu_seconds += meter.cpu
        self.read_bytes += meter.bytes

    def as_dict(self) -> dict:
        """The counters as a plain dict (the ``io_statistics`` of the store)."""
        return asdict(self)


@dataclass
class FullRowRead:
    """A full row read from disk, with what the read cost (step 6).

    Attributes
    ----------
    row : SegmentPrimitive
    wall_s, cpu_s : float
        Wall and CPU seconds of the whole read (``np.load`` included).
    meter : _ReadMeter
        The time and the bytes spent in the file object.
    """
    row: SegmentPrimitive
    wall_s: float
    cpu_s: float
    meter: _ReadMeter


class TrackGe2RowStore:
    r"""The row files of an atlas: manifest, checksums, resident charge rows, a cache of full rows (step 6).

    Holds no physics. The charge rows (:math:`\omega = 0`) are read at once;
    a full row is read when a query needs it, and at most ``max_loaded_rows``
    stay in memory (least recently used first out). Every file is checked
    against its SHA-256 of the manifest, once per size and time stamp.

    Attributes
    ----------
    directory : Path
    manifest : dict
        ``manifest.json``: ``schema``, ``status``, ``metadata`` (the optics
        of :func:`track_ge2_optics_metadata`, ``radius_window_m``),
        ``omega_per_ns``, ``front_ns_per_m``, ``rows`` (``impact_m``,
        ``file``, ``charge_file``, ``normalization``, ``sha256``,
        ``charge_sha256``) and ``validation`` (``low_m``, ``high_m``,
        ``passed`` and the flags ``charge_passed``, ``front_passed``,
        ``backward_passed``).
    metadata : dict
    omega_per_ns : (W,) array
    impact_nodes_m : (R,) array
        :math:`\rho_r`, m.
    front_ns_per_m : float
        :math:`\phi`, ns/m; 0 turns the front shift off.
    max_loaded_rows : int
    charge_rows : list of SegmentPrimitive
        The charge rows, resident.
    full_row_loads : int
        Full rows read so far.
    row_io_log : list of dict
        One entry per full row read.

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     store = TrackGe2RowStore(write_example_atlas(directory))
    ...     row = store.row(0, charge_only=False)
    >>> store.full_row_loads, len(store.charge_rows), store.row(0, charge_only=False) is row
    (1, 5, True)
    """

    def __init__(self, directory: str | Path, *, max_loaded_rows: int = MIN_LOADED_ROWS,
                 require_complete: bool = True) -> None:
        r"""Open the files of an atlas; read and check the charge rows.

        Parameters
        ----------
        directory : str or Path
            With ``manifest.json``.
        max_loaded_rows : int
            Full rows kept in memory, at least :data:`MIN_LOADED_ROWS`.
        require_complete : bool
            Refuse a manifest whose ``status`` is not ``complete``.
        """
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / 'manifest.json').read_text())
        if self.manifest.get('schema') != MANIFEST_SCHEMA:
            raise ValueError('unsupported disk atlas')
        if require_complete and self.manifest.get('status') != 'complete':
            raise ValueError('atlas manifest is incomplete')
        self.metadata = self.manifest['metadata']
        self.omega_per_ns = np.asarray(self.manifest['omega_per_ns'], float)
        self.impact_nodes_m = np.asarray([item['impact_m'] for item in self.manifest['rows']], float)
        if (len(self.impact_nodes_m) < ROW_BRACKET or not np.isfinite(self.impact_nodes_m).all()
                or np.any(np.diff(self.impact_nodes_m) <= 0)):
            raise ValueError('atlas radial manifest is incomplete or unordered')
        self.front_ns_per_m = float(self.manifest['front_ns_per_m'])
        self.max_loaded_rows = int(max_loaded_rows)
        if self.max_loaded_rows < MIN_LOADED_ROWS:
            raise ValueError(f'max_loaded_rows must be at least ROW_BRACKET = {ROW_BRACKET} (one bracket of rows)')
        self._verified: dict[str, tuple[int, int]] = {}
        self._cache: OrderedDict[int, SegmentPrimitive] = OrderedDict()
        self._packed_charge: PackedChargeRows | None = None
        self.full_row_loads = 0
        self._io = RowIoStatistics()
        self.row_io_log: list[dict] = []
        self.charge_rows = [self._read_charge_row(item) for item in self.manifest['rows']]

    def row(self, index: int, *, charge_only: bool) -> SegmentPrimitive:
        """Row ``index``: the resident charge row, or a full row (read on demand, least recently used out)."""
        if charge_only:
            return self.charge_rows[index]
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        item = self.manifest['rows'][index]
        self._verify_file(item, 'file', 'sha256')
        while len(self._cache) >= self.max_loaded_rows:
            self._cache.popitem(last=False)
        read = self._read_full_row(item)
        self._io.add_row_read(wall_s=read.wall_s, cpu_s=read.cpu_s, meter=read.meter)
        self.row_io_log.append(dict(index=int(index), wall_seconds=read.wall_s, cpu_seconds=read.cpu_s,
                                    read_wall_seconds=read.meter.wall, read_cpu_seconds=read.meter.cpu,
                                    read_bytes=read.meter.bytes))
        self._cache[index] = read.row
        self.full_row_loads += 1
        return read.row

    def log_normalization(self, index: int) -> float:
        r""":math:`\ln N_r` of row ``index``."""
        return np.log(self.manifest['rows'][index]['normalization'])

    def log_normalizations(self, indices: range) -> np.ndarray:
        r""":math:`\ln N_r` of the rows ``indices``."""
        return np.log([self.manifest['rows'][k]['normalization'] for k in indices])

    @property
    def io_statistics(self) -> dict:
        """Times and bytes of hashing and reading so far (a snapshot of :class:`RowIoStatistics`)."""
        return self._io.as_dict()

    @property
    def packed_charge(self) -> PackedChargeRows:
        """The charge rows packed for :func:`charge_pairs`, made once (step 4)."""
        if self._packed_charge is None:
            self._packed_charge = self._pack_charge_rows()
        return self._packed_charge

    @property
    def resident_bytes(self) -> int:
        """Memory of the full rows in the cache, the charge rows and the packed charge rows."""
        return (sum(r.integrated_coefficients.nbytes + r.prefix.nbytes + r.edges_m.nbytes
                    for r in list(self._cache.values()) + self.charge_rows)
                + sum(a.nbytes for a in (self._packed_charge or ())))

    def _read_charge_row(self, item: dict) -> SegmentPrimitive:
        """The charge row of a manifest ``item`` (:math:`\\omega = 0`, real), after its checksum."""
        self._verify_file(item, 'charge_file', 'charge_sha256')
        with np.load(self.directory / item['charge_file'], allow_pickle=False) as data:
            return SegmentPrimitive(
                edges_m=data['edges_m'].copy(), integrated_coefficients=data['integrated_coefficients'].real.copy(),
                prefix=data['prefix'].real.copy(), omega_per_ns=np.zeros(MONOMIALS),
                clock_ns_per_m=float(self.metadata['clock_ns_per_m']))

    def _read_full_row(self, item: dict) -> FullRowRead:
        """Read the full row file of a manifest ``item``, timed."""
        wall, cpu = perf_counter(), process_time()
        with (self.directory / item['file']).open('rb') as stream:
            meter = _ReadMeter(stream)
            with np.load(meter, allow_pickle=False) as data:
                row = SegmentPrimitive(edges_m=data['edges_m'].copy(),
                                       integrated_coefficients=data['integrated_coefficients'].copy(),
                                       prefix=data['prefix'].copy(), omega_per_ns=np.tile(self.omega_per_ns, MONOMIALS),
                                       clock_ns_per_m=float(self.metadata['clock_ns_per_m']))
        return FullRowRead(row=row, wall_s=perf_counter() - wall, cpu_s=process_time() - cpu, meter=meter)

    def _verify_file(self, item: dict, file_key: str, hash_key: str) -> None:
        """Check one row file against its SHA-256 (once per size and time stamp)."""
        path = self.directory / item[file_key]
        expected = item.get(hash_key)
        if not expected:
            if self.manifest.get('status') == 'complete':
                raise ValueError('atlas row missing checksum')
            return
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        if self._verified.get(item[file_key]) == stamp:
            return
        wall, cpu = perf_counter(), process_time()
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            while chunk := stream.read(HASH_CHUNK_BYTES):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError('atlas row checksum mismatch: ' + item[file_key])
        self._verified[item[file_key]] = stamp
        self._io.add_verification(wall_s=perf_counter() - wall, cpu_s=process_time() - cpu,
                                  size_bytes=stat.st_size)

    def _pack_charge_rows(self) -> PackedChargeRows:
        """Concatenate the charge rows of all radii into the flat arrays of :class:`PackedChargeRows`."""
        rows = self.charge_rows
        edge_offsets = np.r_[0, np.cumsum([len(r.edges_m) for r in rows])].astype(np.int64)
        panel_offsets = np.r_[0, np.cumsum([len(r.edges_m) - 1 for r in rows])].astype(np.int64)
        degree = max(r.integrated_coefficients.shape[1] for r in rows)
        coefficients = np.zeros((panel_offsets[-1], degree, MONOMIALS))
        for i, row in enumerate(rows):
            coefficients[panel_offsets[i]:panel_offsets[i + 1], :row.integrated_coefficients.shape[1]] = \
                row.integrated_coefficients.real
        return PackedChargeRows(
            edge_offsets=edge_offsets, panel_offsets=panel_offsets,
            edges_m=np.concatenate([r.edges_m for r in rows]), coefficients=coefficients,
            prefix=np.concatenate([r.prefix.real for r in rows]),
            log_normalization=np.log([item['normalization'] for item in self.manifest['rows']]))


def _interval_flag(interval: dict, key: str) -> bool:
    """Flag ``key`` of a validated interval of the manifest; an atlas without the three flags has ``passed``."""
    return bool(interval.get(key, interval['passed']))


class DiskTrackGe2Atlas:
    r"""The order :math:`\ge 2` atlas of the data bundle on disk (steps 2-6).

    The physics (the bracket, the interpolation, the validity of a query)
    lives here; the files are in :attr:`store` (:class:`TrackGe2RowStore`).

    Attributes
    ----------
    store : TrackGe2RowStore
        Manifest, checksums, resident charge rows, cache of full rows.
    directory : Path
    manifest : dict
        ``manifest.json``, as in :class:`TrackGe2RowStore`.
    metadata : dict
    omega_per_ns : (W,) array
    impact_nodes_m : (R,) array
        :math:`\rho_r`, m.
    front_ns_per_m : float
        :math:`\phi`, ns/m; 0 turns the front shift off.
    require_validated : bool
        Refuse a query outside the validated intervals (step 5).
    charge_rows : list of SegmentPrimitive
        The charge rows, resident.
    full_row_loads : int
        Full rows read so far.
    io_statistics : dict
        Times and bytes of hashing and reading, the fields of
        :class:`RowIoStatistics` (a snapshot).
    row_io_log : list of dict
        One entry per full row read.
    """

    def __init__(self, directory: str | Path, *, max_loaded_rows: int = MIN_LOADED_ROWS,
                 require_complete: bool = True, require_validated: bool = True) -> None:
        r"""Open an atlas; read and check the charge rows (step 6).

        Parameters
        ----------
        directory : str or Path
            With ``manifest.json``.
        max_loaded_rows : int
            Full rows kept in memory, at least :data:`MIN_LOADED_ROWS`.
        require_complete : bool
            Refuse a manifest whose ``status`` is not ``complete``.
        require_validated : bool
            Refuse a query outside the validated intervals (step 5).
        """
        self.store = TrackGe2RowStore(directory, max_loaded_rows=max_loaded_rows, require_complete=require_complete)
        self.require_validated = bool(require_validated)
        self.directory = self.store.directory
        self.manifest = self.store.manifest
        self.metadata = self.store.metadata
        self.omega_per_ns = self.store.omega_per_ns
        self.impact_nodes_m = self.store.impact_nodes_m
        self.front_ns_per_m = self.store.front_ns_per_m
        self.max_loaded_rows = self.store.max_loaded_rows

    @property
    def charge_rows(self) -> list[SegmentPrimitive]:
        """The charge rows, resident (of :attr:`store`)."""
        return self.store.charge_rows

    @property
    def full_row_loads(self) -> int:
        """Full rows read so far (of :attr:`store`)."""
        return self.store.full_row_loads

    @property
    def row_io_log(self) -> list[dict]:
        """One entry per full row read (of :attr:`store`)."""
        return self.store.row_io_log

    @property
    def io_statistics(self) -> dict:
        """Times and bytes of hashing and reading so far, as a dict (of :attr:`store`)."""
        return self.store.io_statistics

    @property
    def packed_charge(self) -> PackedChargeRows:
        """The charge rows packed for :func:`charge_pairs`, made once (step 4)."""
        return self.store.packed_charge

    @property
    def resident_bytes(self) -> int:
        """Memory of the full rows in the cache, the charge rows and the packed charge rows."""
        return self.store.resident_bytes

    def validate_kernel(self, kernel: TransportKernel) -> bool:
        """Refuse a kernel with other optics (step 6).

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel

        Returns
        -------
        bool
            True; a kernel with other optics raises ``ValueError``.
        """
        if not track_ge2_optics_match(kernel, self.metadata):
            raise ValueError('atlas/kernel optics mismatch')
        return True

    # -- step 5: where the atlas answers

    def _validated_intervals(self) -> list[dict]:
        """The intervals :math:`[\\rho_r, \\rho_{r+1}]` the builder checked, with their flags."""
        return self.manifest.get('validation', [])

    def is_validated(self, impact_m: float, *, charge_only: bool = False) -> bool:
        r"""True when :math:`\rho` is a node or lies in an interval whose charge (or front) check passed (step 5).

        Parameters
        ----------
        impact_m : float
            :math:`\rho`, m.
        charge_only : bool
            Ask the charge flag; otherwise the front flag.

        Returns
        -------
        bool

        Example
        -------
        The example atlas is validated on the whole range of its nodes, 4 to 8 m:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
        >>> atlas.is_validated(5.5), atlas.is_validated(8.5)
        (True, False)
        """
        rho = float(impact_m)
        if not self.impact_nodes_m[0] <= rho <= self.impact_nodes_m[-1]:
            return False
        if np.any(self.impact_nodes_m == rho):
            return True
        flag = 'charge_passed' if charge_only else 'front_passed'
        return any(interval['low_m'] <= rho <= interval['high_m'] and _interval_flag(interval, flag)
                   for interval in self._validated_intervals())

    def query_supported(self, impact_m: float, u_start_m: float | np.ndarray, u_end_m: float | np.ndarray, *,
                        charge_only: bool = False) -> bool:
        r"""True when the atlas may answer this piece; otherwise the route computes it directly (step 5).

        A spectrum of a piece wholly past the OM (:math:`u_s \le 0`) between
        nodes also needs the backward flag.

        Parameters
        ----------
        impact_m : float
            :math:`\rho`, m.
        u_start_m, u_end_m : float or array
            :math:`u_s \ge u_e`, m. Only :math:`u_s` decides (the backward
            flag); ``u_end_m`` is accepted so that the arguments of a piece
            pass unchanged to every query of the atlas.
        charge_only : bool
            The charge alone.

        Returns
        -------
        bool
        """
        rho = float(impact_m)
        if not self.is_validated(rho, charge_only=charge_only):
            return False
        if charge_only or np.any(self.impact_nodes_m == rho) or np.all(np.asarray(u_start_m) > 0):
            return True
        return any(interval['low_m'] <= rho <= interval['high_m'] and _interval_flag(interval, 'backward_passed')
                   for interval in self._validated_intervals())

    def query_supported_many(self, impact_m: np.ndarray, u_start_m: np.ndarray, u_end_m: np.ndarray, *,
                             charge_only: bool = False) -> np.ndarray:
        """:meth:`query_supported` of N pieces (step 5).

        Parameters
        ----------
        impact_m, u_start_m, u_end_m : (N,) arrays
            As in :meth:`query_supported`.
        charge_only : bool

        Returns
        -------
        (N,) bool array
        """
        rho, start, _ = np.broadcast_arrays(*(np.asarray(v, float) for v in (impact_m, u_start_m, u_end_m)))
        inside = (self.impact_nodes_m[0] <= rho) & (rho <= self.impact_nodes_m[-1])
        node = np.isin(rho, self.impact_nodes_m)

        def covered(key: str) -> np.ndarray:
            """Pieces inside an interval whose flag ``key`` holds."""
            good = np.zeros(rho.shape, bool)
            for interval in self._validated_intervals():
                if _interval_flag(interval, key):
                    good |= (interval['low_m'] <= rho) & (rho <= interval['high_m'])
            return good

        valid = inside & (node | covered('charge_passed' if charge_only else 'front_passed'))
        if charge_only:
            return valid
        return valid & (node | (start > 0) | covered('backward_passed'))

    # -- steps 3-4: the queries

    def _check_spectrum_query(self, rho: float, look: np.ndarray, u_start: np.ndarray, u_end: np.ndarray, *,
                              charge_only: bool, alignment: str) -> None:
        """Refuse a piece the atlas cannot answer: outside the nodes, a look that is not unit, a failed
        validation (step 5), an unknown alignment, or :math:`u_s < u_e`."""
        if not self.impact_nodes_m[0] <= rho <= self.impact_nodes_m[-1]:
            raise ValueError('impact outside atlas; direct fallback required')
        if look.shape != (3,) or not np.isclose(np.linalg.norm(look), 1.):
            raise ValueError('look must be unit')
        if self.require_validated and not self.query_supported(rho, u_start, u_end, charge_only=charge_only):
            raise ValueError('impact/endpoint region failed validation; direct fallback required')
        if alignment not in ALIGNMENTS:
            raise ValueError('unknown alignment')
        if np.any(np.asarray(u_start, float) < np.asarray(u_end, float)):
            raise ValueError('reversed endpoints')

    def _check_many_queries(self, rho: np.ndarray, looks: np.ndarray, start: np.ndarray, end: np.ndarray, *,
                            charge_only: bool, alignment: str) -> None:
        """:meth:`_check_spectrum_query` of arrays of pieces: one unit look per piece, a known alignment,
        :math:`\\rho` inside the nodes, finite :math:`u_s \\ge u_e`, validated intervals."""
        if looks.shape != rho.shape + (3,) or not np.allclose(np.linalg.norm(looks, axis=-1), 1.):
            raise ValueError('one unit look per pair required')
        if alignment not in ALIGNMENTS:
            raise ValueError('unknown alignment')
        if (not np.isfinite(rho).all() or np.any(rho < self.impact_nodes_m[0])
                or np.any(rho > self.impact_nodes_m[-1])):
            raise ValueError('impact outside atlas; direct fallback required')
        if not np.isfinite(start).all() or not np.isfinite(end).all():
            raise ValueError('invalid endpoints')
        if np.any(start < end):
            raise ValueError('reversed endpoints')
        if self.require_validated and not self.query_supported_many(rho, start, end, charge_only=charge_only).all():
            raise ValueError('impact/endpoint region failed validation; direct fallback required')

    @staticmethod
    def _look_sum(primitive: np.ndarray, angular: np.ndarray, *, shape: tuple, omega_count: int) -> np.ndarray:
        r""":math:`\sum_m f_m \tilde P^m_r(u)` from the ten monomials of a row at the points ``primitive``."""
        return np.einsum('...af,a->...f', primitive.reshape(shape + (MONOMIALS, omega_count)), angular)

    def _front_phase(self, u: np.ndarray, *, rho: float, node: float, scale: float,
                     row: SegmentPrimitive, omega: np.ndarray) -> np.ndarray:
        r""":math:`e^{i\omega\Delta_r(u)}`, :math:`\Delta_r(u) = T(u; \rho) - T(u\sigma_r; \rho_r)` (step 3).

        The target :math:`T(u; \rho)` is clamped to the window :math:`|u| \le \sqrt{r_{max}^2 - \rho^2}`
        (the light beyond it is not computed), the native :math:`T(u\sigma_r; \rho_r)` to the edges of the row.
        """
        clock = float(self.metadata['clock_ns_per_m'])
        reach = np.sqrt(max(0., float(self.metadata['radius_window_m'][1]) ** 2 - rho * rho))
        target = front_time(u, radius_m=rho, low_m=-reach, high_m=reach, clock_ns_per_m=clock,
                            front_ns_per_m=self.front_ns_per_m)
        native = front_time(u * scale, radius_m=node, low_m=row.edges_m[0], high_m=row.edges_m[-1],
                            clock_ns_per_m=clock, front_ns_per_m=self.front_ns_per_m)
        return np.exp(1j * (target - native)[..., None] * omega)

    def _row_at_end(self, u: np.ndarray, *, row: SegmentPrimitive, angular: np.ndarray, omega: np.ndarray,
                    rho: float, node: float, scale: float, shift_front: bool) -> np.ndarray:
        r""":math:`\sum_m f_m \tilde P^m_r(u\sigma_r)\, e^{i\omega\Delta_r(u)}` of one row at one end ``u`` (step 3)."""
        value = self._look_sum(row.primitive(u * scale), angular, shape=u.shape, omega_count=len(omega))
        if shift_front:
            value *= self._front_phase(u, rho=rho, node=node, scale=scale, row=row, omega=omega)
        return value

    def _segment(self, rho: float, look: np.ndarray, u_start: np.ndarray, u_end: np.ndarray, *,
                 charge_only: bool, alignment: str = 'scaled') -> np.ndarray:
        r"""The interpolated row difference of a piece, without :math:`c_0'` and :math:`t_c` (steps 2-4).

        .. math::
            \exp\Big(\sum_r L_r \ln N_r\Big) \sum_r L_r \sum_m f_m \Big[
            \tilde P^m_r(u_s\sigma_r) e^{i\omega\Delta_r(u_s)}
            - \tilde P^m_r(u_e\sigma_r) e^{i\omega\Delta_r(u_e)}\Big],

        with :math:`\sigma_r = 1` for ``alignment="front"`` and ``"raw"``, and
        :math:`\Delta_r = 0` for ``"raw"``, for the charge (:math:`\omega = 0`)
        and when the atlas has no front shift.
        """
        rho = float(rho)
        look = np.asarray(look, float)
        self._check_spectrum_query(rho, look, u_start, u_end, charge_only=charge_only, alignment=alignment)
        start, end = np.broadcast_arrays(np.asarray(u_start, float), np.asarray(u_end, float))
        shift_front = alignment != 'raw' and not charge_only and self.front_ns_per_m > 0
        omega = np.array([0.]) if charge_only else self.omega_per_ns
        angular = look_polynomials(look)
        # step 2: three rows and L_r
        bracket = row_bracket(self.impact_nodes_m, rho)
        result = np.zeros(start.shape + (len(omega),), complex)
        log_normalization = 0.
        for index, node, weight in zip(bracket.rows, bracket.nodes_m, bracket.weights):
            row = self.store.row(int(index), charge_only=charge_only)
            scale = node / rho if alignment == 'scaled' else 1.
            # step 3: the row at both ends
            at_end = dict(row=row, angular=angular, omega=omega, rho=rho, node=node, scale=scale,
                          shift_front=shift_front)
            result += weight * (self._row_at_end(start, **at_end) - self._row_at_end(end, **at_end))
            log_normalization += weight * self.store.log_normalization(int(index))
        return result * np.exp(log_normalization)

    def segment(self, impact_m: float, look: np.ndarray, u_start_m: float | np.ndarray,
                u_end_m: float | np.ndarray, *, alignment: str = 'scaled', closest_time_ns: float | np.ndarray = 0.,
                coefficient0_per_m: float | np.ndarray = 1.) -> np.ndarray:
        r"""Spectrum :math:`S(\omega)` of a piece (step 3); the reference of :meth:`segment_many`.

        Parameters
        ----------
        impact_m : float
            :math:`\rho`, m, inside the nodes.
        look : (3,) array
            Unit :math:`\hat n`.
        u_start_m, u_end_m : float or array
            :math:`u_s \ge u_e`, m; clamped to the radial window, and
            the light of the part beyond the radial window is not computed.
        alignment : str
            ``"scaled"`` (:math:`\sigma_r` and the front shift), ``"front"``
            (the front shift only) or ``"raw"``.
        closest_time_ns : float or array
            :math:`t_c`, ns.
        coefficient0_per_m : float or array
            :math:`c_0'`: the yield per metre of the piece, :math:`c_0/L`; in
            pe divided by the unit of :math:`N_r` (see the Notation).

        Returns
        -------
        (..., W) complex array
            :math:`S(\omega)`, pe.

        Example
        -------
        For the example atlas the charge is :math:`(u_s - u_e)\, h(\hat n)`; at
        :math:`\hat n = \hat z` :math:`h = 1 + 3 + 6 + 10 = 20`, so
        :math:`5 \times 20 = 100` at :math:`\omega = 0`. The scale :math:`\sigma_r`
        does not change it: the charge is
        :math:`(u_s - u_e)\, h \sum_r L_r \rho_r/\rho`, and
        :math:`\sum_r L_r \rho_r = \rho` because three-point Lagrange
        interpolation is exact for the linear function :math:`\rho_r`.

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
        ...     spectrum = atlas.segment(5.0, np.array([0.0, 0.0, 1.0]), 3.0, -2.0)
        >>> spectrum.shape, round(float(spectrum[0].real), 6)
        ((2,), 100.0)
        """
        value = self._segment(impact_m, look, u_start_m, u_end_m, charge_only=False, alignment=alignment)
        return (value * np.asarray(coefficient0_per_m)[..., None]
                * np.exp(1j * np.asarray(closest_time_ns)[..., None] * self.omega_per_ns))

    def segment_charge(self, impact_m: float, look: np.ndarray, u_start_m: float | np.ndarray,
                       u_end_m: float | np.ndarray, *, alignment: str = 'scaled',
                       coefficient0_per_m: float | np.ndarray = 1., closest_time_ns: float = 0.) -> float | np.ndarray:
        r"""All-time charge of a piece from the charge rows (step 4); the reference of :meth:`segment_charge_many`.

        Parameters
        ----------
        impact_m, look, u_start_m, u_end_m, alignment, coefficient0_per_m
            As in :meth:`segment`; the light of the part beyond the radial window is not computed.
        closest_time_ns : float
            Not used: the charge has no time. Accepted so that the arguments
            of :meth:`segment` pass unchanged.

        Returns
        -------
        float or array
            Charge, pe.

        Example
        -------
        :math:`(u_s - u_e)\, h = 5 \times 20 = 100` as in :meth:`segment`, and no
        full row is read:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
        ...     charge = atlas.segment_charge(5.0, np.array([0.0, 0.0, 1.0]), 3.0, -2.0)
        ...     loads = atlas.full_row_loads
        >>> round(float(charge), 6), loads
        (100.0, 0)
        """
        return (self._segment(impact_m, look, u_start_m, u_end_m, charge_only=True, alignment=alignment)[..., 0].real
                * np.asarray(coefficient0_per_m))

    def segment_many(self, impact_m: np.ndarray, look: np.ndarray, u_start_m: np.ndarray, u_end_m: np.ndarray, *,
                     closest_time_ns: float | np.ndarray = 0., coefficient0_per_m: float | np.ndarray = 1.,
                     alignment: str = 'scaled') -> np.ndarray:
        r""":meth:`segment` of N pieces, one compiled call per bracket of rows (step 3).

        Parameters
        ----------
        impact_m : (N,) array
            :math:`\rho`, m.
        look : (N, 3) array
            Unit looks.
        u_start_m, u_end_m, closest_time_ns, coefficient0_per_m : (N,) arrays or floats
            As in :meth:`segment`; the light of the part beyond the radial window is not computed.
        alignment : str
            ``"scaled"``, ``"front"`` or ``"raw"``, as in :meth:`segment`.

        Returns
        -------
        (N, W) complex array
            :math:`S(\omega)`, pe.

        Example
        -------
        At :math:`\omega = 0` the spectrum is the charge :math:`(u_s - u_e)\, h(\hat n)`.
        For :math:`\hat n = \hat z` it is :math:`5 \times 20 = 100`. For
        :math:`\hat n = (0.6, 0, 0.8)` the monomials
        :math:`1, x, z, x^2, xz, z^2, x^3, x^2 z, x z^2, z^3` are
        :math:`1, 0.6, 0.8, 0.36, 0.48, 0.64, 0.216, 0.288, 0.384, 0.512`, and
        :math:`h = \sum_m (m + 1) f_m = 24.672`, so the second piece, of length
        :math:`1 - (-1) = 2`, has :math:`2 \times 24.672 = 49.344`:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
        ...     spectra = atlas.segment_many(np.array([5.0, 6.5]), np.array([[0.0, 0.0, 1.0], [0.6, 0.0, 0.8]]),
        ...                                  np.array([3.0, 1.0]), np.array([-2.0, -1.0]))
        >>> spectra.shape, spectra[:, 0].real.round(6).tolist()
        ((2, 2), [100.0, 49.344])
        """
        from ._atlas_batch_numba import ge2_bracket
        rho = np.ascontiguousarray(impact_m, float)
        if rho.ndim != 1:
            raise ValueError('one unit look per pair required')
        count = len(rho)
        looks = np.ascontiguousarray(look, float)
        start, end, closest, density = (np.ascontiguousarray(np.broadcast_to(np.asarray(v, float), (count,)))
                                        for v in (u_start_m, u_end_m, closest_time_ns, coefficient0_per_m))
        self._check_many_queries(rho, looks, start, end, charge_only=False, alignment=alignment)
        out = np.zeros((count, len(self.omega_per_ns)), complex)
        first_rows = bracket_start(self.impact_nodes_m, rho)
        clock_ns_per_m = float(self.metadata['clock_ns_per_m'])
        # r_max of the window; the light of points beyond it is not computed
        radius_window_max_m = float(self.metadata['radius_window_m'][1])
        align_front = alignment != 'raw' and self.front_ns_per_m > 0
        # one bracket of three rows at a time
        for first in np.unique(first_rows):
            pairs = np.flatnonzero(first_rows == first)
            index = range(int(first), int(first) + ROW_BRACKET)
            part = np.zeros((len(pairs), len(self.omega_per_ns)), complex)
            ge2_bracket(rho=rho[pairs], look=looks[pairs], a=start[pairs], b=end[pairs], closest=closest[pairs],
                        density=density[pairs], nodes=np.ascontiguousarray(self.impact_nodes_m[list(index)]),
                        log_norms=self.store.log_normalizations(index),
                        omega=np.ascontiguousarray(self.omega_per_ns, float),
                        **self._kernel_rows([self.store.row(k, charge_only=False) for k in index]),
                        scaled=alignment == 'scaled', align_front=align_front, clock=clock_ns_per_m,
                        front=float(self.front_ns_per_m), radius_high=radius_window_max_m, out=part)
            out[pairs] = part
        return out

    @staticmethod
    def _kernel_rows(rows: list[SegmentPrimitive]) -> dict[str, np.ndarray]:
        """The edges, Legendre coefficients and prefixes of three rows, as the keyword arguments
        ``edges0, coefficients0, prefix0, edges1, ...`` of :func:`lighthit.muon._atlas_batch_numba.ge2_bracket`."""
        arguments = {}
        for k, row in enumerate(rows):
            arguments[f'edges{k}'] = np.ascontiguousarray(row.edges_m, float)
            arguments[f'coefficients{k}'] = np.ascontiguousarray(row.integrated_coefficients, complex)
            arguments[f'prefix{k}'] = np.ascontiguousarray(row.prefix, complex)
        return arguments

    def segment_charge_many(self, impact_m: np.ndarray, look: np.ndarray, u_start_m: np.ndarray,
                            u_end_m: np.ndarray, *, coefficient0_per_m: float | np.ndarray = 1.,
                            alignment: str = 'scaled') -> np.ndarray:
        r""":meth:`segment_charge` of N pieces in :func:`charge_pairs`, no full row read (step 4).

        Parameters
        ----------
        impact_m, u_start_m, u_end_m, coefficient0_per_m : arrays
            Broadcast together, as in :meth:`segment_charge`; the light of the part beyond the radial window is not computed.
        look : (..., 3) array
            One unit look per piece.
        alignment : str
            ``"scaled"`` only.

        Returns
        -------
        array
            Charges, pe.

        Example
        -------
        Two pieces at :math:`\hat n = \hat z`, each :math:`5 \times 20 = 100` pe as in :meth:`segment`:

        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
        ...     charges = atlas.segment_charge_many(np.array([5.0, 6.5]), np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
        ...                                         np.array([3.0, 3.0]), np.array([-2.0, -2.0]))
        >>> charges.round(6).tolist()
        [100.0, 100.0]
        """
        if alignment != 'scaled':
            raise ValueError('segment_charge_many supports only alignment="scaled"')
        rho, start, end, density = np.broadcast_arrays(np.asarray(impact_m, float), np.asarray(u_start_m, float),
                                                       np.asarray(u_end_m, float),
                                                       np.asarray(coefficient0_per_m, float))
        looks = np.asarray(look, float)
        self._check_many_queries(rho, looks, start, end, charge_only=True, alignment=alignment)
        result = charge_pairs(rho=rho.ravel().copy(), looks=looks.reshape(-1, 3), u_start_m=start.ravel().copy(),
                              u_end_m=end.ravel().copy(), coefficient0_per_m=density.ravel().copy(),
                              nodes=self.impact_nodes_m, rows=self.packed_charge)
        return result.reshape(rho.shape)


# called twice per row and pair inside charge_pairs; timed there.
@njit(cache=True)
def _charge_prefix_at(u: float, angular: np.ndarray, row: int, rows: PackedChargeRows) -> float:
    r""":math:`\sum_m f_m \tilde P^m_r(u)` at :math:`\omega = 0` from the packed rows, :math:`u` clamped (step 4)."""
    edge_offsets = rows.edge_offsets
    edges = rows.edges_m
    coefficients = rows.coefficients
    prefix = rows.prefix
    start = edge_offsets[row]
    stop = edge_offsets[row + 1]
    u = min(max(u, edges[start]), edges[stop - 1])
    local = min(max(np.searchsorted(edges[start:stop], u, side='right') - 1, 0), stop - start - 2)
    panel = rows.panel_offsets[row] + local
    edge = start + local
    xi = 2 * (u - edges[edge]) / (edges[edge + 1] - edges[edge]) - 1
    total = 0.
    for m in range(MONOMIALS):
        # value = sum_n c_n P_n(xi) with the recurrence n P_n = (2n - 1) xi P_{n-1} - (n - 1) P_{n-2}
        legendre_before_previous = 1.
        legendre_previous = xi
        value = coefficients[panel, 0, m]
        if coefficients.shape[1] > 1:
            value += coefficients[panel, 1, m] * xi
        for n in range(2, coefficients.shape[1]):
            legendre_n = ((2 * n - 1) * xi * legendre_previous - (n - 1) * legendre_before_previous) / n
            value += coefficients[panel, n, m] * legendre_n
            legendre_before_previous = legendre_previous
            legendre_previous = legendre_n
        total += angular[m] * (prefix[edge, m] + value)
    return total


# 4.9 ms for 2,000 pairs of the bundle atlas at 10-12 m (one thread, 2026-12-12, loaded machine):
# `NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py`.
@njit(cache=True)
def charge_pairs(rho: np.ndarray, looks: np.ndarray, u_start_m: np.ndarray, u_end_m: np.ndarray,
                 coefficient0_per_m: np.ndarray, nodes: np.ndarray, rows: PackedChargeRows) -> np.ndarray:
    r"""All-time charge of N pieces from packed charge rows (step 4, compiled).

    .. math::
        q_p = c_0'\exp\Big(\sum_r L_r\ln N_r\Big)\sum_r L_r \sum_m f_m(\hat n_p)
            \big[\tilde P^m_r(u_{s,p}\sigma_r) - \tilde P^m_r(u_{e,p}\sigma_r)\big],

    three rows around :math:`\rho_p`, :math:`\sigma_r = \rho_r/\rho_p`.

    Notes
    -----
    A compiled copy of :func:`row_bracket` (the bracket and :math:`L_r`),
    :func:`~lighthit.muon.track_ge2_primitive.look_polynomials` (the ten
    monomials :math:`f_m`: 1, x, z, x^2, xz, z^2, x^3, x^2 z, x z^2, z^3) and
    the primitive of :meth:`DiskTrackGe2Atlas.segment_charge`; the reference
    is :meth:`DiskTrackGe2Atlas.segment_charge`, against which
    ``tests/test_track_ge2_disk_atlas.py`` compares it.

    Parameters
    ----------
    rho, u_start_m, u_end_m, coefficient0_per_m : (N,) arrays
        :math:`\rho` (m), :math:`u_s \ge u_e` (m), :math:`c_0'` (the yield
        per metre of the piece, as in :meth:`DiskTrackGe2Atlas.segment`).
    looks : (N, 3) array
        Unit looks.
    nodes : (R,) array
        :math:`\rho_r`, m.
    rows : PackedChargeRows
        The charge rows of the nodes.

    Returns
    -------
    (N,) array
        Charges, pe.

    Example
    -------
    The example atlas has the response :math:`h(\hat n) = \sum_m (m + 1) f_m(\hat n)`
    at every point. At :math:`\hat n = \hat z` the monomials 1, z, z^2, z^3 are 1
    and the others 0, so :math:`h = 1 + 3 + 6 + 10 = 20` and the piece
    :math:`[-2, 3]` m has the charge :math:`5 \times 20 = 100` pe at every
    :math:`\rho`:

    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
    ...     charge = charge_pairs(rho=np.array([5.0]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...                           u_start_m=np.array([3.0]), u_end_m=np.array([-2.0]),
    ...                           coefficient0_per_m=np.array([1.0]),
    ...                           nodes=atlas.impact_nodes_m, rows=atlas.packed_charge)
    >>> round(float(charge[0]), 6)
    100.0
    """
    output = np.zeros(len(rho))
    for pair in range(len(rho)):
        radius = rho[pair]
        x = looks[pair, 0]
        z = looks[pair, 2]
        # the order of look_polynomials: 1, x, z, x^2, xz, z^2, x^3, x^2 z, x z^2, z^3
        angular = np.array([1., x, z, x * x, x * z, z * z, x * x * x, x * x * z, x * z * z, z * z * z])
        begin = min(max(np.searchsorted(nodes, radius) - 1, 0), max(0, len(nodes) - ROW_BRACKET))
        count = min(ROW_BRACKET, len(nodes) - begin)
        value = 0.
        scale_log = 0.
        for position in range(count):
            row = begin + position
            node = nodes[row]
            # Lagrange weight L_r
            weight = 1.
            for other in range(count):
                if other != position:
                    weight *= (radius - nodes[begin + other]) / (node - nodes[begin + other])
            scale = node / radius
            difference = (_charge_prefix_at(u=u_start_m[pair] * scale, angular=angular, row=row, rows=rows)
                          - _charge_prefix_at(u=u_end_m[pair] * scale, angular=angular, row=row, rows=rows))
            value += weight * difference
            scale_log += weight * rows.log_normalization[row]
        output[pair] = value * np.exp(scale_log) * coefficient0_per_m[pair]
    return output


def row_normalization(row: SegmentPrimitive) -> float:
    r""":math:`N_r` of a row (step 1): the whole-row charge averaged over the looks.

    .. math::
        N_r = \tilde Q^{1}_r + \frac{\tilde Q^{n_x^2}_r + \tilde Q^{n_z^2}_r}{3},
        \qquad \tilde Q^m_r = \operatorname{Re}\Pi^m_K(\omega = 0);

    when it is not positive, the Euclidean norm of the ten :math:`\tilde Q^m_r`
    (as ``tools/tables/build_track_ge2_atlas.py`` does).

    Notes
    -----
    The look average of the charge of a physical response is positive. The
    average is not positive only for a row that rounding or a sign-changing
    approximation dominates. Any positive :math:`N_r` gives the same
    spectrum at a node, because the row is divided by :math:`N_r` and the
    factor :math:`\exp(\sum_r L_r \ln N_r)` multiplies it back; the norm
    is positive and of the size of the charges, so :math:`\ln N_r` of step 3
    stays finite and the logarithmic interpolation between nodes stays
    smooth. A row whose norm is not positive and finite is refused with
    ``ValueError``.

    Parameters
    ----------
    row : SegmentPrimitive
        A row of :func:`~lighthit.muon.track_ge2_primitive.build_track_ge2_orientation_row`
        whose first frequency is 0.

    Returns
    -------
    float
        :math:`N_r`.

    Example
    -------
    >>> from lighthit.muon.track_ge2_primitive import build_track_ge2_orientation_row, orientation_basis_looks
    >>> constant = lambda u: np.ones((10, len(u), 1))
    >>> row = build_track_ge2_orientation_row(constant, np.array([0.0, 3.0]), np.array([0.0]))
    >>> round(row_normalization(row), 12)
    3.0
    """
    charge = row.prefix[-1].reshape(MONOMIALS, -1)[:, 0].real
    normalization = float(charge[0] + (charge[3] + charge[5]) / 3)
    if normalization <= 0:
        normalization = float(np.linalg.norm(charge))
    if not np.isfinite(normalization) or normalization <= 0:
        raise ValueError('invalid row normalization')
    return normalization


def write_disk_atlas(directory: str | Path, rows: list[SegmentPrimitive], *, impact_nodes_m: np.ndarray,
                     omega_per_ns: np.ndarray, metadata: dict, front_ns_per_m: float) -> Path:
    r"""Write rows as a disk atlas, every interval marked validated (for examples, tests and the notebook).

    Each row is divided by its :func:`row_normalization` and written with its
    charge row and both SHA-256; the manifest marks the whole range as
    passed, so the caller is responsible for checking the interpolation
    (``tools/tables/build_track_ge2_atlas.py`` builds and checks the atlas of
    the data bundle).

    Parameters
    ----------
    directory : str or Path
        Written into; created if missing.
    rows : list of SegmentPrimitive
        One row per node, of
        :func:`~lighthit.muon.track_ge2_primitive.build_track_ge2_orientation_row`.
    impact_nodes_m : (R,) array
        :math:`\rho_r`, increasing, m.
    omega_per_ns : (W,) array
        :math:`\omega`, starting at 0, rad/ns.
    metadata : dict
        With ``clock_ns_per_m`` and ``radius_window_m``.
    front_ns_per_m : float
        :math:`\phi`, ns/m; 0 turns the front shift off.

    Returns
    -------
    Path
        ``directory``.

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     names = sorted(p.name for p in write_example_atlas(directory).iterdir())
    >>> names[:3]
    ['charge0.npz', 'charge1.npz', 'charge2.npz']
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    omega = np.asarray(omega_per_ns, float)
    items = []
    for i, (rho, row) in enumerate(zip(impact_nodes_m, rows)):
        normalization = row_normalization(row)
        panels = len(row.edges_m) - 1
        coefficients = row.integrated_coefficients / normalization
        prefix = row.prefix / normalization
        np.savez(directory / f'full{i}.npz', edges_m=row.edges_m, integrated_coefficients=coefficients, prefix=prefix)
        np.savez(directory / f'charge{i}.npz', edges_m=row.edges_m,
                 integrated_coefficients=coefficients.reshape(panels, -1, MONOMIALS, len(omega))[..., 0].real.copy(),
                 prefix=prefix.reshape(panels + 1, MONOMIALS, len(omega))[..., 0].real.copy())
        items.append(dict(impact_m=float(rho), file=f'full{i}.npz', charge_file=f'charge{i}.npz',
                          normalization=normalization,
                          sha256=hashlib.sha256((directory / f'full{i}.npz').read_bytes()).hexdigest(),
                          charge_sha256=hashlib.sha256((directory / f'charge{i}.npz').read_bytes()).hexdigest()))
    manifest = dict(schema=MANIFEST_SCHEMA, status='complete',
                    validation=[dict(low_m=float(impact_nodes_m[0]), high_m=float(impact_nodes_m[-1]), passed=True)],
                    metadata=metadata, omega_per_ns=omega.tolist(), front_ns_per_m=float(front_ns_per_m), rows=items)
    (directory / 'manifest.json').write_text(json.dumps(manifest))
    return directory


def write_example_atlas(directory: str | Path, *, radii_m: tuple = (4.0, 5.0, 6.0, 7.0, 8.0),
                        omega_per_ns: tuple = (0.0, 0.1)) -> Path:
    r"""A small atlas whose rows are known in closed form (for examples and tests).

    Every row is the response :math:`h(\hat n) = \sum_m (m + 1) f_m(\hat n)` at every
    point and frequency, on edges from -10 to 10 m: a piece
    :math:`[u_e, u_s]` inside the edges at the look :math:`\hat n` has the
    charge :math:`(u_s - u_e)\, h(\hat n)` at every :math:`\rho`. At
    :math:`\omega > 0` the emission phase :math:`e^{i\omega u/c}` of the clock
    :math:`1/c` makes the spectrum complex; only :math:`\omega = 0` has this
    closed form. At :math:`\hat n = \hat z`, :math:`h = 1 + 3 + 6 + 10 = 20`.
    The radii, frequencies, edges and the window :math:`[3, 12]` m are
    example values.

    Parameters
    ----------
    directory : str or Path
        Written into; created if missing.
    radii_m : tuple
        :math:`\rho_r`, m.
    omega_per_ns : tuple
        :math:`\omega`, starting at 0, rad/ns.

    Returns
    -------
    Path
        ``directory``, as :func:`write_disk_atlas` writes it.

    Example
    -------
    >>> import tempfile
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     atlas = DiskTrackGe2Atlas(write_example_atlas(directory))
    >>> atlas.impact_nodes_m.tolist()
    [4.0, 5.0, 6.0, 7.0, 8.0]
    """
    from .track_ge2_primitive import build_track_ge2_orientation_row, orientation_basis_looks
    omega = np.asarray(omega_per_ns, float)
    angular = look_polynomials(orientation_basis_looks()) @ np.arange(1, MONOMIALS + 1)

    def evaluate(u):
        """The same response at every point and frequency."""
        return np.broadcast_to(angular[:, None, None], (MONOMIALS, len(u), len(omega))).astype(complex)

    edges = np.linspace(-10, 10, 21)
    rows = [build_track_ge2_orientation_row(evaluate, edges, omega) for _ in radii_m]
    return write_disk_atlas(directory, rows, impact_nodes_m=np.asarray(radii_m, float), omega_per_ns=omega,
                            metadata=dict(clock_ns_per_m=1 / C_VACUUM_M_PER_NS, radius_window_m=[3.0, 12.0]),
                            front_ns_per_m=0.)
