r"""The order :math:`\ge 2` kernel store: the radial splines of the directional tables, prepared once for every wavelength.

Why
---
The order :math:`\ge 2` response of a source point (:mod:`lighthit.basis_response`)
reads the directional kernel of every wavelength node through its radial
spline (:class:`lighthit._directional_numba.PreparedDirectionalKernel`).
:meth:`PreparedDirectionalKernel.from_cache` fits that spline over the whole
table, for both scattered orders (1 and :math:`\ge 2`), every time it is
called. The store fits it once per kernel, keeps only the order
:math:`\ge 2` part stacked over the wavelengths, the *bundle*, and serves it
to every later event. Saved to disk, the bundle is memory-mapped: the shower
and muon routes open it without fitting anything (the pack of the data
bundle, ``ge2-pack``, docs/computation.md "Tables").

Notation
--------
=================================  ==============================  =========================
symbol                             name in the code                unit
=================================  ==============================  =========================
:math:`b`                          wavelength node, ``band``       1
:math:`j`                          radial interval                 1
:math:`\ell`                       source degree, :math:`\le L_s`  1
:math:`P = (\lambda, |\nu|)`       pair of the coupling table,     1
                                   ``pair_lambda``, ``pair_mu``
:math:`q`                          power of the cubic, highest     1
                                   first
:math:`w`                          frequency, ``omega[w]``         rad/ns
:math:`c^{(q)}_{b,j\ell P w}`      ``coefficients[b, j, l, P, q,   1
                                   w]``
:math:`\ln r_j`                    ``log_r[j]``                    :math:`\ln` (m)
:math:`\mu_{a,b}`                  ``absorption[b]``               1/m
:math:`v_b`                        ``speed[b]``                    m/ns
:math:`\phi_b`                     phase factor, ``phase``         1
=================================  ==============================  =========================

The spline of interval :math:`j` is, with :math:`\tau = \ln r - \ln r_j`,

.. math::
    \frac{t_{b,\ell P}(r, \omega_w)\, \phi_b(r, \omega_w)}{s_b(r)}
        = \sum_{q=0}^{3} c^{(q)}_{b,j\ell P w}\, \tau^{3-q}, \qquad
    s_b(r) = \frac{e^{-\mu_{a,b} r}}{4\pi r^2},

where :math:`t_{b,\ell P}` is the order :math:`\ge 2` table of
:class:`lighthit.directional.DirectionalCache` and :math:`\phi_b` removes the
flight phase: :math:`\phi_b = e^{-i\omega_w r/v_b}` for tables with
``radial_phase="flight"``, :math:`\phi_b = 1` otherwise. At a grid node,
:math:`\tau = 0`, the spline is

.. math::
    c^{(3)}_{b,j\ell P w}
        = \frac{t_{b,\ell P}(r_j, \omega_w)\, \phi_b(r_j, \omega_w)}{s_b(r_j)},

the table multiplied by :math:`\phi_b` and divided by the point-source
attenuation :math:`s_b(r_j)`.

Method
------
A *bundle* is a dictionary (the routes of :mod:`lighthit.basis_response`,
:mod:`lighthit.band_fold` and :mod:`lighthit.basis_screen` read it by these
names; the type alias :data:`Ge2Bundle` names it in the signatures):

* ``coefficients``: :math:`c`, shape :math:`(B, J, L_s + 1, P, 4, W)`,
  ``complex64`` by default (:data:`DEFAULT_DTYPE`), read-only;
* ``omega`` :math:`(W,)`, ``log_r`` :math:`(J + 1,)`, ``absorption`` and
  ``speed`` :math:`(B,)`; ``degree``, ``acceptance_degree``, ``pair_lambda``,
  ``pair_mu`` and ``phase`` as in :class:`PreparedDirectionalKernel`
  (``omega`` is ``omega_per_ns``, ``absorption`` is ``absorption_per_m``,
  ``speed`` is ``speed_m_per_ns``, ``phase`` is ``radial_phase`` there);
* ``receiver_contract`` and ``kernel_keys``: the receiver boundary and the
  names of the directional tables it was made from;
* ``_norm_cache``: empty at first; :func:`lighthit.basis_screen.radial_norm_bound`
  owns it and fills it with the norms it computes for the bundle (it is not
  saved to disk).

Its key (:meth:`Ge2KernelStore.key`) is a :class:`Ge2BundleKey`: the names of
the directional tables of the kernel's wavelength nodes, the source degree
:math:`L_s` and the frequency indices of the kernel's grid
(:func:`frequency_indices`). :meth:`Ge2KernelStore.bundle`:

1. **Equivalent names** (:meth:`Ge2KernelStore.adopt_equivalent_names`):
   bundles stored under another accepted name of the same tables (the last
   digit of a name derived from floats depends on the platform) are moved to
   the current key.
2. **Stored bundle**: a bundle of the key is returned as it is, after its
   receiver boundary is checked against the kernel.
3. **Frequency subset**: a stored bundle of the same tables and degree whose
   frequencies include the requested ones serves them: a strided view
   when the requested indices are evenly spaced in it, a copy otherwise.
4. **Fit**: otherwise the spline of every wavelength node is fitted by
   :meth:`PreparedDirectionalKernel.from_cache`; its order :math:`\ge 2` half
   is stored and the directional table leaves the kernel's memory.

Order index 1 of :class:`PreparedDirectionalKernel` is the order
:math:`\ge 2` (:data:`ORDER_GE2_SLOT`); the store keeps only that part and
:meth:`Ge2KernelStore.kernel` gives it back with a second, repeated order
slot (a stride-0 view), so that the apply with ``ge2_only=True`` reads it.

On disk (:meth:`Ge2KernelStore.save`, :meth:`Ge2KernelStore.load`) a pack is
a directory with ``pack.json``,
``{"schema": PACK_SCHEMA, "dtype": ..., "bundles": [{"file", "key", "meta"}]}``,
and one ``.npy`` file of coefficients per bundle; ``meta`` holds the other
entries of the bundle. Documentation: docs/transport-kernel.md, "The order
>=2 pack".
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

if TYPE_CHECKING:
    from ._directional_numba import PreparedDirectionalKernel
    from .transport import TransportKernel

__all__ = ["DEFAULT_DTYPE", "Ge2BundleKey", "Ge2KernelStore", "MIN_FREQUENCY_NODES", "ORDER_GE2_SLOT",
           "PACK_SCHEMA", "WAVELENGTH_MATCH_NM", "example_ge2_kernel", "frequency_indices"]

#: A bundle of the store (module docstring, "Method"): a dictionary of the
#: stacked coefficients and their grids.
Ge2Bundle = dict[str, Any]

#: Schema name written into ``pack.json``.
PACK_SCHEMA = "lighthit/ge2-kernel-pack/1"

#: Storage type of the coefficients: half the memory of ``complex128``; the
#: response evaluates in double precision. Against ``complex128`` it changed
#: the order :math:`\ge 2` bins of a 10 GeV Geant4 electron by 6.0e-7 (relative
#: L1 difference, :math:`\sum|b_{64} - b_{128}| / \sum|b_{128}|`) and the charge
#: of an OM by at most 5.7e-6 (relative; nine OMs with a positive charge of at
#: least 1e-2 of the largest), both measured with
#: ``scripts/shower_ge2_settings.py``.
DEFAULT_DTYPE = np.complex64

#: Fewest frequencies a route may take: the readout interpolates the spectrum
#: by a cubic spline in :math:`\omega` (:mod:`lighthit.readout`), which needs
#: four nodes to be a cubic.
MIN_FREQUENCY_NODES = 4

#: Index of the order :math:`\ge 2` on axis 4 of
#: ``PreparedDirectionalKernel.coefficients``, whose axes are
#: :math:`(J, L_s + 1, P, 4, 2, W)`: index 0 is order 1.
ORDER_GE2_SLOT = 1

#: Entries of a bundle that are integer arrays; JSON lists in ``pack.json``.
_INTEGER_ARRAYS = ("pair_lambda", "pair_mu")

#: Entries of a bundle that are float arrays other than the coefficients.
_FLOAT_ARRAYS = ("omega", "log_r", "absorption", "speed")

#: Tolerance of the match of a wavelength to a node of the kernel, nm. The
#: nodes are passed back unchanged from ``kernel.wavelength.wavelength_nm``, so
#: it only absorbs float round trips (a JSON file, say) and lies far below
#: any spacing of the nodes.
WAVELENGTH_MATCH_NM = 1e-9


class Ge2BundleKey(NamedTuple):
    """Key of a bundle in the store: which tables, which degree, which frequencies.

    A ``tuple`` in every other respect: ``names, degree, kept = key`` unpacks it
    and equals the plain tuple of its parts.

    Attributes
    ----------
    table_names : tuple of str
        Names of the directional tables of the wavelength nodes, one per node.
    source_degree : int
        :math:`L_s`.
    frequency_indices : tuple of int
        Indices of the kernel's frequency grid of the bundle's frequencies.
    """
    table_names: tuple[str, ...]
    source_degree: int
    frequency_indices: tuple[int, ...]


class ServingBundle(NamedTuple):
    """The bundle that serves a request for frequencies, and which of its frequencies to take.

    Attributes
    ----------
    bundle : dict
        The stored bundle that holds the requested frequencies (module
        docstring, "Method").
    positions : array_like or None
        Positions within the bundle's frequencies to take; None when the
        bundle holds exactly the requested frequencies.
    """
    bundle: Ge2Bundle
    positions: ArrayLike | None


def frequency_indices(omega_per_ns: ArrayLike, frequency_nodes: int) -> np.ndarray:
    r"""Indices of ``frequency_nodes`` frequencies spread evenly over the grid of the tables.

    .. math::
        i_k = \operatorname{round}\Bigl(k\, \frac{N - 1}{F - 1}\Bigr), \qquad k = 0, \dots, F - 1,

    for a grid of :math:`N` frequencies; the first and the last frequency are
    always kept. Only the length :math:`N` of the grid enters: the indices are
    even in the index, not in :math:`\omega`.

    Parameters
    ----------
    omega_per_ns : (N,) array
        Frequencies of the tables, rad/ns (``KernelConfig.omega_per_ns``).
    frequency_nodes : int
        :math:`F`, from :data:`MIN_FREQUENCY_NODES` to :math:`N`.

    Returns
    -------
    (F,) int array
        :math:`i_k`, increasing.

    Notes
    -----
    Raises ``TypeError`` for a non-integer :math:`F` and ``ValueError`` for
    :math:`F` outside its range. :math:`F = N` gives every index. Within the
    range the spacing :math:`(N - 1)/(F - 1) \ge 1`, so the rounded
    :math:`i_k` are distinct.

    Example
    -------
    :math:`N = 65`, :math:`F = 33`: :math:`(N - 1)/(F - 1) = 2`, every second
    index.

    >>> frequency_indices(np.linspace(0.0, 1.2, 65), 33)[:4].tolist()
    [0, 2, 4, 6]
    >>> frequency_indices(np.linspace(0.0, 1.2, 9), 5).tolist()
    [0, 2, 4, 6, 8]
    """
    grid = np.asarray(omega_per_ns)
    if not isinstance(frequency_nodes, int) or isinstance(frequency_nodes, bool):
        raise TypeError("frequency_nodes must be an integer")
    if not MIN_FREQUENCY_NODES <= frequency_nodes <= len(grid):
        raise ValueError(f"frequency_nodes must lie between {MIN_FREQUENCY_NODES} and "
                         f"the cache grid size {len(grid)}, got {frequency_nodes}")
    return np.rint(np.linspace(0, len(grid) - 1, frequency_nodes)).astype(int)


def example_ge2_kernel() -> TransportKernel:
    r"""A small kernel of synthetic water for the examples: its tables are fitted in about a second.

    The water and OM of :func:`lighthit.direct_ring.example_kernel` (one OM at
    10 m from the origin), two wavelength nodes, three frequencies up to
    0.2 rad/ns, degrees :math:`L = L_s = 2`, :math:`M = 0`, acceptance
    degree 0 (an isotropic OM), six radii from 2 to 20 m, tables in memory.
    The :math:`k` quadrature runs up to 1 /m in panels of 0.25 /m with 4
    nodes each: a coarse choice only so that the example fits in about a
    second; the tables are not accurate.

    Returns
    -------
    lighthit.transport.TransportKernel

    Example
    -------
    >>> kernel = example_ge2_kernel()
    >>> len(kernel.wavelength.wavelength_nm), kernel.config.omega_per_ns.tolist()
    (2, [0.0, 0.1, 0.2])
    """
    from .direct_ring import example_kernel
    from .transport import TransportKernel
    base = example_kernel([[10.0, 0.0, 0.0]])
    config = replace(base.config, wavelength_nodes=2, omega_per_ns=np.linspace(0.0, 0.2, 3),
                     scattering_degree=2, source_degree=2, azimuthal_degree=0,
                     acceptance_degree=0, k_max_per_m=1.0, k_panel_per_m=0.25, k_order=4,
                     radial_range_m=(2.0, 20.0), radial_nodes=6, cache_directory=None)
    return TransportKernel(base.medium, base.detector, config)


# ---------------------------------------------------------------------------
# Helpers of the store: the plumbing around the physics of the spline
# ---------------------------------------------------------------------------


def _same_tables(stored_names: tuple[str, ...],
                 accepted_names_per_band: list[tuple[str, ...]]) -> bool:
    """Whether a stored bundle was made from the tables of the kernel's bands.

    True when the bundle has one table name per band and each is among the
    names the kernel accepts for that band.
    """
    return (len(stored_names) == len(accepted_names_per_band)
            and all(name in accepted for name, accepted
                    in zip(stored_names, accepted_names_per_band)))


def _check_receiver_boundary(kernel: TransportKernel, bundle: Ge2Bundle) -> None:
    """Refuse a bundle made for another receiver boundary than the kernel's."""
    if not kernel.bundle_matches(bundle):
        raise ValueError("order >=2 pack has another receiver boundary")


def _refuse_pack_of_other_quadrature(kernel: TransportKernel, key: Ge2BundleKey,
                                     bundles: dict[Ge2BundleKey, Ge2Bundle]) -> None:
    """With ``cache_policy="require"``, refuse a store of bundles of another number of wavelength nodes.

    Fitting would fail on the first missing directional table; the message
    names the cause instead.
    """
    stored = {len(stored_key.table_names) for stored_key in map(_as_key, bundles)}
    if (stored and len(key.table_names) not in stored
            and kernel.config.cache_policy == "require"):
        raise ValueError(
            f"the order >=2 pack holds {sorted(stored)} wavelength nodes, the kernel "
            f"uses {len(key.table_names)} (KernelConfig.wavelength_nodes); use tables built "
            "for this quadrature or set wavelength_nodes to the pack's")


def _as_key(stored_key: tuple) -> Ge2BundleKey:
    """The named key of a stored key, which may be a plain tuple of its three parts."""
    return Ge2BundleKey(*stored_key)


def _band_of_wavelength(kernel: TransportKernel, wavelength_nm: float) -> int:
    """Index :math:`b` of the wavelength node of ``kernel`` within :data:`WAVELENGTH_MATCH_NM` of ``wavelength_nm``."""
    nodes_nm = kernel.wavelength.wavelength_nm
    matches = np.flatnonzero(np.isclose(nodes_nm, float(wavelength_nm), rtol=0, atol=WAVELENGTH_MATCH_NM))
    if not len(matches):
        raise ValueError(f"{wavelength_nm} nm is not a wavelength node of the kernel: {nodes_nm}")
    return int(matches[0])


def _shared_entries(first: PreparedDirectionalKernel) -> dict:
    """The entries of a bundle that every wavelength node shares, taken from the first node."""
    return dict(omega=first.omega_per_ns, log_r=first.log_r, degree=first.degree,
                acceptance_degree=first.acceptance_degree, pair_lambda=first.pair_lambda,
                pair_mu=first.pair_mu, phase=first.radial_phase)


def _check_same_radial_grid(shared: dict, node: PreparedDirectionalKernel, wavelength_nm: float) -> None:
    """Refuse a wavelength node whose radial grid or flight-phase convention differs from the first node's."""
    if not np.array_equal(node.log_r, shared["log_r"]):
        raise ValueError(f"the directional table at {wavelength_nm} nm has another radial grid "
                         "log_r than the first node")
    if node.radial_phase != shared["phase"]:
        raise ValueError(f"the directional table at {wavelength_nm} nm has radial_phase="
                         f"{node.radial_phase!r}, the first node {shared['phase']!r}")


def _with_two_order_slots(coefficients: np.ndarray) -> np.ndarray:
    r"""A read-only view of order :math:`\ge 2` coefficients with a repeated order axis.

    Parameters
    ----------
    coefficients : (J, L_s + 1, P, 4, W) array
        One band of a bundle.

    Returns
    -------
    (J, L_s + 1, P, 4, 2, W) array
        Axis 4 has length 2 and stride 0: both slots are the same memory.

    Example
    -------
    >>> view = _with_two_order_slots(np.arange(6.0).reshape(1, 1, 1, 2, 3))
    >>> view.shape, view.strides[4], bool(np.all(view[..., 0, :] == view[..., 1, :]))
    ((1, 1, 1, 2, 2, 3), 0, True)
    """
    shape, strides = coefficients.shape, coefficients.strides
    return np.lib.stride_tricks.as_strided(
        coefficients, shape=shape[:4] + (2,) + shape[4:],
        strides=strides[:4] + (0,) + strides[4:], writeable=False)


def _meta_of(bundle: Ge2Bundle) -> dict:
    """The entries of a bundle that ``pack.json`` holds: all but the coefficients and the private ones."""
    return {name: (value.tolist() if isinstance(value, np.ndarray) else value)
            for name, value in bundle.items()
            if name != "coefficients" and not name.startswith("_")}


def _bundle_of(meta: dict, coefficients: np.ndarray) -> Ge2Bundle:
    """The bundle of the entries of ``pack.json`` (:func:`_meta_of`) and its coefficients."""
    meta = dict(meta)
    for name in _INTEGER_ARRAYS:
        meta[name] = np.ascontiguousarray(meta[name], np.int64)
    for name in _FLOAT_ARRAYS:
        meta[name] = np.asarray(meta[name], float)
    return dict(meta, coefficients=coefficients, _norm_cache={})


def _locate_frequencies(stored_indices: ArrayLike, requested: ArrayLike) -> np.ndarray | None:
    """Positions of the ``requested`` frequency indices within ``stored_indices``, or None if one is missing.

    Example
    -------
    >>> _locate_frequencies([0, 2, 4, 6], [2, 6]).tolist()
    [1, 3]
    >>> _locate_frequencies([0, 2, 4, 6], [2, 5]) is None
    True
    """
    stored_indices = np.asarray(stored_indices, np.int64)
    requested = np.asarray(requested, np.int64)
    positions = np.searchsorted(stored_indices, requested)
    if (np.any(positions >= len(stored_indices))
            or not np.array_equal(stored_indices[positions], requested)):
        return None
    return positions


def _slice_or_positions(positions: np.ndarray) -> slice | np.ndarray:
    """A strided ``slice`` when ``positions`` are evenly spaced (a view), else ``positions`` (a copy).

    Example
    -------
    >>> _slice_or_positions(np.array([1, 3, 5]))
    slice(1, 6, 2)
    >>> _slice_or_positions(np.array([0, 1, 5])).tolist()
    [0, 1, 5]
    """
    if len(positions) > 1 and np.all(np.diff(positions) == positions[1] - positions[0]):
        return slice(int(positions[0]), int(positions[-1]) + 1, int(positions[1] - positions[0]))
    return positions


class Ge2KernelStore:
    r"""Bundles of order :math:`\ge 2` radial splines, keyed by tables, degree and frequencies.

    Parameters
    ----------
    dtype : numpy dtype
        Storage type of the coefficients; :data:`DEFAULT_DTYPE` by default.

    Attributes
    ----------
    dtype : numpy.dtype
    bundles : dict
        :class:`Ge2BundleKey` (:meth:`key`) to bundle (module docstring, "Method").
        A plain tuple of the same three parts is also accepted as a key.

    Example
    -------
    >>> store = Ge2KernelStore()
    >>> len(store), store.nbytes, store.dtype.name
    (0, 0, 'complex64')
    """

    def __init__(self, dtype: DTypeLike = DEFAULT_DTYPE) -> None:
        self.dtype = np.dtype(dtype)
        self.bundles: dict[Ge2BundleKey, Ge2Bundle] = {}
        self._adopted: set[tuple[str, ...]] = set()

    def __len__(self) -> int:
        """Number of bundles."""
        return len(self.bundles)

    @property
    def nbytes(self) -> int:
        """Bytes of coefficients held, each array counted once (a subset view shares its base).

        Returns
        -------
        int
            Bytes of the distinct coefficient arrays.

        Example
        -------
        >>> Ge2KernelStore().nbytes
        0
        """
        total = 0
        seen = set()
        for bundle in self.bundles.values():
            base = bundle["coefficients"]
            while isinstance(base.base, np.ndarray):
                base = base.base
            if id(base) not in seen:
                seen.add(id(base))
                total += base.nbytes
        return int(total)

    @staticmethod
    def key(kernel: TransportKernel, indices: ArrayLike) -> Ge2BundleKey:
        """Key of the bundle of ``kernel`` at the frequency ``indices``.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        indices : (W,) int array
            Indices of the kernel's frequency grid (:func:`frequency_indices`).

        Returns
        -------
        Ge2BundleKey
            (names of the directional tables of the wavelength nodes, source
            degree :math:`L_s`, the indices).

        Example
        -------
        >>> kernel = example_ge2_kernel()
        >>> names, degree, kept = Ge2KernelStore.key(kernel, [0, 2])
        >>> len(names), degree, kept
        (2, 2, (0, 2))
        """
        return Ge2BundleKey(
            table_names=tuple(kernel.directional_cache_key(float(w))
                              for w in kernel.wavelength.wavelength_nm),
            source_degree=int(kernel.config.source_degree),
            frequency_indices=tuple(int(i) for i in indices))

    def adopt_equivalent_names(self, kernel: TransportKernel) -> None:
        """Step 1: move bundles stored under other accepted names of this kernel's tables to the current key.

        The names of the directional tables are derived from floating-point
        parameters and can differ in the last digit between platforms. A
        stored bundle is moved to the current key when each of its table
        names is among the names the kernel accepts for the corresponding
        wavelength node (``TransportKernel.directional_cache_names``). This
        is done once per kernel.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
            A kernel object without ``directional_cache_names`` (a stand-in
            of a test) adopts nothing.

        Returns
        -------
        None

        Example
        -------
        >>> store = Ge2KernelStore()
        >>> store.adopt_equivalent_names(example_ge2_kernel())
        >>> len(store)
        0
        """
        accepted_names_of = getattr(kernel, "directional_cache_names", None)
        if accepted_names_of is None or not self.bundles:
            return
        current = self.key(kernel, ()).table_names
        if current in self._adopted:
            return
        self._adopted.add(current)
        accepted_names_per_band = [accepted_names_of(float(w))
                                   for w in kernel.wavelength.wavelength_nm]
        for stored_key in list(self.bundles):
            key = _as_key(stored_key)
            if key.table_names != current and _same_tables(key.table_names, accepted_names_per_band):
                moved = key._replace(table_names=current)
                self.bundles.setdefault(moved, self.bundles.pop(stored_key))

    def find(self, kernel: TransportKernel, indices: ArrayLike) -> Ge2Bundle | None:
        """The bundle stored under the key of ``kernel`` and ``indices``, or None; nothing is fitted.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        indices : (W,) int array

        Returns
        -------
        dict or None

        Example
        -------
        >>> Ge2KernelStore().find(example_ge2_kernel(), [0]) is None
        True
        """
        return self.bundles.get(self.key(kernel, indices))

    def bundle(self, kernel: TransportKernel, indices: ArrayLike) -> Ge2Bundle:
        r"""The order :math:`\ge 2` bundle of every wavelength node of ``kernel`` (steps 1-4).

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        indices : (W,) int array
            Increasing indices of the kernel's frequency grid.

        Returns
        -------
        dict
            The bundle (module docstring, "Method"); stored in the store.

        Notes
        -----
        With ``cache_policy="require"`` a store that holds bundles of another
        number of wavelength nodes raises ``ValueError`` (a pack built for
        another ``KernelConfig.wavelength_nodes``) instead of failing on the
        first missing directional table. A stored bundle made for another
        receiver boundary than the kernel's raises ``ValueError``.

        Example
        -------
        >>> kernel = example_ge2_kernel()
        >>> store = Ge2KernelStore()
        >>> store.bundle(kernel, [0, 1, 2])["coefficients"].shape
        (2, 5, 3, 1, 4, 3)
        >>> sparse = store.bundle(kernel, [0, 2])
        >>> bool(np.shares_memory(sparse["coefficients"], store.find(kernel, [0, 1, 2])["coefficients"]))
        True
        """
        # 1. equivalent names of the same tables
        self.adopt_equivalent_names(kernel)
        key = self.key(kernel, indices)
        # 2. a stored bundle of the key
        if key in self.bundles:
            _check_receiver_boundary(kernel, self.bundles[key])
            return self.bundles[key]
        # 3. a frequency subset of a stored bundle of the same tables and degree
        subset = self._frequency_subset(kernel, key, indices)
        if subset is not None:
            return subset
        # 4. fit the splines of every wavelength node
        _refuse_pack_of_other_quadrature(kernel, key, self.bundles)
        bundle = self._fit(kernel, key, indices)
        self.bundles[key] = bundle
        return bundle

    def _frequency_subset(self, kernel: TransportKernel, key: Ge2BundleKey,
                          indices: ArrayLike) -> Ge2Bundle | None:
        """Step 3: the requested frequencies from a stored bundle that holds them, or None.

        Evenly spaced positions in the stored bundle give a strided view (a
        memory-mapped pack stays mapped); other positions a compact copy.
        """
        for stored_key, prepared in list(self.bundles.items()):
            stored = _as_key(stored_key)
            if (stored.table_names, stored.source_degree) != (key.table_names, key.source_degree):
                continue
            _check_receiver_boundary(kernel, prepared)
            positions = _locate_frequencies(stored.frequency_indices, indices)
            if positions is None:
                continue
            select = _slice_or_positions(positions)
            subset = dict(prepared,
                          coefficients=prepared["coefficients"][..., select],
                          omega=prepared["omega"][select])
            subset["coefficients"].setflags(write=False)
            self.bundles[key] = subset
            return subset
        return None

    @staticmethod
    def _fit_band(kernel: TransportKernel, wavelength_nm: float,
                  indices: ArrayLike) -> PreparedDirectionalKernel:
        """The spline of both scattered orders of one wavelength node; its table leaves the kernel's memory."""
        from ._directional_numba import PreparedDirectionalKernel
        cache = kernel.directional_cache_for(wavelength_nm)
        prepared = PreparedDirectionalKernel.from_cache(
            cache, degree=int(kernel.config.source_degree),
            frequency_indices=np.asarray(indices))
        kernel.directional_caches.pop(kernel.directional_cache_key(wavelength_nm), None)
        return prepared

    def _fit(self, kernel: TransportKernel, key: Ge2BundleKey, indices: ArrayLike) -> Ge2Bundle:
        """Step 4: the order >=2 spline of every wavelength node, fitted from its directional table.

        Each table leaves the kernel's memory after its fit; only its order
        >=2 coefficients stay, in :attr:`dtype`.
        """
        wavelengths_nm = [float(w) for w in kernel.wavelength.wavelength_nm]
        node = self._fit_band(kernel, wavelengths_nm[0], indices)
        shared = _shared_entries(node)
        order_ge2_shape = node.coefficients[..., ORDER_GE2_SLOT, :].shape
        coefficients = np.empty((len(wavelengths_nm),) + order_ge2_shape, self.dtype)
        absorption_per_m, speed_m_per_ns = [], []
        for band, wavelength_nm in enumerate(wavelengths_nm):
            if band > 0:
                node = self._fit_band(kernel, wavelength_nm, indices)
                _check_same_radial_grid(shared, node, wavelength_nm)
            coefficients[band] = node.coefficients[..., ORDER_GE2_SLOT, :]
            absorption_per_m.append(node.absorption_per_m)
            speed_m_per_ns.append(node.speed_m_per_ns)
        node = None  # only one directional table is in memory at a time
        coefficients.setflags(write=False)
        return dict(shared, coefficients=coefficients, _norm_cache={},
                    absorption=np.asarray(absorption_per_m, float),
                    speed=np.asarray(speed_m_per_ns, float),
                    receiver_contract=kernel.receiver_contract(), kernel_keys=list(key.table_names))

    def _serving_bundle(self, kernel: TransportKernel, indices: ArrayLike,
                        frequencies: ArrayLike | None) -> ServingBundle:
        """The bundle for the frequencies ``frequencies`` of ``indices``, preferring one stored under exactly those."""
        if frequencies is None:
            return ServingBundle(self.bundle(kernel, indices), None)
        compact = self.bundles.get(self.key(kernel, np.atleast_1d(np.asarray(indices)[frequencies])))
        if compact is None:
            return ServingBundle(self.bundle(kernel, indices), frequencies)
        _check_receiver_boundary(kernel, compact)
        return ServingBundle(compact, None)

    def kernel(self, kernel: TransportKernel, wavelength_nm: float, indices: ArrayLike, *,
               frequencies: ArrayLike | None = None) -> PreparedDirectionalKernel:
        r"""The order :math:`\ge 2` spline of one wavelength node as a ``PreparedDirectionalKernel``.

        A view of the bundle without a copy: its order axis has stride zero,
        so order index 0 and 1 are both the order :math:`\ge 2` spline; the
        apply with ``ge2_only=True`` reads index 1 only.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        wavelength_nm : float
            One of the kernel's wavelength nodes, nm (to 1e-9 nm); any other
            value raises ``ValueError``.
        indices : (W,) int array
            Frequency indices of the bundle.
        frequencies : int array, optional
            Positions within ``indices`` to keep; a bundle stored under
            exactly these indices is used when there is one.

        Returns
        -------
        lighthit._directional_numba.PreparedDirectionalKernel

        Example
        -------
        >>> kernel = example_ge2_kernel()
        >>> prepared = Ge2KernelStore().kernel(kernel, kernel.wavelength.wavelength_nm[1], [0, 1, 2])
        >>> prepared.coefficients.shape, prepared.coefficients.strides[4]
        ((5, 3, 1, 4, 2, 3), 0)
        """
        from ._directional_numba import PreparedDirectionalKernel
        self.adopt_equivalent_names(kernel)
        bundle, positions = self._serving_bundle(kernel, indices, frequencies)
        band = _band_of_wavelength(kernel, wavelength_nm)
        coefficients = bundle["coefficients"][band]
        omega = bundle["omega"]
        if positions is not None:
            coefficients = coefficients[..., positions]
            omega = omega[positions]
        return PreparedDirectionalKernel(
            degree=int(bundle["degree"]), acceptance_degree=int(bundle["acceptance_degree"]),
            pair_lambda=bundle["pair_lambda"], pair_mu=bundle["pair_mu"],
            omega_per_ns=np.asarray(omega), log_r=bundle["log_r"],
            coefficients=_with_two_order_slots(coefficients),
            absorption_per_m=float(bundle["absorption"][band]),
            speed_m_per_ns=float(bundle["speed"][band]), radial_phase=str(bundle["phase"]))

    def save(self, directory: str | Path) -> None:
        """Write every bundle as ``<n>.npy`` and the index ``pack.json`` into ``directory``.

        Parameters
        ----------
        directory : str or Path
            Created if missing.

        Returns
        -------
        None

        Example
        -------
        >>> import tempfile
        >>> store = Ge2KernelStore()
        >>> folder = Path(tempfile.mkdtemp())
        >>> store.save(folder)
        >>> json.loads((folder / "pack.json").read_text())["schema"]
        'lighthit/ge2-kernel-pack/1'
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        index = []
        for number, (key, bundle) in enumerate(self.bundles.items()):
            np.save(directory / f"{number}.npy", bundle["coefficients"])
            index.append({"file": f"{number}.npy",
                          "key": [list(key.table_names), key.source_degree,
                                  list(key.frequency_indices)],
                          "meta": _meta_of(bundle)})
        (directory / "pack.json").write_text(json.dumps(
            {"schema": PACK_SCHEMA, "dtype": self.dtype.name, "bundles": index}))

    @classmethod
    def load(cls, directory: str | Path, *, mmap: bool = True) -> Ge2KernelStore:
        """The store written by :meth:`save` into ``directory``.

        Parameters
        ----------
        directory : str or Path
        mmap : bool
            Memory-map the coefficients (read-only) instead of reading them.

        Returns
        -------
        Ge2KernelStore

        Raises
        ------
        ValueError
            When ``pack.json`` has another schema than :data:`PACK_SCHEMA`.

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> Ge2KernelStore(np.complex128).save(folder)
        >>> Ge2KernelStore.load(folder).dtype.name
        'complex128'
        """
        directory = Path(directory)
        header = json.loads((directory / "pack.json").read_text())
        if header.get("schema") != PACK_SCHEMA:
            raise ValueError("unsupported order >=2 kernel pack")
        store = cls(header["dtype"])
        for item in header["bundles"]:
            names, degree, kept = item["key"]
            key = Ge2BundleKey(tuple(names), int(degree), tuple(kept))
            coefficients = np.load(directory / item["file"], mmap_mode="r" if mmap else None)
            coefficients.setflags(write=False)
            store.bundles[key] = _bundle_of(item["meta"], coefficients)
        return store
