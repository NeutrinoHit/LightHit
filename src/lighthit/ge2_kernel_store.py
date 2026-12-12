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
=================================  ==============================  =========================

The spline of interval :math:`j` is, with :math:`\tau = \ln r - \ln r_j`,

.. math::
    \frac{t_{b,\ell P}(r, \omega_w)\, e^{-i\omega_w r/v_b}}{s_b(r)}
        = \sum_{q=0}^{3} c^{(q)}_{b,j\ell P w}\, \tau^{3-q}, \qquad
    s_b(r) = \frac{e^{-\mu_{a,b} r}}{4\pi r^2},

where :math:`t_{b,\ell P}` is the order :math:`\ge 2` table of
:class:`lighthit.directional.DirectionalCache` (the flight phase is divided
out only for tables with ``radial_phase="flight"``). At a grid node,
:math:`\tau = 0`, the spline is :math:`c^{(3)}`: the table itself.

Method
------
A *bundle* is a dictionary:

* ``coefficients``: :math:`c`, shape :math:`(B, J, L_s + 1, P, 4, W)`,
  ``complex64`` by default (:data:`DEFAULT_DTYPE`), read-only;
* ``omega`` :math:`(W,)`, ``log_r`` :math:`(J + 1,)`, ``absorption`` and
  ``speed`` :math:`(B,)`; ``degree``, ``acceptance_degree``, ``pair_lambda``,
  ``pair_mu`` and ``phase`` as in :class:`PreparedDirectionalKernel`;
* ``receiver_contract`` and ``kernel_keys``: the receiver boundary and the
  names of the directional tables it was made from;
* ``_norm_cache``: empty, filled by :func:`lighthit.basis_screen.radial_norm_bound`.

Its key (:meth:`Ge2KernelStore.key`) is the tuple of the names of the
directional tables of the kernel's wavelength nodes, the source degree
:math:`L_s` and the frequency indices of the kernel's grid
(:func:`frequency_indices`). :meth:`Ge2KernelStore.bundle`:

1. **Earlier names** (:meth:`Ge2KernelStore.adopt_earlier_names`): bundles
   saved under an earlier name of the same tables are moved to the current
   key.
2. **Stored bundle**: a bundle of the key is returned as it is, after its
   receiver boundary is checked against the kernel.
3. **Frequency subset**: a stored bundle of the same tables and degree whose
   frequencies include the requested ones serves them: a strided view
   when the requested indices are evenly spaced in it, a copy otherwise.
4. **Fit**: otherwise the spline of every wavelength node is fitted by
   :meth:`PreparedDirectionalKernel.from_cache`; its order :math:`\ge 2` half
   is stored and the directional table leaves the kernel's memory.

On disk (:meth:`Ge2KernelStore.save`, :meth:`Ge2KernelStore.load`) a pack is
a directory with ``pack.json``,
``{"schema": PACK_SCHEMA, "dtype": ..., "bundles": [{"file", "key", "meta"}]}``,
and one ``.npy`` file of coefficients per bundle; ``meta`` holds the other
entries of the bundle. Documentation: docs/transport-kernel.md, "The order
>=2 pack".
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, DTypeLike

if TYPE_CHECKING:
    from ._directional_numba import PreparedDirectionalKernel
    from .transport import TransportKernel

__all__ = ["DEFAULT_DTYPE", "Ge2KernelStore", "MIN_FREQUENCY_NODES", "PACK_SCHEMA", "example_ge2_kernel",
           "frequency_indices"]

#: Schema name written into ``pack.json``.
PACK_SCHEMA = "lighthit/ge2-kernel-pack/1"

#: Storage type of the coefficients: half the memory of ``complex128``; the
#: response evaluates in double precision. Against ``complex128`` it changed
#: the order :math:`\ge 2` bins of a 10 GeV Geant4 electron by 6.0e-7 (L1)
#: and the charge of an OM by at most 5.7e-6 (nine OMs with a positive charge of at
#: least 1e-2 of the largest, ``scripts/shower_ge2_settings.py``).
DEFAULT_DTYPE = np.complex64

#: Fewest frequencies a route may take: the readout interpolates the spectrum
#: by a cubic spline in :math:`\omega` (:mod:`lighthit.readout`), which needs
#: four nodes to be a cubic.
MIN_FREQUENCY_NODES = 4


def frequency_indices(omega_per_ns: ArrayLike, frequency_nodes: int) -> np.ndarray:
    r"""Indices of ``frequency_nodes`` frequencies spread evenly over the grid of the tables.

    .. math::
        i_k = \operatorname{round}\Bigl(k\, \frac{N - 1}{F - 1}\Bigr), \qquad k = 0, \dots, F - 1,

    for a grid of :math:`N` frequencies; the first and the last frequency are
    always kept.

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
    Raises ``ValueError`` when two :math:`i_k` coincide.

    Example
    -------
    >>> frequency_indices(np.linspace(0.0, 1.2, 65), 33)[:4].tolist()
    [0, 2, 4, 6]
    >>> frequency_indices(np.linspace(0.0, 1.2, 9), 5).tolist()
    [0, 2, 4, 6, 8]
    """
    grid = np.asarray(omega_per_ns)
    if not isinstance(frequency_nodes, int) or isinstance(frequency_nodes, bool):
        raise TypeError("frequency_nodes must be an integer")
    if not MIN_FREQUENCY_NODES <= frequency_nodes <= len(grid):
        raise ValueError("frequency_nodes must lie between 4 and the cache grid size")
    indices = np.unique(np.rint(np.linspace(0, len(grid) - 1, frequency_nodes)).astype(int))
    if len(indices) != frequency_nodes:
        raise ValueError("frequency_nodes exceed distinct cache frequencies")
    return indices


def example_ge2_kernel() -> TransportKernel:
    r"""A small kernel of synthetic water for the examples: its tables are fitted in about a second.

    The water and OM of :func:`lighthit.direct_ring.example_kernel` (one OM at
    10 m from the origin), two wavelength nodes, three frequencies up to
    0.2 rad/ns, degrees :math:`L = L_s = 2`, :math:`M = 0`, acceptance
    degree 0 (an isotropic OM), six radii from 2 to 20 m, tables in memory.

    Returns
    -------
    lighthit.transport.TransportKernel

    Example
    -------
    >>> kernel = example_ge2_kernel()
    >>> len(kernel.wavelength.wavelength_nm), kernel.config.omega_per_ns.tolist()
    (2, [0.0, 0.1, 0.2])
    """
    from dataclasses import replace

    from .direct_ring import example_kernel
    from .transport import TransportKernel
    base = example_kernel([[10.0, 0.0, 0.0]])
    config = replace(base.config, wavelength_nodes=2, omega_per_ns=np.linspace(0.0, 0.2, 3),
                     scattering_degree=2, source_degree=2, azimuthal_degree=0,
                     acceptance_degree=0, k_max_per_m=1.0, k_panel_per_m=0.25, k_order=4,
                     radial_range_m=(2.0, 20.0), radial_nodes=6, cache_directory=None)
    return TransportKernel(base.medium, base.detector, config)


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
        Key (:meth:`key`) to bundle (module docstring, "Method").

    Example
    -------
    >>> store = Ge2KernelStore()
    >>> len(store), store.nbytes, store.dtype.name
    (0, 0, 'complex64')
    """

    def __init__(self, dtype: DTypeLike = DEFAULT_DTYPE) -> None:
        self.dtype = np.dtype(dtype)
        self.bundles = {}
        self._adopted = set()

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
    def key(kernel: TransportKernel, indices: ArrayLike) -> tuple:
        """Key of the bundle of ``kernel`` at the frequency ``indices``.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        indices : (W,) int array
            Indices of the kernel's frequency grid (:func:`frequency_indices`).

        Returns
        -------
        tuple
            (names of the directional tables of the wavelength nodes, source
            degree :math:`L_s`, the indices).

        Example
        -------
        >>> kernel = example_ge2_kernel()
        >>> names, degree, kept = Ge2KernelStore.key(kernel, [0, 2])
        >>> len(names), degree, kept
        (2, 2, (0, 2))
        """
        return (tuple(kernel._directional_cache_key(float(w))
                      for w in kernel.wavelength.wavelength_nm),
                int(kernel.config.source_degree), tuple(int(i) for i in indices))

    def adopt_earlier_names(self, kernel: TransportKernel) -> None:
        """Step 1: move bundles saved under earlier names of this kernel's tables to the current key.

        Packs written by LightHit <= 0.3.0a1 name each wavelength by a
        directional key that also hashed the provenance of the medium. A
        bundle whose every name is one of the names of this kernel's table
        (``TransportKernel._directional_cache_aliases``: the legacy key, or
        the name of the directional table found for it) is moved to the
        current key; each kernel is looked at once.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel

        Returns
        -------
        None

        Example
        -------
        >>> store = Ge2KernelStore()
        >>> store.adopt_earlier_names(example_ge2_kernel())
        >>> len(store)
        0
        """
        aliases = getattr(kernel, "_directional_cache_aliases", None)
        if aliases is None or not self.bundles:
            return
        current = self.key(kernel, ())[0]
        if current in self._adopted:
            return
        self._adopted.add(current)
        names = [aliases(float(w)) for w in kernel.wavelength.wavelength_nm]
        for key in list(self.bundles):
            if (key[0] != current and len(key[0]) == len(names)
                    and all(name in known for name, known in zip(key[0], names))):
                self.bundles.setdefault((current,) + key[1:], self.bundles.pop(key))

    @staticmethod
    def _check_receiver_boundary(kernel: TransportKernel, bundle: dict) -> None:
        """Refuse a bundle made for another receiver boundary than the kernel's."""
        matches = getattr(kernel, "_bundle_matches", None)
        if matches is None or not matches(bundle):
            raise ValueError("order >=2 pack has another receiver boundary")

    def find(self, kernel: TransportKernel, indices: ArrayLike) -> dict | None:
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

    def bundle(self, kernel: TransportKernel, indices: ArrayLike) -> dict:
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
        number of wavelength nodes raises ``ValueError`` (packs of LightHit
        <= 0.3.0a4 have nine nodes) instead of failing on the first missing
        directional table.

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
        # 1. earlier names of the same tables
        self.adopt_earlier_names(kernel)
        key = self.key(kernel, indices)
        # 2. a stored bundle of the key
        if key in self.bundles:
            self._check_receiver_boundary(kernel, self.bundles[key])
            return self.bundles[key]
        # 3. a frequency subset of a stored bundle of the same tables and degree
        subset = self._frequency_subset(kernel, key, indices)
        if subset is not None:
            return subset
        stored = {len(old_key[0]) for old_key in self.bundles}
        if (stored and len(key[0]) not in stored
                and kernel.config.cache_policy == "require"):
            raise ValueError(
                f"the order >=2 pack holds {sorted(stored)} wavelength nodes, the kernel "
                f"uses {len(key[0])} (KernelConfig.wavelength_nodes); use tables built "
                "for this quadrature or set wavelength_nodes to the pack's")
        # 4. fit the splines of every wavelength node
        bundle = self._fit(kernel, key, indices)
        self.bundles[key] = bundle
        return bundle

    def _frequency_subset(self, kernel: TransportKernel, key: tuple,
                          indices: ArrayLike) -> dict | None:
        """Step 3: the requested frequencies from a stored bundle that holds them, or None.

        Evenly spaced positions in the stored bundle give a strided view (a
        memory-mapped pack stays mapped); other positions a compact copy.
        """
        for old_key, prepared in list(self.bundles.items()):
            if old_key[:2] != key[:2]:
                continue
            self._check_receiver_boundary(kernel, prepared)
            old_indices = np.asarray(old_key[2], np.int64)
            requested = np.asarray(indices, np.int64)
            locations = np.searchsorted(old_indices, requested)
            if (np.any(locations >= len(old_indices))
                    or not np.array_equal(old_indices[locations], requested)):
                continue
            if len(locations) > 1 and np.all(np.diff(locations) == locations[1] - locations[0]):
                select = slice(int(locations[0]), int(locations[-1]) + 1,
                               int(locations[1] - locations[0]))
            else:
                select = locations
            subset = dict(prepared,
                          coefficients=prepared["coefficients"][..., select],
                          omega=prepared["omega"][select])
            subset["coefficients"].setflags(write=False)
            self.bundles[key] = subset
            return subset
        return None

    def _fit(self, kernel: TransportKernel, key: tuple, indices: ArrayLike) -> dict:
        """Step 4: the order >=2 spline of every wavelength node, fitted from its directional table.

        Each table leaves the kernel's memory after its fit; only its order
        >=2 coefficients stay, in :attr:`dtype`.
        """
        from ._directional_numba import PreparedDirectionalKernel
        wavelengths = kernel.wavelength.wavelength_nm
        coefficients, absorption, speed = None, [], []
        for band, wavelength in enumerate(wavelengths):
            cache = kernel._directional_cache_for(float(wavelength))
            full = PreparedDirectionalKernel.from_cache(
                cache, degree=int(kernel.config.source_degree),
                frequency_indices=np.asarray(indices))
            kernel._directional_caches.pop(
                kernel._directional_cache_key(float(wavelength)), None)
            # order index 1 of the prepared kernel: order >= 2
            if coefficients is None:
                coefficients = np.empty((len(wavelengths),)
                                        + full.coefficients[:, :, :, :, 1, :].shape, self.dtype)
                shared = dict(degree=full.degree, acceptance_degree=full.acceptance_degree,
                              pair_lambda=full.pair_lambda, pair_mu=full.pair_mu,
                              omega=full.omega_per_ns, log_r=full.log_r,
                              phase=full.radial_phase)
            elif (not np.array_equal(full.log_r, shared["log_r"])
                  or full.radial_phase != shared["phase"]):
                raise ValueError("wavelength caches differ in their radial grid")
            coefficients[band] = full.coefficients[:, :, :, :, 1, :]
            absorption.append(full.absorption_per_m)
            speed.append(full.speed_m_per_ns)
            full = cache = None
        coefficients.setflags(write=False)
        bundle = dict(shared, coefficients=coefficients, _norm_cache={},
                      absorption=np.asarray(absorption, float), speed=np.asarray(speed, float))
        bundle["receiver_contract"] = kernel._receiver_contract()
        bundle["kernel_keys"] = list(key[0])
        return bundle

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
            One of the kernel's wavelength nodes, nm (to 1e-9 nm).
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
        self.adopt_earlier_names(kernel)
        selected_indices = np.atleast_1d(np.asarray(indices) if frequencies is None
                                         else np.asarray(indices)[frequencies])
        compact = (self.bundles.get(self.key(kernel, selected_indices))
                   if frequencies is not None else None)
        if compact is not None:
            self._check_receiver_boundary(kernel, compact)
        bundle = compact if compact is not None else self.bundle(kernel, indices)
        band = int(np.flatnonzero(np.isclose(kernel.wavelength.wavelength_nm,
                                             float(wavelength_nm), rtol=0, atol=1e-9))[0])
        coefficients = bundle["coefficients"][band]
        omega = bundle["omega"]
        if frequencies is not None and compact is None:
            coefficients = coefficients[..., frequencies]
            omega = omega[frequencies]
        shape, strides = coefficients.shape, coefficients.strides
        view = np.lib.stride_tricks.as_strided(
            coefficients, shape=shape[:4] + (2,) + shape[4:],
            strides=strides[:4] + (0,) + strides[4:], writeable=False)
        return PreparedDirectionalKernel(
            degree=int(bundle["degree"]), acceptance_degree=int(bundle["acceptance_degree"]),
            pair_lambda=bundle["pair_lambda"], pair_mu=bundle["pair_mu"],
            omega_per_ns=np.asarray(omega), log_r=bundle["log_r"], coefficients=view,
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
            meta = {name: (value.tolist() if isinstance(value, np.ndarray) else value)
                    for name, value in bundle.items()
                    if name != "coefficients" and not name.startswith("_")}
            index.append({"file": f"{number}.npy",
                          "key": [list(key[0]), key[1], list(key[2])], "meta": meta})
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
            meta = dict(item["meta"])
            for name in ("pair_lambda", "pair_mu"):
                meta[name] = np.ascontiguousarray(meta[name], np.int64)
            for name in ("omega", "log_r", "absorption", "speed"):
                meta[name] = np.asarray(meta[name], float)
            key = (tuple(item["key"][0]), int(item["key"][1]), tuple(item["key"][2]))
            store.bundles[key] = dict(
                meta, coefficients=np.load(directory / item["file"],
                                           mmap_mode="r" if mmap else None), _norm_cache={})
            store.bundles[key]["coefficients"].setflags(write=False)
        return store
