"""Prepared inputs of the shower transport and how they are found.

Why
---
The shower route needs the RTE cache (the kernel's) and the order >=2 kernel
pack of :class:`lighthit.ge2_kernel_store.Ge2KernelStore`. The bundle builder
in ``tools/tables/build_receiver_bundle.py`` prepares these tables offline.
See ``docs/build-receiver-bundle.md`` for the builder's inputs and products.

Notation
--------
================  ===============================
manifest entry    contents
================  ===============================
rte_cache         RTE Green functions
ge2_pack          order >=2 kernels by wavelength
ge2_band_fold     optional kernels on node bands
================  ===============================

Method
------
``shower-data.json`` supplies paths relative to its directory::

    {"rte_cache": "lighthit-cache-standard-freq65",
     "ge2_pack": "ge2-pack-shower-basis-review",
     "ge2_band_fold": "ge2-band-fold"}

Without that file the ``rte_cache`` and ``ge2_pack`` entries of the muon
manifest ``muon-data.json`` are used (same tables). A missing folded pack, or
one of another rank, subdivision or frequency set, is built in memory from the
>=2 pack on first use.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path

MANIFEST = "shower-data.json"
ENVIRONMENT = "LIGHTHIT_SHOWER_DATA"


@dataclass(frozen=True)
class ShowerData:
    """Paths of the tables used by :class:`lighthit.shower.ShowerTransport`."""
    rte_cache: Path
    ge2_pack: Path
    ge2_band_fold: Path | None = None
    manifest: Path | None = None
    kernel_settings: dict = field(default_factory=dict)

    @classmethod
    def of(cls, rte_cache: str | Path, ge2_pack: str | Path,
           ge2_band_fold: str | Path | None = None) -> ShowerData:
        """Resolve table paths given directly.

        Parameters
        ----------
        rte_cache, ge2_pack : str or Path
            Paths to the required RTE cache and order >=2 pack. Both must exist.
        ge2_band_fold : str or Path, optional
            Path to a prepared fold.

        Returns
        -------
        ShowerData
            Absolute table paths with no manifest overrides.

        Example
        -------
        >>> data = ShowerData.of(".", ".")
        >>> data.rte_cache == Path.cwd() and data.manifest is None
        True
        """
        paths = [Path(item).expanduser().resolve() for item in (rte_cache, ge2_pack)]
        absent = [str(item) for item in paths if not item.exists()]
        if absent:
            raise FileNotFoundError("shower data incomplete: " + ", ".join(absent))
        fold = None if ge2_band_fold is None else Path(ge2_band_fold).expanduser().resolve()
        return cls(rte_cache=paths[0], ge2_pack=paths[1], ge2_band_fold=fold)

    @classmethod
    def load(cls, path: str | Path) -> ShowerData:
        """Read a manifest and resolve its table paths and kernel settings.

        Parameters
        ----------
        path : str or Path
            Manifest file or directory containing ``shower-data.json`` or
            ``muon-data.json``. In a directory the shower manifest takes priority.

        Returns
        -------
        ShowerData
            Absolute table paths and the kernel overrides from the manifest.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     manifest = Path(directory) / MANIFEST
        ...     _ = manifest.write_text(json.dumps(dict(rte_cache=".", ge2_pack=".", kernel_settings={})))
        ...     ShowerData.load(directory).manifest.name
        'shower-data.json'
        """
        path = Path(path).expanduser()
        if path.is_dir():
            path = path / MANIFEST if (path / MANIFEST).is_file() else path / "muon-data.json"
        entries = json.loads(path.read_text())
        missing = [name for name in ("rte_cache", "ge2_pack") if name not in entries]
        if missing:
            raise ValueError(f"{path}: missing entries {missing}")
        base = path.parent
        from ..receiver_data import manifest_settings
        fold = entries.get("ge2_band_fold")
        data = cls(rte_cache=(base / entries["rte_cache"]).resolve(),
                   ge2_pack=(base / entries["ge2_pack"]).resolve(),
                   ge2_band_fold=None if fold is None else (base / fold).resolve(),
                   manifest=path.resolve(), kernel_settings=manifest_settings(entries, path))
        absent = [str(item) for item in (data.rte_cache, data.ge2_pack) if not item.exists()]
        if absent:
            raise FileNotFoundError("shower data incomplete: " + ", ".join(absent))
        return data

    @classmethod
    def find(cls, cache_directory: str | Path | None = None) -> ShowerData:
        """Locate the shower tables using the established search order.

        Try ``LIGHTHIT_SHOWER_DATA``, then look for a shower manifest in the
        RTE cache or its parent, then for a muon manifest in those directories.

        Parameters
        ----------
        cache_directory : str or Path, optional
            RTE cache directory from the kernel.

        Returns
        -------
        ShowerData
            Tables described by the first manifest found.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> from unittest.mock import patch
        >>> with TemporaryDirectory() as directory, patch.dict(os.environ, {ENVIRONMENT: ""}):
        ...     manifest = Path(directory) / MANIFEST
        ...     _ = manifest.write_text(json.dumps(dict(rte_cache=".", ge2_pack=".", kernel_settings={})))
        ...     ShowerData.find(Path(directory) / "cache").manifest.name
        'shower-data.json'
        """
        candidates = []
        if os.environ.get(ENVIRONMENT):
            candidates.append(Path(os.environ[ENVIRONMENT]))
        if cache_directory is not None:
            cache = Path(cache_directory).expanduser()
            for name in (MANIFEST, "muon-data.json"):
                candidates += [cache / name, cache.parent / name]
        for candidate in candidates:
            if candidate.is_file():
                return cls.load(candidate)
            if candidate.is_dir() and ((candidate / MANIFEST).is_file()
                                       or (candidate / "muon-data.json").is_file()):
                return cls.load(candidate)
        searched = ", ".join(str(item) for item in candidates) or "nothing (no cache directory)"
        raise FileNotFoundError(f"no {MANIFEST} or muon-data.json found; searched {searched}")
