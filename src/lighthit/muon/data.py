"""Prepared optical inputs of the muon route.

Why
---
The detector model provider builds the RTE cache, finite-track tables,
slow-piece corrections and preview atlas once for a given water and OM
response. They are independent of detector geometry and are supplied at
runtime outside the Python wheel. The receiver-bundle builders in
``tools/tables`` produce the manifest after validating the component tables.

Notation
--------
``manifest`` is the path to ``muon-data.json``, and each path it stores is
relative to its directory.

Method
------
1. Use ``LIGHTHIT_MUON_DATA`` or look beside the kernel's RTE cache.
2. Resolve the paths of the required atlases, preview and RTE pack.
3. Check that each supplied input exists. The transport checks its optical
   contract when opening it.

For example, a manifest can name::

    {"rte_cache": "rte-cache",
     "ge2_pack": "point-pack",
     "primary_first_atlas": "primary-first",
     "primary_ge2_atlas": "primary-ge2",
     "primary_first_beta": "first-beta.npz",
     "primary_ge2_beta": "ge2-beta.npz",
     "preview_atlas": "preview.npz",
     "ge2_band_fold": "ge2-band-fold"}

The optional ``ge2_band_fold`` supplies the folded kernels of the shower
route. The primary uses them for direct orders >=2 fallback on nearly
relativistic pieces. Foldable secondary elements can also use them. See
docs/muon-route.md and docs/build-receiver-bundle.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields
import json
import os
from pathlib import Path

from ..receiver_data import encode_settings, manifest_settings

MANIFEST = 'muon-data.json'
ENVIRONMENT = 'LIGHTHIT_MUON_DATA'
_OPTIONAL_ENTRIES = ('manifest', 'ge2_band_fold', 'kernel_settings', 'preview_proposal_atlas',
                     'primary_first_time_beta', 'primary_first_cubature')


@dataclass(frozen=True)
class MuonData:
    """Paths of the prepared tables used by :class:`MuonTransport`."""
    rte_cache: Path
    ge2_pack: Path
    primary_first_atlas: Path
    primary_ge2_atlas: Path
    primary_first_beta: Path
    primary_ge2_beta: Path
    preview_atlas: Path
    manifest: Path | None = None
    ge2_band_fold: Path | None = None
    kernel_settings: dict = field(default_factory=dict)
    preview_proposal_atlas: Path | None = None
    primary_first_time_beta: Path | None = None
    primary_first_cubature: Path | None = None

    @classmethod
    def load(cls, path: str | Path) -> MuonData:
        """Read a muon manifest and check its paths.

        Parameters
        ----------
        path : str or Path
            JSON manifest or a directory containing ``muon-data.json``.

        Returns
        -------
        MuonData
            Validated absolute table paths and solver settings.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     root = Path(directory)
        ...     entries = {item.name: root for item in fields(MuonData) if item.init and item.name not in _OPTIONAL_ENTRIES}
        ...     _ = write_manifest(root / MANIFEST, kernel_settings={}, **entries)
        ...     MuonData.load(root).rte_cache == root.resolve()
        True
        """
        path = Path(path).expanduser()
        if path.is_dir():
            path = path / MANIFEST
        entries = json.loads(path.read_text())

        names = [item.name for item in fields(cls) if item.name not in _OPTIONAL_ENTRIES]
        missing = [name for name in names if name not in entries]
        if missing:
            raise ValueError(f'{path}: missing entries {missing}')

        optional_paths = {
            name: (path.parent / entries[name]).resolve()
            for name in _OPTIONAL_ENTRIES
            if name not in ('manifest', 'kernel_settings') and entries.get(name) is not None
        }
        data = cls(**{name: (path.parent / entries[name]).resolve() for name in names},
                   **optional_paths, manifest=path.resolve(), kernel_settings=manifest_settings(entries, path))
        data.check()
        return data

    @classmethod
    def find(cls, cache_directory: str | Path | None = None) -> MuonData:
        """Locate the manifest next to the RTE cache or via the environment.

        Parameters
        ----------
        cache_directory : str or Path, optional
            The cache directory and its parent are searched, so a kernel
            built on the prepared cache can find the rest of the tables.
            ``LIGHTHIT_MUON_DATA`` supplies a file or directory searched first.

        Returns
        -------
        MuonData
            The first available manifest's tables.

        Example
        -------
        >>> from unittest.mock import patch
        >>> with patch.dict(os.environ, {ENVIRONMENT: ""}):
        ...     MuonData.find()
        Traceback (most recent call last):
        ...
        FileNotFoundError: no muon-data.json found; searched nothing (no cache directory). Set LIGHTHIT_MUON_DATA or place muon-data.json next to the RTE cache.
        """
        candidates = []
        if os.environ.get(ENVIRONMENT):
            candidates.append(Path(os.environ[ENVIRONMENT]))
        if cache_directory is not None:
            cache = Path(cache_directory).expanduser()
            candidates += [cache / MANIFEST, cache.parent / MANIFEST]
        for candidate in candidates:
            if candidate.is_file() or (candidate / MANIFEST).is_file():
                return cls.load(candidate)
        searched = ', '.join(str(item) for item in candidates) or 'nothing (no cache directory)'
        raise FileNotFoundError(f'no {MANIFEST} found; searched {searched}. '
                                f'Set {ENVIRONMENT} or place {MANIFEST} next to the RTE cache.')

    def check(self) -> None:
        """Fail early when a named table does not exist.

        Returns
        -------
        None
            All supplied table paths exist.

        Example
        -------
        >>> path = Path.cwd()
        >>> MuonData(rte_cache=path, ge2_pack=path, primary_first_atlas=path,
        ...          primary_ge2_atlas=path, primary_first_beta=path,
        ...          primary_ge2_beta=path, preview_atlas=path).check()
        """
        absent = []
        for item in fields(self):
            if item.name in ('manifest', 'kernel_settings'):
                continue
            path = getattr(self, item.name)
            if path is not None and not Path(path).exists():
                absent.append(f'{item.name}={path}')
        if absent:
            raise FileNotFoundError('muon data incomplete: ' + ', '.join(absent))

    def paths(self) -> list[Path]:
        """List the table files used for response provenance.

        Returns
        -------
        list of Path
            The route manifest when available, two atlas manifests, beta
            tables, preview, the pack manifest and supplied optional atlases.
            Table directories are represented by their manifest files.

        Example
        -------
        >>> tables = Path("tables")
        >>> data = MuonData(rte_cache=tables, ge2_pack=tables, primary_first_atlas=tables,
        ...                 primary_ge2_atlas=tables, primary_first_beta=tables,
        ...                 primary_ge2_beta=tables, preview_atlas=tables)
        >>> data.paths()[0].as_posix()
        'tables/manifest.json'
        """
        files = [self.primary_first_atlas / 'manifest.json', self.primary_ge2_atlas / 'manifest.json',
                 self.primary_first_beta, self.primary_ge2_beta, self.preview_atlas,
                 self.ge2_pack / 'pack.json']
        if self.manifest is not None:
            files.insert(0, self.manifest)
        files.extend(path for path in (self.preview_proposal_atlas, self.primary_first_time_beta,
                                       self.primary_first_cubature) if path is not None)
        return files


def write_manifest(path: str | Path, **entries: str | Path | dict) -> MuonData:
    """Write a muon manifest with paths relative to its directory.

    Parameters
    ----------
    path : str or Path
        Destination of the JSON manifest.
    **entries : str, Path or dict
        Paths of the named optical tables and the kernel settings.

    Returns
    -------
    MuonData
        The written manifest read back with its table paths validated.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory)
    ...     entries = {item.name: path for item in fields(MuonData) if item.name not in _OPTIONAL_ENTRIES}
    ...     write_manifest(path / MANIFEST, kernel_settings={}, **entries).manifest.name
    'muon-data.json'
    """
    path = Path(path)
    base = path.parent.resolve()
    relative = {name: (encode_settings(value, base) if name == 'kernel_settings'
                       else os.path.relpath(Path(value).resolve(), base))
                for name, value in entries.items()}
    path.write_text(json.dumps(relative, indent=2) + '\n')
    return MuonData.load(path)
