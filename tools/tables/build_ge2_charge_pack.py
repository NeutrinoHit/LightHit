#!/usr/bin/env python3
r"""Write the time-integrated (omega = 0) slice of an order >= 2 RTE pack as a separate small table.

The full tensor is referenced by relative path; only the stationary slice is
written. The source and medium keys and the numerical coefficients of the
bundles that are kept remain unchanged.

Why
---
Let stationary callers read only the zero-frequency plane. A caller that needs
the charge on an optical module, and no arrival times, then maps one plane of
the pack in place of all the frequency planes. The sizes of both for a given
pack are recorded by this script in ``charge-pack-audit.json``
(``full_bytes`` and ``stationary_bytes`` of every bundle).

Notation
--------
===========================  ====================  ===============================================
symbol                       code                  meaning
===========================  ====================  ===============================================
:math:`\omega`               ``meta['omega']``     angular frequency, 1/ns
:math:`\tilde G(\omega)`     ``full``              coefficients of a bundle of the full pack;
                                                   the last axis runs over :math:`\omega`
:math:`\tilde G(0)`          ``charge``            the plane :math:`\omega = 0`
:math:`W`                    ``full.shape[-1]``    number of frequency nodes of a bundle, length of the last axis
frequency indices            ``key[KEY_FREQUENCY_INDICES]``  indices of the frequencies of a bundle in its key
===========================  ====================  ===============================================

Omega is the angular frequency in inverse nanoseconds. Zero frequency
represents time-integrated response: with the transform
:math:`\tilde G(\omega) = \int G(t)\,e^{i\omega t}\,dt`,

.. math::
    \tilde G(0) = \int G(t)\,dt ,

which is the charge collected over all arrival times.

Method
------
1. Open the existing full pack: read ``pack.json`` of the source directory.
2. Keep the bundles on the full frequency grid: ``FULL_FREQUENCY_NODES``
   nodes, the first of them at :math:`\omega = 0`, so that the first plane
   of the last axis is the charge. Bundles on any other grid are left out of
   the new pack and listed in the audit (``skipped``, with their number of
   frequencies and first frequency), so that a pack whose grid is not the
   expected one does not lose bundles unnoticed.
3. For each kept bundle, open its tensor as a memory map and take its
   zero-frequency slice, the first plane of the last axis.
4. Build the two ``pack.json`` entries: the reference to the full tensor by
   relative path, then the entry of the ``charge-*.npy`` file. The layout
   follows ``lighthit.ge2_kernel_store.Ge2KernelStore.save``.
5. Save the slice, read it back, compare it with the source slice and record
   the digest of the saved file.
6. Write ``pack.json`` and ``charge-pack-audit.json`` and report the audit.

No reference-machine timing of this script has been measured; the section
"Reference-machine build times" of ``tools/tables/README.md`` lists the
timings of the builders as open.
"""
import argparse
import copy
import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from _atomic import report_line
from lighthit.shower.api import FREQUENCIES_PER_NS

#: Number of frequency nodes of the full pack: the stored spectrum is
#: ``lighthit.shower.api.FREQUENCIES_PER_NS`` (``linspace(0, 1.2, 65)``).
FULL_FREQUENCY_NODES = len(FREQUENCIES_PER_NS)

#: Position of the frequency indices in the key of a bundle,
#: ``(table names, source degree, frequency indices)``
#: (``lighthit.ge2_kernel_store.Ge2KernelStore.key``).
KEY_FREQUENCY_INDICES = 2


@dataclass(frozen=True)
class SourceFileStat:
    """State of a full tensor file when its slice was taken.

    Attributes
    ----------
    size : int
        File size, bytes.
    mtime_ns : int
        Modification time, ns since the epoch.
    """
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class BundleAudit:
    """What was read and written for one bundle.

    Attributes
    ----------
    original_file : str
        Path of the full tensor.
    full_bytes : int
        Size of the full tensor in memory, bytes.
    stationary_bytes : int
        Size of the zero-frequency slice in memory, bytes.
    stationary_sha256 : str
        SHA256 of the saved ``charge-*.npy`` file.
    original_stat : SourceFileStat
        Size and modification time of the full tensor file.
    """
    original_file: str
    full_bytes: int
    stationary_bytes: int
    stationary_sha256: str
    original_stat: SourceFileStat


@dataclass(frozen=True)
class SkippedBundle:
    """A bundle left out of the charge pack because its grid is not the full one.

    Attributes
    ----------
    index : int
        Position of the bundle in the source pack.
    file : str
        File of its tensor, as named in the source pack.
    frequencies : int
        Number of frequencies of the bundle.
    first_frequency_per_ns : float or None
        First frequency of the bundle, 1/ns; None if the bundle has none.
    """
    index: int
    file: str
    frequencies: int
    first_frequency_per_ns: float | None


@dataclass(frozen=True)
class SlicedBundle:
    """The result of slicing one kept bundle.

    Attributes
    ----------
    entries : list of dict
        The two ``pack.json`` entries: reference to the full tensor, then the
        charge entry.
    audit : BundleAudit
        What was read and written.
    """
    entries: list[dict]
    audit: BundleAudit


@dataclass(frozen=True)
class PackAudit:
    """The content of ``charge-pack-audit.json``.

    Attributes
    ----------
    source_pack_sha256 : str
        SHA256 of ``pack.json`` of the source pack.
    source : str
        Directory of the source pack.
    event_input : bool
        False: no event data entered the slices.
    exact_slice : bool
        True: every saved slice equals the source slice element by element.
    audit : list of BundleAudit
        One record per kept bundle.
    skipped : list of SkippedBundle
        One record per bundle left out because its frequency grid has not
        ``FULL_FREQUENCY_NODES`` nodes or does not start at zero.
    """
    source_pack_sha256: str
    source: str
    event_input: bool
    exact_slice: bool
    audit: list[BundleAudit]
    skipped: list[SkippedBundle] = field(default_factory=list)


def is_full_grid(omega_per_ns: list[float]) -> bool:
    r"""Whether a frequency list is a full grid starting at :math:`\omega = 0` (step 2).

    Parameters
    ----------
    omega_per_ns : list of float
        ``meta['omega']`` of a bundle, 1/ns.

    Returns
    -------
    bool
        True if the list has ``FULL_FREQUENCY_NODES`` entries and
        :math:`\omega_0 = 0`.

    Examples
    --------
    >>> is_full_grid(FREQUENCIES_PER_NS.tolist())
    True
    >>> is_full_grid(FREQUENCIES_PER_NS[1:].tolist())
    False
    >>> is_full_grid((FREQUENCIES_PER_NS + 0.1).tolist())
    False
    """
    return len(omega_per_ns) == FULL_FREQUENCY_NODES and omega_per_ns[0] == 0.0


def stationary_slice(full: np.ndarray) -> np.ndarray:
    r"""The plane :math:`\tilde G(\omega = 0)` of a tensor whose last axis is frequency (step 3).

    The frequency grid of a full bundle starts at :math:`\omega = 0`, so the
    plane is the first one of the last axis:

    .. math::
        \tilde G(0) = \int G(t)\,dt .

    Parameters
    ----------
    full : (..., W) array
        Coefficients :math:`\tilde G(\omega_w)`, ``full[..., 0]`` at
        :math:`\omega = 0`.

    Returns
    -------
    (..., 1) array
        A copy of the first frequency plane; the frequency axis is kept with
        length 1.

    Raises
    ------
    ValueError
        If the plane contains NaN or infinity.

    Examples
    --------
    Two rows of three frequencies; the first column is the charge:

    >>> stationary_slice(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])).tolist()
    [[1.0], [4.0]]
    """
    charge = full[..., :1].copy()
    if not np.isfinite(charge).all():
        raise ValueError('nonfinite stationary coefficients')
    return charge


def full_reference_entry(bundle: dict, original: Path, output: Path) -> dict:
    """The ``pack.json`` entry that refers to the full tensor by relative path (step 4).

    Parameters
    ----------
    bundle : dict
        Entry ``{"file", "key", "meta"}`` of the source pack.
    original : Path
        File of the full tensor.
    output : Path
        Directory of the new pack.

    Returns
    -------
    dict
        A copy of ``bundle`` whose ``file`` is ``original`` relative to
        ``output``.

    Examples
    --------
    >>> entry = full_reference_entry(dict(file="full.npy", key=[["a"], 4, [0, 1]], meta={}),
    ...                              original=Path("/data/full/full.npy"), output=Path("/data/pack"))
    >>> Path(entry["file"]).as_posix()
    '../full/full.npy'
    """
    entry = copy.deepcopy(bundle)
    entry['file'] = os.path.relpath(original, output)
    return entry


def charge_entry(bundle: dict, index: int) -> dict:
    r"""The ``pack.json`` entry of the zero-frequency slice (step 4).

    Parameters
    ----------
    bundle : dict
        Entry ``{"file", "key", "meta"}`` of the source pack.
    index : int
        Position of the bundle in the source pack; it numbers the file.

    Returns
    -------
    dict
        A copy of ``bundle`` with ``file = 'charge-<index>.npy'``, the
        frequency indices ``[0]`` in the key and ``meta['omega'] = [0.0]``.

    Examples
    --------
    >>> entry = charge_entry(dict(file="full.npy", key=[["a"], 4, [0, 1, 2]],
    ...                           meta=dict(omega=[0.0, 0.5, 1.0])), index=3)
    >>> entry["file"], entry["key"], entry["meta"]["omega"]
    ('charge-3.npy', [['a'], 4, [0]], [0.0])
    """
    entry = copy.deepcopy(bundle)
    entry['file'] = f'charge-{index}.npy'
    entry['key'][KEY_FREQUENCY_INDICES] = [0]
    entry['meta']['omega'] = [0.]
    return entry


def save_and_verify(charge: np.ndarray, path: Path, full: np.ndarray) -> None:
    """Save the slice and compare the saved file with the source slice (step 5).

    Parameters
    ----------
    charge : (..., 1) array
        Zero-frequency slice (:func:`stationary_slice`).
    path : Path
        Destination ``charge-*.npy``.
    full : (..., W) array
        Full tensor the slice was taken from.

    Returns
    -------
    None

    Raises
    ------
    AssertionError
        If the file read back differs from ``full[..., :1]`` in any element.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> full = np.arange(6.0).reshape(2, 3)
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "charge-0.npy"
    ...     save_and_verify(stationary_slice(full), path, full)
    ...     np.load(path).tolist()
    [[0.0], [3.0]]
    """
    np.save(path, charge)
    saved = np.load(path, mmap_mode='r')
    np.testing.assert_array_equal(saved, full[..., :1])


def sha256_of_file(path: Path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "empty"
    ...     _ = path.write_bytes(b"")
    ...     sha256_of_file(path)[:16]
    'e3b0c44298fc1c14'
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_bundle(original: Path, full: np.ndarray, charge: np.ndarray, saved: Path) -> BundleAudit:
    """The audit record of one bundle (step 5).

    Parameters
    ----------
    original : Path
        File of the full tensor.
    full : (..., W) array
        Full tensor.
    charge : (..., 1) array
        Its zero-frequency slice.
    saved : Path
        The ``charge-*.npy`` file that holds ``charge``.

    Returns
    -------
    BundleAudit

    Examples
    --------
    A tensor of 2 x 3 float64 numbers holds 48 bytes, its slice 16:

    >>> from tempfile import TemporaryDirectory
    >>> full = np.arange(6.0).reshape(2, 3)
    >>> with TemporaryDirectory() as directory:
    ...     original, saved = Path(directory) / "full.npy", Path(directory) / "charge-0.npy"
    ...     np.save(original, full)
    ...     save_and_verify(stationary_slice(full), saved, full)
    ...     record = audit_bundle(original, full=full, charge=stationary_slice(full), saved=saved)
    >>> record.full_bytes, record.stationary_bytes
    (48, 16)
    """
    stat = original.stat()
    return BundleAudit(
        original_file=str(original),
        full_bytes=int(full.nbytes),
        stationary_bytes=int(charge.nbytes),
        stationary_sha256=sha256_of_file(saved),
        original_stat=SourceFileStat(size=stat.st_size, mtime_ns=stat.st_mtime_ns),
    )


def slice_bundle(bundle: dict, index: int, source: Path, output: Path) -> SlicedBundle:
    """Slice one bundle of the full grid and write its charge file (steps 3 to 5).

    Parameters
    ----------
    bundle : dict
        Entry ``{"file", "key", "meta"}`` of the source pack.
    index : int
        Position of the bundle in the source pack.
    source : Path
        Directory of the full pack.
    output : Path
        Directory of the new pack.

    Returns
    -------
    SlicedBundle
        The two entries of the new pack and the audit record.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     source, output = Path(directory) / "full", Path(directory) / "pack"
    ...     source.mkdir()
    ...     output.mkdir()
    ...     np.save(source / "full.npy", np.arange(6.0).reshape(2, 3))
    ...     bundle = dict(file="full.npy", key=[["a"], 4, [0, 1, 2]], meta=dict(omega=[0.0, 0.5, 1.0]))
    ...     sliced = slice_bundle(bundle, index=0, source=source, output=output)
    ...     np.load(output / "charge-0.npy").tolist()
    [[0.0], [3.0]]
    >>> [Path(entry["file"]).name for entry in sliced.entries]
    ['full.npy', 'charge-0.npy']
    """
    original = source / bundle['file']
    full = np.load(original, mmap_mode='r')
    # 3. the zero-frequency slice
    charge = stationary_slice(full)
    # 4. the two entries of the new pack
    charge_bundle = charge_entry(bundle, index)
    entries = [full_reference_entry(bundle, original=original, output=output), charge_bundle]
    # 5. save, compare, record
    saved = output / charge_bundle['file']
    save_and_verify(charge, saved, full)
    return SlicedBundle(entries=entries, audit=audit_bundle(original, full=full, charge=charge, saved=saved))


def build_charge_pack(source: Path, output: Path) -> PackAudit:
    """Build the pack of zero-frequency slices next to a full pack (steps 1 to 6).

    Parameters
    ----------
    source : Path
        Directory of the full pack; it contains ``pack.json``.
    output : Path
        New directory of the charge pack.

    Returns
    -------
    PackAudit
        The content of ``charge-pack-audit.json``.

    Raises
    ------
    ValueError
        If no bundle of the source is on the full frequency grid, or a slice
        is not finite.

    Examples
    --------
    One bundle of two rows on the 65-node grid gives the reference entry and
    the charge entry:

    >>> from tempfile import TemporaryDirectory
    >>> omega = np.linspace(0.0, 1.2, FULL_FREQUENCY_NODES)
    >>> with TemporaryDirectory() as directory:
    ...     source, output = Path(directory) / "full", Path(directory) / "pack"
    ...     source.mkdir()
    ...     np.save(source / "full.npy", np.ones((2, len(omega))))
    ...     bundle = dict(file="full.npy", key=[["a"], 4, list(range(len(omega)))],
    ...                   meta=dict(omega=omega.tolist()))
    ...     _ = (source / "pack.json").write_text(json.dumps(dict(bundles=[bundle])))
    ...     audit = build_charge_pack(source, output)
    ...     entries = json.loads((output / "pack.json").read_text())["bundles"]
    >>> [Path(entry["file"]).name for entry in entries], audit.exact_slice
    (['full.npy', 'charge-0.npy'], True)
    """
    # 1. the full pack
    source_pack = json.loads((source / 'pack.json').read_text())
    output.mkdir(parents=True)
    charge_pack = copy.deepcopy(source_pack)
    charge_pack['bundles'] = []
    audit = []
    skipped = []
    for index, bundle in enumerate(source_pack['bundles']):
        omega_per_ns = bundle['meta']['omega']
        # 2. only the bundles on the full frequency grid; the others are recorded
        if not is_full_grid(omega_per_ns):
            skipped.append(SkippedBundle(
                index=index, file=bundle['file'], frequencies=len(omega_per_ns),
                first_frequency_per_ns=omega_per_ns[0] if omega_per_ns else None))
            continue
        # 3-5. slice, entries, save and compare
        sliced = slice_bundle(bundle, index=index, source=source, output=output)
        charge_pack['bundles'].extend(sliced.entries)
        audit.append(sliced.audit)
    if not audit:
        raise ValueError(f'no bundle on the full {FULL_FREQUENCY_NODES}-frequency grid found')
    # 6. the pack and its audit
    (output / 'pack.json').write_text(json.dumps(charge_pack, indent=2))
    report = PackAudit(
        source_pack_sha256=sha256_of_file(source / 'pack.json'),
        source=str(source), event_input=False, exact_slice=True, audit=audit, skipped=skipped,
    )
    (output / 'charge-pack-audit.json').write_text(json.dumps(asdict(report), indent=2))
    return report


def parse_arguments() -> argparse.Namespace:
    """Read the command line; refuse an output directory that already exists."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True,
                        help='directory of the full order >= 2 pack (contains pack.json)')
    parser.add_argument('--output', type=Path, required=True,
                        help='new directory for the omega = 0 pack')
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f'fresh output required: {args.output} already exists, give a new path')
    return args


def main() -> None:
    """Build the charge pack named on the command line and report its audit."""
    args = parse_arguments()
    report = build_charge_pack(args.source.resolve(), args.output.resolve())
    report_line(json.dumps(asdict(report), indent=2))


if __name__ == '__main__':
    main()
