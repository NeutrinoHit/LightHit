r"""The glass settings that a data bundle records with its tables, and their JSON form.

Why
---
The tables of a data bundle are valid only for the glass sphere and the
resolutions they were built with. The manifests of the routes
(``tables/shower-data.json``, ``tables/muon-data.json``) record them in
``kernel_settings``; a route reads them back into a
:class:`lighthit.transport.KernelConfig` and refuses tables of another
receiver. Two settings are not plain JSON: ``receiver_vertex``, a
:class:`lighthit.receiver_vertex.ReceiverVertexConfig`, and
``first_entry_tables``, a folder that is stored relative to the manifest so
that the bundle can be moved.

Method
------
1. **Decode** (:func:`decode_settings`, :func:`manifest_settings`): a dict
   back into ``ReceiverVertexConfig``, the folder made absolute; the key
   ``scattered_receiver`` of earlier bundles must say ``"first-entry"`` and is
   dropped. A manifest without ``kernel_settings`` describes tables referred to the
   OM centre and is refused.
2. **Encode** (:func:`encode_settings`): the reverse.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from .receiver_vertex import ReceiverVertexConfig

#: The glass data bundle; every table in it is referenced to the first entry into the OM glass.
GLASS_BUNDLE='lighthit-glass-data (export LIGHTHIT_DATA=/path/to/lighthit-glass-data)'


def decode_settings(values: dict | None, base: str | Path) -> dict:
    r"""Step 1: the ``kernel_settings`` of a manifest, ready for ``KernelConfig``.

    Parameters
    ----------
    values : dict or None
        The JSON object ``kernel_settings``.
    base : str or Path
        Folder of the manifest; ``first_entry_tables`` is relative to it.

    Returns
    -------
    dict
        The settings with ``receiver_vertex`` a
        :class:`~lighthit.receiver_vertex.ReceiverVertexConfig`,
        ``first_entry_tables`` an absolute path and ``omega_per_ns``, the
        frequencies of the tables in rad/ns, an array.

    Example
    -------
    >>> settings = decode_settings({'scattered_receiver': 'first-entry',
    ...                             'receiver_vertex': {'angular_pairs': 8}}, '/data/tables')
    >>> sorted(settings), settings['receiver_vertex'].angular_pairs
    (['receiver_vertex'], 8)
    """
    settings=dict(values or {})
    receiver=settings.pop('scattered_receiver','first-entry')
    if receiver!='first-entry':
        raise ValueError(f"tables referenced to the OM {receiver} are not supported; use the "
                         f"glass data bundle {GLASS_BUNDLE}")
    vertex=settings.get('receiver_vertex')
    if vertex is not None:
        settings['receiver_vertex']=ReceiverVertexConfig.from_record(vertex)
    path=settings.get('first_entry_tables')
    if path is not None:
        settings['first_entry_tables']=(Path(base)/path).resolve()
    if settings.get('omega_per_ns') is not None:
        settings['omega_per_ns']=np.asarray(settings['omega_per_ns'],float)
    return settings


def manifest_settings(entries: dict, path: str | Path) -> dict:
    r"""Step 1: the decoded ``kernel_settings`` of the manifest at ``path``.

    Parameters
    ----------
    entries : dict
        The parsed manifest.
    path : str or Path
        Its file.

    Returns
    -------
    dict
        :func:`decode_settings` of ``entries['kernel_settings']``.

    Example
    -------
    >>> manifest_settings({'kernel_settings': {'scattering_degree': 96}}, '/data/tables/shower-data.json')
    {'scattering_degree': 96}
    """
    if 'kernel_settings' not in entries:
        raise ValueError(f"{path} declares no kernel_settings: it belongs to a centre-referenced "
                         f"data bundle, which is not supported; use the glass data bundle {GLASS_BUNDLE}")
    return decode_settings(entries['kernel_settings'],Path(path).parent)


def encode_settings(values: dict | None, base: str | Path) -> dict:
    r"""Step 2: settings as JSON for a manifest in the folder ``base``.

    Parameters
    ----------
    values : dict or None
        Settings as :func:`decode_settings` returns them.
    base : str or Path
        Folder of the manifest.

    Returns
    -------
    dict
        ``receiver_vertex`` as a dict, ``first_entry_tables`` relative to
        ``base``.

    Example
    -------
    >>> encode_settings({'receiver_vertex': ReceiverVertexConfig(), 'first_entry_tables': '/data/q1'},
    ...                 '/data/tables')['first_entry_tables']
    '../q1'
    """
    settings=dict(values or {})
    vertex=settings.get('receiver_vertex')
    if isinstance(vertex,ReceiverVertexConfig):
        settings['receiver_vertex']=vertex.record()
    path=settings.get('first_entry_tables')
    if path is not None:
        settings['first_entry_tables']=os.path.relpath(Path(path).resolve(),Path(base).resolve())
    if settings.get('omega_per_ns') is not None:
        settings['omega_per_ns']=np.asarray(settings['omega_per_ns'],float).tolist()
    return settings
