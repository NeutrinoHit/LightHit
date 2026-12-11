"""Numerical receiver settings recorded with prepared route data."""
from dataclasses import asdict,is_dataclass
from pathlib import Path
import os
from .receiver_vertex import ReceiverVertexConfig


#: The glass data bundle; every table in it is referenced to the first entry into the OM glass.
GLASS_BUNDLE='lighthit-glass-data (export LIGHTHIT_DATA=/path/to/lighthit-glass-data)'


def decode_settings(values,base):
    """Kernel settings of a data manifest, ready for ``KernelConfig``.

    ``scattered_receiver``, written by earlier bundles, must name the first
    entry into the glass (the only receiver) and is dropped.
    """
    settings=dict(values or {})
    receiver=settings.pop('scattered_receiver','first-entry')
    if receiver!='first-entry':
        raise ValueError(f"tables referenced to the OM {receiver} are not supported; use the "
                         f"glass data bundle {GLASS_BUNDLE}")
    vertex=settings.get('receiver_vertex')
    if vertex is not None:settings['receiver_vertex']=ReceiverVertexConfig(**vertex)
    path=settings.get('first_entry_tables')
    if path is not None:settings['first_entry_tables']=(Path(base)/path).resolve()
    return settings


def manifest_settings(entries,path):
    """Decoded ``kernel_settings`` of the data manifest ``path`` (its parsed ``entries``)."""
    if 'kernel_settings' not in entries:
        raise ValueError(f"{path} declares no kernel_settings: it belongs to a centre-referenced "
                         f"data bundle, which is not supported; use the glass data bundle {GLASS_BUNDLE}")
    return decode_settings(entries['kernel_settings'],Path(path).parent)


def encode_settings(values,base):
    settings=dict(values or {})
    vertex=settings.get('receiver_vertex')
    if is_dataclass(vertex):settings['receiver_vertex']=asdict(vertex)
    path=settings.get('first_entry_tables')
    if path is not None:settings['first_entry_tables']=os.path.relpath(Path(path).resolve(),Path(base).resolve())
    return settings
