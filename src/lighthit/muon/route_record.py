"""Metadata of a muon event: settings, work and the limits of the answer.

Why
---
A response must say how it was made: which OMs were computed in detail, which
carry an estimate, with what settings and at what cost. The record is made here
from the finished results, so that the functions of the physics hold none of it.

Notation
--------
==========================  ==================================================================
key                         meaning
==========================  ==================================================================
``fine_charge_mask``        OMs evaluated in detail
``prompt_order1_level``     :data:`ORDER1_DETAILED` or :data:`ORDER1_PREVIEW` for every OM
``batches``                 metadata of the primary and of the secondaries, batch by batch
``smart_screen``            audit of the OM selection
``ballistic``               how order 0 was obtained; ``ballistic_seconds`` its wall time
==========================  ==================================================================

Method
------
1. :func:`event_record` collects the keys above from the results of the steps of
   :mod:`lighthit.muon.joint_muon`.
2. The seconds of the whole event are added by the wrapper
   :func:`lighthit.muon.step_time.timed`.

See docs/muon-route.md.
"""
from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .adaptive_screen import ScreenResult
    from .event_source import DirectLight
    from .settings import JointMuonConfig

ORDER1_PREVIEW = 1
"""Level of the order-1 charge of an OM that carries the preview estimate."""

ORDER1_DETAILED = 2
"""Level of the order-1 charge of an OM evaluated in detail."""


def event_record(config: JointMuonConfig, *, direct: DirectLight, batches: list[dict], selected: ScreenResult,
                 active: np.ndarray) -> dict:
    """Settings, labels of the estimates and limitations of the event response.

    Parameters
    ----------
    config : JointMuonConfig
        Settings of the route; the partition of the packets is not recorded.
    direct : DirectLight
        Order 0, with its method and seconds.
    batches : list of dict
        Metadata of every batch of OMs.
    selected : ScreenResult
        Evaluated OMs and the audit of the selection.
    active : (N,) bool array
        OMs above the threshold.

    Returns
    -------
    dict

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.muon.settings import JointMuonConfig
    >>> selected = SimpleNamespace(evaluated=np.array([True, False]), audit={})
    >>> direct = SimpleNamespace(metadata=dict(ring={}, seconds=.1))
    >>> record = event_record(JointMuonConfig(), direct=direct, batches=[], selected=selected,
    ...                       active=np.array([True, False]))
    >>> record['active_modules'], record['prompt_order1_level']
    (1, [2, 1])
    """
    settings = asdict(config)
    settings.pop('packet_config')
    evaluated = selected.evaluated
    some_estimated = not bool(evaluated.all())
    return dict(
        ballistic_seconds=direct.metadata.get('seconds', 0.),
        config=settings,
        batches=batches,
        smart_screen=selected.audit,
        ballistic=direct.metadata['ring'],
        receiver_reference_by_order={'0': 'first-entry', '1': 'first-entry', '>=2': 'first-entry'},
        fine_charge_mask=evaluated.tolist(),
        active_modules=int(active.sum()),
        inactive_order1_charge_may_be_coarse=some_estimated,
        inactive_ge2_charge_may_be_coarse=some_estimated,
        inactive_scattered_estimate='first-entry cone fluence with arrival-direction moments',
        prompt_order1_level=np.where(evaluated, ORDER1_DETAILED, ORDER1_PREVIEW).tolist(),
        computed_orders=[0, 1, '>=2'],
        ge2_backend=config.ge2_backend,
        source_representation=source_representation(config),
        primary_uid=config.primary_uid,
        limitations=['empirical OM selection, not an inactivity certificate',
                     'finite source bins need response convergence',
                     '>=2 shares existing finite RTE frequency/radial/angular approximations'])


def source_representation(config: JointMuonConfig) -> str:
    """Words for the sources of the secondaries, as recorded in the metadata.

    Example
    -------
    >>> from lighthit.muon.settings import JointMuonConfig
    >>> source_representation(JointMuonConfig())
    'grouped secondary Q1 per packet; joint harmonic bins for >=2 per packet'
    """
    if config.ge2_backend != 'joint':
        return 'local point sources built from the steps, with each scattering order recorded separately'
    order1 = 'grouped secondary Q1 per packet'
    if config.first_source == 'axial':
        order1 = ('grouped secondary Q1 per shower or general packet from first_axial_family_GeV '
                  'and per first_axial_m piece of the other secondary steps along the muon')
    return order1 + '; joint harmonic bins for >=2 per packet'
