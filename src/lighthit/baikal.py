r"""Baikal-GVD: the default water, optical module and array of LightHit.

Why
---
Scattered light needs tables, and the tables belong to one water and one
optical module (OM). This module names that pair, so that the package, its
examples and the tables all use the same one. A later measurement of the water
becomes another name, never other numbers under an old name.

Notation
--------
==========================  ==========================  =====  =================================
symbol                      code                        unit   meaning
==========================  ==========================  =====  =================================
:math:`\lambda`             ``wavelength_nm``           nm     wavelength
:math:`\mu_a, \mu_s`        ``absorption_per_m``,       1/m    absorption and scattering
                            ``scattering_per_m``               coefficients
:math:`g`                   ``mean_scattering_cosine``  1      parameter of Henyey-Greenstein
:math:`a`                   ``radius_m``                m      radius of the glass sphere
:math:`p_n`                 ``angular_parameters``      1      angular response of the OM
:math:`E, T`                ``efficiency``,             1      photocathode, glass with gel
                            ``transmission``
:math:`R`                   ``RING_RADIUS_M``           m      ring of strings of a cluster
:math:`D`                   ``CLUSTER_SPACING_M``       m      distance between neighbouring clusters
==========================  ==========================  =====  =================================

Method
------
1. Read the record ``assets/<name>.json``: water, OM and where they come from
   (:func:`record`).
2. Water: a :class:`~lighthit.SpectralMedium`, linear between the wavelengths.
3. OM: an :class:`~lighthit.OMResponse`, a sphere of radius :math:`a` with the
   effective area :math:`\pi a^2`.
4. Array (:func:`positions_m`): string 1 in the centre of the cluster, seven
   strings on a ring of radius :math:`R`, 36 OMs on a string; the clusters
   stand on a triangular lattice with the step :math:`D`.

Approximations: the array is regular. In the telescope the strings of a ring
stand 54 to 64 m from the central one and the neighbouring clusters 200 to
290 m apart (median positions of the season of 2021). Tables do not depend on
the positions: ``dataclasses.replace(model, detector=...)`` takes your own.
"""
from functools import cache
from importlib.resources import files
import json

import numpy as np

from .bgvd import BGVDModel, OMResponse
from .model import DetectorArray, SpectralMedium
from .receiver import SphereSurface

#: Name of the default model: water and OM of the package ``bgvd-model`` 0.2.1,
#: with the array of the season of 2021.
DEFAULT_MODEL = "baikal-2021"
#: Strings of a cluster: one in the centre and seven on the ring.
STRINGS = 8
#: OMs on a string.
MODULES = 36
#: Radius of the ring of strings, m; the measured distances are 54 to 64 m.
RING_RADIUS_M = 60.0
#: Distance between neighbouring OMs of a string, m; the measured median is 15.0 m.
MODULE_SPACING_M = 15.0
#: Distance between neighbouring clusters, m; the measured ones are 200 to 290 m.
CLUSTER_SPACING_M = 250.0


@cache
def record(name: str = DEFAULT_MODEL) -> dict:
    """The stored water and OM called ``name``, with their provenance.

    Example
    -------
    >>> record()["om"]["radius_m"]
    0.216
    >>> record("another-lake")
    Traceback (most recent call last):
    ...
    ValueError: unknown Baikal model 'another-lake'; known: baikal-2021
    """
    folder = files("lighthit").joinpath("assets")
    known = sorted(path.name.removesuffix(".json") for path in folder.iterdir()
                   if path.name.startswith("baikal-") and path.name.endswith(".json"))
    if name not in known:
        raise ValueError(f"unknown Baikal model {name!r}; known: {', '.join(known)}")
    return json.loads(folder.joinpath(f"{name}.json").read_text(encoding="utf-8"))


def cluster_centres_m(clusters: int = 1) -> np.ndarray:
    r"""Centres of the clusters, m, shape ``(clusters, 2)``: a triangular lattice from its centre outwards.

    The points :math:`D\,(i + j/2,\ j\sqrt3/2)` with integer :math:`i, j`, ordered by the
    distance from the origin and, at one distance, by the azimuth from 0 to :math:`2\pi`.

    Example
    -------
    >>> cluster_centres_m(3).round(1).tolist()
    [[0.0, 0.0], [250.0, 0.0], [125.0, 216.5]]
    """
    reach = int(np.ceil(np.sqrt(clusters)))         # (2 reach + 1)^2 points hold the nearest ones
    i, j = (axis.ravel() for axis in np.mgrid[-reach:reach + 1, -reach:reach + 1])
    step = np.column_stack((i + j / 2, j * np.sqrt(3) / 2))
    distance2 = i * i + i * j + j * j               # squared distance in units of D^2, an integer
    azimuth = np.arctan2(step[:, 1], step[:, 0]) % (2 * np.pi)
    return CLUSTER_SPACING_M * step[np.lexsort((azimuth, distance2))[:clusters]]


def positions_m(clusters: int = 1) -> np.ndarray:
    r"""Positions of the OMs of a regular array, m, shape ``(288 clusters, 3)``.

    OM :math:`m` of string :math:`s` of cluster :math:`c` stands at
    :math:`\mathbf R_c + (\rho_s\cos\varphi_s,\ \rho_s\sin\varphi_s,\ (m - 17.5)\,h)`:
    :math:`\mathbf R_c` from :func:`cluster_centres_m`, :math:`\rho_0 = 0`, then :math:`\rho_s = R` and
    :math:`\varphi_s = 2\pi(s-1)/7`. The origin is the centre of the first cluster.

    Example
    -------
    >>> positions_m().shape
    (288, 3)
    >>> positions_m()[36].tolist()    # the lowest OM of the first string of the ring
    [60.0, 0.0, -262.5]
    """
    azimuth = 2 * np.pi * np.arange(STRINGS - 1) / (STRINGS - 1)
    strings_m = np.vstack(([0.0, 0.0], RING_RADIUS_M * np.column_stack((np.cos(azimuth), np.sin(azimuth)))))
    heights_m = (np.arange(MODULES) - (MODULES - 1) / 2) * MODULE_SPACING_M
    cluster, string, module = _numbers(clusters)
    return np.column_stack((cluster_centres_m(clusters)[cluster] + strings_m[string], heights_m[module]))


def _numbers(clusters: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cluster, string and module of every OM, all from zero; the module runs fastest."""
    if clusters < 1:
        raise ValueError("the array needs at least one cluster")
    shape = (clusters, STRINGS, MODULES)
    return np.unravel_index(np.arange(np.prod(shape)), shape)


def baikal_model(name: str = DEFAULT_MODEL, *, clusters: int = 1) -> BGVDModel:
    """Water, OM and a regular array of Baikal-GVD: the default model of LightHit.

    Parameters
    ----------
    name : str
        The stored water and OM (:func:`record`).
    clusters : int
        Number of clusters of 288 OMs.

    Returns
    -------
    BGVDModel
        A model that can be saved, given tables and used by :class:`~lighthit.Detector`.

    Example
    -------
    >>> model = baikal_model()
    >>> len(model.detector), model.medium.band(490.0).absorption_per_m
    (288, 0.042)
    """
    # 1. The stored record.
    stored = record(name)
    water, om = stored["water"], stored["om"]

    # 2. Water.
    medium = SpectralMedium(
        wavelength_nm=water["wavelength_nm"], absorption_per_m=water["absorption_per_m"],
        scattering_per_m=water["scattering_per_m"], phase_index=water["phase_index"],
        group_index=water["group_index"], g=water["mean_scattering_cosine"],
        provenance=f"{name}: {stored['source']}")

    # 3. OM.
    response = OMResponse(
        angular_parameters=om["angular_parameters"],
        efficiency_wavelength_nm=om["efficiency_wavelength_nm"], efficiency=om["efficiency"],
        transmission_wavelength_nm=om["transmission_wavelength_nm"], transmission=om["transmission"])
    angular, spectral = response.functions()

    # 4. Array.
    positions = positions_m(clusters)
    cluster, string, module = _numbers(clusters)
    detector = DetectorArray(
        positions_m=positions, orientations=np.tile([0.0, 0.0, -1.0], (len(positions), 1)),
        effective_area_m2=np.pi * om["radius_m"] ** 2,
        angular_acceptance=angular, spectral_efficiency=spectral,
        receiver_surface=SphereSurface(om["radius_m"]),
        identifiers={"cluster_id": cluster, "string_id": string, "module_id": module},
        provenance=f"{name}: regular array of {clusters} cluster(s)")
    return BGVDModel(medium=medium, detector=detector, dataset=name, fingerprint="", om_response=response)
