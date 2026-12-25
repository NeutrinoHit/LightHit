"""Public entry points for time-dependent light transport and detector response.

Why
---
The package namespace exposes the objects needed to define a detector and
source, prepare transport and present the resulting optical signal.

Notation
--------
================  ========================  ==============
Quantity          Public field              Unit
================  ========================  ==============
Wavelength        ``wavelength_nm``         nm
OM position       ``positions_m``           m
OM clock origin   ``time_origin_ns``        ns
Detector charge   ``charge_pe``             photoelectrons
================  ========================  ==============

OM is an optical module. Orders 0, 1 and >=2 describe direct, singly
scattered and multiply scattered light.

Method
------
1. Define water with ``Medium``, ``synthetic_medium`` or ``SpectralMedium``.
   ``HenyeyGreenstein``, ``Rayleigh``, ``FournierForand``,
   ``TabulatedPhaseFunction`` and their ``Mixture`` are the ``PhaseFunction``
   objects that say where the scattered light goes.
   ``WavelengthQuadrature`` specifies the spectral integral. ``DetectorArray``
   and ``SphereSurface`` describe the OMs and their receiving surface.
   ``GeometryRegion``, ``DetectorGeometrySummary``, ``describe_geometry`` and
   ``point_source_radial_range`` describe the detector and table extent.
   ``baikal_model`` supplies all of them for Baikal-GVD, the default;
   ``load_model`` reads a stored ``BGVDModel`` with its tabulated
   ``OMResponse`` and ``load_bgvd_model`` the files of ``bgvd_model``.
2. Place a source with ``SourcePose`` and use an ``IsotropicFlash``,
   ``CherenkovTrack``, ``G4Shower``, ``SyntheticShower`` or the underlying
   ``SpectralLightElements``. ``ShowerBasis`` describes the angular basis.
3. Run ``TransportKernel`` with a ``KernelConfig``, or use ``build`` to prepare
   the tables up front. ``Ge2KernelStore`` holds the reusable multiple-
   scattering kernels. ``CacheProgress``, ``CacheBuildEntry`` and
   ``CacheBuildReport`` expose table preparation to callers. For lower-level
   calculations, ``PointGreenSolver``, ``SolverSettings`` and ``GreenResult``
   expose the point Green function and ``single_scattering_rate`` gives the
   one-scatter contribution. ``MuonTransport`` and ``MuonData`` expose the
   throughgoing-track route and its tables.
4. Read the order-resolved ``TransportResponse``, ``HybridTransportResponse``
   and ``TransportComponent``. ``PromptConfig`` and ``PromptTransportResponse``
   expose the prompt calculation and ``OrderNotComputedError`` signals a
   request for an unavailable order. ``viewer_payload``, ``merge_event_viewers``
   and ``write_event_viewer`` prepare one or more events for display.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .muon import MuonData, MuonTransport

from ._version import VERSION as __version__
from .phase_functions import (PhaseFunction, HenyeyGreenstein, Rayleigh, FournierForand,
                              TabulatedPhaseFunction, Mixture)
from .emission import EmissionFunction, EmissionTable, GaussianEmission, LambertianEmission
from .medium import Medium, synthetic_medium
from .model import DetectorArray, SpectralMedium, WavelengthQuadrature
from .receiver import SphereSurface
from .geometry import (GeometryRegion, DetectorGeometrySummary,
                       describe_geometry, point_source_radial_range)
from .green import PointGreenSolver, SolverSettings, GreenResult
from .single import single_scattering_rate
from .sources import (SourcePose, IsotropicFlash, DirectedFlash, CherenkovTrack, G4Shower,
                      SpectralLightElements, SyntheticShower)
from .transport import (KernelConfig, CacheProgress, CacheBuildEntry,
                        CacheBuildReport, TransportKernel, TransportResponse,
                        HybridTransportResponse,
                        TransportComponent)
from .prompt import PromptConfig
from .prompt_response import PromptTransportResponse, OrderNotComputedError
from .shower_basis import ShowerBasis
from .ge2_kernel_store import Ge2KernelStore
from .bgvd import BGVDModel, OMResponse, load_bgvd_model, load_model
from .baikal import baikal_model
from .api import build
from .viewer import viewer_payload, merge_event_viewers, write_event_viewer

__all__ = [
    "PhaseFunction", "HenyeyGreenstein", "Rayleigh", "FournierForand", "TabulatedPhaseFunction", "Mixture",
    "LambertianEmission", "GaussianEmission", "EmissionTable", "EmissionFunction",
    "Medium", "synthetic_medium", "DetectorArray", "SpectralMedium", "SphereSurface",
    "GeometryRegion", "DetectorGeometrySummary", "describe_geometry",
    "point_source_radial_range",
    "WavelengthQuadrature", "PointGreenSolver", "SolverSettings", "GreenResult",
    "single_scattering_rate", "SourcePose", "IsotropicFlash", "DirectedFlash", "CherenkovTrack",
    "G4Shower", "SyntheticShower", "SpectralLightElements", "KernelConfig",
    "ShowerBasis", "Ge2KernelStore",
    "CacheProgress", "CacheBuildEntry", "CacheBuildReport", "TransportKernel",
    "TransportResponse", "HybridTransportResponse", "TransportComponent",
    "PromptConfig", "PromptTransportResponse", "OrderNotComputedError",
    "BGVDModel", "OMResponse", "baikal_model", "load_bgvd_model", "load_model", "build", "viewer_payload",
    "merge_event_viewers", "write_event_viewer", "MuonTransport", "MuonData", "Detector",
]


def __getattr__(name: str) -> type:
    """Import the muon route and the detector on demand so other routes can load on their own."""
    if name == "Detector":
        from .detector import Detector
        return Detector
    if name in ("MuonTransport", "MuonData"):
        from . import muon
        return getattr(muon, name)
    raise AttributeError(f"module 'lighthit' has no attribute {name!r}")

