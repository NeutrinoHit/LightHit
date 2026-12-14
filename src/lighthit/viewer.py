r"""Pack a detector response into a portable event viewer.

Why
---
A stored Geant4 shower, a fitted track and a point flash share a detector
geometry and the same three response columns. The payload preserves the
signed Fourier-inversion bins. The page uses a signed-log colour transform
for display, leaving the stored values intact.

Notation
--------
====================  ==========================  ==============
Symbol                Payload field               Unit
====================  ==========================  ==============
:math:`\mathbf{x}_d`  ``positions_m``             m
:math:`t_{0,d}`       ``time_origin_ns``          ns
:math:`\Delta t_b`    ``relative_time_edges_ns``  ns
:math:`H_{d,b,o}`     ``components``              photoelectrons
:math:`Q_{d,o}`       ``charge_components``       photoelectrons
====================  ==========================  ==============

Method
------
1. Record the detector and its shared time edges. The absolute edge of bin
   :math:`b` on OM :math:`d` is :math:`t_{0,d}+\Delta t_b`.
2. Put the response on that grid, with direct, single and multiple scattering
   in separate columns. Add source markers and optional timing on the
   detector clock. The timing animates a moving track head or growing shower
   spindle. Older payloads without source timing stay valid and static.
3. Check geometry, time edges, the dimensions and finiteness of event arrays,
   and source positions, directions and clocks. Uncomputed order columns
   carry zero placeholders. A validated payload can be written as JSON or
   embedded in the standalone page.

Source axes and timing are display approximations. See ``docs/viewer.md``
for the field layout and display conventions.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
import json

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS


if TYPE_CHECKING:
    from .prompt_response import PromptTransportResponse
    from .transport import HybridTransportResponse, TransportResponse


SCHEMA = "lighthit/event-viewer/1"

AXIAL_DISPLAY_BINS = 48
TRACK_DISPLAY_SAMPLES = 64
SPINDLE_LIGHT_QUANTILES = (0.005, 0.995)
MIN_DISPLAY_HALF_LENGTH_M = 1.0
MIN_FRONT_SLOPE_NS_PER_M = 1e-6
MIN_TRACK_VARIANCE_M2 = 1e-24
DIRECTION_NORM_ATOL = 1e-10

# Slots on the wire represent 0, 1 and 2 or more scatters.
ORDER_SLOTS = (0, 1, 2)



def _identifier(detector, *names, default):
    for name in names:
        if name in detector.identifiers:
            return np.asarray(detector.identifiers[name]).tolist()
    return np.asarray(default, int).tolist()


def _weighted_median(values, weights):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def source_timing(elements: object, centre_m: ArrayLike, axis: ArrayLike, half_m: float,
                  bins: int = AXIAL_DISPLAY_BINS) -> dict[str, list[float]] | None:
    """Axial emission timing of light elements, for the viewer animation.

    Returns ``s_m`` (bin centres along ``axis`` from ``centre_m``), ``t_ns``
    (emission time on the detector clock) and ``weight`` (relative photon
    yield, maximum 1).  The time is a weighted straight-line fit of the
    light-weighted median emission time of each bin against ``s``: a
    relativistic source is a front moving along its axis, and the fit keeps
    that front monotonic. Spectral ``coefficient0``
    is already integrated over each step and is used without another length
    factor. Display data only.

    Parameters
    ----------
    elements : object
        Emitting steps with midpoints in m, start and end times in ns,
        and either photons or the integrated zeroth spectral coefficient.
    centre_m, axis : (3,) array-like
        Reference position in m and axial direction.
    half_m : float
        Half-length of the displayed axis in m.
    bins : int
        Axial histogram resolution shared with the header-based markers.

    Returns
    -------
    dict or None
        Axial coordinates, fitted times and normalized bin weights, or
        None when the light occupies fewer than two bins.

    Example
    -------
    >>> steps = SimpleNamespace(midpoints_m=np.array([[0., 0., 0.], [2., 0., 0.]]),
    ...     photons=[1., 1.], start_ns=[0., 2.], end_ns=[0., 2.])
    >>> timing = source_timing(steps, centre_m=[1., 0., 0.], axis=[1., 0., 0.],
    ...                        half_m=1., bins=2)
    >>> timing["s_m"], timing["weight"]
    ([-0.5, 0.5], [1.0, 1.0])
    """
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    along_m = (elements.midpoints_m - np.asarray(centre_m, float)) @ axis
    photons = (np.asarray(elements.photons, float) if hasattr(elements, "photons")
               else np.asarray(elements.coefficient0, float))
    time_ns = 0.5 * (np.asarray(elements.start_ns, float) + np.asarray(elements.end_ns, float))
    edges = np.linspace(-half_m, half_m, bins + 1)
    index = np.clip(np.digitize(along_m, edges) - 1, 0, bins - 1)
    weight = np.bincount(index, photons, bins)
    if np.count_nonzero(weight) < 2:
        return None
    centres = 0.5 * (edges[1:] + edges[:-1])
    filled = weight > 0
    mean_along_m = np.bincount(index, photons * along_m, bins)[filled] / weight[filled]
    # The median keeps the front on the prompt light: a percent of light emitted
    # microseconds later (decays, slow hadrons, captures) moves a mean by far
    # more than the front itself and can turn the fitted slope around.
    median_time_ns = np.array([_weighted_median(time_ns[index == b], photons[index == b])
                            for b in np.flatnonzero(filled)])
    slope, offset = np.polyfit(mean_along_m, median_time_ns, 1, w=np.sqrt(weight[filled]))
    if abs(slope) < MIN_FRONT_SLOPE_NS_PER_M:  # all light in one instant: fall back to a beta = 1 front
        slope = 1.0 / C_VACUUM_M_PER_NS
    return {"s_m": centres.tolist(), "t_ns": (offset + slope * centres).tolist(),
            "weight": (weight / weight.max()).tolist()}


def _display_source(source):
    """Portable viewer description for public source objects we can show exactly."""
    if source is None:
        return []
    from .sources import (CherenkovTrack, G4Shower, IsotropicFlash,
                          SyntheticShower)
    if isinstance(source, IsotropicFlash):
        return [{"type": "point", "position_m": source.position_m.tolist(),
                 "time_ns": float(source.time_ns), "label": "isotropic flash"}]
    if isinstance(source, CherenkovTrack):
        direction = np.asarray(source.direction, float)
        direction /= np.linalg.norm(direction)
        half = float(source.length_m) / 2
        along = np.linspace(-half, half, TRACK_DISPLAY_SAMPLES)
        return [{"type": "axis", "shape": "track",
                 "position_m": (np.asarray(source.start_m, float)
                                + half * direction).tolist(),
                 "direction": direction.tolist(), "extent_m": half,
                 "label": "Cherenkov track",
                 "timing": {"s_m": along.tolist(),
                            "t_ns": (source.time_ns + (along + half)
                                     / (source.beta * C_VACUUM_M_PER_NS)).tolist(),
                            "weight": [1.0] * len(along)}}]
    if isinstance(source, (G4Shower, SyntheticShower)):
        display = {"type": "axis", "shape": "spindle",
                   "position_m": source.centroid_m.tolist(),
                   "direction": source.principal_axis.tolist(),
                   "extent_m": float(source.extent_m),
                   "label": ("G4 shower" if isinstance(source, G4Shower)
                             else "synthetic shower")}
        timing = source_timing(source.elements, centre_m=source.centroid_m,
                               axis=source.principal_axis, half_m=source.extent_m)
        if timing is not None:
            display["timing"] = timing
        return [display]
    return []


def _display_track_uid(metadata):
    """Read an actual selected UID, including nested hybrid response metadata."""
    metadata = metadata or {}
    values = []
    basis = metadata.get("ge2_basis")
    automatic = metadata.get("automatic_track_selection")
    if isinstance(basis, dict):
        values.append(basis.get("track_uid"))
    values.append(metadata.get("track_uid"))
    if isinstance(automatic, dict):
        values.extend(automatic.get(key) for key in ("track_uid", "primary_uid", "uid"))
    for value in values:
        if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
            return int(value)
    return None


def _display_primary_track(source, track_uid):
    """Fit a display axis and clock using only the selected track's elements.

    This is a straight-axis animation, not an integration of the broken G4
    trajectory. Neither secondary emission times nor secondary yield influence
    its geometry or head timing; all physics arrays remain untouched.
    """
    elements = getattr(source, "elements", source)
    if elements is None or not hasattr(elements, "uid"):
        return None
    selected = np.asarray(elements.uid) == track_uid
    if not np.any(selected):
        return None
    chords = _track_chords(elements, selected)
    midpoints_m = chords.midpoints_m()
    # C0 already includes step length; a second length factor biases the fit.
    weights = (np.asarray(elements.photons, float)[selected] if hasattr(elements, "photons")
               else np.asarray(elements.coefficient0, float)[selected])
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        return None
    guide = _fit_track_axis(chords, midpoints_m, weights)
    if guide is None:
        return None
    timing = _primary_timing(elements, selected, guide, midpoints_m=midpoints_m, weights=weights)
    display = {"type": "axis", "shape": "track", "label": "G4 track",
               "track_uid": int(track_uid), "position_m": guide.centre_m.tolist(),
               "direction": guide.direction.tolist(), "extent_m": guide.half_m}
    if timing is not None:
        display["timing"] = timing
    return display


@dataclass(frozen=True)
class _TrackChords:
    starts_m: np.ndarray
    ends_m: np.ndarray
    directions: np.ndarray

    def midpoints_m(self):
        return 0.5 * (self.starts_m + self.ends_m)

    def endpoint_projections_m(self, origin_m, direction):
        return (np.concatenate((self.starts_m, self.ends_m)) - origin_m) @ direction


@dataclass(frozen=True)
class _AxisGuide:
    centre_m: np.ndarray
    direction: np.ndarray
    half_m: float


def _track_chords(elements, selected):
    """The selected Geant4 track segments, before fitting a straight axis."""
    starts_m = np.asarray(elements.start_m, float)[selected]
    directions = np.asarray(elements.direction, float)[selected]
    lengths_m = np.asarray(elements.length_m, float)[selected]
    return _TrackChords(starts_m, starts_m + lengths_m[:, None] * directions, directions)


def _fit_track_axis(chords, midpoints_m, weights):
    """Light-weighted principal axis spanning the projected track endpoints."""
    share = weights / weights.sum()
    centre_m = np.sum(share[:, None] * midpoints_m, axis=0)
    offset_m = midpoints_m - centre_m
    covariance_m2 = np.einsum("i,ij,ik->jk", share, offset_m, offset_m)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_m2)
    mean_direction = np.sum(share[:, None] * chords.directions, axis=0)
    axis = (mean_direction if np.max(np.abs(eigenvalues)) <= MIN_TRACK_VARIANCE_M2
            else eigenvectors[:, np.argmax(eigenvalues)])
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm == 0:
        return None
    axis = axis / norm
    if axis @ mean_direction < 0:
        axis = -axis
    along_m = chords.endpoint_projections_m(centre_m, axis)
    low_m, high_m = float(along_m.min()), float(along_m.max())
    half_m = 0.5 * (high_m - low_m)
    if half_m <= 0:
        return None
    # Centre the marker on its projected endpoints, which can be asymmetric.
    centre_m = centre_m + 0.5 * (low_m + high_m) * axis
    return _AxisGuide(centre_m, axis, half_m)


def _primary_timing(elements, selected, guide, *, midpoints_m, weights):
    """Fit the emission clock from the primary track's own light."""
    timing_elements = SimpleNamespace(
        midpoints_m=midpoints_m, photons=weights,
        start_ns=np.asarray(elements.start_ns, float)[selected],
        end_ns=np.asarray(elements.end_ns, float)[selected])
    return source_timing(timing_elements, centre_m=guide.centre_m,
                         axis=guide.direction, half_m=guide.half_m)


def _axis_marker(guide, *, shape, label, timing):
    """Encode a straight display marker and its optional emission clock."""
    display = {"type": "axis", "shape": shape, "label": label,
               "position_m": guide.centre_m.tolist(), "direction": guide.direction.tolist(),
               "extent_m": guide.half_m}
    if timing is not None:
        display["timing"] = timing
    return display


def _weighted_quantiles(values, weights, quantiles):
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return np.interp(np.asarray(quantiles) * cumulative[-1], cumulative, values[order])


def _display_spindle(elements, label):
    """Shower display axis from its own light elements.

    The centre and axis are the light-weighted centroid and principal axis of
    the steps, oriented along the mean step direction; the spindle spans the
    central 99 % of the light along that axis, so a few stray steps do not
    stretch it.  Timing is the straight-front fit of :func:`source_timing`.
    """
    if elements is None or not len(getattr(elements, "length_m", ())):
        return None
    weights = np.asarray(elements.coefficient0, float)
    if not np.isfinite(weights).all() or np.any(weights < 0) or weights.sum() <= 0:
        return None
    from .sources import light_axis
    light = light_axis(elements)
    centre, axis = light.centre_m, light.direction
    along = (elements.midpoints_m - centre) @ axis
    low, high = _weighted_quantiles(along, weights, SPINDLE_LIGHT_QUANTILES)
    half = max(0.5 * float(high - low), MIN_DISPLAY_HALF_LENGTH_M)
    centre = centre + 0.5 * float(low + high) * axis
    display = {"type": "axis", "shape": "spindle", "label": str(label),
               "position_m": centre.tolist(), "direction": axis.tolist(), "extent_m": half}
    timing = source_timing(elements, centre_m=centre, axis=axis, half_m=half)
    if timing is not None:
        display["timing"] = timing
    return display


def _display_item(source):
    """Display one source: an event component, raw light elements or a public type."""
    from .event import SourceComponent
    from .sources import SpectralLightElements
    if isinstance(source, SourceComponent):
        if source.kind == "muon":
            track = _display_primary_track(source.source, int(source.primary_uid))
            if track is not None:
                track["label"] = source.label or "muon track"
                return [track]
            return []
        spindle = _display_spindle(source.source, source.label or "shower")
        return [spindle] if spindle is not None else []
    if isinstance(source, SpectralLightElements):
        spindle = _display_spindle(source, "shower")
        return [spindle] if spindle is not None else []
    return _display_source(source)


def _header_roots(header, count):
    """Primary-particle indices of each of ``count`` components, or None."""
    if not isinstance(header, dict):
        return None
    parts, particles = header.get("parts"), header.get("particles")
    if (not isinstance(parts, list) or len(parts) != count or not isinstance(particles, list)
            or header.get("vertex_m") is None):
        return None
    roots = [part.get("roots") if isinstance(part, dict) else None for part in parts]
    if not all(isinstance(r, list) and r and all(isinstance(i, int) and 0 <= i < len(particles)
                                                 for i in r) for r in roots):
        return None
    return roots


def _display_from_header(component, roots, header, bins=AXIAL_DISPLAY_BINS):
    """Display axis of an event component from the event header, without a fit.

    The axis starts at the vertex and points along the summed momentum of the
    component's primary particles (energy times direction: they are
    relativistic); its front leaves the vertex at ``vertex_ns`` (default 0,
    the start of the stored steps) and moves at the speed of light. The
    extent and the light profile along the axis come from the component's own
    steps: a muon track spans the steps of its primary only, a shower the
    central 99 % of its light. Display data only.
    """
    vertex_m = np.asarray(header["vertex_m"], float)
    start_ns = float(header.get("vertex_ns", 0.0))
    axis = _primary_momentum_direction(header["particles"], roots)
    if axis is None:
        return None
    light = _project_component_light(component, vertex_m, axis)
    if light is None:
        return None
    half_m = max(0.5 * (float(light.high_m) - light.low_m), MIN_DISPLAY_HALF_LENGTH_M)
    middle_m = light.low_m + half_m
    guide = _AxisGuide(vertex_m + middle_m * axis, axis, half_m)
    timing = _vertex_timing(light, guide, middle_m=middle_m, start_ns=start_ns, bins=bins)
    is_muon = component.kind == "muon"
    display = _axis_marker(guide, shape="track" if is_muon else "spindle",
                           label=str(component.label or component.kind), timing=timing)
    if is_muon:
        display["track_uid"] = int(component.primary_uid)
    return display


@dataclass(frozen=True)
class _ProjectedLight:
    along_m: np.ndarray
    weights: np.ndarray
    low_m: float
    high_m: float


def _primary_momentum_direction(particles, roots):
    """Direction of the total relativistic momentum of the component roots."""
    momentum = np.sum([float(particles[i]["energy_GeV"]) * np.asarray(particles[i]["direction"], float)
                       for i in roots], axis=0)
    norm = np.linalg.norm(momentum)
    if not np.isfinite(norm) or norm == 0:
        return None
    return momentum / norm


def _project_component_light(component, vertex_m, axis):
    """Project the emitting steps onto the primary direction from the vertex."""
    elements = getattr(component.source, "elements", component.source)
    if component.kind == "muon":
        selected = np.asarray(elements.uid) == int(component.primary_uid)
        if not np.any(selected):
            return None
        chords = _track_chords(elements, selected)
        along_m = (chords.midpoints_m() - vertex_m) @ axis
        weights = np.asarray(elements.coefficient0, float)[selected]
        high_m = float(np.max(chords.endpoint_projections_m(vertex_m, axis)))
        return _ProjectedLight(along_m=along_m, weights=weights, low_m=0.0, high_m=high_m)
    along_m = (np.asarray(elements.midpoints_m, float) - vertex_m) @ axis
    weights = np.asarray(elements.coefficient0, float)
    if weights.sum() <= 0:
        return None
    low_m, high_m = _weighted_quantiles(along_m, weights, SPINDLE_LIGHT_QUANTILES)
    return _ProjectedLight(along_m=along_m, weights=weights, low_m=max(float(low_m), 0.0),
                           high_m=high_m)


def _vertex_timing(light, guide, *, middle_m, start_ns, bins):
    """Assign times to a front moving at c, with axial light as its profile."""
    edges_m = np.linspace(-guide.half_m, guide.half_m, bins + 1)
    centres_m = 0.5 * (edges_m[1:] + edges_m[:-1])
    index = np.clip(np.digitize(light.along_m - middle_m, edges_m) - 1, 0, bins - 1)
    weight = np.bincount(index, light.weights, bins)
    return {"s_m": centres_m.tolist(),
            "t_ns": (start_ns + (middle_m + centres_m) / C_VACUUM_M_PER_NS).tolist(),
            "weight": (weight / weight.max()).tolist()}


def _display_sources(source, metadata, header=None):
    """Display markers of the sources, and a selected primary muon on its own.

    ``source`` is one object or a list.  Event components (and a list) are
    shown as given: a muon component as its own straight track, a shower as a
    spindle.  With an event ``header`` (vertex and primary particles, one
    ``parts`` record per component) their axes and clocks come from the
    primaries; otherwise they are fitted to the steps.  For a single other
    object a primary muon named in the response metadata is shown as a track
    independently of its secondary light.
    """
    from .event import SourceComponent
    items = list(source) if isinstance(source, (list, tuple)) else [source]
    components = [item for item in items if isinstance(item, SourceComponent)]
    roots = _header_roots(header, len(components)) if components else None
    if roots is not None:
        shown, which = [], iter(roots)
        for item in items:
            display = (_display_from_header(item, next(which), header)
                       if isinstance(item, SourceComponent) else None)
            shown.extend([display] if display is not None else _display_item(item))
        return shown
    if isinstance(source, (list, tuple)):
        return [display for item in source for display in _display_item(item)]
    if isinstance(source, SourceComponent):
        return _display_item(source)
    track_uid = _display_track_uid(metadata)
    if track_uid is not None:
        track = _display_primary_track(source, track_uid)
        if track is not None:
            automatic = (metadata or {}).get("automatic_track_selection")
            if (isinstance(automatic, dict)
                    and automatic.get("reason") == "dominant_straight_muon"):
                track["label"] = "G4 muon track"
            return [track]
    return _display_item(source)


def viewer_payload(response: TransportResponse | HybridTransportResponse | PromptTransportResponse,
                   *, source: object = None, event_id: str = "event", label: str | None = None,
                   detector_label: str = "detector", header: dict | None = None) -> dict:
    """Convert one :class:`TransportResponse` into portable viewer data.

    Parameters
    ----------
    response : TransportResponse, HybridTransportResponse or PromptTransportResponse
        Detector response with per-OM clock origins and scattering-order arrays.
    source : object or list, optional
        A :class:`lighthit.event.SourceComponent` (a muon becomes a straight
        track fitted to its own steps, a shower a spindle), spectral light
        elements (a spindle), a Cherenkov track, a Geant4 or synthetic shower,
        or an isotropic flash. Unknown source types remain fully viewable as
        detector responses; only the optional source marker is omitted.
    event_id, label, detector_label : str, optional
        Event identifier and display labels. The event label defaults to its
        identifier. The generic identifiers suit a single-event view.
    header : dict, optional
        Event header of stored steps, with ``vertex_m``, optional
        ``vertex_ns``, ``particles`` with ``direction`` and ``energy_GeV``,
        and one ``parts`` record with ``roots`` per component, in order.
        Components are then drawn from their primary particles, starting
        at the vertex, instead of axes fitted to the steps.

    Returns
    -------
    dict
        Validated payload. Additional events can be appended to the returned
        ``events`` list before passing it to :func:`write_event_viewer`.

    Example
    -------
    >>> viewer_payload(_example_response(), event_id="flash")["events"][0]["label"]
    'flash'
    """
    # 1. Describe the detector and its shared readout grid.
    detector = _detector_payload(response.detector, detector_label)
    readout = {"relative_time_edges_ns": response.relative_time_edges_ns.tolist()}

    # 2. Record the event's bins, charges and source markers.
    event = _event_payload(response, source=source, event_id=event_id, label=label, header=header)
    payload = {"schema": SCHEMA,
               "units": {"position": "m", "time": "ns", "signal": "photoelectrons"},
               "detector": detector, "readout": readout, "events": [event]}

    # 3. Check the portable representation.
    return validate_event_viewer(payload)


def _detector_payload(detector, label):
    """Encode OM positions and integer identifiers in detector order."""
    count = len(detector.positions_m)
    return {
        "label": str(label),
        "positions_m": detector.positions_m.tolist(),
        "cluster_id": _identifier(detector, "cluster_id", "cluster", default=np.zeros(count, int)),
        "string_id": _identifier(detector, "string_id", "string", "subcluster",
                                 default=np.zeros(count, int)),
        "module_id": _identifier(detector, "module_id", "module", "channel", default=np.arange(count)),
    }


def _event_payload(response, *, source, event_id, label, header):
    """Encode one event in a common three-column scattering-order layout."""
    orders = list(getattr(response, "computed_orders", ORDER_SLOTS))
    if orders != list(ORDER_SLOTS):
        bins, charges, orders = response.viewer_components()
    else:
        bins = response.components_pe
        charges = response.charge_components_pe
    return {
        "event_id": str(event_id),
        "label": str(label if label is not None else event_id),
        "sources": _display_sources(source, response.metadata, header),
        "time_origin_ns": response.time_origin_ns.tolist(),
        "active": response.active.tolist(),
        "components": np.asarray(bins).tolist(),
        "charge_components": np.asarray(charges).tolist(),
        "computed_orders": orders,
        "diagnostics": _viewer_diagnostics(response.metadata),
    }


#: Route records the page never reads; the per-batch audit of the muon route
#: alone is tens of MB for a TeV muon.
BULKY_DIAGNOSTICS = ("batches",)


def _viewer_diagnostics(metadata):
    """The response metadata of the page without the per-batch audit records."""
    return {key: value for key, value in dict(metadata).items() if key not in BULKY_DIAGNOSTICS}


def validate_event_viewer(result: dict) -> dict:
    """Validate the portable JSON-compatible event-viewer payload.

    Parameters
    ----------
    result : dict
        Detector geometry and identifiers, a common relative time grid and
        at least one event with a unique identifier.

    Returns
    -------
    dict
        The supplied object after checking the schema, detector and events.
        Invalid fields raise ValueError.

    Example
    -------
    >>> payload = viewer_payload(_example_response())
    >>> validate_event_viewer(payload) is payload
    True
    """
    if result.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported viewer schema; expected {SCHEMA}")
    count = _validate_detector(result.get("detector", {}))
    bins = _validate_readout(result.get("readout", {}))
    events = result.get("events")
    if not isinstance(events, list) or not events:
        raise ValueError("viewer payload needs at least one event")
    identifiers = set()
    for event in events:
        identifier = str(event.get("event_id", ""))
        if not identifier or identifier in identifiers:
            raise ValueError("event_id values must be nonempty and unique")
        identifiers.add(identifier)
        _validate_signal(event, identifier, count=count, bins=bins)
        for source in event.get("sources", []):
            _validate_marker(source, identifier)
    return result


def _validate_detector(detector):
    """Check detector coordinates and IDs, and return the number of OMs."""
    positions = np.asarray(detector.get("positions_m"), float)
    if (positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions)
            or not np.isfinite(positions).all()):
        raise ValueError("detector.positions_m must be a finite nonempty (N,3) array")
    count = len(positions)
    for name in ("cluster_id", "string_id", "module_id"):
        values = np.asarray(detector.get(name))
        if values.shape != (count,) or values.dtype.kind not in "iuf":
            raise ValueError(f"detector.{name} must contain one numeric value per module")
        if not np.isfinite(values).all() or np.any(values != np.floor(values)):
            raise ValueError(f"detector.{name} must contain finite integers")
    return count


def _validate_readout(readout):
    """Check the shared time grid and return its bin count."""
    edges_ns = np.asarray(readout.get("relative_time_edges_ns"), float)
    if (edges_ns.ndim != 1 or len(edges_ns) < 2 or not np.isfinite(edges_ns).all()
            or np.any(np.diff(edges_ns) <= 0)):
        raise ValueError("relative_time_edges_ns must be finite and strictly increasing")
    return len(edges_ns) - 1


def _validate_signal(event, identifier, *, count, bins):
    """Check the response arrays and the slots for omitted scattering orders."""
    components = np.asarray(event.get("components"), float)
    charge = np.asarray(event.get("charge_components"), float)
    origins_ns = np.asarray(event.get("time_origin_ns"), float)
    orders_count = len(ORDER_SLOTS)
    if components.shape != (count, bins, orders_count) or not np.isfinite(components).all():
        raise ValueError(f"event {identifier}: components must have shape {(count, bins, orders_count)}")
    if charge.shape != (count, orders_count) or not np.isfinite(charge).all():
        raise ValueError(f"event {identifier}: charge_components must have shape {(count, orders_count)}")
    if origins_ns.shape != (count,) or not np.isfinite(origins_ns).all():
        raise ValueError(f"event {identifier}: time_origin_ns must have shape {(count,)}")
    orders = event.get("computed_orders", list(ORDER_SLOTS))
    if (not isinstance(orders, list) or not orders
            or sorted(set(orders)) != orders or not set(orders) <= set(ORDER_SLOTS)):
        raise ValueError(f"event {identifier}: computed_orders must be a sorted subset of [0, 1, 2]")
    for order in set(ORDER_SLOTS) - set(orders):
        if np.any(components[:, :, order] != 0) or np.any(charge[:, order] != 0):
            raise ValueError(f"event {identifier}: order {order} is not computed "
                             "and must carry an exact zero placeholder")
    active = np.asarray(event.get("active", np.ones(count, bool)))
    if active.shape != (count,) or active.dtype.kind != "b":
        raise ValueError(f"event {identifier}: active must contain one boolean per module")


def _validate_marker(source, identifier):
    """Check point and axial markers on the detector clock."""
    if source.get("type") not in ("axis", "point"):
        raise ValueError(f"event {identifier}: unsupported source display type")
    position_m = np.asarray(source.get("position_m"), float)
    if position_m.shape != (3,) or not np.isfinite(position_m).all():
        raise ValueError(f"event {identifier}: invalid source position")
    if source.get("time_ns") is not None and not np.isfinite(float(source["time_ns"])):
        raise ValueError(f"event {identifier}: source time_ns must be finite")
    if source["type"] == "axis":
        if source.get("shape", "line") not in ("line", "track", "spindle"):
            raise ValueError(f"event {identifier}: invalid source display shape")
        direction = np.asarray(source.get("direction"), float)
        if (direction.shape != (3,) or not np.isfinite(direction).all()
                or not np.isclose(np.linalg.norm(direction), 1, atol=DIRECTION_NORM_ATOL)):
            raise ValueError(f"event {identifier}: invalid source direction")
        if source.get("timing") is not None:
            _validate_timing(source["timing"], identifier)


def _validate_timing(timing, identifier):
    """Optional axial timing of a source: ``s_m`` ascending, ``t_ns`` monotonic."""
    s = np.asarray(timing.get("s_m"), float)
    t = np.asarray(timing.get("t_ns"), float)
    weight = np.asarray(timing.get("weight", np.ones_like(s)), float)
    if (s.ndim != 1 or len(s) < 2 or t.shape != s.shape or weight.shape != s.shape
            or not (np.isfinite(s).all() and np.isfinite(t).all()
                    and np.isfinite(weight).all())):
        raise ValueError(f"event {identifier}: source timing needs finite s_m, t_ns "
                         "and weight arrays of one length of at least two")
    step = np.diff(t)
    if (np.any(np.diff(s) <= 0) or np.any(weight < 0)
            or not (np.all(step >= 0) or np.all(step <= 0))):
        raise ValueError(f"event {identifier}: source timing needs increasing s_m, "
                         "monotonic t_ns and nonnegative weights")


def merge_event_viewers(*payloads: dict) -> dict:
    """Combine compatible one- or multi-event payloads into one viewer.

    Detector geometry, units and time edges must match exactly.  This keeps a
    multi-pose study honest: only events evaluated on the same readout grid are
    placed behind one selector.

    Parameters
    ----------
    *payloads : dict
        Viewer payloads with identical detector and readout data.

    Returns
    -------
    dict
        A single payload containing all the events in input order.

    Example
    -------
    >>> response = _example_response()
    >>> first = viewer_payload(response, event_id="one")
    >>> second = viewer_payload(response, event_id="two")
    >>> [event["event_id"] for event in merge_event_viewers(first, second)["events"]]
    ['one', 'two']
    """
    if not payloads:
        raise ValueError("at least one viewer payload is required")
    values = [validate_event_viewer(value) for value in payloads]
    result = json.loads(json.dumps(values[0], ensure_ascii=False))
    result["events"] = []
    reference = values[0]
    for value in values:
        for section in ("units", "detector", "readout"):
            if value.get(section) != reference.get(section):
                raise ValueError(f"viewer payloads have different {section}")
        result["events"].extend(value["events"])
    return validate_event_viewer(result)


def save_event_result(result: dict, path: str | Path) -> Path:
    """Write validated viewer data as portable JSON.

    Parameters
    ----------
    result : dict
        Event-viewer payload.
    path : str or Path
        JSON destination. Parent directories are created if needed.

    Returns
    -------
    Path
        Path of the written JSON file.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     save_event_result(viewer_payload(_example_response()), Path(directory) / "event.json").name
    'event.json'
    """
    validate_event_viewer(result)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False,
                               separators=(",", ":")), encoding="utf-8")
    return path


def load_event_result(path: str | Path) -> dict:
    """Read and validate portable viewer JSON.

    Parameters
    ----------
    path : str or Path
        JSON file containing a viewer payload.

    Returns
    -------
    dict
        Validated event-viewer data.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = save_event_result(viewer_payload(_example_response()), Path(directory) / "event.json")
    ...     load_event_result(path)["schema"] == SCHEMA
    True
    """
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_event_viewer(result)


def _embedded_payload(result):
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _fill(template, tokens):
    for token, value in tokens.items():
        template = template.replace(token, value)
    return template


def write_event_viewer(result: dict | str | Path, output_path: str | Path, *,
                       json_path: str | Path | None = None, legacy: bool = False) -> Path:
    """Build a standalone HTML viewer and its portable JSON companion.

    The default viewer is a three.js (WebGL2) scene with analysis panels and
    frame-exact MP4 export; three.js is inlined from the package, so the page
    works offline and needs no Python plotting package.  ``legacy=True`` builds
    the previous Plotly viewer, which requires ``lighthit[viewer]``.

    Parameters
    ----------
    result : dict, str or Path
        Viewer payload or path to its JSON file.
    output_path : str or Path
        HTML page destination.
    json_path : str or Path, optional
        Companion JSON destination. Defaults to the HTML path with a JSON suffix.
    legacy : bool
        Select the Plotly viewer. Defaults to the WebGL2 scene.

    Returns
    -------
    Path
        Path of the written HTML file.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = write_event_viewer(viewer_payload(_example_response()), Path(directory) / "event.html")
    ...     path.is_file() and path.with_suffix(".json").is_file()
    True
    """
    get_plotlyjs = None
    if legacy:
        try:
            from plotly.offline import get_plotlyjs
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("Install lighthit[viewer] to build the legacy event viewer") from exc
    if isinstance(result, (str, Path)):
        result = load_event_result(result)
    else:
        validate_event_viewer(result)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    companion = Path(json_path) if json_path is not None else output.with_suffix(".json")
    save_event_result(result, companion)
    assets = files("lighthit").joinpath("assets")
    read = lambda *parts: assets.joinpath(*parts).read_text(encoding="utf-8")
    payload = _embedded_payload(result)
    if legacy:
        html = _fill(read("legacy", "event_viewer.html"), {
            "__VIEWER_CSS__": read("legacy", "event_viewer.css"),
            "__PLOTLY_JS__": get_plotlyjs(),
            "__RESULT_JSON__": payload,
            "__VIEWER_SMOOTHING_JS__": read("event_viewer_smoothing.js"),
            "__VIEWER_SOURCE_JS__": read("event_viewer_source.js"),
            "__VIEWER_JS__": read("legacy", "event_viewer.js"),
        })
    else:
        html = _fill(read("studio.html"), {
            "__STUDIO_CSS__": read("studio.css"),
            "__RESULT_JSON__": payload,
            "__VIEWER_SMOOTHING_JS__": read("event_viewer_smoothing.js"),
            "__STUDIO_MODEL_JS__": read("studio_model.js"),
            "__THREE_JS__": read("vendor", "three.min.js"),
            "__STUDIO_GL_JS__": read("studio_gl.js"),
            "__STUDIO_MOVIE_JS__": read("studio_movie.js"),
            "__STUDIO_APP_JS__": read("studio_app.js"),
        })
    output.write_text(html, encoding="utf-8")
    return output


def _example_response():
    """A one-OM readout with unit charge in each order for viewer examples."""
    from .direct_ring import example_kernel

    kernel = example_kernel([[3., 0., 0.]])
    charge = np.ones((1, len(ORDER_SLOTS)))
    bins = np.zeros((1, len(kernel.config.relative_time_edges_ns) - 1, len(ORDER_SLOTS)))
    return kernel.response(spectrum=charge[None], components=bins, charge=charge,
                           origins=np.zeros(1), active=np.ones(1, bool), method="example", metadata={})


__all__ = ["SCHEMA", "source_timing", "viewer_payload", "validate_event_viewer", "merge_event_viewers",
           "save_event_result", "load_event_result", "write_event_viewer"]
