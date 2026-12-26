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
:math:`s`             ``timing["s_m"]``           m
:math:`t(s)`          ``timing["t_ns"]``          ns
:math:`W_b`           ``timing["weight"]``        relative
====================  ==========================  ==============

Here :math:`s` is the coordinate along the axis of a source marker, measured
from the marker centre, and :math:`t(s)` is the emission time on the detector
clock at that coordinate.

Method
------
1. Record the detector and its shared time edges. The absolute edge of bin
   :math:`b` on OM :math:`d` is :math:`t_{0,d}+\Delta t_b`.
2. Put the response on that grid, with direct, single and multiple scattering
   in separate columns. Add source markers and optional timing on the
   detector clock (step 2a below). The timing animates a moving track head or
   growing shower spindle. The ``timing`` field is optional; a marker without
   it is drawn static.
3. Check geometry, time edges, the dimensions and finiteness of event arrays,
   and source positions, directions and clocks. Uncomputed order columns
   carry zero placeholders. A validated payload can be written as JSON or
   embedded in the standalone page.

Step 2a, source markers (display approximations, not physics results).
Let the light elements :math:`i` have midpoints :math:`\mathbf{x}_i`, weights
:math:`w_i` (photons, or the spectral coefficient :math:`C_0`, which already
includes the step length) and emission times
:math:`t_i = (t_{\rm start} + t_{\rm end})/2`.

a. Axis. The centre :math:`\bar{\mathbf{x}} = \sum_i w_i \mathbf{x}_i / \sum_i w_i`
   and the unit axis :math:`\hat{\mathbf{a}}`, the top eigenvector of
   :math:`C = \sum_i w_i (\mathbf{x}_i-\bar{\mathbf{x}})
   (\mathbf{x}_i-\bar{\mathbf{x}})^{T} / \sum_i w_i`, signed to point along
   the mean step direction. If the largest eigenvalue of :math:`C` is not
   above ``point_like_variance_m2``, the axis is the mean step direction.
b. Extent. :math:`s_i = (\mathbf{x}_i-\mathbf{c})\cdot\hat{\mathbf{a}}`. A shower
   spans the weighted quantiles :math:`[s_{0.005}, s_{0.995}]` of
   :math:`s_i`, a half-length :math:`h = \max((s_{0.995}-s_{0.005})/2,\ h_{\min})`,
   and its centre moves to :math:`\mathbf{c} + (s_{0.005}+s_{0.995})/2\ \hat{\mathbf{a}}`.
   A muon track spans the projected endpoints of its steps.
c. Light profile. The interval :math:`[-h, h]` is cut into ``bins`` equal bins
   :math:`b` with centres :math:`s_b`; the light of the bin is
   :math:`W_b = \sum_{i\in b} w_i`, shown as :math:`W_b/\max_b W_b`.
d. Emission clock, fitted from the steps (:func:`source_timing`).
   :math:`t(s) = t_{\rm off} + k\,s`, where :math:`(k, t_{\rm off})` minimise
   :math:`\sum_b W_b\,(t_{\rm off} + k\,\bar s_b - \tilde t_b)^2`, with
   :math:`\bar s_b = \sum_{i\in b} w_i s_i / W_b` and :math:`\tilde t_b` the
   weighted median of :math:`t_i` in bin :math:`b`. If :math:`|k|` is below
   ``min_front_slope_ns_per_m``, :math:`k = 1/c` (a front at :math:`\beta=1`).
e. Emission clock, from an event header. A front leaves the vertex at
   :math:`t_{\rm v}` and moves at the speed of light along the summed
   momentum of the primaries: :math:`t(s) = t_{\rm v} + (s_{\rm mid} + s)/c`,
   where :math:`s_{\rm mid}` is the distance from the vertex to the marker
   centre. A :class:`~lighthit.sources.CherenkovTrack` of length :math:`L`
   starting at :math:`t_0` is drawn with
   :math:`t(s) = t_0 + (s + L/2)/(\beta c)`.

See ``docs/viewer.md`` for the field layout and display conventions.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
import json

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS
from .geometry import identifier


if TYPE_CHECKING:
    from .prompt_response import PromptTransportResponse
    from .transport import HybridTransportResponse, TransportResponse


SCHEMA = "lighthit/event-viewer/1"

# Slots on the wire represent 0, 1 and 2 or more scatters.
ORDER_SLOTS = (0, 1, 2)

#: Route records the page never reads. The per-batch audit of the muon route
#: (``metadata["batches"]``) is the bulk of the metadata of a muon: 3.48 MB
#: of 3.49 MB of JSON at 100 GeV (the muon of ``docs/use/05-muon.md``).
_BULKY_DIAGNOSTICS = ("batches",)

#: Value of ``metadata["automatic_track_selection"]["reason"]`` that marks the
#: selected track as the dominant straight muon; the page then labels the
#: marker "G4 muon track". No module of this package writes the value: it is a
#: convention of the metadata that responses arrive with (see tests/test_viewer.py).
_DOMINANT_STRAIGHT_MUON = "dominant_straight_muon"


@dataclass(frozen=True)
class ViewerDisplaySettings:
    """Display choices of the source markers. None of them enters the response.

    Attributes
    ----------
    axial_bins : int
        Number of bins :math:`b` of the light profile along a marker axis
        (step 2c), a definition of the picture: a bin is 2 % of the marker.
        It is also the default of :func:`source_timing`.
    track_samples : int
        Number of samples of the timing of a Cherenkov track, a definition of
        the picture: the time is linear along the track, so two samples hold it
        and 64 place the moving front to 1.6 % of the track.
    light_quantiles : tuple of float
        Weighted light quantiles that bound a shower spindle,
        ``(0.005, 0.995)``: the central 99 % of the light, so a few stray
        steps do not stretch the marker.
    min_half_length_m : float
        Smallest half-length :math:`h_{\\min}` of a shower marker, m, so that a
        point-like shower stays visible. A display choice.
    min_front_slope_ns_per_m : float
        A fitted slope :math:`|k|` below this value, ns/m, means that all the
        light is at one instant and no front is measurable; the slope
        :math:`1/c = 3.34` ns/m is used instead. The value is far below
        :math:`1/c`; it only has to exceed the noise of the fit of equal times.
    point_like_variance_m2 : float
        Largest variance, m^2, at which the midpoints count as one point:
        :math:`(10^{-12}\\ \\mathrm{m})^2`, above the round-off of
        coordinates up to 1 km (``np.spacing(1000.0)`` = 1.1e-13 m). The same
        value as ``POINT_LIKE_COVARIANCE_M2`` of :mod:`lighthit.sources`.
    law_angles : int
        Number of angles from 0 to :math:`\\pi` at which the marker of a
        directed flash carries its brightness, 2 degrees apart. The scene
        draws the front of the light with it; the same number is ``LAW`` in
        ``assets/studio_gl.js``.
    direction_norm_atol : float
        Tolerance of :math:`|\\hat{\\mathbf{a}}| - 1` accepted by the payload
        validation: far above the float64 round-off of a normalised vector
        (about 2e-16) and far below any visible tilt.
    """

    axial_bins: int = 48
    track_samples: int = 64
    light_quantiles: tuple[float, float] = (0.005, 0.995)
    min_half_length_m: float = 1.0
    min_front_slope_ns_per_m: float = 1e-6
    point_like_variance_m2: float = 1e-24
    law_angles: int = 91
    direction_norm_atol: float = 1e-10


DISPLAY = ViewerDisplaySettings()


# --- Data of the markers ------------------------------------------------------

@dataclass(frozen=True)
class AxialTiming:
    """Emission clock along a marker axis (step 2c, 2d).

    Attributes
    ----------
    s_m : (B,) array
        Coordinate :math:`s_b` of the bin centres along the axis, m.
    t_ns : (B,) array
        Emission time :math:`t(s_b)` on the detector clock, ns.
    weight : (B,) array
        Relative light :math:`W_b/\\max_b W_b` of the bins.
    """

    s_m: np.ndarray
    t_ns: np.ndarray
    weight: np.ndarray

    def to_payload(self) -> dict[str, list[float]]:
        """The ``timing`` field of the payload."""
        return {"s_m": self.s_m.tolist(), "t_ns": self.t_ns.tolist(),
                "weight": self.weight.tolist()}


@dataclass(frozen=True)
class AxisMarker:
    """A straight source marker: a track or a spindle along an axis.

    Attributes
    ----------
    shape : str
        ``"track"`` or ``"spindle"``.
    label : str
        Name shown on the page.
    centre_m : (3,) array
        Centre of the marker, m.
    direction : (3,) array
        Unit vector of the axis.
    half_m : float
        Half-length :math:`h` of the marker, m.
    timing : AxialTiming or None
        Emission clock; None draws the marker static.
    track_uid : int or None
        Geant4 track that the marker follows, for a muon.
    """

    shape: str
    label: str
    centre_m: np.ndarray
    direction: np.ndarray
    half_m: float
    timing: AxialTiming | None = None
    track_uid: int | None = None

    def to_payload(self) -> dict:
        """The marker as an entry of ``sources`` in the payload."""
        marker = {"type": "axis", "shape": self.shape, "label": self.label}
        if self.track_uid is not None:
            marker["track_uid"] = int(self.track_uid)
        marker.update(position_m=self.centre_m.tolist(), direction=self.direction.tolist(),
                      extent_m=float(self.half_m))
        if self.timing is not None:
            marker["timing"] = self.timing.to_payload()
        return marker


@dataclass(frozen=True)
class AxialLightProfile:
    """Light of the steps in equal bins along a marker axis (step 2c).

    Attributes
    ----------
    centres_m : (B,) array
        Bin centres :math:`s_b`, m, from the marker centre.
    bin_of_step : (N,) int array
        Bin :math:`b` of each step; steps beyond the ends go to the end bins.
    light : (B,) array
        :math:`W_b = \\sum_{i\\in b} w_i`.
    """

    centres_m: np.ndarray
    bin_of_step: np.ndarray
    light: np.ndarray


def axial_light_profile(along_m: ArrayLike, weights: ArrayLike, *, half_m: float,
                        bins: int) -> AxialLightProfile:
    """Light :math:`W_b` of the steps in ``bins`` equal bins of :math:`[-h, h]`.

    The bin edges are ``linspace(-half_m, half_m, bins + 1)``, the bin centres
    their midpoints, and a step at :math:`s_i` goes to the bin that contains
    it; steps outside :math:`[-h, h]` are counted in the first or last bin.

    Parameters
    ----------
    along_m : (N,) array-like
        Coordinates :math:`s_i` of the steps along the axis, m.
    weights : (N,) array-like
        Light :math:`w_i` of the steps.
    half_m : float
        Half-length :math:`h` of the axis, m.
    bins : int
        Number of bins.

    Returns
    -------
    AxialLightProfile

    Example
    -------
    >>> profile = axial_light_profile([-0.9, 0.1, 5.0], [1., 2., 4.], half_m=1., bins=2)
    >>> profile.centres_m.tolist(), profile.light.tolist()
    ([-0.5, 0.5], [1.0, 6.0])
    """
    edges_m = np.linspace(-half_m, half_m, bins + 1)
    centres_m = 0.5 * (edges_m[1:] + edges_m[:-1])
    bin_of_step = np.clip(np.digitize(along_m, edges_m) - 1, 0, bins - 1)
    light = np.bincount(bin_of_step, weights, bins)
    return AxialLightProfile(centres_m=centres_m, bin_of_step=bin_of_step, light=light)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Smallest value whose cumulative weight reaches half of the total weight."""
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])])


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, quantiles) -> np.ndarray:
    """Values at the given fractions of the cumulative weight, linearly interpolated.

    Example
    -------
    >>> _weighted_quantiles(np.array([0., 1., 2.]), np.ones(3), (0.0, 1.0)).tolist()
    [0.0, 2.0]
    """
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return np.interp(np.asarray(quantiles) * cumulative[-1], cumulative, values[order])


def _emitted_light(elements: object) -> np.ndarray:
    """Light :math:`w_i` of each step: photons, or the integrated :math:`C_0`.

    Spectral ``coefficient0`` is already integrated over each step, so no
    second length factor is applied.
    """
    if hasattr(elements, "photons"):
        return np.asarray(elements.photons, float)
    return np.asarray(elements.coefficient0, float)


def _has_light(weights: np.ndarray) -> bool:
    """True when the weights are finite, nonnegative and have a positive sum."""
    return bool(np.isfinite(weights).all() and not np.any(weights < 0) and weights.sum() > 0)


# --- Emission clock fitted from the steps (step 2d) ---------------------------

def source_timing(elements: object, centre_m: ArrayLike, axis: ArrayLike, half_m: float,
                  bins: int = DISPLAY.axial_bins) -> dict[str, list[float]] | None:
    r"""Axial emission timing of light elements, for the viewer animation.

    Returns ``s_m`` (bin centres :math:`s_b` along ``axis`` from ``centre_m``),
    ``t_ns`` (emission time on the detector clock) and ``weight`` (relative
    photon yield :math:`W_b/\max_b W_b`, maximum 1). The time is a straight
    line :math:`t(s) = t_{\rm off} + k\,s`, where :math:`(k, t_{\rm off})`
    minimise

    .. math:: \sum_b W_b\,(t_{\rm off} + k\,\bar s_b - \tilde t_b)^2,

    with :math:`W_b = \sum_{i\in b} w_i`, :math:`\bar s_b = \sum_{i\in b} w_i s_i/W_b`
    and :math:`\tilde t_b` the light-weighted median of
    :math:`t_i = (t_{\rm start}+t_{\rm end})/2` in bin :math:`b`. A
    relativistic source is a front moving along its axis, and the fit keeps
    that front monotonic. The median keeps the front on the prompt light: a
    percent of light emitted microseconds later (decays, slow hadrons,
    captures) moves a mean by far more than the front itself and can turn the
    fitted slope around. If :math:`|k|` is below
    ``DISPLAY.min_front_slope_ns_per_m`` (all light in one instant), the
    slope is :math:`1/c`, a front at :math:`\beta = 1`. Spectral
    ``coefficient0`` is already integrated over each step and is used without
    another length factor. Display data only.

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
    Two equal flashes at :math:`s=-1` m (0 ns) and :math:`s=+1` m (2 ns) lie
    on :math:`t = 1 + s`; the clock is read at the bin centres
    :math:`s_b=\mp 1/2`:

    >>> steps = SimpleNamespace(midpoints_m=np.array([[0., 0., 0.], [2., 0., 0.]]),
    ...     photons=[1., 1.], start_ns=[0., 2.], end_ns=[0., 2.])
    >>> timing = source_timing(steps, centre_m=[1., 0., 0.], axis=[1., 0., 0.],
    ...                        half_m=1., bins=2)
    >>> timing["s_m"], timing["weight"]
    ([-0.5, 0.5], [1.0, 1.0])
    >>> [round(t, 6) for t in timing["t_ns"]]
    [0.5, 1.5]
    """
    timing = _fit_emission_clock(elements, centre_m=centre_m, axis=axis, half_m=half_m, bins=bins)
    return None if timing is None else timing.to_payload()


def _fit_emission_clock(elements: object, *, centre_m: ArrayLike, axis: ArrayLike, half_m: float,
                        bins: int) -> AxialTiming | None:
    """The fitted :class:`AxialTiming` of :func:`source_timing`, before encoding."""
    # 1. Coordinates of the steps along the axis, their light and emission times.
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    along_m = (elements.midpoints_m - np.asarray(centre_m, float)) @ axis
    light = _emitted_light(elements)
    time_ns = 0.5 * (np.asarray(elements.start_ns, float) + np.asarray(elements.end_ns, float))

    # 2. Light profile W_b; a clock needs light in at least two bins.
    profile = axial_light_profile(along_m, light, half_m=half_m, bins=bins)
    if np.count_nonzero(profile.light) < 2:
        return None
    filled = profile.light > 0

    # 3. Per bin: mean position and median time of the light.
    mean_along_m = np.bincount(profile.bin_of_step, light * along_m, bins)[filled] / profile.light[filled]
    median_time_ns = np.array([_weighted_median(time_ns[profile.bin_of_step == b],
                                                light[profile.bin_of_step == b])
                               for b in np.flatnonzero(filled)])

    # 4. Weighted straight-line fit t = t_off + k s (np.polyfit weights are sqrt(W_b)).
    slope, offset = np.polyfit(mean_along_m, median_time_ns, 1, w=np.sqrt(profile.light[filled]))
    if abs(slope) < DISPLAY.min_front_slope_ns_per_m:
        slope = 1.0 / C_VACUUM_M_PER_NS
    return AxialTiming(s_m=profile.centres_m, t_ns=offset + slope * profile.centres_m,
                       weight=profile.light / profile.light.max())


# --- Markers of the public source types ---------------------------------------

def _display_source(source: object) -> list[dict]:
    """Portable viewer description for public source objects we can show exactly."""
    if source is None:
        return []
    from .sources import (CherenkovTrack, DirectedFlash, G4Shower, IsotropicFlash,
                          SyntheticShower)
    if isinstance(source, IsotropicFlash):
        return [{"type": "point", "position_m": source.position_m.tolist(),
                 "time_ns": float(source.time_ns), "label": "isotropic flash"}]
    if isinstance(source, DirectedFlash):
        return [{"type": "point", "position_m": source.position_m.tolist(),
                 "time_ns": float(source.time_ns), "label": "directed flash",
                 "direction": source.axis.tolist(), "brightness": _relative_brightness(source.emission)}]
    if isinstance(source, CherenkovTrack):
        return [_cherenkov_track_marker(source).to_payload()]
    if isinstance(source, (G4Shower, SyntheticShower)):
        return [_stored_shower_marker(source).to_payload()]
    return []


def _relative_brightness(law: object) -> list[float]:
    """Light per steradian of an emission law over its largest value, from the axis to the opposite direction.

    Example
    -------
    >>> from lighthit.emission import LambertianEmission
    >>> brightness = _relative_brightness(LambertianEmission())
    >>> brightness[0], brightness[30], brightness[60]  # 0, 60 and 120 degrees
    (1.0, 0.5, 0.0)
    """
    density_per_sr = np.asarray(law.density(np.linspace(0.0, np.pi, DISPLAY.law_angles)), float)
    return (density_per_sr / density_per_sr.max()).round(4).tolist()


def _cherenkov_track_marker(track: object) -> AxisMarker:
    r"""Marker of a straight :class:`~lighthit.sources.CherenkovTrack`.

    The axis starts at ``start_m`` and runs the length :math:`L` along
    ``direction``; the centre is ``start_m`` + :math:`(L/2)\hat{\mathbf{d}}`,
    the half-length :math:`h = L/2`. The head moves at :math:`\beta c`:
    :math:`t(s) = t_0 + (s + h)/(\beta c)` at ``track_samples`` points
    :math:`s\in[-h, h]`, with equal weights. The unit direction is a new
    array: ``np.asarray`` returns the caller's own float64 array, which an
    in-place division would rescale.
    """
    direction = np.asarray(track.direction, float)
    direction = direction / np.linalg.norm(direction)
    half_m = float(track.length_m) / 2
    along_m = np.linspace(-half_m, half_m, DISPLAY.track_samples)
    timing = AxialTiming(
        s_m=along_m, t_ns=track.time_ns + (along_m + half_m) / (track.beta * C_VACUUM_M_PER_NS),
        weight=np.ones(len(along_m)))
    return AxisMarker(shape="track", label="Cherenkov track",
                      centre_m=np.asarray(track.start_m, float) + half_m * direction,
                      direction=direction, half_m=half_m, timing=timing)


def _stored_shower_marker(shower: object) -> AxisMarker:
    """Marker of a Geant4 or synthetic shower from its stored centroid, axis and extent."""
    from .sources import G4Shower
    timing = _fit_emission_clock(shower.elements, centre_m=shower.centroid_m,
                                 axis=shower.principal_axis, half_m=shower.extent_m,
                                 bins=DISPLAY.axial_bins)
    return AxisMarker(shape="spindle",
                      label="G4 shower" if isinstance(shower, G4Shower) else "synthetic shower",
                      centre_m=shower.centroid_m, direction=shower.principal_axis,
                      half_m=float(shower.extent_m), timing=timing)


# --- Marker of the selected muon track of the response ------------------------

def _display_track_uid(metadata: dict | None) -> int | None:
    """UID of the track chosen by the transport, from the response metadata.

    The candidates are read in this order: ``metadata["ge2_basis"]["track_uid"]``,
    ``metadata["track_uid"]``, and ``metadata["automatic_track_selection"]``
    keys ``track_uid``, ``primary_uid``, ``uid``. The first integer (not a
    bool) wins; otherwise None.

    Example
    -------
    >>> _display_track_uid({"track_uid": 7, "automatic_track_selection": {"uid": 9}})
    7
    >>> _display_track_uid({"track_uid": True}) is None
    True
    """
    metadata = metadata or {}
    candidates = []
    basis = metadata.get("ge2_basis")
    automatic = metadata.get("automatic_track_selection")
    if isinstance(basis, dict):
        candidates.append(basis.get("track_uid"))
    candidates.append(metadata.get("track_uid"))
    if isinstance(automatic, dict):
        candidates.extend(automatic.get(key) for key in ("track_uid", "primary_uid", "uid"))
    for candidate in candidates:
        if isinstance(candidate, (int, np.integer)) and not isinstance(candidate, (bool, np.bool_)):
            return int(candidate)
    return None


@dataclass(frozen=True)
class _TrackChords:
    """Straight chords of the selected Geant4 steps: start, end and direction."""

    starts_m: np.ndarray
    ends_m: np.ndarray
    directions: np.ndarray

    def midpoints_m(self) -> np.ndarray:
        """Chord midpoints, m."""
        return 0.5 * (self.starts_m + self.ends_m)

    def endpoint_projections_m(self, origin_m: np.ndarray, direction: np.ndarray) -> np.ndarray:
        """Coordinates of all chord ends along ``direction`` from ``origin_m``, m."""
        return (np.concatenate((self.starts_m, self.ends_m)) - origin_m) @ direction


@dataclass(frozen=True)
class _AxisGuide:
    """Centre, unit axis and half-length of a straight marker."""

    centre_m: np.ndarray
    direction: np.ndarray
    half_m: float


def _track_chords(elements: object, selected: np.ndarray) -> _TrackChords:
    """The selected Geant4 track segments, before fitting a straight axis."""
    starts_m = np.asarray(elements.start_m, float)[selected]
    directions = np.asarray(elements.direction, float)[selected]
    lengths_m = np.asarray(elements.length_m, float)[selected]
    return _TrackChords(starts_m, starts_m + lengths_m[:, None] * directions, directions)


def _fit_track_axis(chords: _TrackChords, midpoints_m: np.ndarray,
                    weights: np.ndarray) -> _AxisGuide | None:
    r"""Light-weighted principal axis spanning the projected track endpoints.

    With shares :math:`p_i = w_i/\sum w`, centre
    :math:`\bar{\mathbf{x}} = \sum p_i\mathbf{x}_i` and covariance
    :math:`C = \sum p_i(\mathbf{x}_i-\bar{\mathbf{x}})(\mathbf{x}_i-\bar{\mathbf{x}})^T`
    (m^2), the axis is the top eigenvector of :math:`C`, signed along the
    mean step direction :math:`\sum p_i\hat{\mathbf{d}}_i`; if the largest
    eigenvalue is at most ``point_like_variance_m2`` it is that mean
    direction. The ends are the lowest and highest projections
    :math:`s = (\mathbf{x}-\bar{\mathbf{x}})\cdot\hat{\mathbf{a}}` of the chord
    ends; the half-length is :math:`h = (s_{\max}-s_{\min})/2` and the centre
    moves to :math:`\bar{\mathbf{x}} + (s_{\min}+s_{\max})/2\ \hat{\mathbf{a}}`.
    None when the axis is undefined or the track has no length.
    """
    # 1. Centre and covariance of the light.
    share = weights / weights.sum()
    centre_m = np.sum(share[:, None] * midpoints_m, axis=0)
    offset_m = midpoints_m - centre_m
    covariance_m2 = np.einsum("i,ij,ik->jk", share, offset_m, offset_m)

    # 2. Axis: top eigenvector, or the mean direction for a point-like set.
    eigenvalues, eigenvectors = np.linalg.eigh(covariance_m2)
    mean_direction = np.sum(share[:, None] * chords.directions, axis=0)
    axis = (mean_direction if np.max(np.abs(eigenvalues)) <= DISPLAY.point_like_variance_m2
            else eigenvectors[:, np.argmax(eigenvalues)])
    norm = np.linalg.norm(axis)
    if not np.isfinite(norm) or norm == 0:
        return None
    axis = axis / norm
    if axis @ mean_direction < 0:
        axis = -axis

    # 3. Extent: the projected chord ends, which can be asymmetric about the centre.
    along_m = chords.endpoint_projections_m(centre_m, axis)
    low_m, high_m = float(along_m.min()), float(along_m.max())
    half_m = 0.5 * (high_m - low_m)
    if half_m <= 0:
        return None
    centre_m = centre_m + 0.5 * (low_m + high_m) * axis
    return _AxisGuide(centre_m, axis, half_m)


def _display_primary_track(source: object, track_uid: int) -> AxisMarker | None:
    """Fit a display axis and clock using only the selected track's elements.

    This is a straight-axis animation, not an integration of the broken G4
    trajectory. Neither secondary emission times nor secondary yield influence
    its geometry or head timing; all physics arrays remain untouched.
    None when the source has no such track or no usable light.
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
    weights = _emitted_light(elements)[selected]
    if not _has_light(weights):
        return None
    guide = _fit_track_axis(chords, midpoints_m, weights)
    if guide is None:
        return None
    timing = _fit_emission_clock(
        SimpleNamespace(midpoints_m=midpoints_m, photons=weights,
                        start_ns=np.asarray(elements.start_ns, float)[selected],
                        end_ns=np.asarray(elements.end_ns, float)[selected]),
        centre_m=guide.centre_m, axis=guide.direction, half_m=guide.half_m,
        bins=DISPLAY.axial_bins)
    return AxisMarker(shape="track", label="G4 track", centre_m=guide.centre_m,
                      direction=guide.direction, half_m=guide.half_m, timing=timing,
                      track_uid=int(track_uid))


# --- Marker of a shower from its own light ------------------------------------

def _display_spindle(elements: object, label: str) -> AxisMarker | None:
    r"""Shower display axis from its own light elements.

    The centre and axis are the light-weighted centroid and principal axis of
    the steps, oriented along the mean step direction; the spindle spans the
    central 99 % of the light along that axis, so a few stray steps do not
    stretch it: with :math:`s_i = (\mathbf{x}_i-\mathbf{c})\cdot\hat{\mathbf{a}}`
    and the weighted quantiles :math:`s_{0.005}, s_{0.995}`, the half-length
    is :math:`h = \max((s_{0.995}-s_{0.005})/2,\ h_{\min})` and the centre is
    :math:`\mathbf{c} + (s_{0.005}+s_{0.995})/2\ \hat{\mathbf{a}}`. Timing is
    the straight-front fit of :func:`source_timing`. None without light.
    """
    if elements is None or not len(getattr(elements, "length_m", ())):
        return None
    weights = np.asarray(elements.coefficient0, float)
    if not _has_light(weights):
        return None
    from .sources import light_axis
    light = light_axis(elements)
    centre_m, axis = light.centre_m, light.direction
    along_m = (elements.midpoints_m - centre_m) @ axis
    low_m, high_m = _weighted_quantiles(along_m, weights, DISPLAY.light_quantiles)
    half_m = max(0.5 * float(high_m - low_m), DISPLAY.min_half_length_m)
    centre_m = centre_m + 0.5 * float(low_m + high_m) * axis
    timing = _fit_emission_clock(elements, centre_m=centre_m, axis=axis, half_m=half_m,
                                 bins=DISPLAY.axial_bins)
    return AxisMarker(shape="spindle", label=str(label), centre_m=centre_m, direction=axis,
                      half_m=half_m, timing=timing)


def _display_item(source: object) -> list[dict]:
    """Display one source: an event component, raw light elements or a public type."""
    from .event import SourceComponent
    from .sources import SpectralLightElements
    if isinstance(source, SourceComponent):
        if source.kind == "muon":
            track = _display_primary_track(source.source, int(source.primary_uid))
            if track is None:
                return []
            return [replace(track, label=source.label or "muon track").to_payload()]
        spindle = _display_spindle(source.source, source.label or "shower")
        return [] if spindle is None else [spindle.to_payload()]
    if isinstance(source, SpectralLightElements):
        spindle = _display_spindle(source, "shower")
        return [] if spindle is None else [spindle.to_payload()]
    return _display_source(source)


# --- Markers from the event header: a front at c from the vertex --------------

def _valid_roots(roots: list, particle_count: int) -> bool:
    """True when each entry of ``roots`` is a nonempty list of particle indices.

    Example
    -------
    >>> _valid_roots([[0, 1], [2]], particle_count=3), _valid_roots([[3]], particle_count=3)
    (True, False)
    """
    for component_roots in roots:
        if not isinstance(component_roots, list) or not component_roots:
            return False
        for index in component_roots:
            if not isinstance(index, int) or not 0 <= index < particle_count:
                return False
    return True


def _header_roots(header: dict | None, count: int) -> list[list[int]] | None:
    """Primary-particle indices of each of ``count`` components, or None."""
    if not isinstance(header, dict):
        return None
    parts, particles = header.get("parts"), header.get("particles")
    if (not isinstance(parts, list) or len(parts) != count or not isinstance(particles, list)
            or header.get("vertex_m") is None):
        return None
    roots = [part.get("roots") if isinstance(part, dict) else None for part in parts]
    if not _valid_roots(roots, particle_count=len(particles)):
        return None
    return roots


@dataclass(frozen=True)
class _ProjectedLight:
    """Light of a component projected on the primary direction from the vertex.

    ``along_m`` and ``weights`` are the coordinate :math:`s_i` (m) and the light
    :math:`w_i` of the steps; ``low_m`` and ``high_m`` bound the marker, m.
    """

    along_m: np.ndarray
    weights: np.ndarray
    low_m: float
    high_m: float


def _primary_momentum_direction(particles: list[dict], roots: list[int]) -> np.ndarray | None:
    r"""Unit vector of :math:`\sum_r E_r\hat{\mathbf{d}}_r` over the roots :math:`r`.

    The primaries are relativistic, so energy times direction is their
    momentum up to the factor :math:`1/c`. None when the sum vanishes.

    Example
    -------
    >>> particles = [{"energy_GeV": 1.0, "direction": [1., 0., 0.]},
    ...              {"energy_GeV": 1.0, "direction": [0., 1., 0.]}]
    >>> _primary_momentum_direction(particles, [0, 1]).round(6).tolist()
    [0.707107, 0.707107, 0.0]
    """
    momentum = np.sum([float(particles[i]["energy_GeV"]) * np.asarray(particles[i]["direction"], float)
                       for i in roots], axis=0)
    norm = np.linalg.norm(momentum)
    if not np.isfinite(norm) or norm == 0:
        return None
    return momentum / norm


def _project_component_light(component: object, vertex_m: np.ndarray,
                             axis: np.ndarray) -> _ProjectedLight | None:
    r"""Project the emitting steps onto the primary direction from the vertex.

    :math:`s_i = (\mathbf{x}_i - \mathbf{x}_{\rm v})\cdot\hat{\mathbf{a}}`. A
    muon track spans :math:`[0, \max s]` over the chord ends of its primary's
    steps. A shower spans the weighted light quantiles
    :math:`[\max(s_{0.005}, 0), s_{0.995}]`. A component without light gives
    None, since its light profile :math:`W_b` cannot be normalised.
    """
    elements = getattr(component.source, "elements", component.source)
    if component.kind == "muon":
        selected = np.asarray(elements.uid) == int(component.primary_uid)
        if not np.any(selected):
            return None
        chords = _track_chords(elements, selected)
        along_m = (chords.midpoints_m() - vertex_m) @ axis
        weights = np.asarray(elements.coefficient0, float)[selected]
        if not _has_light(weights):
            return None
        high_m = float(np.max(chords.endpoint_projections_m(vertex_m, axis)))
        return _ProjectedLight(along_m=along_m, weights=weights, low_m=0.0, high_m=high_m)
    along_m = (np.asarray(elements.midpoints_m, float) - vertex_m) @ axis
    weights = np.asarray(elements.coefficient0, float)
    if weights.sum() <= 0:
        return None
    low_m, high_m = _weighted_quantiles(along_m, weights, DISPLAY.light_quantiles)
    return _ProjectedLight(along_m=along_m, weights=weights, low_m=max(float(low_m), 0.0),
                           high_m=high_m)


def _vertex_timing(light: _ProjectedLight, guide: _AxisGuide, *, middle_m: float,
                   start_ns: float, bins: int) -> AxialTiming:
    r"""A front at :math:`c` from the vertex, with the axial light as its profile.

    :math:`t(s_b) = t_{\rm v} + (s_{\rm mid} + s_b)/c`, where :math:`s_{\rm mid}`
    (``middle_m``) is the distance from the vertex to the marker centre and
    :math:`s_b` the bin centres of the light profile :math:`W_b` about it.
    """
    profile = axial_light_profile(light.along_m - middle_m, light.weights,
                                  half_m=guide.half_m, bins=bins)
    return AxialTiming(s_m=profile.centres_m,
                       t_ns=start_ns + (middle_m + profile.centres_m) / C_VACUUM_M_PER_NS,
                       weight=profile.light / profile.light.max())


def _display_from_header(component: object, roots: list[int], header: dict,
                         bins: int = DISPLAY.axial_bins) -> dict | None:
    """Display axis of an event component from the event header, without a fit.

    The axis starts at the vertex and points along the summed momentum of the
    component's primary particles (energy times direction: they are
    relativistic); its front leaves the vertex at ``vertex_ns`` (default 0,
    the start of the stored steps) and moves at the speed of light. The
    extent and the light profile along the axis come from the component's own
    steps: a muon track spans the steps of its primary only, a shower the
    central 99 % of its light. Display data only.
    """
    # 1. Vertex, start time and axis from the header.
    vertex_m = np.asarray(header["vertex_m"], float)
    start_ns = float(header.get("vertex_ns", 0.0))
    axis = _primary_momentum_direction(header["particles"], roots)
    if axis is None:
        return None

    # 2. Extent from the component's own light.
    light = _project_component_light(component, vertex_m, axis)
    if light is None:
        return None
    half_m = max(0.5 * (float(light.high_m) - light.low_m), DISPLAY.min_half_length_m)
    middle_m = light.low_m + half_m
    guide = _AxisGuide(vertex_m + middle_m * axis, axis, half_m)

    # 3. Front at c, and the marker.
    timing = _vertex_timing(light, guide, middle_m=middle_m, start_ns=start_ns, bins=bins)
    is_muon = component.kind == "muon"
    marker = AxisMarker(shape="track" if is_muon else "spindle",
                        label=str(component.label or component.kind),
                        centre_m=guide.centre_m, direction=guide.direction,
                        half_m=guide.half_m, timing=timing,
                        track_uid=int(component.primary_uid) if is_muon else None)
    return marker.to_payload()


# --- Dispatch ------------------------------------------------------------------

def _track_label(metadata: dict | None) -> str | None:
    """Label ``"G4 muon track"`` when the transport picked the dominant straight muon.

    The reason is written by the muon route (see ``_DOMINANT_STRAIGHT_MUON``);
    otherwise None and the default label of the marker stays.

    Example
    -------
    >>> _track_label({"automatic_track_selection": {"reason": "dominant_straight_muon"}})
    'G4 muon track'
    >>> _track_label({}) is None
    True
    """
    automatic = (metadata or {}).get("automatic_track_selection")
    if isinstance(automatic, dict) and automatic.get("reason") == _DOMINANT_STRAIGHT_MUON:
        return "G4 muon track"
    return None


def _display_from_header_items(items: list, roots: list[list[int]], header: dict) -> list[dict]:
    """Components from the header; anything the header cannot draw is fitted to its steps."""
    from .event import SourceComponent
    roots_of_component = iter(roots)
    shown = []
    for item in items:
        from_header = (_display_from_header(item, next(roots_of_component), header)
                       if isinstance(item, SourceComponent) else None)
        shown.extend([from_header] if from_header is not None else _display_item(item))
    return shown


def _display_sources(source: object, metadata: dict | None, header: dict | None = None) -> list[dict]:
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
    is_list = isinstance(source, (list, tuple))
    items = list(source) if is_list else [source]

    # 1. Components with a header that names their primaries.
    components = [item for item in items if isinstance(item, SourceComponent)]
    roots = _header_roots(header, len(components)) if components else None
    if roots is not None:
        return _display_from_header_items(items, roots, header)

    # 2. A list, or one component: each is displayed on its own.
    if is_list or isinstance(source, SourceComponent):
        return [marker for item in items for marker in _display_item(item)]

    # 3. One other object: the selected primary muon of the response, if any.
    track_uid = _display_track_uid(metadata)
    if track_uid is not None:
        track = _display_primary_track(source, track_uid)
        if track is not None:
            label = _track_label(metadata)
            return [(replace(track, label=label) if label else track).to_payload()]

    # 4. Otherwise the source as it is.
    return _display_item(source)


# --- The payload ---------------------------------------------------------------

def viewer_payload(response: TransportResponse | HybridTransportResponse | PromptTransportResponse,
                   *, source: object = None, event_id: str = "event", label: str | None = None,
                   detector_label: str = "detector", header: dict | None = None) -> dict:
    """Portable viewer data of one detector response (transport, hybrid or prompt).

    Scattering orders that the response did not compute are zero columns.

    Parameters
    ----------
    response : TransportResponse, HybridTransportResponse or PromptTransportResponse
        Detector response with per-OM clock origins and scattering-order arrays.
    source : object or list, optional
        A :class:`lighthit.event.SourceComponent` (a muon becomes a straight
        track fitted to its own steps, a shower a spindle), spectral light
        elements (a spindle), a Cherenkov track, a Geant4 or synthetic shower,
        or an isotropic or directed flash. Unknown source types remain fully viewable as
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


def _detector_payload(detector: object, label: str) -> dict:
    """Encode OM positions and integer identifiers in detector order."""
    count = len(detector.positions_m)
    return {
        "label": str(label),
        "positions_m": detector.positions_m.tolist(),
        "cluster_id": identifier(detector, "cluster_id", default=np.zeros(count, int)).tolist(),
        "string_id": identifier(detector, "string_id", default=np.zeros(count, int)).tolist(),
        "module_id": identifier(detector, "module_id", default=np.arange(count)).tolist(),
    }


@dataclass(frozen=True)
class _OrderColumns:
    """Bins :math:`H_{d,b,o}`, charges :math:`Q_{d,o}` (pe) and the computed orders."""

    bins_pe: np.ndarray
    charge_pe: np.ndarray
    computed_orders: list[int]


def _order_columns(response: object) -> _OrderColumns:
    """The three-column layout of a response; uncomputed orders come as zero columns.

    A response that computed all of ``ORDER_SLOTS`` supplies its own arrays;
    any other supplies them through ``viewer_components()``.
    """
    orders = list(getattr(response, "computed_orders", ORDER_SLOTS))
    if orders != list(ORDER_SLOTS):
        bins_pe, charge_pe, orders = response.viewer_components()
        return _OrderColumns(bins_pe, charge_pe, orders)
    return _OrderColumns(response.components_pe, response.charge_components_pe, orders)


def _event_payload(response: object, *, source: object, event_id: str, label: str | None,
                   header: dict | None) -> dict:
    """Encode one event in a common three-column scattering-order layout."""
    columns = _order_columns(response)
    return {
        "event_id": str(event_id),
        "label": str(label if label is not None else event_id),
        "sources": _display_sources(source, response.metadata, header),
        "time_origin_ns": response.time_origin_ns.tolist(),
        "active": response.active.tolist(),
        "components": np.asarray(columns.bins_pe).tolist(),
        "charge_components": np.asarray(columns.charge_pe).tolist(),
        "computed_orders": columns.computed_orders,
        "diagnostics": _viewer_diagnostics(response.metadata),
    }


def _viewer_diagnostics(metadata: dict) -> dict:
    """The response metadata of the page, without batch records and directories of this computer."""
    return {key: _without_directories(value) for key, value in dict(metadata).items()
            if key not in _BULKY_DIAGNOSTICS}


def _without_directories(value: object) -> object:
    """``value`` with every absolute path replaced by its file name.

    Example
    -------
    >>> _without_directories({"tables": ["/home/me/my-detector/shower-data.json", "first-entry"]})
    {'tables': ['shower-data.json', 'first-entry']}
    """
    if isinstance(value, dict):
        return {key: _without_directories(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_without_directories(item) for item in value]
    if isinstance(value, Path) or (isinstance(value, str) and Path(value).is_absolute()):
        return Path(value).name
    return value


# --- Validation, merge and files --------------------------------------------------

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
    if source.get("brightness") is not None:
        _validate_brightness(source, identifier)
    if source["type"] == "axis":
        if source.get("shape", "line") not in ("line", "track", "spindle"):
            raise ValueError(f"event {identifier}: invalid source display shape")
        _validate_direction(source, identifier)
        if source.get("timing") is not None:
            _validate_timing(source["timing"], identifier)


def _validate_direction(source, identifier):
    """The axis of a marker is a unit vector."""
    direction = np.asarray(source.get("direction"), float)
    if (direction.shape != (3,) or not np.isfinite(direction).all()
            or not np.isclose(np.linalg.norm(direction), 1, atol=DISPLAY.direction_norm_atol)):
        raise ValueError(f"event {identifier}: invalid source direction")


def _validate_brightness(source, identifier):
    """The brightness of a directed flash: ``law_angles`` values from 0 to 1 around a unit axis."""
    _validate_direction(source, identifier)
    brightness = np.asarray(source["brightness"], float)
    if brightness.shape != (DISPLAY.law_angles,) or not np.all((brightness >= 0) & (brightness <= 1)):
        raise ValueError(f"event {identifier}: source brightness needs {DISPLAY.law_angles} values from 0 to 1")


def _validate_timing(timing, identifier):
    """Optional axial timing of a source: ``s_m`` ascending, ``t_ns`` monotonic."""
    s_m = np.asarray(timing.get("s_m"), float)
    t_ns = np.asarray(timing.get("t_ns"), float)
    weight = np.asarray(timing.get("weight", np.ones_like(s_m)), float)
    if (s_m.ndim != 1 or len(s_m) < 2 or t_ns.shape != s_m.shape or weight.shape != s_m.shape
            or not (np.isfinite(s_m).all() and np.isfinite(t_ns).all()
                    and np.isfinite(weight).all())):
        raise ValueError(f"event {identifier}: source timing needs finite s_m, t_ns "
                         "and weight arrays of one length of at least two")
    step_ns = np.diff(t_ns)
    if (np.any(np.diff(s_m) <= 0) or np.any(weight < 0)
            or not (np.all(step_ns >= 0) or np.all(step_ns <= 0))):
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


# --- The standalone page --------------------------------------------------------

def _embedded_payload(result: dict) -> str:
    """The payload as JSON that is safe inside a ``<script>`` element.

    ``<`` is escaped, so that ``</script>`` in a label cannot close the
    element; U+2028 and U+2029 are escaped because they end a line in older
    JavaScript.

    Example
    -------
    >>> _embedded_payload({"label": "</script>"})
    '{"label":"\\\\u003c/script>"}'
    """
    payload = json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return payload.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _fill(template: str, tokens: dict[str, str]) -> str:
    """The template with each token replaced by its text.

    Example
    -------
    >>> _fill("<p>__A__ __B__</p>", {"__A__": "x", "__B__": "y"})
    '<p>x y</p>'
    """
    for token, value in tokens.items():
        template = template.replace(token, value)
    return template


def _read_asset(*parts: str) -> str:
    """Text of a file in the ``assets`` directory of the package."""
    return files("lighthit").joinpath("assets", *parts).read_text(encoding="utf-8")


def _studio_page(payload: str) -> str:
    """The three.js (WebGL2) page, with its scripts inlined, around the JSON ``payload``."""
    return _fill(_read_asset("studio.html"), {
        "__STUDIO_CSS__": _read_asset("studio.css"),
        "__RESULT_JSON__": payload,
        "__VIEWER_SMOOTHING_JS__": _read_asset("event_viewer_smoothing.js"),
        "__STUDIO_MODEL_JS__": _read_asset("studio_model.js"),
        "__THREE_JS__": _read_asset("vendor", "three.min.js"),
        "__STUDIO_GL_JS__": _read_asset("studio_gl.js"),
        "__STUDIO_MOVIE_JS__": _read_asset("studio_movie.js"),
        "__STUDIO_APP_JS__": _read_asset("studio_app.js"),
    })


def _plotly_page(payload: str) -> str:
    """The Plotly page, with its scripts inlined, around the JSON ``payload``.

    Needs the optional dependency ``lighthit[viewer]`` (Plotly).
    """
    try:
        from plotly.offline import get_plotlyjs
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("Install lighthit[viewer] to build the legacy event viewer") from exc
    return _fill(_read_asset("legacy", "event_viewer.html"), {
        "__VIEWER_CSS__": _read_asset("legacy", "event_viewer.css"),
        "__PLOTLY_JS__": get_plotlyjs(),
        "__RESULT_JSON__": payload,
        "__VIEWER_SMOOTHING_JS__": _read_asset("event_viewer_smoothing.js"),
        "__VIEWER_SOURCE_JS__": _read_asset("event_viewer_source.js"),
        "__VIEWER_JS__": _read_asset("legacy", "event_viewer.js"),
    })


def write_event_viewer(result: dict | str | Path, output_path: str | Path, *,
                       json_path: str | Path | None = None, legacy: bool = False) -> Path:
    """Build a standalone HTML viewer and its portable JSON companion.

    The default viewer is a three.js (WebGL2) scene with analysis panels and
    frame-exact MP4 export; three.js is inlined from the package, so the page
    works offline and needs no Python plotting package.  ``legacy=True`` builds
    the alternative Plotly viewer, which requires ``lighthit[viewer]``.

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
    # 1. The payload, validated.
    if isinstance(result, (str, Path)):
        result = load_event_result(result)
    else:
        validate_event_viewer(result)

    # 2. The JSON companion.
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    companion = Path(json_path) if json_path is not None else output.with_suffix(".json")
    save_event_result(result, companion)

    # 3. The page.
    payload = _embedded_payload(result)
    output.write_text(_plotly_page(payload) if legacy else _studio_page(payload), encoding="utf-8")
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
