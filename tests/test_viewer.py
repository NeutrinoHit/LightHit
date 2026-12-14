import json
import shutil
import subprocess
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import ndtr

from lighthit import CherenkovTrack, DetectorArray, IsotropicFlash
from lighthit.viewer import (SCHEMA, load_event_result, save_event_result,
                             merge_event_viewers, source_timing, validate_event_viewer,
                             viewer_payload, write_event_viewer)


def payload():
    positions = [[0.0, 0.0, -1.0], [1.0, 0.0, 1.0]]
    components = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3) / 100
    components[0, 0, 2] *= -1  # signed Fourier bins are a supported diagnostic
    return {
        "schema": SCHEMA,
        "package_version": "test",
        "units": {"position": "m", "time": "ns", "signal": "m^-2"},
        "detector": {"label": "test", "positions_m": positions,
                     "cluster_id": [0, 0], "string_id": [0, 1],
                     "module_id": [0, 0]},
        "medium": {"provenance": "synthetic"},
        "readout": {"relative_time_edges_ns": [-1.0, 0.0, 1.0, 2.0]},
        "events": [{
            "event_id": "event", "label": "test event",
            "sources": [{"type": "axis", "position_m": [0.0, 0.0, 0.0],
                         "direction": [0.0, 0.0, 1.0], "extent_m": 2.0}],
            "time_origin_ns": [10.0, 11.0],
            "active": [True, False],
            "components": components.tolist(),
            "charge_components": components.sum(axis=1).tolist(),
            "diagnostics": {"elapsed_seconds": 0.1},
        }],
    }


def test_signed_payload_round_trip(tmp_path):
    value = payload()
    validate_event_viewer(value)
    path = save_event_result(value, tmp_path / "events.json")
    assert load_event_result(path) == value


def test_transport_response_converts_to_a_viewer_payload():
    detector = DetectorArray(
        [[0., 0., -1.], [1., 0., 1.]], [[0., 0., 1.], [0., 0., 1.]], .05,
        lambda x: np.ones_like(np.asarray(x, float)),
        lambda w: np.ones_like(np.asarray(w, float)),
        identifiers={"cluster": [2, 2], "string": [4, 5], "channel": [7, 8]})
    components = np.arange(2 * 3 * 3, dtype=float).reshape(2, 3, 3) / 100
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, False]),
        components_pe=components, charge_components_pe=components.sum(axis=1),
        metadata={"method": "isotropic"})
    source = IsotropicFlash.monochromatic([0., 0., 0.], 1e5, 450.)
    value = viewer_payload(response, source=source, event_id="flash",
                           label="test flash")
    validate_event_viewer(value)
    assert value["detector"]["cluster_id"] == [2, 2]
    assert value["detector"]["string_id"] == [4, 5]
    assert value["detector"]["module_id"] == [7, 8]
    assert value["events"][0]["sources"][0]["type"] == "point"
    assert value["events"][0]["label"] == "test flash"


def test_viewer_payload_drops_the_per_batch_audit_of_the_route():
    detector = DetectorArray([[0., 0., -1.], [1., 0., 1.]], [[0., 0., 1.], [0., 0., 1.]], .05,
                             lambda x: np.ones_like(np.asarray(x, float)),
                             lambda w: np.ones_like(np.asarray(w, float)))
    components = np.ones((2, 3, 3))
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, True]),
        components_pe=components, charge_components_pe=components.sum(axis=1),
        metadata={"elapsed_seconds": 2.5, "batches": [{"receivers": 2}] * 1000})
    source = IsotropicFlash.monochromatic([0., 0., 0.], 1e5, 450.)
    diagnostics = viewer_payload(response, source=source)["events"][0]["diagnostics"]
    assert diagnostics == {"elapsed_seconds": 2.5}


def test_self_contained_viewer_and_safe_json(tmp_path):
    value = payload()
    value["events"][0]["label"] = "</script><script>bad()</script>"
    path = write_event_viewer(value, tmp_path / "viewer.html", legacy=True)
    text = path.read_text()
    assert "__VIEWER_JS__" not in text
    assert "__VIEWER_SMOOTHING_JS__" not in text
    assert "Plotly" in text
    assert "3 ns Gaussian" in text
    assert "0+1 · prompt" in text
    assert "function smoothComponents" in text
    assert "</script><script>bad()" not in text
    assert json.loads((tmp_path / "viewer.json").read_text())["schema"] == SCHEMA


def test_viewer_uses_english_controls_and_small_source_arrows(tmp_path):
    path = write_event_viewer(payload(), tmp_path / "viewer.html", legacy=True)
    text = path.read_text()
    assert '<html lang="en">' in text
    assert "Open JSON" in text
    assert "Geometry and signal evolution" in text
    assert "Time histograms for all OMs" in text
    assert "sizeref:Math.max(2,Math.min(6,length*.03))" in text


def test_track_marker_uses_midpoint_and_half_length():
    value = payload()
    detector = DetectorArray(
        value["detector"]["positions_m"], [[0., 0., 1.]] * 2, .05,
        lambda x: np.ones_like(np.asarray(x, float)),
        lambda w: np.ones_like(np.asarray(w, float)))
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, False]),
        components_pe=np.asarray(value["events"][0]["components"]),
        charge_components_pe=np.asarray(value["events"][0]["charge_components"]),
        metadata={})
    track = CherenkovTrack.centered([1., 2., 3.], [0., 0., 1.], 10.)
    source = viewer_payload(response, source=track)["events"][0]["sources"][0]
    assert source["position_m"] == [1., 2., 3.]
    assert source["extent_m"] == 5.


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is unavailable")
def test_gaussian_display_preserves_signed_bin_integrals():
    edges = np.arange(-15., 26., 5.)
    raw = np.zeros((1, len(edges) - 1, 3))
    raw[0, 3] = [1., -2., 3.]
    helper = Path(__file__).resolve().parents[1] / "src/lighthit/assets/event_viewer_smoothing.js"
    script = (
        f"const s=require({json.dumps(str(helper))});"
        f"const x={json.dumps(raw.tolist())};"
        f"console.log(JSON.stringify([s.smoothComponents(x,{json.dumps(edges.tolist())},3),x]));"
    )
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True,
                            check=True)
    smoothed, unchanged = json.loads(result.stdout)
    np.testing.assert_array_equal(unchanged, raw)
    expected = np.array([
        quad(lambda time: (ndtr((right - time) / 3)
                           - ndtr((left - time) / 3)) / 5,
             0, 5)[0]
        for left, right in zip(edges[:-1], edges[1:], strict=True)])
    np.testing.assert_allclose(np.asarray(smoothed)[0],
                               expected[:, None] * [1., -2., 3.], atol=3e-7)


def test_viewer_accepts_payload_without_optional_medium_and_catches_async_errors(tmp_path):
    value = payload()
    value.pop("medium")
    path = write_event_viewer(value, tmp_path / "viewer.html")
    text = path.read_text()
    assert "data.medium?.provenance" in text
    assert 'load(JSON.parse($("result").textContent)).catch' in text


def test_viewer_avoids_spread_maximum_on_full_array_heatmaps(tmp_path):
    value = payload()
    count, bins = 2304, 160
    positions = np.zeros((count, 3))
    positions[:, 0] = np.arange(count)
    value["detector"]["positions_m"] = positions.tolist()
    value["detector"]["cluster_id"] = (np.arange(count) // 288).tolist()
    value["detector"]["string_id"] = (np.arange(count) // 36 % 8).tolist()
    value["detector"]["module_id"] = (np.arange(count) % 36).tolist()
    value["readout"]["relative_time_edges_ns"] = np.arange(bins + 1).tolist()
    value["events"][0]["components"] = np.zeros((count, bins, 3)).tolist()
    value["events"][0]["charge_components"] = np.zeros((count, 3)).tolist()
    value["events"][0]["time_origin_ns"] = np.zeros(count).tolist()
    value["events"][0]["active"] = np.zeros(count, bool).tolist()
    path = write_event_viewer(value, tmp_path / "large-viewer.html", legacy=True)
    text = path.read_text()
    assert "function maxAbs" in text
    assert "Math.max(...raw.flat()" not in text
    assert "Math.max(...z.flat()" not in text


def test_compatible_events_merge_and_duplicate_ids_are_rejected():
    first = payload()
    second = payload()
    second["events"][0]["event_id"] = "event-2"
    second["events"][0]["label"] = "second pose"
    merged = merge_event_viewers(first, second)
    assert [event["event_id"] for event in merged["events"]] == ["event", "event-2"]

    second["events"][0]["event_id"] = "event"
    with pytest.raises(ValueError, match="unique"):
        merge_event_viewers(first, second)


def test_incompatible_viewer_payloads_do_not_merge():
    first = payload()
    second = payload()
    second["readout"]["relative_time_edges_ns"][-1] = 3.0
    with pytest.raises(ValueError, match="readout"):
        merge_event_viewers(first, second)


@pytest.mark.parametrize("mutation", [
    lambda x: x.update(schema="wrong"),
    lambda x: x["events"][0].update(components=[]),
    lambda x: x["events"][0].update(time_origin_ns=[0.0]),
    lambda x: x["events"][0].update(active=[True]),
    lambda x: x["events"].append(dict(x["events"][0])),
])
def test_invalid_payload_is_rejected(mutation):
    value = payload()
    mutation(value)
    with pytest.raises(ValueError):
        validate_event_viewer(value)


def _timed(payload_value, **timing):
    source = payload_value["events"][0]["sources"][0]
    source["timing"] = {"s_m": [-2.0, 0.0, 2.0], "t_ns": [0.0, 6.0, 12.0],
                        "weight": [1.0, 1.0, 1.0], **timing}
    return payload_value


def test_track_payload_carries_emission_timing_on_the_detector_clock():
    detector = DetectorArray(
        payload()["detector"]["positions_m"], [[0., 0., 1.]] * 2, .05,
        lambda x: np.ones_like(np.asarray(x, float)),
        lambda w: np.ones_like(np.asarray(w, float)))
    value = payload()["events"][0]
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, False]),
        components_pe=np.asarray(value["components"]),
        charge_components_pe=np.asarray(value["charge_components"]), metadata={})
    track = CherenkovTrack.centered([1., 2., 3.], [0., 0., 1.], 30., time_ns=5.)
    timing = viewer_payload(response, source=track)["events"][0]["sources"][0]["timing"]
    assert timing["s_m"][0] == -15. and timing["s_m"][-1] == 15.
    assert timing["t_ns"][0] == 5.  # start of the track, at time_ns
    np.testing.assert_allclose(np.diff(timing["t_ns"]) / np.diff(timing["s_m"]),
                               1 / 0.299792458)


def test_source_timing_is_a_relativistic_front_weighted_by_photon_yield():
    z = np.linspace(-3., 3., 40)
    elements = SimpleNamespace(
        midpoints_m=np.column_stack((np.zeros_like(z), np.zeros_like(z), z)),
        photons=np.exp(-0.5 * z ** 2), length_m=np.full(len(z), .15),
        start_ns=20. + z / 0.299792458, end_ns=20. + (z + .15) / 0.299792458)
    timing = source_timing(elements, [0., 0., 0.], [0., 0., 1.], 3.)
    slope = np.polyfit(timing["s_m"], timing["t_ns"], 1)[0]
    assert slope == pytest.approx(1 / 0.299792458, rel=1e-6)
    assert max(timing["weight"]) == 1.
    assert timing["s_m"][np.argmax(timing["weight"])] == pytest.approx(0., abs=.1)


@pytest.mark.parametrize("bad", [
    {"t_ns": [0.0, 6.0]}, {"t_ns": [0.0, 9.0, 3.0]}, {"s_m": [0.0, 0.0, 2.0]},
    {"weight": [1.0, -1.0, 1.0]}, {"t_ns": [0.0, float("nan"), 3.0]}])
def test_invalid_source_timing_is_rejected(bad):
    with pytest.raises(ValueError, match="timing"):
        validate_event_viewer(_timed(payload(), **bad))
    validate_event_viewer(_timed(payload()))  # and the good block passes
    validate_event_viewer(_timed(payload(), t_ns=[12.0, 6.0, 0.0]))  # reversed motion


def test_viewer_has_a_detector_clock_and_source_animation(tmp_path):
    path = write_event_viewer(_timed(payload()), tmp_path / "viewer.html", legacy=True)
    text = path.read_text()
    assert 'id="clock"' in text and "Detector clock" in text
    assert "LightHitViewerSource" in text and "__VIEWER_SOURCE_JS__" not in text
    assert json.loads((tmp_path / "viewer.json").read_text())[
        "events"][0]["sources"][0]["timing"]["t_ns"] == [0.0, 6.0, 12.0]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is unavailable")
def test_source_animation_helper_moves_a_head_and_bins_on_the_detector_clock():
    helper = Path(__file__).resolve().parents[1] / "src/lighthit/assets/event_viewer_source.js"
    source = {"position_m": [0, 0, 0], "direction": [0, 0, 1], "shape": "track",
              "timing": {"s_m": [-2, 0, 2], "t_ns": [12, 6, 0]}}  # moves against +z
    script = (
        f"const s=require({json.dumps(str(helper))});const p=s.prepare({json.dumps(source)});"
        "const f=s.frame(p,3);"
        "console.log(JSON.stringify({rev:p.reversed,head:s.head(p,3),before:s.head(p,-1),"
        "after:s.head(p,13),hidden:s.frame(p,-Infinity).size,last:f.size.at(-1),"
        "bins:[-1,0,4.9,5,10].map(x=>s.binAt([0,5,10],x)),"
        "range:s.clockRange([0,10],[[0,1,0],[0,0,2]],[0,5,10],[3,20])}));")
    out = json.loads(subprocess.run(["node", "-e", script], capture_output=True, text=True,
                                    check=True).stdout)
    assert out["rev"] is True
    np.testing.assert_allclose(out["head"], [0, 0, 1])  # t=3 is halfway from s=2 to s=0
    assert out["before"] is None and out["after"] is None
    assert set(out["hidden"]) == {0} and out["last"] > 0
    assert out["bins"] == [-1, 0, 0, 1, 2]
    assert out["range"]["t0"] < 3 < 20 < out["range"]["t1"]


def _mixed_muon_source(include_secondaries=True):
    from lighthit import G4Shower, SpectralLightElements
    count, step = 40, 2.5
    z = np.arange(count)*step
    starts = np.column_stack((np.full(count, 2.), np.full(count, -4.), z))
    lengths = np.full(count, step)
    times = 10.+z/.299792458
    ends = times+step/.299792458
    coefficient = np.full(count, 2.5)
    uid = np.zeros(count, np.int64)
    if include_secondaries:
        starts = np.vstack((starts, [[200., 300., -1000.], [-300., -200., 5000.]]))
        lengths = np.r_[lengths, 30., 100.]
        times = np.r_[times, 1e6, 2e6]
        ends = np.r_[ends, 1e6+100., 2e6+333.]
        coefficient = np.r_[coefficient, 1e12, 1e12]
        uid = np.r_[uid, 1, 2]
    elements = SpectralLightElements(
        starts, np.tile([0., 0., 1.], (len(starts), 1)), lengths,
        coefficient, -coefficient, np.ones(len(starts)), times, ends,
        np.arange(len(starts)), uid)
    return G4Shower(elements, "synthetic-mixed-viewer-test", 0)


@pytest.mark.parametrize("metadata", [
    {"track_uid": 0}, {"ge2_basis": {"track_uid": 0}},
    {"automatic_track_selection": {"track_uid": 0, "reason": "dominant_straight_muon"}},
])
def test_selected_muon_geometry_and_head_clock_ignore_late_bright_secondaries(metadata):
    from lighthit.viewer import _display_sources
    mixed = _mixed_muon_source()
    original = {name: getattr(mixed.elements, name).copy() for name in
                ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta",
                 "start_ns", "end_ns", "row_index", "uid")}
    track = _display_sources(mixed, metadata)[0]
    assert track == _display_sources(_mixed_muon_source(False), metadata)[0]
    assert track["shape"] == "track" and track["track_uid"] == 0
    identified_muon = "automatic_track_selection" in metadata
    assert track["label"] == ("G4 muon track" if identified_muon else "G4 track")
    np.testing.assert_allclose(track["position_m"], [2., -4., 50.], atol=1e-13)
    np.testing.assert_allclose(track["direction"], [0., 0., 1.], atol=1e-13)
    assert track["extent_m"] == pytest.approx(50.)
    timing = track["timing"]
    np.testing.assert_allclose(timing["t_ns"], 10.+(np.asarray(timing["s_m"])+50.)/.299792458,
                               rtol=1e-13, atol=1e-12)
    assert max(timing["t_ns"]) < 350.  # secondaries are at 1–2 million ns
    for name, values in original.items():
        np.testing.assert_array_equal(getattr(mixed.elements, name), values)


def test_spectral_source_timing_does_not_multiply_integrated_yield_by_length():
    z = np.arange(6)-2.5
    coefficient = np.arange(1., 7.)
    elements = SimpleNamespace(
        midpoints_m=np.column_stack((np.zeros(6), np.zeros(6), z)),
        coefficient0=coefficient, length_m=np.array([10., 1., .01, 50., .4, 3.]),
        start_ns=20.+z/.299792458, end_ns=20.+z/.299792458)
    timing = source_timing(elements, [0., 0., 0.], [0., 0., 1.], 3., bins=6)
    np.testing.assert_allclose(timing["weight"], coefficient/coefficient.max(), rtol=0., atol=0.)


@pytest.mark.parametrize("metadata", [
    {}, {"track_uid": None}, {"ge2_basis": {"track_uid": None}},
    {"automatic_track_selection": {"reason": "no_muon"}},
    {"automatic_track_selection": {"reason": "curved_muon"}},
    {"automatic_track_selection": {"reason": "dominant_straight_muon"}},
    {"track_uid": 999},
])
def test_generic_shower_remains_a_spindle_without_an_identified_track(metadata):
    from lighthit.viewer import _display_sources
    sources = _display_sources(_mixed_muon_source(), metadata)
    assert sources[0]["shape"] == "spindle" and sources[0]["label"] == "G4 shower"
    assert _display_sources(None, metadata) == []


def test_primary_viewer_fix_preserves_detector_response_arrays():
    value = payload()["events"][0]
    detector = DetectorArray(payload()["detector"]["positions_m"], [[0., 0., 1.]]*2, .05,
                             lambda x: np.ones_like(np.asarray(x, float)),
                             lambda w: np.ones_like(np.asarray(w, float)))
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, False]),
        components_pe=np.asarray(value["components"]),
        charge_components_pe=np.asarray(value["charge_components"]),
        metadata={"ge2_basis": {"track_uid": 0}})
    before = {name:getattr(response, name).copy() for name in
              ("time_origin_ns", "active", "components_pe", "charge_components_pe")}
    result = viewer_payload(response, source=_mixed_muon_source())
    assert result["events"][0]["sources"][0]["shape"] == "track"
    for name, array in before.items():
        np.testing.assert_array_equal(getattr(response, name), array)
    np.testing.assert_array_equal(result["events"][0]["components"], before["components_pe"])


def _spectral(elements):
    from dataclasses import replace
    return replace(elements, cone_model="spectral")


def _vertex_shower():
    from lighthit import SourcePose, SyntheticShower
    pose = SourcePose([30., 10., -20.], [0.6, 0., 0.8])
    return _spectral(SyntheticShower.gaussian(pose, charged_track_length_m=200.0,
                                              elements=400, seed=3).elements)


def test_muon_and_shower_components_give_a_track_and_a_spindle():
    from lighthit.event import SourceComponent
    from lighthit.viewer import _display_sources
    muon = _spectral(_mixed_muon_source().elements)
    shower = _vertex_shower()
    components = [SourceComponent("muon", muon, {"element_family": np.zeros(len(muon), int)},
                                  primary_uid=0, label="muon"),
                  SourceComponent("shower", shower, label="vertex shower")]
    # explicit components win over any track named in the response metadata
    track, spindle = _display_sources(components, {"track_uid": 2})
    assert track["shape"] == "track" and track["track_uid"] == 0 and track["label"] == "muon"
    np.testing.assert_allclose(track["position_m"], [2., -4., 50.], atol=1e-12)
    assert track["extent_m"] == pytest.approx(50.) and max(track["timing"]["t_ns"]) < 350.
    assert spindle["shape"] == "spindle" and spindle["label"] == "vertex shower"
    np.testing.assert_allclose(spindle["direction"], [0.6, 0., 0.8], atol=0.02)
    np.testing.assert_allclose(spindle["position_m"], shower.centroid_m, atol=1.0)
    assert 1.0 <= spindle["extent_m"] < shower.extent_m
    t = np.asarray(spindle["timing"]["t_ns"])
    assert np.all(np.diff(t) > 0)  # grows along the axis, forwards in time
    # one component alone, and raw light elements, are accepted as well
    assert _display_sources(components[1], {}) == [spindle]
    raw = _display_sources(shower, {})[0]
    assert raw["shape"] == "spindle" and raw["position_m"] == spindle["position_m"]


def test_viewer_payload_takes_a_list_of_sources():
    from lighthit.event import SourceComponent
    value = payload()["events"][0]
    detector = DetectorArray(payload()["detector"]["positions_m"], [[0., 0., 1.]]*2, .05,
                             lambda x: np.ones_like(np.asarray(x, float)),
                             lambda w: np.ones_like(np.asarray(w, float)))
    response = SimpleNamespace(
        detector=detector, relative_time_edges_ns=np.array([-1., 0., 1., 2.]),
        time_origin_ns=np.array([10., 11.]), active=np.array([True, False]),
        components_pe=np.asarray(value["components"]),
        charge_components_pe=np.asarray(value["charge_components"]), metadata={})
    flash = IsotropicFlash.monochromatic([0., 0., 5.], 1e9, 450.)
    sources = viewer_payload(response, source=[SourceComponent("shower", _vertex_shower()), flash],
                             event_id="list")["events"][0]["sources"]
    assert [s["type"] for s in sources] == ["axis", "point"]
    assert sources[1]["time_ns"] == 0.0  # a flash keeps its emission time
    assert sources[0]["label"] == "shower"


def _late_light_shower(vertex, direction, late_share=0.02):
    """A forward shower whose prompt light moves at c, plus a few percent of
    light emitted microseconds later near its start (decays, captures)."""
    from lighthit import SpectralLightElements
    direction = np.asarray(direction, float) / np.linalg.norm(direction)
    s = np.linspace(0., 8., 200)
    late = np.linspace(0., 2., 20)
    along = np.r_[s, late]
    starts = np.asarray(vertex, float) + along[:, None] * direction
    times = np.r_[10. + s / .299792458, np.full(len(late), 1e4)]
    prompt = np.exp(-0.5 * ((s - 3.) / 1.5) ** 2)
    weights = np.r_[prompt, np.full(len(late), late_share * prompt.sum() / len(late))]
    count = len(along)
    elements = SpectralLightElements(
        starts, np.tile(direction, (count, 1)), np.full(count, .04), weights, -weights,
        np.ones(count), times, times + .1, np.arange(count), np.full(count, 7, np.int64))
    return _spectral(elements)


def test_fitted_front_follows_the_prompt_light_despite_late_emission():
    from lighthit.event import SourceComponent
    from lighthit.viewer import _display_sources
    shower = SourceComponent("shower", _late_light_shower([2., -4., 0.], [0.6, 0., 0.8]))
    spindle = _display_sources(shower, {})[0]
    t = np.asarray(spindle["timing"]["t_ns"])
    assert np.all(np.diff(t) > 0)                         # forwards along the axis
    np.testing.assert_allclose(spindle["direction"], [0.6, 0., 0.8], atol=1e-6)
    assert t.min() < 50.                                  # on the prompt clock, not at 10 us


def _header_event():
    from lighthit.event import SourceComponent
    muon = _spectral(_mixed_muon_source().elements)
    pion = [0.6, 0., 0.8]
    components = [SourceComponent("muon", muon, {"element_family": np.zeros(len(muon), int)},
                                  primary_uid=0, label="muon"),
                  SourceComponent("shower", _late_light_shower([2., -4., 0.], pion),
                                  label="hadronic shower")]
    header = {"vertex_m": [2., -4., 0.], "vertex_ns": 10.,
              "particles": [{"pdg": 13, "energy_GeV": 800., "direction": [0., 0., 1.]},
                            {"pdg": 211, "energy_GeV": 150., "direction": pion}],
              "parts": [{"roots": [0]}, {"roots": [1]}]}
    return components, header


def test_header_draws_components_from_the_vertex_with_their_primaries():
    from lighthit.viewer import _display_sources
    components, header = _header_event()
    track, spindle = _display_sources(components, {}, header)
    vertex = np.array(header["vertex_m"])
    for display, direction in ((track, [0., 0., 1.]), (spindle, [0.6, 0., 0.8])):
        np.testing.assert_allclose(display["direction"], direction, atol=1e-12)
        timing = display["timing"]
        start = np.asarray(display["position_m"]) - display["extent_m"] * np.asarray(direction)
        assert (start - vertex) @ np.asarray(direction) >= -1e-9          # starts at the vertex or after
        # the front leaves the vertex at vertex_ns and moves at c
        distance = (np.asarray(display["position_m"]) - vertex) @ np.asarray(direction) + np.asarray(timing["s_m"])
        np.testing.assert_allclose(timing["t_ns"], 10. + distance / .299792458, rtol=1e-12)
    assert track["shape"] == "track" and track["track_uid"] == 0
    np.testing.assert_allclose(track["position_m"], [2., -4., 50.], atol=1e-9)
    assert track["extent_m"] == pytest.approx(50.)
    assert spindle["shape"] == "spindle" and spindle["label"] == "hadronic shower"


def test_a_header_that_does_not_match_the_components_is_ignored():
    from lighthit.viewer import _display_sources
    components, header = _header_event()
    fitted = _display_sources(components, {})
    assert _display_sources(components, {}, dict(header, parts=[{"roots": [0]}])) == fitted
    assert _display_sources(components, {}, dict(header, parts=[{"roots": [0]}, {"roots": [5]}])) == fitted
    assert _display_sources(components, {}, None) == fitted


def test_axial_light_profile_sums_the_light_of_each_bin_and_clips_the_ends():
    from lighthit.viewer import axial_light_profile
    profile = axial_light_profile([-0.9, 0.1, 5.0, -7.0], [1., 2., 4., 8.], half_m=1., bins=2)
    assert profile.centres_m.tolist() == [-0.5, 0.5]
    assert profile.bin_of_step.tolist() == [0, 1, 1, 0]
    assert profile.light.tolist() == [9., 6.]
    assert profile.light.sum() == 15.  # nothing is lost beyond the ends


def test_weighted_quantiles_of_equal_weights_interpolate_the_values():
    from lighthit.viewer import _weighted_median, _weighted_quantiles
    values = np.array([3., 1., 2.])
    assert _weighted_quantiles(values, np.ones(3), (0., 1.)).tolist() == [1., 3.]
    assert _weighted_median(values, np.ones(3)) == 2.
    assert _weighted_median(values, np.array([1., 1., 5.])) == 2.  # weight 5 sits on the value 2


@pytest.mark.parametrize("metadata, expected", [
    ({}, None), (None, None), ({"track_uid": True}, None),
    ({"ge2_basis": {"track_uid": 4}, "track_uid": 5}, 4),
    ({"track_uid": 5, "automatic_track_selection": {"uid": 6}}, 5),
    ({"automatic_track_selection": {"primary_uid": 6, "uid": 7}}, 6)])
def test_selected_track_uid_follows_its_documented_precedence(metadata, expected):
    from lighthit.viewer import _display_track_uid
    assert _display_track_uid(metadata) == expected


@pytest.mark.parametrize("roots, valid", [
    ([[0], [1, 2]], True), ([[]], False), ([None], False), ([[3]], False),
    ([[-1]], False), ([[1.0]], False)])
def test_header_roots_must_be_nonempty_lists_of_known_particle_indices(roots, valid):
    from lighthit.viewer import _valid_roots
    assert _valid_roots(roots, particle_count=3) is valid


def test_track_marker_leaves_the_direction_of_the_caller_unchanged():
    from lighthit.viewer import _cherenkov_track_marker
    track = CherenkovTrack([0., 0., 0.], np.array([0., 0., 2.]), 10.)
    marker = _cherenkov_track_marker(track)
    np.testing.assert_array_equal(track.direction, [0., 0., 2.])
    np.testing.assert_array_equal(marker.direction, [0., 0., 1.])


def test_header_muon_without_light_has_no_display_axis():
    from dataclasses import replace
    from lighthit.event import SourceComponent
    from lighthit.viewer import _display_from_header
    components, header = _header_event()
    muon = components[0].source
    dark = replace(muon, coefficient0=np.zeros(len(muon)))
    component = SourceComponent("muon", dark, {"element_family": np.zeros(len(muon), int)},
                                primary_uid=0, label="muon")
    with np.errstate(all="raise"):
        assert _display_from_header(component, [0], header) is None
