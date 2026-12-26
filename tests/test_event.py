"""Several sources in one event (lighthit.event): one clock, one OM selection."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.event import EventTransport, SourceComponent, common_time_origins  # noqa: E402
from lighthit.transport import HybridTransportResponse  # noqa: E402

from test_prompt import config, detector, spectral_medium  # noqa: E402


def shower(x):
    source = lh.SyntheticShower.gaussian(lh.SourcePose([x, 3., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=5., elements=30, seed=3)
    return replace(source.elements, cone_model="spectral")


@pytest.fixture
def kernel(tmp_path):
    return lh.TransportKernel(spectral_medium(), detector(count=4),
                              config(tmp_path, omega_per_ns=np.linspace(0., 1.2, 5),
                                     threshold_pe=1.0))


class FakeRoutes:
    """Route stand-in: fixed per-OM charges; honours extra charge and receivers."""

    def __init__(self, kernel, charges):
        self.kernel, self.charges, self.calls = kernel, charges, []

    def run(self, component, *, time_origin_ns=None, selection_extra_charge=None, receivers=None):
        q = self.charges[component.label]
        n_all = len(q)
        ids = np.arange(n_all) if receivers is None else np.asarray(receivers)
        self.calls.append(dict(label=component.label, receivers=None if receivers is None else ids.tolist(),
                               origins=np.asarray(time_origin_ns), extra=selection_extra_charge))
        q = q[ids]
        threshold = 0.0 if receivers is not None else self.kernel.config.threshold_pe
        extra = 0.0 if selection_extra_charge is None else np.asarray(selection_extra_charge)[ids]
        active = q.sum(1) + extra >= threshold
        nb = len(self.kernel.config.relative_time_edges_ns) - 1
        bins = np.zeros((len(ids), nb, 3))
        bins[:, 3, :] = np.where(active[:, None], q, 0.0)
        omega = self.kernel.config.omega_per_ns
        spectrum = np.repeat(q[:, 2][None, :], len(omega), axis=0).astype(complex)
        return HybridTransportResponse(None, omega, self.kernel.config.relative_time_edges_ns, spectrum,
                                       bins, q.copy(), np.asarray(time_origin_ns), active, "fake", {})


def transport_with(kernel, charges, monkeypatch):
    routes = FakeRoutes(kernel, charges)
    event = EventTransport(kernel)
    route = SimpleNamespace(kernel=kernel)
    monkeypatch.setattr(EventTransport, "shower_route", lambda self: route)
    monkeypatch.setattr(EventTransport, "_run", lambda self, component, **kw: routes.run(component, **kw))
    return event, routes


def test_only_the_refusal_of_a_track_sends_a_muon_to_the_shower_route(kernel, monkeypatch):
    """The class of the error decides, whatever its text; any other error of the route stays an error."""
    from lighthit.muon.universal_primary import MuonTrackRefused
    event = EventTransport(kernel)
    raised = []

    def muon_route(source, ancestry, **options):
        raise raised[-1]

    monkeypatch.setattr(EventTransport, "muon_route", lambda self: muon_route)
    monkeypatch.setattr(EventTransport, "shower_route", lambda self: lambda source, **options: "shower route")
    muon = SourceComponent("muon", shower(10.), ancestry={}, primary_uid=1, label="mu")
    raised.append(MuonTrackRefused("any words"))
    assert event._run(muon) == "shower route"
    assert [record["reason"] for record in event.route_fallbacks.values()] == ["any words"]
    event.route_fallbacks = {}
    raised.append(ValueError("unvalidated inner"))
    with pytest.raises(ValueError, match="unvalidated inner"):
        event._run(muon)
    assert not event.route_fallbacks


def test_om_active_only_in_the_sum_gets_both_sources(kernel, monkeypatch):
    # OM 0: 0.6 + 0.6 pe crosses 1 pe only together; OM 1 is bright in A only.
    charges = {"A": np.array([[0.4, 0.1, 0.1], [2.0, 0.5, 0.5], [0., 0., 0.], [0.01, 0., 0.]]),
               "B": np.array([[0.4, 0.1, 0.1], [0.0, 0.0, 0.0], [0., 0., 0.], [0.01, 0., 0.]])}
    event, routes = transport_with(kernel, charges, monkeypatch)
    response = event([SourceComponent("shower", shower(10.), label="A"),
                      SourceComponent("shower", shower(30.), label="B")])
    assert response.active.tolist() == [True, True, False, False]
    np.testing.assert_allclose(response.charge_components_pe, charges["A"] + charges["B"])
    np.testing.assert_allclose(response.components_pe[0, 3], (charges["A"] + charges["B"])[0])
    # A was run first without B's light, then completed on OM 0 only.
    completions = [call for call in routes.calls if call["receivers"] is not None]
    assert completions == [dict(label="A", receivers=[0], origins=completions[0]["origins"], extra=None)]
    origins = common_time_origins(kernel, [shower(10.), shower(30.)])
    for call in routes.calls:
        expected = origins if call["receivers"] is None else origins[call["receivers"]]
        np.testing.assert_array_equal(call["origins"], expected)
    assert response.metadata["route"] == "lighthit.event"
    assert response.metadata["completion_rounds"][0]["recomputed"] == {"A": 1}


def test_common_origin_is_the_earliest_of_all_sources(kernel):
    first, second = shower(10.), shower(30.)
    both = common_time_origins(kernel, [first, second])
    np.testing.assert_array_equal(both, np.minimum(common_time_origins(kernel, [first]),
                                                   common_time_origins(kernel, [second])))


def test_single_component_is_passed_through(kernel, monkeypatch):
    charges = {"A": np.array([[2.0, 0.5, 0.5]] * 4)}
    event, routes = transport_with(kernel, charges, monkeypatch)
    response = event([SourceComponent("shower", shower(10.), label="A")])
    assert routes.calls[0]["origins"].shape == () and routes.calls[0]["extra"] is None
    assert response.metadata["event_components"][0]["label"] == "A"


def test_component_and_flash_arguments_are_checked(kernel):
    with pytest.raises(ValueError):
        SourceComponent("muon", shower(10.))
    with pytest.raises(ValueError):
        SourceComponent("track", shower(10.))
    with pytest.raises(ValueError, match="laser_kernel"):
        EventTransport(kernel)(lh.IsotropicFlash.monochromatic([0., 0., 0.], 1e6, 450.))


def test_flash_goes_through_the_laser_kernel(tmp_path):
    from test_directional import directional_kernel
    laser = directional_kernel(tmp_path)
    flash = lh.IsotropicFlash.monochromatic([0., 0., 0.], 1e5, 450.)
    laser.build(source=flash)
    response = EventTransport(None, laser_kernel=laser)(flash)
    reference = laser.transport(flash)
    np.testing.assert_array_equal(response.charge_pe, reference.charge_pe)
    assert response.metadata["route"].startswith("lighthit.transport")
    with pytest.raises(ValueError, match="alone"):
        EventTransport(None, laser_kernel=laser)([flash, SourceComponent("shower", shower(10.))])


def test_om_out_of_reach_of_one_source_is_complete(kernel, monkeypatch):
    """A source with exactly zero charge at an OM (out of its range) needs no
    completion there; the OM is decided by the other source alone."""
    charges = {"A": np.array([[2.0, 0.5, 0.5], [0.0, 0.0, 0.0], [0.3, 0.1, 0.1], [0., 0., 0.]]),
               "B": np.array([[0.0, 0.0, 0.0], [1.5, 0.2, 0.1], [0.3, 0.1, 0.1], [0., 0., 0.]])}
    event, routes = transport_with(kernel, charges, monkeypatch)
    response = event([SourceComponent("shower", shower(10.), label="A"),
                      SourceComponent("shower", shower(30.), label="B")])
    assert response.active.tolist() == [True, True, True, False]
    completions = [(call["label"], call["receivers"]) for call in routes.calls
                   if call["receivers"] is not None]
    assert ("A", [1]) not in completions and ("B", [0]) not in completions


def test_shower_and_muon_routes_add_on_the_same_clock():
    from lighthit.constants import C_VACUUM_M_PER_NS
    from lighthit.direct_ring import example_step
    from lighthit.shower import transport_shower
    from lighthit.streamed import particle_ancestry

    root = os.environ.get("LIGHTHIT_DATA")
    if not root:
        pytest.skip("set LIGHTHIT_DATA to the prepared route tables")
    data = Path(root)
    model = lh.load_model(data / "model" / "bgvd-model.npz")
    centre_m = model.detector.positions_m[0]
    detector = model.detector.subset([0, 1])
    settings = lh.KernelConfig(cache_directory=data / "tables" / "rte-cache",
                               cache_policy="require", threshold_pe=0.)
    event = EventTransport(lh.TransportKernel(model.medium, detector, config=settings))

    # Put both sources off the OM axis. The muon crosses the height of OM 0.
    shower = example_step(point_m=centre_m + [8., 0., -3.])
    muon = example_step(point_m=centre_m + [6., 0., -10.], length_m=20.)
    uid = 1
    muon = replace(muon, uid=np.array([uid]),
                   end_ns=muon.start_ns + muon.length_m / C_VACUUM_M_PER_NS)
    primary = np.zeros(1, dtype=[("uid", int), ("parent_uid", int), ("pdgid", int),
                                  ("mass_GeV", float), ("e_kin_GeV", float),
                                  ("x_m", float), ("y_m", float), ("z_m", float),
                                  ("t_ns", float), ("creator", "U8")])
    primary["uid"] = uid
    ancestry = particle_ancestry(primary, muon.uid, uid)
    shower_component = SourceComponent("shower", shower)
    muon_component = SourceComponent("muon", muon, ancestry=ancestry, primary_uid=uid)

    shower_route = event.shower_route()
    origins_ns = common_time_origins(shower_route.kernel, [shower, muon])
    tables = shower_route.tables()
    shower_reference = transport_shower(
        shower_route.kernel, shower, config=shower_route.config, store=tables["store"],
        fold=tables["fold"], folded=tables["folded"], time_origin_ns=origins_ns)
    muon_reference = event.muon_route()(muon, ancestry, primary_uid=uid, time_origin_ns=origins_ns)
    assert np.any(shower_reference.charge_pe > 0.)
    assert np.any(muon_reference.charge_pe > 0.)

    for component, expected in [(shower_component, shower_reference), (muon_component, muon_reference)]:
        single = event([component], time_origin_ns=origins_ns)
        np.testing.assert_array_equal(single.time_origin_ns, origins_ns)
        for name in ("charge_components_pe", "components_pe", "spectrum_ge2_pe", "active"):
            np.testing.assert_array_equal(getattr(single, name), getattr(expected, name))

    mixed = event([shower_component, muon_component], time_origin_ns=origins_ns)
    np.testing.assert_array_equal(mixed.time_origin_ns, origins_ns)
    np.testing.assert_array_equal(mixed.active, shower_reference.active & muon_reference.active)
    for name in ("charge_components_pe", "components_pe", "spectrum_ge2_pe"):
        expected = getattr(shower_reference, name) + getattr(muon_reference, name)
        np.testing.assert_array_equal(getattr(mixed, name), expected)


def part(charge_pe, detailed):
    from lighthit.event import _Part
    return _Part(None, np.asarray(charge_pe, float), None, None, np.asarray(detailed, bool))


def test_screening_charge_inflates_only_estimated_scattered_charge():
    from lighthit.event import _screening_charge
    exact = part([[1., .5, .5]], [True])
    estimated = part([[-1., .5, -.5]], [False])
    # exact: 1 + .5 + .5 = 2;  estimated: max(-1, 0) + 3 (.5 + .5) = 3
    assert _screening_charge([exact, estimated], n_modules=1, safety=3.).tolist() == [5.]


def test_completion_settings_refuse_a_safety_below_one_and_no_rounds():
    from lighthit.event import CompletionSettings
    with pytest.raises(ValueError, match="safety"):
        CompletionSettings(safety=.9)
    with pytest.raises(ValueError, match="max_rounds"):
        CompletionSettings(max_rounds=0)


def test_zero_threshold_activates_only_detailed_oms_with_light():
    from lighthit.event import _EventReadout, _sum_responses
    bins = np.ones((2, 3, 3))
    parts = [_Part_with(charge=[[1., 0., 0.], [0., 0., 0.]], bins=bins)]
    readout = _EventReadout(None, np.arange(4.), 0.0, np.zeros(2))
    signal = _sum_responses(parts, readout)
    assert signal.active.tolist() == [True, False]
    assert signal.bins_pe[1].sum() == 0.0


def _Part_with(charge, bins):
    from lighthit.event import _Part
    return _Part(None, np.asarray(charge, float), bins, np.zeros((1, 2), complex),
                 np.array([True, True]))


def test_sum_refuses_an_om_above_threshold_that_is_not_detailed():
    from lighthit.event import _EventReadout, _Part, _sum_responses
    parts = [_Part(None, np.array([[2., 0., 0.]]), np.zeros((1, 3, 3)),
                   np.zeros((1, 1), complex), np.array([False]))]
    with pytest.raises(RuntimeError, match="lacks the detailed charge"):
        _sum_responses(parts, _EventReadout(None, np.arange(4.), 1.0, np.zeros(1)))


def test_flash_settings_of_new_and_earlier_bundles(tmp_path):
    """The bundle builder writes no ``scattered_receiver``; earlier bundles name the glass."""
    from lighthit.event import flash_receiver_settings
    path = tmp_path / "shower-data.json"
    glass = dict(scattering_degree=4, receiver_vertex=dict(angular_pairs=8))
    expected = dict(glass, source_degree=0)
    for named in ({}, dict(scattered_receiver="first-entry")):
        path.write_text(json.dumps(dict(kernel_settings=dict(glass, **named))))
        assert flash_receiver_settings(path) == expected
    for refused in (dict(glass, scattered_receiver="centre"), dict(scattering_degree=4), {}):
        path.write_text(json.dumps(dict(kernel_settings=refused)))
        with pytest.raises(ValueError, match="no first-entry receiver"):
            flash_receiver_settings(path)
