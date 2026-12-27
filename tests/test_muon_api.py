"""Settings and tables of the muon route entry point (lighthit.muon.api)."""
from types import SimpleNamespace

from lighthit.muon import api
from lighthit.prompt import ROUTE_PENCILS


def test_route_config_carries_the_documented_first_entry_settings():
    prompt = api.route_config().first_prompt
    assert {name: getattr(prompt, name) for name in ROUTE_PENCILS} == dict(ROUTE_PENCILS)
    assert prompt.batch_charge_tolerance_pe == 1e-6
    assert not prompt.screen


def test_tables_are_opened_once_and_reused():
    opened = object()
    calls = []
    stub = SimpleNamespace(_tables=None, _open_tables=lambda: calls.append(1) or opened)
    assert api.MuonTransport.tables(stub) is opened
    assert api.MuonTransport.tables(stub) is opened
    assert len(calls) == 1
