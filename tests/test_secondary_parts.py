"""Steps, OMs and budgets of the secondary packets in every unit of bands."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh  # noqa: E402
from lighthit.muon.secondary_parts import (example_secondary_call, every_part, packet_part,  # noqa: E402
                                           secondary_spectrum)
from test_secondary_first import case  # noqa: E402


@pytest.mark.parametrize("fuse_bands", [False, True])
def test_budgets_of_all_parts_add_up_to_epsilon(fuse_bands):
    """sum_{p,u} eps_{p,u} = eps over all packets, the primary included: a step emits in band b in
    exactly one unit that holds b, so each band contributes eps/B."""
    call = example_secondary_call(fuse_bands=fuse_bands)
    epsilon = call.config.batch_charge_tolerance_pe
    total_pe, secondary_pe = 0., 0.
    for number in range(len(call.packets)):
        for unit in range(len(call.spectrum.units)):
            part = packet_part(call, number, unit)
            if part is not None:
                total_pe += part.budget_pe
                secondary_pe += part.budget_pe * (number in call.secondary)
    assert total_pe == pytest.approx(epsilon, rel=1e-12)
    assert 0. < secondary_pe < epsilon


def test_an_om_is_reached_within_the_radius_of_the_call():
    """The OM at 600 m is out of 400 m and within 1000 m of every packet."""
    near = example_secondary_call()
    far = replace(near, radius_m=1000.)
    assert {tuple(oms) for _, oms in every_part(near)} == {(0,)}
    assert {tuple(oms) for _, oms in every_part(far)} == {(0, 1)}


def test_a_part_has_the_steps_that_emit_in_the_order_of_the_event():
    call = example_secondary_call()
    packet = replace(call.packets[2], indices=call.packets[2].indices[::-1])
    turned = replace(call, packets=[*call.packets[:2], packet, *call.packets[3:]])
    straight, back = packet_part(call, 2, 0), packet_part(turned, 2, 0)
    assert back.light.elements.row_index.tolist() == straight.light.elements.row_index.tolist()
    silent = replace(call.spectrum.units[0], valid=np.zeros(len(call.full_source), bool))
    spectrum = replace(call.spectrum, units=[silent])
    assert packet_part(replace(call, spectrum=spectrum), 2, 0) is None


def test_the_cone_of_a_part_is_frozen_at_the_index_of_its_unit():
    call = example_secondary_call()
    for unit in (0, 31):
        elements = packet_part(call, 2, unit).light.elements
        assert elements.cone_model == "frozen"
        assert elements.reference_phase_index == call.spectrum.tables["phase_index"][unit]


def test_grouped_settings_reject_other_element_methods_and_switch_the_screen_off():
    from lighthit.muon.secondary_parts import grouped_config
    settings = grouped_config(lh.PromptConfig(screen=True))
    assert settings.element_method == 'grouped' and not settings.screen
    with pytest.raises(ValueError, match='grouped'):
        grouped_config(lh.PromptConfig(element_method='pencils'))


def test_part_budget_of_all_the_light_of_a_unit_is_epsilon_over_bands(tmp_path):
    from lighthit.muon.secondary_parts import part_budget_pe
    kernel, source, _ = case(tmp_path)
    spectrum = secondary_spectrum(kernel, source, fuse_bands=False)
    for unit in spectrum.units:
        whole = source.subset(unit.valid)
        assert part_budget_pe(whole, unit, spectrum, batch_charge_tolerance_pe=1e-6) == pytest.approx(
            1e-6 / spectrum.bands)
