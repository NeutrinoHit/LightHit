"""The checks of the settings of the joint muon route."""
import pytest

pytest.importorskip("numba")
from lighthit.muon import joint_muon  # noqa: E402


@pytest.mark.parametrize('name, value', [
    ('ge2_skip_safety', .5), ('ge2_skip_near_factor', .5), ('ge2_skip_epsilon', 1.),
    ('first_source', 'rings'), ('ge2_fold_tolerance', 0.), ('ge2_z_step_m', 0.)])
def test_config_refuses_invalid_settings(name, value):
    with pytest.raises(ValueError, match=name if name != 'ge2_z_step_m' else 'grid'):
        joint_muon.JointMuonConfig(**{name: value})
