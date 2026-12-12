"""Order 0 of the cone root: the closed form of a track, no light off the element, the spectral cone."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit import prompt
from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.prompt import PromptConfig
from test_prompt import config, cubic_acceptance, detector, spectral_medium

pytest.importorskip("numba")
from lighthit.prompt_order0 import order0_bins, order0_charge  # noqa: E402


def prepared_order0(kernel, source, settings=PromptConfig()):
    """Tables, OMs, the prepared source and the acceptance of ``kernel``."""
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    prepared = prompt.prepare_source(kernel, source, settings, tables=tables, positions_m=oms.positions_m)
    return tables, oms, prepared, kernel.acceptance()["alpha"]


def test_order0_of_a_track_is_the_closed_form(tmp_path):
    # Phi_0 = N_lambda / L_e e^{-mu_t d*} / (2 pi d_perp sin theta_c) A(s.n) on every
    # wavelength node, d* = d_perp / sin theta_c, for OMs 2-14 m off the middle of a 40 m track
    oms = detector(count=4)
    centre = np.array([12., 3., 0.])
    axis = np.array([0.3, 0.2, 0.93]) / np.linalg.norm([0.3, 0.2, 0.93])
    across = np.cross(axis, [1., 0., 0.])
    across /= np.linalg.norm(across)
    oms = replace(oms, positions_m=centre + np.array([2., 5., 9., 14.])[:, None] * across + 3. * axis)
    kernel = lh.TransportKernel(spectral_medium(), oms, config(tmp_path))
    source = lh.CherenkovTrack.centered(centre, axis, 40., beta=1.0)
    settings = PromptConfig()
    tables, om_set, prepared, alpha = prepared_order0(kernel, source, settings)
    charge = order0_charge(kernel, prepared, settings, tables=tables, oms=om_set, work=np.arange(4), alpha=alpha)

    cone = 1 / source.reference_phase_index
    sine = np.sqrt(1 - cone ** 2)
    expected = np.zeros(4)
    for om, position in enumerate(oms.positions_m):
        offset = position - centre
        d_perp = np.linalg.norm(offset - (offset @ axis) * axis)
        direction = cone * axis + sine * (offset - (offset @ axis) * axis) / d_perp
        acceptance = cubic_acceptance(direction @ -oms.orientations[om] / np.linalg.norm(oms.orientations[om]))
        for band, wavelength in enumerate(tables["wavelength_nm"]):
            per_m_nm = FRANK_TAMM_PREFACTOR_NM_PER_M / wavelength ** 2 * (1 - 1 / tables["phase_index"][band] ** 2)
            expected[om] += (tables["weight_nm"][band] * tables["efficiency"][band] * oms.effective_area_m2[om]
                             * per_m_nm * np.exp(-tables["mut"][band] * d_perp / sine)
                             / (2 * np.pi * d_perp * sine) * acceptance)
    # the cone root of every OM lies inside one element: the two differ only by rounding (2.5e-13 measured)
    np.testing.assert_allclose(charge, expected, rtol=1e-10)


def test_order0_is_zero_when_the_cone_root_lies_off_the_element(tmp_path):
    # the cone of a 1 m element at the origin along z, theta_c = acos(1/1.35),
    # passes an OM 3 m off the axis at z = -3/tan(theta_c) = -2.71 m, behind
    # the element: no unscattered light reaches the OM; an OM whose root lies
    # on the element gets light
    root_m = 3.0 / np.tan(np.arccos(1 / 1.35))
    oms = replace(detector(count=2), positions_m=np.array([[3., 0., -root_m], [3., 0., root_m + 0.5]]),
                  orientations=np.array([[-1., 0., 0.], [-1., 0., 0.]]))
    kernel = lh.TransportKernel(spectral_medium(), oms, config(tmp_path))
    track = lh.CherenkovTrack.centered([0., 0., 0.5], [0., 0., 1.], 1., beta=1.0)
    settings = PromptConfig()
    tables, om_set, prepared, alpha = prepared_order0(kernel, track, settings)
    charge = order0_charge(kernel, prepared, settings, tables=tables, oms=om_set, work=np.arange(2), alpha=alpha)
    assert charge[0] == 0.0 and charge[1] > 0.0
    bins = order0_bins(kernel, prepared, settings, tables=tables, oms=om_set, indices=np.arange(2), alpha=alpha)
    assert not np.any(bins[0])


def test_order0_of_a_spectral_cone_is_the_sum_of_its_frozen_nodes(tmp_path):
    # a spectral cone opens at n_b on every node; node b alone is the frozen
    # cone at n_b with that node's light, so the spectral order 0 is the sum
    # of the frozen order 0 of every node, each on a kernel of that node only
    from lighthit.model import WavelengthQuadrature
    oms = replace(detector(count=3), positions_m=np.array([[2., 0., 2.], [0., 5., 6.], [-2., -2., 4.]]))
    kernel = lh.TransportKernel(spectral_medium(), oms, config(tmp_path))
    step = lh.CherenkovTrack.centered([0., 0., 0.], [0., 0., 1.], 2., beta=1.0).to_elements(step_m=0.5)
    settings = PromptConfig()
    tables, om_set, prepared, alpha = prepared_order0(kernel, replace(step, cone_model="spectral"), settings)
    spectral = order0_charge(kernel, prepared, settings, tables=tables, oms=om_set, work=np.arange(3), alpha=alpha)
    total = np.zeros(3)
    for band, index in enumerate(tables["phase_index"]):
        single = lh.TransportKernel(spectral_medium(), oms, config(tmp_path / str(band)))
        single.wavelength = WavelengthQuadrature(kernel.wavelength.wavelength_nm[band:band + 1].copy(),
                                                 kernel.wavelength.weight_nm[band:band + 1].copy())
        frozen = replace(step, cone_model="frozen", reference_phase_index=float(index))
        tables_b, oms_b, prepared_b, alpha_b = prepared_order0(single, frozen, settings)
        total += order0_charge(single, prepared_b, settings, tables=tables_b, oms=oms_b, work=np.arange(3),
                               alpha=alpha_b)
    assert np.all(spectral > 0)
    np.testing.assert_allclose(spectral, total, rtol=1e-12)
