"""The band fold on synthetic spectra and kernels whose fold is known in closed form."""
import numpy as np
import pytest

from lighthit.band_fold import (BandFold, band_interpolation, cherenkov_columns, choose_bands,
                                fold_bundle, legendre_table, subdivided_log_radii)

WAVELENGTH_NM = np.linspace(400.0, 520.0, 6)
SCALE = np.linspace(0.6, 1.0, 6)
PHASE_INDEX = np.linspace(1.345, 1.333, 6)     # synthetic dispersion, not a calibration


def test_legendre_table_is_bonnet_against_numpy():
    x = np.linspace(-1, 1, 7)
    table = legendre_table(6, x)
    for ell in range(7):
        np.testing.assert_allclose(table[ell], np.polynomial.legendre.Legendre.basis(ell)(x),
                                   atol=1e-14)


def test_the_columns_are_the_frank_tamm_yield_times_the_cone_legendre():
    columns = cherenkov_columns(WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX, degree=3)
    mu = 1 / (columns.beta[None, :] * PHASE_INDEX[:, None])
    yield_ = SCALE[:, None] / WAVELENGTH_NM[:, None] ** 2 * np.clip(1 - mu ** 2, 0, None)
    for ell in range(4):
        np.testing.assert_allclose(columns.values[ell],
                                   yield_ * legendre_table(ell, np.clip(mu, -1, 1))[ell],
                                   rtol=1e-13, atol=1e-300)
    assert columns.beta[0] == 1.0
    assert columns.beta[-1] == pytest.approx(1 / PHASE_INDEX.max(), rel=1e-12)


def test_without_dispersion_one_band_folds_all_of_them_exactly():
    """n independent of lambda: F_l(lambda; beta) = (a_lambda / lambda^2) g_l(beta), so
    T_l[lambda, j] = (a_lambda / lambda^2) / (a_j / lambda_j^2) and the residual vanishes."""
    fold = BandFold.fit(wavelength_nm=WAVELENGTH_NM, scale=SCALE, phase_index=np.full(6, 1.34),
                        degree=4, rank=1, bands=(2,))
    ratio = (SCALE / WAVELENGTH_NM ** 2) / (SCALE[2] / WAVELENGTH_NM[2] ** 2)
    for ell in range(5):
        np.testing.assert_allclose(fold.interpolation[ell, :, 0], ratio, rtol=1e-10)
    assert fold.residual.max() < 1e-12


def test_the_node_bands_are_interpolated_by_themselves():
    columns = cherenkov_columns(WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX, degree=4)
    fit = band_interpolation(columns, (0, 3, 5))
    for ell in range(5):
        np.testing.assert_allclose(fit.interpolation[ell][[0, 3, 5]], np.eye(3), atol=1e-9)
    # all bands as nodes: nothing to interpolate, up to the conditioning of the
    # nearly parallel rows that the pseudo-inverse truncates
    assert band_interpolation(columns, tuple(range(6))).residual.max() < 1e-6


def test_the_greedy_choice_grows_from_the_best_single_band(monkeypatch):
    import lighthit.band_fold as band_fold
    columns = cherenkov_columns(WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX, degree=4)
    design = columns.beta > 0.8
    best = choose_bands(columns, rank=1, design=design)
    exhaustive = choose_bands(columns, rank=2, design=design)
    monkeypatch.setattr(band_fold, "EXHAUSTIVE_SUBSETS", 1)
    greedy = choose_bands(columns, rank=2, design=design)
    assert set(best) <= set(greedy) and list(greedy) == sorted(greedy)
    worst = lambda bands: band_interpolation(columns, bands).residual[:, design].max()  # noqa: E731
    assert worst(exhaustive) <= worst(greedy)


def synthetic_bundle(coefficients, *, absorption, speed, omega):
    bands, _, degrees, pairs, _, _ = coefficients.shape
    return dict(coefficients=coefficients, log_r=np.log([2.0, 5.0, 20.0]), omega=omega,
                absorption=np.asarray(absorption, float), speed=np.asarray(speed, float),
                phase="flight", degree=degrees - 1, acceptance_degree=1,
                pair_lambda=np.zeros(pairs, np.int64), pair_mu=np.zeros(pairs, np.int64))


@pytest.mark.parametrize("subdivide", [1, 3])
def test_a_constant_kernel_folds_to_the_sum_of_its_interpolation(subdivide):
    """K_lambda = K in every band, common absorption and speed: the folded kernel of
    node j is K sum_lambda T_l[lambda, j], a constant cubic."""
    fold = BandFold.fit(wavelength_nm=WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX,
                        degree=2, rank=2)
    rng = np.random.default_rng(1)
    kernel = rng.normal(size=(3, 2, 2)) + 1j * rng.normal(size=(3, 2, 2))   # (l, pair, w)
    coefficients = np.zeros((6, 2, 3, 2, 4, 2), complex)
    coefficients[..., 3, :] = kernel[None, None]
    bundle = synthetic_bundle(coefficients, absorption=np.full(6, 0.05),
                              speed=np.full(6, 0.22), omega=np.array([0.0, 0.4]))
    folded = fold_bundle(bundle, fold, subdivide=subdivide, dtype=np.complex128)
    expected = np.einsum("lmj,lpw->jlpw", fold.interpolation, kernel)
    out = folded["coefficients"]
    assert out.shape == (2, 2 * subdivide, 3, 2, 4, 2)
    for interval in range(2 * subdivide):
        np.testing.assert_allclose(out[:, interval, :, :, 3], expected, rtol=1e-12)
        np.testing.assert_allclose(out[:, interval, :, :, :3], 0, atol=1e-12)
    np.testing.assert_array_equal(folded["absorption"], 0.05)
    np.testing.assert_array_equal(folded["speed"], 0.22)
    np.testing.assert_allclose(folded["log_r"], subdivided_log_radii(np.log([2.0, 5.0, 20.0]),
                                                                     subdivide))


def test_a_cubic_kernel_without_relative_factor_folds_exactly():
    """Equal absorption and speed: the folded cubic is sum_lambda T_l[lambda, j] S_lambda,l,
    re-expanded about the start of each part of a subdivided interval."""
    fold = BandFold.fit(wavelength_nm=WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX,
                        degree=1, rank=3)
    rng = np.random.default_rng(2)
    coefficients = rng.normal(size=(6, 2, 2, 1, 4, 1)) + 0j
    bundle = synthetic_bundle(coefficients, absorption=np.full(6, 0.03),
                              speed=np.full(6, 0.2), omega=np.array([0.7]))
    folded = fold_bundle(bundle, fold, subdivide=2, dtype=np.complex128)
    log_r, new_log_r = bundle["log_r"], folded["log_r"]
    for part in range(4):
        old = part // 2
        x = np.linspace(new_log_r[part], new_log_r[part + 1], 5)
        powers = np.vander(x - log_r[old], 4)                      # x^3 .. x^0
        exact = np.einsum("lmj,mla,na->jln", fold.interpolation,
                          coefficients[:, old, :, 0, :, 0], powers)
        refit = np.einsum("jla,na->jln", folded["coefficients"][:, part, :, 0, :, 0],
                          np.vander(x - new_log_r[part], 4))
        np.testing.assert_allclose(refit, exact, rtol=1e-10, atol=1e-12)


def test_a_bundle_of_other_bands_or_without_flight_phase_is_refused():
    fold = BandFold.fit(wavelength_nm=WAVELENGTH_NM, scale=SCALE, phase_index=PHASE_INDEX,
                        degree=1, rank=2)
    bundle = synthetic_bundle(np.zeros((5, 2, 2, 1, 4, 1), complex), absorption=np.ones(5),
                              speed=np.ones(5), omega=np.zeros(1))
    with pytest.raises(ValueError):
        fold_bundle(bundle, fold)
    bundle = synthetic_bundle(np.zeros((6, 2, 2, 1, 4, 1), complex), absorption=np.ones(6),
                              speed=np.ones(6), omega=np.zeros(1))
    with pytest.raises(ValueError):
        fold_bundle(dict(bundle, phase="none"), fold)
