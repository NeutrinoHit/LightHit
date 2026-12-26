r"""A small artificial water, module and array for checking formulas.

Why
---
A check of a formula needs a medium that is quick to calculate and easy to
write down: three wavelengths, a quadratic acceptance, a Gaussian efficiency.
The numbers are round and describe no real water. The model of a calculation is
:func:`lighthit.baikal_model`.

Notation
--------
=========================  ==========================  ====  ===============================
symbol                     code                        unit  meaning
=========================  ==========================  ====  ===============================
:math:`x`                  ``cosine``                  1     arrival cosine at the module
:math:`\lambda`            ``wavelength_nm``           nm    wavelength
:math:`A(x)`               ``angular_acceptance``      1     angular acceptance
:math:`\eta(\lambda)`      ``spectral_efficiency``     1     spectral efficiency
:math:`\eta_0`             ``PEAK_EFFICIENCY``         1     peak of :math:`\eta`
:math:`\lambda_0`          ``PEAK_WAVELENGTH_NM``      nm    wavelength of the peak
:math:`\sigma_\eta`        ``EFFICIENCY_SIGMA_NM``     nm    Gaussian width of :math:`\eta`
:math:`a`                  ``OM_RADIUS_M``             m     radius of the glass sphere
:math:`g`                  ``g``                       1     mean cosine of the HG law
=========================  ==========================  ====  ===============================

Method
------
The response of an optical module (OM) is

.. math::
    A(x) = 0.45 + 0.45\,x + 0.10\,x^2, \qquad
    \eta(\lambda) = \eta_0 \exp\left[-\frac{(\lambda - \lambda_0)^2}
    {2\sigma_\eta^2}\right],

with :math:`A(1) = 1`, :math:`A(0) = 0.45`, :math:`A(-1) = 0.10`. The strings
stand on a regular polygon and the OMs at equal steps of height: OM :math:`m`
of string :math:`s` of cluster :math:`c` is at
:math:`\mathbf R_c + \boldsymbol\rho_s + (m - (N_m - 1)/2)\,\Delta z\,\hat z`.
"""
from dataclasses import replace

import numpy as np
from numpy.typing import ArrayLike

import lighthit as lh

#: Wavelength of the peak of the efficiency, nm.
PEAK_WAVELENGTH_NM = 450.0
#: Radius of the glass sphere of an OM, m; the effective area is :math:`\pi a^2`.
OM_RADIUS_M = 0.20
#: Peak of the spectral efficiency.
PEAK_EFFICIENCY = 0.20
#: Gaussian width :math:`\sigma_\eta` of the spectral efficiency, nm.
EFFICIENCY_SIGMA_NM = 90.0


def synthetic_medium_model() -> lh.SpectralMedium:
    """Return the artificial water at three visible wavelengths.

    Returns
    -------
    lighthit.SpectralMedium
        Optical properties, linear between three wavelengths.

    Example
    -------
    >>> synthetic_medium_model().band(PEAK_WAVELENGTH_NM).g
    0.9
    """
    return lh.SpectralMedium(
        wavelength_nm=[400., 450., 500.], absorption_per_m=[.030, .020, .040],
        scattering_per_m=[.030, .022, .017], phase_index=[1.344, 1.339, 1.336],
        group_index=[1.386, 1.374, 1.367], g=.9,
        provenance="artificial water for tests; not a calibration")


def angular_acceptance(cosine: ArrayLike) -> np.ndarray:
    """Acceptance :math:`A(x) = 0.45 + 0.45x + 0.10x^2` at the arrival cosine ``x``.

    Limits: :math:`A(1) = 1` head-on,
    :math:`A(0) = 0.45` transverse, :math:`A(-1) = 0.10` from the rear.

    Example
    -------
    >>> angular_acceptance([1.0, 0.0, -1.0]).tolist()
    [1.0, 0.45, 0.1]
    """
    x = np.asarray(cosine, float)
    return .45 + .45 * x + .10 * x * x


def spectral_efficiency(wavelength_nm: ArrayLike) -> np.ndarray:
    r"""Efficiency :math:`\eta(\lambda) = \eta_0 \exp[-(\lambda - \lambda_0)^2 / (2\sigma_\eta^2)]`.

    Parameters
    ----------
    wavelength_nm : array_like
        Wavelength :math:`\lambda`, nm.

    Returns
    -------
    ndarray
        :math:`\eta` of the same shape: :data:`PEAK_EFFICIENCY` at
        :data:`PEAK_WAVELENGTH_NM`, and times :math:`e^{-1/2}` at one
        :data:`EFFICIENCY_SIGMA_NM` away.

    Example
    -------
    >>> float(spectral_efficiency(450.0))
    0.2
    """
    wavelength = np.asarray(wavelength_nm, float)
    return PEAK_EFFICIENCY * np.exp(
        -0.5 * ((wavelength - PEAK_WAVELENGTH_NM) / EFFICIENCY_SIGMA_NM) ** 2)


def baikal_like_detector(*, clusters: int = 1, strings: int = 8, modules: int = 6,
                         cluster_pitch_m: float = 180., string_radius_m: float = 25.,
                         vertical_spacing_m: float = 15.) -> lh.DetectorArray:
    r"""Return a small deterministic array inspired by Baikal-GVD.

    The down-looking OMs stand on a regular polygon. Their effective area is π times the
    squared sphere radius :data:`OM_RADIUS_M`. The position of OM
    :math:`m` of string :math:`s` of cluster :math:`c` is

    .. math::
        \mathbf r_{c,s,m} = \mathbf R_c + \boldsymbol\rho_s + z_m \hat z,

    with the cluster centre :math:`\mathbf R_c` at :math:`c` times the
    cluster pitch along :math:`x`, the string offset :math:`\boldsymbol\rho_s`
    on a polygon of ``string_radius_m`` at azimuth :math:`2\pi s / N_s`, and
    :math:`z_m = (m - (N_m - 1)/2)` times the vertical spacing.

    The angular polynomial :math:`A(x) = 0.45 + 0.45x + 0.10x^2` has unit
    head-on acceptance :math:`A(1) = 1`, a rear acceptance :math:`A(-1) = 0.10`
    and a transverse acceptance :math:`A(0) = 0.45`. The spectral response
    :math:`\eta(\lambda) = \eta_0 \exp[-(\lambda - \lambda_0)^2 /
    (2\sigma_\eta^2)]` is Gaussian, with its maximum at :math:`\lambda_0`.

    Parameters
    ----------
    clusters : int
        Number of clusters, placed along :math:`x`.
    strings : int
        Strings per cluster, on a regular polygon.
    modules : int
        OMs per string.
    cluster_pitch_m : float
        Distance between cluster centres, m.
    string_radius_m : float
        Radius of the polygon of strings, m.
    vertical_spacing_m : float
        Distance between OMs on a string, m.

    Returns
    -------
    lighthit.DetectorArray
        Positions and orientations, response functions and integer IDs.

    Example
    -------
    >>> len(baikal_like_detector())
    48

    The acceptance at the rear is 0.10 and the efficiency at 450 nm
    is its peak:

    >>> detector = baikal_like_detector()
    >>> float(detector.angular_acceptance(-1.0)), float(detector.spectral_efficiency(450.0))
    (0.1, 0.2)
    """
    cluster_centres = np.zeros((clusters, 3))
    cluster_centres[:, 0] = np.arange(clusters) * cluster_pitch_m
    azimuth = np.arange(strings) * 2 * np.pi / strings
    string_offsets = np.column_stack((string_radius_m * np.cos(azimuth),
                                      string_radius_m * np.sin(azimuth),
                                      np.zeros(strings)))
    heights = (np.arange(modules) - (modules - 1) / 2) * vertical_spacing_m
    module_offsets = np.column_stack((np.zeros(modules), np.zeros(modules), heights))
    # r_{c,s,m} = R_c + rho_s + z_m e_z, ordered cluster, string, module.
    positions = (cluster_centres[:, None, None, :]
                 + string_offsets[None, :, None, :]
                 + module_offsets[None, None, :, :]).reshape(-1, 3)
    count = len(positions)
    orientations = np.tile([0., 0., -1.], (count, 1))
    return lh.DetectorArray(
        positions_m=positions, orientations=orientations,
        effective_area_m2=np.pi * OM_RADIUS_M ** 2,
        angular_acceptance=angular_acceptance, spectral_efficiency=spectral_efficiency,
        receiver_surface=lh.SphereSurface(OM_RADIUS_M),
        identifiers={
            "cluster_id": np.repeat(np.arange(clusters), strings * modules),
            "string_id": np.tile(np.repeat(np.arange(strings), modules), clusters),
            "module_id": np.tile(np.arange(modules), clusters * strings),
        },
        provenance="synthetic Baikal-like geometry and OM; not a calibration")


#: The acceptance :math:`0.45 + 0.45x + 0.10x^2` as a polynomial in
#: :math:`-x`, ascending powers: the form :class:`lighthit.OMResponse` stores.
ANGULAR_PARAMETERS = (0.45, -0.45, 0.10)


def tabulated_response(medium: lh.SpectralMedium) -> lh.OMResponse:
    """The synthetic OM response as tables at the wavelengths of ``medium``.

    The acceptance is the polynomial :data:`ANGULAR_PARAMETERS`; the
    efficiency is :func:`spectral_efficiency` at the stored wavelengths and
    linear between them; the transmission of the glass is one.

    Example
    -------
    >>> tabulated_response(synthetic_medium_model()).efficiency.round(4).tolist()
    [0.1714, 0.2, 0.1714]
    """
    wavelength_nm = np.asarray(medium.wavelength_nm, float)
    return lh.OMResponse(
        angular_parameters=np.array(ANGULAR_PARAMETERS),
        efficiency_wavelength_nm=wavelength_nm, efficiency=spectral_efficiency(wavelength_nm),
        transmission_wavelength_nm=wavelength_nm, transmission=np.ones(len(wavelength_nm)))


def baikal_like_model(**geometry) -> lh.BGVDModel:
    """The synthetic water and array as one model: it can be saved and given tables.

    Parameters
    ----------
    **geometry
        Arguments of :func:`baikal_like_detector`.

    Returns
    -------
    lighthit.BGVDModel
        Water, OMs and their tabulated response (:func:`tabulated_response`).

    Example
    -------
    >>> model = baikal_like_model(strings=8, modules=36, string_radius_m=60.0)
    >>> len(model.detector)
    288
    """
    medium = synthetic_medium_model()
    response = tabulated_response(medium)
    angular, spectral = response.functions()
    detector = replace(baikal_like_detector(**geometry),
                       angular_acceptance=angular, spectral_efficiency=spectral)
    return lh.BGVDModel(medium=medium, detector=detector, dataset="synthetic", fingerprint="",
                        om_response=response)
