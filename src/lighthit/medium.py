r"""Optical properties of the water in one wavelength band.

Why
---
Every route of LightHit transports light of one wavelength band at a time
through a homogeneous, infinite medium and sums the bands afterwards. In one
band the water is described by five numbers: the absorption and scattering
coefficients, the anisotropy of the phase function, the group index and the
wavelength. :class:`Medium` holds them, checked once, so that no transport
function has to check them again. The wavelength dependence (the tables of the
water model) lives in :class:`lighthit.model.SpectralMedium`, which returns
one :class:`Medium` per band (:meth:`lighthit.model.SpectralMedium.band`).

Notation
--------
=====================  ========================  ===========================
symbol                 name in the code          unit
=====================  ========================  ===========================
:math:`\lambda`        ``wavelength_nm``         nm
:math:`\mu_a`          ``absorption_per_m``      1/m
:math:`\mu_s`          ``scattering_per_m``      1/m
:math:`\mu_t`          ``extinction_per_m``      1/m
:math:`g`              ``g``                     1
:math:`n`              ``phase_index``           1 (in ``SpectralMedium``)
:math:`n_g`            ``group_index``           1
:math:`c`              ``C_VACUUM_M_PER_NS``     m/ns
:math:`v_g`            ``speed_m_per_ns``        m/ns
:math:`\theta`         scattering angle          rad
=====================  ========================  ===========================

Method
------
The water model, in the order in which a photon meets it:

1. **Attenuation.** A photon travels a free path :math:`r` before it is
   absorbed or scattered with the probability density
   :math:`\mu_t e^{-\mu_t r}`, :math:`\mu_t = \mu_a + \mu_s`. The absorption
   length is :math:`1/\mu_a`, the scattering length :math:`1/\mu_s`.
2. **Scattering.** A scattered photon turns by the angle :math:`\theta` with
   the Henyey-Greenstein phase function, normalised per steradian,

   .. math::
       p(\cos\theta) = \frac{1}{4\pi}\,
           \frac{1 - g^2}{\left(1 + g^2 - 2g\cos\theta\right)^{3/2}},
       \qquad \int p\, d\Omega = 1,\qquad \langle\cos\theta\rangle = g .

   The formula is :func:`lighthit.single.hg_phase`. Its Legendre
   coefficients are :math:`g^\ell`, which the angular solvers use. The
   anisotropy :math:`g` is an input of the model: it is not derived from
   :math:`\mu_s`. For Baikal water LightHit takes :math:`g = 0.9` and does not
   use the tabulated scattering indicatrix of the private ``bgvd_model``
   (:func:`lighthit.bgvd.load_bgvd_model`).
3. **Refractive indices.** The phase index :math:`n(\lambda)` sets the
   Cherenkov angle, :math:`\cos\theta_c = 1/(\beta n)`; the group index

   .. math::
       n_g = n - \lambda\,\frac{dn}{d\lambda}

   sets the speed of a light pulse, :math:`v_g = c/n_g`. The routes time
   the light at :math:`v_g` (:attr:`Medium.speed_m_per_ns`).
   ``tests/test_medium.py`` checks this relation on the stored Baikal model.
4. **Spectral tables.** The Baikal water of the data bundle
   (``model/bgvd-model.npz``) tabulates :math:`\mu_a, \mu_s, n, n_g` on 26
   wavelengths from 350 to 600 nm in steps of 10 nm;
   :class:`lighthit.model.SpectralMedium` interpolates them linearly.

The figures of the model are in :mod:`lighthit.figures.medium` and in the
notebook ``notebooks/water_and_om.ipynb``; the section "Water and optical
module" of ``docs/sources-and-models.md`` describes them.

Approximations: the medium is homogeneous and infinite (no surface, no
layers); polarisation is not followed; the phase function does not depend on
the wavelength.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import C_VACUUM_M_PER_NS

#: Wavelength recorded for a one-band :class:`Medium` when none is given, nm.
#: The one-band transport uses only :math:`\mu_a, \mu_s, g, n_g`; the
#: wavelength labels the band and enters the keys of the stored tables.
#: 450 nm lies inside the 350-600 nm of the Baikal tables (step 4).
DEFAULT_WAVELENGTH_NM = 450.0


@dataclass(frozen=True)
class Medium:
    r"""The water in one wavelength band.

    Attributes
    ----------
    absorption_per_m : float
        Absorption coefficient :math:`\mu_a > 0`, 1/m. Zero absorption is not
        supported: the transport assumes every path is attenuated.
    scattering_per_m : float
        Scattering coefficient :math:`\mu_s \ge 0`, 1/m.
    g : float
        Anisotropy :math:`g = \langle\cos\theta\rangle` of the
        Henyey-Greenstein phase function, :math:`-1 < g < 1`.
    group_index : float
        Group index :math:`n_g > 0`.
    wavelength_nm : float
        Wavelength :math:`\lambda` of the band, nm (:data:`DEFAULT_WAVELENGTH_NM`).
    provenance : str
        Where the numbers come from.

    Example
    -------
    >>> water = Medium(absorption_per_m=0.05, scattering_per_m=0.02, g=0.9,
    ...                group_index=1.38)
    >>> round(water.extinction_per_m, 12), round(water.speed_m_per_ns, 6)
    (0.07, 0.217241)
    """
    absorption_per_m: float
    scattering_per_m: float
    g: float
    group_index: float
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM
    provenance: str = "user-specified"

    def __post_init__(self):
        for name in ("absorption_per_m", "scattering_per_m", "g", "group_index", "wavelength_nm"):
            value = float(getattr(self, name))
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
            object.__setattr__(self, name, value)
        if self.absorption_per_m <= 0 or self.scattering_per_m < 0:
            raise ValueError("Require absorption_per_m > 0 and scattering_per_m >= 0")
        if not -1 < self.g < 1:
            raise ValueError("HG requires -1 < g < 1")
        if self.group_index <= 0 or self.wavelength_nm <= 0:
            raise ValueError("Positive group index and wavelength required")

    @property
    def extinction_per_m(self) -> float:
        r"""Extinction coefficient :math:`\mu_t = \mu_a + \mu_s`, 1/m."""
        return self.absorption_per_m + self.scattering_per_m

    @property
    def speed_m_per_ns(self) -> float:
        r"""Group velocity :math:`v_g = c/n_g` of light in the band, m/ns."""
        return C_VACUUM_M_PER_NS / self.group_index


def synthetic_medium() -> Medium:
    r"""Test water near deep Baikal water at 450 nm; its values are no calibration.

    Absorption exceeds scattering and the phase function is strongly forward
    (:math:`\mu_a = 0.07` /m, :math:`\mu_s = 0.022` /m, :math:`g = 0.9`,
    :math:`n_g = 1.36`, 450 nm). The values are chosen by hand; the
    tests and examples use them.

    Example
    -------
    >>> synthetic_medium().extinction_per_m
    0.092
    """
    return Medium(absorption_per_m=0.07, scattering_per_m=0.022, g=0.9, group_index=1.36,
                  wavelength_nm=450.0, provenance="synthetic-near-baikal-not-calibration")
