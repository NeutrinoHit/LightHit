r"""The water as a function of wavelength, the spectral quadrature, and the OMs.

Why
---
The routes of LightHit need two inputs besides the source: the water at every
wavelength of the detected light, and the optical modules (OMs) with their
positions and responses. This module defines the three types that carry
them: :class:`SpectralMedium` (the tables of the water model of
:mod:`lighthit.medium`), :class:`WavelengthQuadrature` (the wavelengths at
which a route computes, and their weights) and :class:`DetectorArray` (the
OMs). The Baikal-GVD model fills them from the private ``bgvd_model`` or from
a stored file (:mod:`lighthit.bgvd`).

Notation
--------
========================  ===========================  ============
symbol                    name in the code             unit
========================  ===========================  ============
:math:`\lambda`           ``wavelength_nm``            nm
:math:`\mu_a, \mu_s`      ``absorption_per_m``,        1/m
                          ``scattering_per_m``
:math:`n, n_g`            ``phase_index``,             1
                          ``group_index``
:math:`\lambda_i, w_i`    quadrature nodes, weights    nm, nm
:math:`\mathbf{r}_k`      ``positions_m``              m
:math:`\hat o_k`          ``orientations``             unit vector
:math:`A_k`               ``effective_area_m2``        m²
:math:`\cos\eta`          head-on cosine               1
:math:`a(\cos\eta)`       ``angular_acceptance``       1
:math:`\varepsilon`       ``spectral_efficiency``      1
========================  ===========================  ============

Method
------
1. **Water at a wavelength** (:meth:`SpectralMedium.sample`). The tables of
   :math:`\mu_a, \mu_s, n, n_g` on the wavelengths :math:`\lambda_j` are
   interpolated linearly,

   .. math::
       y(\lambda) = y_j + \frac{\lambda - \lambda_j}{\lambda_{j+1} - \lambda_j}
                    (y_{j+1} - y_j), \qquad \lambda_j \le \lambda \le \lambda_{j+1};

   outside the tables a :class:`ValueError` is raised. The phase function is
   the same at all wavelengths, except a
   :class:`lighthit.phase_functions.Mixture` whose shares are given on the
   :math:`\lambda_j`: they are interpolated in the same way.
   :meth:`SpectralMedium.band` returns the :class:`lighthit.medium.Medium` of
   one wavelength.
2. **Spectral quadrature** (:meth:`WavelengthQuadrature.gauss_legendre`).
   A route integrates over the wavelength as
   :math:`\int_{\lambda_1}^{\lambda_2} F(\lambda)\, d\lambda \approx
   \sum_i w_i F(\lambda_i)` with the Gauss-Legendre nodes :math:`x_i` and
   weights :math:`w^{GL}_i` of :math:`[-1, 1]` mapped onto the interval,

   .. math::
       \lambda_i = \lambda_1 + h\,(x_i + 1), \qquad w_i = h\, w^{GL}_i,
       \qquad h = \frac{\lambda_2 - \lambda_1}{2},

   exact for polynomials of degree :math:`2N - 1` with :math:`N` nodes.
3. **Response of an OM** (:class:`DetectorArray`). OM :math:`k` at
   :math:`\mathbf{r}_k` looks along :math:`\hat o_k`. Light that arrives
   from the direction :math:`\hat s` (from the OM towards where the light
   comes from) has the head-on cosine :math:`\cos\eta = \hat o_k\cdot\hat s`,
   +1 for light that hits the OM head on. A photon of wavelength
   :math:`\lambda` counts with the weight

   .. math::
       A_k\; a(\cos\eta)\; \varepsilon(\lambda),

   the effective area, the angular acceptance and the spectral efficiency
   (quantum efficiency times the transmission of gel and glass). The
   geometric radius of the glass sphere is separate
   (:class:`lighthit.receiver.SphereSurface`). For Baikal-GVD
   :math:`A = \pi R^2`, :math:`a(\cos\eta) = \max(\sum_m p_m(-\cos\eta)^m, 0)`
   and :math:`\varepsilon` is tabulated (:class:`lighthit.bgvd.OMResponse`).

The figures are in :mod:`lighthit.figures.medium`; the documentation in the
section "Medium and detector" of ``docs/sources-and-models.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np
from numpy.polynomial.legendre import leggauss
from numpy.typing import ArrayLike

from .medium import Medium, asymmetry_or_none, chosen_phase_function, medium_record
from .phase_functions import PhaseFunction
from .receiver import SphereSurface


#: Anisotropy of the HG function that :class:`SpectralMedium` takes if neither
#: ``g`` nor a phase function is given: the value of LightHit for Baikal water
#: (:mod:`lighthit.medium`).
DEFAULT_ASYMMETRY = 0.9

#: Head-on cosines at which :class:`DetectorArray` checks its angular acceptance.
PROBE_COSINES = np.linspace(-1, 1, 17)

#: Wavelengths, nm, at which :class:`DetectorArray` checks its spectral efficiency.
PROBE_WAVELENGTHS_NM = np.array([350., 450., 550.])


def _finite_vector(values, name, *, positive=False):
    """``values`` as a finite, nonempty 1-D float array; positive if asked."""
    array = np.asarray(values, float)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite nonempty vector")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    return array


@dataclass(frozen=True)
class WavelengthQuadrature:
    r"""Wavelengths :math:`\lambda_i` and weights :math:`w_i` of a spectral integral.

    :math:`\int F(\lambda)\, d\lambda \approx \sum_i w_i F(\lambda_i)`
    (step 2 of the module docstring).

    Attributes
    ----------
    wavelength_nm : (N,) array
        Nodes :math:`\lambda_i`, increasing, nm.
    weight_nm : (N,) array
        Weights :math:`w_i > 0`, nm.

    Example
    -------
    The integral of :math:`\lambda^3` over 300-600 nm with two nodes is exact:

    >>> rule = WavelengthQuadrature.gauss_legendre(300.0, 600.0, nodes=2)
    >>> round(float(rule.weight_nm @ rule.wavelength_nm ** 3) / ((600.0 ** 4 - 300.0 ** 4) / 4), 14)
    1.0
    """
    wavelength_nm: np.ndarray
    weight_nm: np.ndarray

    def __post_init__(self):
        wavelength = _finite_vector(self.wavelength_nm, "wavelength_nm", positive=True)
        weight = _finite_vector(self.weight_nm, "weight_nm", positive=True)
        if wavelength.shape != weight.shape or np.any(np.diff(wavelength) <= 0):
            raise ValueError("quadrature wavelengths must increase and match weights")
        object.__setattr__(self, "wavelength_nm", wavelength)
        object.__setattr__(self, "weight_nm", weight)

    @classmethod
    def gauss_legendre(cls, low_nm: float, high_nm: float, nodes: int) -> WavelengthQuadrature:
        r"""Gauss-Legendre rule of ``nodes`` points on :math:`[\lambda_1, \lambda_2]`.

        :math:`\lambda_i = \lambda_1 + h(x_i + 1)`, :math:`w_i = h w^{GL}_i`,
        :math:`h = (\lambda_2 - \lambda_1)/2` (step 2 of the module docstring).

        Parameters
        ----------
        low_nm, high_nm : float
            :math:`\lambda_1 < \lambda_2`, nm.
        nodes : int
            Number of nodes :math:`N`. It has no default: it sets the
            accuracy of the spectral integral. The routes take
            ``KernelConfig.wavelength_nodes`` (32; with nine nodes the attenuated
            light at 100 m falls below 0.85 of the converged sum,
            ``tests/test_wavelength_quadrature.py``).

        Returns
        -------
        WavelengthQuadrature
            :math:`N` nodes :math:`\lambda_i` and weights :math:`w_i`, nm.

        Example
        -------
        The weights sum to the length of the interval:

        >>> float(WavelengthQuadrature.gauss_legendre(350.0, 600.0, nodes=5).weight_nm.sum())
        250.0
        """
        if not 0 < low_nm < high_nm:
            raise ValueError("require 0 < low_nm < high_nm")
        if isinstance(nodes, bool) or not isinstance(nodes, (int, np.integer)) or nodes < 1:
            raise ValueError("nodes must be a positive integer")
        x, w = leggauss(int(nodes))
        half = (high_nm - low_nm) / 2
        return cls(low_nm + half * (x + 1), half * w)


@dataclass(frozen=True)
class SpectralMedium:
    r"""The water model as tables over the wavelength (step 1 of the module docstring).

    Attributes
    ----------
    wavelength_nm : (J,) array
        Wavelengths :math:`\lambda_j` of the tables, increasing, at least two, nm.
    absorption_per_m : (J,) array
        :math:`\mu_a > 0`, 1/m.
    scattering_per_m : (J,) array
        :math:`\mu_s \ge 0`, 1/m.
    phase_index : (J,) array
        :math:`n > 0`.
    group_index : (J,) array
        :math:`n_g > 0`.
    g : float or None
        Anisotropy of the Henyey-Greenstein phase function, the same at every
        wavelength, :math:`-1 < g < 1`. Without ``g`` and ``phase_function``
        it is :data:`DEFAULT_ASYMMETRY`; None for every other function.
    provenance : str
        Where the tables come from.
    phase_function : lighthit.phase_functions.PhaseFunction
        The phase function in place of ``g``. The arrays of shares of a
        :class:`lighthit.phase_functions.Mixture` belong to the wavelengths
        ``wavelength_nm``.

    Example
    -------
    >>> water = SpectralMedium(
    ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06],
    ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
    >>> water.band(450.0).absorption_per_m
    0.05

    Molecules and particles, with the molecular share of the scattering
    falling towards the red:

    >>> from lighthit.phase_functions import FournierForand, Mixture, Rayleigh
    >>> mix = Mixture([Rayleigh(), FournierForand(1.10, 3.5835)], shares=[[0.2, 0.1], [0.8, 0.9]])
    >>> water = SpectralMedium(
    ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06], phase_function=mix,
    ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
    >>> [round(share, 12) for share in water.band(450.0).phase_function.shares]
    [0.15, 0.85]
    """
    wavelength_nm: np.ndarray
    absorption_per_m: np.ndarray
    scattering_per_m: np.ndarray
    phase_index: np.ndarray
    group_index: np.ndarray
    g: float | None = None
    provenance: str = "user-specified spectral medium"
    phase_function: PhaseFunction | None = None

    def __post_init__(self):
        wavelength = _finite_vector(self.wavelength_nm, "wavelength_nm", positive=True)
        if len(wavelength) < 2 or np.any(np.diff(wavelength) <= 0):
            raise ValueError("wavelength_nm must contain at least two increasing nodes")
        object.__setattr__(self, "wavelength_nm", wavelength)
        for name in ("absorption_per_m", "scattering_per_m", "phase_index", "group_index"):
            value = _finite_vector(getattr(self, name), name, positive=name != "scattering_per_m")
            if value.shape != wavelength.shape or (name == "scattering_per_m" and np.any(value < 0)):
                raise ValueError(f"{name} must match wavelength_nm")
            object.__setattr__(self, name, value)
        # the phase function: g, an object, or the default
        g = DEFAULT_ASYMMETRY if self.g is None and self.phase_function is None else self.g
        phase_function = chosen_phase_function(g, self.phase_function)
        if phase_function.spectral and phase_function.rows != len(wavelength):
            raise ValueError(f"the shares of the mixture have {phase_function.rows} wavelengths, "
                             f"wavelength_nm has {len(wavelength)}")
        object.__setattr__(self, "phase_function", phase_function)
        object.__setattr__(self, "g", asymmetry_or_none(phase_function))

    @property
    def wavelength_range_nm(self) -> tuple[float, float]:
        """First and last wavelength of the tables, nm."""
        return float(self.wavelength_nm[0]), float(self.wavelength_nm[-1])

    def sample(self, wavelength_nm: ArrayLike) -> dict[str, np.ndarray]:
        r"""The four coefficients at the wavelengths :math:`\lambda`, interpolated linearly.

        Parameters
        ----------
        wavelength_nm : float or array
            :math:`\lambda` inside :attr:`wavelength_range_nm`, nm.

        Returns
        -------
        dict
            ``absorption_per_m``, ``scattering_per_m``, ``phase_index``,
            ``group_index``, each of the shape of ``wavelength_nm``.

        Example
        -------
        >>> water = SpectralMedium(
        ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06],
        ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
        >>> water.sample([400.0, 475.0])["group_index"].round(12).tolist()
        [1.38, 1.365]
        """
        wavelength = np.asarray(wavelength_nm, float)
        low, high = self.wavelength_range_nm
        if not np.isfinite(wavelength).all() or np.any((wavelength < low) | (wavelength > high)):
            raise ValueError(f"wavelength outside medium range [{low:g}, {high:g}] nm")

        def interpolated(values):
            return np.interp(wavelength, self.wavelength_nm, values)

        return {"absorption_per_m": interpolated(self.absorption_per_m),
                "scattering_per_m": interpolated(self.scattering_per_m),
                "phase_index": interpolated(self.phase_index),
                "group_index": interpolated(self.group_index)}

    def band(self, wavelength_nm: float) -> Medium:
        """The :class:`lighthit.medium.Medium` of one wavelength, nm."""
        sampled = self.sample(float(wavelength_nm))
        return Medium(absorption_per_m=float(sampled["absorption_per_m"]),
                      scattering_per_m=float(sampled["scattering_per_m"]),
                      phase_function=self.phase_function_at(wavelength_nm),
                      group_index=float(sampled["group_index"]),
                      wavelength_nm=float(wavelength_nm), provenance=self.provenance)

    def phase_function_at(self, wavelength_nm: float) -> PhaseFunction:
        """The phase function at one wavelength, nm; the shares of a mixture are interpolated linearly."""
        if self.phase_function.spectral:
            return self.phase_function.at_wavelength(float(wavelength_nm), self.wavelength_nm)
        return self.phase_function

    def record(self) -> dict:
        """The tables and the phase function for a file (:meth:`lighthit.medium.Medium.record`)."""
        return medium_record(self)


@dataclass(frozen=True)
class DetectorArray:
    r"""The OMs: positions, orientations and one common response (step 3 of the module docstring).

    Attributes
    ----------
    positions_m : (K, 3) array
        Centres :math:`\mathbf{r}_k` of the OMs, m.
    orientations : (K, 3) array
        Directions :math:`\hat o_k`; normalised on construction. They point
        towards the accepted hemisphere: ``angular_acceptance(+1)`` is the
        head-on response.
    effective_area_m2 : float or (K,) array
        Effective area :math:`A_k > 0`, m².
    angular_acceptance : callable
        :math:`a(\cos\eta)`: array of head-on cosines to array of
        nonnegative weights.
    spectral_efficiency : callable
        :math:`\varepsilon(\lambda)`: array of wavelengths in nm to array of
        nonnegative efficiencies (quantum efficiency times transmission). An
        attribute ``wavelength_knots_nm`` on it, if present, gives the
        breakpoints of the tables to the spectral quadratures.
    identifiers : dict
        Arrays with one value per OM (cluster, string, channel, ...).
    provenance : str
        Where the OMs come from.
    receiver_surface : SphereSurface or None
        Glass sphere of the OMs. Every route counts the light at its first
        entry and needs it.

    Example
    -------
    >>> oms = DetectorArray(
    ...     positions_m=[[0., 0., 0.], [0., 0., 10.]], orientations=[[0., 0., -2.], [0., 0., -1.]],
    ...     effective_area_m2=0.15, angular_acceptance=lambda c: np.maximum(c, 0.0),
    ...     spectral_efficiency=lambda w: np.full(len(w), 0.2))
    >>> oms.orientations[0].tolist(), oms.head_on_cosine([0., 0., -5.]).tolist()
    ([0.0, 0.0, -1.0], [1.0, 1.0])
    """
    positions_m: np.ndarray
    orientations: np.ndarray
    effective_area_m2: np.ndarray | float
    angular_acceptance: Callable[[np.ndarray], np.ndarray]
    spectral_efficiency: Callable[[np.ndarray], np.ndarray]
    identifiers: dict = field(default_factory=dict)
    provenance: str = "user-specified detector"
    receiver_surface: SphereSurface | None = None

    def __post_init__(self):
        # positions and orientations: finite (K, 3)
        positions = np.asarray(self.positions_m, float)
        orientations = np.asarray(self.orientations, float)
        if (positions.ndim != 2 or positions.shape[1] != 3 or not len(positions)
                or not np.isfinite(positions).all() or orientations.shape != positions.shape
                or not np.isfinite(orientations).all()):
            raise ValueError("positions_m and orientations must be finite (N,3) arrays")
        norm = np.linalg.norm(orientations, axis=1)
        if np.any(norm <= 0):
            raise ValueError("detector orientations must be nonzero")
        orientations = orientations / norm[:, None]

        # one effective area per OM
        area = np.broadcast_to(np.asarray(self.effective_area_m2, float), (len(positions),)).copy()
        if not np.isfinite(area).all() or np.any(area <= 0):
            raise ValueError("effective_area_m2 must be finite and positive")

        # receiver surface and identifiers: one value per OM
        if self.receiver_surface is not None:
            if not isinstance(self.receiver_surface, SphereSurface):
                raise ValueError('unsupported receiver_surface geometry')
            self.receiver_surface.radii(len(positions))
        for name, value in self.identifiers.items():
            if np.asarray(value).shape != (len(positions),):
                raise ValueError(f"identifier {name!r} must contain one value per OM")

        # the response functions return finite nonnegative arrays of their input's shape
        angular = np.asarray(self.angular_acceptance(PROBE_COSINES.copy()), float)
        spectral = np.asarray(self.spectral_efficiency(PROBE_WAVELENGTHS_NM.copy()), float)
        if (angular.shape != PROBE_COSINES.shape or not np.isfinite(angular).all()
                or np.any(angular < 0) or spectral.shape != PROBE_WAVELENGTHS_NM.shape
                or not np.isfinite(spectral).all() or np.any(spectral < 0)):
            raise ValueError("detector response functions must return finite nonnegative arrays")
        object.__setattr__(self, "positions_m", positions)
        object.__setattr__(self, "orientations", orientations)
        object.__setattr__(self, "effective_area_m2", area)

    def __len__(self) -> int:
        """Number of OMs."""
        return len(self.positions_m)

    def subset(self, indices: ArrayLike) -> DetectorArray:
        """The OMs ``indices``, with their geometry, areas, identifiers and surfaces.

        Returns
        -------
        DetectorArray
            The selected OMs with the same response functions.
        """
        indices = np.asarray(indices)
        return replace(self, positions_m=self.positions_m[indices],
                       orientations=self.orientations[indices],
                       effective_area_m2=self.effective_area_m2[indices],
                       identifiers={k: np.asarray(v)[indices] for k, v in self.identifiers.items()},
                       receiver_surface=(None if self.receiver_surface is None else
                                         self.receiver_surface.subset(indices)))

    def head_on_cosine(self, source_position_m: ArrayLike) -> np.ndarray:
        r"""Head-on cosine :math:`\cos\eta_k = \hat o_k\cdot\hat s_k` of a point source.

        :math:`\hat s_k` is the unit vector from OM :math:`k` towards the
        source; :math:`+1` when the OM looks at the source.

        Parameters
        ----------
        source_position_m : (3,) array
            Position of the source, m.

        Returns
        -------
        (K,) array
            :math:`\cos\eta_k` of every OM.
        """
        toward_source = np.asarray(source_position_m, float)[None, :] - self.positions_m
        toward_source /= np.linalg.norm(toward_source, axis=1)[:, None]
        return np.sum(self.orientations * toward_source, axis=1)

    def angular_weight(self, source_position_m: ArrayLike) -> np.ndarray:
        r"""Angular acceptance :math:`a(\cos\eta_k)` of every OM for a point source, shape ``(K,)``."""
        return np.asarray(self.angular_acceptance(self.head_on_cosine(source_position_m)), float)

    def spectral_weight(self, wavelength_nm: ArrayLike) -> np.ndarray:
        r"""Spectral efficiency :math:`\varepsilon(\lambda)` at the wavelengths, nm; checked finite and nonnegative."""
        value = np.asarray(self.spectral_efficiency(np.asarray(wavelength_nm, float)), float)
        if not np.isfinite(value).all() or np.any(value < 0):
            raise ValueError("nonfinite or negative detector spectral response")
        return value


__all__ = ["WavelengthQuadrature", "SpectralMedium", "DetectorArray"]
