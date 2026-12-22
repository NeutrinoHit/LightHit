r"""Phase functions of the water: the angular law of one scattering.

Why
---
A scattered photon turns by an angle :math:`\chi` with the density
:math:`p(\cos\chi)` per steradian. LightHit describes Baikal water by the
one-parameter Henyey-Greenstein (HG) function. Sea water scatters
differently: the molecules give the Rayleigh law, the particles a forward
peak much sharper than HG and a flat backward part. The Fournier-Forand (FF)
function with the parameters that Mobley et al. (2002) chose for the Petzold
data puts 1.8 % of the scatterings inside 0.01 degrees, and its Legendre
coefficient of degree 96 is 0.20 against :math:`4\cdot10^{-5}` for HG with
:math:`g = 0.9`. This module holds the functions behind one interface, so
that the transport takes any of them, a sum of them, or a measured table.

Notation
--------
=========================  =============================  ======================
symbol                     name in the code               unit
=========================  =============================  ======================
:math:`\chi`               ``angle_rad``                  rad
:math:`x`                  ``x``, :math:`1 - \cos\chi`    1
:math:`p`                  ``density``                    1/sr
:math:`g`                  ``g``                          HG asymmetry, 1
:math:`\beta_\ell`         ``legendre_coefficients``      1
:math:`u(\chi)`            ``share_beyond``, light        1
                           scattered by more than
                           :math:`\chi`
:math:`\delta_d`           ``depolarization``             1
:math:`n`                  ``particle_index``, index of   1
                           the particles relative to
                           the water
:math:`m`                  ``size_slope``, the number     1
                           of particles of radius
                           :math:`a` falls as
                           :math:`a^{-m}`
:math:`\nu`                :math:`(3 - m)/2`              1
:math:`\delta(\chi)`       ``delta``, FF variable         1
:math:`s_c`                ``shares`` of a mixture        1
=========================  =============================  ======================

Method
------
Every function is normalised, :math:`\int p\,d\Omega = 1`.

1. **Henyey-Greenstein** (:class:`HenyeyGreenstein`, :func:`hg_phase`):

   .. math::
       p = \frac{1}{4\pi}\,\frac{1 - g^2}{(1 + g^2 - 2g\cos\chi)^{3/2}},
       \qquad \beta_\ell = g^\ell .

2. **Rayleigh** (:class:`Rayleigh`), scattering by molecules whose light at
   :math:`90^\circ` has the depolarisation ratio :math:`\delta_d`:

   .. math::
       p = \frac{3}{8\pi(2 + \delta_d)}
           \left[(1 + \delta_d) + (1 - \delta_d)\cos^2\chi\right],
       \qquad \beta_2 = \frac{1 - \delta_d}{5(2 + \delta_d)},

   the other :math:`\beta_{\ell>0}` are zero. For pure water
   :math:`\delta_d = 0.039` (Zhang, Hu and He, Opt. Express 17, 5698 (2009)).
3. **Fournier-Forand** (:class:`FournierForand`): spheres with a power law of
   sizes in the anomalous-diffraction approximation. With
   :math:`\delta = 4\sin^2(\chi/2)/(3(n - 1)^2)` and
   :math:`\delta_\pi = \delta(\pi)` (Mobley, Sundman and Boss, Appl. Opt. 41,
   1035 (2002), eqs. 1-2):

   .. math::
       p = \frac{\nu(1 - \delta) - (1 - \delta^\nu)
           + [\delta(1 - \delta^\nu) - \nu(1 - \delta)]\sin^{-2}(\chi/2)}
           {4\pi(1 - \delta)^2\delta^\nu}
         + \frac{1 - \delta_\pi^\nu}{16\pi(\delta_\pi - 1)\delta_\pi^\nu}
           (3\cos^2\chi - 1) .

   The share inside :math:`\chi` is the integral of this formula:

   .. math::
       1 - u = \frac{1 - \delta^{\nu+1} - (1 - \delta^\nu)\sin^2(\chi/2)}
                    {(1 - \delta)\delta^\nu}
             + \frac{1 - \delta_\pi^\nu}{8(\delta_\pi - 1)\delta_\pi^\nu}
               \cos\chi\sin^2\chi .

4. **Table** (:class:`TabulatedPhaseFunction`): measured values, a smooth
   monotone cubic (PCHIP) of :math:`\ln p` in :math:`\ln\chi` between them,
   normalised here.
5. **Mixture** (:class:`Mixture`): :math:`p = \sum_c s_c p_c`. The shares
   may depend on the wavelength; this is the way to make :math:`p` follow
   :math:`\lambda`.
6. **Forward core** (:class:`ForwardCore`). FF, and a table continued as a
   power of the angle, grow without limit at :math:`\chi \to 0`. Inside
   :data:`CORE_ANGLE_DEG` they are replaced by a function linear in
   :math:`x`, continuous at the edge and with the same share of the light.
   Light turned by 0.01 degrees is displaced by 1.7 cm after 100 m.
7. **Numerical part.** What a class does not give in closed form comes from
   Gauss-Legendre panels in the angle (:func:`angle_rule`): the
   normalisation, :math:`\beta_\ell`, :math:`u(\chi)` and its inverse
   (:func:`share_grid`), and the arrays of the compiled loops
   (:meth:`PhaseFunction.table`).

``docs/phase-functions.md`` shows the functions and what each of them changes
in the light at an OM.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import PchipInterpolator

from ._portable import same_values

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from ._phase_function_numba import PhaseBound, PhaseTable
    from .medium import Medium

__all__ = ["PhaseFunction", "HenyeyGreenstein", "Rayleigh", "FournierForand", "TabulatedPhaseFunction",
           "Mixture", "hg_phase", "phase_function_from_record"]

#: Scattering angle below which a function that diverges forward is replaced
#: by the core of step 6, degrees.
CORE_ANGLE_DEG = 0.01

#: Below this :math:`|g|` the inverse of the HG share is expanded to first
#: order in :math:`g`; the exact formulas divide by :math:`g`.
SMALL_ASYMMETRY = 1e-6

#: Depolarisation ratio of the light scattered by pure water at 90 degrees
#: (Zhang, Hu and He, Opt. Express 17, 5698 (2009), table 1).
WATER_DEPOLARIZATION = 0.039

#: Below this :math:`|1 - \delta|` the FF formula is summed as a series: both
#: numerators vanish as :math:`(1 - \delta)^2`.
FF_SERIES_LIMIT = 0.02

#: Largest deviation of the integral of given values from 1 that is not
#: reported when a table is normalised.
SILENT_NORMALISATION = 0.01

#: Largest deviation of the sum of the mixture shares from 1.
SHARE_SUM_TOLERANCE = 1e-9

#: Gauss-Legendre nodes per angular panel of :func:`angle_rule`.
PANEL_ORDER = 12

#: Logarithmic panels of :func:`angle_rule` between the core and 180 degrees.
LOG_PANELS = 60

#: Uniform panels of :func:`angle_rule` per degree of the highest Legendre
#: polynomial: :math:`P_\ell(\cos\chi)` has :math:`\ell/2` periods between 0
#: and 180 degrees, so a panel covers one period.
PANELS_PER_DEGREE = 0.5

#: Largest :math:`|\beta_L|` at the last degree :math:`L` of the light of a
#: beam that is not reported (:func:`warn_if_cut_short`). FF with
#: n = 1.10 has 0.13 at L = 192, where the orders :math:`\ge 2` of a beam are
#: off by 4 to 5 %, and 0.09 at L = 384, where they are off by up to 1.7 %
#: (``scripts/phase_function_light.py``, 20 m from the source).
REPORTED_COEFFICIENT = 0.1

#: Fewest uniform panels of :func:`angle_rule`.
LEAST_UNIFORM_PANELS = 36

#: Nodes of :math:`p` in :class:`lighthit._phase_function_numba.PhaseTable`.
DENSITY_NODES = 2048

#: Nodes per variable of the azimuth integrals in ``PhaseTable``.
AZIMUTH_NODES = 320

#: Panels and Gauss-Legendre nodes of the azimuth integrals.
AZIMUTH_PANELS = 14
AZIMUTH_ORDER = 8

#: Steps of the share in ``PhaseTable.share_x``.
SHARE_STEPS = 8192


#: Name of the mark on an HG function that a medium made from its ``g``
#: (:func:`chosen_phase_function`). It is not a field: marked and unmarked
#: functions are equal.
MADE_FROM_G = "_made_from_g"

#: Factor of :meth:`PhaseFunction.largest_beyond` and :meth:`PhaseFunction.extremes`
#: that covers the variation between two nodes of their grid: 2048 nodes and
#: the angles of a table. In FF, Rayleigh, mixtures and tables the density
#: between two nodes does not exceed the larger of them and falls below the
#: smaller by at most 3e-6 (FF with n = 1.05), near the minimum
#: (``tests/test_phase_functions.py::test_the_bounds_hold_between_the_nodes``).
BOUND_MARGIN = 1.001


# ---------------------------------------------------------------------------
# 1. The HG formulas, used directly by the routes that know only HG
# ---------------------------------------------------------------------------

def hg_phase(cosine: ArrayLike, g: float) -> np.ndarray:
    r"""Henyey-Greenstein phase function per steradian.

    .. math::
        p(\cos\theta) = \frac{1}{4\pi}\,
        \frac{1 - g^2}{(1 + g^2 - 2g\cos\theta)^{3/2}} .

    Parameters
    ----------
    cosine : array
        :math:`\cos\theta`; clipped to :math:`[-1, 1]` (round-off of the
        spheroid angle can leave it).
    g : float
        Anisotropy :math:`\langle\cos\theta\rangle`.

    Returns
    -------
    array
        :math:`p`, 1/sr.

    Example
    -------
    >>> float(hg_phase(1.0, 0.0) * 4 * np.pi)
    1.0
    """
    cosine = np.clip(np.asarray(cosine, dtype=float), -1, 1)
    return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * cosine) ** 1.5)


def hg_angle_of_share(u: np.ndarray, g: float) -> np.ndarray:
    r"""Scattering angles beyond which the share ``u`` of the HG phase function lies.

    .. math::
        \cos\chi = \frac{1}{2g}\left[1 + g^2 -
                   \left(\frac{1 - g^2}{1 - g + 2gu}\right)^2\right],

    and :math:`\cos\chi = 2u - 1` at :math:`g = 0`.

    Parameters
    ----------
    u : array
        Shares between 0 and 1.
    g : float
        Asymmetry of the phase function.

    Returns
    -------
    array
        :math:`\chi`, rad, of the shape of ``u``.

    Example
    -------
    >>> np.degrees(hg_angle_of_share(np.array([0., .5, 1.]), 0.)).round(6).tolist()
    [180.0, 90.0, 0.0]
    >>> cosine = np.cos(hg_angle_of_share((np.arange(10000) + .5) / 10000, .9))
    >>> round(float(cosine.mean()), 4)
    0.9
    """
    if abs(g) < SMALL_ASYMMETRY:
        cosine = 2. * u - 1. + 1.5 * g * (1. - (2. * u - 1.)**2)
    else:
        cosine = (1. + g * g - ((1. - g * g) / (1. - g + 2. * g * u))**2) / (2. * g)
    return np.arccos(np.clip(cosine, -1., 1.))


def hg_share_beyond(cosine: np.ndarray, g: float) -> np.ndarray:
    r"""Share of the HG phase function at scattering angles beyond :math:`\arccos` ``cosine``.

    The inverse of :func:`hg_angle_of_share`:

    .. math::
        u = \frac{1}{2g}\left[\frac{1 - g^2}{\sqrt{1 + g^2 - 2g\cos\chi}} - (1 - g)\right].

    Parameters
    ----------
    cosine : array
        :math:`\cos\chi`.
    g : float
        Asymmetry of the phase function.

    Returns
    -------
    array
        :math:`u`, of the shape of ``cosine``.

    Example
    -------
    >>> u = np.array([.1, .5, .9])
    >>> hg_share_beyond(np.cos(hg_angle_of_share(u, .9)), .9).round(12).tolist()
    [0.1, 0.5, 0.9]
    """
    if abs(g) < SMALL_ASYMMETRY:
        return .5 * (1. + cosine) - .75 * g * (1. - cosine**2)
    return ((1. - g * g) / np.sqrt(1. + g * g - 2. * g * cosine) - (1. - g)) / (2. * g)


def hg_phase_extremes(g: float) -> PhaseExtremes:
    r"""The smallest and the largest value of the HG phase function.

    .. math::
        p_{min} = \frac{1 - |g|}{4\pi(1 + |g|)^2}, \qquad
        p_{max} = \frac{1 + |g|}{4\pi(1 - |g|)^2},

    at :math:`\cos = \mp 1` for :math:`g > 0`. In numpy; the compiled
    lookup has its own copy
    (:func:`lighthit._receiver_geometry_lookup.unit_tail_bound`), because
    numba may round :math:`(1 - |g|)^2` differently.

    Parameters
    ----------
    g : float
        HG asymmetry, :math:`|g| < 1`.

    Returns
    -------
    PhaseExtremes
        1/sr.

    Example
    -------
    An isotropic phase function is :math:`1/(4\pi)` everywhere:

    >>> phase = hg_phase_extremes(0.0)
    >>> bool(phase.minimum == phase.maximum == 1 / (4 * np.pi))
    True
    """
    a = abs(g)
    return PhaseExtremes(minimum=(1 - a) / (4 * np.pi * (1 + a) ** 2), maximum=(1 + a) / (4 * np.pi * (1 - a) ** 2))


# ---------------------------------------------------------------------------
# The interface
# ---------------------------------------------------------------------------

class PhaseExtremes(NamedTuple):
    """Smallest and largest value of a phase function, 1/sr."""
    minimum: float
    maximum: float


class KernelPhase(NamedTuple):
    r"""A phase function as arguments of a compiled loop (:meth:`PhaseFunction.kernel`).

    Attributes
    ----------
    g : float
        HG asymmetry. With a ``table`` it is the mean cosine and only grades
        meshes and scales; it enters no weight.
    table : PhaseTable or None
        None for HG: the loops then use its closed formulas.
    """
    g: float
    table: PhaseTable | None


class PhaseFunction:
    r"""The angular law of one scattering; the base of all functions of this module.

    A class needs :meth:`density` and :meth:`record`; everything else follows
    from them numerically (step 7) and is overridden where a formula exists.
    Objects are immutable, compare by value and can be keys of a dictionary.

    Example
    -------
    >>> water = Rayleigh(depolarization=0.039)
    >>> round(water.mean_cosine, 12), round(water.backward_share, 12)
    (0.0, 0.5)
    """

    # --- what a class has to give ---------------------------------------

    def density(self, angle_rad: ArrayLike) -> np.ndarray:
        r""":math:`p` at the scattering angles :math:`\chi \in [0, \pi]`, 1/sr."""
        raise NotImplementedError

    def record(self) -> dict:
        """The function as plain numbers and strings, for files and for the keys of tables.

        Two functions are the same exactly if their records are the same.
        :func:`phase_function_from_record` turns the record into the object.
        """
        raise NotImplementedError

    def angle_breaks(self) -> np.ndarray:
        """Angles, rad, at which the quadrature panels must end (knots of a table)."""
        return np.empty(0)

    # --- what follows ----------------------------------------------------

    def __call__(self, cosine: ArrayLike) -> np.ndarray:
        r""":math:`p` at the scattering cosines, 1/sr."""
        return self.density(np.arccos(np.clip(np.asarray(cosine, float), -1, 1)))

    @property
    def mean_cosine(self) -> float:
        r"""Mean scattering cosine :math:`\langle\cos\chi\rangle = \beta_1`."""
        return float(self.legendre_coefficients(1)[1])

    @property
    def backward_share(self) -> float:
        """Share of the light scattered by more than 90 degrees."""
        return float(self.share_beyond(np.pi / 2))

    @property
    def spectral(self) -> bool:
        """The function depends on the wavelength (a :class:`Mixture` with arrays of shares)."""
        return False

    def legendre_coefficients(self, degree: int) -> np.ndarray:
        r"""Coefficients :math:`\beta_\ell = 2\pi\int p\,P_\ell\,d\cos\chi`, :math:`\ell = 0..` ``degree``.

        They multiply :math:`(2\ell + 1)P_\ell/4\pi` in the series of
        :math:`p`; :math:`\beta_0 = 1`.

        Example
        -------
        >>> HenyeyGreenstein(0.5).legendre_coefficients(3).tolist()
        [1.0, 0.5, 0.25, 0.125]
        >>> FournierForand(1.10, 3.5835).legendre_coefficients(96)[[1, 96]].round(4).tolist()
        [0.93, 0.2016]
        """
        return _numerical_coefficients(self, int(degree)).copy()

    def share_beyond(self, angle_rad: ArrayLike) -> np.ndarray:
        r"""Share :math:`u(\chi)` of the light scattered by more than :math:`\chi`."""
        return share_grid(self).share_beyond(angle_rad)

    def angle_of_share(self, share: ArrayLike) -> np.ndarray:
        r"""The angle :math:`\chi` beyond which the share :math:`u` of the light is scattered, rad.

        With :math:`u` uniform on [0, 1] the angles follow the phase function.

        Example
        -------
        >>> dust = FournierForand(1.10, 3.5835)
        >>> round(float(dust.share_beyond(dust.angle_of_share(0.3))), 9)
        0.3
        """
        return share_grid(self).angle_of_share(share)

    def table(self) -> PhaseTable:
        """The arrays of the compiled loops (:class:`lighthit._phase_function_numba.PhaseTable`)."""
        return _compiled_table(self)

    def extremes(self) -> PhaseExtremes:
        """A lower bound of the smallest and an upper bound of the largest density, 1/sr."""
        density = _largest_from(self).density
        return PhaseExtremes(minimum=float(_node_density(self).min()) / BOUND_MARGIN, maximum=float(density[0]))

    def largest_beyond(self, x: ArrayLike) -> np.ndarray:
        r"""Upper bound of the density over all :math:`x' = 1 - \cos\chi' \ge x`, 1/sr.

        It never increases with :math:`x`; for a function with a peak or a
        rainbow behind it is larger than :math:`p(x)` in front of the peak.

        Example
        -------
        Rayleigh scattering is as strong backward as forward:

        >>> water = Rayleigh()
        >>> bool(water.largest_beyond(1.0) >= water(-1.0))
        True
        """
        bound = _largest_from(self)
        # the node at or before x bounds everything after it
        node = np.clip(np.searchsorted(bound.x, np.asarray(x, float), side="right") - 1, 0, len(bound.x) - 1)
        return bound.density[node]

    def bound(self) -> PhaseBound:
        """The upper bounds as arrays of the compiled loops (packet skipping of the muon light)."""
        return _compiled_bound(self)

    def kernel(self) -> KernelPhase:
        """The function as the arguments ``g`` and ``table`` of the compiled loops."""
        return KernelPhase(self.mean_cosine, self.table())

    def plot(self, ax: Axes | None = None, **style) -> Axes:
        r"""Draw :math:`p` against the scattering angle on a logarithmic scale.

        Parameters
        ----------
        ax : matplotlib axes, optional
            Axes to draw into; new ones without it.
        **style
            Passed to ``ax.plot``.

        Returns
        -------
        matplotlib.axes.Axes
        """
        if ax is None:
            import matplotlib.pyplot as plt
            _, ax = plt.subplots()
        angle_deg = np.concatenate((np.geomspace(0.1, 5.0, 100), np.linspace(5.0, 180.0, 351)))
        style.setdefault("label", repr(self))
        ax.plot(angle_deg, self.density(np.radians(angle_deg)), **style)
        ax.set_yscale("log")
        ax.set_xlabel(r"scattering angle $\chi$, degrees")
        ax.set_ylabel(r"$p$, 1/sr")
        ax.legend()
        return ax


# ---------------------------------------------------------------------------
# 6. The forward core
# ---------------------------------------------------------------------------

class ForwardCore(NamedTuple):
    r"""The function inside the core angle (step 6), linear in :math:`x`.

    .. math::
        p(x) = p_e + (p_0 - p_e)(1 - x/x_e), \qquad
        2\pi\int_0^{x_e} p\,dx = \pi x_e (p_0 + p_e) = F_e .

    Attributes
    ----------
    angle_rad : float
        Edge of the core, rad.
    edge : float
        :math:`p_e` at the edge, 1/sr.
    apex : float
        :math:`p_0` at :math:`\chi = 0`, 1/sr.
    """
    angle_rad: float
    edge: float
    apex: float

    @classmethod
    def with_share(cls, angle_rad: float, edge: float, share: float) -> ForwardCore:
        r"""The core that holds the share :math:`F_e` of the light.

        Example
        -------
        >>> core = ForwardCore.with_share(0.1, edge=1.0, share=0.05)
        >>> round(math.pi * (1 - math.cos(0.1)) * (core.apex + core.edge), 12)
        0.05
        """
        x_edge = 2 * math.sin(angle_rad / 2) ** 2
        return cls(angle_rad, edge, share / (math.pi * x_edge) - edge)

    def density(self, angle_rad: np.ndarray) -> np.ndarray:
        """:math:`p` at angles inside the core, 1/sr."""
        x_over_edge = (np.sin(angle_rad / 2) / math.sin(self.angle_rad / 2)) ** 2
        return self.edge + (self.apex - self.edge) * (1 - x_over_edge)


# ---------------------------------------------------------------------------
# 1-3. Functions given by formulas
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HenyeyGreenstein(PhaseFunction):
    r"""The Henyey-Greenstein function (step 1); ``Medium(g=0.9)`` means this function.

    Attributes
    ----------
    g : float
        Mean scattering cosine, :math:`-1 < g < 1`.

    Example
    -------
    >>> HenyeyGreenstein(0.9).mean_cosine, round(HenyeyGreenstein(0.9).backward_share, 4)
    (0.9, 0.0229)
    """
    g: float

    def __post_init__(self):
        object.__setattr__(self, "g", _finite("g", self.g))
        if not -1 < self.g < 1:
            raise ValueError(f"the HG asymmetry g must be in (-1, 1), got {self.g}")

    def density(self, angle_rad):
        # 1 + g^2 - 2 g cos = (1 - g)^2 + 4 g sin^2(chi/2)
        half_sine = np.sin(np.asarray(angle_rad, float) / 2)
        denominator = (1 - self.g) ** 2 + 4 * self.g * half_sine ** 2
        return (1 - self.g ** 2) / (4 * np.pi * denominator ** 1.5)

    def __call__(self, cosine):
        return hg_phase(cosine, self.g)

    def record(self):
        return {"kind": "henyey_greenstein", "g": self.g}

    @property
    def mean_cosine(self):
        return self.g

    def legendre_coefficients(self, degree):
        return self.g ** np.arange(int(degree) + 1)

    def share_beyond(self, angle_rad):
        return hg_share_beyond(np.cos(np.asarray(angle_rad, float)), self.g)

    def angle_of_share(self, share):
        return hg_angle_of_share(np.asarray(share, float), self.g)

    def kernel(self):
        return KernelPhase(self.g, None)

    def extremes(self):
        return hg_phase_extremes(self.g)


@dataclass(frozen=True)
class Rayleigh(PhaseFunction):
    r"""Scattering by molecules (step 2).

    Attributes
    ----------
    depolarization : float
        Depolarisation ratio :math:`\delta_d` of the light scattered at 90
        degrees, :math:`0 \le \delta_d < 1`. The default is pure water
        (:data:`WATER_DEPOLARIZATION`); 0 is the classical
        :math:`1 + \cos^2\chi`.

    Example
    -------
    >>> round(float(Rayleigh(0.0)(1.0) / Rayleigh(0.0)(0.0)), 12)
    2.0
    """
    depolarization: float = WATER_DEPOLARIZATION

    def __post_init__(self):
        object.__setattr__(self, "depolarization", _finite("depolarization", self.depolarization))
        if not 0 <= self.depolarization < 1:
            raise ValueError("depolarization must be in [0, 1)")

    def density(self, angle_rad):
        return self(np.cos(np.asarray(angle_rad, float)))

    def __call__(self, cosine):
        cosine = np.clip(np.asarray(cosine, float), -1, 1)
        ratio = self.depolarization
        return 3 / (8 * np.pi * (2 + ratio)) * ((1 + ratio) + (1 - ratio) * cosine ** 2)

    def record(self):
        return {"kind": "rayleigh", "depolarization": self.depolarization}

    def legendre_coefficients(self, degree):
        coefficients = np.zeros(int(degree) + 1)
        coefficients[0] = 1.0
        if degree >= 2:
            coefficients[2] = (1 - self.depolarization) / (5 * (2 + self.depolarization))
        return coefficients

    def share_beyond(self, angle_rad):
        # u = 2 pi int_{-1}^{c} p dc'
        cosine = np.cos(np.asarray(angle_rad, float))
        ratio = self.depolarization
        return (3 * (1 + ratio) * (1 + cosine) + (1 - ratio) * (1 + cosine ** 3)) / (4 * (2 + ratio))


@dataclass(frozen=True)
class FournierForand(PhaseFunction):
    r"""Scattering by particles with a power law of sizes (step 3).

    Attributes
    ----------
    particle_index : float
        Refractive index :math:`n` of the particles relative to the water,
        :math:`n > 1`.
    size_slope : float
        Slope :math:`m` of the size distribution (:math:`\mu` in Mobley et
        al.), :math:`3 < m < 5`.

    Example
    -------
    The parameters for the Petzold data, with the backward share 0.0183 of
    the paper:

    >>> dust = FournierForand(particle_index=1.10, size_slope=3.5835)
    >>> round(dust.backward_share, 4), round(dust.mean_cosine, 3)
    (0.0183, 0.93)
    """
    particle_index: float
    size_slope: float

    def __post_init__(self):
        for name in ("particle_index", "size_slope"):
            object.__setattr__(self, name, _finite(name, getattr(self, name)))
        if not self.particle_index > 1:
            raise ValueError("particle_index must be above 1 (relative to the water)")
        if not 3 < self.size_slope < 5:
            raise ValueError("size_slope must be between 3 and 5")

    @classmethod
    def from_backscatter(cls, backward_share: float) -> FournierForand:
        r"""The function with a given share of light beyond 90 degrees.

        One number does not fix two parameters. The pair is taken on the line
        :math:`n = 1.01 + 0.1542\,(m - 3)` of Mobley et al. (2002), eq. 7.

        Parameters
        ----------
        backward_share : float
            The share, for example 0.0183 for the Petzold data.

        Example
        -------
        >>> dust = FournierForand.from_backscatter(0.0183)
        >>> round(dust.particle_index, 3), round(dust.size_slope, 3)
        (1.1, 3.583)
        """
        from scipy.optimize import brentq

        def excess(size_slope):
            return _on_mobley_line(size_slope).backward_share - backward_share

        low, high = MOBLEY_SLOPES
        if not excess(low) <= 0 <= excess(high):
            raise ValueError(f"backward_share must be between {_on_mobley_line(low).backward_share:.2g} "
                             f"and {_on_mobley_line(high).backward_share:.2g}, got {backward_share}")
        return _on_mobley_line(brentq(excess, low, high, xtol=1e-14))

    def density(self, angle_rad):
        angle_rad = np.asarray(angle_rad, float)
        core = self.core
        outside = self.formula(np.maximum(angle_rad, core.angle_rad))
        return np.where(angle_rad < core.angle_rad, core.density(angle_rad), outside)

    def record(self):
        return {"kind": "fournier_forand", "particle_index": self.particle_index, "size_slope": self.size_slope}

    @property
    def core(self) -> ForwardCore:
        """The function inside :data:`CORE_ANGLE_DEG`."""
        return _fournier_forand_core(self)

    def formula(self, angle_rad: np.ndarray) -> np.ndarray:
        r"""The formula of step 3, without the core, at :math:`\chi > 0`, 1/sr.

        With :math:`e = 1 - \delta` and :math:`q = (1 - \delta^\nu - \nu e)/e^2`
        (:func:`power_remainder`) the first fraction is
        :math:`[-q + (q\delta - \nu)\sin^{-2}(\chi/2)]/(4\pi\delta^\nu)`: the
        zero of the denominator at :math:`\delta = 1` cancels.
        """
        nu = self.nu
        half_sine2 = np.sin(np.asarray(angle_rad, float) / 2) ** 2
        delta = self.delta_pi * half_sine2
        q = power_remainder(delta, nu)
        diffraction = (-q + (q * delta - nu) / half_sine2) / (4 * np.pi * delta ** nu)
        cosine2 = (1 - 2 * half_sine2) ** 2
        return diffraction + self.backward_term / (16 * np.pi) * (3 * cosine2 - 1)

    def share_beyond(self, angle_rad):
        r""":math:`u` from the integral of step 3; inside the core from :class:`ForwardCore`."""
        angle_rad = np.asarray(angle_rad, float)
        core = self.core
        beyond = 1 - self.share_inside(np.maximum(angle_rad, core.angle_rad))
        # inside the core 2 pi int_0^x p dx' with p linear in x'
        x = 2 * np.sin(angle_rad / 2) ** 2
        in_core = 1 - np.pi * x * (core.apex + core.density(angle_rad))
        return np.where(angle_rad < core.angle_rad, in_core, beyond)

    def share_inside(self, angle_rad: np.ndarray) -> np.ndarray:
        r""":math:`1 - u` of step 3 at :math:`\chi > 0`.

        :math:`(1 - \delta^k)/e = k + q_k e` keeps it finite at :math:`\delta = 1`.
        """
        nu = self.nu
        half_sine2 = np.sin(np.asarray(angle_rad, float) / 2) ** 2
        delta = self.delta_pi * half_sine2
        rest = 1 - delta
        upper = nu + 1 + power_remainder(delta, nu + 1) * rest
        lower = nu + power_remainder(delta, nu) * rest
        cosine = 1 - 2 * half_sine2
        sine2 = 4 * half_sine2 * (1 - half_sine2)
        return (upper - lower * half_sine2) / delta ** nu + self.backward_term / 8 * cosine * sine2

    @property
    def nu(self) -> float:
        r""":math:`\nu = (3 - m)/2`."""
        return (3 - self.size_slope) / 2

    @property
    def delta_pi(self) -> float:
        r""":math:`\delta_\pi = 4/(3(n - 1)^2)`."""
        return 4 / (3 * (self.particle_index - 1) ** 2)

    @property
    def backward_term(self) -> float:
        r""":math:`(1 - \delta_\pi^\nu)/((\delta_\pi - 1)\delta_\pi^\nu)`."""
        power = self.delta_pi ** self.nu
        rest = 1 - self.delta_pi
        return -(self.nu + float(power_remainder(np.array(self.delta_pi), self.nu)) * rest) / power


#: Slopes of the line of :meth:`FournierForand.from_backscatter`. At 3 the
#: formula of step 3 is singular; 5 is the end of the allowed slopes.
MOBLEY_SLOPES = (3.0001, 4.9999)


def _on_mobley_line(size_slope: float) -> FournierForand:
    """The FF function on the line of Mobley et al. (2002), eq. 7."""
    return FournierForand(particle_index=1.01 + 0.1542 * (size_slope - 3), size_slope=size_slope)


def power_remainder(delta: np.ndarray, power: float) -> np.ndarray:
    r""":math:`q = (1 - \delta^k - k e)/e^2` with :math:`e = 1 - \delta`, finite at :math:`\delta = 1`.

    For :math:`|e| <` :data:`FF_SERIES_LIMIT` from the binomial series
    :math:`q = -\sum_{j \ge 2} \binom{k}{j}(-1)^j e^{j-2}`.

    Example
    -------
    At :math:`\delta = 1`, :math:`q = -k(k - 1)/2`:

    >>> float(power_remainder(np.array(1.0), 3.0)), float(power_remainder(np.array(2.0), 3.0))
    (-3.0, -4.0)
    """
    delta = np.asarray(delta, float)
    e = 1 - delta
    near = np.abs(e) < FF_SERIES_LIMIT
    # the series
    series = np.zeros_like(delta)
    binomial = power * (power - 1) / 2
    e_near = np.where(near, e, 0.0)
    for j in range(2, 12):
        series -= binomial * (-1) ** j * e_near ** (j - 2)
        binomial *= (power - j) / (j + 1)
    # the direct form
    e_far = np.where(near, 1.0, e)
    direct = (1 - delta ** power - power * e_far) / e_far ** 2
    return np.where(near, series, direct)


@lru_cache(maxsize=64)
def _fournier_forand_core(phase: FournierForand) -> ForwardCore:
    """The core that keeps the share of the FF formula inside :data:`CORE_ANGLE_DEG`."""
    angle = math.radians(CORE_ANGLE_DEG)
    return ForwardCore.with_share(angle, edge=float(phase.formula(angle)), share=float(phase.share_inside(angle)))


# ---------------------------------------------------------------------------
# 4. A measured table
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TabulatedPhaseFunction(PhaseFunction):
    r"""A phase function given by numbers (step 4).

    The values may be in any unit, for example the measured volume scattering
    function: they are divided by their integral over the sphere
    (:attr:`integral_of_values`). A warning gives the integral if it differs
    from 1 by more than 1 %.

    Attributes
    ----------
    angle_deg : (N,) sequence
        Increasing scattering angles, degrees; the last is 180.
    values : (N,) sequence
        Positive values at these angles.
    below_first_angle : str, optional
        What to do between 0 and the first angle, which no measurement
        reaches: ``"constant"`` keeps the first value, ``"power"`` continues
        the power of the angle through the first two points. Much of the
        light of a sharp function is there, so there is no default. Not
        needed if the first angle is 0.

    Example
    -------
    >>> angles = np.linspace(1.0, 180.0, 180)
    >>> mine = TabulatedPhaseFunction(angle_deg=angles, values=Rayleigh(0.0)(np.cos(np.radians(angles))),
    ...                               below_first_angle="constant")
    >>> round(mine.integral_of_values, 4), round(mine.backward_share, 4)
    (1.0, 0.5)
    """
    angle_deg: Sequence[float]
    values: Sequence[float]
    below_first_angle: str | None = None

    def __post_init__(self):
        angles = np.asarray(self.angle_deg, float)
        values = np.asarray(self.values, float)
        if angles.ndim != 1 or angles.shape != values.shape or len(angles) < 3:
            raise ValueError("angle_deg and values must be vectors of the same length, at least 3")
        if not np.isfinite(angles).all() or np.any(np.diff(angles) <= 0) or angles[0] < 0:
            raise ValueError("angle_deg must increase from 0 or above")
        if angles[-1] != 180:
            raise ValueError(f"the last angle must be 180 degrees, got {angles[-1]:g}; add the value you assume there")
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("values must be finite and positive")
        if angles[0] > 0 and self.below_first_angle not in ("constant", "power"):
            raise ValueError(f"the table starts at {angles[0]:g} degrees: choose below_first_angle='constant' "
                             "or 'power' for the light scattered closer to forward")
        # tuples keep the object immutable and hashable
        object.__setattr__(self, "angle_deg", tuple(angles.tolist()))
        object.__setattr__(self, "values", tuple(values.tolist()))
        if self.below_first_angle == "power" and angles[0] > 0 and self.forward_power <= -2:
            raise ValueError(f"the first two points give p ~ angle^{self.forward_power:.2f}, whose integral "
                             "diverges at 0; use below_first_angle='constant'")
        if abs(self.integral_of_values - 1) > SILENT_NORMALISATION:
            warnings.warn(f"the given values integrate to {self.integral_of_values:.6g} over the sphere; "
                          "they are divided by it", stacklevel=3)

    def density(self, angle_rad):
        return _table_curve(self).density(angle_rad) / self.integral_of_values

    def record(self):
        return {"kind": "tabulated", "angle_deg": list(self.angle_deg), "values": list(self.values),
                "below_first_angle": self.below_first_angle}

    def angle_breaks(self):
        return np.radians(self.angle_deg)

    @property
    def forward_power(self) -> float:
        """The power of the angle through the first two points."""
        return (math.log(self.values[1] / self.values[0])
                / math.log(self.angle_deg[1] / self.angle_deg[0]))

    @property
    def integral_of_values(self) -> float:
        """Integral of the given values over the sphere; :meth:`density` is divided by it."""
        return _table_integral(self)

    def __repr__(self):
        return (f"TabulatedPhaseFunction({len(self.angle_deg)} angles from {self.angle_deg[0]:g} to 180 degrees, "
                f"below_first_angle={self.below_first_angle!r})")


@dataclass(frozen=True)
class TableCurve:
    """The curve through the given values, before the normalisation.

    Attributes
    ----------
    first_angle_rad : float
        First angle above 0; the PCHIP starts there.
    log_curve : PchipInterpolator
        :math:`\\ln p` against :math:`\\ln\\chi`.
    core : ForwardCore
        The function below ``core.angle_rad``.
    power : float
        Power of the angle between the core and the first angle.
    """
    first_angle_rad: float
    log_curve: PchipInterpolator
    core: ForwardCore
    power: float

    def density(self, angle_rad: ArrayLike) -> np.ndarray:
        """The curve at the angles, in the unit of the given values."""
        angle = np.asarray(angle_rad, float)
        inside = np.clip(angle, self.first_angle_rad, np.pi)
        value = np.exp(self.log_curve(np.log(inside)))
        # below the first angle, a power of the angle down to the core
        ratio = np.clip(angle, self.core.angle_rad, self.first_angle_rad) / self.first_angle_rad
        value = value * ratio ** self.power
        return np.where(angle < self.core.angle_rad, self.core.density(angle), value)


@lru_cache(maxsize=64)
def _table_curve(table: TabulatedPhaseFunction) -> TableCurve:
    """The curve of a table with the behaviour the user chose below the first angle."""
    angles = np.radians(table.angle_deg)
    values = np.asarray(table.values)
    if angles[0] == 0:
        # the value at 0 is given: linear in x between 0 and the first angle above it
        core = ForwardCore(angle_rad=float(angles[1]), edge=float(values[1]), apex=float(values[0]))
        return TableCurve(float(angles[1]), PchipInterpolator(np.log(angles[1:]), np.log(values[1:])), core, 0.0)
    first = float(angles[0])
    log_curve = PchipInterpolator(np.log(angles), np.log(values))
    if table.below_first_angle == "constant":
        return TableCurve(first, log_curve, ForwardCore(first, float(values[0]), float(values[0])), 0.0)
    # power: 2 pi int_0^c p_1 (chi/chi_1)^k chi dchi = 2 pi p_c c^2/(k + 2)
    power = table.forward_power
    core_angle = min(first, math.radians(CORE_ANGLE_DEG))
    edge = float(values[0]) * (core_angle / first) ** power
    share = 2 * math.pi * edge * core_angle ** 2 / (power + 2)
    return TableCurve(first, log_curve, ForwardCore.with_share(core_angle, edge, share), power)


@lru_cache(maxsize=64)
def _table_integral(table: TabulatedPhaseFunction) -> float:
    """Integral of the curve of a table over the sphere."""
    rule = _panels(table.angle_breaks(), degree=0)
    return float(np.sum(rule.solid_angle_sr * _table_curve(table).density(rule.angle_rad)))


# ---------------------------------------------------------------------------
# 5. A mixture
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Mixture(PhaseFunction):
    r"""A sum of phase functions with shares of the scattering (step 5).

    The share :math:`s_c` of a component is its part of :math:`\mu_s`: for
    molecules and particles :math:`s_w = \mu_{s,w}/(\mu_{s,w} + \mu_{s,p})`.

    Attributes
    ----------
    components : sequence of PhaseFunction
        The functions :math:`p_c`.
    shares : sequence
        One share per component, :math:`\sum_c s_c = 1`: numbers, or arrays
        over the wavelengths of the :class:`lighthit.model.SpectralMedium`
        that takes the mixture.

    Example
    -------
    >>> water, dust = Rayleigh(), FournierForand(1.10, 3.5835)
    >>> mix = Mixture([water, dust], shares=[0.1, 0.9])
    >>> round(mix.mean_cosine / dust.mean_cosine, 12)
    0.9
    >>> over_wavelength = Mixture([water, dust], shares=[[0.2, 0.1], [0.8, 0.9]])
    >>> over_wavelength.spectral, over_wavelength.at_row(1) == mix
    (True, True)
    """
    components: Sequence[PhaseFunction]
    shares: Sequence

    def __post_init__(self):
        components = tuple(self.components)
        if not components or not all(isinstance(c, PhaseFunction) and not c.spectral for c in components):
            raise ValueError("components must be phase functions that do not depend on the wavelength")
        if len(self.shares) != len(components):
            raise ValueError(f"one share per component required: {len(components)} components, "
                             f"{len(self.shares)} shares")
        # (C,) numbers or (C, J) over the wavelengths; a number among arrays is the same at every wavelength
        arrays = np.broadcast_arrays(*[np.asarray(share, float) for share in self.shares])
        shares = np.stack(arrays)
        if shares.ndim > 2 or not np.isfinite(shares).all() or np.any(shares < 0):
            raise ValueError("shares must be nonnegative numbers or vectors over the wavelength")
        total = shares.sum(axis=0)
        if np.any(np.abs(total - 1) > SHARE_SUM_TOLERANCE):
            raise ValueError(f"the shares must add to 1, got {np.ravel(total)[np.argmax(np.abs(np.ravel(total) - 1))]}")
        object.__setattr__(self, "components", components)
        object.__setattr__(self, "shares", _nested_tuple(shares))

    @property
    def spectral(self):
        return isinstance(self.shares[0], tuple)

    @property
    def rows(self) -> int:
        """Number of wavelengths of the shares; 0 if they are numbers."""
        return len(self.shares[0]) if self.spectral else 0

    def at_row(self, row: int) -> Mixture:
        """The mixture at one wavelength of the shares."""
        return Mixture(self.components, [share[row] for share in self.shares])

    def at_wavelength(self, wavelength_nm: float, grid_nm: np.ndarray) -> Mixture:
        """The mixture at a wavelength, with the shares linear between the wavelengths ``grid_nm``."""
        shares = np.array([np.interp(wavelength_nm, grid_nm, share) for share in self.shares])
        return Mixture(self.components, (shares / shares.sum()).tolist())

    def density(self, angle_rad):
        return self._sum(component.density(angle_rad) for component in self.components)

    def __call__(self, cosine):
        return self._sum(component(cosine) for component in self.components)

    def record(self):
        shares = [list(share) if self.spectral else share for share in self.shares]
        return {"kind": "mixture", "components": [c.record() for c in self.components], "shares": shares}

    def angle_breaks(self):
        return np.concatenate([component.angle_breaks() for component in self.components])

    def legendre_coefficients(self, degree):
        return self._sum(component.legendre_coefficients(degree) for component in self.components)

    def share_beyond(self, angle_rad):
        return self._sum(component.share_beyond(angle_rad) for component in self.components)

    def _sum(self, values):
        """:math:`\\sum_c s_c y_c` of one quantity of the components."""
        if self.spectral:
            raise ValueError("the shares of this mixture depend on the wavelength; "
                             "take one wavelength with SpectralMedium.band. The order-1 tables of a glass sphere "
                             "and the muon light need shares that are numbers")
        total = 0.0
        for share, value in zip(self.shares, values):
            total = total + share * value
        return total


def _nested_tuple(shares: np.ndarray) -> tuple:
    """The shares as numbers or as tuples over the wavelength."""
    if shares.ndim == 1:
        return tuple(shares.tolist())
    return tuple(tuple(row) for row in shares.tolist())


# ---------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------

def phase_record(phase: PhaseFunction) -> dict:
    """The phase function in a manifest or a key: ``g`` for HG, the whole record of any other function.

    The first tables were HG only and wrote ``g``; their keys stay valid. A
    version that knows only ``g`` cannot read the tables of another function.

    Example
    -------
    >>> phase_record(HenyeyGreenstein(0.9))
    {'g': 0.9}
    >>> phase_record(Rayleigh(0.0))
    {'phase_function': {'kind': 'rayleigh', 'depolarization': 0.0}}
    """
    if isinstance(phase, HenyeyGreenstein):
        return {"g": phase.g}
    return {"phase_function": phase.record()}


def phase_from_options(options: dict) -> PhaseFunction:
    """The phase function that :func:`phase_record` wrote among other entries.

    Example
    -------
    >>> phase_from_options({"radius": 0.2, "g": 0.9})
    HenyeyGreenstein(g=0.9)
    """
    if "phase_function" in options:
        return phase_function_from_record(options["phase_function"])
    return HenyeyGreenstein(options["g"])


def same_phase_function(first: PhaseFunction, second: PhaseFunction) -> bool:
    """Whether two functions have the same record, numbers within :data:`lighthit._portable.RTOL`.

    Example
    -------
    The mean cosine alone does not make two functions the same:

    >>> water = Rayleigh()
    >>> water.mean_cosine == 0, same_phase_function(water, HenyeyGreenstein(0.0))
    (True, False)
    """
    return same_values(first.record(), second.record())


def phase_function_from_record(record: dict) -> PhaseFunction:
    """The function of a record made by :meth:`PhaseFunction.record`.

    Example
    -------
    >>> mix = Mixture([Rayleigh(), HenyeyGreenstein(0.9)], shares=[0.25, 0.75])
    >>> phase_function_from_record(mix.record()) == mix
    True
    """
    options = dict(record)
    kind = options.pop("kind", None)
    if kind == "mixture":
        options["components"] = [phase_function_from_record(item) for item in options["components"]]
    classes = {"henyey_greenstein": HenyeyGreenstein, "rayleigh": Rayleigh, "fournier_forand": FournierForand,
               "tabulated": TabulatedPhaseFunction, "mixture": Mixture}
    if kind not in classes:
        raise ValueError(f"unknown phase function {kind!r}; known: {', '.join(classes)}")
    with warnings.catch_warnings():
        # the normalisation of a table was reported when the user made it
        warnings.simplefilter("ignore")
        return classes[kind](**options)


# ---------------------------------------------------------------------------
# One function from g or from an object
# ---------------------------------------------------------------------------

def chosen_phase_function(g: float | None, phase_function: PhaseFunction | None) -> PhaseFunction:
    """The phase function of a call that takes either ``g`` (HG) or ``phase_function``.

    ``dataclasses.replace(medium, g=0.5)`` passes the new ``g`` together with
    the function that the medium made from its old ``g``. Such a function is
    marked (:data:`MADE_FROM_G`) and gives way to ``g``.

    Example
    -------
    >>> chosen_phase_function(0.9, None)
    HenyeyGreenstein(g=0.9)
    >>> from dataclasses import replace
    >>> from lighthit.medium import synthetic_medium
    >>> replace(synthetic_medium(), g=0.5).phase_function
    HenyeyGreenstein(g=0.5)
    """
    if phase_function is None and g is None:
        raise ValueError("give g (Henyey-Greenstein) or phase_function")
    if phase_function is not None and not isinstance(phase_function, PhaseFunction):
        raise ValueError("phase_function must be one of the functions of lighthit.phase_functions, "
                         f"got {type(phase_function).__name__}")
    made_from_g = getattr(phase_function, MADE_FROM_G, False)
    if g is not None and phase_function is not None and not made_from_g and phase_function != HenyeyGreenstein(g):
        raise ValueError(f"g = {g} and phase_function = {phase_function!r} are both given; keep one of them")
    if g is None:
        g = asymmetry_or_none(phase_function)
    if g is None:
        return phase_function
    hg = HenyeyGreenstein(g)
    object.__setattr__(hg, MADE_FROM_G, True)
    return hg


def asymmetry_or_none(phase_function: PhaseFunction) -> float | None:
    """:math:`g` of an HG function, None for every other."""
    return phase_function.g if isinstance(phase_function, HenyeyGreenstein) else None


def warn_if_cut_short(phase_function: PhaseFunction, scattering_degree: int) -> None:
    r"""Report a Legendre series that ends before the forward peak is resolved.

    The orders :math:`\ge 2` use :math:`\beta_0 \ldots \beta_L`. A sharp peak
    keeps :math:`\beta_L` large (:data:`REPORTED_COEFFICIENT`), which matters
    for the light of one direction (:meth:`lighthit.green.PointGreenSolver.solve`).
    A track or a shower averages over directions and does not need it. HG is
    not reported: its :math:`\beta_L = g^L` follows from ``g`` at once.

    Example
    -------
    >>> with warnings.catch_warnings(record=True) as caught:
    ...     warnings.simplefilter("always")
    ...     for dust in (HenyeyGreenstein(0.9), FournierForand(1.10, 3.58)):
    ...         warn_if_cut_short(dust, 96)
    >>> [str(warning.message)[:52] for warning in caught]
    ['the Legendre coefficient of degree 96 is still 0.20 ']
    """
    last = float(phase_function.legendre_coefficients(scattering_degree)[-1])
    if isinstance(phase_function, HenyeyGreenstein) or abs(last) <= REPORTED_COEFFICIENT:
        return
    warnings.warn(f"the Legendre coefficient of degree {scattering_degree} is still {last:.2f} for "
                  f"{phase_function}; a larger scattering_degree makes the orders >= 2 more accurate",
                  RuntimeWarning, stacklevel=3)


def required_asymmetry(medium: Medium, calculation: str) -> float:
    """:math:`g` of a medium for a calculation that is written for Henyey-Greenstein only.

    Example
    -------
    >>> from lighthit.medium import Medium
    >>> water = Medium(0.02, 0.022, phase_function=Rayleigh(), group_index=1.37)
    >>> required_asymmetry(water, "the half-space solver")
    Traceback (most recent call last):
    ...
    ValueError: the half-space solver supports the Henyey-Greenstein phase function only, got Rayleigh(depolarization=0.039)
    """
    phase = medium.phase_function
    if not isinstance(phase, HenyeyGreenstein):
        raise ValueError(f"{calculation} supports the Henyey-Greenstein phase function only, got {phase}")
    return phase.g


# ---------------------------------------------------------------------------
# 7. Quadrature, shares and the arrays of the compiled loops
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AngleRule:
    """Quadrature over the sphere.

    Attributes
    ----------
    edges_rad : (E,) array
        Panel edges from 0 to :math:`\\pi`.
    angle_rad : (N,) array
        Nodes, rad, :data:`PANEL_ORDER` per panel.
    solid_angle_sr : (N,) array
        Weights :math:`2\\pi\\sin\\chi\\,d\\chi`; they add to :math:`4\\pi`.
    """
    edges_rad: np.ndarray
    angle_rad: np.ndarray
    solid_angle_sr: np.ndarray


def angle_rule(phase: PhaseFunction, degree: int) -> AngleRule:
    r"""Panels that resolve the forward peak, the knots of ``phase`` and :math:`P_\ell` up to ``degree``.

    Example
    -------
    >>> rule = angle_rule(HenyeyGreenstein(0.9), degree=10)
    >>> round(float(rule.solid_angle_sr.sum() / (4 * np.pi)), 12)
    1.0
    """
    return _panels(phase.angle_breaks(), degree)


def _panels(breaks_rad: np.ndarray, degree: int) -> AngleRule:
    """The panels of :func:`angle_rule` for given knots."""
    core = math.radians(CORE_ANGLE_DEG)
    uniform = max(LEAST_UNIFORM_PANELS, math.ceil(PANELS_PER_DEGREE * degree))
    edges = np.unique(np.concatenate((np.geomspace(core, np.pi, LOG_PANELS + 1), np.linspace(0, np.pi, uniform + 1),
                                      breaks_rad)))
    x, w = np.polynomial.legendre.leggauss(PANEL_ORDER)
    half = np.diff(edges)[:, None] / 2
    angle = (edges[:-1, None] + half * (1 + x)).ravel()
    weight = (half * w).ravel()
    return AngleRule(edges, angle, 2 * np.pi * np.sin(angle) * weight)


@lru_cache(maxsize=64)
def _numerical_coefficients(phase: PhaseFunction, degree: int) -> np.ndarray:
    r""":math:`\beta_\ell` by the quadrature of :func:`angle_rule`, with :math:`P_\ell` from its recurrence."""
    rule = angle_rule(phase, degree)
    cosine = np.cos(rule.angle_rad)
    weighted = rule.solid_angle_sr * phase.density(rule.angle_rad)
    coefficients = np.ones(degree + 1)
    previous = np.ones_like(cosine)
    current = cosine
    for ell in range(1, degree + 1):
        coefficients[ell] = weighted @ current
        # (l + 1) P_{l+1} = (2 l + 1) c P_l - l P_{l-1}
        following = ((2 * ell + 1) * cosine * current - ell * previous) / (ell + 1)
        previous = current
        current = following
    return coefficients


class DensityBound(NamedTuple):
    """The largest density at and beyond every node: ``x`` increases, ``density`` (1/sr) does not."""
    x: np.ndarray
    density: np.ndarray


@lru_cache(maxsize=64)
def _node_density(phase: PhaseFunction) -> np.ndarray:
    """The density at the nodes :func:`_bound_nodes`."""
    return phase.density(_angle_of_x(_bound_nodes(phase)))


def _bound_nodes(phase: PhaseFunction) -> np.ndarray:
    """The nodes in :math:`x` of the bounds: 0, the grid of the density and the angles of a table."""
    return np.unique(np.concatenate(([0.0], _grid_x(DENSITY_NODES), 2 * np.sin(phase.angle_breaks() / 2) ** 2)))


@lru_cache(maxsize=64)
def _largest_from(phase: PhaseFunction) -> DensityBound:
    """The bound of :meth:`PhaseFunction.largest_beyond` at the nodes."""
    density = _node_density(phase)
    return DensityBound(_bound_nodes(phase), BOUND_MARGIN * np.maximum.accumulate(density[::-1])[::-1])


@dataclass(frozen=True)
class ShareGrid:
    r"""The share :math:`u(x)` on a grid, a cubic with the slope :math:`du/dx = -2\pi p` in every cell.

    Attributes
    ----------
    x : (N,) array
        :math:`1 - \cos\chi`, increasing from 0 to 2.
    beyond : (N,) array
        :math:`u` at the nodes, from 1 to 0.
    slope : (N,) array
        :math:`-2\pi p` at the nodes.
    """
    x: np.ndarray
    beyond: np.ndarray
    slope: np.ndarray

    def share_beyond(self, angle_rad: ArrayLike) -> np.ndarray:
        """:math:`u` at the angles."""
        x = 2 * np.sin(np.asarray(angle_rad, float) / 2) ** 2
        cell = np.clip(np.searchsorted(self.x, x, side="right") - 1, 0, len(self.x) - 2)
        return self._cubic(cell, (x - self.x[cell]) / (self.x[cell + 1] - self.x[cell]))

    def angle_of_share(self, share: ArrayLike) -> np.ndarray:
        """The angle at which :math:`u` equals ``share``: the cell, then bisection in the cell."""
        share = np.clip(np.asarray(share, float), 0, 1)
        cell = np.clip(np.searchsorted(-self.beyond, -share, side="right") - 1, 0, len(self.x) - 2)
        low = np.zeros(share.shape)
        high = np.ones(share.shape)
        for _ in range(BISECTIONS):
            middle = (low + high) / 2
            larger = self._cubic(cell, middle) > share
            low = np.where(larger, middle, low)
            high = np.where(larger, high, middle)
        x = self.x[cell] + (low + high) / 2 * (self.x[cell + 1] - self.x[cell])
        return 2 * np.arcsin(np.sqrt(np.clip(x / 2, 0, 1)))

    def _cubic(self, cell: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Hermite cubic of a cell at the fraction ``t`` of its length."""
        width = self.x[cell + 1] - self.x[cell]
        first, last = self.beyond[cell], self.beyond[cell + 1]
        start, end = self.slope[cell] * width, self.slope[cell + 1] * width
        rest = 1 - t
        return (first * (1 + 2 * t) * rest ** 2 + last * t ** 2 * (3 - 2 * t)
                + start * t * rest ** 2 - end * t ** 2 * rest)


#: Halvings of a cell in :meth:`ShareGrid.angle_of_share`: the cell is
#: resolved to the double precision.
BISECTIONS = 52

#: Cells of :func:`share_grid` per panel of :func:`angle_rule`.
CELLS_PER_PANEL = 16


@lru_cache(maxsize=64)
def share_grid(phase: PhaseFunction) -> ShareGrid:
    """The shares of a phase function by quadrature over every cell of the grid."""
    edges = angle_rule(phase, degree=0).edges_rad
    fractions = np.arange(CELLS_PER_PANEL) / CELLS_PER_PANEL
    angle = np.append((edges[:-1, None] + np.diff(edges)[:, None] * fractions).ravel(), np.pi)
    # the light of every cell, 2 pi int p sin(chi) dchi
    nodes, weights = np.polynomial.legendre.leggauss(6)
    half = np.diff(angle)[:, None] / 2
    inner = angle[:-1, None] + half * (1 + nodes)
    light = np.sum(half * weights * 2 * np.pi * np.sin(inner) * phase.density(inner), axis=1)
    beyond = np.append(np.cumsum(light[::-1])[::-1], 0.0)
    total = beyond[0]
    return ShareGrid(x=2 * np.sin(angle / 2) ** 2, beyond=beyond / total,
                     slope=-2 * np.pi * phase.density(angle) / total)


@lru_cache(maxsize=64)
def _compiled_table(phase: PhaseFunction) -> PhaseTable:
    """The arrays of the compiled loops; those of a mixture are the sums of its components."""
    from ._phase_function_numba import PhaseTable
    share = np.linspace(0, 1, SHARE_STEPS + 1)
    share_x = 2 * np.sin(phase.angle_of_share(share) / 2) ** 2
    if isinstance(phase, Mixture):
        tables = [component.table() for component in phase.components]
        return PhaseTable(density_per_sr=phase._sum(table.density_per_sr for table in tables),
                          azimuth_per_sr=phase._sum(table.azimuth_per_sr for table in tables), share_x=share_x)
    density = phase.density(_angle_of_x(_grid_x(DENSITY_NODES)))
    return PhaseTable(density_per_sr=density, azimuth_per_sr=_azimuth_table(phase), share_x=share_x)


@lru_cache(maxsize=64)
def _compiled_bound(phase: PhaseFunction) -> PhaseBound:
    """The arrays of :meth:`PhaseFunction.bound`."""
    from ._phase_function_numba import PhaseBound
    x = _grid_x(DENSITY_NODES)
    # the first node stands for every smaller angle, from chi = 0
    x = np.concatenate(([0.0], x[1:]))
    density = phase.largest_beyond(x)
    # int_{chi_i}^{pi} p dchi <= sum of the largest value of every cell times its width
    cells = density[:-1] * np.diff(_angle_of_x(x))
    integral = np.append(np.cumsum(cells[::-1])[::-1], 0.0)
    return PhaseBound(density_per_sr=density, angle_integral_per_sr=integral)


def _angle_of_x(x: np.ndarray) -> np.ndarray:
    r""":math:`\chi = 2\arcsin\sqrt{x/2}`, exact for small angles, rad."""
    return 2 * np.arcsin(np.sqrt(np.clip(x / 2, 0, 1)))


@lru_cache(maxsize=4)
def _grid_x(nodes: int) -> np.ndarray:
    """:math:`x` at the nodes of the grid of :mod:`lighthit._phase_function_numba`."""
    from scipy.special import lambertw

    from ._phase_function_numba import FIRST_Y, LAST_Y, LINEAR_FACTOR
    # ln x + a x = y  <=>  a x exp(a x) = a exp(y)
    y = np.linspace(FIRST_Y, LAST_Y, nodes)
    x = lambertw(LINEAR_FACTOR * np.exp(y)).real / LINEAR_FACTOR
    return np.minimum(x, 2.0)


def _azimuth_table(phase: PhaseFunction) -> np.ndarray:
    r"""The azimuth integrals :math:`J_k(x_n, x_f)` at all pairs of nodes.

    For :math:`x_n \le x_f` the smallest angle is at :math:`\varphi = 0`,
    :math:`x = x_n + (x_f - x_n)\sin^2(\varphi/2)`. The substitution
    :math:`\varphi = w\sinh t` with :math:`w = 2\sqrt{x_n/(x_f - x_n)}` (at
    most :math:`\pi`) spreads the forward peak over :data:`AZIMUTH_PANELS`
    Gauss-Legendre panels. For :math:`x_n > x_f`,
    :math:`\varphi \to \pi - \varphi` exchanges the two and changes the sign
    of the odd :math:`J_k`.

    Returns
    -------
    (M, M, 4) array
        1/sr.
    """
    grid = _grid_x(AZIMUTH_NODES)
    nodes = len(grid)
    # one rule on [0, 1] for t/t_max
    x, w = np.polynomial.legendre.leggauss(AZIMUTH_ORDER)
    unit = ((np.arange(AZIMUTH_PANELS)[:, None] + (1 + x) / 2) / AZIMUTH_PANELS).ravel()
    unit_weight = np.tile(w / 2 / AZIMUTH_PANELS, AZIMUTH_PANELS)
    result = np.empty((nodes, nodes, 4))
    signs = np.array([1.0, -1.0, 1.0, -1.0])
    for i, near in enumerate(grid):
        # rows j >= i: far >= near
        far = grid[i:]
        spread = np.maximum(far - near, 1e-300)
        width = np.minimum(np.pi, 2 * np.sqrt(near / spread))[:, None]
        t_max = np.arcsinh(np.pi / width)
        phi = width * np.sinh(t_max * unit)
        weight = width * np.cosh(t_max * unit) * t_max * unit_weight
        density = phase.density(_angle_of_x(near + (far - near)[:, None] * np.sin(phi / 2) ** 2))
        cosine = np.cos(phi)
        for k in range(4):
            result[i, i:, k] = np.sum(weight * density * cosine ** k, axis=1)
        result[i:, i] = result[i, i:] * signs
    # on the diagonal p does not depend on the azimuth: J_1 = J_3 = 0
    diagonal = np.arange(nodes)
    result[diagonal, diagonal, 1] = 0.0
    result[diagonal, diagonal, 3] = 0.0
    return result


def _finite(name: str, value: float) -> float:
    """``value`` as a finite float."""
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value
