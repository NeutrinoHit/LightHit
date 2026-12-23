r"""Green function of the RTE at a point: the fluence of one photon, by order of scattering, in frequency.

Why
---
The response of a detector to a point flash in water is the building block of
every route: a light source is a sum of flashes, and the tables of the routes
(:mod:`lighthit.directional`) are integrals of the same Green function. The
:class:`PointGreenSolver` computes it for a point detector, without tables,
caches or private data: the light that arrives without scattering (order 0),
after exactly one scattering (order 1) and after two and more (order
:math:`\ge 2`), as spectra in :math:`\omega`. One solve with the default
settings at 7 frequencies and 3 points takes 0.5 s for a directed photon and
0.1 s for an isotropic flash (``PYTHONPATH=src python
scripts/time_green_kernels.py``, on a loaded 14-core Mac, 2026-12-12).

Notation
--------
=======================  ===========================  ========================
symbol                   name in the code             unit
=======================  ===========================  ========================
:math:`\mathbf r`        ``displacement_m``,          m
                         detector minus source
:math:`r`                ``radii_m``                  m
:math:`\hat s_0`         ``direction``; ``None`` for  1
                         an isotropic flash
:math:`c`                ``cosines``,                 1
                         :math:`\hat r\cdot\hat s_0`
:math:`\omega`           ``omega_per_ns``             rad/ns
:math:`k,\ w_k`          ``k_per_m``,                 1/m
                         ``weight_per_m``
:math:`L,\ J`            ``scattering_degree``,       1
                         ``spatial_degree``
:math:`h_\ell(k)`        Legendre coefficients of     m
                         :mod:`lighthit.angular`
:math:`G_n(\omega)`      ``components[..., n]``       m\ :sup:`-2`
:math:`N_\gamma,\ t_e`   ``photons``,                 1, ns
                         ``emission_time_ns``
=======================  ===========================  ========================

Method
------
:math:`G_n(\mathbf r, \omega) = \int \Phi_n(\mathbf r, t)\, e^{i\omega t}\,dt`
is the fluence (photons per m\ :sup:`2` of a detector that counts every
photon) of order :math:`n`; at :math:`\omega = 0` it is the charge per unit
area.

1. **Quadrature in** :math:`k` (:meth:`SolverSettings.quadrature`):
   Gauss-Legendre panels of width ``k_panel_per_m`` up to ``k_max_per_m``,
   the weights multiplied by the smooth taper of :func:`taper` above
   :math:`k_{max}/2`.
2. **Spatial weights** (:func:`spatial_weights`). The fluence of a directed
   photon in :math:`\mathbf k` is :math:`\sum_\ell h_\ell(k)\, p_\ell(\hat k\cdot\hat s_0)`
   (:mod:`lighthit.angular`, step 2). With the plane-wave expansion
   :math:`e^{i\mathbf k\cdot\mathbf r} = \sum_\ell (2\ell+1)\, i^\ell j_\ell(kr)
   P_\ell(\hat k\cdot\hat r)` and the addition theorem,
   :math:`\int d\Omega_k\, e^{i\mathbf k\cdot\mathbf r} P_\ell(\hat k\cdot\hat s_0)
   = 4\pi i^\ell j_\ell(kr) P_\ell(c)`, so the inverse Fourier transform is

   .. math::
       G(\mathbf r) = \int \frac{d^3k}{(2\pi)^3}\, e^{i\mathbf k\cdot\mathbf r}
       \sum_\ell h_\ell\, p_\ell
       = \sum_{\ell \le J} \sum_k \underbrace{\frac{w_k k^2}{2\pi^2}\,
       \sqrt{\tfrac{2\ell+1}{2}}\, i^\ell j_\ell(kr) P_\ell(c)}_{\text{spatial weight}}
       \; h_\ell(k) .

   An isotropic flash is the mean over :math:`\hat s_0`; only :math:`\ell = 0`
   survives, with :math:`p_0 = 1/\sqrt2`.
3. **Order** :math:`\ge 2` (:func:`multiple_scattering_spectrum`): for every
   :math:`\omega` the angular system
   (:func:`lighthit.angular.angular_components`) gives
   :math:`h^{(\ge2)}_\ell(k)`, contracted with the spatial weights. All
   detectors of one call share the angular solve.
4. **Orders 0 and 1 exactly** (:func:`exact_low_orders`): order 1 with the
   full HG phase function in coordinate space
   (:func:`lighthit.single.single_spectrum`), which the truncation at
   :math:`L` would describe badly; order 0 of an isotropic flash is
   :math:`e^{-\mu_t r}\, e^{i\omega r/v}/(4\pi r^2)`
   (:func:`ballistic_spectrum`). A directed photon reaches a point off its
   ray only by scattering, so its order 0 is zero.
5. **Source**: the spectra are multiplied by :math:`N_\gamma\, e^{i\omega t_e}`.

The time bins are made by :func:`lighthit.readout.time_bins`
(:meth:`GreenResult.readout`). Derivations, measurements of the settings and
figures: ``docs/green-function.md``.

Approximations: monochromatic light; infinite homogeneous medium; point
source and point detector, isotropic and fully efficient, of unit area; HG
scattering truncated at :math:`L` in order :math:`\ge 2`; the integral over
:math:`k` cut at :math:`k_{max}` with a taper; :math:`J` limits the angular
resolution of order :math:`\ge 2` about the photon direction.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import asdict, dataclass
from time import perf_counter
from pathlib import Path
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre, roots_legendre, spherical_jn

from .angular import angular_components, check_angular_backend, check_degree
from .phase_functions import warn_if_cut_short
from .single import single_quadrature_backend, single_spectrum, unscattered_fluence

#: Largest panel of the :math:`k` quadrature of a table, 1/m (:func:`panel_width_per_m`).
K_PANEL_MAX_PER_M = 0.04

if TYPE_CHECKING:
    from .medium import Medium
    from .readout import TimeProfile

#: A directed photon is refused when :math:`c \ge 1 - 10^{-12}`: on its own ray
#: the response is a distribution (the ballistic delta and the singular
#: order 1), not a number.
FORWARD_COSINE_LIMIT = 1 - 1e-12

#: Above this cosine (:math:`11.5^\circ` from the ray) a directed photon gets a
#: warning: near the ray order :math:`\ge 2` has structure that the default
#: grid in :math:`k` does not resolve. At :math:`18^\circ` and 9.5 m the charge
#: with the defaults is 3.4 % low, with a finer :math:`k` grid 0.2 % high, and
#: unchanged with a larger :math:`J` (``scripts/green_settings.py``).
NEAR_FORWARD_COSINE = 0.98

#: Tolerance of :math:`|\hat s_0| = 1`.
UNIT_TOLERANCE = 1e-12


class LowOrders(NamedTuple):
    r"""Orders 0 and 1 of :func:`exact_low_orders`, per photon emitted at :math:`t = 0`.

    Attributes
    ----------
    ballistic : (W, D) complex array
        :math:`G_0`, m\ :sup:`-2`; zero for a directed photon.
    first : (W, D) complex array
        :math:`G_1`, m\ :sup:`-2`.
    first_error : list of float
        Quadrature error estimate of :math:`G_1` per detector, m\ :sup:`-2`.
    """
    ballistic: np.ndarray
    first: np.ndarray
    first_error: list


class KQuadrature(NamedTuple):
    r"""Nodes and weights of the integral over :math:`k` (step 1).

    Attributes
    ----------
    k_per_m : (K,) array
        Nodes :math:`k`, 1/m.
    weight_per_m : (K,) array
        Weights :math:`w_k`, tapered, 1/m.
    """
    k_per_m: np.ndarray
    weight_per_m: np.ndarray


@dataclass(frozen=True)
class SolverSettings:
    r"""Resolution of the point solver.

    The defaults and the presets are measured against a converged reference
    (:math:`L = 160`, :math:`J = 640`, :math:`k_{max} = 20` /m, itself within
    :math:`4\times10^{-5}` of a finer one) by ``scripts/green_settings.py``:
    order :math:`\ge 2` in the synthetic medium at 7 points from 9.5 to 30 m
    and 18 to 180 degrees from the photon, :math:`\omega` = 0, 0.1, 0.3
    rad/ns; the tables are in ``docs/green-function.md``. With the defaults
    the charge (:math:`\omega = 0`) of a directed photon is within 0.08 %
    from :math:`45^\circ` to :math:`180^\circ` at 10-20 m, 3.4 % low at
    :math:`18^\circ` and 18 % high at :math:`171^\circ` and 30 m (2900 times
    weaker than at :math:`18^\circ`). The spectra up to 0.3 rad/ns at
    :math:`45^\circ`-:math:`180^\circ` and 10-20 m are within 0.3 %, except
    1.6 % at :math:`55^\circ` and 10.4 m. An isotropic flash is within
    :math:`2\times10^{-6}`. Changing one setting at a time shows what limits
    the defaults: near the ray the grid in :math:`k`, far from the source
    :math:`J` (it must exceed about :math:`k_{max} r`, the largest argument
    of :math:`j_\ell(kr)`), straight backward :math:`L`.

    Attributes
    ----------
    scattering_degree : int
        :math:`L`, highest Legendre degree of the HG scattering in order
        :math:`\ge 2`. For :math:`g = 0.9` the last coefficient is
        :math:`0.9^{96} \approx 4\times10^{-5}`; the isotropic flash agrees
        with the converged solution to :math:`2\times10^{-6}` with 96 and to
        :math:`3\times10^{-4}` with 48.
    spatial_degree : int
        :math:`J`, highest Legendre degree in the angle between
        :math:`\hat k` and :math:`\hat s_0` (directed photon only). The
        terms :math:`j_\ell(kr)` are small for :math:`\ell > kr`, so :math:`J`
        must exceed about :math:`k_{max} r`: 160 suffices to 20 m with
        :math:`k_{max} = 6` /m. At :math:`171^\circ` and 30.4 m the charge is
        18 % high with 160 and within :math:`1.4\times10^{-4}` with 320.
    k_max_per_m : float
        Cut of the integral over :math:`k`, 1/m; it resolves spatial
        structure of about :math:`\pi/k_{max} = 0.5` m.
    k_panel_per_m : float
        Width of a Gauss-Legendre panel in :math:`k`, 1/m. The integrand
        oscillates as :math:`j_\ell(kr)`, period :math:`2\pi/r`; 0.04 /m
        gives 4 panels per period at 40 m.
    k_order : int
        Gauss-Legendre nodes per panel, at least 2.
    taper : bool
        Multiply the weights by :func:`taper`, which removes the ringing of a
        sharp cut at :math:`k_{max}`.
    """
    scattering_degree: int = 96
    spatial_degree: int = 160
    k_max_per_m: float = 6.0
    k_panel_per_m: float = 0.04
    k_order: int = 8
    taper: bool = True

    def __post_init__(self):
        check_degree(self.scattering_degree, "scattering_degree")
        check_degree(self.spatial_degree, "spatial_degree")
        check_degree(self.k_order, "k_order")
        if self.k_order < 2:
            raise ValueError("k_order must be >= 2")
        if (not np.isfinite(self.k_max_per_m) or self.k_max_per_m <= 0
                or not np.isfinite(self.k_panel_per_m) or self.k_panel_per_m <= 0):
            raise ValueError("Positive finite k cutoff and panel width required")
        if not isinstance(self.taper, bool):
            raise ValueError("taper must be boolean")

    @classmethod
    def quick(cls) -> "SolverSettings":
        """A coarse preset, 5 times faster than the defaults for a directed photon; accurate for an isotropic flash only.

        Returns
        -------
        SolverSettings
            :math:`L = 24`, :math:`J = 96`, :math:`k_{max} = 3` /m, panels of
            0.05 /m with 8 nodes. Against the converged solution
            (``scripts/green_settings.py``) order :math:`\\ge 2` of an isotropic
            flash is within 0.01 % at :math:`\\omega = 0` and 0.9 % up to 0.3
            rad/ns; the charge of a directed photon is 4-31 % off at 10-20 m and several
            times off at the backward points.

        Example
        -------
        >>> SolverSettings.quick().spatial_degree
        96
        """
        return cls(scattering_degree=24, spatial_degree=96, k_max_per_m=3.0,
                   k_panel_per_m=0.05, k_order=8)

    @classmethod
    def refined(cls) -> "SolverSettings":
        """A preset with a finer :math:`k` grid and a larger :math:`J`, but :math:`L = 48`.

        Returns
        -------
        SolverSettings
            :math:`L = 48`, :math:`J = 208`, :math:`k_{max} = 8` /m, panels of
            0.025 /m with 10 nodes. Against the converged reference
            (``scripts/green_settings.py``) the charge of a directed photon
            is 3.9 % low at :math:`18^\\circ`, 0.08-0.4 % off from
            :math:`45^\\circ` to :math:`135^\\circ`, 5 % high at
            :math:`171^\\circ` and 30 m and 139 % high straight backward at
            10 m (defaults: 0.06 %); its spectra up to 0.3 rad/ns are 67 %
            off at :math:`135^\\circ` and 290 % at :math:`171^\\circ`. An
            isotropic flash is within :math:`3\\times10^{-4}` (defaults:
            :math:`2\\times10^{-6}`). It is less accurate than the defaults at
            most of these points.

        Example
        -------
        >>> SolverSettings.refined().scattering_degree
        48
        """
        return cls(scattering_degree=48, spatial_degree=208, k_max_per_m=8.0,
                   k_panel_per_m=0.025, k_order=10)

    def quadrature(self) -> KQuadrature:
        r"""Nodes and tapered weights of the integral over :math:`k` (step 1).

        :math:`\lceil k_{max}/\Delta k\rceil` equal panels on
        :math:`[0, k_{max}]`, ``k_order`` Gauss-Legendre nodes each.

        Returns
        -------
        KQuadrature

        Example
        -------
        >>> nodes = SolverSettings(k_max_per_m=1.0, k_panel_per_m=0.5, k_order=2,
        ...                        taper=False).quadrature()
        >>> np.round(nodes.k_per_m, 4), float(nodes.weight_per_m.sum())
        (array([0.1057, 0.3943, 0.6057, 0.8943]), 1.0)
        """
        edges = np.linspace(0, self.k_max_per_m,
                            int(np.ceil(self.k_max_per_m / self.k_panel_per_m)) + 1)
        x, w = roots_legendre(self.k_order)
        half = np.diff(edges) / 2
        k_per_m = (edges[:-1, None] + half[:, None] * (1 + x)).ravel()
        weight = (half[:, None] * w).ravel()
        if self.taper:
            weight *= taper(k_per_m, self.k_max_per_m)
        return KQuadrature(k_per_m, weight)


def panel_width_per_m(r_max_m: float) -> float:
    r"""Panel width of the :math:`k` quadrature for tables up to :math:`r_{max}`, 1/m.

    .. math::
        \Delta k = \min(0.04,\ 2\pi/r_{max})

    The integrand oscillates as :math:`j_\ell(kr)`, period :math:`2\pi/r`. A wider
    panel leaves the largest distances unresolved: with 0.04 /m the order
    :math:`\ge 2` of an OM that looks away from a flash at 299 m
    (:math:`\mu_a` = 0.045 /m, 10 nodes a panel) was 80 % low.

    Example
    -------
    >>> panel_width_per_m(20.0), round(panel_width_per_m(300.0), 6)
    (0.04, 0.020944)
    """
    return min(K_PANEL_MAX_PER_M, 2 * np.pi / float(r_max_m))


def taper(k_per_m: np.ndarray, k_max_per_m: float) -> np.ndarray:
    r"""Smooth cut of the integral over :math:`k`: 1 below :math:`k_{max}/2`, 0 at :math:`k_{max}`.

    .. math::
        T(k) = (1 - a)^5\,(1 + 5a + 15a^2 + 35a^3 + 70a^4)
        = 1 - I_a(5, 5), \qquad a = \mathrm{clip}\Big(\frac{2k}{k_{max}} - 1,\ 0,\ 1\Big),

    the complement of the regularised incomplete beta function
    (:math:`\binom{4+j}{j}` = 1, 5, 15, 35, 70). Its first four derivatives
    vanish at both ends, so the cut adds no sharp edge in :math:`k` and no
    slowly decaying ringing in :math:`r`.

    Parameters
    ----------
    k_per_m : array
        :math:`k`, 1/m.
    k_max_per_m : float
        :math:`k_{max}`, 1/m.

    Returns
    -------
    array

    Example
    -------
    >>> taper(np.array([1.0, 4.5, 6.0]), 6.0)
    array([1. , 0.5, 0. ])
    """
    a = np.clip(2 * k_per_m / k_max_per_m - 1, 0, 1)
    return (1 - a)**5 * (1 + 5*a + 15*a*a + 35*a**3 + 70*a**4)


@dataclass
class GreenResult:
    r"""Spectra of one solve, by order (steps 3-5).

    Attributes
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns, from 0 upward.
    displacement_m : (D, 3) array
        Detector minus source, m.
    direction : (3,) array or None
        :math:`\hat s_0`; ``None`` for an isotropic flash.
    medium : lighthit.medium.Medium
    settings : SolverSettings
    components : (W, D, 3) complex array
        :math:`G_0, G_1, G_{\ge2}`, photons per m\ :sup:`2` of a detector
        that counts every photon, including :math:`N_\gamma e^{i\omega t_e}`.
    timings_s : dict
        Times of the steps, s, and the sizes ``k_nodes``, ``observations``,
        ``frequencies``.
    first_quadrature_error : list of float
        Error estimate of order 1 per detector
        (:func:`lighthit.single.single_spectrum`), m\ :sup:`-2`.
    photons : float
        :math:`N_\gamma`.
    emission_time_ns : float
        :math:`t_e`, ns.
    angular_backend, single_backend : str
        Backends of the angular solve and of order 1.

    Example
    -------
    The properties combine the fields:

    >>> from lighthit.medium import synthetic_medium
    >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
    ...     [0.0, 0.1], [[10.0, 0.0, 0.0], [0.0, 20.0, 0.0]], direction=None)
    >>> result.spectrum.shape, result.radii_m.tolist(), result.cosines
    ((2, 2), [10.0, 20.0], None)
    >>> result.front_time_ns.round(2).tolist()
    [45.36, 90.73]
    >>> result.charge_per_m2.round(7).tolist()
    [0.0003976, 4.92e-05]
    """
    omega_per_ns: np.ndarray
    displacement_m: np.ndarray
    direction: np.ndarray | None
    medium: Medium
    settings: SolverSettings
    components: np.ndarray
    timings_s: dict
    first_quadrature_error: list
    photons: float = 1.0
    emission_time_ns: float = 0.0
    angular_backend: str = "numpy"
    single_backend: str = "numpy"

    @property
    def spectrum(self) -> np.ndarray:
        """Sum of the three orders, ``(W, D)``, m^-2."""
        return self.components.sum(axis=-1)

    @property
    def radii_m(self) -> np.ndarray:
        """Distances :math:`r` of the detectors, ``(D,)``, m."""
        return np.linalg.norm(self.displacement_m, axis=1)

    @property
    def cosines(self) -> np.ndarray | None:
        r""":math:`c = \hat r\cdot\hat s_0` of the detectors, ``(D,)``; ``None`` for an isotropic flash."""
        if self.direction is None:
            return None
        return self.displacement_m @ self.direction / self.radii_m

    @property
    def front_time_ns(self) -> np.ndarray:
        r"""Arrival time :math:`t_e + r/v` of unscattered light, ``(D,)``, ns."""
        return self.emission_time_ns + self.radii_m / self.medium.speed_m_per_ns

    @property
    def charge_per_m2(self) -> np.ndarray:
        """The spectrum at :math:`\\omega = 0`, the time-integrated fluence, ``(D,)``, m^-2."""
        indices = np.flatnonzero(self.omega_per_ns == 0)
        if len(indices) != 1:
            raise ValueError("Charge requires an explicitly computed omega=0")
        return self.spectrum[indices[0]].real

    def readout(self, edges_ns: ArrayLike, sigma_ns: float = 0.0) -> TimeProfile:
        """Time bins of the three orders (:func:`lighthit.readout.time_bins`).

        Parameters
        ----------
        edges_ns : (B + 1,) array
            Bin edges in the time of the source, ns.
        sigma_ns : float
            Gaussian time resolution of the readout, ns.

        Returns
        -------
        lighthit.readout.TimeProfile

        Example
        -------
        >>> from lighthit.medium import synthetic_medium
        >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
        ...     [0.0, 0.1], [10.0, 0.0, 0.0], direction=None)
        >>> result.readout([0.0, 40.0, 80.0]).components.shape
        (1, 2, 3)
        """
        from .readout import time_bins
        return time_bins(result=self, edges_ns=edges_ns, sigma_ns=sigma_ns)

    def save(self, path: str | Path) -> None:
        """Write the spectra and their settings to a compressed ``.npz`` file.

        Parameters
        ----------
        path : str or Path
            File to write; its folder is created.

        Returns
        -------
        None

        Example
        -------
        >>> import tempfile, pathlib
        >>> from lighthit.medium import synthetic_medium
        >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
        ...     [0.0], [10.0, 0.0, 0.0], direction=None)
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     result.save(pathlib.Path(folder) / "green.npz")
        ...     sorted(np.load(pathlib.Path(folder) / "green.npz").files)[:2]
        ['components', 'direction']
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = dict(medium=self.medium.record(), settings=asdict(self.settings),
                        angular_backend=self.angular_backend,
                        single_backend=self.single_backend,
                        timings_s=self.timings_s, photons=self.photons,
                        emission_time_ns=self.emission_time_ns,
                        component_names=["ballistic", "one_exact_HG", "two_or_more_HG_L"],
                        units="photons per m^2 effective area",
                        source="isotropic" if self.direction is None else "directed")
        np.savez_compressed(path, omega_per_ns=self.omega_per_ns,
                            displacement_m=self.displacement_m,
                            direction=np.array([]) if self.direction is None else self.direction,
                            components=self.components, metadata=json.dumps(metadata))


class PointGreenSolver:
    r"""Green function of the RTE at point detectors (steps 1-5 of the module docstring).

    The detector is a point that counts every photon, whatever its direction,
    per unit area. Displacements are detector minus source, m.

    Parameters
    ----------
    medium : lighthit.medium.Medium
    settings : SolverSettings, optional
        The defaults if omitted.
    angular_backend : {"numpy", "numba"}
        Backend of the free moments (:mod:`lighthit.angular`).
    single_backend : {"auto", "numpy", "numba"}
        Backend of order 1 (:mod:`lighthit.single`).
    """

    def __init__(self, medium: Medium, settings: SolverSettings | None = None, *,
                 angular_backend: str = "numpy", single_backend: str = "auto"):
        self.medium = medium
        self.settings = settings or SolverSettings()
        self.angular_backend = check_angular_backend(angular_backend)
        self.single_backend = single_quadrature_backend(single_backend)

    def solve(self, omega_per_ns: ArrayLike, displacement_m: ArrayLike, *,
              direction: ArrayLike | None = (0.0, 0.0, 1.0),
              photons: float = 1.0, emission_time_ns: float = 0.0,
              progress: Callable[[int, int], None] | None = None) -> GreenResult:
        r"""Spectra of the three orders at every detector.

        Parameters
        ----------
        omega_per_ns : (W,) array
            :math:`\omega \ge 0`, strictly increasing, rad/ns.
        displacement_m : (3,) or (D, 3) array
            Detector minus source, nonzero, m.
        direction : (3,) array or None
            Unit direction :math:`\hat s_0` of the photon; ``None`` for an
            isotropic flash. A detector on the ray itself is refused.
        photons : float
            :math:`N_\gamma \ge 0`.
        emission_time_ns : float
            :math:`t_e`, ns.
        progress : callable, optional
            Called as ``progress(done, total)`` after each frequency.

        Returns
        -------
        GreenResult

        Example
        -------
        Without scattering an isotropic flash gives
        :math:`e^{-\mu_a r}/(4\pi r^2)` at :math:`\omega = 0`:

        >>> from dataclasses import replace
        >>> from lighthit.medium import synthetic_medium
        >>> clear = replace(synthetic_medium(), scattering_per_m=0.0)
        >>> result = PointGreenSolver(clear, SolverSettings.quick()).solve(
        ...     [0.0], [10.0, 0.0, 0.0], direction=None)
        >>> bool(np.isclose(result.charge_per_m2[0], np.exp(-0.7) / (400 * np.pi)))
        True
        """
        start = perf_counter()
        omega, displacement, radius, direction, cosine = _checked_geometry(
            omega_per_ns, displacement_m, direction)
        if not np.isfinite(photons) or photons < 0 or not np.isfinite(emission_time_ns):
            raise ValueError("Require photons >= 0 and finite emission time")
        settings = self.settings
        if direction is not None:
            warn_if_cut_short(self.medium.phase_function, settings.scattering_degree)

        # 1. quadrature in k
        quadrature = settings.quadrature()
        output_degree = settings.spatial_degree if direction is not None else 0

        # 2. spatial weights j_l(kr) P_l(c) of every detector
        before = perf_counter()
        weights = spatial_weights(quadrature, radius_m=radius, cosine=cosine,
                                  output_degree=output_degree)
        spatial_time = perf_counter() - before

        # 3. order >= 2 through the angular system, frequency by frequency
        values = np.zeros((len(omega), len(radius), 3), complex)
        angular_time = inverse_time = 0.0
        if self.medium.scattering_per_m > 0 and photons > 0:
            multiple = multiple_scattering_spectrum(
                omega_per_ns=omega, quadrature=quadrature, weights=weights,
                medium=self.medium, settings=settings, output_degree=output_degree,
                backend=self.angular_backend, progress=progress)
            values[:, :, 2] = multiple.spectrum
            angular_time, inverse_time = multiple.angular_time_s, multiple.inverse_time_s

        # 4. orders 0 and 1 in coordinate space
        before = perf_counter()
        low = exact_low_orders(omega_per_ns=omega, radius_m=radius, cosine=cosine,
                               medium=self.medium, photons=photons,
                               backend=self.single_backend)
        values[:, :, 0] = low.ballistic
        values[:, :, 1] = low.first
        first_time = perf_counter() - before

        # 5. the source: N photons emitted at t_e
        values *= photons * np.exp(1j * omega * emission_time_ns)[:, None, None]
        timings = dict(spatial_weights=spatial_time, angular_solve=angular_time,
                       inverse_space=inverse_time, exact_low_orders=first_time,
                       total=perf_counter() - start, k_nodes=len(quadrature.k_per_m),
                       observations=len(radius), frequencies=len(omega))
        return GreenResult(
            omega_per_ns=omega.copy(), displacement_m=displacement.copy(),
            direction=None if direction is None else direction.copy(),
            medium=self.medium, settings=settings, components=values, timings_s=timings,
            first_quadrature_error=low.first_error, photons=float(photons),
            emission_time_ns=float(emission_time_ns), angular_backend=self.angular_backend,
            single_backend=self.single_backend)


class _Geometry(NamedTuple):
    """The checked inputs of a solve."""
    omega: np.ndarray
    displacement: np.ndarray
    radius: np.ndarray
    direction: np.ndarray | None
    cosine: np.ndarray | None


def _checked_geometry(omega_per_ns, displacement_m, direction) -> _Geometry:
    """Frequencies, displacements, distances, direction and cosines, checked."""
    omega = np.asarray(omega_per_ns, float)
    displacement = np.atleast_2d(np.asarray(displacement_m, float))
    if (omega.ndim != 1 or not len(omega) or not np.isfinite(omega).all()
            or np.any(omega < 0) or np.any(np.diff(omega) <= 0)):
        raise ValueError("omega must be finite, nonnegative and strictly increasing")
    if displacement.ndim != 2 or displacement.shape[1] != 3 or not np.isfinite(displacement).all():
        raise ValueError("displacement_m must have shape (3,) or (D,3)")
    radius = np.linalg.norm(displacement, axis=1)
    if not len(radius) or np.any(radius <= 0):
        raise ValueError("Point source and point detector must be distinct")
    if direction is None:
        return _Geometry(omega=omega, displacement=displacement, radius=radius, direction=None,
                         cosine=None)
    direction = np.asarray(direction, float)
    if (direction.shape != (3,) or not np.isfinite(direction).all()
            or not np.isclose(np.linalg.norm(direction), 1, rtol=0, atol=UNIT_TOLERANCE)):
        raise ValueError("direction must be a unit 3-vector; use None for isotropic emission")
    cosine = np.clip(displacement @ direction / radius, -1, 1)
    if np.any(cosine >= FORWARD_COSINE_LIMIT):
        raise ValueError("Exactly forward directed point-source/point-detector response is a "
                         "distribution. Use a finite aperture or a nonzero angle.")
    if np.any(cosine > NEAR_FORWARD_COSINE):
        warnings.warn("Near the forward ray, refine angular and spatial resolution independently",
                      RuntimeWarning)
    return _Geometry(omega=omega, displacement=displacement, radius=radius, direction=direction,
                     cosine=cosine)


def spatial_weights(quadrature: KQuadrature, *, radius_m: np.ndarray,
                    cosine: np.ndarray | None, output_degree: int) -> np.ndarray:
    r"""Weights of the inverse Fourier transform from :math:`h_\ell(k)` to the detectors (step 2).

    .. math::
        W_{d k \ell} = j_\ell(k r_d)\; P_\ell(c_d)\,\sqrt{\tfrac{2\ell+1}{2}}\, i^\ell\;
        \frac{w_k k^2}{2\pi^2},
        \qquad G(\mathbf r_d) = \sum_{k,\ell} W_{dk\ell}\, h_\ell(k) .

    For an isotropic flash (``cosine`` None) :math:`J = 0` and :math:`P_0 = 1`.
    No grid over space, time or the photon direction is allocated.

    Parameters
    ----------
    quadrature : KQuadrature
        Nodes and weights in :math:`k`.
    radius_m : (D,) array
        :math:`r_d`, m.
    cosine : (D,) array or None
        :math:`c_d`.
    output_degree : int
        :math:`J`.

    Returns
    -------
    (D, K, J + 1) complex array
        m\ :sup:`-3`.

    Example
    -------
    The isotropic weight is :math:`j_0(kr)\, w_k k^2/(2\sqrt2\,\pi^2)`:

    >>> nodes = KQuadrature(np.array([0.5]), np.array([0.1]))
    >>> weight = spatial_weights(nodes, radius_m=np.array([2.0]), cosine=None, output_degree=0)
    >>> bool(np.isclose(weight[0, 0, 0], np.sin(1.0) / 1.0 * 0.1 * 0.25 / (2 * 2 ** 0.5 * np.pi**2)))
    True
    """
    k_per_m, weight_per_m = quadrature
    ell = np.arange(output_degree + 1)
    weights = np.empty((len(radius_m), len(k_per_m), output_degree + 1), complex)
    norm = np.sqrt((2 * ell + 1) / 2) * (1j)**ell
    for d, radius in enumerate(radius_m):
        angular = eval_legendre(ell, cosine[d]) if cosine is not None else np.ones(1)
        weights[d] = (spherical_jn(ell[None, :], k_per_m[:, None] * radius)
                      * (angular * norm)[None, :]
                      * (weight_per_m * k_per_m * k_per_m)[:, None] / (2 * np.pi**2))
    return weights


class MultipleSpectrum(NamedTuple):
    r"""Order :math:`\ge 2` at the detectors (step 3).

    Attributes
    ----------
    spectrum : (W, D) complex array
        :math:`G_{\ge2}`, m\ :sup:`-2`, for one photon emitted at 0.
    angular_time_s, inverse_time_s : float
        Times of the angular solves and of the contractions, s.
    """
    spectrum: np.ndarray
    angular_time_s: float
    inverse_time_s: float


def multiple_scattering_spectrum(*, omega_per_ns: np.ndarray, quadrature: KQuadrature,
                                 weights: np.ndarray, medium: Medium, settings: SolverSettings,
                                 output_degree: int, backend: str = "numpy",
                                 progress: Callable[[int, int], None] | None = None
                                 ) -> MultipleSpectrum:
    r"""Order :math:`\ge 2` at every detector and frequency (step 3).

    .. math::
        G_{\ge2}(\mathbf r_d, \omega) = \sum_{k,\ell \le J} W_{dk\ell}\,
        h^{(\ge2)}_\ell(k, \omega),

    with :math:`h^{(\ge2)}` of :func:`lighthit.angular.angular_components`
    at the degrees :math:`L` and :math:`J` of ``settings``.

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    quadrature : KQuadrature
    weights : (D, K, J + 1) complex array
        :func:`spatial_weights`.
    medium : lighthit.medium.Medium
    settings : SolverSettings
    output_degree : int
        :math:`J` (0 for an isotropic flash).
    backend : {"numpy", "numba"}
        Backend of the angular solve.
    progress : callable, optional
        ``progress(done, total)`` after each frequency.

    Returns
    -------
    MultipleSpectrum

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings.quick()
    >>> nodes = settings.quadrature()
    >>> weights = spatial_weights(nodes, radius_m=np.array([10.0]), cosine=None, output_degree=0)
    >>> multiple = multiple_scattering_spectrum(omega_per_ns=np.array([0.0]), quadrature=nodes,
    ...     weights=weights, medium=synthetic_medium(), settings=settings, output_degree=0)
    >>> multiple.spectrum.shape, bool(multiple.spectrum[0, 0].real > 0)
    ((1, 1), True)
    """
    spectrum = np.zeros((len(omega_per_ns), weights.shape[0]), complex)
    angular_time = inverse_time = 0.0
    for i, frequency in enumerate(omega_per_ns):
        # h_l of two and more scatterings at every k
        before = perf_counter()
        orders = angular_components(quadrature.k_per_m, frequency, medium,
                                    scattering_degree=settings.scattering_degree,
                                    output_degree=output_degree, backend=backend)
        angular_time += perf_counter() - before

        # sum over k and l with the spatial weights
        before = perf_counter()
        spectrum[i] = np.einsum("dkj,kj->d", weights, orders.multiple[:, :output_degree + 1],
                                optimize=False)
        inverse_time += perf_counter() - before
        if progress is not None:
            progress(i + 1, len(omega_per_ns))
    return MultipleSpectrum(spectrum, angular_time, inverse_time)


def ballistic_spectrum(omega_per_ns: np.ndarray, radius_m: float, medium: Medium) -> np.ndarray:
    r"""Order 0 of an isotropic flash at distance :math:`r` (step 4), m\ :sup:`-2`.

    .. math::
        G_0(\omega) = \frac{e^{-\mu_t r}}{4\pi r^2}\, e^{i\omega r/v} .

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    radius_m : float
        :math:`r`, m.
    medium : lighthit.medium.Medium

    Returns
    -------
    (W,) complex array

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> g0 = ballistic_spectrum(np.array([0.0]), 1.0, synthetic_medium())
    >>> bool(np.isclose(g0[0], np.exp(-0.092) / (4 * np.pi)))
    True
    """
    q0 = unscattered_fluence(radius_m, medium)
    return q0 * np.exp(1j * omega_per_ns * radius_m / medium.speed_m_per_ns)


def exact_low_orders(*, omega_per_ns: np.ndarray, radius_m: np.ndarray,
                     cosine: np.ndarray | None, medium: Medium, photons: float,
                     backend: str = "auto") -> LowOrders:
    r"""Orders 0 and 1 of every detector, per photon (step 4).

    Order 1 is :func:`lighthit.single.single_spectrum` (full HG, coordinate
    space); order 0 is :func:`ballistic_spectrum` for an isotropic flash and
    zero for a directed photon (a point off its ray sees no unscattered
    light). Nothing is computed when ``photons`` is 0.

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    radius_m : (D,) array
        :math:`r`, m.
    cosine : (D,) array or None
        :math:`c`; ``None`` for an isotropic flash.
    medium : lighthit.medium.Medium
    photons : float
        :math:`N_\gamma`.
    backend : {"auto", "numpy", "numba"}
        Backend of order 1.

    Returns
    -------
    LowOrders

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> low = exact_low_orders(omega_per_ns=np.array([0.0]), radius_m=np.array([10.0]),
    ...                        cosine=None, medium=synthetic_medium(), photons=1.0)
    >>> bool(low.ballistic[0, 0].real > low.first[0, 0].real > 0)
    True
    """
    ballistic = np.zeros((len(omega_per_ns), len(radius_m)), complex)
    first = np.zeros((len(omega_per_ns), len(radius_m)), complex)
    errors = []
    for d, radius in enumerate(radius_m):
        if photons == 0:
            errors.append(0.0)
            continue
        first[:, d], error = single_spectrum(omega_per_ns, radius_m=radius,
                                             cosine=None if cosine is None else cosine[d],
                                             medium=medium, backend=backend)
        errors.append(error)
        if cosine is None:
            ballistic[:, d] = ballistic_spectrum(omega_per_ns, radius, medium)
    return LowOrders(ballistic, first, errors)
