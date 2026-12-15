r"""The band fold: order :math:`\ge 2` kernels of all wavelength nodes folded onto a few node bands.

Why
---
The order :math:`\ge 2` kernels are tabulated at every wavelength node of the
kernel (32 nodes in the data bundle, docs/computation.md). A Cherenkov source
has its own threshold, cone and yield in each band, so its axial source
(:mod:`lighthit.axial_source`) would be compiled once per node. The phase
index changes little over the spectrum, so the angular coefficients of the
light of all nodes lie close to the span of their values at a few nodes: the
source is compiled at three node bands and the kernels of all nodes are folded
onto them.

The fold against the sum of all 32 bands, order :math:`\ge 2`, as measured
(docs/accuracy.md):

* showers: 4e-8 relative on the fifteen OMs at 20-50 m of the 100 GeV
  electron ("Independent follow-up of order >=2 at 20-50 m"), +3.61e-7 on the
  76 OMs at 50-100 m of the 100 GeV pion ("Addressed pion residual at
  50-100 m");
* muon: 1.75672e-6 relative in the sum and at most 2.68256e-6 per OM on five
  OMs at 100-150 m of the 1 TeV muon (239, 273, 21, 204, 167; "Monochromatic
  muon tail and spectral fold"); the other OMs of that event were not compared.

With 2, 4 or 9 bands instead of 3 the bin L1 error of order :math:`\ge 2`
against the per-band reference changes in its fourth digit (100 GeV electron:
0.3063 %, 0.3064 %, 0.3067 %) and its charge bias by about 3e-6
(``experiments/ideas/shower-band-fold-rank.toml``).

Notation
--------
=========================================================  ======================  =============================================================================
symbol                                                     name in the code        meaning, unit
=========================================================  ======================  =============================================================================
:math:`\lambda`                                            ``wavelength_nm``       a wavelength node and its wavelength, nm; ``band`` is its index
:math:`a_\lambda`                                          ``scale``               :math:`w_\lambda\eta_\lambda`, quadrature weight times OM spectral efficiency
:math:`n_\lambda`                                          ``phase_index``         phase index of the water
:math:`\beta,\ \epsilon`                                   ``beta``, ``epsilon``   velocity of an element, :math:`\epsilon = 1/\beta - 1`
:math:`\mu_\lambda(\beta)`                                 ``cosine``              :math:`1/(\beta n_\lambda)`
:math:`F_\ell(\lambda; \beta)`                             ``values``              detector-weighted Cherenkov column of degree :math:`\ell`
:math:`J`, :math:`j`                                       ``bands``               node bands, one of them
:math:`L`                                                  ``degree``              highest degree :math:`\ell`
:math:`T_\ell[\lambda, j]`                                 ``interpolation``       interpolation of node :math:`\lambda` from the node bands
:math:`\rho(\beta)`                                        ``residual``            relative residual of the interpolation
:math:`r`                                                  ``radius``              distance from the source point, m
:math:`\mu_{a,\lambda},\ v_\lambda` ``absorption, speed``                          absorption, 1/m, and group speed, m/ns, of node :math:`\lambda`
:math:`S_{\lambda\ell}(x)`                                 ``coefficients``        cubic of the kernel on a radial interval, :math:`x = \log r - \log r_k`
:math:`\omega`                                             ``omega``               angular frequency, rad/ns
=========================================================  ======================  =============================================================================

Method
------
An element of velocity :math:`\beta` and Frank-Tamm coefficient :math:`C_0`
compiled in band :math:`\lambda` has the channels

.. math::
    a_\lambda c_{\lambda,\ell} = C_0 F_\ell(\lambda; \beta)\, G_\ell, \qquad
    F_\ell(\lambda; \beta) = \frac{a_\lambda}{\lambda^2}
        \Bigl(1 - \frac{1}{\beta^2 n_\lambda^2}\Bigr) P_\ell(\mu_\lambda(\beta)),

where :math:`G_\ell` holds everything that does not depend on the wavelength
(cells, real harmonics of the direction, emission phase), and the response is
:math:`\sum_\lambda K_{\lambda,\ell}\, a_\lambda c_{\lambda,\ell}`.

1. **Columns** (:func:`cherenkov_columns`): :math:`F_\ell(\lambda; \beta)`
   on a grid of :math:`\beta` from 1 to the threshold of the largest index.
2. **Interpolation** (:func:`band_interpolation`): for node bands :math:`J`,
   the least-squares :math:`T_\ell = F_\ell F_\ell[J]^+` over the grid, so that

   .. math::
       F_\ell(\lambda; \beta) \approx \sum_{j\in J} T_\ell[\lambda, j]\, F_\ell(j; \beta)

   for every :math:`\beta`, and its relative residual
   :math:`\rho_\ell(\beta) = \|F_\ell - T_\ell F_\ell[J]\|_\lambda / \|F_0\|_\lambda`.
3. **Choice of the bands** (:func:`choose_bands`): :math:`J` minimises
   :math:`\max_{\ell,\ \beta > \beta_{design}} \rho_\ell(\beta)`
   (:class:`BandFold`).
4. **Folded kernels** (:func:`fold_bundle`): then
   :math:`\sum_\lambda K_{\lambda,\ell} a_\lambda c_{\lambda,\ell}
   \approx \sum_j \tilde K_{j,\ell}\, a_j c_{j,\ell}` with

   .. math::
       \tilde K_{j,\ell}(r) = \sum_\lambda T_\ell[\lambda, j]\, K_{\lambda,\ell}(r),

   so the source is compiled in the :math:`|J|` node bands only. The folded
   kernels are fitted again as cubics in :math:`\log r`.

The fold is exact at the node bands (:math:`T_\ell[j, j'] = \delta_{jj'}`)
and for a phase index that does not depend on the wavelength (then all
columns are proportional and one band suffices). Its errors are the residual
:math:`\rho`, the cubic refit of step 4 and the ``complex64`` storage; the
measurements are in docs/accuracy.md. Documentation: docs/shower-route.md,
"Band fold".
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from math import comb
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .transport import TransportKernel

__all__ = ["BandFold", "BandInterpolation", "CherenkovColumns", "band_interpolation",
           "choose_bands", "cherenkov_columns", "fold_bundle", "legendre_table",
           "load_folded", "save_folded", "zero_frequency"]

#: Format name written into ``folded.json``.
FORMAT = "lighthit/ge2-band-fold/1"

#: Largest number of band subsets searched exhaustively; above it the bands
#: are added one at a time. 10,000 takes the default 3 of 32 nodes (4960
#: subsets) exhaustively.
EXHAUSTIVE_SUBSETS = 10_000

#: Points of the grid of :math:`\epsilon = 1/\beta - 1` above :math:`\epsilon = 0`.
#: 800: the grid with which the folds of the data bundles were chosen. The
#: bands depend on it: on the synthetic water at :math:`L = 32`, 400, 800 and
#: 1600 points choose three different sets of bands, with a worst design
#: residual of 4.9e-5, 1.5e-4 and 9.1e-5 (``scripts/band_fold_grid.py``).
BETA_GRID_POINTS = 800

#: Smallest nonzero :math:`\epsilon` of the grid; the grid is geometric from it
#: to the threshold, so that it resolves both :math:`\beta \to 1` and the
#: threshold. With :math:`\mu = (1 + \epsilon)/n` the columns at
#: :math:`\epsilon \le 10^{-7}` differ from those at :math:`\beta = 1` by at
#: most 1e-7 relative in :math:`\mu`, which is what the point
#: :math:`\epsilon = 0` already covers (a 1 TeV muon has
#: :math:`\epsilon \approx 1/(2\gamma^2) = 5.6\cdot10^{-9}`).
SMALLEST_EPSILON = 1e-7

#: Floor of the norm :math:`\|F_0\|` at and below the threshold of every band,
#: where all columns vanish: the residual is then 0, not 0/0.
NORM_FLOOR = 1e-300

#: Equally spaced nodes on a radial interval, in units of its length, at
#: which the folded kernel is interpolated by a cubic.
CUBIC_NODES = np.array([0.0, 1 / 3, 2 / 3, 1.0])


def legendre_table(degree: int, x: np.ndarray) -> np.ndarray:
    r"""Legendre polynomials :math:`P_\ell(x)`, :math:`\ell = 0, \dots,` ``degree``.

    Bonnet's recurrence from :math:`P_0 = 1`, :math:`P_1 = x`:

    .. math::
        \ell P_\ell(x) = (2\ell - 1)\, x\, P_{\ell-1}(x) - (\ell - 1)\, P_{\ell-2}(x).

    Parameters
    ----------
    degree : int
        Highest degree.
    x : array
        Arguments, usually cosines in [-1, 1].

    Returns
    -------
    (degree + 1,) + x.shape array
        Row ``l`` holds :math:`P_\ell(x)`.

    Example
    -------
    >>> legendre_table(2, np.array([0.5]))[:, 0]
    array([ 1.   ,  0.5  , -0.125])
    """
    out = np.empty((degree + 1,) + np.shape(x))
    out[0] = 1.0
    if degree:
        out[1] = x
    for ell in range(2, degree + 1):
        out[ell] = ((2 * ell - 1) * x * out[ell - 1] - (ell - 1) * out[ell - 2]) / ell
    return out


# ---------------------------------------------------------------------------
# 1-3. Columns, interpolation, bands
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CherenkovColumns:
    r"""The detector-weighted Cherenkov columns on a grid of :math:`\beta` (step 1).

    Attributes
    ----------
    wavelength_nm : (bands,) array
        :math:`\lambda`, nm.
    beta : (B,) array
        :math:`\beta`, from 1 down to :math:`1/\max_\lambda n_\lambda`.
    values : (L + 1, bands, B) array
        :math:`F_\ell(\lambda; \beta)`.
    norm : (B,) array
        :math:`\|F_0(\cdot; \beta)\|_\lambda`, at least :data:`NORM_FLOOR`.
    """
    wavelength_nm: np.ndarray
    beta: np.ndarray
    values: np.ndarray
    norm: np.ndarray


def cherenkov_columns(wavelength_nm: np.ndarray, *, scale: np.ndarray, phase_index: np.ndarray,
                      degree: int) -> CherenkovColumns:
    r"""The columns :math:`F_\ell(\lambda; \beta) = a_\lambda\lambda^{-2}\max(0, 1 - \mu^2)\, P_\ell(\mu)`, :math:`\mu = 1/(\beta n_\lambda)`.

    The grid is :math:`\epsilon = 1/\beta - 1 \in \{0\} \cup` a geometric
    grid of :data:`BETA_GRID_POINTS` points from :data:`SMALLEST_EPSILON` to
    :math:`\max_\lambda n_\lambda - 1`, the threshold of the largest index.
    Below the threshold of band :math:`\lambda` (:math:`\mu > 1`) the yield is
    0 and :math:`P_\ell` is taken at :math:`\mu = 1`.

    Parameters
    ----------
    wavelength_nm : (bands,) array
        :math:`\lambda`, nm.
    scale : (bands,) array
        :math:`a_\lambda = w_\lambda \eta_\lambda`.
    phase_index : (bands,) array
        :math:`n_\lambda`.
    degree : int
        Highest :math:`\ell`.

    Returns
    -------
    CherenkovColumns

    Example
    -------
    At :math:`\beta = 1` and :math:`n = 1.25` (:math:`\mu = 0.8`), :math:`F_0 = 0.36/\lambda^2`:

    >>> columns = cherenkov_columns(np.array([1.0]), scale=np.array([1.0]),
    ...                             phase_index=np.array([1.25]), degree=1)
    >>> columns.values[:, 0, 0].round(6).tolist()
    [0.36, 0.288]
    """
    wavelength = np.asarray(wavelength_nm, float)
    phase = np.asarray(phase_index, float)
    epsilon = np.r_[0.0, np.geomspace(SMALLEST_EPSILON, phase.max() - 1.0, BETA_GRID_POINTS)]
    beta = 1.0 / (1.0 + epsilon)
    cosine = 1.0 / (beta[None, :] * phase[:, None])
    yield_ = (scale / wavelength ** 2)[:, None] * np.clip(1.0 - cosine ** 2, 0.0, None)
    legendre = legendre_table(degree, np.clip(cosine, -1.0, 1.0))
    return CherenkovColumns(wavelength_nm=wavelength, beta=beta, values=legendre * yield_[None],
                            norm=np.maximum(np.linalg.norm(yield_, axis=0), NORM_FLOOR))


@dataclass(frozen=True)
class BandInterpolation:
    r"""The interpolation from the node bands and its residual (step 2).

    Attributes
    ----------
    interpolation : (L + 1, bands, |J|) array
        :math:`T_\ell[\lambda, j]`.
    residual : (L + 1, B) array
        :math:`\rho_\ell(\beta)`.
    """
    interpolation: np.ndarray
    residual: np.ndarray


def band_interpolation(columns: CherenkovColumns, bands: tuple[int, ...]) -> BandInterpolation:
    r"""Least-squares interpolation :math:`T_\ell = F_\ell F_\ell[J]^+` of all bands from the node bands.

    For each :math:`\ell`, :math:`F_\ell` is the matrix (bands x
    :math:`\beta`) and :math:`F_\ell[J]` its rows :math:`J`;
    :math:`T_\ell F_\ell[J]` is the projection of every row on the span of
    the rows :math:`J` over the :math:`\beta` grid. The residual is

    .. math::
        \rho_\ell(\beta) = \frac{\|F_\ell(\cdot; \beta) - T_\ell F_\ell[J](\beta)\|_\lambda}
                               {\|F_0(\cdot; \beta)\|_\lambda}.

    Parameters
    ----------
    columns : CherenkovColumns
        :math:`F_\ell`.
    bands : tuple of int
        :math:`J`.

    Returns
    -------
    BandInterpolation

    Example
    -------
    All bands as nodes: :math:`T_\ell` is the identity and nothing remains:

    >>> columns = cherenkov_columns(np.array([400.0, 500.0]), scale=np.ones(2),
    ...                             phase_index=np.array([1.34, 1.33]), degree=2)
    >>> fit = band_interpolation(columns, (0, 1))
    >>> bool(np.allclose(fit.interpolation, np.eye(2))), bool(fit.residual.max() < 1e-12)
    (True, True)
    """
    nodes = columns.values[:, list(bands), :]
    interpolation = columns.values @ np.linalg.pinv(nodes)     # (l, lambda, j)
    remainder = columns.values - interpolation @ nodes
    return BandInterpolation(interpolation=interpolation,
                             residual=np.linalg.norm(remainder, axis=1) / columns.norm[None, :])


def choose_bands(columns: CherenkovColumns, *, rank: int, design: np.ndarray) -> tuple[int, ...]:
    r"""The node bands :math:`J`, :math:`|J|` = ``rank``, with the smallest worst residual in the design range.

    :math:`J` minimises :math:`\max_{\ell,\ \beta\in\text{design}} \rho_\ell(\beta)`:
    over all subsets when there are at most :data:`EXHAUSTIVE_SUBSETS` of
    them, otherwise by adding one band at a time, the one that gives the
    smallest worst residual (9 of 32 nodes would be :math:`2.8\cdot10^7`
    subsets). Of equal subsets the first in lexicographic order is taken.

    Parameters
    ----------
    columns : CherenkovColumns
        :math:`F_\ell`.
    rank : int
        :math:`|J|`.
    design : (B,) bool array
        The :math:`\beta` of the grid where the residual counts.

    Returns
    -------
    tuple of int
        :math:`J`, increasing.

    Example
    -------
    >>> columns = cherenkov_columns(np.array([400.0, 450.0, 500.0]), scale=np.ones(3),
    ...                             phase_index=np.array([1.34, 1.335, 1.33]), degree=2)
    >>> choose_bands(columns, rank=3, design=columns.beta > 0.8)
    (0, 1, 2)
    """
    count = columns.values.shape[1]

    def worst(subset):
        return float(band_interpolation(columns, subset).residual[:, design].max())

    if comb(count, rank) <= EXHAUSTIVE_SUBSETS:
        return tuple(int(b) for b in min(combinations(range(count), rank), key=worst))
    bands = ()
    for _ in range(rank):
        bands = min((tuple(sorted(bands + (band,))) for band in range(count)
                     if band not in bands), key=worst)
    return tuple(int(b) for b in bands)


@dataclass(frozen=True)
class BandFold:
    r"""Node bands and the interpolation of all bands from them (steps 1-3).

    Attributes
    ----------
    bands : tuple of int
        :math:`J`.
    interpolation : (L + 1, bands, |J|) array
        :math:`T_\ell[\lambda, j]`.
    scale : (bands,) array
        :math:`a_\lambda = w_\lambda \eta_\lambda`: the folded source of node
        :math:`j` is ``scale[j]`` times its source compiled in band :math:`j`.
    phase_index : (bands,) array
        :math:`n_\lambda`.
    residual_beta : (B,) array
        :math:`\beta` of the grid.
    residual : (B,) array
        :math:`\max_\ell \rho_\ell(\beta)`.
    beta_design_min : float
        :math:`\beta_{design}`: the bands minimise the residual above it.
    """
    bands: tuple
    interpolation: np.ndarray
    scale: np.ndarray
    phase_index: np.ndarray
    residual_beta: np.ndarray
    residual: np.ndarray
    beta_design_min: float

    @classmethod
    def of(cls, kernel: TransportKernel, *, rank: int = 3, degree: int | None = None,
           beta_design_min: float = 0.8, bands: tuple[int, ...] | None = None) -> BandFold:
        r"""The band fold of a kernel: its wavelength nodes, weights, OM efficiency and water.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
            The kernel.
        rank : int
            :math:`|J|`. 3: with 2, 4 or 9 bands the order :math:`\ge 2` bin
            L1 error of the 100 GeV electron and pion changes in its fourth
            digit and their charge bias by about 3e-6, while 9 bands took 1.25
            (electron) and 1.52 (pion) times the wall time of the route with 3
            bands (``experiments/ideas/shower-band-fold-rank.toml``).
        degree : int, optional
            Highest :math:`\ell`; ``kernel.config.source_degree`` if omitted.
        beta_design_min : float
            :math:`\beta_{design}`. 0.8: above the Cherenkov threshold
            :math:`1/\max_\lambda n_\lambda`, near which the residual grows
            to 1; in the Baikal water it exceeds 1e-2 only below
            :math:`\beta = 0.76` (docs/route-speed.md).
            The route reports the residual of each source
            (:meth:`source_residual`).
        bands : tuple of int, optional
            :math:`J`; chosen by :func:`choose_bands` if omitted.

        Returns
        -------
        BandFold

        Example
        -------
        A kernel needs only its wavelength rule, OM, water and source degree:

        >>> from types import SimpleNamespace
        >>> from lighthit.examples.synthetic import baikal_like_detector, synthetic_medium_model
        >>> from lighthit.model import WavelengthQuadrature
        >>> kernel = SimpleNamespace(config=SimpleNamespace(source_degree=4),
        ...                          wavelength=WavelengthQuadrature.gauss_legendre(400.0, 500.0, 4),
        ...                          detector=baikal_like_detector(), medium=synthetic_medium_model())
        >>> BandFold.of(kernel, rank=4).bands
        (0, 1, 2, 3)
        """
        degree = int(kernel.config.source_degree if degree is None else degree)
        wavelength = np.asarray(kernel.wavelength.wavelength_nm, float)
        weight = np.asarray(kernel.wavelength.weight_nm, float)
        efficiency = np.asarray(kernel.detector.spectral_weight(wavelength), float)
        phase = np.asarray(kernel.medium.sample(wavelength)["phase_index"], float)
        return cls.fit(wavelength_nm=wavelength, scale=weight * efficiency, phase_index=phase,
                       degree=degree, rank=rank, beta_design_min=beta_design_min, bands=bands)

    @classmethod
    def fit(cls, *, wavelength_nm: np.ndarray, scale: np.ndarray, phase_index: np.ndarray,
            degree: int, rank: int = 3, beta_design_min: float = 0.8,
            bands: tuple[int, ...] | None = None) -> BandFold:
        r"""The band fold of a spectrum given as arrays (steps 1-3).

        Parameters
        ----------
        wavelength_nm, scale, phase_index : (bands,) arrays
            :math:`\lambda` (nm), :math:`a_\lambda`, :math:`n_\lambda`.
        degree : int
            Highest :math:`\ell`.
        rank, beta_design_min, bands
            As in :meth:`of`.

        Returns
        -------
        BandFold

        Example
        -------
        A phase index without dispersion: one band represents all of them.

        >>> fold = BandFold.fit(wavelength_nm=np.array([400.0, 450.0, 500.0]), scale=np.ones(3),
        ...                     phase_index=np.full(3, 1.34), degree=2, rank=1)
        >>> bool(fold.residual.max() < 1e-12)
        True
        """
        count = len(wavelength_nm)
        if not 1 <= rank <= count:
            raise ValueError("rank must lie between 1 and the number of bands")

        # 1. columns
        columns = cherenkov_columns(wavelength_nm, scale=scale, phase_index=phase_index,
                                    degree=degree)

        # 2-3. bands with the smallest worst residual in the design range
        if bands is None:
            bands = choose_bands(columns, rank=rank, design=columns.beta > beta_design_min)
        bands = tuple(int(b) for b in bands)
        fit = band_interpolation(columns, bands)
        return cls(bands=bands, interpolation=np.ascontiguousarray(fit.interpolation),
                   scale=np.asarray(scale), phase_index=np.asarray(phase_index),
                   residual_beta=columns.beta, residual=fit.residual.max(axis=0),
                   beta_design_min=float(beta_design_min))

    def source_residual(self, beta: np.ndarray, weight: np.ndarray) -> float:
        r"""Light-weighted residual :math:`\sum_i C_{0,i}\,\rho(\beta_i) / \sum_i C_{0,i}` of a source.

        :math:`\rho(\beta_i)` is interpolated linearly on the grid. The result
        bounds the relative error of the interpolated source in the
        detector-weighted spectral norm, element by element; it is not a bound
        on the response.

        Parameters
        ----------
        beta : (N,) array
            :math:`\beta_i`.
        weight : (N,) array
            Nonnegative light :math:`C_{0,i}`.

        Returns
        -------
        float

        Example
        -------
        >>> fold = BandFold.fit(wavelength_nm=np.array([400.0, 500.0]), scale=np.ones(2),
        ...                     phase_index=np.array([1.34, 1.33]), degree=2, rank=2)
        >>> fold.source_residual(np.array([0.99, 0.9]), np.array([1.0, 1.0])) < 1e-12
        True
        """
        beta = np.asarray(beta, float)
        weight = np.asarray(weight, float)
        order = np.argsort(self.residual_beta)
        values = np.interp(beta, self.residual_beta[order], self.residual[order])
        return float(np.sum(weight * values) / max(np.sum(weight), NORM_FLOOR))

    def metadata(self) -> dict:
        r"""The bands, the design range and the worst residuals, for JSON.

        Returns
        -------
        dict
            ``bands``, ``rank``, ``beta_design_min``, ``worst_residual_design``
            (:math:`\beta > \beta_{design}`), ``worst_residual_all``.

        Example
        -------
        >>> fold = BandFold.fit(wavelength_nm=np.array([400.0, 500.0]), scale=np.ones(2),
        ...                     phase_index=np.array([1.34, 1.33]), degree=2, rank=1)
        >>> fold.metadata()["bands"], fold.metadata()["rank"]
        ([0], 1)
        """
        design = self.residual_beta > self.beta_design_min
        return dict(bands=list(self.bands), rank=len(self.bands),
                    beta_design_min=self.beta_design_min,
                    worst_residual_design=float(self.residual[design].max()),
                    worst_residual_all=float(self.residual.max()))


# ---------------------------------------------------------------------------
# 4. Folded kernels
# ---------------------------------------------------------------------------

def subdivided_log_radii(log_r: np.ndarray, subdivide: int) -> np.ndarray:
    r"""Edges :math:`\log r` of the radial intervals, each split into ``subdivide`` equal parts.

    Parameters
    ----------
    log_r : (I + 1,) array
        Edges of the intervals of the bundle.
    subdivide : int
        Parts per interval.

    Returns
    -------
    (I * subdivide + 1,) array

    Example
    -------
    >>> subdivided_log_radii(np.array([0.0, 1.0, 3.0]), 2).tolist()
    [0.0, 0.5, 1.0, 2.0, 3.0]
    """
    parts = np.linspace(0.0, 1.0, int(subdivide) + 1)
    return np.concatenate([log_r[j] + parts[:-1] * (log_r[j + 1] - log_r[j])
                           for j in range(len(log_r) - 1)] + [log_r[-1:]])


def cubic_values(coefficients: np.ndarray, x: np.ndarray) -> np.ndarray:
    r"""The cubics :math:`S(x) = ((c_0 x + c_1) x + c_2) x + c_3` of one radial interval at the points :math:`x`.

    Parameters
    ----------
    coefficients : (bands, L + 1, pairs, 4, F) array
        :math:`c_0 \dots c_3` (powers 3 to 0) of every band, degree, angular
        pair and frequency.
    x : (nodes,) array
        :math:`x = \log r - \log r_k`.

    Returns
    -------
    (bands, nodes, L + 1, pairs, F) array

    Example
    -------
    >>> c = np.array([1.0, 0.0, 0.0, 2.0]).reshape(1, 1, 1, 4, 1)
    >>> cubic_values(c, np.array([0.0, 1.0, 2.0])).ravel().tolist()
    [2.0, 3.0, 10.0]
    """
    t = x[None, :, None, None, None]
    return (((coefficients[:, None, :, :, 0] * t + coefficients[:, None, :, :, 1]) * t
             + coefficients[:, None, :, :, 2]) * t + coefficients[:, None, :, :, 3])


def fold_bundle(bundle: dict, fold: BandFold, *, subdivide: int = 1,
                dtype: type = np.complex64) -> dict:
    r"""The order :math:`\ge 2` kernel bundle folded onto the node bands of ``fold`` (step 4).

    The kernel of node :math:`\lambda` on the radial interval :math:`k` is
    stored as a cubic in :math:`x = \log r - \log r_k` times the attenuation
    and the flight phase (:class:`lighthit.ge2_kernel_store.Ge2KernelStore`,
    ``phase="flight"``),
    :math:`K_{\lambda\ell}(r) \propto e^{-\mu_{a,\lambda} r}\, e^{i\omega r/v_\lambda}\, S_{\lambda\ell}(x)`.
    With a common :math:`\mu_{a,ref} = \min_\lambda \mu_{a,\lambda}` and
    :math:`v_{ref}` = the mean of :math:`v_\lambda`, the folded kernel is

    .. math::
        \tilde K_{j\ell}(r) \propto e^{-\mu_{a,ref} r}\, e^{i\omega r/v_{ref}}
        \sum_\lambda T_\ell[\lambda, j]\, e^{-(\mu_{a,\lambda} - \mu_{a,ref}) r}\,
        e^{i\omega r (1/v_\lambda - 1/v_{ref})}\, S_{\lambda\ell}(x).

    The sum is not a cubic in :math:`x`; on each of the ``subdivide`` parts of
    an interval it is interpolated by the cubic through its values at the four
    :data:`CUBIC_NODES`. A kernel that is the same in every band and has
    :math:`\mu_{a,\lambda} = \mu_{a,ref}`, :math:`v_\lambda = v_{ref}` folds to
    :math:`\sum_\lambda T_\ell[\lambda, j]` times itself exactly
    (``tests/test_band_fold.py``).

    Parameters
    ----------
    bundle : dict
        A ``Ge2KernelStore`` bundle with all bands: ``coefficients``
        (bands, intervals, L + 1, pairs, 4, F), ``log_r``, ``omega``,
        ``absorption``, ``speed``, ``phase`` = ``"flight"``.
    fold : BandFold
        :math:`J` and :math:`T_\ell`.
    subdivide : int
        Parts of every radial interval; 1 by default (the route's
        ``ShowerConfig.fold_subdivide``): 2 parts leave order :math:`\ge 2` of
        the 100 GeV electron and pion unchanged (bin L1 0.3088 % and 0.0439 %)
        (``experiments/ideas/shower-band-fold-subdivide.toml``).
    dtype : numpy dtype
        Of the folded coefficients. ``complex64`` as the bundles of
        :class:`lighthit.ge2_kernel_store.Ge2KernelStore`: half the memory of
        ``complex128``, which changed order :math:`\ge 2` of a 100 GeV
        shower by 5e-9 (its docstring).

    Returns
    -------
    dict
        A bundle with :math:`|J|` bands: the coefficients, ``log_r`` of the
        parts, ``absorption`` = :math:`\mu_{a,ref}` and ``speed`` =
        :math:`v_{ref}` for every node band, ``band_fold`` (the metadata of
        ``fold``), ``subdivide``.

    Example
    -------
    Two nodes without dispersion folded onto one band: the kernel 1 in both
    nodes becomes :math:`T_0[0, 0] + T_0[1, 0] = 2` on every part:

    >>> fold = BandFold.fit(wavelength_nm=np.array([450.0, 450.0]), scale=np.ones(2),
    ...                     phase_index=np.full(2, 1.34), degree=0, rank=1)
    >>> coefficients = np.zeros((2, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(coefficients=coefficients, log_r=np.log([2.0, 20.0]), omega=np.zeros(1),
    ...               absorption=np.full(2, 0.05), speed=np.full(2, 0.22), phase="flight",
    ...               degree=0, acceptance_degree=0, pair_lambda=np.zeros(1, int),
    ...               pair_mu=np.zeros(1, int))
    >>> folded = fold_bundle(bundle, fold, subdivide=2)
    >>> folded["coefficients"][0, :, 0, 0, 3, 0].real.round(6).tolist()
    [2.0, 2.0]
    """
    coefficients = bundle["coefficients"]
    bands, intervals, degrees, pairs, _, frequencies = coefficients.shape
    if fold.interpolation.shape[:2] != (degrees, bands):
        raise ValueError("band fold and kernel bundle differ in degree or bands")
    if bundle.get("phase") != "flight":
        raise ValueError("band folding requires flight-phase radial splines")
    log_r = np.asarray(bundle["log_r"], float)
    omega = np.asarray(bundle["omega"], float)
    absorption = np.asarray(bundle["absorption"], float)
    speed = np.asarray(bundle["speed"], float)
    absorption_ref, speed_ref = float(absorption.min()), float(np.mean(speed))
    rank = len(fold.bands)
    new_log_r = subdivided_log_radii(log_r, subdivide)
    out = np.zeros((rank, intervals * int(subdivide), degrees, pairs, 4, frequencies), dtype)
    interpolation = fold.interpolation                       # (l, lambda, j)
    for new in range(intervals * int(subdivide)):
        old = new // int(subdivide)
        low, high = new_log_r[new], new_log_r[new + 1]
        at = low + CUBIC_NODES * (high - low)
        radius = np.exp(at)

        # the kernel of every band at the four nodes, relative to the common factor
        values = cubic_values(np.asarray(coefficients[:, old], np.complex128), at - log_r[old])
        factor = (np.exp(-(absorption[:, None] - absorption_ref) * radius[None, :])[:, :, None]
                  * np.exp(1j * omega[None, None, :] * radius[None, :, None]
                           * (1.0 / speed[:, None, None] - 1.0 / speed_ref)))
        values = values * factor[:, :, None, None, :]        # (lambda, node, l, pair, w)

        # fold over the bands, then the cubic through the node values
        folded = np.einsum("lmj,mnlpw->jnlpw", interpolation, values)  # m: wavelength band
        inverse = np.linalg.inv(np.vander(at - low, 4))     # node values -> x^3 .. x^0
        out[:, new] = np.einsum("an,jnlpw->jlpaw", inverse, folded)

    result = {key: bundle[key] for key in ("degree", "acceptance_degree", "pair_lambda",
                                          "pair_mu", "omega", "phase")}
    result.update(coefficients=out, log_r=new_log_r,
                  absorption=np.full(rank, absorption_ref), speed=np.full(rank, speed_ref),
                  band_fold=fold.metadata(), subdivide=int(subdivide))
    if bundle.get("receiver_contract"):
        result["receiver_contract"] = dict(bundle["receiver_contract"])
    if bundle.get("kernel_keys"):
        result["kernel_keys"] = list(bundle["kernel_keys"])
    return result


def zero_frequency(folded: dict) -> dict:
    r"""The :math:`\omega = 0` part of a folded bundle, contiguous (the charge only).

    Parameters
    ----------
    folded : dict
        A bundle whose first frequency is 0.

    Returns
    -------
    dict
        The same bundle with one frequency.

    Example
    -------
    >>> bundle = dict(coefficients=np.ones((1, 1, 1, 1, 4, 3)), omega=np.array([0.0, 0.1, 0.2]))
    >>> zero_frequency(bundle)["coefficients"].shape
    (1, 1, 1, 1, 4, 1)
    """
    if float(folded["omega"][0]) != 0.0:
        raise ValueError("the folded bundle does not start at omega = 0")
    return dict(folded, coefficients=np.ascontiguousarray(folded["coefficients"][..., :1]),
                omega=np.asarray(folded["omega"][:1]))


def save_folded(folded: dict, directory: str | Path) -> None:
    """Write a folded bundle as ``folded.npy`` (the coefficients) and ``folded.json`` (the rest).

    Parameters
    ----------
    folded : dict
        The result of :func:`fold_bundle`.
    directory : str or Path
        Created if missing.

    Returns
    -------
    None

    Example
    -------
    >>> import tempfile
    >>> bundle = dict(coefficients=np.ones((1, 1, 1, 1, 4, 1), np.complex64), log_r=np.zeros(2),
    ...               omega=np.zeros(1), absorption=np.ones(1), speed=np.ones(1),
    ...               pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     save_folded(bundle, folder)
    ...     load_folded(folder)["coefficients"].shape
    (1, 1, 1, 1, 4, 1)
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "folded.npy", folded["coefficients"])
    meta = {key: (np.asarray(value).tolist() if isinstance(value, np.ndarray) else value)
            for key, value in folded.items() if key != "coefficients"}
    (directory / "folded.json").write_text(json.dumps(dict(format=FORMAT, **meta)))


def load_folded(directory: str | Path, *, mmap: bool = True) -> dict:
    """Read a folded bundle written by :func:`save_folded`.

    Parameters
    ----------
    directory : str or Path
        The folder with ``folded.json`` and ``folded.npy``.
    mmap : bool
        Memory-map the coefficients (read only) instead of reading them; by
        default, so that a route reads only the frequencies it applies
        (:func:`zero_frequency`).

    Returns
    -------
    dict
        The bundle, with its arrays as numpy arrays.

    Example
    -------
    >>> import tempfile
    >>> bundle = dict(coefficients=np.ones((1, 1, 1, 1, 4, 2), np.complex64), log_r=np.zeros(2),
    ...               omega=np.array([0.0, 0.3]), absorption=np.ones(1), speed=np.ones(1),
    ...               pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int))
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     save_folded(bundle, folder)
    ...     load_folded(folder, mmap=False)["omega"].tolist()
    [0.0, 0.3]
    """
    directory = Path(directory)
    meta = json.loads((directory / "folded.json").read_text())
    if meta.pop("format", None) != FORMAT:
        raise ValueError(f"{directory} is not a {FORMAT} pack")
    for key in ("pair_lambda", "pair_mu"):
        meta[key] = np.asarray(meta[key], np.int64)
    for key in ("omega", "log_r", "absorption", "speed"):
        meta[key] = np.asarray(meta[key], float)
    coefficients = np.load(directory / "folded.npy", mmap_mode="r" if mmap else None)
    return dict(meta, coefficients=coefficients)
