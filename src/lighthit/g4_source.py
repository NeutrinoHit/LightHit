r"""Light of Geant4 steps: Frank-Tamm along each step and the spread of its direction.

Why
---
Geant4 stores a charged particle as a list of vertices; two consecutive
vertices of one particle make a *step*. A step of an electron in water is
long: the particle slows down and is scattered many times inside it. Two
simple choices then go wrong:

* the light of a step from the mean :math:`\beta` of its two ends drops the
  whole last step of every slowing electron whose mean falls below the
  Cherenkov threshold, although the step radiates on its first part
  (docs/sources-and-models.md, "Reading Geant4 steps");
* the step direction taken as its chord makes the light of a shower too
  narrow about the Cherenkov angle: the half L1 difference of the angular
  shape of e- showers of 1 and 10 GeV against Geant4 steps limited to
  0.02 mm is 2.0-2.4 % with the chords and 0.7-0.9 % with the spread of
  step 4 (docs/direct-ring.md, "Emission cells").

This module integrates the Frank-Tamm formula along each step and gives each
step a von Mises-Fisher (vMF) spread of its direction.
:meth:`lighthit.sources.G4Shower.from_rows` puts the steps together into
:class:`lighthit.sources.SpectralLightElements`.

Notation
--------
================================  ==================================  ==========================================================
symbol                            name in the code                    meaning, unit
================================  ==================================  ==========================================================
:math:`\beta_0, \beta_1`          ``beta_before``, ``beta_after``     velocity v/c at the start and the end vertex
:math:`\gamma`                    ``gamma``                           Lorentz factor
:math:`\gamma_{th}`               ``gamma_threshold``                 Cherenkov threshold :math:`1/\sqrt{1 - 1/n^2}`
:math:`n`                         ``phase_index``                     reference phase index
:math:`t`                         ``true_path_m``                     true path of the step, m
:math:`s`                         ``chord_length_m``                  chord of the step, m
:math:`f`                         ``fraction``                        radiating share of :math:`t`
:math:`L`                         ``path_m``                          radiating path :math:`f t`, m
:math:`\langle\beta^{-2}\rangle`  ``mean_inverse_beta2``              mean of :math:`1/\beta^2` over :math:`L`
:math:`c_0, c_2`                  ``coefficient0``, ``coefficient2``  spectral coefficients, photons nm
:math:`\alpha`                    ``FINE_STRUCTURE``                  fine-structure constant
:math:`K`                         ``FRANK_TAMM_PREFACTOR_NM_PER_M``   :math:`2\pi\alpha\cdot 10^9`, nm/m
:math:`r'`                                                            mean resultant :math:`\langle\cos\theta\rangle` of the vMF
:math:`\kappa`                    ``kappa``                           vMF concentration
:math:`u`                                                             :math:`1 - s/t`
================================  ==================================  ==========================================================

Method
------
1. **Steps** (:func:`steps_of_rows`). Rows ``i - 1`` and ``i`` with the same
   ``uid`` make one step, from the vertex of row ``i - 1`` along the chord
   to that of row ``i``; ``step_length_m`` of row ``i`` is its true path
   :math:`t`.
2. **Radiating part** (:func:`radiating_fraction`). Over a short step the
   energy loss per unit path is nearly constant, so the kinetic energy
   :math:`(\gamma - 1) m c^2`, and with it :math:`\gamma`, is linear in the
   true path :math:`\ell`:
   :math:`\gamma(\ell) = \gamma_0 + (\gamma_1 - \gamma_0)\,\ell/t`. The
   particle radiates while :math:`\beta n > 1`, i.e.
   :math:`\gamma > \gamma_{th}`; with
   :math:`\gamma_> = \max(\gamma_0, \gamma_1)` and
   :math:`\gamma_< = \min(\gamma_0, \gamma_1)` the radiating share of the
   step is

   .. math::
       f = \begin{cases} 0, & \gamma_> \le \gamma_{th},\\
                         1, & \gamma_< \ge \gamma_{th},\\
           (\gamma_> - \gamma_{th})/(\gamma_> - \gamma_<), & \text{otherwise,}
           \end{cases}

   at the start of a slowing step (:math:`\gamma_1 < \gamma_0`) and at the
   end of a rising one.

3. **Light** (:func:`step_light`). The Frank-Tamm number of photons per
   unit path and wavelength of a particle of charge one is (I. M. Frank,
   I. E. Tamm, Dokl. Akad. Nauk SSSR 14 (1937); J. D. Jackson, *Classical
   Electrodynamics*, 3rd ed., section 13.5)

   .. math::
       \frac{d^2N}{d\ell\, d\lambda} = \frac{2\pi\alpha}{\lambda^2}
           \left(1 - \frac{1}{\beta^2 n^2(\lambda)}\right).

   With :math:`\lambda` in nm and :math:`\ell` in m the factor is
   :math:`K = 2\pi\alpha\cdot 10^9`
   (:data:`lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M`). Integrated
   over the radiating path :math:`L = f t`:

   .. math::
       \frac{dN}{d\lambda} = \lambda^{-2}\left(c_0 + \frac{c_2}{n^2(\lambda)}\right),
       \qquad c_0 = K L, \qquad
       c_2 = -c_0 \langle\beta^{-2}\rangle,

   .. math::
       \langle\beta^{-2}\rangle = \frac{1}{L}\int_0^L \frac{d\ell}{1 - 1/\gamma(\ell)^2}
       = \frac{1}{\gamma_e - \gamma_s}\int_{\gamma_s}^{\gamma_e}
           \frac{\gamma^2\, d\gamma}{\gamma^2 - 1}
       = 1 + \frac{1}{\gamma_e - \gamma_s}
           \left[\frac12 \ln\frac{\gamma - 1}{\gamma + 1}\right]_{\gamma_s}^{\gamma_e},

   :math:`\gamma_s` the Lorentz factor at the radiating end of the step
   (:math:`\gamma_0`, or :math:`\gamma_1` for a rising step),
   :math:`\gamma_o` that at the other end and
   :math:`\gamma_e = \max(\gamma_o, \gamma_{th})` the Lorentz factor where
   the radiation stops. At large :math:`\gamma` the two logarithms
   nearly cancel, so the code uses the same primitive as one inverse
   hyperbolic tangent. With
   :math:`\frac12\ln\frac{\gamma-1}{\gamma+1} = -\operatorname{artanh}(1/\gamma)`
   and the difference formula of artanh,

   .. math::
       \langle\beta^{-2}\rangle = 1 + \frac{1}{\gamma_s\gamma_e - 1}\,
           \frac{\operatorname{artanh} z}{z}, \qquad
       z = \frac{|\gamma_s - \gamma_e|}{\gamma_s\gamma_e - 1},

   which has no cancellation; :math:`z = 0` is a step of constant
   velocity, :math:`1 + 1/(\gamma^2 - 1) = 1/\beta^2`. The effective
   velocity of the step is :math:`\beta = \langle\beta^{-2}\rangle^{-1/2}`.
   A step that does not radiate has :math:`L = 0` and
   :math:`\langle\beta^{-2}\rangle = 1`.

   The radiating part is cut at the threshold of one index, the largest of
   the medium. At a wavelength with a smaller :math:`n(\lambda)` the end of
   the radiating part, where :math:`\beta n(\lambda) < 1`, is inside
   :math:`L` and adds negative light to :math:`c_0 + c_2/n^2(\lambda)`; the
   coefficients are exact only at the index of the threshold.
4. **Spread of the direction** (:class:`StepSpread`). The chord is the
   integral of the particle direction :math:`\hat d(\ell)` along the step,
   :math:`s\,\hat m = \int_0^t \hat d\, d\ell`, so :math:`s/t` is the mean
   of :math:`\cos\theta` between :math:`\hat d` and the chord: the mean
   resultant :math:`r'` of the directions inside the step about the chord,
   :math:`1 - r' = u = 1 - s/t` exactly. For a Gaussian random walk of the
   direction (small angles, projected angles :math:`\theta_x(\ell),
   \theta_y(\ell)` with independent increments, variance
   :math:`\theta_0^2\,\ell/t` per axis, :math:`\theta_0` the projected rms
   angle at the end of the step, as in the Highland formula of the PDG):
   :math:`1 - \cos\theta \approx \theta^2/2` about the mean direction
   :math:`\bar\theta = \frac1t\int_0^t \theta\, d\ell`, and for a Wiener
   process :math:`W` on [0, 1],
   :math:`E\int_0^1 (W - \bar W)^2 = \tfrac12 - \tfrac13 = \tfrac16`, so

   .. math::
       1 - \frac{s}{t} \approx \frac12 \cdot 2 \cdot \frac{\theta_0^2}{6}
           = \frac{\theta_0^2}{6}.

   The light of a step is not spread with this geometric :math:`u`: an
   empirical factor :math:`g(u) < 1` gives the spread

   .. math::
       1 - r' = g(u)\, u, \qquad u = 1 - s/t, \qquad
       g(u) = b + a\, \mathrm{clip}\!\left(\frac{\log_{10}(u/u_0)}{D}, 0, 1\right),

   (:class:`StepSpread`), and the step direction is a von Mises-Fisher
   distribution (R. A. Fisher, Proc. R. Soc. Lond. A 217 (1953) 295) of
   mean resultant :math:`r'` about the chord, :math:`\kappa` from
   :func:`lighthit.vmf.kappa_of_spread`.

The step light of the C++ light sink of lighthit-g4 (``cpp/light_sink.cpp``,
``step_light`` and ``step_spread``) is the same formula; see
:func:`step_light` for the test that keeps them equal.

The band form (:class:`SourceContract`, :func:`cherenkov_yield_per_m`,
:func:`load_event`, :class:`LightElements`) counts the photons of one
wavelength band at one phase index; it reads a stored event with the same
steps and the same light.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .constants import C_VACUUM_M_PER_NS, FINE_STRUCTURE
from .hdf5_minimal import read_dataset
from .vmf import kappa_of_spread

__all__ = ["REFERENCE_PHASE_INDEX", "G4Steps", "StepLight", "StepSpread", "STEP_SPREAD",
           "steps_of_rows", "lorentz_factor", "radiating_fraction", "mean_inverse_beta2",
           "step_light",
           "SourceContract", "LightElements", "cherenkov_yield_per_m", "load_event"]

#: Default reference phase index :math:`n_{ref}` of the sources, the value of
#: the first version. It sets only the frozen cone and the threshold of the
#: Geant4 steps; the spectral routes take the cone of :math:`n(\lambda)` and
#: pass the largest phase index of their medium as the threshold
#: (docs/sources-and-models.md, "Reading Geant4 steps").
REFERENCE_PHASE_INDEX = 1.35

#: Smallest value of :math:`1 - \beta^2` in :func:`lorentz_factor`: a step
#: stored with :math:`\beta = 1` gets :math:`\gamma = 10^{150}` in place of
#: an infinity.
SMALLEST_ONE_MINUS_BETA2 = 1e-300


# ---------------------------------------------------------------------------
# 1. Steps
# ---------------------------------------------------------------------------

#: Columns a table of Geant4 rows must have.
ROW_COLUMNS = ("uid", "x_m", "y_m", "z_m", "t_ns", "beta", "step_length_m")


@dataclass(frozen=True)
class G4Steps:
    """The steps of a table of Geant4 rows (step 1 of the method).

    Attributes
    ----------
    end_row : (N,) int array
        Row of the vertex that ends the step; the step starts at ``end_row - 1``.
    start_m : (N, 3) array
        Start vertex, m.
    chord_m : (N, 3) array
        Chord from the start to the end vertex, m.
    chord_length_m : (N,) array
        :math:`s`, m.
    true_path_m : (N,) array
        :math:`t`, the ``step_length_m`` of the end row, m.
    beta_before, beta_after : (N,) arrays
        :math:`\\beta` at the start and at the end vertex.
    start_ns, end_ns : (N,) arrays
        Times of the two vertices, ns.
    uid : (N,) int array
        Particle of the step.
    """
    end_row: np.ndarray
    start_m: np.ndarray
    chord_m: np.ndarray
    chord_length_m: np.ndarray
    true_path_m: np.ndarray
    beta_before: np.ndarray
    beta_after: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    uid: np.ndarray

    def __len__(self) -> int:
        """Number of steps."""
        return len(self.end_row)


def steps_of_rows(rows: np.ndarray, *, max_steps: int | None = None) -> G4Steps:
    """The steps of Geant4 rows: pairs of consecutive rows of one particle.

    Parameters
    ----------
    rows : structured array
        Rows of ``event_<n>/tracks`` of a lighthit-g4 file or ``Event.tracks``,
        with the columns :data:`ROW_COLUMNS`, ordered by particle and then
        along it.
    max_steps : int, optional
        Keep only the first steps.

    Returns
    -------
    G4Steps

    Example
    -------
    Three rows of one particle make two steps:

    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS])
    >>> rows["z_m"] = [0.0, 0.5, 0.75]
    >>> steps = steps_of_rows(rows)
    >>> len(steps), steps.chord_length_m.tolist()
    (2, [0.5, 0.25])
    """
    names = set(rows.dtype.names or ())
    if not set(ROW_COLUMNS).issubset(names):
        raise ValueError(f"G4 tracks must carry {sorted(ROW_COLUMNS)}")

    # a row ends a step when the row before it belongs to the same particle
    uid = np.asarray(rows["uid"], np.int64)
    end_row = np.flatnonzero(np.r_[False, uid[1:] == uid[:-1]])
    if max_steps is not None:
        end_row = end_row[:int(max_steps)]
    start_row = end_row - 1

    position_m = np.column_stack((rows["x_m"], rows["y_m"], rows["z_m"])).astype(float)
    start_m = position_m[start_row]
    chord_m = position_m[end_row] - start_m
    beta = np.asarray(rows["beta"], float)
    time_ns = np.asarray(rows["t_ns"], float)
    return G4Steps(
        end_row=end_row,
        start_m=start_m,
        chord_m=chord_m,
        chord_length_m=np.linalg.norm(chord_m, axis=1),
        true_path_m=np.asarray(rows["step_length_m"], float)[end_row],
        beta_before=beta[start_row],
        beta_after=beta[end_row],
        start_ns=time_ns[start_row],
        end_ns=time_ns[end_row],
        uid=uid[end_row],
    )


# ---------------------------------------------------------------------------
# 2-3. Radiating part and light of a step
# ---------------------------------------------------------------------------

def lorentz_factor(beta: np.ndarray) -> np.ndarray:
    r"""Lorentz factor :math:`\gamma = 1/\sqrt{(1 - \beta)(1 + \beta)}`.

    The product :math:`(1 - \beta)(1 + \beta)` keeps the digits of
    :math:`1 - \beta^2` near :math:`\beta = 1`; it is bounded below by
    :data:`SMALLEST_ONE_MINUS_BETA2`.

    Parameters
    ----------
    beta : array
        Velocity v/c, in (0, 1].

    Returns
    -------
    array
        :math:`\gamma`, the shape of ``beta``.

    Example
    -------
    >>> lorentz_factor(np.array([0.6, 1.0])).tolist()
    [1.25, 1e+150]
    """
    beta = np.asarray(beta, float)
    return 1.0 / np.sqrt(np.maximum((1.0 - beta) * (1.0 + beta), SMALLEST_ONE_MINUS_BETA2))


def radiating_fraction(gamma_before: np.ndarray, gamma_after: np.ndarray,
                       gamma_threshold: float) -> np.ndarray:
    r"""Share :math:`f` of the true path on which a step radiates.

    With :math:`\gamma(\ell) = \gamma_0 + (\gamma_1 - \gamma_0)\,\ell/t`
    linear in the true path (step 2 of the method), :math:`f` is the
    length of :math:`\{\ell \in [0, t] : \gamma(\ell) > \gamma_{th}\}`
    over :math:`t`. With :math:`\gamma_> = \max(\gamma_0, \gamma_1)` and
    :math:`\gamma_< = \min(\gamma_0, \gamma_1)`:

    .. math::
        f = 0 \ (\gamma_> \le \gamma_{th}), \qquad
        f = 1 \ (\gamma_< \ge \gamma_{th}), \qquad
        f = \frac{\gamma_> - \gamma_{th}}{\gamma_> - \gamma_<} \ \text{otherwise}.

    Derivation: for :math:`\gamma_0 \ne \gamma_1` the path crosses the
    threshold at :math:`\ell^*/t = (\gamma_{th} - \gamma_0)/(\gamma_1 -
    \gamma_0)`. A slowing step radiates on :math:`[0, \ell^*]`, so
    :math:`f = (\gamma_0 - \gamma_{th})/(\gamma_0 - \gamma_1)`; a rising
    step radiates on :math:`[\ell^*, t]`, so :math:`f = (\gamma_1 -
    \gamma_{th})/(\gamma_1 - \gamma_0)`. Both are the formula above.

    At equality the condition is strict, :math:`\gamma > \gamma_{th}`: a
    step that reaches the threshold only at one end takes the share of the
    rest of the path (1 if the other end is above, 0 if not), and a step
    with :math:`\gamma_0 = \gamma_1 = \gamma_{th}` radiates nothing.

    Parameters
    ----------
    gamma_before, gamma_after : arrays
        :math:`\gamma_0, \gamma_1` at the two vertices.
    gamma_threshold : float
        :math:`\gamma_{th} = 1/\sqrt{1 - 1/n^2}`.

    Returns
    -------
    array
        :math:`f` in [0, 1].

    Example
    -------
    A particle slowing from :math:`\gamma = 3` to 1 crosses
    :math:`\gamma_{th} = 2` half way, as one rising from 1.5 to 2.5; a step
    at :math:`\gamma = \gamma_{th}` throughout radiates nothing:

    >>> radiating_fraction(np.array([3.0, 3.0, 1.5, 1.5, 2.0]), np.array([1.0, 2.5, 1.2, 2.5, 2.0]),
    ...                    2.0).tolist()
    [0.5, 1.0, 0.0, 0.5, 0.0]
    """
    high = np.maximum(gamma_before, gamma_after)
    low = np.minimum(gamma_before, gamma_after)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(high <= gamma_threshold, 0.0,
                        np.where(low >= gamma_threshold, 1.0,
                                 (high - gamma_threshold) / (high - low)))


#: Steps of one block of :func:`step_light`; the blocks run on threads. An
#: array of a block takes 0.5 MB, so the dozen of them stays in the cache.
BLOCK_STEPS = 1 << 16


@dataclass(frozen=True)
class StepLight:
    r"""Light of the steps (step 3 of the method).

    Attributes
    ----------
    path_m : array
        Radiating path :math:`L = f t`, m.
    mean_inverse_beta2 : array
        :math:`\langle\beta^{-2}\rangle` over :math:`L`; 1 where :math:`L = 0`.
    """
    path_m: np.ndarray
    mean_inverse_beta2: np.ndarray

    @property
    def beta(self) -> np.ndarray:
        r"""Effective velocity :math:`\langle\beta^{-2}\rangle^{-1/2}`.

        Example
        -------
        >>> StepLight(path_m=np.array([1.0]), mean_inverse_beta2=np.array([1.5625])).beta
        array([0.8])
        """
        return 1.0 / np.sqrt(self.mean_inverse_beta2)


def mean_inverse_beta2(gamma_start: np.ndarray, gamma_end: np.ndarray) -> np.ndarray:
    r"""Mean of :math:`1/\beta^2` over a path on which the Lorentz factor is linear.

    .. math::
        \langle\beta^{-2}\rangle
        = 1 + \frac{1}{\gamma_e - \gamma_s}\int_{\gamma_s}^{\gamma_e}\frac{d\gamma}{\gamma^2 - 1}
        = 1 + \frac{\operatorname{artanh}(1/\gamma_s) - \operatorname{artanh}(1/\gamma_e)}{\gamma_e - \gamma_s}
        = 1 + \frac{1}{\gamma_s\gamma_e - 1}\,\frac{\operatorname{artanh} z}{z}, \qquad
        z = \frac{|\gamma_s - \gamma_e|}{\gamma_s\gamma_e - 1},

    by :math:`\operatorname{artanh}x - \operatorname{artanh}y =
    \operatorname{artanh}\frac{x - y}{1 - xy}`. The value is symmetric in the
    two ends and exact at :math:`\gamma_s = \gamma_e`, where
    :math:`\operatorname{artanh}z/z = 1`.

    Parameters
    ----------
    gamma_start, gamma_end : arrays
        Lorentz factors at the ends of the path, above 1.

    Returns
    -------
    array
        :math:`\langle\beta^{-2}\rangle`.

    Example
    -------
    Constant :math:`\gamma = 2` (:math:`\beta^{-2} = 4/3`), then slowing from 3 to 2,
    :math:`1 + \frac12\ln\frac32`:

    >>> mean_inverse_beta2(np.array([2.0, 3.0]), np.array([2.0, 2.0])).round(12).tolist()
    [1.333333333333, 1.202732554054]
    """
    product = gamma_start * gamma_end - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.abs(gamma_start - gamma_end) / product
        return 1.0 + np.where(z > 0, np.arctanh(z) / z, 1.0) / product


def step_light(beta_before: np.ndarray, beta_after: np.ndarray, true_path_m: np.ndarray,
               phase_index: float) -> StepLight:
    r"""Frank-Tamm light of Geant4 steps, integrated along each step.

    Steps 2-3 of the method: the radiating share :math:`f`
    (:func:`radiating_fraction`), the radiating path :math:`L = f t` and the
    mean of :math:`1/\beta^2` over it,

    .. math::
        \langle\beta^{-2}\rangle = 1 + \frac{1}{\gamma_s\gamma_e - 1}\,
            \frac{\operatorname{artanh} z}{z}, \qquad
        z = \frac{|\gamma_s - \gamma_e|}{\gamma_s\gamma_e - 1}

    (:func:`mean_inverse_beta2`). The spectral coefficients of a step are then
    :math:`c_0 = K L` and :math:`c_2 = -c_0\langle\beta^{-2}\rangle`. They
    hold at the index ``phase_index`` of the threshold; at a smaller
    :math:`n(\lambda)` the end of :math:`L` where :math:`\beta n(\lambda) < 1`
    adds negative light.

    Parameters
    ----------
    beta_before, beta_after : arrays
        :math:`\beta` at the start and at the end vertex.
    true_path_m : array
        True path :math:`t` of the step, m.
    phase_index : float
        Phase index :math:`n` of the threshold. Pass the largest index of the
        medium, so that no step that radiates in some band is cut.

    Returns
    -------
    StepLight

    Notes
    -----
    The C++ light sink of lighthit-g4 computes the same light
    (``cpp/light_sink.cpp``, ``step_light``) on slowing and flat steps; it
    takes every step as slowing, which the steps of Geant4 are: the charged
    particle loses energy along a step, and :math:`\beta` rises in none of
    the 317309 steps of three Geant4 events (e- 10 and 100 GeV, mu- 300
    GeV, :func:`steps_of_rows`, 2026-12-13). The test that keeps both equal is
    ``tests/test_light.py::test_geant4_steps_into_the_sink_equal_lighthit_on_the_written_tracks``
    of lighthit-g4: the sink filled during a Geant4 run against
    :func:`lighthit.streamed.stream_elements` on the steps
    :meth:`lighthit.sources.G4Shower.from_hdf5` reads from the written
    tracks (cell sums of :math:`c_0, c_2`, charges and bins, relative
    tolerance 1e-10).

    Example
    -------
    A step from beta 0.95 to 0.85 radiates along all of it; one from 0.80 to
    0.60 stops radiating part way (n = 1.35, threshold beta 0.741); one
    starting at 0.73 is below the threshold:

    >>> light = step_light(beta_before=np.array([0.95, 0.80, 0.73]),
    ...                    beta_after=np.array([0.85, 0.60, 0.70]),
    ...                    true_path_m=np.array([0.002, 0.001, 0.001]), phase_index=1.35)
    >>> light.path_m
    array([0.002     , 0.00042746, 0.        ])
    >>> light.mean_inverse_beta2
    array([1.20137687, 1.67853547, 1.        ])
    """
    from .prompt import thread_count
    true_path_m = np.asarray(true_path_m, float)
    beta_before, beta_after = np.asarray(beta_before, float), np.asarray(beta_after, float)
    if true_path_m.ndim != 1 or len(true_path_m) <= BLOCK_STEPS:
        return _step_light(beta_before, beta_after, true_path_m, float(phase_index))
    blocks = [slice(start, start + BLOCK_STEPS) for start in range(0, len(true_path_m), BLOCK_STEPS)]
    with ThreadPoolExecutor(thread_count()) as pool:
        parts = list(pool.map(lambda block: _step_light(beta_before[block], beta_after[block], true_path_m[block],
                                                        float(phase_index)), blocks))
    return StepLight(path_m=np.concatenate([part.path_m for part in parts]),
                     mean_inverse_beta2=np.concatenate([part.mean_inverse_beta2 for part in parts]))


def _step_light(beta_before, beta_after, true_path_m, n):
    """Steps 2-3 for one block of steps (:func:`step_light`)."""
    gamma_before = lorentz_factor(beta_before)
    gamma_after = lorentz_factor(beta_after)
    gamma_threshold = 1.0 / np.sqrt(1.0 - 1.0 / (n * n))

    # 2. radiating share f: from the faster end gamma_s down to gamma_e, the slower end or the threshold
    fraction = radiating_fraction(gamma_before, gamma_after, gamma_threshold)
    gamma_start = np.maximum(gamma_before, gamma_after)
    gamma_end = np.maximum(np.minimum(gamma_before, gamma_after), gamma_threshold)

    # 3. the light of the radiating part
    path_m = true_path_m * fraction
    return StepLight(path_m=path_m,
                     mean_inverse_beta2=np.where(path_m > 0, mean_inverse_beta2(gamma_start, gamma_end), 1.0))


# ---------------------------------------------------------------------------
# 4. Spread of the direction inside a step
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepSpread:
    r"""Spread of the particle direction inside Geant4 steps (step 4 of the method).

    The spread of a step with chord :math:`s` and true path :math:`t` is

    .. math::
        1 - r' = g(u)\, u, \qquad u = 1 - s/t, \qquad
        g(u) = \mathrm{base} + \mathrm{slope}\cdot
            \mathrm{clip}\!\left(\frac{\log_{10}(u/\mathrm{onset})}{\mathrm{decades}}, 0, 1\right).

    :math:`g = 1` would spread the light of a step as the directions of the
    particle about the chord (:math:`1 - r' = 1 - s/t`, module docstring,
    step 4). :math:`g` is an empirical fit to Geant4: the factor per bin of
    :math:`u` that makes the light of default steps, spread by this vMF,
    closest to that of steps limited to 0.02 mm (half the L1 distance of the
    light-normalised histograms of the photon cosine to the primary), for
    electrons of 0.5-100 MeV and e- showers of 1 and 10 GeV in water. One
    command simulates, fits and compares (4 minutes on 20 cores)::

        python scripts/msc_step_spread.py --output OUT --workers 20

    It finds 0.70, 1.13, 0.18, 0.28, 0.63, 0.65, 0.65 in the bins of
    :math:`u` with the edges 0, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 1. The
    first bins hold nearly straight steps, whose light hardly depends on
    :math:`g`. The sum of the distances is 0.2805 with these bins, 0.2843
    with the four numbers below and 0.2834 with the best four of a search
    (0.336, 0.306, 0.0075, 0.44), so they are a smooth form of the bins at
    the minimum. For the showers of 1 and 10 GeV the distance falls from
    2.4 and 2.0 % with the chords to 0.9 and 0.7 % with
    this spread. The lighthit-g4 light sink receives the same four numbers
    in its plan (:class:`lighthit.streamed.StreamPlan`).

    Attributes
    ----------
    base : float
        :math:`g` for :math:`u` below ``onset``.
    slope : float
        Rise of :math:`g` over ``decades`` decades of :math:`u` above ``onset``.
    onset : float
        :math:`u` where :math:`g` starts to rise.
    decades : float
        Decades of :math:`u` over which :math:`g` rises by ``slope``.
    """
    base: float = 0.4
    slope: float = 0.25
    onset: float = 0.0055
    decades: float = 1.0

    def __call__(self, chord_over_path: np.ndarray) -> np.ndarray:
        r"""Spread :math:`1 - r' = g(u)\, u` of every step.

        Parameters
        ----------
        chord_over_path : array
            :math:`s/t`; values above 1 count as 1.

        Returns
        -------
        array
            :math:`1 - r'`, 0 for a straight step.

        Example
        -------
        A straight step, one below the onset (:math:`g = 0.4`) and one a
        decade above it (:math:`g = 0.65`):

        >>> STEP_SPREAD(np.array([1.0, 0.999, 0.9]))
        array([0.    , 0.0004, 0.065 ])
        """
        u = np.clip(1.0 - np.asarray(chord_over_path, float), 0.0, 1.0)
        with np.errstate(divide="ignore"):
            rise = np.clip(np.log10(u / self.onset) / self.decades, 0.0, 1.0)
        return (self.base + self.slope * rise) * u

    def kappa(self, chord_over_path: np.ndarray) -> np.ndarray:
        r"""Concentration :math:`\kappa` of the vMF spread of every step.

        Parameters
        ----------
        chord_over_path : array
            :math:`s/t`.

        Returns
        -------
        array
            :math:`\kappa` with :math:`1 - r'(\kappa)` equal to the spread;
            ``inf`` for a straight step.

        Example
        -------
        >>> STEP_SPREAD.kappa(np.array([1.0, 0.999, 0.9])).round(4).tolist()
        [inf, 2500.0, 15.3846]
        """
        return kappa_of_spread(self(chord_over_path))


#: The spread of every Geant4 step of LightHit.
STEP_SPREAD = StepSpread()


# ---------------------------------------------------------------------------
# The band form: photons of one band at one phase index
# ---------------------------------------------------------------------------

def cherenkov_yield_per_m(beta: np.ndarray, phase_index: float, wavelength_low_nm: float,
                          wavelength_high_nm: float, charge_squared: float = 1.0) -> np.ndarray:
    r"""Frank-Tamm photons per metre of path in one wavelength band.

    For a constant phase index over the band,

    .. math::
        \frac{dN}{d\ell} = 2\pi\alpha z^2
            \left(1 - \frac{1}{\beta^2 n^2}\right)
            \left(\frac{1}{\lambda_{lo}} - \frac{1}{\lambda_{hi}}\right),

    with :math:`\lambda` in m; zero below the threshold :math:`\beta n \le 1`.

    Parameters
    ----------
    beta : array
        Velocity v/c.
    phase_index : float
        Phase index :math:`n`.
    wavelength_low_nm, wavelength_high_nm : float
        The band, nm, low < high.
    charge_squared : float
        :math:`z^2` of the particle.

    Returns
    -------
    array
        Photons per metre, the shape of ``beta``.

    Example
    -------
    >>> float(cherenkov_yield_per_m(1.0, 1.35, wavelength_low_nm=400.0, wavelength_high_nm=500.0))
    10346.264381562287
    """
    beta = np.asarray(beta, float)
    inverse_band_m = 1.0 / (wavelength_low_nm * 1e-9) - 1.0 / (wavelength_high_nm * 1e-9)
    if inverse_band_m <= 0:
        raise ValueError("The wavelength band must be given as (low, high) in nm")
    # sin^2 theta_c = 1 - 1/(beta n)^2; below the threshold the result is 0
    with np.errstate(divide="ignore"):
        sine_squared = 1.0 - 1.0 / (beta * phase_index) ** 2
    return np.where(beta * phase_index > 1.0,
                    2 * np.pi * FINE_STRUCTURE * charge_squared * sine_squared * inverse_band_m,
                    0.0)


@dataclass(frozen=True)
class SourceContract:
    """The band and the phase index with which :func:`load_event` counts photons.

    Attributes
    ----------
    phase_index : float
        Phase index :math:`n` of the threshold and the cone;
        :data:`REFERENCE_PHASE_INDEX` by default.
    wavelength_low_nm, wavelength_high_nm : float
        The band, nm. The photon count of another band follows by the factor
        :math:`1/\\lambda_{lo} - 1/\\lambda_{hi}`
        (``test_the_band_scales_the_photon_count_but_not_the_geometry``).
    speed_of_light_m_per_ns : float
        :math:`c`, m/ns.
    """
    phase_index: float = REFERENCE_PHASE_INDEX
    wavelength_low_nm: float = 400.0
    wavelength_high_nm: float = 500.0
    speed_of_light_m_per_ns: float = C_VACUUM_M_PER_NS

    def as_dict(self) -> dict:
        """The contract as a JSON-ready dictionary.

        Returns
        -------
        dict
            The fields and, in words, how the photons are counted.

        Example
        -------
        >>> SourceContract().as_dict()["emission_line"]
        'chord between the two stored vertices'
        """
        return {"phase_index": self.phase_index,
                "wavelength_low_nm": self.wavelength_low_nm,
                "wavelength_high_nm": self.wavelength_high_nm,
                "yield_definition": "Frank-Tamm over the stated band along the radiating "
                                    "part of the stored true path (gamma linear in the path)",
                "emission_line": "chord between the two stored vertices",
                "beta": "effective beta of the step, <1/beta^2>^(-1/2) over its radiating part",
                "time": "linear along the chord between the two stored times"}


@dataclass(frozen=True)
class LightElements:
    r"""Straight radiating elements with one photon count each.

    This is one field of :class:`lighthit.sources.SpectralLightElements`
    (:meth:`~lighthit.sources.SpectralLightElements.field`, what the
    transport takes) and what :func:`load_event` reads. The photons of an
    element are spread uniformly along its chord and emitted on the cone
    :math:`\cos\theta_c = 1/(\beta n)`.

    Attributes
    ----------
    start_m, direction : (N, 3) arrays
        Start and unit direction of the chord.
    length_m : (N,) array
        Chord length, m.
    photons : (N,) array
        Photons of the element.
    cone_cosine : (N,) array
        :math:`1/(\beta n)`.
    start_ns, end_ns : (N,) arrays
        Emission times at the two ends of the chord, ns.
    row_index, uid : (N,) int arrays
        Row of the stored data and particle of every element.
    contract : SourceContract
        How the photons were counted.
    provenance : dict
        Origin of the elements.
    """
    start_m: np.ndarray
    direction: np.ndarray
    length_m: np.ndarray
    photons: np.ndarray
    cone_cosine: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    row_index: np.ndarray
    uid: np.ndarray
    contract: SourceContract
    provenance: dict

    def __len__(self) -> int:
        """Number of elements."""
        return len(self.length_m)

    @property
    def midpoints_m(self) -> np.ndarray:
        """Midpoint of every chord, ``(N, 3)``, m."""
        return self.start_m + 0.5 * self.length_m[:, None] * self.direction

    def midpoint_time_ns(self) -> np.ndarray:
        """Emission time at the midpoint of every chord, ``(N,)``, ns."""
        return 0.5 * (np.asarray(self.start_ns, float) + np.asarray(self.end_ns, float))

    @property
    def centroid_m(self) -> np.ndarray:
        r"""Photon-weighted centroid :math:`\sum_i N_i \mathbf{x}_i / \sum_i N_i`, m."""
        weight = self.photons / self.photons.sum()
        return (weight[:, None] * self.midpoints_m).sum(axis=0)

    @property
    def extent_m(self) -> float:
        """Largest distance from the centroid to an end of a chord, m."""
        ends = np.concatenate([self.start_m,
                               self.start_m + self.length_m[:, None] * self.direction])
        return float(np.max(np.linalg.norm(ends - self.centroid_m, axis=1)))

    def summary(self) -> dict:
        """Count, photons, centroid, extent, time span, chords and cones as plain values.

        Returns
        -------
        dict
            The numbers and the provenance.
        """
        return {"elements": len(self), "photons": float(self.photons.sum()),
                "centroid_m": self.centroid_m.tolist(),
                "extent_m": self.extent_m,
                "time_span_ns": [float(self.start_ns.min()), float(self.end_ns.max())],
                "chord_length_m": {"total": float(self.length_m.sum()),
                                   "median": float(np.median(self.length_m)),
                                   "max": float(self.length_m.max())},
                "cone_cosine": {"min": float(self.cone_cosine.min()),
                                "max": float(self.cone_cosine.max())},
                **self.provenance}


def load_event(path: str | Path, event: int = 5, contract: SourceContract = SourceContract(), *,
               max_elements: int | None = None) -> LightElements:
    r"""Photons of one band of the steps of a stored event.

    The steps are those of :func:`steps_of_rows` (a step joins two
    consecutive rows of one ``uid``), their light that of :func:`step_light`
    at ``contract.phase_index``: :math:`N = (dN/d\ell)(\beta)\, L` with
    :math:`\beta = \langle\beta^{-2}\rangle^{-1/2}`
    (:func:`cherenkov_yield_per_m`). Steps with a zero chord or no photons
    are dropped, and the number dropped is in the provenance.

    Parameters
    ----------
    path : str or Path
        HDF5 file of lighthit-g4.
    event : int
        Event number; the dataset is ``event_<event>/tracks``. Event 5 is the
        100 GeV electron.
    contract : SourceContract
        The band and the phase index.
    max_elements : int, optional
        Read only the first steps.

    Returns
    -------
    LightElements

    Example
    -------
    One electron slowing from beta 0.95 to 0.70 (the rows of
    :meth:`lighthit.sources.G4Shower.from_rows`), written as event 5:

    >>> import tempfile, h5py
    >>> rows = np.zeros(3, dtype=[(name, float) for name in ROW_COLUMNS + ("pdgid",)])
    >>> rows["z_m"], rows["beta"] = [0.0, 0.002, 0.003], [0.95, 0.80, 0.70]
    >>> rows["step_length_m"], rows["pdgid"] = [0.0, 0.0021, 0.0012], 11
    >>> with tempfile.TemporaryDirectory() as folder:
    ...     with h5py.File(f"{folder}/event.h5", "w") as file:
    ...         _ = file.create_dataset("event_5/tracks", data=rows)
    ...     light = load_event(f"{folder}/event.h5")
    >>> light.photons.round(2).tolist()
    [15.36, 1.45]
    """
    rows = read_dataset(path, f"event_{int(event)}/tracks")
    if "pdgid" not in set(rows.dtype.names or ()):
        raise ValueError(f"The G4 dataset must carry {sorted(ROW_COLUMNS + ('pdgid',))}")
    steps = steps_of_rows(rows, max_steps=max_elements)
    light = step_light(beta_before=steps.beta_before, beta_after=steps.beta_after,
                       true_path_m=steps.true_path_m, phase_index=contract.phase_index)
    beta = 1.0 / np.sqrt(light.mean_inverse_beta2)
    yield_per_m = cherenkov_yield_per_m(beta, contract.phase_index,
                                        wavelength_low_nm=contract.wavelength_low_nm,
                                        wavelength_high_nm=contract.wavelength_high_nm)
    photons = yield_per_m * light.path_m
    kept = np.flatnonzero((steps.chord_length_m > 0) & (photons > 0))
    length_m = steps.chord_length_m[kept]
    provenance = {"file": str(path), "event": int(event),
                  "rows": int(len(rows)), "steps": int(len(steps)),
                  "steps_below_threshold_or_zero_chord": int(len(steps) - len(kept)),
                  "photons_per_m_median": float(np.median(yield_per_m[kept])),
                  "true_path_over_chord_median":
                      float(np.median(steps.true_path_m[kept] / length_m)),
                  "contract": contract.as_dict()}
    return LightElements(
        start_m=steps.start_m[kept],
        direction=steps.chord_m[kept] / length_m[:, None],
        length_m=length_m,
        photons=photons[kept],
        cone_cosine=1.0 / (beta[kept] * contract.phase_index),
        start_ns=steps.start_ns[kept],
        end_ns=steps.end_ns[kept],
        row_index=steps.end_row[kept].astype(np.int64),
        uid=steps.uid[kept],
        contract=contract,
        provenance=provenance,
    )
