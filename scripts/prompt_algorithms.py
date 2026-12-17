r"""Order 1 of small sources: the segment and the grouped algorithm against the adaptive reference.

Why
---
``PromptConfig.element_method="auto"`` takes the segment algorithm up to
256 elements and the grouped one above. This script measures which of the
two gives the order 1 of small Geant4 sources right: electrons of 10, 30,
100, 300 MeV and 1 GeV (tens to about a thousand steps) from lighthit-g4,
started 10 m beside the centre of the first cluster along the direction of
``scripts/prompt_screen.py``, on the Baikal-GVD kernel with the glass
bundle, with the cone frozen at the reference index and with the spectral
cone (up to :data:`SPECTRAL_MAX_GEV`).

Method
------
1. **OMs**: the :data:`NEAREST_OMS` OMs nearest to the source (distance to
   the nearest element, :func:`lighthit.prompt.select_oms`), so that the
   segment algorithm stays under 30 min per run. All OMs of the source are
   below the threshold; the nearest are those with the most light.
2. **Algorithms**: the order 1 of every OM with ``element_method`` =
   ``"segment"``, ``"grouped"`` (the defaults of
   :class:`lighthit.prompt.PromptConfig`, no screen) and ``"grouped"`` with
   the order-1 settings of the shower route
   (``lighthit.shower.api.ShowerConfig().prompt``, no screen) and with
   :data:`FINER_PENCILS`, through
   step 5 of :func:`lighthit.prompt.transport_prompt`
   (:func:`lighthit.prompt_units.frozen_order1`,
   :func:`lighthit.prompt_units.spectral_order1`). The time is that of one
   call after a call on the 10 MeV electron has compiled the kernels.
3. **Reference**: the order-1 light that first enters the glass sphere of
   the OM (radius :math:`R`), per unit of its cross section
   :math:`\pi R^2`, times the area,

   .. math::
       q_{ref} = A_{OM} \sum_i \sum_b N_{ib}\, \frac{1}{L_i}\int_0^{L_i} ds\,
       \frac{1}{2\pi}\int_{-\pi}^{\pi} d\varphi\, N_{1,b}(\hat s_0(s, \varphi)),

   :math:`N_{1,b}` the integral in :math:`\chi` of the module docstring of
   :mod:`lighthit.prompt_reference` with the photon counted where it enters
   the sphere (:func:`glass_integrand`), :math:`N_{ib} = w_b\eta_b (c_0 +
   c_2/n_b^2)/\lambda_b^2` the photons of element :math:`i` on node
   :math:`b` and the cone at the reference index (frozen) or at
   :math:`n_b` (spectral; elements with :math:`\beta n_b \le 1` emit nothing
   on node :math:`b`); the elements are those that step 2 of
   :func:`lighthit.prompt.transport_prompt` keeps. The integrals in
   :math:`\chi` and :math:`\varphi` are adaptive Gauss-Kronrod (7, 15) rules
   compiled with Numba (the Python quadrature of
   :func:`lighthit.prompt_reference.ring_order1_bins` takes seconds per
   element, OM and node), with the panels of :math:`\varphi` graded towards
   the azimuth closest to the OM; the directions into the glass take
   :data:`DISC_COSINES` by :data:`DISC_AZIMUTHS` nodes (:data:`PEAK_REFINEMENT`
   times more in both on a ring that passes close to the OM, where the
   forward peak of the phase function lies on the glass), :math:`s`
   :data:`STEP_NODES` Gauss-Legendre nodes. The reference shares no
   quadrature, table or pencil with either algorithm. Section 0 checks its
   point limit (a glass of :data:`POINT_RADIUS_M`) against
   :func:`lighthit.prompt_reference.ring_order1_bins`, prints what the glass
   changes, and halves and doubles each setting. Every reference counts the
   intervals that its adaptive rules accept unconverged (an interval that
   float64 cannot split, a full stack).
4. **Columns**: ``bias`` the relative difference of the summed order 1 of
   the OMs, ``L1`` the charge-weighted L1
   :math:`\sum_j |q_j - q_{ref,j}| / \sum_j q_{ref,j}`, ``max OM`` the
   largest :math:`|q_j/q_{ref,j} - 1|` over the OMs and its distance, ``s``
   the time of the call; then grouped against segment.

Usage (``--sections 0`` runs the reference check alone)::

    LIGHTHIT_DATA=... PYTHONPATH=src:<lighthit-g4>/src:<lighthit-g4>/.work/pydeps \\
        python scripts/prompt_algorithms.py [--sections 01]

Output
------
Section 0, 2026-12-12, ``--sections 0`` with ``NUMBA_NUM_THREADS=4``::

    0. Reference (10 MeV electron, frozen cone)
    ring of a point element, glass of 1e-06 m, against prompt_reference.ring_order1_bins
    element  OM  node  compiled ring  prompt_reference  ratio - 1
          0   124     0  7.950966e-17  7.950964e-17  +2.3e-07
          7   125    15  5.594847e-08  5.594846e-08  +5.0e-08
         14   273    31  8.585056e-12  8.585054e-12  +1.3e-07
    defaults: 8.135743e-04 pe, 0 unconverged intervals
    glass of 1e-06 m against the defaults: sum -2.5e-02, largest OM 5.1e-02, 0 unconverged
    3 nodes along the steps against the defaults: sum +4.2e-06, largest OM 4.8e-06, 0 unconverged
    6 cosines, 12 azimuths of the glass against the defaults: sum +2.5e-05, largest OM 1.0e-03, 0 unconverged
    PEAK_REFINEMENT 2 against the defaults: sum -1.9e-04, largest OM 7.0e-03, 0 unconverged
    PEAK_REFINEMENT 8 against the defaults: sum +2.8e-05, largest OM 1.0e-03, 0 unconverged
    PEAK_CAP_RATIO 1 against the defaults: sum -3.8e-07, largest OM 2.5e-05, 0 unconverged
    PEAK_CAP_RATIO 4 against the defaults: sum +3.2e-05, largest OM 3.6e-05, 0 unconverged
    PANEL_RATIO 2 against the defaults: sum +4.7e-09, largest OM 1.6e-07, 0 unconverged
    PANEL_RATIO 8 against the defaults: sum +5.0e-09, largest OM 1.7e-07, 0 unconverged
    RELATIVE_TOLERANCE 5e-06 against the defaults: sum +4.8e-09, largest OM 1.7e-07, 0 unconverged
    RELATIVE_TOLERANCE 2e-05 against the defaults: sum -6.2e-10, largest OM 2.1e-08, 0 unconverged

Section 1, 2026-12-12, 14 threads on a machine shared with other runs (the
times of the algorithms are those of one call under that load), with the
first version of the reference (first panels in :math:`\varphi` from
:math:`\Delta_0/(\sin\theta_c\sin\theta_{OM})`, no count of unconverged
intervals); on the 10 MeV electron both versions give 8.1357e-04 pe, the
precision the first one printed, and section 0 shows the panels change the
sum by less than 1e-8::

    1. Algorithms
    10 MeV, frozen cone: 15 steps, 20 OMs at 10.0-58.7 m, reference 8.1357e-04 pe in 48.1 s
      segment                bias +1.29e-03  L1 1.29e-03  max OM 7.90e-03 at 58.7 m      7.81 s
      grouped                bias -7.29e-03  L1 1.81e-02  max OM 3.08e-01 at 47.7 m      0.04 s
      grouped, shower route  bias +2.57e-03  L1 1.18e-02  max OM 3.11e-01 at 47.7 m      0.01 s
      grouped, finer pencils bias +2.86e-03  L1 2.98e-03  max OM 1.01e-01 at 51.9 m      0.01 s
      grouped/segment - 1: sum -8.57e-03, L1 1.93e-02, max OM 3.07e-01
    30 MeV, frozen cone: 41 steps, 20 OMs at 10.0-58.7 m, reference 3.0104e-03 pe in 53.9 s
      segment                bias +1.57e-03  L1 1.57e-03  max OM 1.02e-02 at 58.7 m     17.40 s
      grouped                bias -2.13e-02  L1 2.13e-02  max OM 1.38e-01 at 47.4 m      0.03 s
      grouped, shower route  bias -1.59e-02  L1 1.77e-02  max OM 1.36e-01 at 47.4 m      0.01 s
      grouped, finer pencils bias -1.79e-03  L1 1.95e-03  max OM 1.61e-02 at 34.9 m      0.03 s
      grouped/segment - 1: sum -2.28e-02, L1 2.28e-02, max OM 1.40e-01
    100 MeV, frozen cone: 105 steps, 20 OMs at 10.0-58.6 m, reference 1.8477e-02 pe in 70.5 s
      segment                bias +1.53e-03  L1 1.53e-03  max OM 9.52e-03 at 55.1 m     39.63 s
      grouped                bias -1.26e-02  L1 1.76e-02  max OM 8.28e-02 at 27.6 m      0.06 s
      grouped, shower route  bias -7.63e-03  L1 2.06e-02  max OM 7.84e-02 at 27.6 m      0.01 s
      grouped, finer pencils bias +8.06e-04  L1 8.39e-04  max OM 9.02e-03 at 52.7 m      0.02 s
      grouped/segment - 1: sum -1.41e-02, L1 1.68e-02, max OM 8.43e-02
    300 MeV, frozen cone: 284 steps, 20 OMs at 9.9-58.2 m, reference 1.0550e-01 pe in 200.1 s
      segment                bias +2.09e-03  L1 2.09e-03  max OM 6.90e-03 at 52.4 m    110.69 s
      grouped                bias -5.91e-03  L1 5.91e-03  max OM 2.33e-01 at 57.3 m      0.08 s
      grouped, shower route  bias -7.64e-04  L1 2.97e-03  max OM 2.32e-01 at 57.3 m      0.02 s
      grouped, finer pencils bias -2.13e-03  L1 2.50e-03  max OM 1.11e-02 at 58.2 m      0.06 s
      grouped/segment - 1: sum -7.98e-03, L1 7.98e-03, max OM 2.36e-01
    1000 MeV, frozen cone: 1031 steps, 20 OMs at 10.0-57.7 m, reference 1.6918e-01 pe in 620.4 s
      segment                bias +1.77e-03  L1 1.77e-03  max OM 3.88e-03 at 10.0 m    390.66 s
      grouped                bias +4.36e-03  L1 7.46e-03  max OM 1.90e-01 at 34.9 m      0.05 s
      grouped, shower route  bias +1.56e-02  L1 1.57e-02  max OM 1.87e-01 at 34.9 m      0.03 s
      grouped, finer pencils bias -1.85e-03  L1 1.93e-03  max OM 2.49e-02 at 57.3 m      0.14 s
      grouped/segment - 1: sum +2.58e-03, L1 8.43e-03, max OM 1.92e-01
    10 MeV, spectral cone: 15 steps, 20 OMs at 10.0-58.7 m, reference 7.2195e-04 pe in 236.9 s
      segment                bias +1.31e-03  L1 1.31e-03  max OM 8.45e-03 at 58.6 m      6.17 s
      grouped                bias -2.52e-03  L1 1.12e-02  max OM 3.44e-01 at 52.4 m      0.21 s
      grouped, shower route  bias +1.90e-03  L1 7.26e-03  max OM 1.31e-01 at 52.4 m      0.03 s
      grouped, finer pencils bias -3.17e-04  L1 4.50e-04  max OM 2.50e-02 at 52.4 m      0.23 s
      grouped/segment - 1: sum -3.82e-03, L1 1.23e-02, max OM 3.41e-01
    30 MeV, spectral cone: 41 steps, 20 OMs at 10.0-58.7 m, reference 3.3151e-03 pe in 599.5 s
      segment                bias +1.68e-03  L1 1.68e-03  max OM 1.01e-02 at 58.7 m     18.12 s
      grouped                bias -2.23e-02  L1 2.73e-02  max OM 4.82e-02 at 47.4 m      0.31 s
      grouped, shower route  bias -2.21e-02  L1 2.40e-02  max OM 1.09e-01 at 47.4 m      0.03 s
      grouped, finer pencils bias -1.62e-03  L1 1.81e-03  max OM 1.64e-02 at 34.9 m      0.39 s
      grouped/segment - 1: sum -2.39e-02, L1 2.78e-02, max OM 4.99e-02
    100 MeV, spectral cone: 105 steps, 20 OMs at 9.9-58.6 m, reference 1.6992e-02 pe in 670.2 s
      segment                bias +1.50e-03  L1 1.50e-03  max OM 9.50e-03 at 55.1 m     40.14 s
      grouped                bias -9.60e-03  L1 1.09e-02  max OM 2.77e-01 at 52.7 m      0.56 s
      grouped, shower route  bias -1.45e-03  L1 4.14e-03  max OM 7.56e-02 at 52.4 m      0.06 s
      grouped, finer pencils bias -4.87e-04  L1 5.25e-04  max OM 7.00e-03 at 55.1 m      0.83 s
      grouped/segment - 1: sum -1.11e-02, L1 1.23e-02, max OM 2.74e-01
    300 MeV, spectral cone: 284 steps, 20 OMs at 9.9-58.2 m, reference 1.1025e-01 pe in 1931.1 s
      segment                bias +1.66e-03  L1 1.66e-03  max OM 6.92e-03 at 52.4 m    118.69 s
      grouped                bias +1.57e-02  L1 1.61e-02  max OM 1.33e-01 at 46.7 m      1.25 s
      grouped, shower route  bias -1.64e-03  L1 1.73e-03  max OM 4.31e-02 at 57.3 m      0.12 s
      grouped, finer pencils bias -3.20e-03  L1 3.25e-03  max OM 7.56e-03 at 52.4 m      2.34 s
      grouped/segment - 1: sum +1.40e-02, L1 1.47e-02, max OM 1.30e-01
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from numba import njit, prange

import lighthit as lh
from lighthit import prompt
from lighthit.geometry import identifier
from lighthit.prompt import PromptConfig
from lighthit.prompt_units import frozen_order1, spectral_order1
from lighthit.shower import ShowerTransport
from lighthit.shower.api import ShowerConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_screen import CONFIG_SEED, DIRECTION, OFFSET_M, route_kernel  # noqa: E402

#: The electrons: energy (GeV) and the seed of the Geant4 run.
ELECTRONS = ((0.01, 11), (0.03, 12), (0.1, 13), (0.3, 14), (1.0, 15))
#: Largest energy with the spectral cone, GeV. The spectral reference of
#: the 300 MeV electron (284 steps) took 1931 s; the 1 GeV electron has
#: 1031 steps, 3.6 times as many, and would take about 2 h.
SPECTRAL_MAX_GEV = 0.3
#: Pencils of the grouped algorithm four times finer in cell, pixel and
#: ring than the defaults of :class:`lighthit.prompt.PromptConfig` (step 2).
FINER_PENCILS = dict(cell_m=0.125, pixel_face=128, ring_nodes=384)
#: OMs nearest to the source that are computed (step 1).
NEAREST_OMS = 20
#: Gauss-Legendre nodes along a step in the reference (step 3); section 0
#: compares them with three times as many.
STEP_NODES = 1
#: Gauss-Legendre nodes of :math:`\cos\psi` and equal azimuths :math:`\beta`
#: over the glass seen from the scattering point in the reference (step 3);
#: section 0 compares them with twice as many.
DISC_COSINES = 3
DISC_AZIMUTHS = 6
#: The finer rule over the glass for a ring whose closest pencil passes so
#: near the OM that the glass is wider than this many
#: :func:`peak_half_width` of the phase function, with this many times the
#: nodes of :data:`DISC_COSINES` and :data:`DISC_AZIMUTHS`
#: (:func:`ring_order1`); section 0 halves and doubles both.
PEAK_CAP_RATIO = 2.0
PEAK_REFINEMENT = 4
#: Growth of the first panels in :math:`\varphi` away from the closest
#: pencil (:func:`ring_order1`); section 0 halves and doubles it.
PANEL_RATIO = 4.0
#: Glass radius of the point limit in section 0, m.
POINT_RADIUS_M = 1e-6
#: Relative tolerance of every interval of the adaptive rules of the
#: reference (:func:`adaptive_step`); section 0 halves and doubles it.
RELATIVE_TOLERANCE = 1e-5
#: Open intervals of one adaptive rule. The rule splits depth first, so the
#: stack holds the first panels and one interval per level of bisection. A
#: float64 interval is split at most 2098 times (2^1024 to 2^-1074) before
#: its middle equals an end, and the first panels are at most
#: 2 (log_2(pi/w) + 2) <= 2 (log_2(pi r/R) + 2) < 90 for
#: :data:`POINT_RADIUS_M` and r below 1 km; 4096 is the power of two above
#: their sum. A full stack is counted as unconverged (:func:`pencil_order1`).
STACK_SIZE = 4096

# Gauss-Kronrod (7, 15) nodes and weights on [-1, 1] (QUADPACK qk15)
KRONROD_NODES = np.array([0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                          0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                          0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                          0.207784955007898467600689403773245, 0.0])
KRONROD_WEIGHTS = np.array([0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                            0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                            0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                            0.204432940075298892414161999234649, 0.209482141084727828012999174891714])
GAUSS_WEIGHTS = np.array([0.129484966168869693270611432679082, 0.279705391489276667901467771423780,
                          0.381830050505118944950369775488975, 0.417959183673469387755102040816327])


# ---------------------------------------------------------------------------
# The reference (step 3)
# ---------------------------------------------------------------------------

@njit(cache=False)
def acceptance(x: float, alpha: np.ndarray) -> float:
    r""":math:`A(x) = \sum_\ell \alpha_\ell (2\ell + 1) P_\ell(x)/4\pi` by the recurrence of :math:`P_\ell`."""
    previous, current = 1.0, x
    total = alpha[0] / (4 * np.pi)
    if len(alpha) > 1:
        total += alpha[1] * 3 * x / (4 * np.pi)
    for ell in range(2, len(alpha)):
        previous, current = current, ((2 * ell - 1) * x * current - (ell - 1) * previous) / ell
        total += alpha[ell] * (2 * ell + 1) * current / (4 * np.pi)
    return total


@njit(cache=False)
def glass_integrand(chi: float, r_m: float, theta: float, s0: np.ndarray, e_perp: np.ndarray, look: np.ndarray,
                    radius_m: float, disc_t: np.ndarray, disc_w: np.ndarray, azimuths: int, mus: np.ndarray,
                    mut: np.ndarray, g: np.ndarray, alpha: np.ndarray, out: np.ndarray) -> None:
    r"""Order 1 entering the glass per unit :math:`\chi` and per unit of the area :math:`\pi R^2`, per node.

    The photon scatters at :math:`P`, :math:`a = r\sin(\chi - \theta)/\sin\chi`
    from the emission point and :math:`D = r\sin\theta/\sin\chi` from the OM
    centre. The directions :math:`\hat s_1` from :math:`P` that enter the
    sphere make the angle :math:`\psi \le \psi_m = \arcsin(R/D)` with the
    direction :math:`\hat c` to the centre, :math:`d\Omega_1 = d\cos\psi\,
    d\beta`, and the photon enters after
    :math:`\rho_e = D\cos\psi - \sqrt{R^2 - D^2\sin^2\psi}`. With
    :math:`da/D^2 = d\chi/(r\sin\theta)`,

    .. math::
        \frac{dN_1}{d\chi} = \frac{\mu_s}{r\sin\theta}\,
        \frac{2D^2(1 - \cos\psi_m)}{R^2}\,
        \Bigl\langle e^{-\mu_t (a + \rho_e)}\, p(\hat s_0\cdot\hat s_1)\,
        A(\hat s_1\cdot\hat n)\Bigr\rangle_{\cos\psi,\ \beta},

    the mean over :math:`\cos\psi \in [\cos\psi_m, 1]` (Gauss-Legendre nodes
    ``disc_t`` on [0, 1]) and :math:`\beta` (``azimuths`` equal nodes). For
    :math:`R \to 0` it is :func:`lighthit.prompt_reference.pencil_order1_bins`
    (:math:`\hat s_1 = \hat c`, :math:`\rho_e = D`, :math:`2D^2(1 - \cos\psi_m)/R^2 \to 1`).
    """
    sin_chi, cos_chi = np.sin(chi), np.cos(chi)
    first_m = r_m * np.sin(chi - theta) / sin_chi
    distance_m = r_m * np.sin(theta) / sin_chi
    # the direction to the centre and two axes normal to it
    centre = cos_chi * s0 + sin_chi * e_perp
    across = -sin_chi * s0 + cos_chi * e_perp
    normal = np.cross(s0, e_perp)
    for k in range(len(mus)):
        out[k] = 0.0
    sin_edge = min(1.0, radius_m / distance_m)
    # 1 - cos(psi_m) without cancellation
    cap = sin_edge * sin_edge / (1 + np.sqrt(1 - sin_edge * sin_edge))
    scale = 2 * (distance_m / radius_m) ** 2 * cap / (r_m * np.sin(theta) * azimuths)
    for i in range(len(disc_t)):
        cos_psi = 1 - cap * disc_t[i]
        sin_psi = np.sqrt(max(0.0, 1 - cos_psi * cos_psi))
        entry_m = distance_m * cos_psi - np.sqrt(max(0.0, radius_m ** 2 - (distance_m * sin_psi) ** 2))
        for m in range(azimuths):
            beta = 2 * np.pi * (m + 0.5) / azimuths
            s1 = cos_psi * centre + sin_psi * (np.cos(beta) * across + np.sin(beta) * normal)
            cos_scatter = min(1.0, max(-1.0, np.sum(s0 * s1)))
            weight = disc_w[i] * acceptance(np.sum(s1 * look), alpha) * scale
            for k in range(len(mus)):
                phase = (1 - g[k] ** 2) / (4 * np.pi * (1 + g[k] ** 2 - 2 * g[k] * cos_scatter) ** 1.5)
                out[k] += mus[k] * np.exp(-mut[k] * (first_m + entry_m)) * phase * weight


@njit(cache=False)
def peak_half_width(g: float) -> float:
    r"""Angle at which the Henyey-Greenstein phase function has fallen by :math:`2^{3/2}`, rad.

    Near the forward direction :math:`1 + g^2 - 2g\cos\theta \approx
    (1 - g)^2 + g\theta^2`, which doubles at :math:`\theta = (1 - g)/\sqrt g`;
    ``inf`` for :math:`g = 0` (no peak).
    """
    if g <= 0:
        return np.inf
    return (1 - g) / np.sqrt(g)


@njit(cache=False)
def adaptive_step(kron: np.ndarray, gaus: np.ndarray, a: float, b: float, density: float,
                  tolerance: float) -> int:
    r"""Verdict on the interval :math:`[a, b]` of an adaptive (7, 15) rule: 0 accept, 1 split, 2 accept unconverged.

    The interval is accepted when :math:`\sum_k |K_k - G_k|\,h \le`
    ``tolerance`` :math:`(\sum_k |K_k|\,h + \rho (b - a))`, :math:`h = (b - a)/2`
    and :math:`\rho` the mean density of the first interval; it is split
    otherwise, unless its middle is no longer between its ends in float64.
    """
    half = 0.5 * (b - a)
    error = 0.0
    magnitude = 0.0
    for k in range(len(kron)):
        error += abs(kron[k] - gaus[k]) * half
        magnitude += abs(kron[k]) * half
    if error <= tolerance * (magnitude + density * (b - a)):
        return 0
    middle = 0.5 * (a + b)
    if middle <= a or middle >= b:
        return 2
    return 1


@njit(cache=False)
def pencil_order1(position_m: np.ndarray, direction: np.ndarray, receiver_m: np.ndarray, look: np.ndarray,
                  radius_m: float, disc_t: np.ndarray, disc_w: np.ndarray, azimuths: int, mus: np.ndarray,
                  mut: np.ndarray, g: np.ndarray, alpha: np.ndarray, nodes: np.ndarray, kronrod: np.ndarray,
                  gauss: np.ndarray, tolerance: float) -> tuple:
    r"""Order 1 of one pencil entering the glass, per unit area and per node, and its unconverged intervals.

    Adaptive (7, 15) rule in :math:`\chi` (:func:`adaptive_step`). The
    geometry is that of :func:`lighthit.prompt_reference.pencil_geometry`.
    :math:`\chi` runs from :math:`\theta` to :math:`\pi`, or, for a pencil
    that enters the glass (:math:`r\sin\theta < R`, :math:`\theta < \pi/2`),
    to the entry, :math:`\sin\chi = r\sin\theta/R`: a photon that reached the
    glass unscattered is order 0. The first intervals end at
    :math:`\theta` plus :func:`peak_half_width` of the largest :math:`|g|`,
    where the forward peak of the phase function ends.
    """
    count = len(mus)
    d = receiver_m - position_m
    r_m = np.sqrt(np.sum(d * d))
    r_hat = d / r_m
    cosine = np.sum(r_hat * direction)
    perp = r_hat - cosine * direction
    sine = np.sqrt(np.sum(perp * perp))
    total = np.zeros(count)
    unconverged = 0
    if sine == 0.0:
        # the OM on the line of the pencil: a set of measure zero in the ring
        return total, unconverged
    e_perp = perp / sine
    theta = np.arctan2(sine, cosine)
    end = np.pi
    if r_m * sine < radius_m and cosine > 0:
        end = np.arcsin(r_m * sine / radius_m)
    value = np.zeros(count)
    low = np.empty(STACK_SIZE)
    high = np.empty(STACK_SIZE)
    forward = min(end, theta + peak_half_width(np.max(np.abs(g))))
    size = 0
    for a, b in ((theta, forward), (forward, end)):
        if b > a:
            low[size] = a
            high[size] = b
            size += 1
    density = -1.0
    while size:
        size -= 1
        a, b = low[size], high[size]
        middle, half = 0.5 * (a + b), 0.5 * (b - a)
        kron = np.zeros(count)
        gaus = np.zeros(count)
        for j in range(8):
            for sign in (-1.0, 1.0):
                if j == 7 and sign > 0:
                    continue
                glass_integrand(middle + sign * half * nodes[j], r_m, theta, direction, e_perp, look, radius_m,
                                disc_t, disc_w, azimuths, mus, mut, g, alpha, value)
                for k in range(count):
                    kron[k] += kronrod[j] * value[k]
                    if j % 2 == 1:
                        gaus[k] += gauss[j // 2] * value[k]
        if density < 0:
            # the first interval sets the scale of the tolerance
            density = np.sum(np.abs(kron)) * half / (b - a)
        verdict = adaptive_step(kron, gaus, a, b, density, tolerance)
        if verdict == 1 and size + 2 > STACK_SIZE:
            verdict = 2
        if verdict == 1:
            low[size], high[size] = a, middle
            low[size + 1], high[size + 1] = middle, b
            size += 2
        else:
            unconverged += verdict // 2
            for k in range(count):
                total[k] += kron[k] * half
    return total, unconverged


@njit(cache=False)
def ring_order1(position_m: np.ndarray, axis: np.ndarray, cone_cosine: float, receiver_m: np.ndarray,
                look: np.ndarray, radius_m: float, disc_t: np.ndarray, disc_w: np.ndarray,
                disc_count: np.ndarray, azimuths: np.ndarray, mus: np.ndarray, mut: np.ndarray, g: np.ndarray,
                alpha: np.ndarray, nodes: np.ndarray, kronrod: np.ndarray, gauss: np.ndarray, tolerance: float,
                peak_cap_ratio: float, panel_ratio: float) -> tuple:
    r"""Azimuth mean of :math:`N_1` over the ring of a point cone, and its unconverged intervals.

    Adaptive (7, 15) rule in :math:`\varphi`; :math:`\varphi = 0` is the
    pencil closest to the OM. The pencil at :math:`\varphi` makes the angle
    :math:`\Delta` with the direction to the OM,
    :math:`\Delta^2 \approx \Delta_0^2 + \sin\theta_c\sin\theta_{OM}\varphi^2`
    near :math:`\varphi = 0`; the light of the pencil falls off on the scale
    :math:`\sqrt{\Delta_0^2 + (R/r)^2}` (the closest approach or the glass),
    so the peak has the half width
    :math:`w = \sqrt{(\Delta_0^2 + (R/r)^2)/(\sin\theta_c\sin\theta_{OM})}`
    (:math:`\pi` when the OM is on the axis of the cone and the ring is
    uniform). The first panels are :math:`[0, w/k]`, :math:`[w/k, w]`,
    :math:`[w, kw]`, ... on both sides, :math:`k` = ``panel_ratio``.

    The rule over the glass is row 1 of ``disc_t`` (finer) when the glass,
    seen from the nearest point of the closest pencil, is wider than
    ``peak_cap_ratio`` times :func:`peak_half_width`, row 0 otherwise; one
    rule per ring keeps the integrand in :math:`\varphi` and :math:`\chi`
    continuous.
    """
    count = len(mus)
    sine_cone = np.sqrt(max(0.0, 1 - cone_cosine ** 2))
    d = receiver_m - position_m
    distance_m = np.sqrt(np.sum(d * d))
    along = np.sum(d * axis)
    lateral = d - along * axis
    width = np.sqrt(np.sum(lateral * lateral))
    if width > 0:
        e1 = lateral / width
    else:
        helper = np.array([0.0, 0.0, 1.0]) if abs(axis[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        e1 = np.cross(axis, helper)
        e1 = e1 / np.sqrt(np.sum(e1 * e1))
    e2 = np.cross(axis, e1)
    angle_om = np.arctan2(width, along)
    closest = abs(np.arccos(min(1.0, max(-1.0, cone_cosine))) - angle_om)
    spread = sine_cone * np.sin(angle_om)
    peak = np.pi
    if spread > 0:
        peak = min(np.pi, np.sqrt((closest ** 2 + (radius_m / distance_m) ** 2) / spread))
    miss_m = distance_m * np.sin(min(closest, 0.5 * np.pi))
    glass = 0.5 * np.pi if miss_m <= radius_m else np.arcsin(radius_m / miss_m)
    row = 1 if glass > peak_cap_ratio * peak_half_width(np.max(np.abs(g))) else 0
    rule_t = disc_t[row, :disc_count[row]]
    rule_w = disc_w[row, :disc_count[row]]
    rule_azimuths = azimuths[row]
    low = np.empty(STACK_SIZE)
    high = np.empty(STACK_SIZE)
    size = 0
    for sign in (-1.0, 1.0):
        edge = 0.0
        step = peak / panel_ratio
        while edge < np.pi:
            upper = min(np.pi, step)
            if sign > 0:
                low[size], high[size] = edge, upper
            else:
                low[size], high[size] = -upper, -edge
            size += 1
            edge = upper
            step *= panel_ratio
    total = np.zeros(count)
    unconverged = 0
    density = -1.0
    direction = np.empty(3)
    while size:
        size -= 1
        a, b = low[size], high[size]
        middle, half = 0.5 * (a + b), 0.5 * (b - a)
        kron = np.zeros(count)
        gaus = np.zeros(count)
        for j in range(8):
            for sign in (-1.0, 1.0):
                if j == 7 and sign > 0:
                    continue
                phi = middle + sign * half * nodes[j]
                for c in range(3):
                    direction[c] = cone_cosine * axis[c] + sine_cone * (np.cos(phi) * e1[c] + np.sin(phi) * e2[c])
                value, missed = pencil_order1(position_m, direction, receiver_m, look, radius_m, rule_t, rule_w,
                                              rule_azimuths, mus, mut, g, alpha, nodes, kronrod, gauss, tolerance)
                unconverged += missed
                for k in range(count):
                    kron[k] += kronrod[j] * value[k]
                    if j % 2 == 1:
                        gaus[k] += gauss[j // 2] * value[k]
        if density < 0:
            density = np.sum(np.abs(kron)) * half / (b - a)
        verdict = adaptive_step(kron, gaus, a, b, density, tolerance)
        if verdict == 1 and size + 2 > STACK_SIZE:
            verdict = 2
        if verdict == 1:
            low[size], high[size] = a, middle
            low[size + 1], high[size + 1] = middle, b
            size += 2
        else:
            unconverged += verdict // 2
            for k in range(count):
                total[k] += kron[k] * half
    return total / (2 * np.pi), unconverged


@njit(parallel=True, cache=False)
def reference_pairs(starts_m: np.ndarray, directions: np.ndarray, lengths_m: np.ndarray, cone_cosine: np.ndarray,
                    receivers_m: np.ndarray, looks: np.ndarray, radius_m: float, disc_t: np.ndarray,
                    disc_w: np.ndarray, disc_count: np.ndarray, azimuths: np.ndarray, mus: np.ndarray,
                    mut: np.ndarray, g: np.ndarray, alpha: np.ndarray, step_nodes: np.ndarray,
                    step_weights: np.ndarray, nodes: np.ndarray, kronrod: np.ndarray, gauss: np.ndarray,
                    tolerance: float, peak_cap_ratio: float, panel_ratio: float) -> tuple:
    r"""Mean order 1 per photon and unit area over every element (rows) and OM (columns), per node.

    ``cone_cosine`` is (elements, nodes); with one cone per element
    (frozen) the nodes are integrated together, otherwise node by node.
    Nodes where an element emits nothing have ``cone_cosine`` > 1 and give 0.
    Also returns the unconverged intervals of every pair.
    """
    elements, oms, count = len(starts_m), len(receivers_m), len(mus)
    out = np.zeros((elements, oms, count))
    unconverged = np.zeros(elements * oms, dtype=np.int64)
    frozen = cone_cosine.shape[1] == 1
    for pair in prange(elements * oms):
        i, j = pair // oms, pair % oms
        for s in range(len(step_nodes)):
            point = starts_m[i] + (0.5 + 0.5 * step_nodes[s]) * lengths_m[i] * directions[i]
            if frozen:
                if cone_cosine[i, 0] < 1:
                    value, missed = ring_order1(point, directions[i], cone_cosine[i, 0], receivers_m[j], looks[j],
                                                radius_m, disc_t, disc_w, disc_count, azimuths, mus, mut, g, alpha,
                                                nodes, kronrod, gauss, tolerance, peak_cap_ratio, panel_ratio)
                    unconverged[pair] += missed
                    for b in range(count):
                        out[i, j, b] += 0.5 * step_weights[s] * value[b]
            else:
                for b in range(count):
                    if cone_cosine[i, b] < 1:
                        value, missed = ring_order1(point, directions[i], cone_cosine[i, b], receivers_m[j],
                                                    looks[j], radius_m, disc_t, disc_w, disc_count, azimuths,
                                                    mus[b:b + 1], mut[b:b + 1], g[b:b + 1], alpha, nodes, kronrod,
                                                    gauss, tolerance, peak_cap_ratio, panel_ratio)
                        unconverged[pair] += missed
                        out[i, j, b] += 0.5 * step_weights[s] * value[0]
    return out, unconverged


def node_optics(kernel: lh.TransportKernel) -> dict:
    """Scattering, extinction and anisotropy of every wavelength node of the kernel's medium."""
    bands = [kernel.medium.band(float(w)) for w in kernel.wavelength.wavelength_nm]
    return dict(mus=np.array([m.scattering_per_m for m in bands]), mut=np.array([m.extinction_per_m for m in bands]),
                g=np.array([m.g for m in bands]))


def disc_rule(cosines: int, azimuths: int, refinement: int) -> tuple:
    """The directions into the glass (step 3): rows 0 and 1 of :func:`glass_integrand`.

    Gauss-Legendre nodes and weights of :math:`\\cos\\psi` on [0, 1], their
    counts and the azimuths; row 1 has ``refinement`` times the nodes of
    row 0 in both.
    """
    counts = np.array([cosines, refinement * cosines])
    nodes = np.zeros((2, counts[1]))
    weights = np.zeros((2, counts[1]))
    for row, count in enumerate(counts):
        x, w = np.polynomial.legendre.leggauss(count)
        nodes[row, :count], weights[row, :count] = 0.5 * (x + 1), 0.5 * w
    return nodes, weights, counts, np.array([azimuths, refinement * azimuths])


def emitters(kernel: lh.TransportKernel, elements: lh.SpectralLightElements) -> tuple:
    """The elements that emit, their photons per node and their cone cosines (step 3).

    The elements are those that step 2 of :func:`lighthit.prompt.transport_prompt`
    keeps; the photons are :math:`N_{ib}`, the cone cosines (elements, 1)
    for a frozen cone and (elements, nodes) for a spectral one, > 1 where an
    element emits nothing.
    """
    tables = prompt.spectral_tables(kernel)
    elements = prompt.prepare_source(kernel, elements, PromptConfig(), tables=tables,
                                     positions_m=kernel.detector.positions_m).elements
    phase = tables["phase_index"]
    wavelength_nm = tables["wavelength_nm"]
    photons = (tables["weight_nm"] * tables["efficiency"] / wavelength_nm ** 2)[None, :] * (
        elements.coefficient0[:, None] + elements.coefficient2[:, None] / phase[None, :] ** 2)
    if elements.cone_model == "spectral":
        cone_cosine = 1 / (elements.beta[:, None] * phase[None, :])
        cone_cosine = np.where(cone_cosine < 1, cone_cosine, 2.0)
        photons = np.where(cone_cosine < 1, photons, 0.0)
    else:
        cone_cosine = (1 / (elements.beta * elements.reference_phase_index))[:, None]
    return elements, photons, cone_cosine


def reference_of(kernel: lh.TransportKernel, starts_m: np.ndarray, directions: np.ndarray, lengths_m: np.ndarray,
                 cone_cosine: np.ndarray, photons: np.ndarray, work: np.ndarray, *, step_nodes: int = STEP_NODES,
                 cosines: int = DISC_COSINES, azimuths: int = DISC_AZIMUTHS, radius_m: float | None = None,
                 tolerance: float = RELATIVE_TOLERANCE, peak_refinement: int = PEAK_REFINEMENT,
                 peak_cap_ratio: float = PEAK_CAP_RATIO, panel_ratio: float = PANEL_RATIO) -> tuple:
    """:math:`q_{ref}` of the OMs ``work`` from straight emitters, pe, and the unconverged intervals (step 3)."""
    optics = node_optics(kernel)
    x, w = np.polynomial.legendre.leggauss(step_nodes)
    disc_t, disc_w, disc_count, azimuths = disc_rule(cosines, azimuths, peak_refinement)
    detector = kernel.detector
    radius_m = float(detector.receiver_surface.radii(len(detector))[0]) if radius_m is None else radius_m
    n1, unconverged = reference_pairs(
        np.ascontiguousarray(starts_m, float), np.ascontiguousarray(directions, float),
        np.asarray(lengths_m, float), np.ascontiguousarray(cone_cosine),
        np.ascontiguousarray(detector.positions_m[work], float),
        np.ascontiguousarray(-detector.orientations[work], float), radius_m, disc_t, disc_w, disc_count, azimuths,
        optics["mus"], optics["mut"], optics["g"], np.asarray(kernel.acceptance()["alpha"], float), x, w,
        KRONROD_NODES, KRONROD_WEIGHTS, GAUSS_WEIGHTS, tolerance, peak_cap_ratio, panel_ratio)
    return detector.effective_area_m2[work] * np.einsum("ib,ijb->j", photons, n1), int(unconverged.sum())


def reference(kernel: lh.TransportKernel, elements: lh.SpectralLightElements, work: np.ndarray,
              **settings) -> tuple:
    """:math:`q_{ref}` of the OMs ``work``, pe, and the count of unconverged intervals (step 3).

    ``settings`` go to :func:`reference_of`: ``radius_m`` replaces the glass
    radius of the kernel, the other keywords the constants of the same name.
    """
    elements, photons, cone_cosine = emitters(kernel, elements)
    return reference_of(kernel, elements.start_m, elements.direction, elements.length_m, cone_cosine, photons,
                        work, **settings)


# ---------------------------------------------------------------------------
# The algorithms (step 2)
# ---------------------------------------------------------------------------

def order1_charge(kernel: lh.TransportKernel, elements: lh.SpectralLightElements, config: PromptConfig,
                  work: np.ndarray) -> tuple:
    """Order 1 of the OMs ``work`` by step 5 of :func:`lighthit.prompt.transport_prompt`, pe, and its time, s."""
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    polynomial = prompt.acceptance_polynomial(kernel.acceptance()["alpha"])
    prepared = prompt.prepare_source(kernel, elements, config, tables=tables, positions_m=oms.positions_m)
    # transport_prompt sets the stored full-spectrum charge Q of the band
    # budgets (receiver_prompt.COMMON_CHARGE_BUDGET) to 0 when it starts; the
    # script calls its step 5 alone and does the same, so that every call
    # times and computes the same work, independent of the call before
    kernel._first_entry_common_charge = np.zeros(len(oms.positions_m))
    began = perf_counter()
    common = dict(tables=tables, oms=oms, work=work, polynomial=polynomial, order0_pe=np.zeros(len(oms.positions_m)))
    if prepared.spectral_cone:
        result = spectral_order1(kernel, prepared, config, screened=False, **common)
    else:
        result = frozen_order1(kernel, prepared, config, **common)
    return result.charge_pe[work], perf_counter() - began


def nearest_oms(kernel: lh.TransportKernel, elements: lh.SpectralLightElements) -> tuple:
    """The :data:`NEAREST_OMS` OMs nearest to the elements and their distances, m (step 1)."""
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    prepared = prompt.prepare_source(kernel, elements, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    distance_m = prompt.select_oms(kernel, prepared, PromptConfig(), tables=tables, oms=oms).distance_m
    work = np.sort(np.argsort(distance_m)[:NEAREST_OMS])
    return work, distance_m[work]


def electrons(kernel: lh.TransportKernel) -> list:
    """Frozen-cone steps of the Geant4 electrons of :data:`ELECTRONS` beside the centre of the first cluster."""
    from lighthit_g4 import Config, Primary, Simulation
    cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
    centre = kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0)
    direction = np.asarray(DIRECTION, float) / np.linalg.norm(DIRECTION)
    side = np.cross(direction, [0.0, 0.0, 1.0])
    vertex = centre + OFFSET_M * side / np.linalg.norm(side)
    simulation = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0, water_height_m=1400.0,
                                   seed=CONFIG_SEED))
    steps = []
    for energy_gev, seed in ELECTRONS:
        rows = simulation.run([Primary(11, energy_gev, tuple(vertex), tuple(direction))], seed=seed).tracks
        steps.append(replace(lh.G4Shower.from_rows(np.asarray(rows)).elements, cone_model="frozen"))
    return steps


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------

def check_reference(kernel: lh.TransportKernel, steps: lh.SpectralLightElements) -> None:
    """Section 0: the point limit against :func:`lighthit.prompt_reference.ring_order1_bins`, then each setting.

    Every setting of the reference is halved and doubled (the nodes along
    the steps tripled, the glass shrunk to :data:`POINT_RADIUS_M`); the
    change of the summed order 1 and the largest change of one OM are
    printed with the unconverged intervals.
    """
    from lighthit.prompt_reference import ring_order1_bins
    work, _ = nearest_oms(kernel, steps)
    optics = node_optics(kernel)
    alpha = np.asarray(kernel.acceptance()["alpha"], float)
    disc_t, disc_w, disc_count, azimuths = disc_rule(DISC_COSINES, DISC_AZIMUTHS, PEAK_REFINEMENT)
    print(f"ring of a point element, glass of {POINT_RADIUS_M:g} m, against prompt_reference.ring_order1_bins")
    print("element  OM  node  compiled ring  prompt_reference  ratio - 1")
    for i, j, b in ((0, work[0], 0), (len(steps) // 2, work[1], 15), (len(steps) - 1, work[-1], 31)):
        point = steps.start_m[i] + 0.5 * steps.length_m[i] * steps.direction[i]
        cone_cosine = 1 / (steps.beta[i] * steps.reference_phase_index)
        look = -kernel.detector.orientations[j]
        compiled, _ = ring_order1(point, steps.direction[i], cone_cosine, kernel.detector.positions_m[j], look,
                                  POINT_RADIUS_M, disc_t, disc_w, disc_count, azimuths, optics["mus"][b:b + 1],
                                  optics["mut"][b:b + 1], optics["g"][b:b + 1], alpha, KRONROD_NODES,
                                  KRONROD_WEIGHTS, GAUSS_WEIGHTS, RELATIVE_TOLERANCE, PEAK_CAP_RATIO, PANEL_RATIO)
        slow, _ = ring_order1_bins(point, steps.direction[i], cone_cosine, kernel.detector.positions_m[j], look,
                                   kernel.medium.band(float(kernel.wavelength.wavelength_nm[b])), alpha,
                                   np.array([0.0, 1.0]))
        print(f"{i:7d}  {j:4d}  {b:4d}  {compiled[0]:.6e}  {slow:.6e}  {compiled[0] / slow - 1:+.1e}", flush=True)
    base, unconverged = reference(kernel, steps, work)
    print(f"defaults: {base.sum():.6e} pe, {unconverged} unconverged intervals", flush=True)
    changes = [(f"glass of {POINT_RADIUS_M:g} m", dict(radius_m=POINT_RADIUS_M)),
               (f"{3 * STEP_NODES} nodes along the steps", dict(step_nodes=3 * STEP_NODES)),
               (f"{2 * DISC_COSINES} cosines, {2 * DISC_AZIMUTHS} azimuths of the glass",
                dict(cosines=2 * DISC_COSINES, azimuths=2 * DISC_AZIMUTHS))]
    for name, keyword, value in (("PEAK_REFINEMENT", "peak_refinement", PEAK_REFINEMENT),
                                 ("PEAK_CAP_RATIO", "peak_cap_ratio", PEAK_CAP_RATIO),
                                 ("PANEL_RATIO", "panel_ratio", PANEL_RATIO),
                                 ("RELATIVE_TOLERANCE", "tolerance", RELATIVE_TOLERANCE)):
        for factor in (0.5, 2):
            changed = type(value)(value * factor)
            changes.append((f"{name} {changed:g}", {keyword: changed}))
    for label, keywords in changes:
        other, unconverged = reference(kernel, steps, work, **keywords)
        print(f"{label} against the defaults: sum {other.sum() / base.sum() - 1:+.1e}, "
              f"largest OM {np.max(np.abs(other / base - 1)):.1e}, {unconverged} unconverged", flush=True)


def compare(kernel: lh.TransportKernel, steps: lh.SpectralLightElements, label: str) -> None:
    """One row per algorithm of the columns of the module docstring."""
    work, distance_m = nearest_oms(kernel, steps)
    began = perf_counter()
    q_ref, unconverged = reference(kernel, steps, work)
    seconds = perf_counter() - began
    print(f"{label}: {len(steps)} steps, {len(work)} OMs at {distance_m.min():.1f}-{distance_m.max():.1f} m, "
          f"reference {q_ref.sum():.4e} pe in {seconds:.1f} s, {unconverged} unconverged intervals", flush=True)
    charges = {}
    for name, config in (("segment", PromptConfig(element_method="segment", screen=False)),
                         ("grouped", PromptConfig(element_method="grouped", screen=False)),
                         ("grouped, shower route", replace(ShowerConfig().prompt, element_method="grouped",
                                                           screen=False)),
                         ("grouped, finer pencils", PromptConfig(element_method="grouped", screen=False,
                                                                 **FINER_PENCILS))):
        q, seconds = order1_charge(kernel, steps, config, work)
        charges[name] = q
        bias = q.sum() / q_ref.sum() - 1
        l1 = np.abs(q - q_ref).sum() / q_ref.sum()
        worst = int(np.argmax(np.abs(q / q_ref - 1)))
        print(f"  {name:22s} bias {bias:+.2e}  L1 {l1:.2e}  max OM {abs(q[worst] / q_ref[worst] - 1):.2e} "
              f"at {distance_m[worst]:.1f} m  {seconds:8.2f} s", flush=True)
    q, s = charges["grouped"], charges["segment"]
    print(f"  grouped/segment - 1: sum {q.sum() / s.sum() - 1:+.2e}, L1 {np.abs(q - s).sum() / s.sum():.2e}, "
          f"max OM {np.max(np.abs(q / s - 1)):.2e}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sections", default="01", help="sections to run, e.g. 0 for the reference alone")
    sections = parser.parse_args().sections
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    # the shower route sets the glass tables of the bundle on its kernel
    kernel = ShowerTransport(route_kernel(data)).kernel
    sources = electrons(kernel)
    # compile the kernels of both algorithms on the smallest electron
    for method in ("segment", "grouped") if "1" in sections else ():
        for cone in ("frozen", "spectral"):
            order1_charge(kernel, replace(sources[0], cone_model=cone), PromptConfig(element_method=method,
                                                                                      screen=False), np.arange(2))
    if "0" in sections:
        print("0. Reference (10 MeV electron, frozen cone)", flush=True)
        check_reference(kernel, sources[0])
    if "1" not in sections:
        return
    print("\n1. Algorithms", flush=True)
    for cone in ("frozen", "spectral"):
        for (energy_gev, _), steps in zip(ELECTRONS, sources):
            if cone == "spectral" and energy_gev > SPECTRAL_MAX_GEV:
                continue
            compare(kernel, replace(steps, cone_model=cone), f"{energy_gev * 1000:g} MeV, {cone} cone")


if __name__ == "__main__":
    main()
