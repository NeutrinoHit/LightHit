r"""Orders :math:`\ge 2` of a straight piece of the muon at one optical module (OM), without a track table.

Why
---
The track tables hold one speed and a range of impacts. A slower piece, or one
outside that range, needs the integral of the point response of the radiative
transfer equation (RTE) along its flight.

Notation
--------
=========================  =====================  =================================================
symbol                     name in the code       meaning, unit
=========================  =====================  =================================================
:math:`u`                  ``lo``, ``hi``         distance before the closest point of the OM, m
:math:`c_0'`               ``density``            light per metre of the piece, photons nm/m
:math:`\alpha`             ``clock``              clock of the piece, ns/m
:math:`t_c`                ``closest``            time of the closest approach, ns
:math:`g(u, \omega)`       ``evaluate``           response of a point of the cone, with the flight
                                                  of its photons
:math:`S(\omega)`          ``spectrum``           spectrum of the interval, pe;
                                                  :math:`S(0)` is its charge
=========================  =====================  =================================================

Method
------
1. **Points**: Gauss nodes :math:`u_k` with weights :math:`w_k`, m
   (:func:`lighthit.muon.filon_ge2.gauss_points`).
2. **Sum** (:meth:`DirectGe2.__call__`)

   .. math::
       S(\omega) = c_0'\, e^{i\omega t_c} \sum_k w_k\, g(u_k, \omega)\,
       e^{-i\omega\alpha u_k} .

3. **Batch** (:meth:`DirectGe2.many`): many intervals at all frequencies by
   Filon quadrature, which integrates the phase of the flight exactly
   (:mod:`lighthit.muon.filon_ge2`). The prepared wavelength fold replaces the
   nodes of the spectrum where its residual at the speed of the piece is within
   ``LIMITS.fold_residual``.

See docs/muon-primary-transport.md, "Direct rules".
"""
from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .._portable import RTOL
from .filon_ge2 import RULE, TrackIntegral, backward_ge2_filon_many, gauss_points
from .prepared_fold import PreparedFold, prepared_fold
from .primary_limits import LIMITS
from .step_time import timed_method

if TYPE_CHECKING:
    from ..band_fold import BandFold
    from ..transport import TransportKernel


class DirectGe2:
    """Orders >=2 of track intervals from the point kernels of the RTE pack, loaded at the first integral.

    Attributes
    ----------
    bundle, charge_bundle : dict or None
        Point kernels at every frequency, and the stored band of zero frequency
        alone when the pack has one.
    quadrature : str
        ``"fixed12"``: a Gauss rule of ``RULE.fixed_order`` points per integral;
        ``"filon"``: the charge by the panel rule, spectra by :meth:`many`.
    fold_tolerance : float
        Largest residual of the wavelength fold that :meth:`many` accepts.
    timings : dict
        Seconds, the work of the last batch and ``fold_unused``, the reason why
        a prepared fold was not used.
    """
    backend = "fused-looks"

    def __init__(self, kernel: TransportKernel, directory: str | Path | None, *,
                 quadrature: str = "fixed12", folded: str | Path | None = None,
                 fold_tolerance: float = LIMITS.fold_residual) -> None:
        """Attach the pack location and choose individual Gauss or batched Filon spectra."""
        if quadrature not in ("fixed12", "filon"):
            raise ValueError(f"unknown direct quadrature {quadrature!r}; use 'fixed12' or 'filon'")
        self.kernel = kernel
        self.directory = directory
        self.bundle = self.charge_bundle = None
        self.folded_directory = folded
        self.fold_tolerance = float(fold_tolerance)
        self.quadrature = quadrature
        self.timings: dict = {}
        self._fold: PreparedFold | None = None

    @timed_method("timings", wall="load_wall_seconds")
    def _load_bundle(self) -> None:
        """Load the pack at the first integral and keep its kernels."""
        from ..ge2_kernel_store import Ge2KernelStore

        if self.bundle is not None:
            return
        if self.directory is None:
            raise ValueError("direct >=2 fallback needs a pack: pass fallback_pack "
                             "(MuonTransport passes the ge2_pack of muon-data.json)")
        store = Ge2KernelStore.load(self.directory)
        self.bundle = store.bundle(self.kernel, np.arange(len(self.kernel.config.omega_per_ns)))
        if not self.kernel.receiver_matches(self.bundle.get("receiver_contract") or {}):
            raise ValueError("primary >=2 pack has another receiver boundary")
        self.charge_bundle = next((band for band in store.bundles.values()
                                   if len(band["omega"]) == 1 and band["omega"][0] == 0), None)

    def _load_fold(self) -> PreparedFold:
        """The prepared wavelength fold; without a directory, or made for other tables, it holds the reason."""
        if self._fold is None:
            self._fold = prepared_fold(self.kernel, self.folded_directory, self.bundle)
            if self.folded_directory is not None and self._fold.reason is not None:
                self.timings["fold_unused"] = f"{self.folded_directory}: {self._fold.reason}"
        return self._fold

    def _node_bands(self, fold: BandFold) -> dict:
        """Wavelength, quadrature weight, cone index and efficiency at the nodes of the fold."""
        wave = self.kernel.wavelength
        bands = list(fold.bands)
        sample = self.kernel.medium.sample(wave.wavelength_nm)
        efficiency = self.kernel.detector.spectral_weight(wave.wavelength_nm)
        return dict(wavelength_nm=np.asarray(wave.wavelength_nm)[bands],
                    weight_nm=np.asarray(wave.weight_nm)[bands],
                    phase_index=np.asarray(sample["phase_index"])[bands],
                    efficiency=np.broadcast_to(np.asarray(efficiency), wave.wavelength_nm.shape)[bands])

    @timed_method("timings", wall="full_batch_wall_seconds", cpu="full_batch_cpu_seconds")
    def many(self, queries: Sequence[TrackIntegral]) -> np.ndarray:
        """Compute full spectra in bounded wavelength-plane batches (step 3 of the module).

        Parameters
        ----------
        queries : sequence of TrackIntegral
            Intervals with their cone, clock and density, as in ``backward_ge2_filon_many``.

        Returns
        -------
        (N, F) array
            Complex spectra in pe in input order. The two subsets are
            evaluated separately and scattered back to their original rows.

        Example
        -------
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
        >>> direct = DirectGe2(example_ge2_kernel(), None)
        >>> direct.bundle = Ge2KernelStore().bundle(direct.kernel, np.arange(3))
        >>> query = TrackIntegral(rho_m=5., look=np.array([0., 0., 1.]), beta=1., clock_ns_per_m=4.,
        ...                       low_m=-3., high_m=0., density=1., closest_ns=0.)
        >>> direct.many([query]).shape
        (1, 3)
        """
        self._load_bundle()
        fold = self._load_fold()
        within = fold.residual([float(query.beta) for query in queries]) <= self.fold_tolerance
        folded, rest = np.flatnonzero(within), np.flatnonzero(~within)
        if not len(folded):
            values, self.timings["full_batch_work"] = backward_ge2_filon_many(self.kernel, self.bundle, queries,
                                                                              allow_gauss=True)
            return values

        values = np.zeros((len(queries), len(self.bundle["omega"])), complex)
        values[folded], work = backward_ge2_filon_many(self.kernel, fold.bundle, [queries[i] for i in folded],
                                                       allow_gauss=True, spectral=self._node_bands(fold.fold))
        self.timings["full_batch_work"] = dict(folded_queries=len(folded), folded=work)
        if len(rest):
            values[rest], self.timings["full_batch_work"]["full"] = backward_ge2_filon_many(
                self.kernel, self.bundle, [queries[i] for i in rest], allow_gauss=True)
        return values

    @timed_method("timings", wall="single_wall_seconds")
    def __call__(self, rho: float, look: np.ndarray, beta: float, clock: float, lo: float, hi: float,
                 density: float, closest: float, full: bool) -> np.ndarray:
        r"""Direct spectrum or charge of one interval (steps 1 and 2 of the module).

        .. math::
            S(\omega) = c_0'\, e^{i\omega t_c} \sum_k w_k\, g(u_k)\,
            e^{-i\omega\alpha u_k},

        with the Gauss points :math:`u_k` and weights :math:`w_k` of the
        interval :math:`[lo, hi]` (:func:`~lighthit.muon.filon_ge2.gauss_points`)
        and :math:`g(u)` the point evaluator of the cone at the actual
        :math:`\beta`; it includes the flight, so the extra phase is
        :math:`e^{i\omega(t_c - \alpha u)}`.

        Parameters
        ----------
        rho, look, beta, clock : float, (3,) array, float, float
            Impact in m, unit look, velocity divided by c and clock in ns/m.
        lo, hi, density, closest : float
            Increasing endpoints in m, coefficient0 per m and closest time in ns.
        full : bool
            All frequencies if true, zero only otherwise.

        Returns
        -------
        (F,) or (1,) array
            Complex pe, :math:`S(\omega)` for all frequencies, or its
            zero-frequency value (the charge) alone.

        Example
        -------
        >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
        >>> direct = DirectGe2(example_ge2_kernel(), None)
        >>> direct.bundle = Ge2KernelStore().bundle(direct.kernel, np.arange(3))
        >>> direct(rho=5., look=np.array([0., 0., 1.]), beta=1., clock=4., lo=-3., hi=0.,
        ...        density=1., closest=0., full=False).shape
        (1,)
        """
        from .track_ge2_primitive import cone_point_evaluator

        self._load_bundle()
        bundle = self.bundle
        if not full:
            bundle = self.charge_bundle or dict(bundle, omega=bundle["omega"][:1],
                                                 coefficients=bundle["coefficients"][..., :1])
        wave = self.kernel.wavelength
        sample = self.kernel.medium.sample(wave.wavelength_nm)
        if not np.allclose(sample["absorption_per_m"], bundle["absorption"], rtol=RTOL, atol=0):
            raise ValueError("fallback RTE optics differ")
        evaluate = cone_point_evaluator(
            bundle, impact_m=rho, look=look, beta=beta, alpha=self.kernel.acceptance()["alpha"],
            wavelength_nm=wave.wavelength_nm, wavelength_weight_nm=wave.weight_nm, phase_index=sample["phase_index"],
            efficiency=self.kernel.detector.spectral_weight(wave.wavelength_nm),
            effective_area_m2=float(self.kernel.detector.effective_area_m2[0]), backend=self.backend)
        points = gauss_points(lo, hi, None if self.quadrature == "filon" else RULE.fixed_order)
        spectrum = (points.weights_m[:, None] * evaluate(points.u_m)
                    * np.exp(-1j * points.u_m[:, None] * clock * bundle["omega"])).sum(0)
        return spectrum * density * np.exp(1j * closest * bundle["omega"])
