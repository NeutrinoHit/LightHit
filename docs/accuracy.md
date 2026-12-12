# Accuracy and speed

The [first-entry scattered-kernel checks](receiver-surface.md#addressed-event-measurements)
of 2026-10-25 cover complete e10/e100, pion100 and mu100/mu1TeV events on
separate glass-reference data manifests. They retain the existing MC criteria
and report the remaining distance flags and muon performance cost. Older
measurements below retain their recorded receiver conventions.

## Interpretation of the complete signal

The complete glass-reference event checks pass the existing total-charge
criterion for electrons at 10 and 100 GeV, a 100 GeV pion, and muons at
100 GeV and 1 TeV. The fast route retains its source grouping, source degree
32, three-band fold and original numerical tolerances. The complete warm
100 GeV muon time is 116.80 s against the previous centre-reference 117.52 s.
See [the event measurements](receiver-surface.md#addressed-event-measurements)
for the separate orders, timing scope and remaining distance flags.

In the last complete 1 TeV muon check, the total is 4.61251 pe against
4.55078 pe in photon MC, a ratio of 1.01356; each integrated collision order
also passes its statistical criterion. The 100–150 m group carries only
0.3973% of the MC event charge. Its total ratio of 1.10119 remains a failed
distance check, but its absolute excess is 0.00182945 pe, or 0.0402% of the
full MC event charge. It is retained as a weak-tail accuracy limitation.
The studies below do not establish a unique stochastic or numerical cause
and introduce no fitted signal correction. Agreement in integrated charge
does not certify every OM or unrestricted time profile to the same precision.

## Addressed 1 TeV muon tail at 100–150 m (2026-10-25)

The same 260 OMs and eight saved unsuppressed photon runs retain the
original failed ratios: total 1.10119, order >=2 1.12109. All numeric source
arrays agree between runs; hit hashes agree with the recorded inputs.
Removing any single run leaves >=2 ratios between 1.09292 and 1.14517;
the two halves give 1.10986 and 1.13254. Thus one outlying run does not
explain the residual. There are 32,037 raw >=2 hits but only 412.3 effective
weighted hits. Its standard error is 0.00040903 pe from run spread or
0.00055164 pe from squared weights. The observed Q1/>=2 run correlation
of -0.595 reduces the spread of their sum; eight points do not establish
that the run-based uncertainty is biased. The predefined criterion remains
`max(3%, 2 ratio SE)`; the failed flags are retained.

An independent continuous-spectrum next-event control stops each history at
first entry on the physical 0.216 m sphere, with the actual cubic response.
It uses no RTE tables and no finite collision-order cutoff. Primary and
secondary steps are each partitioned into eight longitudinal light-yield
quantiles. All emitting steps enter exactly one stratum. A separate pilot
of 20,000 histories per stratum sets the allocation of a fixed four million
final histories; pilot scores do not enter the estimate. The positive OM
proposal uses the saved charge only for allocation and is divided out of
every score. Stratum means and independent variances are summed.

| Order | Fast route, pe | Saved photon MC, pe | Independent first entry, pe ± 1 SE |
|---|---:|---:|---:|
| 1 | 0.00506789 | 0.00497380 | 0.00487385 ± 0.00016213 |
| >=2 | 0.01255750 | 0.01120119 | 0.01098161 ± 0.00055870 |

The complete control takes 56.76 s on one VM thread. Its >=2 result is
closer to the saved MC than to the fast route; the latter differs by
2.82 control standard errors. The control's 5.09% standard error does not
certify 3% accuracy or establish a unique cause. A fluctuation of the saved
MC alone is therefore not an established explanation of the muon residual.
The pilot seeds are `241025000 + 10000*j`, final seeds
`241026000 + 10000*j`, with disjoint batch seeds and no seed selection.

The five OMs selected by descending saved >=2 contribution are 239, 273,
21, 204 and 167, carrying 16.75% of that group's >=2 charge. Ready glass
kernels with source degree 32 and 128, otherwise identical numerics, differ
by at most 0.988% per OM in physical node bands 10, 16 and 21. Their five-OM
sums change by +0.162%, +0.041% and +0.069%. These are three physical bands,
not a full-spectrum convergence certificate for all 260 OMs.

A detailed zero-frequency source-basis application of the ready glass RTE
to all 260 OMs gives >=2 charge 0.01243673 pe in 30.66 s on 16 VM threads,
only 0.962% below the composed muon route. Halving source cell, stencil and
clock-grid sizes on the same five OMs changes charges by at most 3.86e-7
relative. These controls do not explain the main residual, nor independently
validate the underlying spectral-angular kernel. They are charge diagnostics,
not new full-event throughput measurements. Production code, tolerances,
grouping and data manifests are unchanged.

## Monochromatic muon tail and spectral fold (2026-10-25)

Three monochromatic first-entry controls use the same 1 TeV muon and all
260 OMs at 100–150 m, without spectral integration. The independent
collision estimator samples the original charged steps, full HG and actual
0.216 m glass, with no RTE tables or finite collision-order cutoff.
Each wavelength has a fixed four-million-history budget, using the previous
independent pilot's sixteen source-stratum counts. The positive RTE-based
OM proposal is divided out of the scores. Seeds are
`241027000 + 1000000*band + 10000*stratum + batch`, without seed selection.

| Band | Wavelength, nm | RTE / independent >=2 ± 1 ratio SE | One VM thread, s |
|---|---:|---:|---:|
| 16 | 481.038458 | 1.00486 ± 0.04137 | 45.95 |
| 17 | 493.058995 | 1.04642 ± 0.03436 | 47.51 |
| 21 | 538.362489 | 1.01919 ± 0.13477 | 42.40 |

All three satisfy the unchanged `max(3%, 2 ratio SE)` criterion. Their
uncertainties do not certify 3% kernel accuracy; the 538 nm estimate is
particularly weak. The 493 nm control was added before its MC comparison
because it is the largest contribution to the separately measured spectrum
of the five contribution-selected OMs. These checks do not reproduce a
stable 12% excess at the tested wavelengths, but do not establish the
accuracy of every wavelength or the complete spectral integral.

On the same five OMs (239, 273, 21, 204, 167), the exact sum of all 32 ready
physical bands differs from the three-band fold by 1.75672e-6 relative in
the sum and at most 2.68256e-6 per OM. Each physical band retains its own
threshold, cone and yield. The three-band fold does not explain the
residual on these OMs. This check does not validate the underlying
32-node wavelength quadrature between nodes, nor all 260 OMs' fold error.
The tested bands carry 59.64% of the five-OM 32-band charge.

The independent estimator accepts `wavelength_nm` and reports differential
`pe/nm`, including the detector response but no wavelength quadrature
weight. The default retains its continuous-spectrum behavior. Analytic
collision normalization, Frank–Tamm spectral normalization and wavelength
scaling checks cover both modes. Production code, grouping, data and
accuracy tolerances are unchanged; the original distance flags remain.

## What the test suite checks

The tests (`pytest tests src/lighthit/tests`) use synthetic media and
detectors. They check exact identities and tolerances of the numerical
methods, for example:

* table building, cache keys, readout, acceptance contraction (`test_cache*`,
  `test_directional*`, `test_readout`, `test_model_file`);
* the shower route against the per-band basis route: orders 0 and 1 equal,
  order >=2 within 2% charge and 5% bin L1 (`test_shower_route`);
* order 1 against independent quadrature and Monte-Carlo references
  (`test_prompt`, `test_segment_reference`);
* event composition and the laser flash (`test_event`);
* muon building blocks (`test_joint_muon`, `test_universal_primary`, ...).

They do not check the Geant4/Baikal-GVD numbers below.

## Directed-photon laboratory (2026-10-24)

The independent [student laboratory](pencil-validation.md), registered as
`pencil-green-validation`, tests one monochromatic unit photon along +z.
Both methods measure scalar fluence averaged over identical spherical-sector
volumes, including recrossings. This is not a finite-OM first-entry test for
scattered light and does not exercise event grouping or atlases.

The full synthetic protocol uses 1.6 million independent main histories in
32 batches, three radii (10, 30 and 125 m), four angular sectors and separate
orders 0, 1 and >=2. Its parameters and 3% precision requirement are fixed
before comparison. On Mac, all 27 nonzero charge comparisons satisfy the
statistical and observed numerical-resolution criteria; nine off-axis
ballistic components are exactly zero. The largest charge residual is
2.244 SE. The maximum observed spread of the fine RTE controls is 0.906%
of the larger MC/RTE value; this is a convergence diagnostic, not a rigorous
error bound. The finer reference uses L=96, J=512 and k_max=10 m^-1.

The short 60,000-history profile remains a diagnostic exercise: eight charge
comparisons agree, six are structural zeros, nine lack histories/precision,
and the 125 m forward >=2 component differs by 3.49 SE. That result is kept
in the registry; its seed and criterion were not changed to obtain a pass.
The full protocol above uses the separately declared larger ensemble and
importance sampling, rather than treating the short run as conclusive.

Analytic whole-space collision-order spectra agree with MC within 2.362 SE
and with RTE at k=0 to 4.8e-16 relative. Independent coordinate-space
quadrature for order 1 agrees to 1.4e-14 relative. The no-scattering volume
test differs by at most 8.4e-17 m^-2. Supplementary analog absorption,
physical-HG sampling, roulette, isotropic-source and isotropic-scattering
checks have maximum charge residuals below 2.40 SE; their weaker statistics
do not uniformly meet the main 3% precision requirement. Ballistic first
entry on a sphere is checked separately, including a grazing miss and a
receiver behind the source (maximum residual 2.563 SE).

A supplementary full charge test with the exported model's water at 450 nm
(mu_a=0.076 m^-1, mu_s=0.019 m^-1, g=0.9,
n_g=1.3713237239062512) also resolves 27 nonzero comparisons and nine exact
zeros; its maximum charge residual is 1.989 SE. This checks the coefficients
at one wavelength, not the complete Cherenkov spectrum or NTSim tracer.

Coarse spatial angular resolution can produce large errors for a narrow
pencil. The diagnostic J=32 run changes some weak components by more than
100%. It does not reproduce the complete event route and cannot be used
to assign that error to its atlases or grouping.

Time is checked separately in the regular 30 m forward sector. On a
385-frequency grid up to 1.2 ns^-1, RTE and MC reconstructed with the same
frequency band differ by 0.662% in bin L1. The MC histogram before/after that
band restriction differs by 0.358%. Halving the frequency spacing changes
RTE bins by 0.00284%, but doubling the upper cutoff from 0.6 to 1.2 ns^-1
changes them by 4.245%. Thus the unrestricted pulse shape is not certified
at 3%, even when `--strict` accepts the charge/analytic checks. The stored
histogram covers 99.99999987% of its measured charge. No negative Fourier
bins are clipped. These figures refer to the synthetic medium; the
supplementary model-water run used the earlier 0.6 ns^-1 time grid.

The local validation covers 128 relevant unit tests, wheel construction,
installation and the installed command. Linux execution of this new
laboratory has not been verified. The production fast routes and scattered
receiver tables are unchanged.

## Current measurements

`experiments/REPORT.md` holds the measured accuracy and speed of the default
routes and of every alternative in the registry (`experiments/ideas/`), with
date, machine, commit and input hashes, on the standard inputs (data bundle and
NTSim events regenerated by `experiments/regenerate_inputs.py`). The section
below is kept as it was reported during development; its inputs and runs were
not preserved, and the registry measurements replace it.

Default routes on the standard inputs (2026-10-20, 32 wavelength nodes, the
water grid of 2026-10-19, Apple M4 Pro, 1440 OMs in five clusters). Errors
are against the references of the registry: orders 0 and 1 on the original
Geant4 steps (`element_method="segment"` for showers, grouped per-band pencils
for muons, no screen, no band fusion), order >=2 by the per-band
cloud-in-cell route (electron, 100 and 300 GeV muons) or by the shower basis
refined to 0.125 m, 0.01 ns and band-fold rank 9 (pion, nu_e CC). L1 is the
summed absolute bin difference over the summed reference bins of the OMs
active in both; order 0 agrees exactly on all inputs.

| Input | Route | Wall, 1 thread / all | Order 1 bias, L1 | Order >=2 bias, L1 | Total L1 |
|---|---|---:|---|---|---:|
| 100 GeV e (bundle event 5) | shower | 18.4 s / 5.6 s | -0.51%, 1.04% | -0.004%, 0.31% | 0.35% |
| 100 GeV pi+ | shower | 36.3 s / 8.6 s | -0.52%, 10.8% | -0.026%, 0.046% | 3.6% |
| nu_e CC (e 70, pi+ 25, p 5 GeV) | shower | 21.4 s / 4.2 s | -0.46%, 2.2% | -0.020%, 0.060% | 0.77% |
| 100 GeV muon | muon | 86.6 s / 79.3 s | +1.62%, 1.95% | -0.03%, 0.48% | 0.62% |
| 300 GeV muon | muon | 149.6 s / 121.6 s | +0.49%, 1.12% | +0.05%, 0.38% | 0.37% |
| 1 TeV muon (bundle) | muon | 116.4 s / 77.0 s | +0.96%, 1.38% | no reference (memory) | |
| 3 TeV muon | muon | 311.7 s / 199.1 s | no reference | | |

With nine nodes and the old water grid (2026-10-17, 48a44bb) the order-1 bias
of the muons was +4.28%, +3.24% and +2.32% and the walls 34.2, 57.4 and
44.8 s (showers 12.2, 20.4 and 12.7 s); the references are now on 32 nodes too.

Against one NTSim photon Monte Carlo run per event (every photon, 30
scatterings, the regenerated events; NTSim with the photon yield per true step
length, `full-rte` d5993d8, Cherenkov band 350-600 nm), on the water grid of
2026-10-19 (Water wavelength grid below), the total charge of `EventTransport`
with 32 wavelength nodes is 0.987 (100 GeV e, MC 6.33 +- 0.25 pe), 0.982 (pi+,
3.95 +- 0.22 pe), 0.944 (nu_e CC, 5.29 +- 0.23 pe) and 1.048 (100 GeV muon,
`MuonTransport`, 1.55 +- 0.14 pe) times the MC charge; the three showers
together 0.971 +- 0.026, the 1-1.4 % attenuation reference below included
(`photon-mc-comparison`; with nine nodes and the old water grid 0.941, 0.974,
0.946 and 0.926).

### Wavelength quadrature of the scattered orders

The RTE tables are built at `KernelConfig.wavelength_nodes` Gauss-Legendre
nodes on the range of the water table, and order 1 of the shower route and of
the muon secondaries integrates over these nodes; order 0 is integrated over
the continuous spectrum. Order >=2 of a shower is compiled in the three node
bands of the band fold, the other nodes entering through the folded kernels;
the muon primary's order 1 has its own rule (`computation.md`, section 3).
Until LightHit
0.3.0a4 there were nine nodes. The measurements of this section (2026-10-18)
were made on the water grid of that time, 350-610 nm in 10.4 nm steps; the
next section gives the change to the corrected grid. The integrand contains `exp(-mu_a(lambda) r)`, and the Baikal
absorption table has a narrow, kinked transparency window (0.042 /m at
495.6 nm) between the nodes 480 and 522 nm (0.0545 and 0.0512 /m). Nine
nodes therefore lose light with distance; the detected Cherenkov spectrum
after r metres of attenuation, relative to a fine trapezoid on the bundle
model (registry `wavelength-quadrature/spectral-integral`):

| Nodes | 0 m | 20 m | 50 m | 80 m | 120 m | 200 m |
|---:|---:|---:|---:|---:|---:|---:|
| 9 | +4.1 % | -1.0 % | -6.1 % | -14.6 % | -28.8 % | -56.2 % |
| 17 | +0.3 % | -1.0 % | -2.4 % | -4.4 % | -7.5 % | -13.7 % |
| 32 | -0.4 % | -0.1 % | -0.1 % | -0.3 % | -0.5 % | -0.8 % |

Order 1 of the prompt solver on the Monte-Carlo events, against 64 nodes
(`wavelength-quadrature/order1-*`): nine nodes give 0.935 (100 GeV e), 0.945
(pi+) and 0.938 (nu_e CC), 32 nodes 0.995, 0.997 and 0.996.

Against the photon Monte Carlo, per scattering order (sum over OMs; MC errors
in brackets), `wavelength-quadrature/mc-*`:

| Input | Nodes | Order 0 | Order 1 | Order >=2 | Total |
|---|---:|---:|---:|---:|---:|
| 100 GeV e | 9 | 0.977 (0.059) | 0.886 (0.063) | 0.957 (0.084) | 0.941 (0.038) |
| | 32 | 0.977 | 0.943 | 1.014 | 0.971 |
| 100 GeV pi+ | 9 | 0.945 (0.080) | 1.038 (0.095) | 0.948 (0.119) | 0.974 (0.055) |
| | 32 | 0.945 | 1.094 | 0.999 | 1.000 |
| nu_e CC | 9 | 0.913 (0.069) | 1.031 (0.077) | 0.896 (0.092) | 0.946 (0.045) |
| | 32 | 0.913 | 1.096 | 0.948 | 0.976 |
| 100 GeV muon | 9 | 0.907 (0.115) | 0.829 (0.146) | 1.403 (0.217) | 0.925 (0.084) |
| | 32 | 0.907 | 0.845 | 1.493 | 0.939 |

The muon's primary order 1 comes from an atlas built with its own composite
rule (two Gauss points between neighbouring water-table and efficiency knots,
70 nodes on the current bundle model; `muon/primary_polyline.py:
primary_spectral_quadrature`) and never had the nine-node error; its comparison is limited by statistics,
and 15.5 % of its light is emitted outside the Monte Carlo's emission volume
(NTSim's world cylinder with a 100 m margin), so the case drops those steps on
the LightHit side too. Far from the track the muon route gives more light
than the Monte Carlo: OMs 60-100 m from the track piece (37 OMs) order 1
0.029 against 0.016 +- 0.005 pe and order >=2 0.038 against 0.015 +- 0.003
pe, beyond 100 m order >=2 0.008 against 0.002 pe (32 nodes; 0.05 pe of
1.58 pe). The point source below shows no such excess, so it lies in the
muon route, not in the RTE tables (`known-issues.md`).

The three showers by distance from the light-weighted shower centre (total
charge, MC error in brackets):

| Nodes | 20-40 m | 40-60 m | 60-100 m | > 100 m | all |
|---:|---:|---:|---:|---:|---:|
| 9 | 0.955 (0.083) | 0.976 (0.035) | 0.911 (0.034) | 0.731 (0.063) | 0.951 (0.026) |
| 32 | 0.962 | 0.996 | 0.964 | 0.918 | 0.980 |

The isotropic point source of `photon_mc_point.py` (four runs, 2.5e8
photons, 8 m from the central string of cluster 1), `wavelength-quadrature/
point-mc-nodes*`, per order (MC error in brackets):

| Distance | OMs | Order 0 | Order 1, 9 / 32 nodes | Order >=2, 9 / 32 nodes | Total, 9 / 32 nodes |
|---|---:|---:|---:|---:|---:|
| 8-15 m | 2 | 0.981 (0.008) | 0.990 / 0.968 (0.018) | 1.147 / 1.111 (0.049) | 0.986 / 0.981 (0.008) |
| 15-30 m | 2 | 0.994 (0.023) | 0.969 / 0.974 (0.036) | 0.971 / 0.972 (0.064) | 0.986 / 0.987 (0.019) |
| 30-50 m | 2 | 0.966 (0.047) | 0.888 / 0.912 (0.059) | 0.963 / 0.979 (0.090) | 0.940 / 0.950 (0.034) |
| 50-60 m | 14 | 1.021 (0.031) | 0.922 / 0.984 (0.033) | 0.894 / 0.938 (0.041) | 0.957 / 0.989 (0.020) |
| 60-70 m | 24 | 0.990 (0.028) | 0.923 / 1.009 (0.029) | 0.909 / 0.975 (0.034) | 0.946 / 0.993 (0.017) |
| 70-80 m | 14 | 0.967 (0.051) | 0.873 / 0.983 (0.049) | 0.862 / 0.950 (0.052) | 0.903 / 0.968 (0.029) |
| 80-100 m | 31 | 0.977 (0.049) | 0.834 / 0.988 (0.045) | 0.846 / 0.979 (0.044) | 0.883 / 0.982 (0.027) |
| 100-130 m | 34 | 1.004 (0.089) | 0.708 / 0.935 (0.070) | 0.811 / 1.044 (0.055) | 0.819 / 0.998 (0.039) |
| 130-170 m | 46 | 0.816 (0.136) | 0.466 / 0.721 (0.098) | 0.617 / 0.930 (0.064) | 0.606 / 0.850 (0.050) |
| 170-250 m | 248 | 0.999 (0.188) | 0.396 / 0.820 (0.113) | 0.487 / 0.991 (0.053) | 0.513 / 0.957 (0.047) |

Order 0 does not depend on the nodes; 0.981 +- 0.008 at the two nearest OMs
is the attenuation reference below. With 32 nodes the ratios up to 130 m lie
within 2 sigma of 0.985 apart from order >=2 at 8-15 m (+11 %, 2.3 sigma; no
source point is within 3 m, so the near-field clamp is not involved); beyond
130 m order 1 is 2.8 sigma low on 0.03 pe, while nine nodes lose 40-60 %
there.

The far-tail screening of the shower routes (light of source points beyond
the 300 m table range, then refused above 1e-4 pe per OM, now reported in
`metadata["radial_tail"]` with a warning) attenuated the whole
spectrum with the smallest node absorption. With 32 nodes a node falls into
the transparency window, the estimate grew 16 times at 300 m and refused the
nu_mu CC event (largest 1.5e-4 pe); it now uses the mean absorption factor of
the detected spectrum (`shower_basis.spectral_attenuation`), which at 300 m
is the old nine-node value.

Cost of 32 nodes: the tables of a bundle grow from 1.2 + 1.3 + 0.9 GB (RTE,
>=2 pack, muon) to 4.3 + 4.5 + 1.0 GB, and building them takes about 20
minutes (RTE tables 16 s per node). `EventTransport` on one thread
(`wavelength-quadrature/mc-*`, nine against 32 nodes): 100 GeV e 6.6 -> 8.4 s,
pi+ 22.9 -> 38.2 s, nu_e CC 14.9 -> 22.6 s, 100 GeV muon 36 -> 84 s (the
direct order >=2 batch of the primary runs over every wavelength node: 48.6 s
of the 84 s); peak resident memory
of a shower event 3.5-4.2 -> 6.6-6.8 GB, mostly the band fold built in memory
from the larger >=2 pack. The bundle of 2026-10-19 carries the prepared fold
(`tables/ge2-band-fold`, 430 MB, named in `muon-data.json`); the shower route
(`default-shower-route/*`, one thread) then peaks at 2.0-2.6 GB (100 GeV e
18.4 s, pi+ 36.3 s, nu_e CC 21.4 s) and skips the 18 s search for the three
fold bands. The direct order >=2 batch of the muon primary now applies the
same fold to nearly relativistic pieces (`muon-route.md`); measured in
experiments/REPORT.md (photon-mc-matrix).

### Water wavelength grid

`bgvd_model.BaikalWater` placed its 26 absorption and scattering values on
`linspace(350, 610, 26)`, a 10.4 nm step; they belong to 350-600 nm in 10 nm
steps (DN, 2026-10-19). Every value was up to 10 nm too far to the red (the
absorption minimum 0.042 /m at 495.6 instead of 490 nm). The bundle of
2026-10-19 is rebuilt on the corrected grid and NTSim's Cherenkov band is
350-600 nm; the photon Monte Carlo was rerun on the same water. LightHit
(32 nodes) and the Monte Carlo before and after, `wavelength-quadrature/
mc-*-nodes32` and `point-mc-nodes32` (MC error of the ratio in brackets):

| Input | Distance | LightHit after / before | MC after / before | LightHit/MC before -> after |
|---|---|---:|---:|---|
| point source (4 runs) | 8-15 m | 1.008 | 0.998 | 0.981 -> 0.992 (0.008) |
| | 15-50 m | 1.023 | 0.976 | 0.982 -> 1.030 (0.018) |
| | 50-100 m | 1.029 | 1.035 | 0.987 -> 0.982 (0.011) |
| | 100-250 m | 1.032 | 1.099 | 0.974 -> 0.914 (0.029) |
| | all | 1.010 | 0.996 | 0.982 -> 0.995 (0.007) |
| 100 GeV e | all | 1.027 | 1.011 | 0.971 -> 0.987 (0.039) |
| 100 GeV pi+ | all | 1.026 | 1.044 | 1.000 -> 0.982 (0.054) |
| nu_e CC | all | 1.024 | 1.059 | 0.976 -> 0.944 (0.042) |
| 100 GeV muon | all | 1.030 | 0.923 | 0.939 -> 1.048 (0.093) |

LightHit gains 2.1-3.4 % of light at 15-250 m (2.9 % at 50-100 m), the
point-source Monte Carlo 3.5 +- 1.5 % at 50-100 m; the event Monte Carlos are
single new runs, their changes are within their statistics. Beyond 100 m the
point-source Monte Carlo gained 10 % (0.70 against 0.64 pe on 328 OMs), more
than the water explains, and LightHit/MC fell to 0.914 +- 0.029. Part of it
is the coarse order 1 of inactive OMs: computed in full, order 1 at 100-250 m
is 0.88 +- 0.05 of the Monte Carlo (`wavelength-quadrature/
point-order1-screening`); more runs are needed to tell the rest from a
fluctuation. On the point
source order 0 is now 0.997 +- 0.008 of the Monte Carlo (0.982 before), order
1 0.985 +- 0.016 and order >=2 1.008 +- 0.031. The shower and muon routes
change by the same 2-3 % against their references (registry, 2026-10-19).

### Order 0 near emitters: the OM sphere

The direct light of a short step is a thin conical shell; a point receiver at
the OM centre samples it, the OM sphere (radius 0.216 m) averages it. The
measurements of this section were made with the former interval integrator
of order 0 and its distance and source-size switches, both removed; order 0
is now the direct ring on the OM sphere (`direct-ring.md`). On the 6 GeV muon
passing OM 267 at 1.76 m, against the NTSim photon Monte Carlo of the same
Geant4 event (31 runs, hits without scattering), registry case
`finite-receiver-order0/muon-near-om-mc`:

| OM (nearest step) | point receiver | sphere within 20 m | sphere everywhere | photon MC |
|---|---:|---:|---:|---:|
| 266 (6.2 m) | 0.020 | 0.213 | 0.213 | 0.242 +- 0.020 |
| 267 (1.76 m) | 63.93 | 59.67 | 59.67 | 60.49 +- 0.51 |
| 268 (10.8 m) | 1.459 | 0.616 | 0.615 | 0.599 +- 0.040 |
| 269 (25.8 m) | 0.054 | 0.054 | 0.031 | 0.035 +- 0.006 |

At OM 267 the point receiver had 39.2 pe from one 8.5 cm muon step whose
shell passes the centre and 16.5 pe from one delta-electron step at 3.6 m
(about 2 pe on the sphere). The Monte Carlo is NTSim's with the photon yield
per true Geant4 step length (`full-rte` d5993d8). Before that fix NTSim's
`CherenkovGenerator` emitted along the chord between the step points, which
removed about 7 % of the light of showers (e+- below 5 MeV, whose true path is
1.2-1.65 times the chord in Geant4's default physics list) and 3.5-6.6 % of
muons; at OM 267 it gave 58.10 +- 0.49 pe. One difference remains open:

* **Attenuation reference.** The Monte Carlo attenuates each photon to its
  entry point on the glass sphere, the former interval integrator to the centre plane (the reference
  of the effective area). The sphere integral with entry-point attenuation is
  1.5 % higher at OM 267 (60.54 against 59.65 pe); for a plane wave the factor
  is about `exp(mu_ext 2R/3)`, 1.0-1.4 % at any distance. It is within the
  Monte-Carlo error of this comparison.

With the sphere only within 20 m, the point receiver at 20-50 m biased the
direct light of the OMs nearest to a shower. Order 0 against the photon Monte
Carlo hits without scattering (16 runs per event, VM measurement 2026-10-22),
LightHit/MC by OM distance to the nearest emitting step:

| Event | 20-35 m: sphere within 20 m / 50 m / everywhere | 35-50 m: 20 m / 50 m / everywhere | 50-100 m: 20 m / 50 m |
|---|---|---|---|
| 100 GeV e | 1.332 / 1.066 / 1.066 (MC +- 6.2 %) | 0.857 / 0.932 / 0.933 (+- 2.0 %) | 1.004 / 1.004 |
| 100 GeV e, going down | 0.948 / 1.000 / 1.000 (+- 1.4 %) | 0.769 / 0.810 / 0.835 (+- 9.9 %) | 1.011 / 1.011 |
| nu_e CC | 0.919 / 0.989 / 0.989 (+- 4.5 %) | 0.959 / 0.968 / 0.983 (+- 2.0 %) | 0.974 / 0.974 |
| 1 TeV e | 0.993 / 0.988 / 0.988 (+- 3.1 %) | 0.991 / 0.990 / 0.989 (+- 0.5 %) | 0.966 / 0.966 |

Historical distance-switch measurements: the sphere within 50 m cost 1.3 times the order-0 time (100 GeV e 2.4 -> 3.2 s,
1 TeV e 24.9 -> 32.7 s, 100 GeV muon 3.3 -> 3.5 s at one thread), about 5 % of
a route. The former source-size switch used the sphere for sources of at
most 8000 elements at every distance: its few thin cone shells bias the point receiver on single events
far away too (10 GeV e, 50-100 m: point 1.068, sphere 0.975 against the MC,
+- 2.9 %; 10 GeV pi+ 1.019 / 1.029, +- 6.6 %), and the sphere costs such a
source little (10 GeV e 0.34 -> 2.45 s, 10 GeV pi+ 0.20 -> 1.20 s), while for a
100 GeV shower it would cost 3.2 -> 24 s without changing the result.

The historical point-receiver order-0 error against
the sphere everywhere, per OM with at least 1e-3 pe (cases
`finite-receiver-order0/far-*`, measured with the 20 m default):

| Input | OMs 20-50 m: median / 90 % / max | OMs 50-100 m: median / 90 % / max | sum point / sphere |
|---|---|---|---|
| 100 GeV e (bundle) | 3.4 / 7.4 / 24 % | 2.8 / 7.0 / 23 % | 2.718 / 2.715 pe |
| 100 GeV pi+ | 8.3 / 21 / 45 % | 7.5 / 25 / 47 % | 1.922 / 1.950 pe |
| nu_e CC | 11 / 44 / 110 % | 5.7 / 23 / 33 % | 2.330 / 2.437 pe |
| 100 GeV muon | 17 / 17 / 17 % | 12 / 16 / 18 % | 0.893 / 0.860 pe |

Order 0 is 40-50 % of an OM's charge at 20-100 m, so this is 1-4 % of the
OM's total charge (median), the sum over the event within 4 %. The error is
largest on dim OMs reached by few steps; it is not a bias. The sphere
everywhere cost 10-14 times the point-receiver order-0 time. An all-surface control used supplied geometry at every distance and source
size, with no 50 m or 8000-element switches. This became the default on
2026-10-23 after the optimizations below. On the 100 GeV electron (EPYC 7542,
one thread, 2026-10-22), order 0 took 70.49 s instead of 3.69 s with the
former switches (19.08 times); summed charge changed by a factor 0.9917.
This historical leading-window measurement retained centre-ray attenuation
and timing. The event routes now count every order at the first entry into
the glass, order 0 by the direct ring.

### Coarse order 1

The former coarse angular average replaced the regular single-scattering
profile by its value at one harmonic-mean angle. The HG profile is nonlinear
on the scale of the coarse pixel, so preserving the mean of the singular
factor alone lost charge. On an independently integrated Gaussian angular
source the loss is 5-28%; a two-node Gauss rule for the measure
`dnu = dP / theta` reduces it to 0.3-1.2%. Its four moments are
`E[1/theta]`, `1`, `E[theta]`, `E[theta^2]` (`_receiver_screening.py`).

A very broad pixel can also contain angular structure that its covariance
cannot represent. The corrected screen therefore retains parent pixels away
from the receiver direction and substitutes their angular children nearby.
Both levels are accumulated from the same deposited rings, without a second
source sampling. Only one level contributes for a given parent-OM pair.
The 2 m spatial grid and the detailed solver are retained. Integrated-charge
batches no longer split by emission time; the charge is time-translation
invariant. There is no event-dependent normalization or clipping.

Addressed checks of 2026-10-22 use the brightest order-1 MC OM in each of the
20-50, 50-100 and 100-150 m bins of the saved run-0 sources. Entries are coarse
charge / detailed charge, before -> after; these are solver comparisons, not
new photon-MC measurements.

| Source | 20-50 m | 50-100 m | 100-150 m |
|---|---|---|---|
| electron 100 GeV | 0.862 -> 0.988 | 0.682 -> 1.009 | 0.936 -> 0.980 |
| pion 100 GeV | 0.906 -> 1.014 | 0.767 -> 1.014 | 0.885 -> 1.001 |
| nu_e CC | 0.877 -> 0.985 | 0.786 -> 1.009 | 0.815 -> 0.983 |

The largest discrepancy on these nine OMs is 2.1%. This is an addressed
validation of the default coarse settings, not a bound for arbitrary sources
or a remeasurement of the full matrix. Whole-cell compression ranges preserve
the hierarchy bitwise; emission conservation, Gaussian moments and independence
of emission clocks are checked separately.

On macOS, one thread, the saved 100 GeV electron's full shower route after
warming both versions took 8.86 s before and 9.37 s after the correction
(+5.7%). The active set (27 OMs), their charges, bins, >=2 spectra and time
origins were bitwise identical. The additional work affects the coarse charge
estimates and selects two more OMs for detailed evaluation. The detailed
compression of 42,194 steps into 1,039,989 fused-resolution pencils was also
bitwise identical to the preceding fast version in every stored field.

### Width cubature of the detailed first-entry order 1 (2026-11-26)

The detailed first-entry order 1 integrated the angular width of a pencil
group only above `1/36` of `theta^2 + (R/r)^2`. Against the converged value
(tolerance 1e-4) that left the order 1 of every shower checked 0.31-0.40% low
(e 100 GeV, 1 TeV and 10 TeV, pi+ 100 GeV and 1 TeV, nu_e CC; glass tables of
the kit), and the order 1 of the 1 TeV muon (primary and secondaries) 0.24% low. Order-1
results of the glass route before 2026-11-26 contain this deficit. The
tolerance is now 1e-3 (`route-speed.md`).

### Default event routes: four particle checks

The default shower and muon routes now use first-entry order 0 and keep the
existing grouped order 1, source basis, band folding and primary-track atlases.
All three orders were evaluated on four exact original step files, each
verified by SHA256 against its 16 saved photon-Monte-Carlo runs. No new photon
MC or full matrix was run. Q0 uses the same numerical tolerance,
`1e-10 + 2e-6 |Q0|` pe per receiver, including bin L1. In each paired check,
scattered charges, scattered bins on common active OMs, active receivers and
time origins were bitwise unchanged. Response metadata records
`receiver_reference_by_order`: first entry for Q0, centre for Q1 and >=2.

| Event | Q0 / MC | Q1 / MC | >=2 / MC | Total / MC |
|---|---|---|---|---|
| electron 100 GeV | 0.9757 ± 0.0141 | 0.9840 ± 0.0158 | 1.0358 ± 0.0191 | 0.9893 ± 0.0099 |
| muon 100 GeV | 1.0133 ± 0.0380 | 1.0246 ± 0.0396 | 1.0174 ± 0.0372 | 1.0173 ± 0.0261 |
| pion 100 GeV | 0.9925 ± 0.0109 | 0.9963 ± 0.0169 | 0.9585 ± 0.0254 | 0.9884 ± 0.0099 |
| νe CC | 0.9952 ± 0.0149 | 0.9940 ± 0.0172 | 1.0228 ± 0.0251 | 0.9997 ± 0.0096 |

For the total charge, 12 of 13 distance groups containing more than 0.1% of
the MC event charge pass the unchanged criterion
`|ratio-1| <= max(3%, 2 sigma)`. Electron, muon and νe pass every tested group.
The pion at 50–100 m gives 0.9660 ± 0.0151, just outside that criterion;
it contains 23.46% of the MC charge. The per-order ratios there are
0.9597 ± 0.0337, 0.9807 ± 0.0283 and 0.9547 ± 0.0292. These results do not
establish a common monotonic distance bias, but they also do not justify
claiming that the distance question is closed. No normalization was applied.

A direct positive-ray integration, at a ten-times tighter convergence
tolerance, checks the brightest Q0 receiver of that pion group (55.91 m),
the electron's weak 150–200 m group (153.61 m), and a νe receiver (59.76 m).
The maximum difference is 0.023 of the production numerical tolerance.
This checks Q0 quadrature on those receivers; it does not remove the pion
MC discrepancy or certify all scattered-light distances.

The full warm 100 GeV electron call (the NTSim event, 42,194 steps) takes
15.00 s against 10.17 s for the retained leading interval comparison on the
same Mac with one thread.
The paired complete muon calls take 69.35 s (entry) and 70.77 s (interval).
Muon entry bins are evaluated only on the requested receiver batches;
all 12 active OMs and both scattered orders are preserved. The pion and νe
entry calls take 30.29 s and 26.67 s. Opening/preparing tables affects the
first call of those pairs, so their times are not a precise relative-speed
benchmark. Compilation and Geant4 event generation are excluded.

### Addressed pion residual at 50–100 m

The same 76 receivers and 16 saved native photon-MC runs were checked without
changing the production route. All hits match the recorded hashes; the source
steps are identical between runs, and photon suppression is 1. The group has
about 4,821 effective weighted hits. MC standard error of the total is
0.023786 pe from run spread or 0.021963 pe from squared weights. The original
ratio, 0.96595 ± 0.01507, remains a failed group under the unchanged criterion.

| Order | Fast route, pe | Saved MC, pe | (MC−fast) / MC standard error |
|---|---:|---:|---:|
| 0 | 0.573263 | 0.597339 ± 0.020945 | 1.15 |
| 1 | 0.535128 | 0.545666 ± 0.015762 | 0.67 |
| >=2 | 0.364650 | 0.381954 ± 0.011664 | 1.48 |
| Total | 1.473041 | 1.524959 ± 0.023786 | 2.18 |

Only zero frequency on this group was used for the >=2 source controls.
Computing every receiver in detail changes >=2 to 0.364965 pe, an increase
of 0.087%. Halving the source cell, stencil and time step changes that answer
by −5.27e−8 relative; all 32 wavelength nodes instead of the three folded node
bands change it by +3.61e−7. Prompt and delayed sources retain their separate
frames as in the production route. These approximations do not explain the
0.051918 pe difference in the total charge.

An independent continuous-spectrum next-event control on the original steps,
with two million histories and seed 241027, takes 31.0 s on the VM. It gives
first-entry Q1 = 0.539953 ± 0.005157 pe and >=2 = 0.369982 ± 0.005095 pe.
The fast centre-reference answers agree within about one standard error per
order. This is a diagnostic reference; no surface atlas is built or enabled.
No new native photon-MC or Geant4 event was generated. Point-receiver scores
from the same estimator are not used to assign uncertainty because their
second moment need not exist.

At OM 272 (69.44 m), where the Q1 residual is largest, two stationary
original-step quadratures give 0.052478608449 and 0.052478608423 pe. Their
relative difference is 4.9e−10; the fast answer 0.052755948180 pe is 0.528%
higher, while saved MC gives 0.064527 ± 0.004978 pe. Thus source grouping does
not reproduce the apparent Q1 deficit at this receiver. At OM 127 (68.24 m),
where the Q0 residual is largest, tightening the tolerance tenfold and then
splitting every emitting step in half changes Q0 by less than 0.077 of its
original numerical tolerance. A separate full positive-ray control of that
OM was stopped after 60 s without a result and is not counted as a successful
independent check.

These addressed controls favour an MC sampling fluctuation, together with a
small unresolved centre/surface difference, over a demonstrated 3.4% error
of the fast algorithm. They do not prove every model error zero. The failed
MC flag is retained; no normalization, numerical-tolerance change, slower
production path or scattering-atlas conversion is applied.

### Addressed 1 TeV muon and 10 GeV electron groups

The next bounded checks used the exact original steps and saved native MC
runs: 260 OMs at 100–150 m for the 1 TeV muon (8 runs), then 14 OMs at
20–50 m for the 10 GeV electron (32 runs). Hits hashes and identical source
steps between runs were verified; photon suppression is 1 in both cases.
The runtime configuration and scattering tables were unchanged.

The muon check reconstructs the group with the current angular preview and
first-entry Q0, retaining the four previously detailed scattered responses.
It is not a new full MuonTransport call or a repeat of its global selection.
Its scalar preview matches the saved one within 3.1e−9 relative; reconstructing
the old isotropic result reproduces the recorded group Q1/>=2 sums within
4.3e−11. The result changes from 1.1184 ± 0.0211 to **1.0939 ± 0.0206** of MC
and still fails the unchanged total-charge criterion. The per-order ratios
are Q0 1.199 ± 0.147, Q1 1.008 ± 0.067 and >=2 1.114 ± 0.041.
Using angular preview on all 260 OMs instead gives total ratio 1.09468;
the retained four detailed scattered answers account for 1.92% of group charge.

A zero-frequency source-basis control on the ready RTE kernels gives >=2
0.01236072 pe for the full muon group, compared with preview 0.01247799 pe.
It takes 19.1 s on the VM with 16 threads; it is a charge diagnostic, not an
event-throughput measurement. On the five brightest >=2 receivers, halving
the source cell/stencil/time step changes their charge by 1.3e−7 relative.
An independent continuous-spectrum first-entry control (2 million histories,
seed 241031, 24.1 s) gives Q1 0.004699 ± 0.000298 pe and >=2
0.011190 ± 0.000927 pe. Its >=2 uncertainty is too large to distinguish
unambiguously the remaining RTE-kernel difference from sampling noise.
The source-basis control also retains the existing angular truncation and
radial window; it does not independently validate those approximations.

The muon group has only about 674 effective weighted hits (412 for >=2).
The total MC standard error is 0.000340 pe from eight-run spread, or
0.000696 pe from squared weights. The latter would give ratio uncertainty
0.0421 rather than 0.0206. The predefined criterion is not changed after
observing this difference, and the failed muon group remains open.

For the electron, one default ShowerTransport call restricted to its 14 OMs
gives total **1.0345 ± 0.0357**, passing the same criterion. The separate
ratios are Q0 **1.1302 ± 0.0623**, Q1 0.9479 ± 0.0439 and >=2
0.9875 ± 0.0827. The Q0 component discrepancy, about 2.36 standard errors
of the charge difference, is retained despite the passing total. Direct
positive-ray quadrature of all 14 receivers, with ten-times tighter tolerance,
gives Q0 0.15877301298 pe against 0.15877301496 pe from the fast evaluator;
the largest receiver error uses 0.01446 of the original numerical tolerance.
This control takes 5.96 s. Thus Q0 quadrature error does not explain the
component excess, but a shared source/model/MC error is not proved zero.
No normalization, new full matrix or surface-scattering atlas is introduced.

### Addressed distance check after the path-moment order 0

The numerical tolerance of the direct integral is distinct from physical
agreement with the photon Monte Carlo. The five independent direct-charge
controls used for the path-moment change lie at 25–60 m; they alone do not
validate the farther detector.

An addressed check reused the 16 saved MC runs of electron-100GeV-run0.
Both current routes were evaluated on the exact original MC step file,
verified against the registry SHA256. All common physical fields of the
current and original model are bitwise equal; the current model additionally
stores receiver geometry. No new photon MC or full matrix was run.
Distance is from the OM centre to the nearest sampled point of the emitting
steps, as in `photon-mc-matrix`. There are no OMs below 20 m in this event.
Ratios below are LightHit/MC, with one-standard-error MC uncertainty, for
the explicit first-entry order 0 and the existing fast scattered orders.

A later bounded-pair/panel-reuse check on these exact steps preserves the
ratios at the precision shown below. The retained interval response is bitwise equal
to its saved arrays; differences from the preceding entry solution use at
most 0.047 of the numerical charge tolerance and 0.038 of the bin-L1
tolerance. Complete warm times on the same Mac, one thread, are 10.05 s for
the current fast route and 14.93 s for entry order 0, compared with the
previous entry measurement of 19.30 s. The entry evaluator was then the
default event order 0 and the scattered orders used centre-reference tables;
both are removed, and every order is now counted at the glass (order 0 by the
direct ring, `direct-ring.md`).

| Distance, m | Order 0 | Order >=2 | Total | Share of MC total |
|---|---|---|---|---:|
| 20–50 | 0.968 ± 0.022 | 1.098 ± 0.029 | 0.991 ± 0.014 | 62.086% |
| 50–100 | 0.990 ± 0.020 | 0.969 ± 0.023 | 0.986 ± 0.012 | 37.137% |
| 100–150 | 1.045 ± 0.066 | 0.983 ± 0.037 | 1.006 ± 0.025 | 0.714% |
| 150–200 | 0.854 ± 0.071 | 0.943 ± 0.024 | 0.944 ± 0.029 | 0.058% |
| 200–300 | 1.103 ± 0.213 | 0.993 ± 0.046 | 0.981 ± 0.034 | 0.0047% |

The total masks a component discrepancy: order >=2 at 20–50 m is about
3.3 standard errors above the MC, and is unchanged by the direct-light
control. Order 0 at 150–200 m is about two standard errors low; its weak MC
statistics do not establish a systematic bias. These component questions
remain open. Order 1 ratios in the first three groups are 0.979 ± 0.019,
0.992 ± 0.026 and 1.025 ± 0.040. The retained interval order-0 ratios there are
0.958 ± 0.022, 0.980 ± 0.019 and 1.035 ± 0.065. Beyond 300 m the route's
configured distance limit produces zero, so relative accuracy there is not
validated by this comparison.

#### Independent follow-up of order >=2 at 20–50 m

The apparent 9.8% excess above was investigated on these fifteen receivers
without changing the production route (`ge2-near-electron` in the registry).
An independent continuous-spectrum next-event calculation of the original
steps gives the following all-time order >=2 charge:

| Calculation | Charge, pe |
|---|---:|
| Fast route, detailed basis on all fifteen OMs | 0.63913 |
| Independent first-entry reference, 5 million histories | 0.64863 ± 0.00515 |
| Saved photon MC, 16 runs | 0.58234 ± 0.01550 |

The fast/reference ratio is 0.9854 ± 0.0078. Thus this independent check
does not corroborate a systematic +10% error of the fast route. A low
fluctuation of the saved photon sample is the leading explanation of that
ratio; the finite samples do not prove a unique stochastic cause. The error
from summed squared photon weights is 0.01891 pe, larger than the estimate
from the sixteen run totals; the group has about 948 effective weighted hits.

A follow-up uses the saved 1 and 10 TeV electrons with the same primary
vertex, direction, detector and optical data (Geant4 seed 42). The shower
realization changes with energy. Restricting each comparison to the same
fifteen OMs as the 100 GeV group gives:

| Energy | Photon suppression | Photon runs | Fast >=2 / MC | Effective weighted hits |
|---|---:|---:|---:|---:|
| 100 GeV | 1 | 16 | 1.098 ± 0.036 | 948 |
| 1 TeV | 1 | 8 | 1.013 ± 0.015 | 4847 |
| 10 TeV | 10 | 4 | 0.997 ± 0.020 | 2462 |

Here the errors use the sum of squared photon weights across all runs,
divided by the squared run count for the variance of the mean. They are
one-standard-error estimates and need not agree with a small sample's
run-spread estimate. The fast charges were reevaluated only at zero
frequency, without time bins or changes to production settings. For the
energy-dependent nearest-step 20–50 m groups, which contain sixteen OMs at
1 and 10 TeV, the corresponding ratios are 1.014 ± 0.014 and 0.988 ± 0.019.
The +10% excess is therefore not persistent across these energies.

The NTSim generator's general default is suppression 1000, but
`photon_mc.py` explicitly sets it to 1 unless overridden; the saved run
metadata confirms the values above. Poisson sampling divides the mean
photon count by the suppression factor and compensates each photon weight
by that factor, including its wavelength-dependent Cherenkov factor.
Suppression increases variance without changing the expected charge.
Consequently the 10 TeV sample has less effective information than the
1 TeV sample despite its higher energy. The Geant4 propagator's separate
suppression setting is inactive here because Geant4 optical production is
disabled; the NTSim generator produces the photons from the saved tracks.

The reference samples wavelength continuously, scores the first entry on
the supplied sphere and continues higher collision orders by compensated
roulette, with no finite order cutoff. Its first-order charge is
1.3982 ± 0.0083 pe, consistent with the saved MC 1.3940 pe. Independent
analytic tests check its HG-cap probability, first-collision integral and
all-order collision normalization.

Addressed numerical and geometry controls exclude the following as causes
of a 10% group shift:

* replacing the four preview charges by detailed charges changes the group
  by about 0.0004%; the preview charges themselves are less than 0.3% of it;
* halving the source cells changes the group by about 0.0004%; increasing
  the azimuthal band from 4 to 8 changes it by 0.033%; using all 32 physical
  wavelength bands instead of the fold agrees within 4e-8 relative;
* a rebuilt single-band kernel matches its prepared counterpart; doubling
  the k cutoff is negligible at the three checked receivers;
* increasing source degree to 128 and scattering degree to 96 changes the
  brightest OM by about -1.4 to -1.6% in the three node bands. This small
  angular truncation effect remains distinct from the alleged 10% bias;
* 31,353 weighted control rays through the actual NTSim tracer have no
  missing intersections or mislabelled orders. Detector response without
  absorption agrees within 3e-12. With physical absorption and a nonzero
  emission-time offset the relative difference is below 9e-10; entry times
  differ by less than 2e-6 ns. Earlier hits on other OMs remove 0.0067%
  of their weight. Optical coefficients agree to floating-point precision;
* the original MC's finite trajectory length has a conservative missing-tail
  bound below 6.4e-11 pe here, using the detected source yield and maximum
  albedo 0.2447. No source is near the 3 m table boundary and this event has
  no delayed-light groups.

No gain correction, event normalization or slower production calculation
was introduced. This addressed result does not validate all energies,
geometries or the remaining surface-reference change.

### Photon Monte Carlo over energies, particles and geometries

Registry idea `photon-mc-matrix` (VM measurement 2026-10-22, fast routes
before the coarse order-1 correction below):
the default routes (`EventTransport`) against all runs of NTSim's photon Monte
Carlo of the same Geant4 event (`experiments/photon_mc.py --orders`: photon
yield per true step length, band 350-600 nm, 30 scatterings, seeded runs; the
10 TeV events with `photon_suppression` 10). LightHit/MC of the total charge
and of each scattering order (the MC order of a hit is its number of
scatterings); the error is the run-to-run spread over sqrt(runs). A distance
bin with more than 0.1 % of the charge fails when |ratio - 1| > max(2 sigma, 3 %).

| Event | MC runs | Total | Order 0 | Order 1 | Order >=2 | Failed bins |
|---|---:|---|---:|---:|---:|---|
| e 10 GeV | 32 | 1.013 +- 0.023 | 1.049 | 0.977 | 0.992 | none |
| e 100 GeV | 16 | 0.989 +- 0.010 | 0.974 | 0.985 | 1.036 | none |
| e 100 GeV, going down | 16 | 1.010 +- 0.011 | 0.996 | 1.046 | 0.999 | none |
| e 100 GeV, 80 m outside cluster 1 | 16 | 0.969 +- 0.026 | 1.008 | 0.944 | 0.970 | none |
| e 1 TeV | 8 | 0.988 +- 0.004 | 0.983 | 0.989 | 0.999 | none |
| e 10 TeV | 4 | 0.985 +- 0.007 | 0.975 | 0.992 | 1.000 | none |
| pi+ 10 GeV | 32 | 1.035 +- 0.030 | 1.060 | 1.064 | 0.921 | none |
| pi+ 100 GeV | 16 | 0.985 +- 0.010 | 0.986 | 0.997 | 0.959 | 50-100 m: 0.964 +- 0.015 |
| pi+ 1 TeV | 8 | 0.992 +- 0.005 | 0.992 | 0.989 | 0.996 | none |
| mu 100 GeV | 16 | 1.012 +- 0.026 | 1.001 | 1.027 | 1.024 | none |
| mu 1 TeV | 8 | 1.006 +- 0.017 | 0.995 | 1.032 | 0.991 | 100-150 m (0.4 % of the charge): 1.118 +- 0.021 |
| mu 10 TeV | 4 | 0.965 +- 0.006 | 0.941 | 0.979 | 1.073 | 0-20 m: 0.959 +- 0.012; 50-100 m: 0.922 +- 0.025 |
| nu_e CC | 16 | 0.990 +- 0.010 | 0.975 | 0.995 | 1.023 | none |
| nu_mu CC | 8 | 0.995 +- 0.006 | 0.998 | 0.979 | 1.010 | none |

What changed to get here (2026-10-21/22), each measured on these events:

* OMs below the threshold of the muon route kept the scattered charge of the
  screening preview, which takes the largest OM acceptance; as estimates they
  were temporarily multiplied by its isotropic mean (factor 0.375). Those
  measurements retain that approximation. A complete angular calculation
  was tested separately and its cost rejected for the default route. The 100 GeV muon went from 1.061
  to 1.034 of the MC, the 1 TeV muon from 1.022 to 0.998; at 50-150 m order 1
  went from 1.4-2.8 to 0.97-1.06 of the MC.
  A full-OM control on the same 100 GeV muon and exactly the same input
  hashes (before the surface-geometry change) gave 1.0103 +- 0.0260 of the MC,
  with no failed distance bins. On one EPYC 7542 thread it took 2109.76 s
  instead of 109.35 s (19.29 times); peak RSS was 4982 instead of 3621 MiB.
  Direct light was identical. The angular calculation is thus substantially
  more expensive, even though the event's total charge changes little.
* The coarse order-1 screen lost directional detail: on the 100 GeV
  electron, changing only the angular pixel resolution produced ratios
  0.77-0.90 on representative OMs; the spatial-cell change was near unity.
  The corrected coarse pass integrates the angular spread with two positive
  radial nodes and refines broad pixels only near the receiver direction.
  It retains the spatial coarse grid. Event scaling and its [0.5, 2] clamp
  are removed; the detailed solver is unchanged (Coarse order 1 below).
* These order-0 measurements used a sphere within 50 m and at every distance
  for small sources. Since 2026-10-23 supplied physical radii are used at
  every distance and source size, independently of collection area; the
  old distance/source-size switches have been removed.

In those measurements, order 0 of the 10 TeV muon is 0.93-0.95 of the MC
within 50 m of the track (+- 1.0-1.3 %), that of the 10 TeV electron 0.975;
order 0 of the 10 GeV showers is 1.06-1.12 at 20-50 m (+- 6 %, 2 sigma). About
1-1.5 % of every comparison is the attenuation reference (section Order 0 near emitters).
The addressed higher-statistics follow-up below no longer reproduces the
muon deficit. These measurements preceded the first-entry order-0 route and
the separately prepared scattered surface kernels; they do not validate
every high-energy case on the new receiver convention.

What the 10 TeV order-0 deficit is not (checks of 2026-10-22, order 0 of the
OMs within 50 m computed directly on the steps, `ballistic_interval`, removed since):

* the distance/source-size switching policy: point, the leading-order sphere
  window within 20 or 50 m, and that window everywhere give the same
  0.94-0.95. This does not exclude the centre-ray and leading-window
  approximations shared by those tests; actual boundary rays need a separate
  control;
* photon suppression: the 1 TeV electron with `photon_suppression` 10 against
  the runs with 1 (8 runs each, same Geant4 event) gives order 0 at 20-50 m
  1.003 +- 0.021 and total 0.998 +- 0.017;
* the photon yield of the steps: NTSim takes `max(step length, chord)`;
  older LightHit inputs used the stored step length. They differ on 0.05 %
  of the steps and change no event's yield by more than 1e-5. The bridge now
  uses the same maximum as NTSim;
* the quadrature: Gauss order 32 (instead of 8) with relative tolerance
  1e-9 changes the 123.6 pe of these OMs by 1e-8;
* the muon's own light: 0.9 of the 124 pe of order 0 within 50 m of the
  10 TeV muon; the rest comes from its secondaries. The deficit lies on a few
  bright OMs (OM 1241 at 14.6 m: 59.2 against 63.5 +- 1.3 pe; OM 1206 at
  26.8 m: 9.95 against 10.89 +- 0.27) in the first 10 ns of the pulse.

Timing of order 0: on the OMs within 50 m LightHit's direct light arrives
0.56 ns (1 TeV electron) and 0.69 ns (1 TeV pion) later on average than the
MC's. The MC records a hit where the photon enters the OM sphere, LightHit
at the OM centre; over the cross-section the mean depth is 2/3 of the
radius, (2/3) 0.216 m x n_g / c = 0.66 ns. In 10 ns bins this moves 2-5 %
of the peak bin to the next one; the charges are not affected beyond the
attenuation reference.

Particle charge: NTSim's Monte Carlo uses the Frank-Tamm yield of charge 1
for every charged track; LightHit multiplies by the charge squared. They
differ only for nuclear fragments, mostly below the Cherenkov threshold.

## Finite receiver cost and 10 TeV follow-up (2026-10-23)

The default now uses the supplied sphere at every distance and source size.
Limiting-cone distances reject impossible pairs before trigonometric support
calculations; on the saved 100 GeV electron, all 311,850 eligible pairs are
unchanged and their construction takes 0.366 instead of 2.427 s on Mac,
one thread. Exact linear QE times log-linear transmission uses 45 spectral
panels instead of 172 verified cubic subdivisions. The all-sphere direct
charge takes 2.79 instead of 8.93 s; with bins, 3.76 s. The complete warmed
fast shower route takes 10.68 s against 8.90 s with the old switches
(+1.78 s). Its same 27 active OMs retain bitwise identical scattered charges,
bins and spectra. The finite window changes summed order 0 from 2.935735
to 2.911354 pe. Attenuation and time still use the centre ray.

For the 10 TeV muon, the three largest families were compared with independent
first-flight photon samples without suppression (four runs per family).
Family 8495's saved sample was reused; only families 24125 and 8904 were
resampled. Registered photons agree with their emission cone, physical
sphere, arrival time and PE weight to roundoff. For family 24125 the old
MC charge of 8.202 pe becomes 7.397 +- 0.151 pe (error from squared hit
weights); reweighted to the central reference it is 7.316 pe, versus 7.313
in LightHit. The other two families agree within 1.5 sigma per illuminated
OM at that same reference.

Using the higher-statistics samples for these three families and the
original first-flight samples for the rest, all 24 OMs within 50 m give:

| Distance | OMs | LightHit / MC, order 0 | Ratio error from four complete stratified runs |
|---|---:|---:|---:|
| 0-20 m | 3 | 0.9742 | 0.0106 |
| 20-50 m | 21 | 1.0033 | 0.0126 |
| 0-50 m | 24 | 0.9867 | 0.0112 |

Both original distance bins pass the unchanged `max(2 sigma, 3%)` criterion,
even before the glass-reference correction. Only direct light on these
24 OMs was recomputed, in 57.4 s including initial compilation; no complete
all-order 10 TeV event was rerun. On the three brightest OMs the previously
converged actual-boundary control gives 0.9874 of the stratified MC
(-0.84 sigma using squared hit weights). These controls support an upward
fluctuation of the old sparse MC together with the reference-point difference;
they do not establish the accuracy of every order and geometry.

## Fast angular preview (2026-10-23)

Unselected muon OMs now use ten arrival-direction moments of the positive
fluence atlas, contracted with the actual cubic acceptance, instead of the
isotropic factor. The scalar density, sampling spread and selection score
are bitwise unchanged. On `muon-100GeV-run0`, the same 28 of 1440 OMs are
evaluated in detail; their charges, spectra and bins, and every OM's direct
charge are bitwise unchanged.

An addressed check evaluates only the eight strongest unselected OMs in
detail. The error measure is `sum(abs(estimate-detail))/sum(detail)`:

| Order | Previous isotropic estimate | Arrival-direction moments | Largest individual relative error with moments |
|---|---:|---:|---:|
| 1 | 62.50 % | 2.54 % | 13.14 % (6.47e-6 pe) |
| >=2 | 58.65 % | 1.25 % | 3.96 % |

These are checks against the detailed route, not new photon MC measurements.
Histogram, source-grouping, beta-interpolation and sampling errors remain.
Five alternating warmed preview calls on Mac, one thread, give median
0.450 s for the scalar preview and 1.478 s with the angular estimate
(+1.028 s). Whole-event measurements were 77.99 s before and 68.56 s after;
the unchanged detailed solver accounts for most of that variation, so this
does not establish a speedup. The atlas file grows from 4.48 to 26.78 MB;
the detailed track atlases need no rebuild.

## Reported during development (LightHit 0.3.0a1, not reproduced)

NTSim/Geant4 events in five Baikal-GVD clusters (1440 OMs), one CPU thread,
after Numba compilation. Errors are relative to calculations on the original
Geant4 steps or to a finer source basis, not to photon Monte Carlo.

| Event | Time |
|---|---:|
| electron 100 GeV | 5.5-6.4 s |
| electron 1 TeV | 42 s |
| pi+ 100 GeV | 21 s |
| nu_e CC (e 70 + pi 25 + p 5 GeV) | 14 s |
| muon 100 GeV / 1 TeV | 11 / 10 s |
| nu_mu CC (mu 800 + pi 150 + p 50 GeV) | 73 s |

* Order 0 is exact on the Geant4 steps over the continuous spectrum. A
  nine-wavelength quadrature underestimated it by about 9% for showers (up to
  100% on single OMs).
* Order 1 (grouped, fused bands) against original-step integration: bin L1 at
  most 3.3% (100 GeV) and 3.1% (1 TeV), charge bias below 0.6%. This is the
  largest numerical error of the shower calculation.
* Order >=2 against a finer basis: at most 0.15% bin L1 on 100 GeV electrons,
  0.4% at 1 TeV, 1% on a hadronic shower.
* Hadronic showers emit about 3% of their light 50 ns to milliseconds late;
  that light is read on its own shifted clock or counted in the charge only.

## Reproducible comparison with photon Monte Carlo

`examples/LightHit/lighthit-in-ntsim.ipynb` in NTSim (section 2) runs one
Geant4 event (100 GeV electron) through `LightHitTransport` and through
NTSim's `CherenkovGenerator` -> `MCPhotonPropagator` (up to 30 scatterings,
full photon statistics) -> `SmartRayTracer`; it is the event of
`wavelength-quadrature/mc-electron-100GeV-*`. On the water grid of
2026-10-19 (32 wavelength nodes) LightHit gives 6.25 pe in a few seconds
(6.08 pe on the old grid, 5.89 pe with nine nodes); the Monte Carlo of the
notebook run gave 5.95 +- 0.23 pe in about 5 minutes and the registry's run
of the same event 6.33 +- 0.25 pe, together 6.12 +- 0.17 pe (LightHit/MC
1.02 +- 0.03; the attenuation reference makes the Monte Carlo 1-1.4 % higher).
The brightest OM, 13206: LightHit 1.63 pe, Monte Carlo 1.77 +- 0.14 pe in
the notebook run and 1.59 +- 0.13 pe in the registry run. Single Monte-Carlo
runs scatter by their quoted errors; LightHit returns the same numbers every
time.
