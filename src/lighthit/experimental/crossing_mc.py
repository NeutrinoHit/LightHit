r"""Surface-crossing Monte Carlo for an isotropic flash, in plain NumPy.

Why
---
This is a second, independent sampler next to :mod:`shell_mc`. The difference
is the estimator, not only the code. ``shell_mc`` integrates track length
inside a shell of finite width and divides by its volume, so its answer carries
a shell-width bias that has to be refined away. Here every crossing of an
infinitely thin sphere is found analytically, and the classical surface
estimators are accumulated:

    scalar fluence   ``Q(r) = (1 / (4 pi r**2 N)) sum_c w_c / |mu_c|``
    outward current  ``F(r) = (1 / (4 pi r**2 N)) sum_c w_c sign(mu_c)``

with ``N`` the number of emitted photons, the sum over all crossings ``c`` of
all ``N`` histories, ``w_c = exp(-mu_a S_c)`` the survival weight at the path
``S_c`` of the crossing, and ``mu_c`` the cosine between the photon direction
and the outward normal at the crossing. Both inward and outward crossings count. A photon that
re-enters contributes again. For an isotropic flash the surface average equals
the radial scalar fluence, which is the thin-shell limit of the volume average.
First-entry probabilities would miss repeated contributions.

Absorption is carried as the weight ``exp(-mu_a S)`` on the accumulated path
``S``, so one set of trajectories serves several absorption coefficients and
the derivative identity ``d<f>/d mu_a = -Cov(f, S)`` can be checked on the same
paths rather than across independent runs. Here ``<f> = sum f w / sum w`` is
the weight-normalised mean of an observable ``f`` and
``Cov(f, S) = <f S> - <f><S>`` is taken under the same weight; the tallied
sums ``weight``, ``weight_cosine``, ``weight_path`` and ``weight_cosine_path``
give ``<f>`` and ``Cov`` for ``f = mu_c``. (The fluence itself has the
derivative ``-sum w S``, not ``-Cov``.) Flights are sampled with the scattering
coefficient alone, and directions turn with the Henyey-Greenstein kernel by
exact inversion.

Nothing here imports the angular solver, the cache, the eigenmodes or Numba.
The ``1/|mu|`` weight has a heavy tail at grazing crossings, so batch spreads
can underestimate uncertainty when rare near-tangent events are absent.
Crossings with ``|mu_c| <= 1e-12`` are dropped to avoid dividing by a round-off
zero. The crossing density is proportional to ``|mu_c|``, so ``w / |mu_c|`` is
uniform in ``mu_c`` and the dropped part is a fraction of about ``1e-12`` of
the fluence.

Notation
--------
===================  ===================================  ====================================
Symbol               Code                                 Meaning
===================  ===================================  ====================================
:math:`r,S,t`        ``radius_m, path_m, distance_m``     Radius and path lengths, m
:math:`\mu_s,\mu_a`  ``scattering_per_m, absorptions``    Coefficients, 1/m (``absorptions``
                                                          is the public argument; inside it is
                                                          ``absorptions_per_m``)
:math:`\mu_c`        ``cosine``                           Outward radial cosine at a crossing
:math:`\mu`          ``cosines``                          Cosine of the scattering angle
:math:`w`            ``weight``                           Attenuation before the cosine factor
:math:`N`            ``photons_per_batch``                Emitted photons per batch
===================  ===================================  ====================================

The coefficients :math:`\mu_s,\mu_a`, the crossing cosine :math:`\mu_c` and the
scattering cosine :math:`\mu` are three different quantities.

Method
------
1. Set each initial position to the origin and direction to +z, using symmetry.
2. Sample a scattering flight of mean length :math:`1/\mu_s` up to the path cap.
3. Solve :math:`|p+td|^2=r^2` for both roots in the half-open flight.
4. Tally :math:`e^{-\mu_a S}/|\mu_c|` and its cosine, path and cosine-path moments.
5. Advance, discard paths at the cap and turn the remaining rays; refuse
   photons still alive after ``max_collisions`` flights.
6. Normalize by initial photon count and :math:`4\pi r^2`.

See ``docs/experimental.md``.
"""
from dataclasses import dataclass
from typing import Iterator, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["crossing_estimate", "mean_cosine", "MeanCosine", "ORDER_LABELS", "OBSERVABLES"]

ORDER_LABELS = ("zero", "one", "two_or_more")
OBSERVABLES = ("weight", "weight_cosine", "weight_path", "weight_cosine_path")


_MULTIPLE_SCATTERING = ORDER_LABELS.index("two_or_more")
# Below this |g| the HG inverse is replaced by the isotropic 2u - 1. Just above
# it, 1 + g^2 - z^2 is a difference of nearly equal numbers and the cosine has
# an error of about eps/|g| (eps = 2.2e-16), i.e. 2e-4 at g = 1e-12.
_ISOTROPIC_LIMIT = 1e-12
# Crossings with |mu_c| at or below this are dropped from the 1/|mu_c| tally.
# The tallied w/|mu_c| is uniform in mu_c, so the dropped share of the fluence
# is about this value; the cut only avoids dividing by a round-off zero.
_MIN_CROSSING_COSINE = 1e-12
# The helper axis is z when |d_z| < 0.9, else x. Then |d x helper| >= sqrt(1 - 0.9**2)
# = 0.44 in both branches, so the cross product never vanishes. Any value in
# (0, 1) works; 0.9 keeps the cross product well away from zero.
_TANGENT_AXIS_SWITCH = 0.9


@dataclass
class _Photons:
    """The live photons at the start of a flight.

    Attributes
    ----------
    position_m : ndarray, shape (N, 3)
        Position in m.
    direction : ndarray, shape (N, 3)
        Unit direction.
    path_m : ndarray, shape (N,)
        Accumulated path ``S`` in m.
    order : ndarray, shape (N,)
        Number of scatterings before the current flight.
    """
    position_m: np.ndarray
    direction: np.ndarray
    path_m: np.ndarray
    order: np.ndarray


@dataclass(frozen=True)
class _Crossings:
    """Crossings of one sphere found for one root of the flight equation.

    Attributes
    ----------
    photon : ndarray, shape (K,)
        Index into the live photons.
    distance_m : ndarray, shape (K,)
        Distance ``t`` along the current flight in m.
    cosine : ndarray, shape (K,)
        Outward radial cosine ``mu_c``.
    """
    photon: np.ndarray
    distance_m: np.ndarray
    cosine: np.ndarray


def _henyey_greenstein_cosines(rng: np.random.Generator, g: float, size: int) -> np.ndarray:
    """HG inverse: mu = (1 + g*g - z*z)/(2*g), z = (1 - g*g)/(1 - g + 2*g*u).

    Use the isotropic limit 2*u - 1 near g = 0, where the difference loses
    precision. Clip round-off to the physical cosine range.
    """
    uniform = rng.random(size)
    if abs(g) < _ISOTROPIC_LIMIT:
        return 2 * uniform - 1
    z = (1 - g * g) / (1 - g + 2 * g * uniform)
    return np.clip((1 + g * g - z * z) / (2 * g), -1.0, 1.0)


def _turn(rng: np.random.Generator, directions: np.ndarray, g: float) -> np.ndarray:
    """Rotate each unit direction by an HG polar angle and a uniform azimuth.

    d' = mu d + sqrt(1 - mu**2) (cos(phi) e1 + sin(phi) e2), where
    e1 is the normalized cross product of d and the helper, and e2 = d x e1.
    The switch keeps the first cross product away from zero.
    """
    cosines = _henyey_greenstein_cosines(rng, g, len(directions))
    sines = np.sqrt(np.maximum(1 - cosines ** 2, 0.0))
    phis = 2 * np.pi * rng.random(len(directions))
    helper = np.zeros_like(directions)
    far_from_z = np.abs(directions[:, 2]) < _TANGENT_AXIS_SWITCH
    helper[far_from_z, 2] = 1.0
    helper[~far_from_z, 0] = 1.0
    first = np.cross(directions, helper)
    first /= np.linalg.norm(first, axis=1)[:, None]
    second = np.cross(directions, first)
    return (cosines[:, None] * directions
            + sines[:, None] * (np.cos(phis)[:, None] * first
                                + np.sin(phis)[:, None] * second))


def _crossing_inputs(absorptions, radii_m, scattering_per_m, g, max_path_m,
                     photons_per_batch, batches, max_collisions):
    """Check the inputs and return absorptions (1/m) and radii (m) as 1-D arrays."""
    absorptions_per_m = np.atleast_1d(np.asarray(absorptions, float))
    radii = np.atleast_1d(np.asarray(radii_m, float))
    if (not np.isfinite(absorptions_per_m).all() or np.any(absorptions_per_m < 0)
            or not np.isfinite(radii).all() or np.any(radii <= 0)):
        raise ValueError("Absorptions must be nonnegative and radii positive")
    if not np.isfinite(scattering_per_m) or scattering_per_m <= 0 or not -1 < g < 1:
        raise ValueError("Require positive scattering and -1 < g < 1")
    if max_path_m <= radii.max():
        raise ValueError("max_path_m must exceed every radius")
    for value in (photons_per_batch, batches, max_collisions):
        if not isinstance(value, (int, np.integer)) or value < 1:
            raise ValueError("Counts must be positive integers")
    return absorptions_per_m, radii


def _sphere_crossings(photons, flight_m, radius_m, p_dot_d, p_squared) -> Iterator[_Crossings]:
    """Yield the two roots t = -p.d +/- sqrt((p.d)^2 - |p|^2 + r^2).

    The right endpoint of the flight belongs to the next flight. A tangent
    contact has a double root and crosses neither inward nor outward.
    """
    discriminant = p_dot_d ** 2 - p_squared + radius_m ** 2
    valid = discriminant > 0
    root = np.sqrt(np.where(valid, discriminant, 0.0))
    for signed_root in (-root, root):
        distance_m = -p_dot_d + signed_root
        hit = valid & (distance_m >= 0) & (distance_m < flight_m)
        if not np.any(hit):
            continue
        where = np.flatnonzero(hit)
        point_m = photons.position_m[where] + distance_m[where, None] * photons.direction[where]
        cosine = np.einsum("ij,ij->i", point_m, photons.direction[where]) / radius_m
        keep = np.abs(cosine) > _MIN_CROSSING_COSINE
        yield _Crossings(photon=where[keep], distance_m=distance_m[where][keep], cosine=cosine[keep])


def _tally(sums, crossings, photons, absorptions_per_m):
    """Accumulate the common fluence weight times the four observables."""
    photon = crossings.photon
    cosine = crossings.cosine
    cosine_magnitude = np.abs(cosine)
    path_m = photons.path_m[photon] + crossings.distance_m
    order_bin = np.minimum(photons.order[photon], _MULTIPLE_SCATTERING)
    observables = {
        "weight": np.ones_like(cosine),
        "weight_cosine": cosine,
        "weight_path": path_m,
        "weight_cosine_path": cosine * path_m,
    }
    for i, absorption_per_m in enumerate(absorptions_per_m):
        fluence_weight = np.exp(-absorption_per_m * path_m) / cosine_magnitude
        for j, name in enumerate(OBSERVABLES):
            np.add.at(sums[i, :, j], order_bin, fluence_weight * observables[name])


def _advance_and_turn(photons, flight_m, max_path_m, rng, g):
    """Step 5: move by the flight, drop paths at the cap, turn the rest by HG."""
    position_m = photons.position_m + flight_m[:, None] * photons.direction
    path_m = photons.path_m + flight_m
    alive = path_m < max_path_m
    direction = photons.direction[alive]
    if len(direction):
        direction = _turn(rng, direction, g)
    return _Photons(position_m=position_m[alive], direction=direction,
                    path_m=path_m[alive], order=photons.order[alive] + 1)


def _sample_batch(sums, *, rng, count, scattering_per_m, g, absorptions_per_m, radii_m,
                  max_path_m, max_collisions):
    """Run one batch of histories (method steps 1-5).

    Adds the unnormalised crossing sums into ``sums``, shape
    (absorptions, radii, orders, observables), in place. Raises RuntimeError
    if a photon is alive after ``max_collisions`` flights.
    """
    # 1. Emit along z, using spherical symmetry.
    photons = _Photons(position_m=np.zeros((count, 3)),
                       direction=np.tile(np.array([0.0, 0.0, 1.0]), (count, 1)),
                       path_m=np.zeros(count), order=np.zeros(count, dtype=np.int64))
    for _ in range(max_collisions):
        if not len(photons.path_m):
            break
        # 2. Sample flights.
        flight_m = rng.exponential(1 / scattering_per_m, len(photons.path_m))
        flight_m = np.minimum(flight_m, max_path_m - photons.path_m)
        p_dot_d = np.einsum("ij,ij->i", photons.position_m, photons.direction)
        p_squared = np.einsum("ij,ij->i", photons.position_m, photons.position_m)
        for i, radius_m in enumerate(radii_m):
            # 3. Find both inward and outward passages through the radius.
            crossings = _sphere_crossings(photons=photons, flight_m=flight_m, radius_m=radius_m,
                                          p_dot_d=p_dot_d, p_squared=p_squared)
            # 4. Tally each surviving crossing in its collision order.
            for crossing in crossings:
                _tally(sums=sums[:, i], crossings=crossing,
                       photons=photons, absorptions_per_m=absorptions_per_m)
        # 5. Advance and turn the live photons.
        photons = _advance_and_turn(photons=photons, flight_m=flight_m, max_path_m=max_path_m,
                                    rng=rng, g=g)
    # The path cap ends a history with the known weight exp(-mu_a * max_path_m);
    # the collision cap is a guard only. A photon still alive at it would lose
    # its later crossings without trace, a bias of unknown size.
    if len(photons.path_m):
        raise RuntimeError(f"{len(photons.path_m)} photons are still alive after "
                           f"max_collisions = {max_collisions} flights; raise max_collisions")


def crossing_estimate(*, scattering_per_m: float = 0.022, g: float = 0.9,
                      absorptions: ArrayLike = (0.02, 0.07), radii_m: ArrayLike = (20.0, 80.0),
                      photons_per_batch: int = 20000, batches: int = 8, max_path_m: float = 1000.0,
                      seed: int = 20260917, max_collisions: int = 4000) -> np.ndarray:
    """Per-batch crossing sums. Axes: batch, absorption, radius, order, observable.

    The observables are the four sums the fluence, the current and the
    path-covariance identity need: ``w``, ``w mu_c``, ``w S`` and ``w mu_c S``,
    each already divided by ``|mu_c|`` and by ``4 pi r**2 N`` (``N`` =
    ``photons_per_batch``). For ``sum = crossing_estimate(...)``, the scalar
    fluence of order ``o`` is therefore ``sum[..., o, 0]`` and its
    flux-weighted mean radial cosine is ``sum[..., o, 1] / sum[..., o, 0]``.

    Parameters
    ----------
    scattering_per_m, absorptions : float, array_like
        Scattering (positive) and absorption (nonnegative), in 1/m. The
        defaults are the public test water of :func:`lighthit.synthetic_medium`
        (:math:`\\mu_s = 0.022` /m, :math:`g = 0.9`) with the absorptions
        0.02 and 0.07 /m: the first is the value at 450 nm of the synthetic
        spectral fixture (``docs/synthetic-demo.md``), the second that of
        ``synthetic_medium``. They are no calibration.
    g : float
        Mean scattering cosine in (-1, 1).
    radii_m : array_like
        Positive sphere radii in m.
    photons_per_batch, batches : int
        Histories per batch and number of independently seeded batches.
    max_path_m, max_collisions : float, int
        Stop a history at this path length in m; later crossings are
        omitted, and the surviving weight there is exp(-mu_a * max_path_m),
        unity at zero absorption. ``max_collisions`` bounds the number of
        flights; a photon still alive at it raises RuntimeError instead of
        being dropped. Default ``max_path_m = 1000``: the weight left at the
        cap is exp(-0.02 * 1000) = 2e-9 for the smaller default absorption,
        negligible. Default ``max_collisions = 4000``: a history of 1000 m has
        on average mu_s * 1000 = 22 flights, so 4000 is far in the Poisson
        tail and serves as a guard only.
    seed : int
        Initial seed, incremented for each batch. The value is arbitrary but
        fixed, so that runs reproduce.

    Returns
    -------
    ndarray
        Shape (batches, absorptions, radii, 3, 4). Fluence and current
        are in 1/m^2 per photon, the path moments in 1/m per photon.

    Example
    -------
    The order-zero current equals the fluence because every primary ray
    crosses head on.

    >>> sums = crossing_estimate(radii_m=[1.], photons_per_batch=4, batches=2,
    ...                          max_path_m=2.)
    >>> np.array_equal(sums[..., 0, 0], sums[..., 0, 1])
    True

    With negligible scattering every photon crosses r = 1 m unscattered, so
    the order-zero fluence per photon is exp(-0.02 * 1) / (4 pi) = 0.078002
    per m^2:

    >>> sums = crossing_estimate(scattering_per_m=1e-9, absorptions=[0.02],
    ...                          radii_m=[1.], photons_per_batch=4, batches=1)
    >>> round(float(sums[0, 0, 0, 0, 0]), 6)
    0.078002
    """
    absorptions_per_m, radii = _crossing_inputs(
        absorptions=absorptions, radii_m=radii_m, scattering_per_m=scattering_per_m, g=g,
        max_path_m=max_path_m, photons_per_batch=photons_per_batch, batches=batches,
        max_collisions=max_collisions,
    )
    sums = np.zeros((int(batches), len(absorptions_per_m), len(radii),
                     len(ORDER_LABELS), len(OBSERVABLES)))
    area_m2 = 4 * np.pi * radii ** 2
    for b, batch_sums in enumerate(sums):
        # Steps 1-5: one batch of histories (_sample_batch).
        _sample_batch(
            batch_sums, rng=np.random.default_rng(int(seed) + b), count=int(photons_per_batch),
            scattering_per_m=scattering_per_m, g=g, absorptions_per_m=absorptions_per_m,
            radii_m=radii, max_path_m=max_path_m, max_collisions=int(max_collisions),
        )
        # 6. Normalize in the order photon count, then area.
        batch_sums /= int(photons_per_batch)
        batch_sums /= area_m2[None, :, None, None]
    return sums


class MeanCosine(NamedTuple):
    """Mean radial cosine and its paired-batch standard error.

    A tuple, so that ``mean, error = mean_cosine(...)`` unpacks.

    Attributes
    ----------
    mean : ndarray
        Flux-weighted mean radial cosine, dimensionless, shape of the axes
        between the batch axis and the (order, observable) axes.
    standard_error : ndarray
        Its standard error, same shape.
    """
    mean: np.ndarray
    standard_error: np.ndarray


def mean_cosine(batch_data: np.ndarray, order: int = _MULTIPLE_SCATTERING) -> MeanCosine:
    """Flux-weighted mean radial cosine of one scattering order, with an error.

    The ratio of ensemble means is formed first, then the batch spread of the
    residual gives the standard error: the two sums are strongly correlated, so
    a naive error on each separately would be wrong. In formulas, with
    ``W`` the ``weight`` sum and ``C`` the ``weight_cosine`` sum of each batch,
    ``B`` batches and ``<.>`` the mean over batches,

        mean = <C> / <W>
        SE   = std_{ddof=1}(C - mean W) / (sqrt(B) <W>)

    the delta-method error of a ratio estimator.

    Parameters
    ----------
    batch_data : ndarray, shape (batches, ..., 3, 4)
        The result of :func:`crossing_estimate`.
    order : int
        Scattering order 0, 1 or 2 (2 = two or more scatterings); default 2.

    Returns
    -------
    MeanCosine
        ``mean`` and ``standard_error``, arrays of shape (...). Order 0 gives
        mean 1 and error 0, since primary rays cross head on. A batch sum
        ``W = 0`` gives nan.

    Example
    -------
    >>> sums = np.array([[[2., 1., 0., 0.]], [[4., 2., 0., 0.]]])
    >>> float(mean_cosine(sums, order=0).mean)
    0.5
    """
    weight = batch_data[..., order, 0]
    weighted_cosine = batch_data[..., order, 1]
    mean = weighted_cosine.mean(axis=0) / weight.mean(axis=0)
    residual = weighted_cosine - mean[None, ...] * weight
    error = residual.std(axis=0, ddof=1) / (np.sqrt(len(weight))
                                            * weight.mean(axis=0))
    return MeanCosine(mean=mean, standard_error=error)
