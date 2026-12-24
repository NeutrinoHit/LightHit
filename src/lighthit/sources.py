r"""Light sources: charged steps with their Cherenkov spectrum, tracks, showers and flashes.

Why
---
Every route of LightHit starts from the light of a source. A charged step
radiates Cherenkov light whose number and cone depend on the phase index
:math:`n(\lambda)`, and the medium gives :math:`n` only per wavelength. Here a
step carries two coefficients that do not depend on the wavelength, and every
band of the transport makes its own spectrum, threshold and cone from them.
The same type, :class:`SpectralLightElements`, holds Geant4 steps
(:class:`G4Shower`), a straight track (:class:`CherenkovTrack`), a synthetic
cascade (:class:`SyntheticShower`), the nodes of a shower
(:mod:`lighthit.shower_nodes`) and the emission cells
(:mod:`lighthit.emission_cells`). An isotropic flash of a laser is
:class:`IsotropicFlash`.

Notation
--------
====================  ==================================  =====================================================
symbol                name in the code                    meaning, unit
====================  ==================================  =====================================================
:math:`\lambda`       ``wavelength_nm``                   wavelength, nm
:math:`n(\lambda)`    ``phase_index``                     phase index of the medium
:math:`n_{ref}`       ``reference_phase_index``           phase index of the frozen cone
:math:`\beta`         ``beta``                            effective velocity of an element, v/c
:math:`c_0, c_2`      ``coefficient0``, ``coefficient2``  spectral coefficients, photons nm
:math:`K`             ``FRANK_TAMM_PREFACTOR_NM_PER_M``   :math:`2\pi\alpha\cdot 10^9`, nm/m
:math:`w`             ``light_at_reference_index``        light at :math:`n_{ref}`, :math:`c_0 + c_2/n_{ref}^2`
:math:`\mathbf{x}_i`  ``midpoints_m``                     midpoint of element :math:`i`, m
:math:`\hat a`        ``direction``                       axis of a source
:math:`n_g`           ``group_index``                     group index
:math:`c`             ``C_VACUUM_M_PER_NS``               speed of light, m/ns
====================  ==================================  =====================================================

Method
------
1. **Spectrum of an element** (:class:`SpectralLightElements`). The
   Frank-Tamm formula for a particle of charge one integrated over the
   element (:mod:`lighthit.g4_source`, step 3) is

   .. math::
       \frac{dN}{d\lambda} = \lambda^{-2}\left(c_0 + \frac{c_2}{n(\lambda)^2}\right),
       \qquad c_0 = K L, \qquad c_2 = -c_0\langle\beta^{-2}\rangle,

   :math:`L` the radiating path in m and :math:`\lambda` in nm. The bracket
   is zero at the threshold :math:`\beta n = 1` and negative below it; the
   transport keeps a band only where it is positive. The cone of the light is
   :math:`\cos\theta_c = 1/(\beta n)`, with :math:`n = n_{ref}` for
   ``cone_model="frozen"`` and :math:`n(\lambda)` for ``"spectral"``.
2. **Fields** (:meth:`SpectralLightElements.field`). The transport takes the
   two terms apart: field 0 with :math:`c_0` photons and field 2 with
   :math:`-c_2` photons, both on the cone of :math:`n`, and subtracts the
   second.
3. **Axis** (:func:`light_axis`). The light-weighted centroid and principal
   axis of the elements.
4. **Placement** (:meth:`SpectralLightElements.placed`). A rotation turns
   the axis onto a given direction, a shift moves the centroid to a given
   point and a delay moves the earliest start to a given time.

Geant4 steps are read in :mod:`lighthit.g4_source`; docs/sources-and-models.md
describes the objects for users.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from .g4_source import (REFERENCE_PHASE_INDEX, STEP_SPREAD, LightElements, SourceContract,
                        step_light, steps_of_rows)
from .hdf5_minimal import read_dataset
from .phase_functions import PhaseFunction
from .track_arrival import earliest_arrival_ns

#: A unit vector :math:`\hat s` is crossed with :math:`\hat x` to get a normal
#: to it unless :math:`|s_x|` exceeds this value, then with :math:`\hat y`; so
#: :math:`|\hat s\times\hat h| \ge \sqrt{1 - 0.9^2} = 0.44` and the
#: normalisation is well conditioned (:func:`_rotation_between`,
#: :func:`lighthit.emission_cells.transverse_basis`).
PARALLEL_COSINE = 0.9

#: Band written into the :class:`~lighthit.g4_source.SourceContract` of a
#: field, nm. Only provenance: the photons of a field are the coefficient of
#: :math:`\lambda^{-2}`, which belongs to no band, and nothing reads it.
FIELD_BAND_NM = (350.0, 610.0)

#: Largest eigenvalue of the position covariance, m^2, below which
#: :func:`light_axis` treats all midpoints as one point: :math:`(10^{-12}` m)^2,
#: above the round-off of coinciding midpoints at coordinates up to 1 km
#: (``np.spacing(1000.0)`` = 1.1e-13 m).
POINT_LIKE_COVARIANCE_M2 = 1e-24


def _unit_vector(value, name: str) -> np.ndarray:
    """``value`` as a finite unit 3-vector; ``name`` is used in the error."""
    vector = np.asarray(value, float)
    if vector.shape != (3,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = np.linalg.norm(vector)
    if norm <= 0:
        raise ValueError(f"{name} must be nonzero")
    return vector / norm


@dataclass(frozen=True)
class LightAxis:
    """Centroid and axis of the light of a source (step 3 of the method).

    Attributes
    ----------
    centre_m : (3,) array
        Light-weighted centroid, m.
    direction : (3,) array
        Unit vector of the principal axis, along the mean direction of the light.
    """
    centre_m: np.ndarray
    direction: np.ndarray


def light_axis(elements: SpectralLightElements) -> LightAxis:
    r"""Centroid and principal axis of a set of light elements.

    The element midpoints :math:`\mathbf{x}_i` are weighted by
    :math:`c_{0,i}` (the light of the element up to the factor
    :math:`1 - \langle\beta^{-2}\rangle/n^2`). With the shares
    :math:`p_i = c_{0,i} / \sum c_0`, the centroid and the position covariance
    are

    .. math::
        \bar{\mathbf{x}} = \sum_i p_i \mathbf{x}_i, \qquad
        C = \sum_i p_i (\mathbf{x}_i - \bar{\mathbf{x}})
                    (\mathbf{x}_i - \bar{\mathbf{x}})^T .

    The axis is the eigenvector of the largest eigenvalue of :math:`C`, turned
    so that :math:`\sum_i p_i\, \hat u_i \cdot \hat a > 0`. If all midpoints
    coincide (all eigenvalues below :data:`POINT_LIKE_COVARIANCE_M2`), the
    axis is the weighted mean direction :math:`\sum_i p_i \hat u_i` itself.

    Parameters
    ----------
    elements : SpectralLightElements
        The elements; their ``coefficient0`` must have a positive sum.

    Returns
    -------
    LightAxis

    Example
    -------
    Two equal elements along z about the origin:

    >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
    >>> axis = light_axis(track.to_elements(step_m=1.0))
    >>> axis.centre_m.tolist(), axis.direction.tolist()
    ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])
    """
    points = elements.midpoints_m
    weight = np.asarray(elements.coefficient0, float)
    share = weight / weight.sum()
    centre = elements.centroid_m

    # covariance C = sum_i p_i (x_i - xbar)(x_i - xbar)^T and its largest eigenvector
    offset = points - centre
    covariance = np.einsum("i,ij,ik->jk", share, offset, offset)
    values, vectors = np.linalg.eigh(covariance)
    if float(np.max(np.abs(values))) <= POINT_LIKE_COVARIANCE_M2:
        axis = np.sum(share[:, None] * elements.direction, axis=0)
    else:
        axis = vectors[:, int(np.argmax(values))]

    # along the light: sum_i p_i u_i . a > 0
    if float(np.sum(share * (elements.direction @ axis))) < 0:
        axis = -axis
    return LightAxis(centre_m=centre, direction=axis / np.linalg.norm(axis))


def _rotation_between(source, target) -> np.ndarray:
    r"""Proper rotation :math:`R` with :math:`R\hat s = \hat t`, the smallest one.

    Rodrigues' formula with :math:`\mathbf{v} = \hat s \times \hat t`,
    :math:`c = \hat s\cdot\hat t`:
    :math:`R = I + [\mathbf{v}]_\times + [\mathbf{v}]_\times^2 (1 - c)/|\mathbf{v}|^2`.
    For opposite vectors, the half turn about an axis normal to :math:`\hat s`,
    :math:`R = 2\hat e\hat e^T - I`.
    """
    source = _unit_vector(source, "source direction")
    target = _unit_vector(target, "target direction")
    cosine = float(np.clip(source @ target, -1.0, 1.0))
    if np.isclose(cosine, 1.0, atol=1e-14):
        return np.eye(3)
    if np.isclose(cosine, -1.0, atol=1e-14):
        # half turn about e normal to s: e from s x (x or y, the one less parallel to s)
        helper = np.array([1.0, 0.0, 0.0])
        if abs(float(source @ helper)) > PARALLEL_COSINE:
            helper = np.array([0.0, 1.0, 0.0])
        axis = np.cross(source, helper)
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    cross = np.cross(source, target)
    skew = np.array([[0.0, -cross[2], cross[1]],
                     [cross[2], 0.0, -cross[0]],
                     [-cross[1], cross[0], 0.0]])
    sine2 = float(cross @ cross)
    return np.eye(3) + skew + skew @ skew * ((1.0 - cosine) / sine2)


@dataclass(frozen=True)
class SourcePose:
    """Where to place a source: its centroid, axis and earliest emission time.

    Attributes
    ----------
    position_m : (3,) array
        Target centroid, m.
    direction : (3,) array
        Target axis; normalised on construction.
    time_ns : float
        Target earliest emission time, ns.

    Example
    -------
    >>> SourcePose([0.0, 0.0, 5.0], [0.0, 0.0, 2.0]).direction.tolist()
    [0.0, 0.0, 1.0]
    """
    position_m: np.ndarray
    direction: np.ndarray
    time_ns: float = 0.0

    def __post_init__(self):
        position = np.asarray(self.position_m, float).copy()
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("position_m must be a finite 3-vector")
        if not np.isfinite(self.time_ns):
            raise ValueError("time_ns must be finite")
        direction = _unit_vector(self.direction, "direction").copy()
        position.setflags(write=False)
        direction.setflags(write=False)
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "direction", direction)


@dataclass(frozen=True)
class IsotropicFlash:
    """An isotropic point flash of light (a calibration laser).

    Give exactly one of ``wavelength_nm`` (a line) and ``spectral_shape``
    (a spectrum, normalised by the transport to ``photons``).

    Attributes
    ----------
    position_m : (3,) array
        Position, m.
    photons : float
        Number of photons emitted.
    wavelength_nm : float or None
        Wavelength of a line, nm.
    spectral_shape : callable or None
        Relative photon density per nm, a function of the wavelength in nm.
    time_ns : float
        Emission time, ns.

    Example
    -------
    >>> IsotropicFlash.monochromatic([0.0, 0.0, 0.0], 1e9, 532.0).wavelength_nm
    532.0
    """
    position_m: np.ndarray
    photons: float
    wavelength_nm: float | None = None
    spectral_shape: Callable[[np.ndarray], np.ndarray] | None = None
    time_ns: float = 0.0

    def __post_init__(self):
        position = np.asarray(self.position_m, float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("position_m must be a finite 3-vector")
        if not np.isfinite(self.photons) or self.photons < 0 or not np.isfinite(self.time_ns):
            raise ValueError("photons must be nonnegative and time_ns finite")
        if (self.wavelength_nm is None) == (self.spectral_shape is None):
            raise ValueError("provide exactly one of wavelength_nm or spectral_shape")
        if self.wavelength_nm is not None and (not np.isfinite(self.wavelength_nm)
                                                or self.wavelength_nm <= 0):
            raise ValueError("wavelength_nm must be positive")
        object.__setattr__(self, "position_m", position)

    @classmethod
    def monochromatic(cls, position_m: ArrayLike, photons: float, wavelength_nm: float, *,
                      time_ns: float = 0.0) -> IsotropicFlash:
        """A flash of one wavelength.

        Parameters
        ----------
        position_m : (3,) array
            Position, m.
        photons : float
            Number of photons.
        wavelength_nm : float
            Wavelength, nm.
        time_ns : float
            Emission time, ns.

        Returns
        -------
        IsotropicFlash

        Example
        -------
        >>> IsotropicFlash.monochromatic([1.0, 2.0, 3.0], 100.0, 450.0, time_ns=5.0).time_ns
        5.0
        """
        return cls(position_m, photons, wavelength_nm=float(wavelength_nm), time_ns=time_ns)


@dataclass(frozen=True)
class DirectedFlash:
    r"""A point flash of one wavelength with any angular law: a laser with a diffuser.

    The source sends :math:`N f(\theta)` photons per steradian at the angle
    :math:`\theta` to its axis.

    Attributes
    ----------
    position_m : (3,) array
        Position, m.
    photons : float
        Number of photons emitted :math:`N`.
    wavelength_nm : float
        Wavelength, nm.
    axis : (3,) array
        Axis of the law; normalised on construction.
    emission : lighthit.phase_functions.PhaseFunction
        The law :math:`f`, 1/sr (:mod:`lighthit.emission`).
    time_ns : float
        Emission time, ns.

    Example
    -------
    >>> from lighthit.emission import LambertianEmission
    >>> laser = DirectedFlash([0.0, 0.0, 0.0], 1e9, 532.0, axis=[0.0, 0.0, 2.0],
    ...                       emission=LambertianEmission())
    >>> laser.axis.tolist()
    [0.0, 0.0, 1.0]
    """
    position_m: np.ndarray
    photons: float
    wavelength_nm: float
    axis: np.ndarray
    emission: PhaseFunction
    time_ns: float = 0.0

    def __post_init__(self):
        position = np.asarray(self.position_m, float)
        axis = np.asarray(self.axis, float)
        for name, vector in (("position_m", position), ("axis", axis)):
            if vector.shape != (3,) or not np.isfinite(vector).all():
                raise ValueError(f"{name} must be a finite 3-vector")
        length = float(np.linalg.norm(axis))
        if length == 0:
            raise ValueError("axis must not be zero")
        if not np.isfinite(self.photons) or self.photons < 0 or not np.isfinite(self.time_ns):
            raise ValueError("photons must be nonnegative and time_ns finite")
        if not np.isfinite(self.wavelength_nm) or self.wavelength_nm <= 0:
            raise ValueError("wavelength_nm must be positive")
        if not isinstance(self.emission, PhaseFunction):
            raise TypeError("emission must be a law of lighthit.emission or a phase function")
        object.__setattr__(self, "position_m", position)
        object.__setattr__(self, "axis", axis / length)


@dataclass(frozen=True)
class SpectralLightElements:
    r"""Straight radiating elements with the two Cherenkov coefficients (step 1).

    Element :math:`i` emits along its chord, uniformly in time from
    ``start_ns`` to ``end_ns``,

    .. math::
        \frac{dN_i}{d\lambda} = \lambda^{-2}\left(c_{0,i} + \frac{c_{2,i}}{n(\lambda)^2}\right)

    photons per nm (:math:`\lambda` in nm), on the cone
    :math:`\cos\theta_c = 1/(\beta_i n)`. For a charge-one particle
    :math:`c_2 = -c_0/\beta^2` on a step of constant :math:`\beta`, and
    :math:`c_2 = -c_0\langle\beta^{-2}\rangle` on a Geant4 step
    (:func:`lighthit.g4_source.step_light`).

    Attributes
    ----------
    start_m, direction : (N, 3) arrays
        Start and direction of the chord; the direction is normalised on
        construction.
    length_m : (N,) array
        Chord length, > 0, m.
    coefficient0 : (N,) array
        :math:`c_0 \ge 0`, photons nm.
    coefficient2 : (N,) array
        :math:`c_2 \le 0`, photons nm, with its negative sign.
    beta : (N,) array
        Effective velocity, > 0.
    start_ns, end_ns : (N,) arrays
        Emission times at the two ends, ns.
    row_index, uid : (N,) int arrays
        Row of the stored data and particle (or family) of every element.
    reference_phase_index : float
        :math:`n_{ref}`, :data:`REFERENCE_PHASE_INDEX` by default.
    provenance : dict or None
        Origin of the elements.
    cone_model : str
        ``"frozen"``: the cone of :math:`n_{ref}` at every wavelength;
        ``"spectral"``: the cone of :math:`n(\lambda)`. The shower, muon and
        event routes need ``"spectral"``.
    direction_kappa : (N,) array or None
        Concentration :math:`\kappa` of a von Mises-Fisher spread of the
        direction about ``direction`` (``inf``: sharp; ``None``: all sharp).
        Geant4 steps get it from their chord over true path
        (:class:`lighthit.g4_source.StepSpread`); the nodes of a shower carry
        that of their component.
    """
    start_m: np.ndarray
    direction: np.ndarray
    length_m: np.ndarray
    coefficient0: np.ndarray
    coefficient2: np.ndarray
    beta: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    row_index: np.ndarray
    uid: np.ndarray
    reference_phase_index: float = REFERENCE_PHASE_INDEX
    provenance: dict | None = None
    cone_model: str = "frozen"
    direction_kappa: np.ndarray | None = None

    def __post_init__(self):
        start = np.asarray(self.start_m, float)
        direction = np.asarray(self.direction, float)
        count = len(start)
        if start.shape != (count, 3) or direction.shape != start.shape or not count:
            raise ValueError("start_m and direction must be nonempty (N,3) arrays")
        arrays = {}
        for name in ("length_m", "coefficient0", "coefficient2", "beta",
                     "start_ns", "end_ns", "row_index", "uid"):
            value = np.asarray(getattr(self, name))
            if value.shape != (count,) or not np.isfinite(value.astype(float)).all():
                raise ValueError(f"{name} must contain one finite value per element")
            arrays[name] = value
        norm = np.linalg.norm(direction, axis=1)
        if (not np.isfinite(start).all() or np.any(norm <= 0)
                or np.any(arrays["length_m"] <= 0) or np.any(arrays["coefficient0"] < 0)
                or np.any(arrays["coefficient2"] > 0) or np.any(arrays["beta"] <= 0)):
            raise ValueError("invalid spectral element geometry or coefficients")
        if self.cone_model not in ("frozen", "spectral"):
            raise ValueError("cone_model must be frozen or spectral")
        if self.direction_kappa is not None:
            kappa = np.asarray(self.direction_kappa, float)
            if kappa.shape != (count,) or np.any(np.isnan(kappa)) or np.any(kappa <= 0):
                raise ValueError("direction_kappa must hold one positive value (or inf) per element")
            object.__setattr__(self, "direction_kappa", kappa)
        object.__setattr__(self, "start_m", start)
        object.__setattr__(self, "direction", direction / norm[:, None])
        for name, value in arrays.items():
            object.__setattr__(self, name, value)

    def __len__(self) -> int:
        """Number of elements."""
        return len(self.length_m)

    @property
    def midpoints_m(self) -> np.ndarray:
        """Midpoint of every chord, ``(N, 3)``, m."""
        return self.start_m + 0.5 * self.length_m[:, None] * self.direction

    @property
    def centroid_m(self) -> np.ndarray:
        r"""Centroid :math:`\sum_i c_{0,i}\mathbf{x}_i / \sum_i c_{0,i}` of the midpoints, m."""
        weight = self.coefficient0 / self.coefficient0.sum()
        return np.sum(weight[:, None] * self.midpoints_m, axis=0)

    @property
    def extent_m(self) -> float:
        """Largest distance from the centroid to an end of a chord, m."""
        ends = np.concatenate((self.start_m,
                               self.start_m + self.length_m[:, None] * self.direction))
        return float(np.max(np.linalg.norm(ends - self.centroid_m, axis=1)))

    @property
    def principal_axis(self) -> np.ndarray:
        """Unit principal axis of the light (:func:`light_axis`)."""
        return light_axis(self).direction

    def light_at_reference_index(self) -> np.ndarray:
        r"""Light :math:`w = c_0 + c_2/n_{ref}^2` of every element at the reference index.

        The photons per nm are :math:`\lambda^{-2}(c_0 + c_2/n(\lambda)^2)`;
        at :math:`n_{ref}` the bracket is :math:`w`, zero at the Cherenkov
        threshold :math:`\beta n_{ref} = 1` and negative below it.

        Returns
        -------
        (N,) array
            :math:`w`, photons nm.

        Example
        -------
        A track of 1 m with beta = 1: :math:`K(1 - 1/1.35^2)`.

        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0)
        >>> track.to_elements(step_m=1.0).light_at_reference_index().round(1).tolist()
        [20692528.8]
        """
        n_phase = float(self.reference_phase_index)
        return self.coefficient0 + self.coefficient2 / n_phase ** 2

    def photon_density_per_nm(self, wavelength_nm: np.ndarray,
                              phase_index: np.ndarray) -> np.ndarray:
        r"""Photons per nm of every element at every wavelength.

        .. math::
            \frac{dN_i}{d\lambda} = \frac{c_{0,i}}{\lambda^2}
                + \frac{c_{2,i}}{\lambda^2 n(\lambda)^2} .

        The value is negative where an element is below its threshold
        :math:`\beta n(\lambda) < 1`.

        Parameters
        ----------
        wavelength_nm : (W,) array
            Wavelengths, nm.
        phase_index : (W,) array
            Phase index at those wavelengths.

        Returns
        -------
        (N, W) array
            Photons per nm.

        Example
        -------
        A track of 1 m with beta = 1 at 400 nm and n = 1.35: :math:`K
        (1 - 1/1.35^2)/400^2` photons per nm.

        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0)
        >>> track.to_elements(step_m=1.0).photon_density_per_nm([400.0], [1.35])
        array([[129.32830477]])
        """
        wavelength = np.asarray(wavelength_nm, float)
        phase = np.asarray(phase_index, float)
        return (self.coefficient0[:, None] / wavelength[None, :] ** 2
                + self.coefficient2[:, None]
                / (wavelength[None, :] ** 2 * phase[None, :] ** 2))

    def field(self, index: int, *, phase_index: float | None = None) -> LightElements:
        r"""One of the two fields of the spectrum, as elements of one photon count (step 2).

        Field 0 has :math:`c_0` photons, field 2 has :math:`-c_2 \ge 0`; both
        emit on the cone :math:`\cos\theta_c = 1/(\beta n)`. The light is
        field 0 minus field 2 over :math:`n^2`.

        Parameters
        ----------
        index : int
            0 or 2.
        phase_index : float, optional
            :math:`n` of the cone; :math:`n_{ref}` if omitted.

        Returns
        -------
        lighthit.g4_source.LightElements
            The ``provenance`` gains ``spectral_field``.

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0)
        >>> track.to_elements(step_m=1.0).field(0).cone_cosine
        array([0.74074074])
        """
        if index not in (0, 2):
            raise ValueError("field index must be 0 or 2")
        photons = self.coefficient0 if index == 0 else -self.coefficient2
        phase = self.reference_phase_index if phase_index is None else float(phase_index)
        low_nm, high_nm = FIELD_BAND_NM
        return LightElements(
            start_m=self.start_m,
            direction=self.direction,
            length_m=self.length_m,
            photons=photons,
            cone_cosine=1.0 / (self.beta * phase),
            start_ns=self.start_ns,
            end_ns=self.end_ns,
            row_index=self.row_index.astype(np.int64),
            uid=self.uid.astype(np.int64),
            contract=SourceContract(phase_index=phase, wavelength_low_nm=low_nm,
                                    wavelength_high_nm=high_nm),
            provenance={**(self.provenance or {}), "spectral_field": index},
        )

    def subset(self, mask: np.ndarray) -> SpectralLightElements:
        """The elements where ``mask`` is true.

        Parameters
        ----------
        mask : (N,) bool array
            Must keep at least one element.

        Returns
        -------
        SpectralLightElements
            The ``provenance`` gains ``subset_elements``.

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
        >>> len(track.to_elements(step_m=0.5).subset([True, False, True, False]))
        2
        """
        mask = np.asarray(mask, bool)
        if mask.shape != (len(self),) or not np.any(mask):
            raise ValueError("subset mask must retain at least one element")
        return SpectralLightElements(
            start_m=self.start_m[mask], direction=self.direction[mask],
            length_m=self.length_m[mask], coefficient0=self.coefficient0[mask],
            coefficient2=self.coefficient2[mask], beta=self.beta[mask],
            start_ns=self.start_ns[mask], end_ns=self.end_ns[mask],
            row_index=self.row_index[mask], uid=self.uid[mask],
            reference_phase_index=self.reference_phase_index,
            provenance={**(self.provenance or {}), "subset_elements": int(mask.sum())},
            cone_model=self.cone_model,
            direction_kappa=None if self.direction_kappa is None else self.direction_kappa[mask])

    @classmethod
    def joined(cls, *parts: SpectralLightElements) -> SpectralLightElements:
        """The parts as one source, in their order (``row_index`` renumbered).

        Reference index and cone model come from the first part; provenance
        is merged, the first part winning. ``direction_kappa`` is kept, with
        ``inf`` (sharp) for parts without it.

        Parameters
        ----------
        *parts : SpectralLightElements
            At least one.

        Returns
        -------
        SpectralLightElements

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0)
        >>> elements = track.to_elements(step_m=0.5)
        >>> SpectralLightElements.joined(elements, elements).row_index.tolist()
        [0, 1, 2, 3]
        """
        if not parts:
            raise ValueError("joined needs at least one part")
        first = parts[0]
        names = ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta",
                 "start_ns", "end_ns", "uid")
        columns = {name: np.concatenate([getattr(p, name) for p in parts]) for name in names}
        if all(p.direction_kappa is None for p in parts):
            kappa = None
        else:
            kappa = np.concatenate([np.full(len(p), np.inf) if p.direction_kappa is None
                                    else p.direction_kappa for p in parts])
        provenance = {}
        for part in reversed(parts):
            provenance.update(part.provenance or {})
        size = len(columns["uid"])
        return cls(**columns, row_index=np.arange(size, dtype=np.int64),
                   reference_phase_index=first.reference_phase_index, provenance=provenance,
                   cone_model=first.cone_model, direction_kappa=kappa)

    def moved(self, rotation: np.ndarray | None = None, translation: np.ndarray | None = None,
              delay_ns: float = 0.0) -> SpectralLightElements:
        r"""The elements under a rigid motion :math:`\mathbf{x} \to R\mathbf{x} + \mathbf{b}`, delayed.

        Parameters
        ----------
        rotation : (3, 3) array, optional
            Proper rotation :math:`R`; identity if omitted.
        translation : (3,) array, optional
            Shift :math:`\mathbf{b}`, m; zero if omitted.
        delay_ns : float
            Added to all times, ns.

        Returns
        -------
        SpectralLightElements

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0)
        >>> track.to_elements(step_m=1.0).moved(translation=[1.0, 0.0, 0.0]).start_m.tolist()
        [[1.0, 0.0, -0.5]]
        """
        matrix = np.eye(3) if rotation is None else np.asarray(rotation, float)
        shift = np.zeros(3) if translation is None else np.asarray(translation, float)
        if (matrix.shape != (3, 3) or not np.allclose(matrix @ matrix.T, np.eye(3), atol=1e-12)
                or not np.isclose(np.linalg.det(matrix), 1, atol=1e-12)):
            raise ValueError("rotation must be a proper orthogonal matrix")
        return replace(self, start_m=self.start_m @ matrix.T + shift,
                       direction=self.direction @ matrix.T,
                       start_ns=self.start_ns + delay_ns,
                       end_ns=self.end_ns + delay_ns,
                       provenance={**(self.provenance or {}), "pose": "moved"})

    def placed(self, pose: SourcePose) -> SpectralLightElements:
        r"""The elements moved so that their light axis is ``pose`` (step 4).

        With the axis :math:`(\bar{\mathbf{x}}, \hat a)` of :func:`light_axis`,
        the rotation :math:`R` with :math:`R\hat a = \hat a_{pose}`, the shift
        :math:`\mathbf{b} = \mathbf{x}_{pose} - R\bar{\mathbf{x}}` and the
        delay :math:`t_{pose} - \min_i t_{start,i}`:
        :math:`\mathbf{x} \to R\mathbf{x} + \mathbf{b}`, :math:`t \to t + \delta`.
        The motion is written into ``provenance["pose"]``.

        Parameters
        ----------
        pose : SourcePose
            Target centroid, axis and earliest time.

        Returns
        -------
        SpectralLightElements

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
        >>> placed = track.to_elements(step_m=1.0).placed(SourcePose([5.0, 0.0, 0.0], [1.0, 0.0, 0.0]))
        >>> placed.centroid_m.round(12).tolist(), placed.principal_axis.round(12).tolist()
        ([5.0, 0.0, 0.0], [1.0, 0.0, 0.0])
        """
        if not isinstance(pose, SourcePose):
            raise TypeError("pose must be a SourcePose")
        axis = light_axis(self)
        rotation = _rotation_between(axis.direction, pose.direction)
        translation = pose.position_m - rotation @ axis.centre_m
        delay = float(pose.time_ns - np.min(self.start_ns))
        return replace(
            self,
            start_m=self.start_m @ rotation.T + translation,
            direction=self.direction @ rotation.T,
            start_ns=self.start_ns + delay,
            end_ns=self.end_ns + delay,
            provenance={
                **(self.provenance or {}),
                "pose": {
                    "source_centroid_m": axis.centre_m.tolist(),
                    "source_direction": axis.direction.tolist(),
                    "target_centroid_m": pose.position_m.tolist(),
                    "target_direction": pose.direction.tolist(),
                    "target_earliest_time_ns": float(pose.time_ns),
                    "rotation": rotation.tolist(),
                    "translation_m": translation.tolist(),
                    "delay_ns": delay,
                },
            },
        )


#: Element length of :meth:`CherenkovTrack.to_elements`, m. The light of a
#: track does not depend on it (``test_track_light_does_not_depend_on_the_element_length``).
TRACK_ELEMENT_M = 0.5


@dataclass(frozen=True)
class CherenkovTrack:
    r"""A straight track of a charge-one particle of constant :math:`\beta`.

    Attributes
    ----------
    start_m : (3,) array
        Start point, m.
    direction : (3,) array
        Unit direction.
    length_m : float
        Length, m.
    beta : float
        Velocity v/c.
    time_ns : float
        Time at the start, ns.
    reference_phase_index : float
        :math:`n_{ref}`.
    cone_model : str
        ``"frozen"`` or ``"spectral"`` (:class:`SpectralLightElements`).
    """
    start_m: np.ndarray
    direction: np.ndarray
    length_m: float
    beta: float = 1.0
    time_ns: float = 0.0
    reference_phase_index: float = REFERENCE_PHASE_INDEX
    cone_model: str = "frozen"

    @classmethod
    def centered(cls, position_m: ArrayLike, direction: ArrayLike, length_m: float, *, beta: float = 1.0,
                 time_ns: float = 0.0, reference_phase_index: float = REFERENCE_PHASE_INDEX,
                 cone_model: str = "frozen") -> CherenkovTrack:
        """A track whose middle is at ``position_m``.

        Parameters
        ----------
        position_m : (3,) array
            Middle of the track, m.
        direction : (3,) array
            Direction; normalised here.
        length_m : float
            Length, m.
        beta, time_ns, reference_phase_index, cone_model
            As the attributes; ``time_ns`` is the time at the start.

        Returns
        -------
        CherenkovTrack

        Example
        -------
        >>> CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 2.0], 4.0).start_m.tolist()
        [0.0, 0.0, -2.0]
        """
        direction = _unit_vector(direction, "direction")
        position = np.asarray(position_m, float)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("position_m must be a finite 3-vector")
        return cls(start_m=position - 0.5 * float(length_m) * direction, direction=direction,
                   length_m=length_m, beta=beta, time_ns=time_ns,
                   reference_phase_index=reference_phase_index, cone_model=cone_model)

    def placed(self, pose: SourcePose) -> CherenkovTrack:
        """The same track centred at ``pose.position_m`` along ``pose.direction``, starting at ``pose.time_ns``.

        Parameters
        ----------
        pose : SourcePose

        Returns
        -------
        CherenkovTrack

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
        >>> track.placed(SourcePose([0.0, 0.0, 10.0], [0.0, 0.0, 1.0])).start_m.tolist()
        [0.0, 0.0, 9.0]
        """
        return CherenkovTrack.centered(
            pose.position_m, pose.direction, self.length_m, beta=self.beta,
            time_ns=pose.time_ns, reference_phase_index=self.reference_phase_index,
            cone_model=self.cone_model)

    def earliest_arrival_ns(self, receiver_positions_m: ArrayLike,
                            group_index: float) -> np.ndarray:
        r"""Earliest time at which light of the track can reach each receiver.

        :func:`lighthit.track_arrival.earliest_arrival_ns` for this track.

        Parameters
        ----------
        receiver_positions_m : (R, 3) array
            Receivers, m.
        group_index : float
            :math:`n_g`.

        Returns
        -------
        (R,) array
            Earliest arrival, ns.

        Example
        -------
        A receiver on the line of the track 10 m after its end:

        >>> track = CherenkovTrack(np.zeros(3), np.array([0.0, 0.0, 1.0]), 1.0)
        >>> track.earliest_arrival_ns([[0.0, 0.0, 11.0]], 1.0).round(6).tolist()
        [36.69205]
        """
        return earliest_arrival_ns(
            start_m=self.start_m, direction=_unit_vector(self.direction, "direction"),
            length_m=self.length_m, beta=self.beta, time_ns=self.time_ns,
            receiver_positions_m=receiver_positions_m, group_index=group_index)

    def to_elements(self, *, step_m: float = TRACK_ELEMENT_M) -> SpectralLightElements:
        r"""The track as equal elements of at most ``step_m``.

        :math:`M = \lceil L/\mathrm{step} \rceil` elements of length
        :math:`\Delta = L/M`, each with :math:`c_0 = K\Delta`
        and :math:`c_2 = -c_0/\beta^2`; element :math:`k` starts at
        :math:`k\Delta` and at :math:`t_0 + k\Delta/(\beta c)`.

        Parameters
        ----------
        step_m : float
            Largest element length, m.

        Returns
        -------
        SpectralLightElements

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.2)
        >>> track.to_elements(step_m=0.5).length_m.round(12).tolist()
        [0.4, 0.4, 0.4]
        """
        start = np.asarray(self.start_m, float)
        direction = np.asarray(self.direction, float)
        direction = direction / np.linalg.norm(direction)
        count = max(1, int(np.ceil(self.length_m / step_m)))
        length = self.length_m / count
        offset = np.arange(count) * length
        points = start[None, :] + offset[:, None] * direction[None, :]
        beta = np.full(count, self.beta)

        # c0 = K Delta, c2 = -c0 / beta^2
        coefficient0 = FRANK_TAMM_PREFACTOR_NM_PER_M * length
        times = self.time_ns + offset / (self.beta * C_VACUUM_M_PER_NS)
        return SpectralLightElements(
            start_m=points,
            direction=np.broadcast_to(direction, (count, 3)),
            length_m=np.full(count, length),
            coefficient0=np.full(count, coefficient0),
            coefficient2=-np.full(count, coefficient0) / beta ** 2,
            beta=beta,
            start_ns=times,
            end_ns=times + length / (self.beta * C_VACUUM_M_PER_NS),
            row_index=np.arange(count),
            uid=np.zeros(count, np.int64),
            reference_phase_index=self.reference_phase_index,
            provenance={"source": "CherenkovTrack", "step_m": length},
            cone_model=self.cone_model,
        )


@dataclass(frozen=True)
class G4Shower:
    """The steps of a Geant4 event as light elements.

    Attributes
    ----------
    elements : SpectralLightElements
        The radiating steps, with ``direction_kappa`` of their spread.
    input_path : str
        File the steps were read from ("" for rows in memory).
    event : int
        Event number in the file (-1 for rows in memory).
    """
    elements: SpectralLightElements
    input_path: str
    event: int

    @property
    def centroid_m(self) -> np.ndarray:
        """Light-weighted centroid of the steps, m."""
        return self.elements.centroid_m

    @property
    def principal_axis(self) -> np.ndarray:
        """Principal axis of the light (:func:`light_axis`)."""
        return self.elements.principal_axis

    @property
    def extent_m(self) -> float:
        """Largest distance from the centroid to an end of a step, m."""
        return self.elements.extent_m

    def placed(self, pose: SourcePose) -> G4Shower:
        """The shower moved onto ``pose`` (:meth:`SpectralLightElements.placed`).

        Returns
        -------
        G4Shower

        Example
        -------
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0)
        >>> shower = G4Shower(track.to_elements(step_m=1.0), "", -1)
        >>> shower.placed(SourcePose([0.0, 3.0, 0.0], [0.0, 0.0, 1.0])).centroid_m.tolist()
        [0.0, 3.0, 0.0]
        """
        return replace(self, elements=self.elements.placed(pose))

    @classmethod
    def from_hdf5(cls, path: str | Path, event: int = 0, *,
                  reference_phase_index: float = REFERENCE_PHASE_INDEX,
                  max_elements: int | None = None) -> G4Shower:
        """The steps of ``event_<event>/tracks`` of a lighthit-g4 file (:meth:`from_rows`).

        Parameters
        ----------
        path : str or Path
            HDF5 file.
        event : int
            Event number.
        reference_phase_index : float
            :math:`n` of the threshold; pass the largest index of the medium.
        max_elements : int, optional
            Read only the first steps.

        Returns
        -------
        G4Shower

        Example
        -------
        The rows of the example of :meth:`from_rows`, written as event 0:

        >>> import tempfile, h5py
        >>> rows = np.zeros(3, dtype=[(name, float) for name in
        ...                           ("uid", "x_m", "y_m", "z_m", "t_ns", "beta", "step_length_m")])
        >>> rows["z_m"], rows["beta"] = [0.0, 0.002, 0.003], [0.95, 0.80, 0.70]
        >>> rows["step_length_m"] = [0.0, 0.0021, 0.0012]
        >>> with tempfile.TemporaryDirectory() as folder:
        ...     with h5py.File(f"{folder}/event.h5", "w") as file:
        ...         _ = file.create_dataset("event_0/tracks", data=rows)
        ...     shower = G4Shower.from_hdf5(f"{folder}/event.h5")
        >>> shower.elements.coefficient0.round(1).tolist()
        [96286.3, 36787.4]
        """
        path = Path(path)
        rows = read_dataset(path, f"event_{int(event)}/tracks")
        elements = cls.from_rows(rows, reference_phase_index=reference_phase_index,
                                 max_elements=max_elements,
                                 provenance={"file": str(path), "event": int(event)}).elements
        return cls(elements, str(path), int(event))

    @classmethod
    def from_rows(cls, rows: np.ndarray, *, reference_phase_index: float = REFERENCE_PHASE_INDEX,
                  max_elements: int | None = None, provenance: dict | None = None) -> G4Shower:
        r"""The steps of track rows in memory (``Event.tracks`` of lighthit-g4).

        The method of :mod:`lighthit.g4_source`:

        1. steps of the rows (:func:`lighthit.g4_source.steps_of_rows`);

        2-3. light of each step (:func:`lighthit.g4_source.step_light`):
        :math:`c_0 = K L`,
        :math:`c_2 = -c_0\langle\beta^{-2}\rangle`,
        :math:`\beta = \langle\beta^{-2}\rangle^{-1/2}`;

        4. spread of the direction, :math:`\kappa` of
           :math:`\min(s/t, 1)` (:data:`lighthit.g4_source.STEP_SPREAD`).

        Steps with a zero chord or no radiating path are dropped. The steps
        emit along their chords with ``cone_model="frozen"``.

        Parameters
        ----------
        rows : structured array
            Rows with the columns of :data:`lighthit.g4_source.ROW_COLUMNS`.
        reference_phase_index : float
            :math:`n` of the threshold; pass the largest index of the medium.
        max_elements : int, optional
            Read only the first steps.
        provenance : dict, optional
            Added to the provenance of the elements.

        Returns
        -------
        G4Shower

        Example
        -------
        Three rows of one electron slowing from beta 0.95 to 0.70; the second
        step stops radiating part way:

        >>> rows = np.zeros(3, dtype=[(name, float) for name in
        ...                           ("uid", "x_m", "y_m", "z_m", "t_ns", "beta", "step_length_m")])
        >>> rows["z_m"] = [0.0, 0.002, 0.003]
        >>> rows["beta"] = [0.95, 0.80, 0.70]
        >>> rows["step_length_m"] = [0.0, 0.0021, 0.0012]
        >>> steps = G4Shower.from_rows(rows).elements
        >>> steps.coefficient0.round(1).tolist(), steps.beta.round(4).tolist()
        ([96286.3, 36787.4], [0.8977, 0.7719])
        """
        # 1. steps of the rows
        steps = steps_of_rows(rows, max_steps=max_elements)

        # 2-3. radiating path L and <1/beta^2> of every step
        light = step_light(beta_before=steps.beta_before, beta_after=steps.beta_after,
                           true_path_m=steps.true_path_m, phase_index=reference_phase_index)
        kept = np.flatnonzero((steps.chord_length_m > 0) & (light.path_m > 0))
        if not len(kept):
            raise ValueError("the event has no light: no step of its tracks is above the Cherenkov threshold")
        coefficient0 = FRANK_TAMM_PREFACTOR_NM_PER_M * light.path_m[kept]
        length_m = steps.chord_length_m[kept]

        # 4. spread of the direction from s/t
        kappa = STEP_SPREAD.kappa(np.minimum(length_m / steps.true_path_m[kept], 1.0))
        elements = SpectralLightElements(
            start_m=steps.start_m[kept],
            direction=steps.chord_m[kept] / length_m[:, None],
            length_m=length_m,
            coefficient0=coefficient0,
            coefficient2=-coefficient0 * light.mean_inverse_beta2[kept],
            beta=1.0 / np.sqrt(light.mean_inverse_beta2[kept]),
            start_ns=steps.start_ns[kept],
            end_ns=steps.end_ns[kept],
            row_index=steps.end_row[kept].astype(np.int64),
            uid=steps.uid[kept],
            reference_phase_index=reference_phase_index,
            provenance={**(provenance or {}), "rows": int(len(rows)),
                        "spectral_model": "two fields S0=lambda^-2, S2=lambda^-2*n_phase^-2",
                        "step_light": "Frank-Tamm integrated along the step, "
                                      "gamma linear in the true path"},
            cone_model="frozen",
            direction_kappa=kappa,
        )
        return cls(elements, "", -1)


#: Spread of the step directions of :meth:`SyntheticShower.gaussian` about the
#: axis, rad per transverse axis. Illustrative, as all its parameters.
SYNTHETIC_DIRECTION_SIGMA_RAD = 0.025
#: Shortest element of :meth:`SyntheticShower.gaussian`, m.
SYNTHETIC_SHORTEST_ELEMENT_M = 0.01


@dataclass(frozen=True)
class SyntheticShower:
    """A deterministic synthetic cascade for examples and tests.

    Attributes
    ----------
    elements : SpectralLightElements
        The elements, placed.
    seed : int
        Seed of the random transverse offsets and directions.
    """
    elements: SpectralLightElements
    seed: int = 0

    @classmethod
    def gaussian(cls, pose: SourcePose, *, charged_track_length_m: float = 100.0,
                 longitudinal_sigma_m: float = 1.2, transverse_sigma_m: float = 0.08,
                 elements: int = 64, beta: float = 0.999,
                 reference_phase_index: float = REFERENCE_PHASE_INDEX,
                 seed: int = 0) -> SyntheticShower:
        r"""A cascade with a Gaussian light profile along its axis.

        The elements sit at :math:`z_k`, equally spaced over
        :math:`\pm 3\sigma_z`, with the shares
        :math:`p_k \propto e^{-z_k^2/2\sigma_z^2}` of the charged track length
        :math:`T`: :math:`c_{0,k} = K\, T p_k`,
        :math:`c_{2,k} = -c_{0,k}/\beta^2`. Their transverse offsets are
        Gaussian of :math:`\sigma_\perp`, their directions Gaussian of
        :data:`SYNTHETIC_DIRECTION_SIGMA_RAD` about the axis; the time is
        :math:`(z - z_{min})/(\beta c)`. The parameters are illustrative, not
        fitted to a shower: the cascade is a smooth, reproducible source for
        examples and tests. It is then placed on ``pose``.

        Parameters
        ----------
        pose : SourcePose
            Where to place it.
        charged_track_length_m : float
            :math:`T`, m.
        longitudinal_sigma_m, transverse_sigma_m : float
            :math:`\sigma_z, \sigma_\perp`, m.
        elements : int
            Number of elements, at least 3.
        beta : float
            Velocity of all elements, in (0, 1].
        reference_phase_index : float
            :math:`n_{ref}`.
        seed : int
            Seed of the random offsets.

        Returns
        -------
        SyntheticShower

        Example
        -------
        >>> shower = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
        >>> len(shower.elements), float(shower.elements.coefficient0.sum().round(1))
        (64, 4585061844.5)
        """
        if elements < 3:
            raise ValueError("synthetic shower needs at least three elements")
        if not np.isfinite(beta) or not 0 < beta <= 1:
            raise ValueError("beta must be finite and in (0, 1]")
        if (not np.isfinite(reference_phase_index)
                or reference_phase_index <= 0):
            raise ValueError("reference_phase_index must be finite and positive")
        for name, value in (("charged_track_length_m", charged_track_length_m),
                            ("longitudinal_sigma_m", longitudinal_sigma_m),
                            ("transverse_sigma_m", transverse_sigma_m)):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        rng = np.random.default_rng(seed)

        # Gaussian shares p_k of the light along the axis
        z = np.linspace(-3 * longitudinal_sigma_m, 3 * longitudinal_sigma_m, int(elements))
        share = np.exp(-0.5 * (z / longitudinal_sigma_m) ** 2)
        share /= share.sum()

        # transverse offsets and directions
        transverse = rng.normal(scale=transverse_sigma_m, size=(len(z), 2))
        angular = rng.normal(scale=SYNTHETIC_DIRECTION_SIGMA_RAD, size=(len(z), 2))
        start = np.column_stack((transverse, z))
        direction = np.column_stack((angular, np.ones(len(z))))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        segment_length = max(SYNTHETIC_SHORTEST_ELEMENT_M, 6 * longitudinal_sigma_m / len(z))
        length = np.full(len(z), segment_length)

        # c0 = K T p_k, c2 = -c0 / beta^2
        coefficient0 = FRANK_TAMM_PREFACTOR_NM_PER_M * charged_track_length_m * share
        time = (z - z.min()) / (beta * C_VACUUM_M_PER_NS)
        raw = SpectralLightElements(
            start_m=start,
            direction=direction,
            length_m=length,
            coefficient0=coefficient0,
            coefficient2=-coefficient0 / beta ** 2,
            beta=np.full(len(z), beta),
            start_ns=time,
            end_ns=time + length / (beta * C_VACUUM_M_PER_NS),
            row_index=np.arange(len(z)),
            uid=np.zeros(len(z), np.int64),
            reference_phase_index=reference_phase_index,
            provenance={"source": "SyntheticShower", "seed": int(seed),
                        "charged_track_length_m": float(charged_track_length_m),
                        "longitudinal_sigma_m": float(longitudinal_sigma_m),
                        "transverse_sigma_m": float(transverse_sigma_m)},
        )
        return cls(raw.placed(pose), int(seed))

    @property
    def centroid_m(self) -> np.ndarray:
        """Light-weighted centroid, m."""
        return self.elements.centroid_m

    @property
    def principal_axis(self) -> np.ndarray:
        """Principal axis of the light (:func:`light_axis`)."""
        return self.elements.principal_axis

    @property
    def extent_m(self) -> float:
        """Largest distance from the centroid to an end of an element, m."""
        return self.elements.extent_m

    def placed(self, pose: SourcePose) -> SyntheticShower:
        """The cascade moved onto ``pose`` (:meth:`SpectralLightElements.placed`).

        Returns
        -------
        SyntheticShower

        Example
        -------
        >>> shower = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]))
        >>> shower.placed(SourcePose([0.0, 0.0, 9.0], [1.0, 0.0, 0.0])).principal_axis.round(9) + 0.0
        array([1., 0., 0.])
        """
        return replace(self, elements=self.elements.placed(pose))


__all__ = ["SourcePose", "IsotropicFlash", "DirectedFlash", "SpectralLightElements", "LightAxis", "light_axis",
           "CherenkovTrack", "G4Shower", "SyntheticShower"]
