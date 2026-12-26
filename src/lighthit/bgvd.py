r"""Read a Baikal-GVD detector model from supplied input files.

Why
---
A transport kernel needs the water medium, the positions and orientations of
the optical modules (OMs), and their response. A portable model makes those
inputs available from one data file. A separately supplied ``bgvd_model``
checkout can provide the original inputs. Their content hashes record the
provenance without embedding the original files or executable code.

Notation
--------
====================================================  ==========================  ====================
Symbol                                                Code                        Unit
====================================================  ==========================  ====================
:math:`\lambda`                                       ``wavelength_nm``           nm
:math:`\mathbf{x}_d`                                  ``positions_m``             m
:math:`\hat{u}_d`                                     ``orientations``            dimensionless
:math:`r_d`                                           ``om.radius``               m
:math:`A_d`                                           ``effective_area_m2``       m²
:math:`\eta`                                          ``head_on_cosine``          dimensionless
:math:`x`                                             ``x``                       dimensionless
:math:`p_n`                                           ``angular_parameters``      dimensionless
:math:`a(\eta)`                                       ``angular_acceptance``      dimensionless
:math:`E(\lambda)`                                    ``efficiency``              dimensionless
:math:`T(\lambda)`                                    ``transmission``            dimensionless
:math:`\varepsilon(\lambda)` ``spectral_efficiency``                              dimensionless
:math:`g`                                             ``g``                       dimensionless
====================================================  ==========================  ====================

:math:`\hat{u}_d` is the axis the photocathode of OM :math:`d` faces, as the
detector array takes it. :math:`\eta=\hat{u}_d\cdot\hat{s}` is the cosine
between that axis and the direction :math:`\hat{s}` from the OM towards the
light source, so :math:`\eta=1` is a head-on hit.

Method
------
1. Read the wavelength-dependent water properties from the supplied model
   and represent them as a :class:`SpectralMedium`. Transport uses the
   Henyey–Greenstein phase function with the caller's scalar anisotropy.
2. Read the measured geometry and the supplied OM response. Keep the OM
   identifiers and use the projected area :math:`A_d=\pi r_d^2` of a
   spherical receiver of radius :math:`r_d`. The response is

   .. math::
       a(\eta) = \max\Bigl(0,\ \sum_n p_n\, x^n\Bigr),\quad x=-\eta,
       \qquad
       \varepsilon(\lambda) = E(\lambda)\,T(\lambda),

   with :math:`E` linear between its tabulated wavelengths, :math:`\ln T`
   linear between its tabulated wavelengths (:math:`T` is exponential between
   knots), and both constant beyond the end knots. The supplied polynomials
   :math:`p_n` of ``bgvd_model`` are written for :math:`x=-1` when the light
   arrives head-on, hence :math:`x=-\eta`. This is the interpolation of
   ``bgvd_model`` itself; :math:`T>0` is required by the logarithm.
3. Bind these parts into a :class:`BGVDModel` with content hashes. A model
   with tabulated response can be saved as an array archive, then loaded
   with :func:`load_model` independently of the original checkout.

Approximations: the receiver is a sphere of radius :math:`r_d` with the
projected area :math:`A_d`, and the anisotropy :math:`g` is one number for
all wavelengths (it is not derived from the tabulated scattering indicatrix).

See ``docs/sources-and-models.md`` for the portable model and receiver
conventions.
"""
from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np

from ._version import VERSION
from .model import DetectorArray, SpectralMedium
from .phase_functions import HenyeyGreenstein, PhaseFunction, phase_function_from_record
from .receiver import SphereSurface

if TYPE_CHECKING:
    from types import ModuleType

    from .transport import KernelConfig, TransportKernel

MODEL_SCHEMA = "lighthit/bgvd-model/2"

#: Mean scattering cosine :math:`g` of the Henyey-Greenstein phase function.
#: It is a fixed input of the model, not derived from the water tables; see
#: item 2 of the method in :mod:`lighthit.medium`.
DEFAULT_ANISOTROPY = 0.9

# Grids of the response equivalence check. The check compares two sets of
# callables for exact equality on sample points, so the grids only have to
# cover the response: the wavelengths run 250..750 nm in steps of 1 nm and are
# joined by all knots of the response; the cosines run -1..1 in steps of 0.005.
# The range and the steps are choices of this check, not physical numbers.
RESPONSE_WAVELENGTH_RANGE_NM = (250.0, 750.0)
RESPONSE_WAVELENGTH_SAMPLES = 501  # (750 - 250) / (501 - 1) = 1 nm
RESPONSE_COSINE_SAMPLES = 401  # 2 / (401 - 1) = 0.005


def _package_directory(package_path: str | Path | None = None) -> Path:
    """Directory of the ``bgvd_model`` package, given or found on the import path."""
    if package_path is None:
        spec = find_spec("bgvd_model")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("Install bgvd-model locally or pass package_path")
        return Path(next(iter(spec.submodule_search_locations))).resolve()
    directory = Path(package_path).expanduser().resolve()
    if (directory / "bgvd_model").is_dir():
        directory /= "bgvd_model"
    if not directory.is_dir():
        raise FileNotFoundError(f"No bgvd_model directory at {directory}")
    return directory


def _load_file(path: Path, name: str) -> ModuleType:
    """Import one supplied Python file as a module called ``name``."""
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load supplied bgvd_model file {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _hash(paths) -> str:
    """Hex SHA-256 of the concatenated contents of the files, in the given order."""
    digest = sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class AngularAcceptance:
    r"""Angular acceptance of an OM, a polynomial clipped at zero.

    .. math::
        a(\eta) = \max\Bigl(0,\ \sum_n p_n\, x^n\Bigr), \qquad x = -\eta,

    where :math:`\eta` is the cosine between the axis the OM faces and the
    direction from the OM towards the source (:math:`\eta=1` is head-on) and
    :math:`p_n` are the ``angular_parameters`` of ``bgvd_model``. Their
    polynomial is written for :math:`x=-1` when the light arrives head-on, so
    the cosine enters with a minus sign.

    Attributes
    ----------
    parameters : numpy.ndarray
        :math:`p_n`, coefficient of :math:`x^n`, dimensionless, shape ``(N,)``.

    Example
    -------
    For :math:`p=(1,1)` the polynomial is :math:`1+x=1-\eta`: it vanishes
    for light along the axis (:math:`\eta=1`), is 1 at :math:`\eta=0` and 2 at
    :math:`\eta=-1`.

    >>> acceptance = AngularAcceptance([1., 1.])
    >>> acceptance([1., 0., -1.])
    array([0., 1., 2.])
    >>> AngularAcceptance([-1., 0.5])([1., -1.])  # -1 - 0.5*eta < 0 for eta > -2: clipped
    array([0., 0.])
    """
    parameters: np.ndarray

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", np.asarray(self.parameters, float).copy())

    def __call__(self, head_on_cosine) -> np.ndarray:
        """Evaluate :math:`a(\\eta)` for an array of head-on cosines."""
        # bgvd_model polynomials take x = -eta: x = -1 for light arriving head-on.
        x = -np.asarray(head_on_cosine, float)
        return np.maximum(sum(self.parameters[n] * x ** n for n in range(len(self.parameters))), 0.0)


def _vector(values, name: str, *, increasing: bool = False, positive: bool = False,
            signed: bool = False) -> np.ndarray:
    """Read-only float copy of a finite nonempty 1-D table; the flags set the checks."""
    array = np.asarray(values, float).copy()
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite nonempty vector")
    if increasing and (len(array) < 2 or np.any(np.diff(array) <= 0)):
        raise ValueError(f"{name} must increase")
    if positive and np.any(array <= 0):
        raise ValueError(f"{name} must be positive")
    if not signed and np.any(array < 0):
        raise ValueError(f"{name} must be nonnegative")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class OMResponse:
    r"""Tabulated optical-module response and its spectral quadrature knots.

    .. math::
        a(\eta) = \max\Bigl(0,\ \sum_n p_n\, x^n\Bigr),\ x=-\eta,
        \qquad
        \varepsilon(\lambda) = E(\lambda)\,T(\lambda),

    with :math:`E` linear between the efficiency knots, :math:`\ln T` linear
    between the transmission knots (so :math:`T` is exponential between
    them), and both constant beyond their end knots. This reproduces the
    interpolation of ``bgvd_model``; the portable model checks that the
    reconstructed callables give the supplied values exactly
    (:meth:`check`). :math:`T>0` is required by the logarithm.

    Attributes
    ----------
    angular_parameters : numpy.ndarray
        :math:`p_n`, coefficient of :math:`x^n` of :class:`AngularAcceptance`,
        dimensionless, shape ``(N,)``.
    efficiency_wavelength_nm : numpy.ndarray
        Knots of :math:`E`, nm, strictly increasing, shape ``(K,)``.
    efficiency : numpy.ndarray
        :math:`E`, detection efficiency of the photocathode, dimensionless,
        shape ``(K,)``.
    transmission_wavelength_nm : numpy.ndarray
        Knots of :math:`T`, nm, strictly increasing, shape ``(L,)``.
    transmission : numpy.ndarray
        :math:`T`, transmission of the gel and glass in front of the
        photocathode, dimensionless, positive, shape ``(L,)``.
    wavelength_knots_nm : numpy.ndarray, optional
        Wavelengths where the spectral quadrature must place breakpoints, nm.
        By default the union of the efficiency and transmission knots.
    """
    angular_parameters: np.ndarray
    efficiency_wavelength_nm: np.ndarray
    efficiency: np.ndarray
    transmission_wavelength_nm: np.ndarray
    transmission: np.ndarray
    wavelength_knots_nm: np.ndarray | None = None

    def __post_init__(self) -> None:
        values = {
            "angular_parameters": _vector(self.angular_parameters, "angular_parameters",
                                          signed=True),
            "efficiency_wavelength_nm": _vector(self.efficiency_wavelength_nm,
                                                "efficiency_wavelength_nm",
                                                increasing=True, positive=True),
            "efficiency": _vector(self.efficiency, "efficiency"),
            "transmission_wavelength_nm": _vector(self.transmission_wavelength_nm,
                                                  "transmission_wavelength_nm",
                                                  increasing=True, positive=True),
            "transmission": _vector(self.transmission, "transmission", positive=True),
        }
        knots = self.wavelength_knots_nm
        if knots is None:
            knots = np.unique(np.r_[values["efficiency_wavelength_nm"],
                                    values["transmission_wavelength_nm"]])
        values["wavelength_knots_nm"] = _vector(knots, "wavelength_knots_nm", positive=True)
        if values["efficiency"].shape != values["efficiency_wavelength_nm"].shape:
            raise ValueError("efficiency must match efficiency_wavelength_nm")
        if values["transmission"].shape != values["transmission_wavelength_nm"].shape:
            raise ValueError("transmission must match transmission_wavelength_nm")
        for name, value in values.items():
            object.__setattr__(self, name, value)

    @classmethod
    def from_module(cls, om: ModuleType) -> OMResponse:
        """Construct the response from a loaded ``bgvd_model.OpticalModule``.

        Parameters
        ----------
        om : module
            Module exposing the angular parameters, efficiency and
            transmission tables.

        Returns
        -------
        OMResponse
            Validated copies of the response tables.

        Example
        -------
        >>> from types import ModuleType
        >>> om = ModuleType("response")
        >>> om.angular_parameters = [1.]
        >>> om.eff_wavelengths = om.transmission_wavelengths = [400., 500.]
        >>> om.eff_values = om.transmission_values = [1., 1.]
        >>> OMResponse.from_module(om).wavelength_knots_nm
        array([400., 500.])
        """
        return cls(
            angular_parameters=om.angular_parameters, efficiency_wavelength_nm=om.eff_wavelengths,
            efficiency=om.eff_values, transmission_wavelength_nm=om.transmission_wavelengths,
            transmission=om.transmission_values)

    def functions(self) -> OMResponseFunctions:
        """Build the angular acceptance and spectral efficiency callables.

        Returns
        -------
        OMResponseFunctions
            ``angular_acceptance`` takes a head-on cosine, ``spectral_efficiency``
            a wavelength in nm. Both return dimensionless arrays of the shape
            of their input. The spectral efficiency carries the wavelength
            knots used by :class:`DetectorArray`. The result unpacks as the
            pair ``(angular_acceptance, spectral_efficiency)``.

        Example
        -------
        :math:`E=T=1` on 400..500 nm gives :math:`\\varepsilon=1` everywhere;
        :math:`p=(1)` gives :math:`a=1`.

        >>> response = OMResponse(angular_parameters=[1.],
        ...     efficiency_wavelength_nm=[400., 500.], efficiency=[1., 1.],
        ...     transmission_wavelength_nm=[400., 500.], transmission=[1., 1.])
        >>> angular, spectral = response.functions()
        >>> angular([0., 1.])
        array([1., 1.])
        >>> spectral([450.])
        array([1.])

        Between the knots :math:`E` is linear and :math:`T` exponential:
        :math:`E(450)=0.5\\cdot(0.2+0.4)=0.3`, :math:`T(450)=\\sqrt{0.25\\cdot1}=0.5`.

        >>> response = OMResponse(angular_parameters=[1.],
        ...     efficiency_wavelength_nm=[400., 500.], efficiency=[.2, .4],
        ...     transmission_wavelength_nm=[400., 500.], transmission=[.25, 1.])
        >>> round(float(response.functions().spectral_efficiency(450.)), 12)
        0.15
        """
        return OMResponseFunctions(
            angular_acceptance=AngularAcceptance(self.angular_parameters),
            spectral_efficiency=SpectralEfficiency(
                efficiency_wavelength_nm=self.efficiency_wavelength_nm,
                efficiency=self.efficiency,
                transmission_wavelength_nm=self.transmission_wavelength_nm,
                log_transmission=np.log(self.transmission),
                wavelength_knots_nm=self.wavelength_knots_nm))

    def check(self, detector: DetectorArray) -> None:
        """Require exact agreement on the response grid and advertised knots.

        Parameters
        ----------
        detector : DetectorArray
            Detector whose angular and spectral callables are checked over
            the cosine grid, wavelength grid and response knots.

        Returns
        -------
        None
            Raises ValueError when the sampled values or advertised knots
            differ.

        Example
        -------
        >>> response = OMResponse(angular_parameters=[1.],
        ...     efficiency_wavelength_nm=[400., 500.], efficiency=[1., 1.],
        ...     transmission_wavelength_nm=[400., 500.], transmission=[1., 1.])
        >>> angular, spectral = response.functions()
        >>> detector = DetectorArray(positions_m=[[0., 0., 0.]],
        ...     orientations=[[0., 0., 1.]], effective_area_m2=1.,
        ...     angular_acceptance=angular, spectral_efficiency=spectral)
        >>> response.check(detector)
        """
        angular, spectral = self.functions()
        cosine = np.linspace(-1.0, 1.0, RESPONSE_COSINE_SAMPLES)
        wavelength = _response_wavelength_grid(self)
        if not (np.array_equal(detector.angular_acceptance(cosine), angular(cosine))
                and np.array_equal(detector.spectral_efficiency(wavelength), spectral(wavelength))):
            raise ValueError("the detector response differs from its tabulated om_response")
        knots = getattr(detector.spectral_efficiency, "wavelength_knots_nm", None)
        if knots is not None and not np.array_equal(np.asarray(knots, float),
                                                    self.wavelength_knots_nm):
            raise ValueError("detector wavelength knots differ from om_response")


@dataclass(eq=False)
class SpectralEfficiency:
    r"""Spectral efficiency :math:`\varepsilon(\lambda) = E(\lambda)\,T(\lambda)`.

    :math:`E` is interpolated linearly in :math:`\lambda`, :math:`\ln T`
    linearly in :math:`\lambda`, both constant beyond the end knots. The
    attribute ``wavelength_knots_nm`` is read by the spectral quadratures.

    Attributes
    ----------
    efficiency_wavelength_nm : numpy.ndarray
        Knots of :math:`E`, nm, shape ``(K,)``.
    efficiency : numpy.ndarray
        :math:`E`, dimensionless, shape ``(K,)``.
    transmission_wavelength_nm : numpy.ndarray
        Knots of :math:`T`, nm, shape ``(L,)``.
    log_transmission : numpy.ndarray
        :math:`\ln T` at the knots, dimensionless, shape ``(L,)``.
    wavelength_knots_nm : numpy.ndarray
        Breakpoints for the spectral quadrature, nm.

    Example
    -------
    :math:`E` rises from 0.2 to 0.4 over 400..500 nm and :math:`T` is 1, so
    :math:`\varepsilon(450)=0.3`; outside the knots it stays at the end value.

    >>> efficiency = SpectralEfficiency(
    ...     efficiency_wavelength_nm=np.array([400., 500.]), efficiency=np.array([.2, .4]),
    ...     transmission_wavelength_nm=np.array([400., 500.]),
    ...     log_transmission=np.zeros(2), wavelength_knots_nm=np.array([400., 500.]))
    >>> efficiency([300., 450., 600.]).round(12).tolist()
    [0.2, 0.3, 0.4]
    """
    efficiency_wavelength_nm: np.ndarray
    efficiency: np.ndarray
    transmission_wavelength_nm: np.ndarray
    log_transmission: np.ndarray
    wavelength_knots_nm: np.ndarray

    def __call__(self, wavelength_nm) -> np.ndarray:
        """Evaluate :math:`\\varepsilon` at wavelengths in nm (any shape)."""
        wavelength_nm = np.asarray(wavelength_nm, float)
        efficiency = np.interp(wavelength_nm, self.efficiency_wavelength_nm, self.efficiency)
        transmission = np.exp(np.interp(wavelength_nm, self.transmission_wavelength_nm,
                                        self.log_transmission))
        return efficiency * transmission


@dataclass(frozen=True)
class OMResponseFunctions:
    """The two callables of an OM response, as :class:`DetectorArray` takes them.

    Attributes
    ----------
    angular_acceptance : AngularAcceptance
        Head-on cosine to :math:`a`, dimensionless.
    spectral_efficiency : SpectralEfficiency
        Wavelength in nm to :math:`\\varepsilon`, dimensionless.

    Example
    -------
    >>> response = OMResponse(angular_parameters=[1.],
    ...     efficiency_wavelength_nm=[400., 500.], efficiency=[1., 1.],
    ...     transmission_wavelength_nm=[400., 500.], transmission=[1., 1.])
    >>> functions = response.functions()
    >>> angular, spectral = functions
    >>> angular is functions.angular_acceptance
    True
    """
    angular_acceptance: AngularAcceptance
    spectral_efficiency: SpectralEfficiency

    def __iter__(self) -> Iterator:
        return iter((self.angular_acceptance, self.spectral_efficiency))


def _response_wavelength_grid(response: OMResponse) -> np.ndarray:
    """Wavelengths for exact comparison, including all quadrature knots, nm."""
    sampled_nm = np.linspace(*RESPONSE_WAVELENGTH_RANGE_NM, RESPONSE_WAVELENGTH_SAMPLES)
    return np.unique(np.r_[sampled_nm, response.wavelength_knots_nm])


_IDENTIFIER_PREFIX = "identifier_"


@dataclass(frozen=True)
class BGVDModel:
    """BGVD water, detector and their identity; ``om_response`` makes it portable.

    Attributes
    ----------
    medium : SpectralMedium
        Water tables per wavelength.
    detector : DetectorArray
        OM positions, orientations, areas and response callables.
    dataset : str
        Label of the geometry file ``median_om_coordinates_<dataset>.csv``,
        for example ``"2021"``.
    fingerprint : str
        Hex SHA-256 of the three supplied files (``BaikalWater.py``,
        ``OpticalModule.py`` and the geometry file); empty for a synthetic model.
    om_response : OMResponse, optional
        Tabulated response; required by :meth:`save`.
    """
    medium: SpectralMedium
    detector: DetectorArray
    dataset: str
    fingerprint: str
    om_response: OMResponse | None = None

    def kernel(self, config: KernelConfig | None = None) -> TransportKernel:
        """Create a :class:`TransportKernel` without introducing global state.

        Parameters
        ----------
        config : KernelConfig, optional
            Table and readout settings. The transport kernel provides its
            default configuration when omitted.

        Returns
        -------
        TransportKernel
            A kernel for this model's water and detector.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3., 0., 0.]])
        >>> model = BGVDModel(kernel.medium, kernel.detector, "synthetic", "")
        >>> model.kernel(kernel.config).detector is model.detector
        True
        """
        from .transport import TransportKernel
        return TransportKernel(self.medium, self.detector, config)

    def save(self, path: str | Path) -> Path:
        """Write the model to one ``.npz`` file; read it with :func:`load_model`.

        The file holds the medium arrays, ``g``, positions, orientations,
        effective areas, receiver surfaces, identifiers, provenance strings and
        the OM response as tables, and no code. A model without ``om_response``
        cannot be saved, because its response functions are opaque callables.

        Parameters
        ----------
        path : str or Path
            Destination, with ``.npz`` appended if omitted. Parent directories
            are created as needed.

        Returns
        -------
        Path
            Path of the completed model archive.

        Example
        -------
        >>> model = _example_model()
        >>> with TemporaryDirectory() as directory:
        ...     model.save(Path(directory) / "model").name
        'model.npz'
        """
        # Check the model and prepare portable arrays.
        arrays = _model_arrays(self)

        # Publish the archive only after it has been written successfully.
        path = Path(path).expanduser()
        if path.suffix != ".npz":
            path = path.with_name(path.name + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            np.savez(temporary, **arrays)
            temporary.replace(path)
        return path


def _identifier_arrays(detector: DetectorArray) -> dict[str, np.ndarray]:
    """Arrays ``identifier_<name>`` of the detector; reject dtypes that require pickling."""
    identifiers = {}
    for name, value in detector.identifiers.items():
        value = np.asarray(value)
        if value.dtype == object or value.dtype.kind not in "iufbU":
            raise ValueError(f"identifier {name!r} must be numeric or text")
        identifiers[_IDENTIFIER_PREFIX + str(name)] = value
    return identifiers


#: Names of the arrays of the portable model, besides ``identifier_<name>``.
#: A file without a schema marks every other per-OM array as an identifier.
MODEL_FIELDS = (
    "schema", "package_version", "wavelength_nm", "absorption_per_m", "scattering_per_m",
    "phase_index", "group_index", "g", "medium_provenance", "positions_m", "orientations",
    "effective_area_m2", "receiver_surface", "receiver_radius_m", "identifier_names",
    "detector_provenance", "angular_parameters", "efficiency_wavelength_nm", "efficiency",
    "transmission_wavelength_nm", "transmission", "wavelength_knots_nm", "dataset",
    "fingerprint", "phase_function")


def _model_arrays(model: BGVDModel) -> dict[str, np.ndarray]:
    """Arrays and provenance strings of the portable model schema."""
    response = model.om_response
    if response is None:
        raise ValueError("BGVDModel.save needs om_response (the tabulated OM "
                         "response); load_bgvd_model and load_model provide it")
    medium, detector = model.medium, model.detector
    response.check(detector)
    identifiers = _identifier_arrays(detector)
    surface = detector.receiver_surface
    fields = dict(
        schema=np.str_(MODEL_SCHEMA), package_version=np.str_(VERSION),
        wavelength_nm=medium.wavelength_nm, absorption_per_m=medium.absorption_per_m,
        scattering_per_m=medium.scattering_per_m, phase_index=medium.phase_index,
        group_index=medium.group_index, **_scattering_arrays(medium.phase_function),
        medium_provenance=np.str_(medium.provenance),
        positions_m=detector.positions_m, orientations=detector.orientations,
        effective_area_m2=detector.effective_area_m2,
        receiver_surface=np.str_("point" if surface is None else "sphere"),
        receiver_radius_m=np.array([], float) if surface is None else surface.radii(len(detector)),
        identifier_names=np.array([str(name) for name in detector.identifiers], str),
        detector_provenance=np.str_(detector.provenance),
        angular_parameters=response.angular_parameters,
        efficiency_wavelength_nm=response.efficiency_wavelength_nm,
        efficiency=response.efficiency,
        transmission_wavelength_nm=response.transmission_wavelength_nm,
        transmission=response.transmission,
        wavelength_knots_nm=response.wavelength_knots_nm,
        dataset=np.str_(model.dataset), fingerprint=np.str_(model.fingerprint))
    return {**fields, **identifiers}


def _scattering_arrays(phase: PhaseFunction) -> dict[str, np.ndarray]:
    """``g`` for Henyey-Greenstein; for any other function its record as JSON text in ``phase_function``.

    Example
    -------
    >>> from lighthit.phase_functions import HenyeyGreenstein, Rayleigh
    >>> _scattering_arrays(HenyeyGreenstein(0.9))
    {'g': np.float64(0.9)}
    >>> _scattering_arrays(Rayleigh())
    {'phase_function': np.str_('{"kind": "rayleigh", "depolarization": 0.039}')}
    """
    if isinstance(phase, HenyeyGreenstein):
        return {"g": np.float64(phase.g)}
    return {"phase_function": np.str_(json.dumps(phase.record()))}


def _archived_phase_function(archive) -> PhaseFunction:
    """The phase function written by :func:`_scattering_arrays`."""
    if "phase_function" in archive.files:
        return phase_function_from_record(json.loads(str(archive["phase_function"])))
    return HenyeyGreenstein(float(archive["g"]))


def load_model(path: str | Path) -> BGVDModel:
    """Read a :class:`BGVDModel` written by :meth:`BGVDModel.save`.

    Files written before the schema existed (the first ``lighthit-bgvd-data``
    bundle) are accepted: there every other per-OM array is an identifier and
    the wavelength knots are those of both response tables.

    Parameters
    ----------
    path : str or Path
        Path of the portable model archive.

    Returns
    -------
    BGVDModel
        The medium, detector, response tables and their stored provenance.

    Example
    -------
    >>> with TemporaryDirectory() as directory:
    ...     path = _example_model().save(Path(directory) / "model")
    ...     load_model(path).dataset
    'synthetic'
    """
    with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
        schema = str(archive["schema"]) if "schema" in archive.files else None
        if schema not in (None, "lighthit/bgvd-model/1", MODEL_SCHEMA):
            raise ValueError(f"unsupported LightHit model file schema {schema!r}")
        medium = _archived_medium(archive)
        response = _archived_response(archive)
        detector = _archived_detector(archive, schema, response)
        return BGVDModel(medium=medium, detector=detector, dataset=str(archive["dataset"]),
                         fingerprint=str(archive["fingerprint"]), om_response=response)


def _archived_medium(archive) -> SpectralMedium:
    """Water tables and their provenance from an array archive."""
    return SpectralMedium(
        wavelength_nm=archive["wavelength_nm"], absorption_per_m=archive["absorption_per_m"],
        scattering_per_m=archive["scattering_per_m"], phase_index=archive["phase_index"],
        group_index=archive["group_index"], phase_function=_archived_phase_function(archive),
        provenance=str(archive["medium_provenance"]))


def _archived_response(archive) -> OMResponse:
    """Response tables, with implicit default knots for early files."""
    return OMResponse(
        angular_parameters=archive["angular_parameters"],
        efficiency_wavelength_nm=archive["efficiency_wavelength_nm"], efficiency=archive["efficiency"],
        transmission_wavelength_nm=archive["transmission_wavelength_nm"],
        transmission=archive["transmission"],
        wavelength_knots_nm=archive.get("wavelength_knots_nm"))


def _archived_surface(archive, schema: str | None) -> SphereSurface | None:
    """Interpret the receiver surface specified by the model schema."""
    if schema == MODEL_SCHEMA and ("receiver_surface" not in archive.files
                                   or "receiver_radius_m" not in archive.files):
        raise ValueError("model schema 2 needs explicit receiver-surface fields")
    kind = str(archive.get("receiver_surface", "point"))
    if kind == "sphere":
        return SphereSurface(archive["receiver_radius_m"])
    if kind != "point":
        raise ValueError(f"unsupported receiver surface {kind!r}")
    return None


def _archived_detector(archive, schema: str | None, response: OMResponse) -> DetectorArray:
    """Geometry, identifiers and response of a stored detector."""
    modules = len(archive["positions_m"])
    if schema is None:
        identifiers = {name: archive[name] for name in archive.files
                       if name not in MODEL_FIELDS and archive[name].shape == (modules,)}
    else:
        identifiers = {str(name): archive[_IDENTIFIER_PREFIX + str(name)]
                       for name in archive["identifier_names"]}
    angular, spectral = response.functions()
    return DetectorArray(
        positions_m=archive["positions_m"], orientations=archive["orientations"],
        effective_area_m2=archive["effective_area_m2"],
        angular_acceptance=angular, spectral_efficiency=spectral, identifiers=identifiers,
        provenance=str(archive["detector_provenance"]), receiver_surface=_archived_surface(archive, schema))


def load_bgvd_model(package_path: str | Path | None = None, *, dataset: str = "2021",
                    clusters: str | int | list[int] | np.ndarray = "all",
                    g: float = DEFAULT_ANISOTROPY) -> BGVDModel:
    r"""Load water, OM response and measured geometry from supplied bgvd_model files.

    The OM response tables are checked against the supplied functions.
    Geometry directions use the incoming photon convention for a head-on hit.
    :class:`DetectorArray` uses the head-on cosine towards the source, so the
    angular evaluation converts between the two conventions
    (:class:`AngularAcceptance`, :math:`x=-\eta`).

    Parameters
    ----------
    package_path : str or Path, optional
        Package directory or its parent. Omit it to find the installed
        ``bgvd_model`` package on the import path.
    dataset : str
        Geometry dataset label in the median OM coordinate filename.
    clusters : "all", int or array-like of int
        Cluster IDs to retain. The default ``"all"`` keeps every row of the
        geometry file.
    g : float
        Wavelength-independent anisotropy of the transport phase function.
        The default is :data:`DEFAULT_ANISOTROPY`.

    Returns
    -------
    BGVDModel
        The supplied model with recorded content hashes. A response supplied
        only as callables can be used at runtime.

    Example
    -------
    >>> with TemporaryDirectory() as directory:
    ...     load_bgvd_model(Path(directory) / "missing")  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    FileNotFoundError: No bgvd_model directory at ...
    """
    paths = _model_inputs(_package_directory(package_path), dataset)
    # 1. Read the water properties.
    medium = _supplied_medium(paths.water, g)

    # 2. Read the measured geometry and the OM response.
    geometry = _geometry_rows(paths.geometry, clusters)
    om = _load_file(paths.om, "_lighthit_bgvd_om")
    response = _tabulated_response(om)

    # 3. Bind the parts with content provenance.
    fingerprint = _hash((paths.water, paths.om, paths.geometry))
    detector = _supplied_detector(
        geometry, om, response, provenance=f"private-bgvd-model:{dataset}:sha256:{fingerprint}")
    if response is not None:
        _check_supplied_response(om, detector, response)
    return BGVDModel(medium=medium, detector=detector, dataset=str(dataset),
                     fingerprint=fingerprint, om_response=response)


@dataclass(frozen=True)
class _ModelInputs:
    water: Path
    om: Path
    geometry: Path


def _model_inputs(directory: Path, dataset: str) -> _ModelInputs:
    """Locate the water, optical module and geometry input files."""
    paths = _ModelInputs(directory / "BaikalWater.py", directory / "OpticalModule.py",
                         directory / "data" / f"median_om_coordinates_{dataset}.csv")
    for path in (paths.water, paths.om, paths.geometry):
        if not path.is_file():
            raise FileNotFoundError(f"Required bgvd_model input is missing: {path}")
    return paths


def _supplied_medium(path: Path, g: float) -> SpectralMedium:
    """Read one supplied water model as wavelength-indexed arrays."""
    water = _load_file(path, "_lighthit_bgvd_water").BaikalWater()
    return SpectralMedium(
        wavelength_nm=np.asarray(water.wavelength, float),
        absorption_per_m=np.asarray(water.absorption_inv_length, float),
        scattering_per_m=np.asarray(water.scattering_inv_length, float),
        phase_index=np.asarray(water.phase_refraction_index, float),
        group_index=np.asarray(water.group_refraction_index, float), g=float(g),
        provenance="private-bgvd-model:sha256:" + _hash((path,)))


def _geometry_rows(path: Path, clusters) -> np.ndarray:
    """Read the geometry, retaining rows in file order."""
    table = np.genfromtxt(path, delimiter=",", names=True)
    if not len(table):
        raise ValueError("the supplied BGVD geometry file is empty")
    if not isinstance(clusters, str) or clusters != "all":
        selected = np.atleast_1d(np.asarray(clusters, int))
        table = table[np.isin(table["cluster"].astype(int), selected)]
    return table


def _tabulated_response(om: ModuleType) -> OMResponse | None:
    """Use response tables when the module supplies all their columns."""
    names = ("eff_wavelengths", "eff_values", "transmission_wavelengths", "transmission_values")
    return OMResponse.from_module(om) if all(hasattr(om, name) for name in names) else None


def _supplied_detector(table: np.ndarray, om: ModuleType, response: OMResponse | None, *,
                       provenance: str) -> DetectorArray:
    """Build the detector from geometry rows and the supplied OM response."""
    positions_m = np.column_stack((table["mx_m"], table["my_m"], table["mz_m"]))
    orientations = np.column_stack((table["dir_x"], table["dir_y"], table["dir_z"]))
    if response is None:
        angular_acceptance = AngularAcceptance(om.angular_parameters)

        def spectral_efficiency(wavelength_nm):
            return _supplied_efficiency(om, np.asarray(wavelength_nm, float))
    else:
        angular_acceptance, spectral_efficiency = response.functions()
    return DetectorArray(
        positions_m=positions_m, orientations=orientations,
        effective_area_m2=np.pi * float(om.radius) ** 2,
        angular_acceptance=angular_acceptance, spectral_efficiency=spectral_efficiency,
        receiver_surface=SphereSurface(float(om.radius)),
        identifiers=_identifiers(table),
        provenance=provenance)


def _identifiers(table: np.ndarray) -> dict[str, np.ndarray]:
    """Numbers of the OMs from the geometry rows.

    The file counts clusters, strings ("subcluster") and channels from 1. The
    package counts from 0: ``cluster_id``, ``string_id`` and ``module_id``, the
    place of the OM on its string in the order of the channels. ``channel``
    keeps the number of the file.

    Example
    -------
    >>> rows = np.array([(1, 2, 37), (1, 2, 38), (3, 1, 1)],
    ...                 dtype=[("cluster", int), ("subcluster", int), ("channel", int)])
    >>> {name: value.tolist() for name, value in _identifiers(rows).items()}
    {'cluster_id': [0, 0, 2], 'string_id': [1, 1, 0], 'module_id': [0, 1, 0], 'channel': [37, 38, 1]}
    """
    cluster, string, channel = (table[name].astype(int) for name in ("cluster", "subcluster", "channel"))
    module = np.zeros(len(channel), int)
    for pair in np.unique(np.column_stack((cluster, string)), axis=0):
        on_string = np.flatnonzero((cluster == pair[0]) & (string == pair[1]))
        module[on_string] = np.searchsorted(np.sort(channel[on_string]), channel[on_string])
    return {"cluster_id": cluster - 1, "string_id": string - 1, "module_id": module, "channel": channel}


def _supplied_efficiency(om: ModuleType, wavelength_nm: np.ndarray) -> np.ndarray:
    """Evaluate the two supplied spectral factors at the requested wavelengths."""
    return (np.asarray(om.efficiency(wavelength_nm), float)
            * np.asarray(om.transmission_gel_glass(wavelength_nm), float))


def _check_supplied_response(om: ModuleType, detector: DetectorArray,
                             response: OMResponse) -> None:
    """Require the portable tables to reproduce the supplied interpolation."""
    wavelength_nm = _response_wavelength_grid(response)
    expected = _supplied_efficiency(om, wavelength_nm)
    if not np.array_equal(expected, detector.spectral_efficiency(wavelength_nm)):
        raise ValueError("the supplied OM response is not the tabulated bgvd_model interpolation")


def _example_model() -> BGVDModel:
    """An idealized one-OM model with unit acceptance and efficiency."""
    from .direct_ring import example_kernel

    kernel = example_kernel([[3., 0., 0.]])
    response = OMResponse(angular_parameters=[1.],
                          efficiency_wavelength_nm=[400., 500.], efficiency=[1., 1.],
                          transmission_wavelength_nm=[400., 500.], transmission=[1., 1.])
    angular, spectral = response.functions()
    detector = DetectorArray(positions_m=kernel.detector.positions_m,
                             orientations=kernel.detector.orientations,
                             effective_area_m2=kernel.detector.effective_area_m2,
                             angular_acceptance=angular, spectral_efficiency=spectral)
    return BGVDModel(medium=kernel.medium, detector=detector, dataset="synthetic", fingerprint="",
                     om_response=response)


__all__ = ["OMResponse", "BGVDModel", "load_bgvd_model", "load_model"]
