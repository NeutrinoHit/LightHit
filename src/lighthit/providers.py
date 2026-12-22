r"""Water optics of one wavelength band, read from a locally supplied Baikal-GVD water model.

Why
---
Point-Green runs need the absorption, the scattering and the group index of
the water at the wavelength of the band. LightHit does not ship these
tables; the provider keeps them in its own ``BaikalWater.py``. This module
reads that file, interpolates the three fields at :math:`\lambda` and returns
a :class:`lighthit.medium.Medium`, with the SHA256 of the file as provenance.

Notation
--------
========================  ======================================  =====
symbol                    name in the code                        unit
========================  ======================================  =====
:math:`\lambda`           ``wavelength_nm``                       nm
:math:`a`                 ``absorption_per_m``                    1/m
                          (provider: ``absorption_inv_length``)
:math:`b`                 ``scattering_per_m``                    1/m
                          (provider: ``scattering_inv_length``)
:math:`n_g`               ``group_index``                         1
                          (provider: ``group_refraction_index``)
:math:`g`                 ``g``, the Henyey-Greenstein mean       1
                          cosine; not in the provider tables
========================  ======================================  =====

Method
------
1. Resolve an explicit checkout or package directory first. With no path,
   look up the locally importable ``bgvd_model`` package
   (:func:`_water_module_path`).
2. Load only ``BaikalWater.py``. The point-Green response is per unit effective
   detector area, so no optical-module model is needed
   (:func:`_provider_water`).
3. Interpolate the water fields at :math:`\lambda` and record the module's
   SHA256 (:func:`_checked_wavelength_nodes`, :func:`_interpolated_field`,
   :func:`_provenance`):

   .. math::
       f(\lambda) = f_i + \frac{\lambda - \lambda_i}{\lambda_{i+1} - \lambda_i}
       (f_{i+1} - f_i), \qquad \lambda_i \le \lambda \le \lambda_{i+1},

   for each of :math:`a`, :math:`b` and :math:`n_g`. No data is downloaded,
   cached or logged.

See the point-Green command in ``docs/command-line.md``.
"""
from hashlib import sha256
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path
from typing import Protocol

import numpy as np

from .medium import DEFAULT_WAVELENGTH_NM, Medium, synthetic_medium
from .phase_functions import PhaseFunction

#: Prefix of ``Medium.provenance`` of water read by :func:`load_bgvd_water`.
PROVENANCE_PREFIX = "private-bgvd-water:sha256:"


class ProviderWater(Protocol):
    """What ``BaikalWater()`` of the provider must supply: tables on one wavelength grid.

    Attributes
    ----------
    wavelength : (K,) array
        Nodes :math:`\\lambda_i`, nm, finite and strictly increasing.
    absorption_inv_length : (K,) array
        :math:`a`, 1/m.
    scattering_inv_length : (K,) array
        :math:`b`, 1/m.
    group_refraction_index : (K,) array
        :math:`n_g`.
    """
    wavelength: object
    absorption_inv_length: object
    scattering_inv_length: object
    group_refraction_index: object


def load_bgvd_water(
    package_path: str | Path | None = None, *,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM, g: float | None = None,
    phase_function: PhaseFunction | None = None,
) -> Medium:
    r"""Read one wavelength from a separately supplied bgvd_model checkout.

    Each optical field is the linear interpolation between the two
    wavelength nodes that bracket :math:`\lambda`,

    .. math::
        f(\lambda) = f_i + \frac{\lambda - \lambda_i}{\lambda_{i+1} - \lambda_i}
        (f_{i+1} - f_i),

    for the absorption :math:`a`, the scattering :math:`b` and the group
    index :math:`n_g`. A wavelength outside the table is refused.
    ``Medium.provenance`` is ``"private-bgvd-water:sha256:"`` followed by the
    SHA256 of ``BaikalWater.py``.

    Parameters
    ----------
    package_path : str or Path, optional
        Checkout root or package directory. By default, use the local import
        path so an installed provider can be used without a checkout path.
    wavelength_nm : float
        Wavelength within the tabulated range, nm. Defaults to the reference
        wavelength of :class:`lighthit.medium.Medium`.
    g : float, optional
        Henyey-Greenstein mean cosine. The provider tables do not supply it.
        Without ``g`` and ``phase_function`` it is the :math:`g = 0.9` that LightHit takes for Baikal
        water (:mod:`lighthit.medium`); it is also the value of the synthetic
        test water.
    phase_function : lighthit.PhaseFunction, optional
        Another phase function, in place of ``g``.

    Returns
    -------
    Medium
        Water with :math:`a`, :math:`b`, :math:`n_g` at ``wavelength_nm``.

    Raises
    ------
    FileNotFoundError
        There is no ``BaikalWater.py`` at the path.
    ValueError
        The provider arrays are not finite increasing tables of one shape, or
        the wavelength lies outside them.

    Example
    -------
    The midpoint of two nodes takes the mean of their values (a provider file
    with fake numbers, written to a temporary directory):

    >>> from tempfile import TemporaryDirectory
    >>> table = '''class BaikalWater:
    ...     wavelength = [400., 500.]
    ...     absorption_inv_length = [0.02, 0.04]
    ...     scattering_inv_length = [0.01, 0.03]
    ...     group_refraction_index = [1.36, 1.34]
    ... '''
    >>> with TemporaryDirectory() as directory:
    ...     _ = (Path(directory) / "BaikalWater.py").write_text(table)
    ...     water = load_bgvd_water(directory, wavelength_nm=450.0, g=0.9)
    >>> round(water.absorption_per_m, 6), round(water.scattering_per_m, 6), round(water.group_index, 6)
    (0.03, 0.02, 1.35)
    >>> water.provenance.startswith("private-bgvd-water:sha256:")
    True

    A directory without the file fails:

    >>> with TemporaryDirectory() as directory:
    ...     load_bgvd_water(directory)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    FileNotFoundError: Expected the private module at ...
    """
    if g is None and phase_function is None:
        g = synthetic_medium().g
    # 1. Find the provider's local source.
    path = _water_module_path(package_path)
    # 2. Load its water fields without importing the detector package.
    water = _provider_water(path)
    # 3. Interpolate the optical fields at the requested wavelength.
    nodes_nm = _checked_wavelength_nodes(water, wavelength_nm)
    return Medium(
        absorption_per_m=_interpolated_field(water, "absorption_inv_length", nodes_nm, wavelength_nm),
        scattering_per_m=_interpolated_field(water, "scattering_inv_length", nodes_nm, wavelength_nm),
        g=g,
        phase_function=phase_function,
        group_index=_interpolated_field(water, "group_refraction_index", nodes_nm, wavelength_nm),
        wavelength_nm=wavelength_nm,
        provenance=_provenance(path),
    )


def _water_module_path(package_path: str | Path | None) -> Path:
    """Path of ``BaikalWater.py``.

    The search order is: the given directory, or its ``bgvd_model``
    subdirectory when it has one (a checkout root); with no path, the
    directory of the importable ``bgvd_model`` package.

    Raises
    ------
    ImportError
        No path is given and ``bgvd_model`` is not importable.
    FileNotFoundError
        The directory has no ``BaikalWater.py``.
    """
    if package_path is None:
        spec = find_spec("bgvd_model")
        if spec is None or not spec.submodule_search_locations:
            raise ImportError("Supply the private bgvd_model checkout path or install it locally")
        directory = Path(next(iter(spec.submodule_search_locations)))
    else:
        directory = Path(package_path).expanduser().resolve()
        if (directory / "bgvd_model").is_dir():
            directory /= "bgvd_model"
    path = directory / "BaikalWater.py"
    if not path.is_file():
        raise FileNotFoundError(f"Expected the private module at {path}")
    return path


def _provider_water(path: Path) -> ProviderWater:
    """The ``BaikalWater`` instance of the file at ``path``.

    The file is executed as an isolated module named ``_lighthit_private_water``;
    the rest of ``bgvd_model`` (its ``__init__``, the optical-module model) is
    not imported.
    """
    spec = spec_from_file_location("_lighthit_private_water", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load private BaikalWater.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BaikalWater()


def _checked_wavelength_nodes(water: ProviderWater, wavelength_nm: float) -> np.ndarray:
    """The wavelength nodes of the table, nm, after the checks that make interpolation valid.

    The nodes must be a one-dimensional, finite, strictly increasing array of
    at least two values, and ``wavelength_nm`` a finite value between the first
    and the last of them.
    """
    nodes_nm = np.asarray(water.wavelength, float)
    if nodes_nm.ndim != 1 or len(nodes_nm) < 2:
        raise ValueError(f"Provider wavelength array must be one-dimensional with at least "
                         f"two nodes, got shape {nodes_nm.shape}")
    if not np.isfinite(nodes_nm).all():
        raise ValueError("Provider wavelength array must be finite")
    if np.any(np.diff(nodes_nm) <= 0):
        raise ValueError("Provider wavelength array must be strictly increasing")
    if not np.isfinite(wavelength_nm) or not nodes_nm[0] <= wavelength_nm <= nodes_nm[-1]:
        raise ValueError(f"wavelength_nm = {wavelength_nm} nm lies outside the private water "
                         f"table [{nodes_nm[0]}, {nodes_nm[-1]}] nm")
    return nodes_nm


def _interpolated_field(water: ProviderWater, name: str, nodes_nm: np.ndarray,
                        wavelength_nm: float) -> float:
    r""":math:`f(\lambda)` of the provider field ``name``, linear between the bracketing nodes."""
    values = np.asarray(getattr(water, name), float)
    if values.shape != nodes_nm.shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid provider field: {name}")
    return float(np.interp(wavelength_nm, nodes_nm, values))


def _provenance(path: Path) -> str:
    """``Medium.provenance`` of water read from the file at ``path``: its SHA256."""
    return PROVENANCE_PREFIX + sha256(path.read_bytes()).hexdigest()
