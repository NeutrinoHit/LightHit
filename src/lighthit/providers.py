"""Why
---
Run point-Green calculations with locally supplied water optics.

Notation
--------
``wavelength_nm`` is the band wavelength λ in nm. The provider supplies
absorption and scattering coefficients in inverse metres and the group
index. The HG mean cosine ``g`` is a separate model input.

Method
------
1. Resolve an explicit checkout or package directory first. With no path,
   look up the locally importable ``bgvd_model`` package.
2. Load only ``BaikalWater.py``. The point-Green response is per unit effective
   detector area, so no optical-module model is needed.
3. Interpolate the water fields at λ and record the module's SHA256.
   No data is downloaded, cached or logged.

See the point-Green command in ``docs/command-line.md``.
"""
from hashlib import sha256
from importlib.util import find_spec, module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np

from .medium import DEFAULT_WAVELENGTH_NM, Medium, synthetic_medium


def load_bgvd_water(
    package_path: str | Path | None = None, *,
    wavelength_nm: float = DEFAULT_WAVELENGTH_NM, g: float = synthetic_medium().g,
) -> Medium:
    """Read one wavelength from a separately supplied bgvd_model checkout.

    Parameters
    ----------
    package_path : str or Path, optional
        Checkout root or package directory. By default, use the local import
        path so an installed provider can be used without a checkout path.
    wavelength_nm : float
        Wavelength within the tabulated range, nm. Defaults to the reference
        wavelength of :class:`lighthit.medium.Medium`.
    g : float
        Explicitly chosen HG parameter. The attenuation arrays do not
        supply it. The default is the parameter of the synthetic test water.

    Returns
    -------
    Medium
        Each optical field is the linear interpolation between the two
        wavelength nodes that bracket the requested band.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     load_bgvd_water(directory)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    FileNotFoundError: Expected the private module at ...
    """
    # 1. Find the provider's local source.
    path = _water_module_path(package_path)
    # 2. Load its water fields without importing the detector package.
    water = _provider_water(path)
    # 3. Sample the optical fields at the requested wavelength.
    nodes = np.asarray(water.wavelength, float)
    if nodes.ndim != 1 or len(nodes) < 2 or not np.isfinite(nodes).all() or np.any(np.diff(nodes) <= 0):
        raise ValueError("Provider wavelength array must be finite and increasing")
    if not np.isfinite(wavelength_nm) or not nodes[0] <= wavelength_nm <= nodes[-1]:
        raise ValueError("Requested wavelength lies outside the private water table")

    def sample(name: str) -> float:
        values = np.asarray(getattr(water, name), float)
        if values.shape != nodes.shape or not np.isfinite(values).all():
            raise ValueError(f"Invalid provider field: {name}")
        return float(np.interp(wavelength_nm, nodes, values))

    return Medium(
        absorption_per_m=sample("absorption_inv_length"),
        scattering_per_m=sample("scattering_inv_length"),
        g=g, group_index=sample("group_refraction_index"),
        wavelength_nm=wavelength_nm,
        provenance="private-bgvd-water:sha256:" + sha256(path.read_bytes()).hexdigest(),
    )


def _water_module_path(package_path: str | Path | None) -> Path:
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


def _provider_water(path: Path):
    spec = spec_from_file_location("_lighthit_private_water", path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load private BaikalWater.py")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.BaikalWater()
