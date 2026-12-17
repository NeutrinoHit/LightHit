r"""Synthetic water and OMs on the measured Baikal-GVD geometry.

Why
---
The viewer pages of the book show events in the layout of Baikal-GVD without
any calibration: the positions and directions of the OMs are those of the
geometry file of the public ``bgvd_model`` package (season 2021, 8 clusters,
2304 OMs); the water and the OM response are the synthetic ones of
:mod:`lighthit.examples.synthetic`.

Method
------
1. Read ``median_om_coordinates_2021.csv``: OM centres ``mx_m, my_m, mz_m`` and
   axes ``dir_x, dir_y, dir_z``, with cluster, string (``subcluster``) and
   channel numbers.
2. OM response of the synthetic fixture: the acceptance
   :math:`A(\eta) = 0.45 + 0.45\eta + 0.10\eta^2` at the head-on cosine
   :math:`\eta`, written as the tabulated polynomial in :math:`x = -\eta`
   (coefficients ``0.45, -0.45, 0.10``); the efficiency
   :func:`~lighthit.examples.synthetic.spectral_efficiency` sampled at the
   wavelengths of the synthetic water and linear between them; unit
   transmission; glass sphere of radius ``OM_RADIUS_M``.
3. Water: :func:`~lighthit.examples.synthetic.synthetic_medium_model`.
4. Save the portable model (:meth:`lighthit.bgvd.BGVDModel.save`).

Example (repository root)::

    PYTHONPATH=src python scripts/viewer_gallery/synthetic_gvd_model.py \
        --geometry PATH/bgvd_model/data/median_om_coordinates_2021.csv \
        --output synthetic-gvd-model.npz
"""
from pathlib import Path
import argparse

import numpy as np

import lighthit as lh
from lighthit.bgvd import BGVDModel, OMResponse
from lighthit.examples import synthetic

#: Polynomial of the synthetic acceptance in :math:`x = -\eta`, ascending
#: powers: :math:`0.45 + 0.45\eta + 0.10\eta^2` of ``synthetic.angular_acceptance``.
ANGULAR_PARAMETERS = (0.45, -0.45, 0.10)

#: OMs of one string: 288 channels of a cluster on 8 strings.
OMS_PER_STRING = 36


def synthetic_response(medium: lh.SpectralMedium) -> OMResponse:
    """The synthetic OM response, tabulated at the wavelengths of the water (step 2)."""
    wavelength_nm = np.asarray(medium.wavelength_nm, float)
    return OMResponse(angular_parameters=np.array(ANGULAR_PARAMETERS),
                      efficiency_wavelength_nm=wavelength_nm,
                      efficiency=synthetic.spectral_efficiency(wavelength_nm),
                      transmission_wavelength_nm=wavelength_nm,
                      transmission=np.ones(len(wavelength_nm)))


def synthetic_gvd_model(geometry: str | Path) -> BGVDModel:
    """Synthetic water and OMs at the OM positions of a GVD geometry file (steps 1-3)."""
    table = np.genfromtxt(geometry, delimiter=",", names=True)
    medium = synthetic.synthetic_medium_model()
    response = synthetic_response(medium)
    angular, spectral = response.functions()
    detector = lh.DetectorArray(
        positions_m=np.column_stack((table["mx_m"], table["my_m"], table["mz_m"])),
        orientations=np.column_stack((table["dir_x"], table["dir_y"], table["dir_z"])),
        effective_area_m2=np.pi * synthetic.OM_RADIUS_M ** 2,
        angular_acceptance=angular, spectral_efficiency=spectral,
        receiver_surface=lh.SphereSurface(synthetic.OM_RADIUS_M),
        # numbered from zero, as in the event viewer; a string has 36 OMs
        identifiers={"cluster_id": table["cluster"].astype(int) - 1,
                     "string_id": table["subcluster"].astype(int) - 1,
                     "module_id": (table["channel"].astype(int) - 1) % OMS_PER_STRING},
        provenance=f"Baikal-GVD geometry {Path(geometry).name} with the synthetic water "
                   "and OM of lighthit.examples.synthetic; not a calibration")
    return BGVDModel(medium=medium, detector=detector, dataset="2021", fingerprint="",
                     om_response=response)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--geometry", type=Path, required=True, help="median_om_coordinates_*.csv")
    parser.add_argument("--output", type=Path, required=True, help="model archive (.npz)")
    arguments = parser.parse_args()
    model = synthetic_gvd_model(arguments.geometry)
    print(model.save(arguments.output), len(model.detector), "OMs")


if __name__ == "__main__":
    main()
