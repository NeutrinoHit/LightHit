"""Is the answer still the stored one?

A change of the code that should not touch the physics must leave every number
as it was. The charges of all OMs from one synthetic shower are compared with
the stored ones, by the number of scatterings. A new method may change
them; then the difference is explained and the new answer stored with
`python reports/run.py run stored_answer --save-references`.
"""
import numpy as np

import lighthit as lh
from report import ORDERS


def check(report):
    pose = lh.SourcePose(position_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    shower = lh.SyntheticShower.gaussian(pose, charged_track_length_m=500.0)
    charge_pe = report.detector.response(shower.elements).charge_components_pe
    stored_pe = report.reference("synthetic-shower-charge", charge_pe)

    for order, label in enumerate(ORDERS):
        difference = np.abs(charge_pe[:, order] - stored_pe[:, order]).max() / stored_pe[:, order].max()
        report.number(f"{label}: largest difference / largest charge", difference, expected=0.0, tolerance=1e-4)
    report.number("charge of the array", charge_pe.sum(), unit="pe")
    report.number("stored charge of the array", stored_pe.sum(), unit="pe")
