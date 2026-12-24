"""How much faster is an event on more threads?

The electron of 1 TeV is computed with 1, 2, 4 and more threads, up to all that
the process may use (`NUMBA_NUM_THREADS`). With perfect sharing of the work, twice
the threads would halve the time.
"""
import matplotlib.pyplot as plt
import numba
import numpy as np

import lighthit as lh
from report import INK


def check(report):
    event = report.event("electron", vertex_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    most = numba.get_num_threads()
    counts = [count for count in (1, 2, 4, 8, 16, 32, 64) if count < most] + [most]
    charge_pe = []
    for count in reversed(counts):
        numba.set_num_threads(count)
        detector = lh.Detector.open(threads=count)
        response = report.time(f"{count} threads", lambda: detector.response(event), repeats=1)
        charge_pe.append(response.charge_pe)
    numba.set_num_threads(most)
    spread = max(np.abs(charge - charge_pe[0]).max() for charge in charge_pe) / charge_pe[0].max()
    report.number("largest difference between the answers", spread, expected=0.0, tolerance=1e-9)

    seconds = np.array([item["again_s"] for item in reversed(report.record["times"])])
    report.number("gain from one thread to all", seconds[0] / seconds[-1])
    figure, axes = plt.subplots()
    axes.loglog(counts, seconds, "o-", label="measured")
    axes.loglog(counts, seconds[0] / np.array(counts), "--", color=INK, linewidth=1, label="perfect sharing")
    axes.set(xlabel="threads", ylabel="time of one event, s")
    axes.set_xticks(counts, [str(count) for count in counts])
    axes.set_yticks(seconds, [f"{value:.3g}" for value in seconds])
    axes.minorticks_off()
    axes.legend()
    report.figure("Time against threads", figure, caption="The repeated call of the full response.")
