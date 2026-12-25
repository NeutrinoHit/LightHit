r"""The object a check receives: it gives the detector and events and keeps the results.

Why
---
A check is a file ``reports/checks/<name>.py`` with a question in its docstring
and one function ``check(report)``. Everything else is the work of this module:
opening the tables, timing, drawing in the colours of the site, and writing one
record (JSON) with the version, the computer and the model behind every number.

Method
------
1. ``python reports/report.py NAME FOLDER`` runs one check in its own process
   and writes ``record.json`` with its pictures and 3D pages into ``FOLDER``.
   :func:`run_check` is the outline.
2. The record exists from the first moment with the status ``running``. A
   process that is killed leaves this status, and ``run.py`` turns it into an
   error.
3. A record is public when the water and the OMs come with the package:
   :func:`lighthit.baikal_model`, or the artificial ones of
   :mod:`lighthit.examples.synthetic`. Your own water, OMs or measured
   positions make it private: such records stay in ``reports/private/`` and
   never reach the site.

The end of a check is one of ``STATUS``.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import platform
import re
import runpy
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cached_property, wraps
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace
from typing import Callable, Sequence

REPORTS = Path(__file__).resolve().parent
ROOT = REPORTS.parent
CHECKS = REPORTS / "checks"
REFERENCES = REPORTS / "references"
SCHEMA = "lighthit/report/1"

#: Every end of a check and its meaning.
STATUS = {"passed": "every expected number is within its tolerance",
          "failed": "a number is outside its tolerance",
          "measured": "numbers without an expectation",
          "missing": "a table, an event or a package is not on this computer",
          "error": "the calculation stopped"}

#: Colours of the pictures on a light page and their partners on a dark one: text and axes, grid,
#: then the series in their fixed order (order 0, order 1, order >=2, others).
INK, GRID = "#3b4252", "#d9dde4"
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
DARK = {INK: "#d5dae3", GRID: "#39414e", "#257de0": "#338ced", "#f47230": "#e76624",
        "#00b894": "#00a888", "#f2a600": "#d28e05", "#ee7fac": "#e24d8b"}
#: Names of the columns of a response, by the number of scatterings.
ORDERS = ("direct", "scattered once", "scattered twice or more")


class Missing(Exception):
    """An input of the check is not on this computer; the message says which one."""


@dataclass(frozen=True)
class CheckText:
    """The question of a check (first line of its docstring), the explanation and the code."""

    title: str
    text: str
    source: str


def read_check(name: str) -> CheckText:
    """The docstring and the code of ``checks/<name>.py``, read without running it.

    Example
    -------
    >>> read_check("laser_isotropic").title.endswith("?")
    True
    """
    source = (CHECKS / f"{name}.py").read_text(encoding="utf-8")
    title, _, text = (ast.get_docstring(ast.parse(source)) or name).partition("\n")
    return CheckText(title=title.strip(), text=text.strip(), source=source)


def slug(text: str) -> str:
    """``text`` as a file name.

    Example
    -------
    >>> slug("Intel(R) Xeon(R) Gold 6326 CPU @ 2.90GHz")
    'intel-xeon-gold-6326'
    """
    plain = re.sub(r"\((?:R|TM|C)\)|\bCPU\b|@.*", " ", text, flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-") or "unnamed"


def sha256(path: Path) -> str:
    """Checksum of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --- Where the numbers come from ------------------------------------------------

def _output(*command: str) -> str | None:
    """What ``command`` prints in the repository, None if it fails."""
    done = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    return done.stdout.strip() if done.returncode == 0 else None


def code_state() -> dict:
    """Commit of the repository; ``clean`` is false if a file outside ``reports/`` differs from it."""
    changes = _output("git", "status", "--porcelain", "--", ".", ":!reports")
    return dict(commit=_output("git", "rev-parse", "HEAD"), clean=None if changes is None else not changes)


def computer() -> dict:
    """The processor, its threads and load. The name of the computer and of the user are left out."""
    import numba
    import numpy
    if sys.platform == "darwin":
        cpu = _output("sysctl", "-n", "machdep.cpu.brand_string")
    else:
        found = re.search(r"^model name\s*:\s*(.+)$", Path("/proc/cpuinfo").read_text(), re.MULTILINE)
        cpu = found.group(1) if found else platform.machine()
    return dict(name=os.environ.get("LIGHTHIT_MACHINE") or slug(cpu), cpu=cpu, cores=os.cpu_count(),
                threads=numba.get_num_threads(), load=round(os.getloadavg()[0], 1), system=platform.system(),
                python=platform.python_version(), numpy=numpy.__version__, numba=numba.__version__)


def is_public(array, medium=None) -> bool:
    """Whether the OMs, and the water if given, come with the package, by their stated origin (step 3)."""
    import lighthit
    from lighthit.examples import synthetic
    baikal = lighthit.baikal_model()
    regular_array = baikal.detector.provenance.partition(" of ")[0]     # of any number of clusters
    arrays = (array.provenance.partition(" of ")[0] == regular_array
              or array.provenance == synthetic.baikal_like_detector().provenance)
    waters = {baikal.medium.provenance, synthetic.synthetic_medium_model().provenance}
    return arrays and (medium is None or medium.provenance in waters)


def watch_models(record: dict) -> None:
    """Make ``record`` private as soon as a detector with another model is made, also inside a check."""
    import lighthit
    make = lighthit.Detector.__init__

    @wraps(make)
    def watched(self, *args, **kwargs):
        make(self, *args, **kwargs)
        record["private"] = record["private"] or not is_public(self.model.detector, self.model.medium)

    lighthit.Detector.__init__ = watched


# --- The report -----------------------------------------------------------------

class Report:
    """Tools and results of one check.

    Parameters
    ----------
    record : dict
        The record of the check; every method below adds to it.
    folder : Path
        Where pictures and 3D pages are written.
    """

    def __init__(self, record: dict, folder: Path) -> None:
        self.record = record
        self.folder = folder

    # Inputs

    def missing(self, message: str) -> None:
        """Stop the check: ``message`` says in plain words what this computer lacks."""
        raise Missing(message)

    @cached_property
    def detector(self):
        """The detector of ``LIGHTHIT_DATA`` with the laser table of ``LIGHTHIT_LASER_DATA``."""
        import lighthit
        if not os.environ.get("LIGHTHIT_DATA"):
            self.missing("The tables of the detector: set LIGHTHIT_DATA to their directory.")
        return lighthit.Detector.open()

    @property
    def laser_detector(self):
        """:attr:`detector`, or a stop if there is no laser table."""
        if self.detector.laser is None:
            self.missing("The laser table: build it with lighthit-laser-table and set LIGHTHIT_LASER_DATA.")
        return self.detector

    def event(self, name: str, *, vertex_m: Sequence[float], direction: Sequence[float]):
        """The Geant4 event ``name.npz`` of ``LIGHTHIT_EVENTS``, moved to a vertex and a direction.

        The files are written by ``scripts/viewer_gallery/events.py``. Water is
        the same everywhere, so the whole event may be shifted and turned.

        Returns
        -------
        SimpleNamespace
            ``tracks`` and ``particles``, ready for ``detector.response``.
        """
        import numpy as np
        folder = os.environ.get("LIGHTHIT_EVENTS")
        path = Path(folder or "") / f"{name}.npz"
        if not folder or not path.is_file():
            self.missing(f"The event {name}.npz: write it with scripts/viewer_gallery/events.py "
                         "and set LIGHTHIT_EVENTS to its directory.")
        self.record["inputs"][path.name] = sha256(path)
        with np.load(path) as data:
            header = json.loads(str(data["header"]))
            return moved_event(data["tracks"], data["particles"], start_m=header["vertex_m"],
                               axis=header["direction"], vertex_m=vertex_m, direction=direction)

    def reference(self, name: str, values):
        """The array stored as ``references/<name>.npy``; ``run.py run --save-references`` stores ``values``."""
        import numpy as np
        path = REFERENCES / f"{name}.npy"
        if os.environ.get("LIGHTHIT_SAVE_REFERENCES"):
            REFERENCES.mkdir(exist_ok=True)
            np.save(path, np.asarray(values, float))
        if not path.is_file():
            self.missing(f"The stored answer {name}: write it with run.py run --save-references.")
        self.record["inputs"][path.name] = sha256(path)
        return np.load(path)

    # Results

    def number(self, name: str, value: float, *, unit: str = "", expected: float | None = None,
               tolerance: float | None = None) -> None:
        """A number of the answer.

        With ``expected`` and ``tolerance`` (same unit) it passes when
        ``|value - expected| <= tolerance``.
        """
        if (expected is None) != (tolerance is None):
            raise ValueError(f"{name}: give expected and tolerance together")
        value = float(value)
        passed = None if expected is None else bool(abs(value - expected) <= tolerance)
        self.record["numbers"].append(dict(
            name=name, value=value, unit=unit, passed=passed,
            expected=None if expected is None else float(expected),
            tolerance=None if tolerance is None else float(tolerance)))

    def time(self, name: str, function: Callable[[], object], *, repeats: int = 3) -> object:
        """Time ``function()``: the first call, then ``repeats`` more. Returns its last result.

        The first call also reads tables and may compile, so it stands apart.
        A time depends on the computer and has no pass or fail.
        """
        import numba
        seconds = []
        for _ in range(1 + repeats):
            began = perf_counter()
            result = function()
            seconds.append(perf_counter() - began)
        again = seconds[1:]
        self.record["times"].append(dict(
            name=name, first_s=seconds[0], threads=numba.get_num_threads(), repeats=repeats,
            again_s=median(again) if again else None, spread_s=max(again) - min(again) if again else None))
        return result

    def table(self, title: str, columns: Sequence[str], rows: Sequence[Sequence]) -> None:
        """A table: ``rows`` of numbers or text under ``columns``."""
        cells = [[cell if isinstance(cell, str) else float(cell) for cell in row] for row in rows]
        self.record["blocks"].append(dict(kind="table", title=title, columns=list(columns), rows=cells))

    def figure(self, name: str, figure, *, caption: str) -> None:
        """A matplotlib figure, saved for the light and the dark page (:data:`DARK`)."""
        import matplotlib.pyplot as plt
        light = f"{slug(name)}.png"
        dark = f"{slug(name)}.dark.png"
        figure.savefig(self.folder / light)
        recolour(figure)
        figure.savefig(self.folder / dark)
        plt.close(figure)
        self.record["blocks"].append(dict(kind="figure", title=name, light=light, dark=dark, caption=caption))

    def viewer(self, name: str, response, *, source=None) -> None:
        """The 3D page of a response; ``source`` draws the particle or the laser."""
        import lighthit
        self.record["private"] = self.record["private"] or not is_public(response.detector)
        payload = lighthit.viewer_payload(response, source=source, event_id=slug(name), label=name,
                                          detector_label="water and OMs of Baikal-GVD")
        page = lighthit.write_event_viewer(payload, self.folder / f"{slug(name)}.html")
        page.with_suffix(".json").unlink()      # the page holds the same data
        self.record["blocks"].append(dict(kind="viewer", title=name, page=page.name))

    def light(self, response, *, source=None, title: str = "event", expected_pe: float | None = None,
              tolerance_pe: float | None = None) -> None:
        """The usual set for one response: charge, the 3D page, orders and two pictures."""
        from summary import arrival_figure, charge_map
        orders_pe = response.charge_components_pe.sum(axis=0)
        self.number("charge of the array", response.charge_pe.sum(), unit="pe",
                    expected=expected_pe, tolerance=tolerance_pe)
        self.number("active OMs", response.active.sum())
        self.viewer(title, response, source=source)
        self.table("Light by the number of scatterings", ["light", "charge, pe", "share, %"],
                   [[label, charge, 100 * charge / orders_pe.sum()] for label, charge in zip(ORDERS, orders_pe)])
        self.figure("Arrival times", arrival_figure(response),
                    caption="The brightest OM. Steps are time bins, colours the number of scatterings.")
        self.figure("Charge of every OM", charge_map(response),
                    caption="Expected photoelectrons on a logarithmic scale. Grey: less than 0.001 pe.")


def moved_event(tracks, particles, *, start_m, axis, vertex_m, direction) -> SimpleNamespace:
    r"""An event shifted from ``start_m`` to ``vertex_m`` and turned from ``axis`` to ``direction``.

    The smallest rotation that takes the unit vector :math:`a` to :math:`b` is
    :math:`R = 1 + K + K^2/(1 + a \cdot b)` with :math:`K x = (a \times b) \times x`.

    Example
    -------
    >>> import numpy as np
    >>> kind = [(name, float) for name in ("x_m", "y_m", "z_m", "dx", "dy", "dz")]
    >>> row = np.array([(0., 0., 7., 0., 0., 1.)], dtype=kind)
    >>> event = moved_event(row, row, start_m=[0, 0, 5], axis=[0, 0, 1], vertex_m=[1, 1, 1], direction=[2, 0, 0])
    >>> [round(float(event.tracks[name][0]), 12) + 0. for name in event.tracks.dtype.names]
    [3.0, 1.0, 1.0, 1.0, 0.0, 0.0]
    """
    import numpy as np
    old = np.asarray(axis, float) / np.linalg.norm(axis)
    new = np.asarray(direction, float) / np.linalg.norm(direction)
    cross = np.cross(old, new)
    skew = np.cross(cross, np.eye(3)).T
    rotation = np.eye(3) + skew + skew @ skew / (1 + old @ new)
    moved = []
    for rows in (tracks, particles):
        rows = rows.copy()
        position_m = np.column_stack([rows[name] for name in ("x_m", "y_m", "z_m")])
        turned_m = (position_m - start_m) @ rotation.T + vertex_m
        for column, name in enumerate(("x_m", "y_m", "z_m")):
            rows[name] = turned_m[:, column]
        if "dx" in rows.dtype.names:
            turned = np.column_stack([rows[name] for name in ("dx", "dy", "dz")]) @ rotation.T
            for column, name in enumerate(("dx", "dy", "dz")):
                rows[name] = turned[:, column]
        moved.append(rows)
    return SimpleNamespace(tracks=moved[0], particles=moved[1])


# --- Pictures ---------------------------------------------------------------------

def use_site_style() -> None:
    """Matplotlib settings of the site: transparent background, :data:`INK` text, :data:`SERIES` colours."""
    import matplotlib
    matplotlib.use("Agg")
    from cycler import cycler
    matplotlib.rcParams.update({
        "figure.figsize": (6.2, 4.0), "figure.dpi": 130, "savefig.transparent": True, "figure.constrained_layout.use": True,
        "font.size": 14, "axes.titlesize": 14, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2,
        "axes.prop_cycle": cycler(color=SERIES)})


def recolour(figure) -> None:
    """Prepare ``figure`` for the dark page.

    Every colour with a partner in :data:`DARK` is replaced; black counts as
    :data:`INK`. The colour map of :func:`summary.charge_map` is turned round,
    so that the largest charge stands out on both pages.
    """
    from matplotlib.colors import to_hex, to_rgba_array
    partners = {**DARK, "#000000": DARK[INK]}
    for artist in figure.findobj():
        if hasattr(artist, "get_cmap") and artist.get_cmap().name == "charge":
            artist.set_cmap(artist.get_cmap().reversed("charge"))
        for part in ("color", "edgecolor", "facecolor", "markerfacecolor", "markeredgecolor"):
            read = getattr(artist, f"get_{part}", None)
            write = getattr(artist, f"set_{part}", None)
            if read is None or write is None or isinstance(read(), str) and read() == "auto":
                continue
            colours = to_rgba_array(read())
            # a colour map gives one colour per point, a transparent part has nothing to recolour
            if len(colours) == 1 and colours[0, 3] > 0 and to_hex(colours[0]) in partners:
                write((partners[to_hex(colours[0])], colours[0, 3]))


# --- One run ----------------------------------------------------------------------

def new_record(name: str) -> dict:
    """The record at the start of a check."""
    import lighthit
    text = read_check(name)
    return dict(schema=SCHEMA, check=name, title=text.title, text=text.text, source=text.source, status="running",
                message="", version=lighthit.__version__, date=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                **code_state(), machine=computer(), model=None, private=False, inputs={},
                seconds=None, numbers=[], times=[], blocks=[])


def describe_model(record: dict) -> None:
    """Add the model of ``LIGHTHIT_DATA`` and the checksums of the tables to ``record``."""
    import lighthit
    if not os.environ.get("LIGHTHIT_DATA"):
        return
    detector = lighthit.Detector.open()
    record["model"] = dict(name=detector.model.dataset, oms=detector.n_oms, origin=detector.model.detector.provenance)
    for folder, name in ((detector.data, "bundle.json"), (detector.laser, "laser-data.json")):
        if folder is not None and (folder / name).is_file():
            record["inputs"][name] = sha256(folder / name)


def outcome(record: dict) -> str:
    """``passed``, ``failed`` or ``measured`` from the numbers of a finished check.

    Example
    -------
    >>> outcome({"numbers": [{"passed": True}, {"passed": None}]})
    'passed'
    """
    verdicts = [number["passed"] for number in record["numbers"] if number["passed"] is not None]
    if not verdicts:
        return "measured"
    return "passed" if all(verdicts) else "failed"


def run_check(name: str, folder: Path) -> None:
    """Run one check and write ``folder/record.json`` (steps 1-3)."""
    record = new_record(name)

    def write():
        (folder / "record.json").write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2. A killed process leaves this file.
    write()
    began = perf_counter()
    try:
        watch_models(record)
        describe_model(record)
        use_site_style()
        runpy.run_path(str(CHECKS / f"{name}.py"))["check"](Report(record, folder))
        record["status"] = outcome(record)
    except Missing as missing:
        record.update(status="missing", message=str(missing))
    except Exception:
        record.update(status="error", message=traceback.format_exc(limit=-6))
    # 3. The model of an experiment may also come from its own package.
    record["private"] = record["private"] or "bgvd_model" in sys.modules
    record["seconds"] = perf_counter() - began
    write()


if __name__ == "__main__":
    run_check(sys.argv[1], Path(sys.argv[2]))
