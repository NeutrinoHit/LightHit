"""The reports of ``reports/``: a run, its errors, privacy, two versions, the archive and the pages.

Every test works in a copy of ``reports/`` with small checks of its own, so no
table is needed and nothing is written into the repository.
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

pytest.importorskip("numba")
pytest.importorskip("matplotlib")

ROOT = Path(__file__).resolve().parents[1]

GOOD = '''"""Is two times two four?

A check without tables.
"""
import matplotlib.pyplot as plt
import numpy as np


def check(report):
    value = report.time("product", lambda: 2 * 2)
    report.number("product", np.int64(value), expected=np.float64(4), tolerance=0.1)
    report.number("free", {free}, unit="pe")
    report.table("Rows", ["name", "value"], [["one", 1.0], ["two", 2.5e-7]])
    figure, axes = plt.subplots()
    axes.plot([0, 1], [0, 1], label="line")
    axes.legend()
    report.figure("A line", figure, caption="Straight.")
'''
WRONG = '''"""Is one equal to two?"""


def check(report):
    report.number("one", 1.0, expected=2.0, tolerance=0.5)
'''
BROKEN = '''"""What does an error look like?"""


def check(report):
    raise RuntimeError("no light in " + __file__)
'''
KILLED = '''"""What if the process dies?"""
import os


def check(report):
    os._exit(9)
'''
NEEDY = '''"""What does this computer lack?"""


def check(report):
    report.event("electron", vertex_m=[0, 0, 0], direction=[0, 0, 1])
'''
FOREIGN = '''"""Does the model of an experiment stay at home?"""
import sys
import types


def check(report):
    sys.modules["bgvd_model"] = types.ModuleType("bgvd_model")
    report.number("secret", 7.0)
'''


OWN = '''"""What if the check makes its own detector?"""
from dataclasses import replace

import lighthit
import lighthit.examples.synthetic


def check(report):
    model = lighthit.baikal_model()
    report.number("OMs", lighthit.Detector({change}).n_oms)
'''


@pytest.fixture
def reports(tmp_path):
    """A copy of ``reports/`` with the checks above instead of the real ones."""
    folder = tmp_path / "repository" / "reports"
    shutil.copytree(ROOT / "reports", folder, ignore=shutil.ignore_patterns("data", "private", "_*", "checks", "*.tar.gz"))
    (folder / "checks").mkdir()
    write(folder, good=GOOD.format(free=10.0))
    return folder


def write(folder, **checks):
    """Write checks: name and code."""
    for name, code in checks.items():
        (folder / "checks" / f"{name}.py").write_text(code, encoding="utf-8")


def command(folder, *arguments, **variables):
    """``python reports/run.py ...`` in the copy, without the tables of this computer."""
    environment = {name: value for name, value in os.environ.items() if not name.startswith("LIGHTHIT_")}
    environment |= {"PYTHONPATH": str(ROOT / "src"), "LIGHTHIT_MACHINE": "test-computer", **variables}
    return subprocess.run([sys.executable, folder / "run.py", *map(str, arguments)], env=environment,
                          capture_output=True, text=True)


def record_of(folder, name, store="data"):
    """The stored record of a check."""
    [path] = (folder / store).glob(f"*/test-computer/{name}.json")
    return json.loads(path.read_text(encoding="utf-8"))


def as_version(folder, version, **changes):
    """Copy the newest results under another version; ``changes`` replace fields of the records."""
    [source] = (folder / "data").glob("*/test-computer")
    target = folder / "data" / version / "test-computer"
    shutil.copytree(source, target)
    for path in target.glob("*.json"):
        path.write_text(json.dumps(json.loads(path.read_text()) | dict(version=version, **changes)))
    return target


def test_run_writes_the_record_and_both_pictures(reports):
    done = command(reports, "run", "good")
    assert done.returncode == 0, done.stdout + done.stderr
    record = record_of(reports, "good")
    assert record["status"] == "passed" and not record["private"]
    assert record["title"] == "Is two times two four?"
    assert record["times"][0]["again_s"] >= 0 and record["times"][0]["threads"] >= 1
    assert {"cpu", "threads", "load"} <= set(record["machine"])
    assert set(record["files"]) == {"good--a-line.png", "good--a-line.dark.png"}


def test_every_bad_end_is_recorded_and_the_others_still_run(reports):
    write(reports, wrong=WRONG, broken=BROKEN, killed=KILLED, needy=NEEDY)
    assert command(reports, "run").returncode == 1
    status = {name: record_of(reports, name)["status"] for name in ("broken", "good", "killed", "needy", "wrong")}
    assert status == {"broken": "error", "good": "passed", "killed": "error", "needy": "missing", "wrong": "failed"}
    assert "code 9" in record_of(reports, "killed")["message"]
    assert "electron.npz" in record_of(reports, "needy")["message"]
    message = record_of(reports, "broken")["message"]
    assert "no light in" in message and str(reports.parent) not in message


def test_new_writes_a_template_that_works(reports):
    assert command(reports, "new", "my_shower").returncode == 0
    assert command(reports, "new", "my_shower").returncode != 0
    assert command(reports, "new", "../escape").returncode != 0
    assert "my_shower" in command(reports, "list").stdout
    # the template works as it is, without tables
    done = command(reports, "run", "my_shower")
    assert done.returncode == 0, done.stdout + done.stderr
    assert record_of(reports, "my_shower")["status"] == "passed"


def test_a_private_model_stays_at_home(reports):
    write(reports, foreign=FOREIGN)
    command(reports, "run")
    assert record_of(reports, "foreign", store="private")["private"]
    assert not list((reports / "data").glob("*/*/foreign*"))
    command(reports, "site")
    assert not list((reports / "_site").rglob("foreign*"))
    command(reports, "site", "--private")
    [page] = (reports / "_site_private").rglob("foreign.html")
    assert "Do not publish" in page.read_text()
    # a private record put into data/ by hand is stopped twice
    [version] = (reports / "data").glob("*/test-computer")
    shutil.copy2(next((reports / "private").glob("*/*/foreign.json")), version)
    command(reports, "site")
    assert not list((reports / "_site").rglob("foreign*"))
    assert "refused" in command(reports, "pack").stderr


@pytest.mark.parametrize("change, store", [
    ("model", "data"),
    ("", "data"),
    ("lighthit.baikal_model(clusters=3)", "data"),
    ("lighthit.examples.synthetic.baikal_like_model()", "data"),
    ("replace(model, detector=replace(model.detector, provenance='measured positions'))", "private"),
    ("replace(model, medium=replace(model.medium, provenance='lake'))", "private"),
])
def test_any_other_water_or_array_makes_the_result_private(reports, change, store):
    write(reports, own=OWN.format(change=change))
    assert command(reports, "run", "own").returncode == 0
    assert record_of(reports, "own", store=store)["private"] == (store == "private")


def test_pages_compare_two_versions(reports):
    command(reports, "run", "good")
    old = as_version(reports, "0.0.9")
    path = old / "good.json"
    record = json.loads(path.read_text())
    record["numbers"][1]["value"] = 8.0
    path.write_text(json.dumps(record))
    done = command(reports, "site")
    assert done.returncode == 0, done.stderr
    front = (reports / "_site" / "index.html").read_text()
    assert "+25 %" in front and ">same<" in front and "0.0.9" in front
    assert "1 of 1" in front
    first = (old.relative_to(reports / "data") / "good.html")
    assert "earlier version" not in (reports / "_site" / first).read_text()


def test_every_link_of_the_pages_leads_to_a_file(reports):
    write(reports, broken=BROKEN)
    command(reports, "run")
    command(reports, "site")
    pages = list((reports / "_site").rglob("*.html"))
    assert len(pages) == 5
    for page in pages:
        for link in re.findall(r'(?:href|src|srcset)="([^"#?]+)', page.read_text()):
            assert link.startswith("https://") or (page.parent / link).is_file(), (page.name, link)


def test_pack_and_add_carry_the_results(reports, tmp_path):
    command(reports, "run", "good")
    done = command(reports, "pack")
    assert done.returncode == 0, done.stderr
    [archive] = reports.glob("lighthit-reports-*.tar.gz")
    with tarfile.open(archive) as tar:
        assert all(member.uname == "" and member.mtime == 0 for member in tar)
    before = {path.name: path.read_bytes() for path in (reports / "data").rglob("*") if path.is_file()}
    shutil.rmtree(reports / "data")
    assert command(reports, "add", archive).returncode == 0
    assert {path.name: path.read_bytes() for path in (reports / "data").rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("name, change", [
    ("../outside.json", None),
    ("0.0.1/test-computer/good.json", {"private": True}),
    ("0.0.1/test-computer/good.json", {"message": "/home/somebody/file"}),
    ("0.0.2/test-computer/good.json", {}),
])
def test_add_refuses_what_is_not_a_public_record(reports, tmp_path, monkeypatch, name, change):
    monkeypatch.syspath_prepend(str(ROOT / "reports"))
    store = importlib.import_module("store")
    record = dict(schema=store.SCHEMA, check="good", version="0.0.1", machine={"name": "test-computer"}, private=False,
                  files={}, message="") | (change or {})
    with pytest.raises(SystemExit, match="refused"):
        store.check_content({name: json.dumps(record).encode()})


def test_add_refuses_a_changed_picture(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "reports"))
    store = importlib.import_module("store")
    record = dict(schema=store.SCHEMA, check="good", version="0.0.1", machine={"name": "test-computer"}, private=False,
                  files={"good--a.png": "0" * 64})
    with pytest.raises(SystemExit, match="differs"):
        store.check_content({"0.0.1/test-computer/good.json": json.dumps(record).encode(),
                             "0.0.1/test-computer/good--a.png": b"other"})


@pytest.mark.parametrize("module", ["report", "store", "site_pages"])
def test_examples_of_the_docstrings(module, monkeypatch):
    import doctest
    monkeypatch.syspath_prepend(str(ROOT / "reports"))
    result = doctest.testmod(importlib.import_module(module))
    assert result.attempted and not result.failed


def test_every_check_asks_a_question(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "reports"))
    report = importlib.import_module("report")
    for path in (ROOT / "reports" / "checks").glob("*.py"):
        text = report.read_check(path.stem)
        assert text.title.endswith("?") and text.text and "def check(report):" in text.source, path.name
